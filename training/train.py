#!/usr/bin/env python3
"""train.py — metric-learn the EH577 embedding from simulated crops.

Pretrains model.py on synthetic EH577-like crops distilled from the
public FVC set-B datasets (training/simulate_crops.py), using batch-hard
triplets on cosine similarity. The local real corpus is NEVER used for
training here — it is the fine-tune/eval tail (Phase D).

Usage:
  python3 training/train.py [--epochs 12] [--steps-per-epoch 150]
      [--p-fingers 16] [--k-crops 4] [--out training/runs/]

Outputs (runs/):
  model.pt        torch state_dict (fine-tune source)
  embed.f32.bin   raw fp32 weights for the C runtime, exported in the
                  documented layer order (see training/export.py)
  val.txt         held-out-finger separation metrics per epoch
"""
import argparse
import os
import random
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from simulate_crops import (load_fvc_pool, load_pool, finger_anchors,
                            simulate_crop, FRAME_H, FRAME_W)


def build_batch(rng, pool, fingers, by_finger, cents, p, k):
    """P fingers x up to K crops -> float32 [n, 1, 57, 70] + label ids.
    The K crops of one finger come from K DIFFERENT impressions of that
    finger, so 'same class' always means cross-impression — the actual
    enroll/verify task, not same-photograph memorization.

    A class with FEWER THAN K impressions contributes only as many crops as
    it has scans. It is NOT padded by re-sampling one impression: the previous
    behaviour drew the same photograph repeatedly, whose crops are different
    WINDOWS OF ONE SCAN -- a scan-instance task, not a finger-identity one,
    and a free positive. That silently mattered for every source with
    < K impressions per class (SD 302 has 2-3, K is 4). n <= p*k now, so
    callers must not assume a fixed batch height."""
    chosen = rng.sample(fingers, p)
    crops = np.zeros((p * k, FRAME_H, FRAME_W), dtype=np.uint8)
    labels = np.zeros((p * k,), dtype=np.int64)
    n = 0
    for i, f in enumerate(chosen):
        idx = by_finger[f]
        impressions = rng.sample(idx, min(k, len(idx)))
        for j, ii_ in enumerate(impressions):
            finger, im = pool[ii_]
            c = simulate_crop(im, rng, cents[(finger, ii_)])
            if c.std() < 8:              # reject featureless crops
                c = simulate_crop(im, rng, cents[(finger, ii_)])
            crops[n] = c
            labels[n] = i
            n += 1
    x = crops[:n].astype(np.float32) / 255.0
    x = (x - 0.5019) / 0.29
    return np.expand_dims(x, 1), labels[:n]


def episodic_ce_loss(z, labels, tau):
    """P-way episodic cross-entropy over class prototypes (prototypes use
    all K crops of the class; the 1/K self-bias on the own-class logit is
    standard and harmless). Collapse-proof alternative to batch-hard
    triplets (which converged to constant embeddings: same=diff=1.000)."""
    import torch
    import torch.nn.functional as F
    classes = torch.unique(labels)
    protos = torch.stack([z[labels == c].mean(dim=0) for c in classes])
    logits = tau * (z @ protos.T)
    target = torch.searchsorted(classes, labels)
    return F.cross_entropy(logits, target)


def evaluate_split(model, rng, pool, by_finger, cents, val_fingers,
                   device="cpu"):
    """Cosine separation on held-out fingers: (d', same_mean, diff_mean, eer)."""
    import torch
    import torch.nn.functional as F
    model.eval()
    sims_same, sims_diff = [], []
    for _ in range(40):
        x, y = build_batch(rng, pool, val_fingers, by_finger, cents, 8, 2)
        with torch.no_grad():
            t = torch.from_numpy(x).to(device)
            z = F.normalize(model(t), dim=1).cpu().numpy()
        for i in range(len(y)):
            for j in range(i + 1, len(y)):
                (sims_same if y[i] == y[j] else sims_diff).append(
                    float(z[i] @ z[j]))
    model.train()
    sm, dm = np.mean(sims_same), np.mean(sims_diff)
    ss, ds = np.std(sims_same), np.std(sims_diff)
    dp = (sm - dm) / np.sqrt((ss ** 2 + ds ** 2) / 2)
    # EER on the threshold sweep
    alls = sorted(set(sims_same + sims_diff))
    eer = min(
        (0.5 * (sum(s >= t for s in sims_diff) / len(sims_diff)
                + sum(s < t for s in sims_same) / len(sims_same))
         for t in alls), default=1.0)
    return dp, sm, dm, eer


def load_sd302_pool_for(args):
    """SD 302 pool for the current CLI knobs (parts + label scheme)."""
    from load_sd302 import load_sd302_pool
    want = tuple(x for x in args.sd302_parts.split(",") if x)
    rep = {}
    pool = load_sd302_pool(args.datasets, want, label=args.sd302_label,
                           report=rep)
    print(f"SD 302 parts={want} label={args.sd302_label}: "
          f"{len(pool)} impressions "
          f"(same-scan duplicates dropped: {rep.get('dropped_derived', 0)})")
    return pool


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--p-fingers", type=int, default=16)
    ap.add_argument("--k-crops", type=int, default=4)
    ap.add_argument("--tau", type=float, default=20.0,
                    help="cosine-logit scale for episodic CE")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-final", type=float, default=3e-5,
                    help="cosine LR decay target at the last epoch")
    ap.add_argument("--val-fingers", type=int, default=16)
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "runs"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--source", choices=["fvc", "sd302", "both"], default="both",
                    help="which public sources feed training (ablation knob)")
    ap.add_argument("--sd302-parts", default="aux",
                    help="SD 302 parts: aux=302d baseline=302b roll=302a "
                         "(comma list)")
    ap.add_argument("--sd302-label", choices=["part", "device"], default="part",
                    help="class id scheme for SD 302. 'part' merges capture "
                         "conditions so same-finger CROSS-DEVICE pairs become "
                         "positives (measured corr 0.227 -- weaker than a "
                         "different-finger same-device pair). 'device' keeps "
                         "one capture condition per class: ZERO SD same-class "
                         "pairs, so SD images act only as batch variety/negatives "
                         "-- label-free augmentation, see issue #10.")
    ap.add_argument("--device", default=None,
                    help="torch device; defaults to cuda when available (this "
                         "host runs ROCm: torch.version.hip)")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from model import build

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    np.random.seed(args.seed)

    if args.source == "fvc":
        pool = load_fvc_pool(args.datasets)
    elif args.source == "sd302":
        pool = load_sd302_pool_for(args)
    else:
        pool = load_fvc_pool(args.datasets) + load_sd302_pool_for(args)
    cents = finger_anchors(pool)
    by_finger = {}
    for i, (f, _) in enumerate(pool):
        by_finger.setdefault(f, []).append(i)
    fingers = sorted(by_finger)
    rng.shuffle(fingers)
    val_fingers, train_fingers = (fingers[:args.val_fingers],
                                  fingers[args.val_fingers:])
    print(f"{len(pool)} prints | {len(train_fingers)} train fingers | "
          f"{len(val_fingers)} held-out val fingers")

    # Class-size composition of the TRAINING fingers. A class with 1 impression
    # cannot give a cross-impression positive: build_batch resamples that one
    # scan K times, so its K 'positives' are different WINDOWS OF ONE SCAN.
    # That is a different task (scan-instance discrimination) from finger
    # identity, and it dominates the batch when a source contributes
    # device-scoped labels -- so report it, or a 'big' class count reads as
    # training data when it is mostly degenerate.
    sizes = Counter(len(by_finger[f]) for f in train_fingers)
    degen = sum(v for n, v in sizes.items() if n == 1)
    tot_tr = sum(sizes.values())
    print(f"train classes by impressions-per-class: {dict(sorted(sizes.items()))}"
          f" -- singleton classes: {degen}/{tot_tr}"
          f" ({100 * degen / tot_tr:.0f}% of classes have only same-scan"
          " positives)")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    model = build().to(device).train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * args.steps, eta_min=args.lr_final)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "val.txt")
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        tot, act = 0.0, 0.0
        for step in range(args.steps):
            x, y = build_batch(rng, pool, train_fingers, by_finger,
                               cents, args.p_fingers, args.k_crops)
            t = torch.from_numpy(x).to(device)
            lab = torch.from_numpy(y).to(device)
            z = F.normalize(model(t), dim=1)
            loss = episodic_ce_loss(z, lab, args.tau)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.detach())
            act += 1.0
        dp, sm, dm, eer = evaluate_split(
            model, rng, pool, by_finger, cents, val_fingers, device)
        line = (f"epoch {ep:3d}  loss {tot / args.steps:.4f}  "
                f"active {act / args.steps:.2f}  "
                f"val d' {dp:.2f}  same {sm:.3f}  diff {dm:.3f}  "
                f"EER {eer:.4f}  ({time.time() - t0:.0f}s)")
        print(line)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    dp, sm, dm, eer = evaluate_split(model, rng, pool, by_finger, cents,
                                     val_fingers, device)
    print(f"FINAL val: d'={dp:.2f} same={sm:.3f} diff={dm:.3f} EER={eer:.4f}")
    with open(log_path, "a") as f:
        f.write(f"FINAL val: d'={dp:.2f} same={sm:.3f} diff={dm:.3f} "
                f"EER={eer:.4f}\n")


if __name__ == "__main__":
    main()
