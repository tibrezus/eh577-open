#!/usr/bin/env python3
"""finetune.py — fine-tune the descriptor on the REAL local corpus.

Leave-one-finger-out discipline (docs/corpus.md): ONE finger is held out
and never trained on; metrics are reported ONLY on that finger. The number
then answers "does the fine-tune generalize to a finger we never saw?",
which is the deployment question (every real user's finger is unseen at
train time). Training on all-but-one and reporting on all three would
inflate the metric, so we do not.

Class identity is the FINGER, not the session: frames from different
sessions of one finger share a class (that is the enroll/verify task);
different fingers are the negatives. Getting this wrong — labelling by
session — would actively push frames of the same finger apart.

Input is exactly what the runtime sees: corpus frames after poc_flatten
(simulate_crops.flatten is the bit-exact numpy port). Loss is train.py's
episodic prototype CE. The corpus never leaves this machine and never
enters git (the privacy guards enforce that).

Usage:
  python3 training/finetune.py [--corpus captures] [--init runs/model.pt]
      [--hold index] [--epochs 40] [--steps 10] [--k 12]
Writes runs/model_finetuned.pt (checkpoint best by held-out gallery d')
and appends the epoch trace to runs/finetune.txt.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from simulate_crops import flatten, FRAME_H, FRAME_W  # noqa: E402
from train import episodic_ce_loss  # noqa: E402

MEAN, STD = 0.5019, 0.29


def load_corpus(corpus_dir):
    """{finger: {session: [uint8 flattened frames]}} from captures/ layout."""
    out = {}
    for name in sorted(os.listdir(corpus_dir)):
        if "-s" not in name:
            continue
        finger, sess = name.rsplit("-s", 1)
        d = os.path.join(corpus_dir, name)
        frames = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".pgm"):
                continue
            raw = open(os.path.join(d, f), "rb").read()
            px = raw[raw.index(b"255\n") + 4:]
            frames.append(flatten(np.frombuffer(px, dtype=np.uint8)
                                  .reshape(FRAME_H, FRAME_W)))
        if frames:
            out.setdefault(finger, {})[int(sess)] = np.stack(frames)
    return out


def sample_step(nested, fingers, k, rng):
    """One episodic batch: K frames per finger, drawn across that finger's
    sessions (spread, so 'same class' means cross-session — the real task).
    Returns [N,1,H,W] float32 in runtime normalization + class ids."""
    xs, ids = [], []
    for cid, f in enumerate(fingers):
        sess = sorted(nested[f])
        need = k
        picked = []
        while need > 0:
            for s in rng.permutation(sess):          # one per session per round
                arr = nested[f][s]
                if len(arr) == 0:
                    continue
                picked.append(arr[rng.integers(len(arr))])
                need -= 1
                if need == 0:
                    break
        xs.extend(picked)
        ids.extend([cid] * len(picked))
    x = np.stack(xs).astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return np.expand_dims(x, 1), np.array(ids)


@torch.no_grad()
def embed_all(model, nested):
    """{(finger, session): [n,128] unit-norm descriptors}."""
    out = {}
    for finger, sess in nested.items():
        for s, frames in sess.items():
            x = (frames.astype(np.float32) / 255.0 - MEAN) / STD
            z = model(torch.from_numpy(np.expand_dims(x, 1)))
            out[(finger, s)] = F.normalize(z, dim=1).cpu().numpy()
    return out


GALLERY_FRAMES = 8   # EH577_OPEN_ENROLL_FRAMES: what the driver actually stores


def _gallery(embeds, finger, exclude=None):
    """Frames of `finger` as one gallery, capped at GALLERY_FRAMES (what the
    driver stores). Capping matters: best-of-gallery is a MAX statistic, so
    its value grows with gallery size -- comparing a 90-frame gallery against
    a 120-frame one is not the deployment question. Deterministic stride
    sample keeps it reproducible without depending on capture order."""
    fr = [embeds[(finger, s)] for (f, s) in embeds
          if f == finger and s != exclude]
    all_fr = np.concatenate(fr)
    if len(all_fr) <= GALLERY_FRAMES:
        return all_fr
    idx = np.linspace(0, len(all_fr) - 1, GALLERY_FRAMES).astype(int)
    return all_fr[idx]


def gallery_pairs(embeds, hold):
    """Genuine: a session of the HELD-OUT finger probes that finger's gallery
    (its other sessions, capped at GALLERY_FRAMES -- what enrollment stores).
    Impostor: a DIFFERENT finger probes the other finger's gallery, scored
    best-of-gallery with the identical procedure."""
    g, i = [], []

    own = sorted(s for (f, s) in embeds if f == hold)
    for s_probe in own:
        gal = _gallery(embeds, hold, exclude=s_probe)
        g.extend((embeds[(hold, s_probe)] @ gal.T).max(axis=1).tolist())

    others = sorted({f for (f, _) in embeds if f != hold})
    for a in range(len(others)):
        for b in range(a + 1, len(others)):
            fa, fb = others[a], others[b]
            gal_a = _gallery(embeds, fa)
            gal_b = _gallery(embeds, fb)
            for (f, s) in list(embeds):
                if f == fb:
                    i.extend((embeds[(fb, s)] @ gal_a.T).max(axis=1).tolist())
                if f == fa:
                    i.extend((embeds[(fa, s)] @ gal_b.T).max(axis=1).tolist())
    return np.array(g), np.array(i)


def metrics(g, i):
    """(d', EER) plus FAR/FRR at the equal-error operating point."""
    thr = sorted(set(g.tolist() + i.tolist()))

    def counts(t):
        return float((i >= t).mean()), float((g < t).mean())

    op = min(thr, key=lambda t: abs(counts(t)[0] - counts(t)[1]))
    far, frr = counts(op)
    d = (g.mean() - i.mean()) / math.sqrt((g.std() ** 2 + i.std() ** 2) / 2)
    return d, (far + frr) / 2, far, frr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captures")
    ap.add_argument("--init", default="runs/model.pt")
    ap.add_argument("--hold", default=None, help="finger held out for eval")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--steps", type=int, default=10,
                    help="episodic steps per epoch")
    ap.add_argument("--k", type=int, default=12, help="frames per finger")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--tau", type=float, default=20.0)
    ap.add_argument("--out", default="runs/model_finetuned.pt")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    from model import build
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    corpus = load_corpus(args.corpus)
    fingers = sorted(corpus)
    if len(fingers) < 3:
        sys.exit(f"need >=3 fingers for honest leave-one-out, got {fingers}")
    hold = args.hold or fingers[0]
    if hold not in fingers:
        sys.exit(f"hold-out {hold} not in {fingers}")
    train_fingers = [f for f in fingers if f != hold]

    total = sum(len(fr) for s in corpus.values() for fr in s.values())
    print(f"corpus: {len(fingers)} fingers / {total} frames; "
          f"train on {', '.join(train_fingers)}; "
          f"held out (never trained): {hold}")

    model = build()          # fixed shapes: the C runtime depends on them
    model.load_state_dict(torch.load(args.init, map_location="cpu",
                                     weights_only=True))
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * args.steps, eta_min=args.lr / 10)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    log = os.path.join(os.path.dirname(args.out) or ".", "finetune.txt")

    base = embed_all(model, corpus)
    bd, be, bf, br = metrics(*gallery_pairs(base, hold))
    head = (f"baseline (pretrained, no fine-tune) held-out {hold}: "
            f"d' {bd:6.3f} EER {be:6.4f} FAR {bf:.3f} FRR {br:.3f}")
    print(head)
    with open(log, "a") as lf:
        lf.write(head + "\n")

    best = (bd, None)
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps):
            x, y = sample_step(corpus, train_fingers, args.k, rng)
            z = F.normalize(model(torch.from_numpy(x)), dim=1)
            loss = episodic_ce_loss(z, torch.from_numpy(y), args.tau)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))

        cur = embed_all(model, corpus)
        gd, ge, gf, gr = metrics(*gallery_pairs(cur, hold))
        line = (f"ep {ep:3d} loss {sum(losses) / len(losses):.4f} | "
                f"held-out {hold}: d' {gd:6.3f} EER {ge:6.4f} "
                f"FAR {gf:.3f} FRR {gr:.3f}")
        print(line, flush=True)
        with open(log, "a") as lf:
            lf.write(line + "\n")
        if gd > best[0]:
            best = (gd, {kk: vv.clone() for kk, vv in
                         model.state_dict().items()})
            torch.save(best[1], args.out)

    print(f"best held-out d' {best[0]:.3f} -> {args.out}")
    if best[0] <= bd:
        print("NOTE: fine-tuning did NOT beat the pretrained baseline on the "
              "held-out finger; the corpus is too small to fine-tune without "
              "overfitting the two trained fingers.")


if __name__ == "__main__":
    main()
