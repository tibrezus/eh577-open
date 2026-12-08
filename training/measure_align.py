#!/usr/bin/env python3
"""measure_align.py — does ROTATION search rescue cross-sensor pairs?

measure_matchability.py searched TRANSLATION only (±SHIFT px). The remaining
hypothesis for why SD 302's same-finger pairs score below the negative
control (0.227 vs 0.319) is that the two sensors captured the finger at
different ROLL angles, so an ink-centroid crop is placed the same but oriented
differently. That is testable without training: search over a coarse
rotation x translation grid and see whether POSITIVES rise ABOVE the
NEGATIVES, which is the condition a contrastive loss needs.

MEASUREMENT DISCIPLINE (learned from two earlier self-inflicted inflations):
  * the search is a MAX statistic, so BOTH classes get the IDENTICAL angle and
    shift grid -- an unequal budget inflates whichever side searches more.
  * a wider search also lifts the negatives; only the SEPARATION (same - diff)
    and the rescue RATE matter, not the absolute best correlation.
  * report translation-only and rotation+translation side by side: if the
    rotation arm does not beat the translation arm, the orientation hypothesis
    is dead and the pairs are unmatchable for other reasons.

Screening tool, like its sibling: it cannot decide training usefulness alone.
The trained-model ablation remains the verdict; this decides whether a retrain
is worth running.

usage: python3 training/measure_align.py [--parts aux,baseline] [--pairs N]
"""
import argparse
import os
import random
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from simulate_crops import (finger_anchors, simulate_crop, flatten,
                            FRAME_H, FRAME_W)
from load_sd302 import load_sd302_pool

ANGLES = (-60, -45, -30, -15, 0, 15, 30, 45, 60)
SHIFT = 8
STEP = 4


def corr(a, b):
    """Pearson-ish correlation of two flattened frames, ~[-1, 1]."""
    a = a - a.mean()
    b = b - b.mean()
    na = np.sqrt((a * a).sum())
    nb = np.sqrt((b * b).sum())
    if na == 0 or nb == 0:
        return 0.0
    return float((a * b).sum() / (na * nb))


def _shifted(a, b, dy, dx):
    """overlap window of a shifted toward b's window; None if too small"""
    ys = slice(max(0, dy), min(FRAME_H, FRAME_H + dy))
    xs = slice(max(0, dx), min(FRAME_W, FRAME_W + dx))
    ys2 = slice(max(0, -dy), min(FRAME_H, FRAME_H - dy))
    xs2 = slice(max(0, -dx), min(FRAME_W, FRAME_W - dx))
    wa, wb = a[ys, xs], b[ys2, xs2]
    if wa.size < 200 or wb.size < 200:
        return None
    return corr(wa, wb)


def best_trans(a, b):
    """best correlation over the translation grid (measure_matchability's arm)."""
    best = -1.0
    for dy in range(-SHIFT, SHIFT + 1, STEP):
        for dx in range(-SHIFT, SHIFT + 1, STEP):
            c = _shifted(a, b, dy, dx)
            if c is not None and c > best:
                best = c
    return best


def rotate(frame, deg):
    """rotate a flattened frame (nearest neighbour: integer grid, no smoothing
    invented between pixels -- the same resampling honesty as the crop path)."""
    if deg == 0:
        return frame
    im = Image.fromarray(frame.astype(np.uint8), mode="L")
    return np.asarray(im.rotate(deg, resample=Image.NEAREST,
                                fillcolor=int(frame.mean())),
                     dtype=np.float32)


def best_rot(a, b):
    """best correlation over ANGLE x TRANSLATION, same grid both classes."""
    best = -1.0
    for deg in ANGLES:
        rb = rotate(b, deg)
        for dy in range(-SHIFT, SHIFT + 1, STEP):
            for dx in range(-SHIFT, SHIFT + 1, STEP):
                c = _shifted(a, rb, dy, dx)
                if c is not None and c > best:
                    best = c
    return best


def dominant_flow(frame, smooth=2):
    """Dominant ridge-flow orientation of a flattened frame, mod 180.
    Structure-tensor style: gradient orientation histogram over the strongest
    gradients. Deterministic -- no search, no oracle -- so it is implementable
    in the real crop path (an oracle angle chosen per pair is not).
    Returns the flow angle in degrees, or None when there is no signal."""
    f = frame.astype(np.float32)
    gy, gx = np.gradient(f)
    mag = np.hypot(gx, gy)
    thr = np.percentile(mag, 80)
    sel = mag > max(thr, 1e-3)
    if int(sel.sum()) < 60:
        return None
    # ridge FLOW is perpendicular to the gradient; atan2 in degrees, mod 180
    ang = (np.degrees(np.arctan2(gy[sel], gx[sel]))) % 180.0
    bins = np.histogram(ang, bins=36, range=(0, 180))[0]
    dom = int(np.argmax(bins))
    return (dom * 5.0 + 2.5) % 180.0


def canonical(frame):
    """Rotate a frame so its dominant ridge flow is horizontal. This is the
    alignment the matcher could actually perform at enroll AND verify time --
    unlike best_rot, it decides from one image alone, never from the pair."""
    a = dominant_flow(frame)
    if a is None:
        return frame
    return rotate(frame, -a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--parts", default="aux,baseline")
    ap.add_argument("--pairs", type=int, default=60)
    ap.add_argument("--crops", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    want = tuple(x for x in args.parts.split(",") if x)
    pool = load_sd302_pool(args.datasets, want)
    step = max(1, len(pool) // args.crops)
    pool = pool[::step]                     # whole-pool spread, not head slice
    cents = finger_anchors(pool)

    crops = []
    for i, (f, im) in enumerate(pool):
        for _ in range(2):
            c = simulate_crop(im, rng, cents[(f, i)])
            if c.std() >= 8:                # featureless crops rejected
                crops.append((f, flatten(c)))
    by_label = {}
    for lab, c in crops:
        by_label.setdefault(lab, []).append(c)
    multi = {k: v for k, v in by_label.items() if len(v) >= 2}
    print(f"pool {len(pool)} images | {len(crops)} crops | "
          f"{len(by_label)} labels | {len(multi)} with >=2 crops")
    if not multi:
        print("no same-label pair exists in this pool -> nothing to align; "
              "run measure_labels.py first")
        return

    keys = list(multi)
    rng.shuffle(keys)
    same, diff = [], []
    for k in keys[:args.pairs]:
        a, b = multi[k][:2]
        same.append((a, b))
    labs = sorted(by_label)
    for k1, k2 in zip(labs[::2], labs[1::2]):
        if k1 == k2:
            continue
        diff.append((by_label[k1][0], by_label[k2][0]))
        if len(diff) >= args.pairs:
            break

    base_sep = None

    def stat(vals):
        a = np.array(vals)
        return f"mean {a.mean():+.3f} p50 {np.percentile(a, 50):+.3f} p90 {np.percentile(a, 90):+.3f}"

    for arm, fn in (("raw", lambda a, b: corr(a, b)),
                    ("translation", best_trans),
                    ("searched rotation+translation (per-pair, expensive)",
                     best_rot),
                    ("estimated flow, no search (cheap, per-frame)",
                     lambda a, b: corr(canonical(a), canonical(b))),
                    ("estimated flow + translation (implementable)",
                     lambda a, b: best_trans(canonical(a), canonical(b)))):
        s = [fn(a, b) for a, b in same]
        d = [fn(a, b) for a, b in diff]
        sep = float(np.mean(s) - np.mean(d))
        print(f"\n  {arm:22s}")
        print(f"    same-label   {stat(s)}")
        print(f"    neg control  {stat(d)}")
        print(f"    separation   {sep:+.3f}   "
              f"positives above negatives: "
              f"{100 * sum(x > max(d) for x in s) / len(s):.0f}% of pairs")
        if arm == "translation":
            base_sep = sep
        if arm == "searched rotation+translation (per-pair, expensive)":
            base_sep = sep
        if arm == "estimated flow + translation (implementable)":
            gain = sep - base_sep
            verdict = ("RESCUED: an estimated orientation lifts separation"
                       if gain > 0.05 else
                       "orientation is NOT the blocker")
            print(f"\n  estimated-flow minus searched-rotation: separation "
                  f"{gain:+.3f} -> {verdict}")
            print("  (searched rotation is a PER-PAIR MAX over a wider grid: it "
                  "inflates BOTH classes and costs gallery_size x grid per match. "
                  "The estimated-flow arms rotate each frame ONCE, which is what "
                  "enroll/verify can actually afford.)")


if __name__ == "__main__":
    main()
