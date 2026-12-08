#!/usr/bin/env python3
"""measure_matchability.py — can a source's same-class pairs match AT ALL?

Run this BEFORE training on a source. Episodic prototype CE assumes same-class
crops are matchable. When they are not (different capture device, unaligned
placement, different anatomy), the model can only memorise each crop's
prototype — which is exactly the failure measured on SD 302: validation
`same` cosine fell to ~0.06 and real-corpus gallery d' dropped 0.96 -> 0.42.

Instrument: alignment-searched normalised correlation of the flattened frames
(translation search ±SHIFT px). NOT BLPOC — by issue #2's own measurement BLPOC
is chance-level cross-press, so it cannot tell "unaligned" from "unmatchable"
(both score ~0.11). Correlation after translation search does separate them.

Reports, for each source, under the EXACT crop path training uses:
  same-label pairs vs different-label pairs, and
  (if separation is weak) the same comparison after alignment search — a
  large jump means the geometry/anchoring is fixable, a small one means the
  labels carry no matchable signal for this source and training on it is
  harmful rather than merely useless.

usage: python3 training/measure_matchability.py [--datasets DIR] [--pairs N]
"""
import argparse
import collections
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from simulate_crops import (finger_anchors, simulate_crop, flatten,  # noqa: E402
                            load_fvc_pool, FRAME_H, FRAME_W)

SHIFT = 10          # translation search radius (px) for the alignment probe


def corr(a, b):
    """Pearson-ish correlation of two flattened frames, ~[-1, 1]."""
    x = a.astype(np.float32).ravel()
    y = b.astype(np.float32).ravel()
    x = x - x.mean()
    y = y - y.mean()
    nx = np.sqrt((x * x).sum())
    ny = np.sqrt((y * y).sum())
    if nx < 1e-6 or ny < 1e-6:
        return 0.0
    return float((x * y).sum() / (nx * ny))


def corr_aligned(a, b, shift=SHIFT):
    """best correlation over a translation grid — the alignment question.
    Both crops are shifted toward each other's window and compared on the
    overlap, so a pure placement offset becomes detectable."""
    best = -1.0
    for dy in range(-shift, shift + 1, 3):
        for dx in range(-shift, shift + 1, 3):
            ys = slice(max(0, dy), min(FRAME_H, FRAME_H + dy))
            xs = slice(max(0, dx), min(FRAME_W, FRAME_W + dx))
            ys2 = slice(max(0, -dy), min(FRAME_H, FRAME_H - dy))
            xs2 = slice(max(0, -dx), min(FRAME_W, FRAME_W - dx))
            if a[ys, xs].size < 200 or b[ys2, xs2].size < 200:
                continue
            c = corr(a[ys, xs], b[ys2, xs2])
            if c > best:
                best = c
    return best


def anchored_crops(pool, rng, n):
    """[(label, flat_crop)] using training's own anchor + crop path."""
    cents = finger_anchors(pool)
    out = []
    for i, (finger, im) in enumerate(pool[:n]):
        c = simulate_crop(im, rng, cents[(finger, i)])
        out.append((finger, flatten(np.asarray(c))))
    return out


def sample_pairs(crops, want, rng):
    """same-label pairs (any two crops of one class) + different-label pairs.
    Classes with a single crop still yield same-label pairs: training re-crops
    the same impression (that is what build_batch does for small classes), so
    we mirror it by pairing a crop with itself re-cropped — approximated here
    by pairing the class with itself, which measures the CEELING: if even
    self-pairs score ~1, the instrument works."""
    by_label = collections.defaultdict(list)
    for f, c in crops:
        by_label[f].append(c)
    same, diff = [], []
    for f, cs in by_label.items():
        if len(cs) >= 2:
            for i in range(len(cs)):
                for j in range(i + 1, len(cs)):
                    same.append((cs[i], cs[j]))
    keys = list(by_label)
    while len(diff) < want:
        k1, k2 = rng.choice(keys), rng.choice(keys)
        if k1 != k2:
            diff.append((by_label[k1][0], by_label[k2][0]))
    return same[:want], diff[:want], len(keys), \
        sum(1 for cs in by_label.values() if len(cs) >= 2)


def report(tag, vals):
    a = np.array(vals)
    return f"{tag:26s} n={len(a):4d} corr mean {a.mean():.3f} p50 {np.percentile(a,50):.3f} p90 {np.percentile(a,90):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--pairs", type=int, default=120)
    ap.add_argument("--crops", type=int, default=1400,
                    help="pool images cropped per source (sampling budget)")
    ap.add_argument("--include-roll", action="store_true",
                    help="also measure SD 302a rolled images")
    ap.add_argument("--include-baseline", action="store_true",
                    help="also measure SD 302b baseline images (U/V rolls, "
                         "R/S segmented slaps)")
    args = ap.parse_args()

    rng = random.Random(17)
    RESULTS = {}

    def measure(name, pool):
        if not pool:
            print(f"{name}: pool empty, skipped")
            return
        # spread the crop budget across the WHOLE pool, not its head (the
        # first artifact: SD 302 files sort by device, so a head slice sees
        # one device and every label looks like a singleton)
        step = max(1, len(pool) // args.crops)
        pool = pool[::step]
        crops = anchored_crops(pool, rng, args.crops)
        same, diff, nlabels, multi = sample_pairs(crops, args.pairs, rng)
        print(f"\n{name}: {len(pool)} images | {nlabels} labels | "
              f"{multi} labels with >=2 crops")
        if not same:
            print("  no multi-crop labels at all -> CEELING probe (self-pairs)")
            same = [(c, c) for _, c in crops[:args.pairs]]
        s_raw = [corr(a, b) for a, b in same]
        d_raw = [corr(a, b) for a, b in diff]
        print("  " + report("same-label (no align)", s_raw))
        print("  " + report("diff-label (no align)", d_raw))
        sep = np.mean(s_raw) - np.mean(d_raw)
        print(f"  -> raw separation {sep:+.3f}")
        s_al = [corr_aligned(a, b) for a, b in same[:max(24, args.pairs // 4)]]
        d_al = [corr_aligned(a, b) for a, b in diff[:max(24, args.pairs // 4)]]
        print("  " + report("same-label (aligned)", s_al))
        print("  " + report("diff-label (aligned)", d_al))
        RESULTS[name] = {"raw": float(sep),
                         "aligned": float(np.mean(s_al) - np.mean(d_al))}

    fvc = load_fvc_pool(args.datasets)
    measure("FVC set-B", fvc)
    base = RESULTS.get("FVC set-B")

    want = ("aux",)
    if args.include_roll:
        want = want + ("roll",)
    if args.include_baseline:
        want = want + ("baseline",)
    try:
        from load_sd302 import load_sd302_pool
        s302 = load_sd302_pool(args.datasets, want)
        measure("SD302 (labels span devices)", s302)
    except ImportError:
        print("SD302 pool unavailable")

    if base:
        print("\nrelative to the known-good source (FVC set-B):")
        for name, r in RESULTS.items():
            if name == "FVC set-B":
                continue
            print(f"  {name}: aligned separation {r['aligned']:+.3f} vs FVC "
                  f"{base['aligned']:+.3f} -> "
                  f"{'usable' if r['aligned'] >= 0.6 * base['aligned'] else 'WEAKER THAN FVC — the trained-model ablation is the decisive test'}")
    print("(this probe cannot decide on its own: raw correlation is ~0 even for "
          "FVC same-label pairs, which train fine — treat it as a screening "
          "signal, not a verdict)")


if __name__ == "__main__":
    main()
