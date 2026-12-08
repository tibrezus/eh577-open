#!/usr/bin/env python3
"""measure_press_independence.py — how many INDEPENDENT presses does a corpus
actually hold?

Prerequisite for corpus growth (the remaining lever on issue #4): if the frames
inside one session are near-duplicates of a single continuous press, then
"capture more frames" buys nothing and the corpus's apparent size is inflated.
Same class of error the SD 302 ingest caught (500-vs-1000 ppi re-renders of
one scan counting as an independent same-class pair -- see load_sd302.py).

Instrument: cosine of mean-subtracted RAW pixels -- the space the capture-time
gate in tools/capture_frames.c works in (NOT the embedding space: eval_real.py
already covers that, and it would make this tool circular).

Reports, for the corpus as it stands:
  pair population    within-session vs cross-session-same-finger vs other-finger
  effective size     greedy first-fit per session at a novelty threshold: the
                     distinct-placement count. Sweeps 0.75..0.98 to show the
                     count is insensitive to the threshold and the redundancy
                     is not.

usage: python3 tools/measure_press_independence.py [--corpus captures]
                                                   [--novel-th 0.90]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)),
                                "training"))
# flatten() is the SAME preprocessing the matcher and the training path use,
# so its frames are comparable to the deployed score; the cosine statistics
# below use RAW pixels, matching the capture gate.
from simulate_crops import flatten, FRAME_H, FRAME_W   # noqa: E402

LABEL_RE = re.compile(r"^([a-z0-9]+)-s([0-9]+)$")
SWEEP = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98)


def load_corpus(corpus_dir):
    """[(finger, session, raw_pixels)] for P5 PGM frames under captures/.
    Returns None for frames of the wrong size (defensive, reported)."""
    rows = []
    bad = 0
    for name in sorted(os.listdir(corpus_dir)):
        d = os.path.join(corpus_dir, name)
        if not os.path.isdir(d):
            continue
        m = LABEL_RE.match(name)
        if not m:
            continue
        finger, session = m.group(1), int(m.group(2))
        for f in sorted(glob.glob(os.path.join(d, "*.pgm"))):
            a = np.asarray(Image.open(f).convert("L"), dtype=np.float32)
            if a.shape != (FRAME_H, FRAME_W):
                bad += 1
                continue
            rows.append((finger, session, a.ravel()))
    if bad:
        print(f"  ({bad} frames skipped: size != {FRAME_W}x{FRAME_H})")
    return rows


def unit(vecs):
    """L2-normalised, mean-subtracted rows: a dot product IS the cosine."""
    v = vecs - vecs.mean(axis=1, keepdims=True)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    n[n == 0] = 1
    return v / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default=os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "captures"))
    ap.add_argument("--novel-th", type=float, default=0.90,
                    help="capture-time NOVELTY cosine, as --novelty in "
                         "tools/capture_frames.c")
    args = ap.parse_args()

    rows = load_corpus(args.corpus)
    if not rows:
        print(f"no frames under {args.corpus}")
        return

    z = unit(np.stack([r[2] for r in rows]))
    g = z @ z.T
    meta = [(f, s) for f, s, _p in rows]
    n = len(meta)

    inside, cross, other = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            if meta[i][0] == meta[j][0]:
                (inside if meta[i][1] == meta[j][1] else cross).append(g[i, j])
            else:
                other.append(g[i, j])

    fingers = sorted({f for f, _s in meta})
    sessions = {}
    for i, (f, s) in enumerate(meta):
        sessions.setdefault((f, s), []).append(i)

    print(f"corpus: {n} frames | {len(fingers)} fingers | "
          f"{len(sessions)} sessions")
    print(f"pairs: within-session {len(inside)}  cross-session same-finger "
          f"{len(cross)}  other-finger {len(other)}")

    def stat(tag, vals):
        a = np.array(vals)
        print(f"  {tag:32s} mean {a.mean():+.3f} p10 {np.percentile(a,10):+.3f}"
              f" p50 {np.percentile(a,50):+.3f} p90 {np.percentile(a,90):+.3f}"
              f"  >=0.90: {100*(a >= 0.90).mean():5.1f}%")

    if inside:
        stat("within-session", inside)
    if cross:
        stat("cross-session same-finger", cross)
    if other:
        stat("other-finger (neg control)", other)
    if not inside or not cross or not other:
        print("need >=2 sessions per finger to separate these populations")

    print("\neffective distinct-placement count, greedy first-fit per session:")
    base = None
    for th in SWEEP:
        kept = 0
        for key, idx in sessions.items():
            sel = []
            for i in idx:
                if any(g[i, k] >= th for k in sel):
                    continue
                sel.append(i)
            kept += len(sel)
        if base is None:
            base = (th, kept)
        print(f"  novelty {th:.2f}: {kept:4d} kept of {n} frames")

    kept = 0
    detail = []
    for key, idx in sorted(sessions.items()):
        sel = []
        for i in idx:
            if any(g[i, k] >= args.novel_th for k in sel):
                continue
            sel.append(i)
        kept += len(sel)
        detail.append(f"{key[0]}-s{key[1]}: {len(idx)} -> {len(sel)}")
    print(f"\n  at the configured {args.novel_th:.2f}: {kept} of {n} frames are "
          f"distinct placements")
    print("  per session: " + ", ".join(detail))

    frac = kept / n
    print(f"\n  => {100*frac:.0f}% of frames are new placements. "
          + ("A session of 30 gated frames is ~1 continuous press: growth must\n"
             "     come from MORE SESSIONS and deliberate repositioning, and\n"
             "     tools/capture_frames.c --novelty enforces that at capture\n"
             "     time rather than storing 30 copies of one placement."
             if frac < 0.5 else
             "frames already vary enough that frame count tracks press count."))


if __name__ == "__main__":
    main()
