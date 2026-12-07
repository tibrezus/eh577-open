#!/usr/bin/env python3
"""c_runtime_eval — does the C runtime score the corpus like the numpy one?

Dumps every flattened corpus frame through runtime/embed_dump.c, then
computes the same gallery-best metrics as eval_real.py. If the metrics
match, the embedding-level fp32 differences (ReLU sign flips at the
boundary) are harmless.
"""
import math
import os
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "training"))
from simulate_crops import flatten, FRAME_H, FRAME_W  # noqa: E402

CORPUS = sys.argv[1] if len(sys.argv) > 1 else "captures"
DUMP = sys.argv[2] if len(sys.argv) > 2 else "/tmp/embed_dump"
WEIGHTS = sys.argv[3] if len(sys.argv) > 3 else "training/runs/embed.f32.bin"

# load corpus, flatten, write temp pgms in stable order
sessions = {}
for name in sorted(os.listdir(CORPUS)):
    if "-s" not in name:
        continue
    finger, sess = name.rsplit("-s", 1)
    d = os.path.join(CORPUS, name)
    frames = []
    for f in sorted(os.listdir(d)):
        if f.endswith(".pgm"):
            raw = open(os.path.join(d, f), "rb").read()
            px = raw[raw.index(b"255\n") + 4:]
            frames.append(flatten(np.frombuffer(px, dtype=np.uint8)
                                  .reshape(FRAME_H, FRAME_W)))
    if frames:
        sessions[(finger, int(sess))] = frames

tmp = tempfile.mkdtemp(prefix="c-eval-")
paths = []
order = []
for key, frames in sessions.items():
    for i, fr in enumerate(frames):
        p = os.path.join(tmp, f"{key[0]}_s{key[1]}_{i:03d}.pgm")
        open(p, "wb").write(b"P5\n70 57\n255\n" + fr.tobytes())
        paths.append(p)
        order.append((key, i))

out = subprocess.run([DUMP, WEIGHTS] + paths, capture_output=True, text=True)
assert out.returncode == 0, out.stderr
lines = [l for l in out.stdout.strip().splitlines() if l.strip()]
assert len(lines) == len(paths), (len(lines), len(paths))

emb = {}
for (key, i), line in zip(order, lines):
    emb.setdefault(key, []).append(np.array([float(v) for v in line.split()]))
for k in emb:
    emb[k] = np.stack(emb[k])

print(f"C runtime: embedded {sum(len(v) for v in emb.values())} frames")

# gallery-best metrics (same protocol as eval_real.py)
rng = np.random.default_rng(0)
fingers = sorted({k[0] for k in emb})
gg, ig = [], []
for f in fingers:
    ss = sorted(s for (ff, s) in emb if ff == f)
    for sp in ss:
        gal = np.concatenate([emb[(f, s)] for s in ss if s != sp])
        for k in range(len(emb[(f, sp)])):
            gg.append(float((emb[(f, sp)][k] @ gal.T).max()))
for a in range(len(fingers)):
    for b in range(a + 1, len(fingers)):
        for sa in [s for (ff, s) in emb if ff == fingers[a]]:
            for sb in [s for (ff, s) in emb if ff == fingers[b]]:
                s = emb[(fingers[a], sa)] @ emb[(fingers[b], sb)].T
                ig.extend(s.max(axis=1).tolist())
gg, ig = np.array(gg), np.array(ig)
sel = rng.choice(len(ig), min(len(ig), len(gg) * 2), replace=False)
ig = ig[sel]


def dprime(g, i):
    return (g.mean() - i.mean()) / math.sqrt((g.std() ** 2 + i.std() ** 2) / 2)


def eer(g, i):
    cands = sorted(set(g) | set(i))
    best = min(cands, key=lambda t: abs(
        (i >= t).mean() - (g < t).mean()))
    return 0.5 * ((i >= best).mean() + (g < best).mean())


print(f"gallery-best: genuine {gg.mean():.4f} impostor {ig.mean():.4f}")
print(f"  d' = {dprime(gg, ig):.3f}   EER = {eer(gg, ig):.4f}")
