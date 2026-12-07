#!/usr/bin/env python3
"""eval_real.py — score the REAL local corpus with a trained embedding.

numpy-only inference (no torch import needed for scoring), so it works
anywhere the exported weights + corpus live. Reports the same metric
family as eval/report.md: cross-press genuine vs impostor, d', EER,
FAR@FRR — 1:1 pairs and gallery-best (deployment semantics).

Usage:
  python3 training/eval_real.py --weights training/runs/embed.f32.bin \
         --corpus captures
"""
import argparse
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from simulate_crops import flatten, FRAME_H, FRAME_W  # noqa: E402


# ---------------------------------------------------------------- runtime
class Embed:
    """Hand-rolled fp32 conv net matching training/model.py exactly."""

    def __init__(self, path):
        with open(path, "rb") as f:
            blob = f.read()
        zero = blob.index(b"\0\0\0\0")
        header = blob[:zero].decode().strip().splitlines()
        assert header[0] == "EH577EMBED1", "bad weight file"
        self.counts = {}
        for line in header[1:]:
            name, n = line.split()
            self.counts[name] = int(n)
        buf = np.frombuffer(blob[zero + 4:], dtype="<f4")
        self.w = {}
        off = 0
        for name, n in self.counts.items():
            self.w[name] = buf[off:off + n].reshape(
                self.shape_for(name, n))
            off += n
        assert off == len(buf), "weight count mismatch"

    @staticmethod
    def shape_for(name, n):
        if name.endswith("conv1.weight"): return (16, 1, 3, 3)
        if name.endswith("conv2.weight"): return (32, 16, 3, 3)
        if name.endswith("conv3.weight"): return (64, 32, 3, 3)
        if name.endswith("conv4.weight"): return (128, 64, 3, 3)
        if name.endswith("fc.weight"): return (128, 128)
        return (n,)

    def conv(self, x, w):
        # x [C,H,W], w [O,C,3,3] -> [O,H,W], stride 1, pad 1
        O, C, kh, kw = w.shape
        H, W = x.shape[1], x.shape[2]
        xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
        out = np.zeros((O, H, W), dtype=np.float32)
        for o in range(O):
            acc = np.zeros((H, W), dtype=np.float32)
            for c in range(C):
                for dy in range(kh):
                    for dx in range(kw):
                        acc += w[o, c, dy, dx] * xp[c, dy:dy + H, dx:dx + W]
            out[o] = acc
        return out

    @staticmethod
    def pool2(x):
        """torch MaxPool2d(2) exact: non-overlapping 2x2 maxima, floor dims
        (57 -> 28 drops the last row; x[:, ::2, ::2] would keep it)."""
        H, W = x.shape[1], x.shape[2]
        xp = x[:, :H // 2 * 2, :W // 2 * 2]
        return np.maximum.reduce([xp[:, 0::2, 0::2], xp[:, 0::2, 1::2],
                                  xp[:, 1::2, 0::2], xp[:, 1::2, 1::2]])

    def embed(self, frame_u8):
        x = frame_u8.astype(np.float32) / 255.0
        x = (x - 0.5019) / 0.29
        x = x[None]                                   # [1, H, W] channel axis
        for layer in range(1, 5):
            w = self.w[f"conv{layer}.weight"]
            x = self.conv(x, w)
            g = self.w[f"bn{layer}.weight"]
            b = self.w[f"bn{layer}.bias"]
            rm = self.w[f"bn{layer}.running_mean"]
            rv = self.w[f"bn{layer}.running_var"]
            x = (x - rm[:, None, None]) / np.sqrt(rv[:, None, None] + 1e-5)
            x = g[:, None, None] * x + b[:, None, None]
            x = np.maximum(x, 0.0)
            if layer < 4:
                x = self.pool2(x)
        z = x.mean(axis=(1, 2))                       # global avg pool
        z = self.w["fc.weight"] @ z                   # [128]
        n = np.linalg.norm(z)
        return z / (n + 1e-12)


# ---------------------------------------------------------------- corpus

def load_corpus(corpus_dir):
    """{finger: {session: [uint8 frames]}} from captures/ layout."""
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
            frames.append(np.frombuffer(px, dtype=np.uint8)
                          .reshape(FRAME_H, FRAME_W))
        if frames:
            out.setdefault(finger, {})[int(sess)] = frames
    return out


# ---------------------------------------------------------------- metrics

GALLERY_FRAMES = 8   # EH577_OPEN_ENROLL_FRAMES -- what the driver stores


def capped(frames, n=GALLERY_FRAMES):
    """Deterministic stride sample to n frames. Best-of-gallery is a MAX
    statistic whose value grows with gallery size, so genuine and impostor
    galleries must be the same size, and the deployment size is 8."""
    if len(frames) <= n:
        return frames
    idx = np.linspace(0, len(frames) - 1, n).astype(int)
    return frames[idx]


def eer(genuine, impostor):
    cands = sorted(set(genuine) | set(impostor))
    best = min(cands, key=lambda t: abs(
        sum(s >= t for s in impostor) / len(impostor)
        - sum(s < t for s in genuine) / len(genuine)))
    far = sum(s >= best for s in impostor) / len(impostor)
    frr = sum(s < best for s in genuine) / len(genuine)
    return (far + frr) / 2, best


def dprime(g, i):
    pooled = math.sqrt((np.std(g) ** 2 + np.std(i) ** 2) / 2)
    return (np.mean(g) - np.mean(i)) / pooled


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="training/runs/embed.f32.bin")
    ap.add_argument("--corpus", default="captures")
    ap.add_argument("--max-pairs", type=int, default=1500)
    args = ap.parse_args()

    net = Embed(args.weights)
    corpus = load_corpus(args.corpus)
    embeds = {}
    for finger, sessions in corpus.items():
        for sess, frames in sessions.items():
            flat = [flatten(fr) for fr in frames]
            embeds[(finger, sess)] = np.stack([net.embed(f) for f in flat])
    print(f"embedded {sum(len(s) for f in embeds.values() for s in [f])} "
          f"frames" if False else
          f"embedded {sum(len(v) for v in embeds.values())} frames from "
          f"{sum(len(v) for v in corpus.values())} sessions")

    rng = np.random.default_rng(0)
    keys = sorted(embeds)
    # 1:1 cross-press pairs
    genuine, impostor = [], []
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ka, kb = keys[a], keys[b]
            if ka[0] == kb[0]:
                if ka[1] != kb[1]:
                    ZA, ZB = embeds[ka], embeds[kb]
                    s = ZA @ ZB.T
                    genuine.extend(s.ravel()[::max(
                        1, (len(s.ravel()) // 200))][:200])
            else:
                ZA, ZB = embeds[ka], embeds[kb]
                s = ZA @ ZB.T
                impostor.extend(s.ravel()[::max(
                    1, (len(s.ravel()) // 200))][:200])
    # subsample impostor to genuine count
    if len(impostor) > len(genuine) * 2:
        sel = rng.choice(len(impostor), min(len(impostor), len(genuine) * 2),
                         replace=False)
        impostor = [impostor[k] for k in sel]
    g, i = np.array(genuine), np.array(impostor)
    print(f"\n1:1 cross-press: genuine n={len(g)} impostor n={len(i)}")
    print(f"  genuine mean {g.mean():.4f} std {g.std():.4f}")
    print(f"  impostor mean {i.mean():.4f} std {i.std():.4f}")
    print(f"  d' = {dprime(g, i):.3f}   EER = {eer(g, i)[0]:.4f}")

    # gallery-best: probe (session S) vs that finger's OTHER sessions, capped
    # at the 8 frames the driver actually stores
    genuing_g, impostor_g = [], []
    fingers = sorted(corpus)
    for f in fingers:
        sessions = sorted(corpus[f])
        for s_probe in sessions:
            gal = np.concatenate([embeds[(f, s)] for s in sessions
                                  if s != s_probe])
            gal = capped(gal)
            for k in range(len(embeds[(f, s_probe)])):
                genuing_g.append(float(
                    (embeds[(f, s_probe)][k] @ gal.T).max()))
    for a in range(len(fingers)):
        for b in range(a + 1, len(fingers)):
            ga = capped(np.concatenate(
                [embeds[(fingers[a], s)] for s in corpus[fingers[a]]]))
            gb = capped(np.concatenate(
                [embeds[(fingers[b], s)] for s in corpus[fingers[b]]]))
            for s in corpus[fingers[b]]:
                s_mat = embeds[(fingers[b], s)] @ ga.T
                impostor_g.extend(s_mat.max(axis=1).tolist())
            for s in corpus[fingers[a]]:
                s_mat = embeds[(fingers[a], s)] @ gb.T
                impostor_g.extend(s_mat.max(axis=1).tolist())
    gg, ig = np.array(genuing_g), np.array(impostor_g)
    if len(ig) > len(gg) * 2:
        sel = rng.choice(len(ig), len(gg) * 2, replace=False)
        ig = ig[sel]
    print(f"\ngallery-best (8 stored frames): genuine n={len(gg)} "
          f"impostor n={len(ig)}")
    print(f"  genuine mean {gg.mean():.4f}   impostor mean {ig.mean():.4f}")
    print(f"  d' = {dprime(gg, ig):.3f}   EER = {eer(gg, ig)[0]:.4f}")


if __name__ == "__main__":
    main()
