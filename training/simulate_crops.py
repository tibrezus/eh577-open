#!/usr/bin/env python3
"""simulate_crops.py — EH577 domain-gap bridge.

Turns 500dpi public fingerprint images (FVC set-B) into synthetic 70x57
frames that mimic the EH577's capacitive capture, so a matcher can be
pretrained on public data and fine-tuned on the small local corpus.

Why crops work: the EH577 is ~508dpi over 70x57 px (~3.5x2.9 mm, 6-8
ridges); FVC is 500dpi, so a same-size crop is the sensor's field of
view up to a ~1.6% scale factor.

The distortions below are calibrated against the measured corpus stats
(eval/report.md, docs/corpus.md):
  - global gain/DC drift        -> session mean ramps 15..176
  - smooth pressure gradient    -> flatten_frame exists for this
  - rotation +-18 deg           -> driver's rotation search range
  - blur / contact quality      -> skin moisture variation
  - gaussian noise + clipping   -> capacitive array noise
  - highlight patches           -> observed saturation 0..20%

Output: flattened (poc_flatten-equivalent) uint8 crops = the exact
input the deployed matcher sees. Finger identity is preserved so
metric learning can mine pairs/triplets.

stdlib + numpy + PIL only (training-side tooling, never in CI).
"""
import argparse
import os
import random
import sys
import zipfile

import numpy as np
from PIL import Image, ImageFilter

FRAME_W, FRAME_H = 70, 57
FLATTEN_WIN = 9  # match POC_FLATTEN_WIN in matchers/poc_match.c


def load_pool(datasets_dir, want_sd302=True):
    """[(finger_id, PIL.Image L)] from FVC set-B and, when present, SD 302
    (see load_sd302 for why SD 302 class ids exclude the capture device)."""
    pool = load_fvc_pool(datasets_dir)
    if want_sd302:
        try:
            from load_sd302 import load_sd302_pool
            pool = pool + load_sd302_pool(datasets_dir)
        except ImportError:
            pass
    return pool


def load_fvc_pool(datasets_dir):
    """Extract FVC set-B zips -> [(finger_id, PIL.Image L), ...]."""
    pool = []
    for z in sorted(os.listdir(datasets_dir)):
        if not z.endswith(".zip") or not z.startswith("FVC"):
            continue
        tag = z[:-4]
        out = os.path.join(datasets_dir, tag.lower())
        if not os.path.isdir(out):
            with zipfile.ZipFile(os.path.join(datasets_dir, z)) as f:
                f.extractall(out)
        for name in sorted(os.listdir(out)):
            if not name.endswith(".tif"):
                continue
            finger = f"{tag.lower()}_{name[:3]}"   # e.g. fvc2000db2b_101
            im = Image.open(os.path.join(out, name)).convert("L")
            pool.append((finger, im))
    return pool


def finger_anchors(pool):
    """Per-print foreground centroid, for anatomically-anchored crops.
    Returns {(finger, print_idx): (cx, cy)} with a center fallback for
    nearly-empty prints."""
    cents = {}
    for i, (f, im) in enumerate(pool):
        a = np.asarray(im, dtype=np.float32)
        fg = a < 200                                  # ridge/valley vs white bg
        ys, xs = np.nonzero(fg)
        if len(xs) < 500:                             # nearly empty print
            cents[(f, i)] = (im.size[0] / 2, im.size[1] / 2)
        else:
            cents[(f, i)] = (float(xs.mean()), float(ys.mean()))
    return cents


def flatten(img):
    """poc_flatten equivalent: subtract 9x9 local window mean, recenter 128.
    Vectorized and bit-exact to matchers/poc_match.c: clamped window
    coordinates gathered from the integral image; C-style truncation."""
    h, w = img.shape
    r2 = FLATTEN_WIN // 2
    ii = np.zeros((h + 1, w + 1), dtype=np.int64)
    ii[1:, 1:] = np.cumsum(np.cumsum(img.astype(np.int64), axis=0), axis=1)
    ys = np.arange(h); xs = np.arange(w)
    y0 = np.clip(ys - r2, 0, h)[:, None]
    y1 = np.clip(ys + r2 + 1, 0, h)[:, None]
    x0 = np.clip(xs - r2, 0, w)[None, :]
    x1 = np.clip(xs + r2 + 1, 0, w)[None, :]
    s = ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0]
    area = (y1 - y0) * (x1 - x0)
    mean = np.trunc(s / area).astype(np.int64)   # C (int)(long/long) truncates
    return np.clip(128 + img.astype(np.int64) - mean, 0, 255).astype(np.uint8)


def simulate_crop(im, rng, print_centroid=None):
    """One synthetic EH577 frame from a full-size print.

    print_centroid: this print's foreground centroid — using it as the crop
    center models the real regime where every press lands center-biased on
    the same anatomical region (vs random crops, which often share no ridge
    area across impressions and make same-finger pairs unmatchable)."""
    w, h = im.size
    # need room for rotation: grow the crop box, rotate the region, center-crop
    crop_w = int(FRAME_W * 1.45)
    crop_h = int(FRAME_H * 1.45)
    if w < crop_w or h < crop_h:
        # scale small images up so the crop always fits
        scale = max(crop_w / w, crop_h / h)
        im = im.resize((int(w * scale) + 1, int(h * scale) + 1),
                       Image.BILINEAR)
        w, h = im.size
    x0 = rng.randint(0, w - crop_w)
    y0 = rng.randint(0, h - crop_h)
    if print_centroid is not None:
        jx = rng.uniform(-12, 12)
        jy = rng.uniform(-12, 12)
        x0 = int(min(max(print_centroid[0] - crop_w / 2 + jx, 0), w - crop_w))
        y0 = int(min(max(print_centroid[1] - crop_h / 2 + jy, 0), h - crop_h))
    region = im.crop((x0, y0, x0 + crop_w, y0 + crop_h))
    theta = rng.uniform(-18, 18)
    region = region.rotate(theta, resample=Image.BILINEAR, fillcolor=128)
    rw, rh = region.size
    cx, cy = rw // 2, rh // 2
    reg = np.asarray(region, dtype=np.float32)[
        cy - FRAME_H // 2: cy - FRAME_H // 2 + FRAME_H,
        cx - FRAME_W // 2: cx - FRAME_W // 2 + FRAME_W,
    ]

    # pressure/contact simulation in the RAW (unflattened) domain
    gain = rng.uniform(0.6, 1.4)                    # analog gain drift
    dc = rng.uniform(-40, 40)                       # session DC ramp
    reg = reg * gain + dc

    # smooth pressure gradient (uneven press) — what flattening removes
    gy, gx = np.mgrid[0:FRAME_H, 0:FRAME_W].astype(np.float32)
    gy /= FRAME_H; gx /= FRAME_W
    amp = rng.uniform(0, 70)
    ang = rng.uniform(0, 2 * np.pi)
    grad = amp * (np.cos(ang) * gx + np.sin(ang) * gy - 0.5)
    reg = reg + grad

    # contact quality: blur + noise
    if rng.random() < 0.7:
        pil = Image.fromarray(np.clip(reg, 0, 255).astype(np.uint8))
        pil = pil.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.2)))
        reg = np.asarray(pil, dtype=np.float32)
    reg = reg + np.random.normal(0, rng.uniform(4, 10), reg.shape)

    # occasional dark/analog-half-warmed state (observed mean 20-60)
    if rng.random() < 0.15:
        reg = reg * rng.uniform(0.25, 0.5)

    reg = np.clip(reg, 0, 255).astype(np.uint8)
    return flatten(reg)  # deployment sees flattened frames only


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--out", default=None, help="write .npy crops here")
    ap.add_argument("--count", type=int, default=0,
                    help="if >0 with --out: emit N (crop, finger) pairs")
    ap.add_argument("--preview", type=int, default=3,
                    help="print N ASCII previews to stdout")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    pool = load_fvc_pool(args.datasets)
    fingers = sorted({f for f, _ in pool})
    print(f"pool: {len(pool)} prints, {len(fingers)} fingers "
          f"(x8 impressions each)", file=sys.stderr)

    for i in range(args.preview):
        finger, im = pool[rng.randrange(len(pool))]
        crop = simulate_crop(im, rng)
        print(f"\n--- {finger} mean={crop.mean():.0f} std={crop.std():.0f} ---")
        chars = " .:-=+*#%@"
        for y in range(6, 50, 4):
            print("".join(chars[int(crop[y, x]) * len(chars) // 256]
                          for x in range(2, 68, 2)))

    if args.out and args.count > 0:
        crops = np.zeros((args.count, FRAME_H, FRAME_W), dtype=np.uint8)
        labels = []
        for i in range(args.count):
            finger, im = pool[rng.randrange(len(pool))]
            crops[i] = simulate_crop(im, rng)
            labels.append(fingers.index(finger))
        np.save(args.out, crops)
        with open(args.out.replace(".npy", "_labels.npy"), "wb") as f:
            np.save(f, np.array(labels, dtype=np.int32))
        print(f"wrote {args.count} crops -> {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
