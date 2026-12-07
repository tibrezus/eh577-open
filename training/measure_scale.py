#!/usr/bin/env python3
"""measure_scale.py — is a training crop the same PHYSICAL window as a press?

The EH577 gives 70x57 px of unknown dpi; public prints are 500 ppi. If a
70x57 crop of a 500-ppi print (3.6 mm) is much smaller than what one EH577
press actually shows, the model learns small-window texture instead of
press structure, and cross-press scores saturate for structural reasons.

Ridge period is the ruler: it is ~0.4-0.6 mm on real fingers at ANY dpi,
so measuring ridge period in px on real corpus frames vs on candidate
training crops pins down the sensor's effective scale without knowing its
dpi. Method: along the local ridge-normal direction, the intensity profile
is quasi-periodic; take the dominant spatial frequency (period in px) from
a 1D FFT of many 128-long sample profiles and take the modal period.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))


def modal_ridge_period(profiles, min_px=1.6, max_px=40.0):
    """profile: list of 1D float arrays sampled across ridges. Returns modal
    period in px (None if no coherent periodicity)."""
    periods = []
    for p in profiles:
        p = p - p.mean()
        if np.std(p) < 4:              # flat: no ridges to measure
            continue
        n = len(p)
        f = np.abs(np.fft.rfftfreq(n, d=1.0))
        mag = np.abs(np.fft.rfft(p))
        with np.errstate(divide="ignore", invalid="ignore"):
            per = np.where(f > 0, 1.0 / f, np.inf)
        ok = (per > min_px) & (per < max_px)
        if not ok.any():
            continue
        # strongest harmonic inside the plausible ridge band
        m = np.where(ok, mag, 0.0)
        periods.append(float(per[int(np.argmax(m))]))
    if not periods:
        return None
    periods = np.array(sorted(periods))
    # median of the modal cluster (robust to a few noise picks)
    return float(np.median(periods))


def sample_profiles(img, n_prof=40, n=96, rng=None):
    """Straight-line profiles at several angles; a profile crossing ridges
    at an angle only lengthens the period, the median over angles finds the
    shortest (near-normal) crossings."""
    h, w = img.shape[:2]
    rng = rng or np.random.default_rng(0)
    out = []
    for _ in range(n_prof):
        ang = rng.uniform(0, np.pi)
        y0, x0 = rng.integers(8, h - 8), rng.integers(8, w - 8)
        dy, dx = np.sin(ang), np.cos(ang)
        ys = np.clip((y0 + dy * np.arange(n)).astype(int), 0, h - 1)
        xs = np.clip((x0 + dx * np.arange(n)).astype(int), 0, w - 1)
        out.append(img[ys, xs].astype(np.float64))
    return out


def report(name, images):
    profiles = []
    for img in images:
        profiles.extend(sample_profiles(img))
    per = modal_ridge_period(profiles)
    print(f"{name:38s} modal ridge period = "
          f"{per if per is None else round(per, 2)} px")
    return per


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", default="captures")
    ap.add_argument("--datasets", default="training/datasets")
    ap.add_argument("--frames", type=int, default=60)
    args = ap.parse_args()

    from simulate_crops import flatten, simulate_crop, load_fvc_pool, finger_anchors

    # 1) real EH577 frames (flattened, as the driver stores them)
    real = []
    for name in sorted(os.listdir(args.corpus)):
        d = os.path.join(args.corpus, name)
        if "-s" not in name or not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d))[:args.frames // 4]:
            if f.endswith(".pgm"):
                raw = open(os.path.join(d, f), "rb").read()
                px = np.frombuffer(raw[raw.index(b"255\n") + 4:],
                                   dtype=np.uint8).reshape(57, 70)
                real.append(flatten(px))
    p_real = report("REAL EH577 press (70x57 frame)", real)

    # 2) FVC set-B crops as the current pipeline makes them
    pool = load_fvc_pool(args.datasets)
    cents = finger_anchors(pool)
    rng = np.random.default_rng(3)
    crops = [simulate_crop(im, rng, cents[(finger, i)])
             for i, (finger, im) in enumerate(pool[:40])]
    p_fvc = report("TRAIN crop from FVC set-B", crops)

    # 3) SD 302d images, native (full impression) and as a plain 70x57 crop
    try:
        from load_sd302 import load_sd302_pool
        s302 = load_sd302_pool(os.path.abspath(args.datasets))
    except Exception as ex:                       # pragma: no cover
        print(f"SD302 pool unavailable: {ex}")
        s302 = []
    if s302:
        nat = [np.asarray(im) for _, im in s302[:40]]
        p_full = report("SD302d full impression (native)", nat)
        if p_full:
            print(f"   SD302d is 500 ppi -> ridge period "
                  f"{p_full * 0.0508:.3f} mm (expect 0.4-0.6 mm)")
        c302 = [simulate_crop(im, rng, None) for _, im in s302[:40]]
        report("TRAIN crop from SD302d (unscaled path)", c302)

    if p_real and p_fvc:
        ratio = p_fvc / p_real
        print(f"\ncrop/real ridge-period ratio: {ratio:.2f}x "
              f"-> {'MATCHES, crops are a valid physical window' if 0.6 < ratio < 1.7 else 'MISMATCH: crop window is off-scale'}")


if __name__ == "__main__":
    main()
