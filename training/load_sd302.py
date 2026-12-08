#!/usr/bin/env python3
"""load_sd302.py — NIST SD 302 pool loader for the EH577 training pipeline.

Composes with the FVC set-B path in train.py using the SAME contract:
  pool      = [(finger_id, PIL.Image L), ...]
  anchors   = {(finger_id, print_idx): (x, y)}   (simulate_crops.finger_anchors)
so both sources concatenate without special-casing (issue #10: pretraining
scale — ~2000 distinct finger labels vs ~104 FVC set-B fingers).

Source choice: 302d (auxiliary PLAIN impressions, 4 devices, 500 ppi) is the
closest public analog to an EH577 contact-platen press and needs NO roll
segmentation. 302a (challenger ROLL) is supported but covers nail-to-nail
area, so each crop lands on more anatomy than a platen press shows; enable
it deliberately, not by default. 302b (BASELINE: U/V high-quality ROLL +
R/S slap plates pre-SEGMENTED into 10 fingers) is enabled with the on-disk
name 'baseline'; its segmented slaps are the same no-segmentation shape as
302d. Parts 302e are latent impressions at 1200 ppi (masked/unmasked/enhanced
variants of one scan); 302f..302i are finger PHOTOGRAPHS and NIST
intermediate formats (.irr/.lffs/.comp), not platen impressions.

MEASURED STRUCTURE OF SD 302 (measure_labels.py; drives every choice below):
  * A finger has NO SAME-DEVICE REPEAT PRESS ANYWHERE in the corpus. Every
    same-device image pair of one finger is the SAME physical scan re-rendered
    (U@500ppi vs U@1000ppi measured Pearson 0.978; raw slap plate vs its
    segmented crop is the same scan). So device-scoped classes have ZERO
    same-class pairs.
  * Every real same-class pair is CROSS-DEVICE, and cross-device same-finger
    correlation (0.227) is LOWER than different-finger same-device
    correlation (0.319) — the negative control is EASIER than the positive. That
    is why training on SD 302 measured as a regression (issue #10), and it is
    the opposite of FVC set-B, where each finger class is 8 impressions from
    ONE scanner database (all pairs intra-device).
  * So SD 302 is scale, not matchability. It cannot substitute for the intra-
    device repeats a platen authentication task needs.

Class identity default: <part>_<subject>_<slot> — DEVICE EXCLUDED, because
including it gives zero same-class pairs (see above); excluding it gives 2-3
impressions per class in 302d. `label="device"` is provided to measure the
label-free-augmentation variant (SD images as variety + negatives only).

DERIVED-DUPLICATE GUARD (mandatory, `drop_derived`): keep one impression per
(part, device, subject, slot), preferring the LOWEST-resolution copy — it
matches the EH577 platen scale (measure_scale.py: ~7 px ridge period; a 1000
ppi 302b roll is ~14 px), costs less memory, and the higher-dpi copy is the
same scan, so keeping it would only leak. Without the guard, same-class
statistics are inflated by free copies.

Labels are taken from filenames. errata.txt (downloaded with the archive)
lists known mislabels/swaps; subjects it names are EXCLUDED rather than
trusted, because a wrong same-class label actively teaches the model that
two different fingers are one finger.

Local only: zips and extracts live under training/datasets/ (gitignored, and
enforced by tools/check-no-biometrics.sh + the CI privacy-guard job).

usage (library):  from load_sd302 import load_sd302_pool
usage (inspect):   python3 training/load_sd302.py [--roll] [--baseline]
"""
import os
import re

from PIL import Image

ERRATA_NAME = "errata.txt"
# errata bullets name a subject id (0-prefixed 8 digits) and sometimes a
# device/finger slot; we resolve only the subject id and drop that subject
# whole — guessing which slot the note meant risks mislabeling, not removing.
_ERRATA_ID = re.compile(r"^\s*\*\s*(0\d{7})")


def errata_subjects(datasets_dir):
    """Subject ids named in SD 302 errata (known mislabels/swaps)."""
    path = os.path.join(datasets_dir, "sd302", ERRATA_NAME)
    bad = set()
    if not os.path.isfile(path):
        return bad
    for line in open(path, errors="replace"):
        m = _ERRATA_ID.match(line)
        if m:
            bad.add(m.group(1))
    return bad


# directory names under training/datasets/sd302/ -> dataset part id
PART_OF = {"aux": "302d", "roll": "302a", "baseline": "302b"}


def sd302_files(sd302_dir, want=("aux",)):
    """(path, part, device, subject, slot, pixels) for each image-bearing PNG.
    `want` selects parts by on-disk directory name: 'aux' == 302d plain,
    'roll' == 302a rolled, 'baseline' == 302b (rolls + segmented slaps).
    Raw (unsegmented) slap plates are skipped: they are the parent scan of
    the segmented crops, and their filename slot (13/14/15) is a plate index,
    not a finger id, so keeping both would be leakage AND a wrong label."""
    for sub in want:
        root = os.path.join(sd302_dir, sub)
        if not os.path.isdir(root):
            continue
        for dirpath, _, names in os.walk(root):
            if os.path.basename(dirpath) != "png":
                continue                     # checksum manifests live beside png/
            # The DIRECTORY carries the capture kind: .../roll/png, .../plain/png,
            # .../slap/png (raw plate) and .../slap-segmented/png (one finger
            # per image, slot id in the filename). The FILENAME does not: a
            # segmented crop is named e.g. 00002372_R_1000_slap_10.png, so
            # filtering on the NAME would drop every segmented slap.
            kind = os.path.basename(os.path.dirname(dirpath))
            if kind == "slap":
                continue                     # raw plate: parent scan of the
                # segmented crops, and its slot (13/14/15) is a PLATE index, not
                # a finger id -- keeping both would be leakage AND a wrong label.
            for n in sorted(names):
                if not n.endswith(".png"):
                    continue
                stem = n[:-4]
                fields = stem.split("_")
                if len(fields) < 3 or not fields[0].isdigit():
                    continue                       # VERSION_*/checksum_* files
                subject, device, slot = fields[0], fields[1], fields[-1]
                px = Image.open(os.path.join(dirpath, n)).size
                yield (os.path.join(dirpath, n), PART_OF[sub], device, subject,
                       slot, px[0] * px[1])


def load_sd302_pool(datasets_dir, want=("aux",), exclude_errata=True,
                    drop_derived=True, report=None, label="part"):
    """[(finger_id, PIL.Image L)]. `label` picks the class id scheme:
      'part'   -> <part>_<subject>_<slot>   (default; see why, above)
      'device' -> <part>_<device>_<subject>_<slot>
                 One capture condition per class. Measured on every part of
                 SD 302 this gives ZERO SD same-class pairs (an impression is
                 unique per device capture -- see measure_labels.py), so SD
                 images act as batch variety and negatives only: label-free
                 augmentation, not contrastive signal.
    See the module docstring for why 'part' is the default and what each
    scheme costs."""
    if label == "part":
        fmt = lambda p, d, s, k: f"{p}_{s}_{k}"
    elif label == "device":
        fmt = lambda p, d, s, k: f"{p}_{d}_{s}_{k}"
    else:
        raise ValueError(f"unknown label scheme: {label!r}")
    bad = (errata_subjects(datasets_dir) if exclude_errata else set())
    rows = []                       # (part, device, subject, slot, px, path)
    for path, part, device, subject, slot, px in sd302_files(
            os.path.join(datasets_dir, "sd302"), want):
        if subject in bad:
            continue
        rows.append((part, device, subject, slot, px, path))

    dropped = 0
    picked = []
    if drop_derived:
        by_key = {}                 # (part,device,subject,slot) -> best (px, path)
        for part, device, subject, slot, px, path in rows:
            key = (part, device, subject, slot)
            if key in by_key:
                dropped += 1
                # Keep the LOWEST-resolution copy of a duplicated scan:
                #  - it matches the EH577 platen scale (measure_scale.py:
                #    ~7 px ridge period; a 1000 ppi 302b roll is ~14 px)
                #  - it costs less memory
                #  - the high-dpi copy is the SAME physical scan (corr 0.978),
                #    so keeping it would only leak.
                if px < by_key[key][0]:
                    by_key[key] = (px, path)
            else:
                by_key[key] = (px, path)
        picked = [(k[0], k[1], k[2], k[3], v[1]) for k, v in by_key.items()]
    else:
        picked = [(p, d, s, sl, path) for p, d, s, sl, _px, path in rows]

    pool = [(fmt(part, device, subject, slot), Image.open(path).convert("L"))
            for part, device, subject, slot, path in picked]
    if report is not None:
        report["dropped_derived"] = dropped
    return pool


def label_histogram(pool):
    """impressions-per-class histogram — a class with 1 image contributes no
    same-class pair, so this is the first thing to check after any relabel."""
    from collections import Counter
    c = Counter()
    for finger, _ in pool:
        c[finger] += 1
    return dict(sorted(Counter(c.values()).items()))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--roll", action="store_true",
                    help="include SD 302a rolled images")
    ap.add_argument("--baseline", action="store_true",
                    help="include SD 302b baseline images (rolls + segmented "
                         "slaps)")
    args = ap.parse_args()

    want = ["aux"]
    if args.roll:
        want.append("roll")
    if args.baseline:
        want.append("baseline")
    rep = {}
    pool = load_sd302_pool(args.datasets, tuple(want), report=rep)
    hist = label_histogram(pool)
    classes = sum(hist.values())
    singles = hist.get(1, 0)
    print(f"{len(pool)} impressions | {classes} distinct finger labels")
    print(f"impressions/label histogram: {hist}")
    print(f"single-image labels (no same-class pair): {singles}")
    sizes = {}
    for _, im in pool[:800]:
        sizes[im.size] = sizes.get(im.size, 0) + 1
    print(f"image sizes (w,h): {len(sizes)} distinct; "
          f"smallest {min(sizes)} largest {max(sizes)}")
