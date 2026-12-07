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
it deliberately, not by default.

Class identity: <part>_<subject>_<slot> — DEVICE is deliberately EXCLUDED.
In 302d each subject's finger was captured 2-3 times on DIFFERENT auxiliary
devices (1978 of 2000 labels span >=2 of K/L/M/P), so one class becomes a
CROSS-SENSOR same-finger pair: the domain-robustness signal we need. Including
the device would yield ~4800 singleton classes — zero same-class pairs, so
episodic CE would have nothing to learn from.

Labels are taken from filenames. errata.txt (downloaded with the archive)
lists known mislabels/swaps; subjects it names are EXCLUDED rather than
trusted, because a wrong same-class label actively teaches the model that
two different fingers are one finger.

Local only: zips and extracts live under training/datasets/ (gitignored, and
enforced by tools/check-no-biometrics.sh + the CI privacy-guard job).

usage (library):  from load_sd302 import load_sd302_pool
usage (inspect):   python3 training/load_sd302.py [--roll]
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


def sd302_files(sd302_dir, want=("aux",)):
    """(path, part, device, subject, slot) for each image-bearing PNG.
    `want` selects parts: 'aux' == 302d plain, 'roll' == 302a rolled."""
    part_of = {"aux": "302d", "roll": "302a"}
    for sub in want:
        root = os.path.join(sd302_dir, sub)
        if not os.path.isdir(root):
            continue
        for dirpath, _, names in os.walk(root):
            for n in sorted(names):
                if not n.endswith(".png"):
                    continue
                stem = n[:-4]
                fields = stem.split("_")
                if len(fields) < 3 or not fields[0].isdigit():
                    continue                       # VERSION_*/checksum_* files
                subject, device, slot = fields[0], fields[1], fields[-1]
                yield (os.path.join(dirpath, n), part_of[sub],
                       device, subject, slot)


def load_sd302_pool(datasets_dir, want=("aux",), exclude_errata=True):
    """[(finger_id, PIL.Image L)] with finger_id = <part>_<subject>_<slot>.
    See the module docstring for why the device is not part of the label."""
    bad = (errata_subjects(datasets_dir) if exclude_errata else set())
    pool = []
    for path, part, _device, subject, slot in sd302_files(
            os.path.join(datasets_dir, "sd302"), want):
        if subject in bad:
            continue
        pool.append((f"{part}_{subject}_{slot}", Image.open(path).convert("L")))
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
    args = ap.parse_args()

    want = ("aux", "roll") if args.roll else ("aux",)
    pool = load_sd302_pool(args.datasets, want)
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
