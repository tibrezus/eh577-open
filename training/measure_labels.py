#!/usr/bin/env python3
"""measure_labels.py — which SD 302 label scheme is even trainable?

The pool contract (load_sd302) gives one class id per finger. SD 302's own
structure (issue #10) makes the choice consequential, so measure it BEFORE
training on the source.

Schemes compared (see the lambdas):

  identity=<subject>_<slot>    same finger across capture conditions
  part=<part>_<subject>_<slot> current default (part = 302a/302b/302d)
  device=<part>_<device>_<subject>_<slot>   one capture condition per class

For each scheme the pair population of the pool is partitioned EXACTLY
(combinatorics over per-class sizes -- NOT sampling: with ~10^4 classes a
random pair lands in the informative buckets about 1 in 10^4 times):

  same-label   pairs        what CE can pull together. Zero -> nothing to learn
  wrong-negative pairs      SAME (subject, slot), DIFFERENT label: CE actively
                                  pushes the same finger apart. Measured as a
                                  real regression on SD 302 (d' 0.96 -> 0.42).
  duplicate-scan pairs      SAME (part, device, subject, slot): the SAME
                                  physical scan, re-rendered at another dpi.
                                  Measured Pearson 0.978 for U@500ppi vs
                                  U@1000ppi, so counting them as an
                                  independent same-class pair is leakage.
                          -> load_sd302 drops these; run this tool with the
                          SAME dedupe switch to see the effect.
  other-finger pairs        the intended negatives.

usage: python3 training/measure_labels.py [--datasets DIR]
                [--parts aux,baseline,roll] [--keep-duplicates]
"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(__file__))
from load_sd302 import errata_subjects, sd302_files  # noqa: E402

SCHEMES = {
    "identity": lambda p, d, s, k: f"{s}_{k}",          # ignore capture cond.
    "part": lambda p, d, s, k: f"{p}_{s}_{k}",           # current default
    "device": lambda p, d, s, k: f"{p}_{d}_{s}_{k}",     # one condition/class
}


def n2(n):
    return n * (n - 1) // 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=os.path.join(
        os.path.dirname(__file__), "datasets"))
    ap.add_argument("--parts", default="aux,baseline,roll",
                    help="comma list: aux=302d baseline=302b roll=302a")
    ap.add_argument("--keep-duplicates", action="store_true",
                    help="do NOT drop same-scan re-renders (shows the leakage "
                         "a missing guard would add)")
    args = ap.parse_args()

    want = tuple(x for x in args.parts.split(",") if x)
    bad = errata_subjects(args.datasets)
    rows = []                       # (part, device, subject, slot)
    best = {}                       # scan key -> lowest resolution seen
    dropped = 0
    for _path, part, device, subject, slot, px in sd302_files(
            os.path.join(args.datasets, "sd302"), want):
        if subject in bad:
            continue
        if not args.keep_duplicates:
            key = (part, device, subject, slot)
            if key in best:
                dropped += 1
                continue
            best[key] = px
            rows.append((part, device, subject, slot))
        else:
            rows.append((part, device, subject, slot))

    print(f"pool: {len(rows)} impressions"
          + (f", same-scan duplicates dropped: {dropped}" if dropped else ""))

    for name, fn in SCHEMES.items():
        lab = Counter()            # label -> impressions
        ident = Counter()          # (subject, slot) -> impressions
        scan = Counter()           # (part, device, subject, slot) -> images
        labid = Counter()          # (label, subject-slot) -> impressions
        for r in rows:
            p, d, s, k = r
            lab[fn(*r)] += 1
            ident[(s, k)] += 1
            scan[r] += 1
            labid[(fn(*r), (s, k))] += 1

        same = sum(n2(v) for v in lab.values())
        dup = sum(n2(v) for v in scan.values())
        # same identity, different label = total identity pairs - pairs inside
        # one label
        ident_pairs = sum(n2(v) for v in ident.values())
        inside = sum(n2(v) for v in labid.values())
        wrong_neg = ident_pairs - inside
        # duplicate scans are a SUBSET of same-label pairs (a scan key never
        # spans two labels), so report the usable remainder separately.
        total_pairs = n2(len(rows))
        other = total_pairs - same - wrong_neg
        print(f"\n  {name}")
        print(f"    classes                 {len(lab):6d}")
        print(f"    per-class impressions   {dict(sorted(Counter(lab.values()).items()))}")
        print(f"    same-label pairs        {same:9d}"
              f"   (of them duplicate-scan: {dup:9d})")
        print(f"    wrong-negative pairs    {wrong_neg:9d}"
              "   <- same finger, pushed apart")
        print(f"    other-finger pairs      {other:9d}")
        if not same:
            print("    => UNTRAINABLE as contrastive data: no same-class pair."
                  " Fine-tune/CE has nothing to anchor on.")
        if same and wrong_neg and wrong_neg > same:
            print(f"    => HARMFUL: {wrong_neg/same:.1f}x more same-finger pairs"
                  " are labelled different than labelled the same.")


if __name__ == "__main__":
    main()
