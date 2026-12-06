# EH577 open-matcher corpus evaluation — measured results

*Generated from a local corpus (360 gated frames: 3 fingers × 4 sessions × 30
frames, captured 2026-12-06 with `tools/capture_frames`). This file contains
only score statistics — no biometric data. Reproduce with `tools/score_poc`
+ `eval/corpus_eval.py` (see README).*

## 1. Band sweep (slide-pair protocol, 500 pairs/cell)

`eval/corpus_eval.py --sweep 8,12,16,24,32,48 --max-pairs 500`:

| band | EER | d′(cross) | MATCH_TH@FRR1% | FAR at it |
|---|---|---|---|---|
| 8  | 0.3620 | 0.183 | 0.27 | 1.0000 |
| 12 | 0.3615 | 0.150 | 0.23 | 1.0000 |
| 16 | 0.3695 | 0.106 | 0.19 | 1.0000 |
| 24 | 0.3020 | 0.552 | 0.16 | 1.0000 |
| 32 | 0.3195 | 0.434 | 0.13 | 1.0000 |
| 48 | 0.3140 | 0.370 | 0.09 | 1.0000 |

No band yields a usable operating point (FAR@FRR≤1% = 1.0 everywhere). Band
24 maximizes separation but EER stays ≈30% — near chance.

**Flatten control**: flatten-off does not change the cross-press picture
(see the generated sweep's control section); flattening matters for
enroll-normalization, not for the cross-press failure mode.

## 2. Press-structure analysis (the decisive measurement)

The corpus was captured as continuous sliding holds, so pair overlap
depends on time-delta. Scoring with the **driver defaults** (band 48,
rotations ±18°, flatten on):

| regime | genuine | impostor | d′ | notes |
|---|---|---|---|---|
| **within-press** (frames ≤2 apart, same hold) | mean **0.779**, std 0.180 | mean **0.120**, std 0.016 | **5.17** | `MATCH_TH=0.55`: FAR 0.0000, FRR 0.11 |
| **near-duplicate** (≤4 apart) | mean **0.818** | 0.120 | — | `DUP_TH=0.55` correctly gates enroll dups |
| **cross-press** (session-start frames, same finger) | mean **0.125**, std 0.028 | mean **0.116**, std 0.013 | **0.38** | no separating threshold exists |
| sanity: frame vs itself | 1.000 | — | — | pipeline verified |

Interpretation:

- **Within-press** (duplicate detection at enroll): works robustly. The
  current `DUP_TH`/`MATCH_TH` defaults are valid *in this regime only*.
- **Cross-press** (fresh finger placement, the actual authentication
  event): BLPOC peak distributions for genuine and impostor are
  statistically indistinguishable (d′ 0.38, EER ≈30%). **No threshold can
  be calibrated.** Any threshold low enough to accept a genuine fresh
  press accepts every impostor.

This measured result matches the vendor-matcher evaluation this design was
inherited from (cross-session EER ~35–38%): the corpus, the harness, and
the driver path agree. The open BLPOC baseline is confirmed to be
plumbing-only; cross-press matching requires the deep-descriptor backend
(issue #4).

## 3. Consequences for thresholds (issue #2 scope)

- `EH577_OPEN_DUP_TH` (0.55) — **measured**: FAR 0.0000 / FRR 0.11 on
  within-press pairs. Keep. Env override stays.
- `EH577_OPEN_MATCH_TH` (0.50) — **cannot be corpus-calibrated for
  authentication**: cross-press genuine/impostor overlap is total. Kept at
  0.50 as a within-press sanity gate; the driver must be documented as
  *not authentication-grade* until #4 lands.
- Band stays 48 (band 24's d′ edge is within noise of near-chance EER and
  not worth a deviation from the driver's default).

## 4. Reproducing

```sh
cc -O2 -I matchers -o tools/score_poc tools/score_poc.c matchers/poc_match.c -lm
python3 eval/corpus_eval.py --corpus captures --sweep 8,12,16,24,32,48 \
        --max-pairs 500 --out eval/report.md
python3 eval/corpus_eval.py --selftest
```

The harness is deterministic (stride sampling, stable ordering); only the
corpus itself changes results.
