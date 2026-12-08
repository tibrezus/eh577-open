# Matcher roadmap: from BLPOC baseline to a security-grade open matcher

The EH577's 70×57 px frame (**~3–4 ridges** — measured by
`training/measure_scale.py`; an earlier draft of this file guessed 6–8 and
was wrong, see the domain-gap note below) is below the usable
range of every generic open matcher tested against it. Numbers marked
**[measured]** come from our own 360-frame corpus (3 fingers × 4 sessions,
2026-12-06) via `eval/corpus_eval.py` — see `eval/report.md`. Other numbers
are from OMGrant's published evaluation methodology
([matcher-evaluation.md](https://github.com/OMGrant/eh577-libfprint/blob/main/docs/matcher-evaluation.md));
reproduce them on your own corpus with `tools/capture_frames`.

## Where the baseline stands

| Matcher | rank-1 (3 fingers, chance 33%) | EER (cross-session) | verdict |
|---|---|---|---|
| POC/BLPOC (`matcher_poc.c`) | 66% | ~35–38% inherited / **30–37% [measured]** | real signal, **not usable for security** |
| SIGFM/SIFT | 23–42% (≈ chance) | ~50% | no discriminative power here |
| NBIS/BOZORTH3 | — | — | not viable (too few minutiae) |
| vendor engine | works | unaudited | what we're replacing |

**[measured]** Same-press BLPOC is deceptively good (within-press genuine
0.78 vs impostor 0.12, d′ = 5.2 — enroll duplicate detection is solid).
The collapse is **cross-press**: session-start frames of the same finger
correlate no better than impostors (0.125 vs 0.116, d′ = 0.4, EER ≈ 30%,
FAR@FRR1% = 1.0). No threshold fixes this; band sweep 8→48 confirms it
(best d′ 0.55 at band 24, still ≈ chance). `MATCH_TH` is therefore
documented as a within-press gate, not an authentication threshold.

## The plan

1. **Corpus first.** `tools/capture_frames` + multiple fingers × multiple
   sessions (separate presses). Cross-session splits are mandatory in every
   eval from here on. Frames are biometric data: local only.
2. **Fix the capture-side variance.** Normalize per-frame (CLAHE/contrast);
   add the POC rotation search to the *enroll* dedup path (currently dup-only).
   - ~~align by ridge-flow orientation field before matching~~ — **tested and
     rejected**: see below. `training/measure_align.py` searched rotation ×
     translation on cross-sensor positives and the per-frame-estimated variant
     came out WORSE than plain translation; on real EH577 frames of one finger
     the flow estimate scatters p50 23° / p90 52° because a 70 px frame holds
     3–4 ridges — too few gradient samples. The frame size is the sensor's own
     output, so this is a physical ceiling at this resolution, not a pipeline
     choice. Orientation work needs a larger/higher-resolution frame.
     Recorded in `training/STATUS.md`.
3. **Deep-descriptor backend** (`eh577_matcher.h` API, new backend):
   - Model class: fixed-length embedding (DeepPrint / FDD [arXiv:2311.18576]
     / IFViT [arXiv:2404.08237] family), cosine score on-device.
   - Domain gap: public datasets (FVC, NIST SD 301/302, IIIT-D) are full-size
     500+ dpi prints. Simulate EH577 geometry by cropping to the sensor's
     actual field of view — MEASURED: a 70 px frame spans ~3-4 ridge periods
     (~7 px period), NOT the 6-8 windows this roadmap originally guessed;
     `training/measure_scale.py` is the check. Fine-tune on real EH577
     frames for the tail — MEASURED HARMFUL at 3 fingers (see
     training/STATUS.md); do not fine-tune on a tiny corpus.
   - Deployment constraint: libfprint drivers are in-process and dependency-
     light. Embed a compact model in a small C runtime (ggml/ncnn class) —
     no ONNX/Python deps. Model file ships in-repo or via fpi-data-style
     install; inference ~ms-scale at 70×57.
   - Acceptance bar: cross-session EER ≤ 5% on a ≥3-finger, ≥4-session
     corpus before it replaces the vendor matcher in daily use; report FAR
     at fixed FRR, never a single threshold.
   - **Acceptance NOT met (issue #4 stays open).** Best measured so far,
     equal-size galleries (8 stored frames both sides — a best-of-gallery
     statistic, so unequal galleries had inflated an earlier number):
     deep descriptor d′ 0.96, EER 25.8% (equal-error threshold 0.646; at
     threshold 0.75 FAR 12.4% / FRR 38.3%). BLPOC cross-press d′ 0.40.
     Both attempts to add public pretraining scale measured negative
     (`training/STATUS.md`): SD 302 with 302d, and again with 302b — no
     part of SD 302 provides a genuine same-device repeat press, so its
     same-class pairs are all cross-sensor and score below the negative
     control. The lever that remains is a larger EH577 corpus (more fingers
     and sessions, which is the only data in hand with true intra-device
     repeats) plus the architecture items in plan step 3.
4. **Upstream path.** Once a backend clears the bar, propose `eh577` to
   upstream libfprint (capture code is already in the shape upstream expects;
   matcher choice is the discussion point).

## Honest disclaimer

The BLPOC backend exists so the whole pipeline (driver → fpi-data blob →
verify) is exercised end-to-end by unit tests and CI while the real matcher
is developed. It is NOT a secure matcher cross-session; do not use this
driver as sole auth factor yet.
