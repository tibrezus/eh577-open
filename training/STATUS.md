# Deep-descriptor training — status

Phase A+B+C+D checkpoint (issue #4). All numbers honest and reproducible:
`python3 training/train.py` then `training/export.py` then
`training/eval_real.py --corpus captures` (corpus stays local).

## What works (end-to-end pipeline proven)
- `simulate_crops.py` — EH577 domain-gap bridge: 70x57 crops of public FVC
  set-B prints (12 DBs, 120 fingers x 8 impressions, ~500 dpi) with
  gain/DC drift, pressure gradients, +-18 deg rotation, blur, noise, dark
  states; bit-exact `poc_flatten` port so training input == deployment input.
- `train.py` — episodic prototype CE (collapse-proof; batch-hard triplets
  collapsed to constant embeddings), cross-impression crops, anatomical
  centroid anchoring, cosine LR decay. ~13 s/epoch on CPU.
- `export.py` + `runtime/embed.{c,h}` — fp32 weight export and a
  dependency-free C inference runtime (446 KiB, 114K params, 8.2 ms/frame
  on a desktop CPU). Triple-consistency verified on real frames: torch,
  the numpy reference (`eval_real.py`) and the C runtime agree; C-vs-torch
  embedding cos ~0.99 (fp32 accumulation order — harmless since enroll
  and verify run in the same runtime; corpus-level metrics identical to
  noise). CI `runtime-bench` job compiles + self-checks with a synthetic
  weight blob and rejects malformed blobs.
- `matcher_embed.c` — Phase D: the backend behind `eh577_matcher.h`, blob
  version 2, stores FRAMES (re-embeddable if weights change), weights load
  once from `$EH577_OPEN_MODEL` else `/usr/local/share/eh577/embed.f32.bin`,
  fails CLOSED (never silently falls back to BLPOC). Built via
  `EH577_BACKEND=embed ./build-open.sh`; CI builds both backends against
  both libfprint refs; `tests/test_embed_matcher.c` covers mechanics only.

## Measured
| model | synthetic held-out val | real corpus 1:1 cross-press | real gallery-best (8 stored frames) |
|---|---|---|---|
| BLPOC baseline (issue #2) | — | d' 0.40, EER ~30% | n/a |
| deep descriptor v0 | d' 1.22, EER 25% | d' 0.90, EER 36% | **d' 0.96, EER 25.8%** |

Gallery-best operating point (deployment semantics, 8 stored frames):
TH 0.646 equal-error -> FAR 25.8% / FRR 25.8%; TH 0.75 -> FAR 12.4% FRR
38.3%. Acceptance bar (issue #4) is FAR<=5% at reasonable FRR: NOT MET.

Two corrections made in the same pass (both were MY harness bugs, and both
made numbers look BETTER than reality — flagged for the record):
1. numpy pooling `x[:, ::2, ::2]` kept a row torch MaxPool2d(2) drops
   (57->28->14->7); fixed to floor dims.
2. best-of-gallery is a MAX statistic, so genuine galleries of 90-120 frames
   vs impostor galleries of different sizes inflated the score. Both sides
   are now stride-sampled to the 8 frames the driver actually stores. The
   pre-fix "d' 1.99 / EER 15%" was wrong; the honest figure is d' 0.96 /
   EER 25.8%.

Duplicate gate in embedding space IS a measured win: DUP_TH 0.95 rejects
71.6% of same-session repeats while falsely calling 0.1% of cross-session
re-presses duplicates (BLPOC@0.55: 0.0% FAR but 11% FRR, and its cross-press
signal was unusable anyway).

## Measured negative result: SD 302 pretraining HURTS as ingested

NIST SD 302 arrived (issue #10) and was ingested with `training/load_sd302.py`
— 302d: 4821 impressions, **1880 distinct finger labels** from FOUR devices
(19x the ~104 FVC set-B fingers). Same episodic recipe, equal 24-epoch budget, then real-corpus gallery-best:

| pretraining source | real-corpus gallery-best (8 frames) |
|---|---|
| FVC set-B only, 24 epochs | d′ **0.80**, EER **27.5%** |
| FVC + SD 302, 24 epochs | d′ 0.42, EER 35.0% |
| SD 302 only, 24 epochs | d′ 0.43, EER 44.2% |
| (v0 as previously reported: FVC only, 30 epochs) | d′ 0.96, EER 25.8% |

At equal epoch budget, adding SD 302 costs ~0.4 d′ — not an epoch-count
artifact. `train.py --source fvc` tracks v0 closely but NOT identically (v0
ran 30 epochs; its epoch-1 line matches to 3 decimals, its final line differs:
1.22/0.2548 vs 1.20/0.2661) — an earlier draft of this file said it "reproduces
v0 exactly", which overstated it.
Validation d′ on the source itself *rose* while the real corpus *fell* — the model
learned something SD 302-shaped that does not transfer to EH577 presses.

Mechanism, now MEASURED (was a hypothesis): SD 302 contains **no same-device
repeat press of a finger anywhere in the corpus**. `training/measure_labels.py`
partitions the pair population of each part exactly (combinatorics, not sampling
— against ~10^4 classes a random informative pair occurs 1 in 10^4 draws):

* 302d: every image is unique per (device, subject, slot) → 4 821 singleton
  classes; the only same-class pairs come from merging devices (2–3 per class).
* 302b (arrived later, see below): one finger appears once per device U/V/R/S;
  the two images that DO share a device are U@500ppi and U@1000ppi — the SAME
  physical scan re-rendered, measured Pearson correlation **0.978** after
  downsampling (and a raw slap plate vs its segmented crop is likewise one scan).
* 302e: 39 960 files are exactly 4 render variants (original/enhanced ×
  masked/unmasked) of 9 990 latent scans.

So the positive class for a same-finger pair is ALWAYS cross-sensor, and it is
HARDER than the negative control: measured alignment-searched correlation
0.227 same-finger/different-sensor vs 0.319 different-finger/same-sensor.

Contrast with the source that does train: FVC set-B gives **8 impressions per
finger class, all from ONE scanner database** — every pair intra-device. That is
what a platen authentication task needs, and it is what SD 302 structurally lacks.

## SD 302b arrived — retrain still negative (issue #10, second attempt)

The missing 302b part landed on the NAS archive and was copied locally
(4.79 GB) with SHA-256 matching `manifest-full.tsv` (= NIST's declared digest).
An older local `sd302b.sha256` held a pre-download probe digest — superseded.
All 11 796 extracted files verified against NIST's per-file checksum manifests
(0 mismatches; note one manifest header says `checksum,filename`, the rest
`sha256,filename`).

| arm (equal 24-epoch budget, `--device cuda`) | real-corpus gallery-best (8 frames) |
|---|---|
| FVC set-B only (control) | d′ **0.894**, EER 26.7% |
| FVC + SD 302b, `--sd302-label part` | d′ **0.465**, EER 40.3% |

(The 1:1 cross-press columns: 0.816/37.1% vs 0.525/43.4%.) The control
reproduces the earlier FVC-only ablation (d′ 1.20, EER 0.2675 vs 0.2661 in
val-split terms), so the gap is the SD 302b data, not the instrument.

Cite these as a PAIR, not as absolute levels: the same FVC-only recipe scored
0.80/27.5% in the earlier run and 0.894/26.7% here while their val-split
metrics matched to 4 digits — checkpoint-to-checkpoint spread on a 1 080-pair
real corpus is ~0.1 d′. Comparisons are only valid WITHIN one run, which is
why both arms are always re-run together.

Two harness bugs found while ingesting, both of which had inflated results:
1. **Raw slap plates double-counted.** A segmented crop is named
   `00002372_R_1000_slap_10.png` — the FILENAME does not say "segmented", only
   the DIRECTORY does; filtering on the name silently drops every segmented
   slap, while keeping both plate and crop makes a scan and its own child a
   same-class pair. Guard added: one impression per (part, device, subject, slot),
   keeping the LOWEST-resolution copy (matches the ~7 px EH577 ridge scale; the
   1000-ppi copy is the same scan and only leaks). Without it, 302b's same-label
   pair count is 23 200 instead of 5 640.
2. **`build_batch` padded classes by re-sampling one impression**, so a class
   with < K scans produced K crops of the SAME photograph — free positives and
   a scan-instance task, not finger identity. This bit every source with 2–3
   impressions per class at K = 4, i.e. all of SD 302. Classes now contribute
   at most as many crops as they have scans (batch height ≤ p·k), and train.py
   prints the singleton-class share so a big class count is not misread as
   training data.

Screening caveat unchanged: `measure_matchability.py` scores SD 302 at −0.02
vs FVC +0.11 but cannot decide alone (raw correlation is ~0 even for FVC same-
label pairs, which train fine). The trained-model ablation above is the verdict.

Also inventoried, so the "just get more parts" idea closes: 302c is **palms**
(devices J/N/Q, upper-palm segments) — wrong anatomy; 302f is finger
**photographs** (.jpg); 302g/h/i are NIST EBTS transaction formats (.irr/.lffs
/.comp), not images. Every part of SD 302 is now measured.

Screening tool added: `training/measure_matchability.py` (alignment-searched
correlation, same-label vs different-label, reported RELATIVE to FVC). It
scores SD 302 at −0.02 vs FVC +0.11, but **cannot decide on its own** — raw
correlation is ~0 even for FVC same-label pairs, which train fine. The
trained-model ablation is the decisive test; keep it that way.

Also measured and now settled: **crop scale is not the problem**. `training/measure_scale.py`
+ a valley-spacing ruler put real EH577 presses at ~7 px ridge period and the
current crop path at 7 px too (FVC native 10 px). The roadmap's "6–8 ridge
windows" guess was never true for this sensor — a 70 px frame shows ~3–4
ridges per press — and an FFT harmonic in an earlier draft reported 19.2 px
before the second method corrected it.

### What would make a public corpus help (next attempt)
1. Align same-finger pairs by ridge-flow/orientation field (not ink centroid)
   and re-measure matchability before retraining. **TESTED and rejected** —
   see `## Orientation alignment: tested and rejected` below.
2. ~~Prefer sources whose same-finger repeats come from ONE device~~ — **measured
   false**: 302b's same-device "pairs" are dpi re-renders of one scan (corr
   0.978), and no part of SD 302 has a genuine intra-device repeat press.
   302a rolls are also one impression per device. Nothing in SD 302 provides
   intra-device repeats; that data has to come from the EH577 corpus itself or
   from a different dataset.
3. Treat cross-device pairs as *augmentation* (label-free domain randomisation)
   rather than as contrastive classes. Not yet tried; `--sd302-label device`
   is the closest knob but as implemented it is degenerate: those classes are
   singletons, and build_batch (after fix #2) gives them 1 crop each, so they
   act as variety + negatives only. Worth one run if scale is pursued again.

## Orientation alignment: tested and rejected

`training/measure_align.py` searches a rotation x translation grid on SD 302
positives vs the negative control, with the SAME grid on both classes (a
search is a MAX statistic; unequal budgets inflate whichever side searches
more — the discipline that fixed the gallery-size error earlier).

| arm | separation (same − diff) |
|---|---|
| raw | +0.019 |
| translation ±8 px | +0.101 |
| searched rotation ±60° + translation | +0.157 |
| estimated ridge flow, no search | +0.020 |
| estimated flow + translation | +0.073 |

Reading it correctly: the searched-rotation arm looks like a rescue (+0.157),
but it is a PER-PAIR max over 9 angles x the translation grid, which raises
BOTH classes (negatives go 0.102 -> 0.161) and costs gallery_size x grid per
match — not affordable in enroll/verify. The arms that decide what the
PIPELINE can do rotate each frame ONCE from a deterministic estimate, and
those are WORSE than plain translation (+0.073 < +0.101).

Why the estimator fails, measured rather than assumed: `dominant_flow` recovers
a synthetic ridge angle to within 4.5°, so the code is fine — but on REAL EH577
frames of ONE finger in ONE session the estimate scatters p50 23° / p90 52°,
across sessions 62-100°. A 57x70 frame at ~7 px ridge period holds only 3-4
ridges, too few gradient samples for a structure-tensor histogram. Canonical
rotation by that estimate therefore misrotates most frames and destroys the
correlation it was meant to repair.

Consequence: orientation canonicalisation is not available at this frame size
in EITHER direction — it does not rescue SD 302 positives, and it would also
have broken real same-finger EH577 comparisons. Any future orientation work
needs a larger/higher-resolution frame (more ridges), not a better estimator.

## Measured negative result: fine-tuning on this corpus HURTS
`finetune.py --hold index` (2 fingers trained, 1 never seen): loss
converges to 0 and held-out gallery d' goes 0.229 (pretrained baseline) ->
-0.33, EER pinned at 50%. Textbook memorization of the two trained fingers.
Conclusion: 3 fingers / 360 frames is NOT a fine-tuning corpus — do not
fine-tune until pretraining scale arrives, then use leave-one-finger-out.

## Next levers (ranked, after both SD 302 attempts)
1. **Grow the EH577 corpus itself.** It is the only data in hand with true
   intra-device repeat presses (a platen sensor, many presses of one finger),
   which is exactly what SD 302 structurally lacks and what the two negative
   results above pin the failure on. **Prerequisite measured** (`tools/measure_press_independence.py`):
   our 360-frame corpus is NOT 360 presses. Within one session, frame pairs sit
   at p50 **+0.987** raw cosine (a held finger at the gentle ~700 ms cadence
   re-photographs one placement), while cross-session same-finger pairs sit at
   p90 **+0.124**. Greedy first-fit at a 0.90 novelty gate keeps **54 of 360**
   frames (48 at 0.75, 82 at 0.98 — the count is insensitive to the threshold,
   the redundancy is not). So growth must add **sessions and distinct
   placements**, not frames; `capture_frames --novelty` (default 0.90) now
   enforces that at capture time. Note `eval_real.py` was already scoring
   cross-session pairs only, so the d'/EER numbers above are NOT inflated by
   this — but a frame count read as an evidence count is, and 3 fingers x
   ~18 effective placements is the real denominator behind the lever's
   "100x below FDD-class" gap. 3 fingers / 360 frames is ~100x below
   FDD-class pretraining; more FINGERS matter more than more FRAMES because
   episodic CE separates classes, and leave-one-finger-out is mandatory
   discipline (the fine-tune result below).
2. **Cross-sensor alignment** — if a public corpus is used at all, its
   same-finger pairs are unavoidably cross-sensor, so align by ridge-flow/
   orientation field instead of ink centroid and re-measure with
   `measure_matchability.py` before retraining.
3. Architecture — dilated/receptive-field stack, 2-stage pooling; second-order
   until data scale is exhausted (data >> architecture at 104 fingers).
4. Fine-tune tail only AFTER 1-2, with leave-one-finger-out discipline.

Public-corpus scale is no longer a lever on current evidence: every part of
NIST SD 302 is inventoried and measured (see above), and both retrains it enables
came out negative. NIST SD 302 request stays FILED (issue #10) and its parts are
archived, but nothing in it fixes the cross-sensor-positive problem.
