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

## Measured negative result: fine-tuning on this corpus HURTS
`finetune.py --hold index` (2 fingers trained, 1 never seen): loss
converges to 0 and held-out gallery d' goes 0.229 (pretrained baseline) ->
-0.33, EER pinned at 50%. Textbook memorization of the two trained fingers.
Conclusion: 3 fingers / 360 frames is NOT a fine-tuning corpus — do not
fine-tune until pretraining scale arrives, then use leave-one-finger-out.

## Next levers (ranked)
1. **Pretraining scale** — 104 training fingers is ~100x below FDD-class
   pretraining. NIST SD 302 request FILED by the user (302b rolled/slap +
   302d auxiliary-sensor plain prints wanted; 302e/302f latents excluded for
   pretraining — different degradation model). Waiting on NIST's mailed link.
   Until then: fine-tune stays OFF and v0 stays experimental.
2. **Roll segmentation** — SD 302 images are nail-to-nail rolled at high dpi;
   single-finger-region segmentation must precede centroid-anchored crops
   (small extension of `simulate_crops.finger_anchors`).
3. Architecture — dilated/receptive-field stack, 2-stage pooling; second-order
   until data scale is exhausted (data >> architecture at 104 fingers).
4. Fine-tune tail only AFTER 1-2, with leave-one-finger-out discipline.
