# Deep-descriptor training — status

Phase A+B+C checkpoint (issue #4). All numbers honest and reproducible:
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

## Measured
| model | synthetic held-out val | real corpus 1:1 cross-press | real gallery-best (8) |
|---|---|---|---|
| BLPOC baseline (issue #2) | — | d' 0.40, EER ~30% | n/a |
| deep descriptor v0 | d' 1.22, EER 25% | d' 0.90, EER 36% | **d' 1.99, EER 15%** |

(corr. 2026-12-07: an early numpy port used `x[:, ::2, ::2]` for pooling,
keeping a row torch MaxPool2d(2) drops (57->28->14->7); scoring through
that broken runtime underreported the real-corpus result (d' 1.23/EER 21%).
The numbers above are after the torch-exact pool fix.)

## Next levers (ranked)
1. **Pretraining scale** — 104 training fingers is ~100x below FDD-class
   pretraining. NEXT SESSION: NIST SD 302 bulk (free, multi-GB, many
   sensors incl. capacitive) — user decision recorded.
2. Fine-tune tail — with NIST-scale pretraining, fine-tune on EH577-domain
   crops; evaluate leave-one-finger-out to avoid metric inflation.
3. Architecture — dilated/receptive-field stack, 2-stage pooling; second-order
   until data scale is exhausted.
4. Gallery scoring already integrated in eval (worth ~+1.0 d'); wire into the
   Phase D backend from the start.
