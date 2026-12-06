# Deep-descriptor training — status

Phase A+B checkpoint (issue #4). All numbers honest and reproducible:
`python3 training/train.py` then `training/export.py` then
`training/eval_real.py --corpus captures` (corpus stays local).

## What works (end-to-end pipeline proven)
- `simulate_crops.py` — EH577 domain-gap bridge: 70x57 crops of public FVC
  set-B prints (12 DBs, 120 fingers x 8 impressions, ~500 dpi) with
  gain/DC drift, pressure gradients, +-18 deg rotation, blur, noise, dark
  states; bit-exact `poc_flatten` port so training input == deployment input.
- `train.py` — episodic prototype CE (collapse-proof; batch-hard triplets
  collapsed to constant embeddings on this data), cross-impression crops,
  anatomical centroid anchoring, cosine LR decay. ~13 s/epoch on CPU.
- `export.py` / `eval_real.py` — fp32 weight export + numpy-only inference
  runtime (446 KiB, 114K params) scoring the real corpus.

## Measured
| model | synthetic held-out val | real corpus 1:1 cross-press | real gallery-best (8) |
|---|---|---|---|
| BLPOC baseline (issue #2) | — | d' 0.40, EER ~30% | n/a |
| deep descriptor v0 (this) | d' 1.22, EER 25% | d' 0.33, EER 46% | **d' 1.23, EER 21%** |

## Next lever (ranked)
1. **Pretraining scale** — 104 training fingers is ~100x below FDD-class
   pretraining. SOCOFing (10K fingers) or NIST SD 302 would be the step
   change; needs a decision on source (Kaggle account vs NIST bulk).
2. Gallery-scoring integration (already +0.9 d' for free) in the backend.
3. Architecture (dilated/receptive-field, 2-stage pooling) — second-order.
