# Final results: frequency closure and the DINOv2 early check

Run on 2026-12-01.
- **Colab T4:** the controlled experiment.
- **Local CPU:** the A1 benchmark.

Code: `experiments/frequency_closure/` (TruFor commit `ae54475`, DINOv2 commit `7764ea0`). Raw values are as printed by `report.py` on Colab; `summary.json` is on Drive.

## A1. Official TruFor on CocoGlide (512 fakes + 512 reals, native resolution, no training)

| Metric | Ours | TruFor paper |
|---|---|---|
| Pixel F1, best threshold (TruFor metric) | **0.720** | 0.720 |
| Pixel F1, fixed 0.5 | **0.522** | 0.523 |
| Image AUC | **0.752** | 0.752 |
| Balanced accuracy at 0.5 | 0.647 | 0.639 |
| Pixel AUC | 0.864 | n/a |
| Positive-class F1 / IoU at 0.5 (macro) | 0.362 / 0.294 | n/a |

By mask-size tercile, F1 best / fixed is:
- small: 0.528 / 0.341
- medium: 0.755 / 0.514
- large: 0.877 / 0.710

**The reproduction is VERIFIED. Small regions are the main weakness.**

## Controlled experiment (frozen TruFor; identical zero-init fusion; only the branch input changes)

**Setup**
- CocoGlide pair split 409 / 51 / 52, seed 42 (`split.json`).
- AdamW 1e-4, 10 epochs, batch 4, cross-entropy.
- Checkpoint chosen by validation pooled IoU.
- **3 seeds**. Per-image metrics are averaged over seeds, on the 52 test fakes.

| Variant | Trainable | F1 best | F1 at 0.5 | IoU | Pooled IoU (104 images) | FP area on reals | IoU seed SD |
|---|---|---|---|---|---|---|---|
| vanilla TruFor | 0 | 0.688 | 0.418 | 0.203 | 0.245 | 0.019 | — |
| **none** (capacity only) | 0.57 M | 0.717 | 0.538 | 0.383 | 0.485 | 0.010 | 0.021 |
| gray | 0.96 M | 0.707 | 0.504 | 0.347 | 0.457 | 0.013 | 0.007 |
| **hf** (project's HF residual) | 0.96 M | 0.687 | 0.525 | 0.377 | 0.483 | 0.016 | 0.006 |
| dct | 0.99 M | 0.699 | 0.515 | 0.365 | 0.449 | 0.023 | 0.019 |
| **dino** (frozen DINOv2-S) | 1.17 M | **0.752** | **0.577** | **0.435** | **0.527** | 0.021 | 0.005 |

**Paired bootstrap** (52 test fakes, 95% CI):

| Comparison | IoU diff [CI] | F1@0.5 diff [CI] |
|---|---|---|
| none − vanilla | +0.180 [0.116, 0.252] ✓ | +0.120 [0.063, 0.182] ✓ |
| **hf − none** | −0.007 [−0.033, 0.021] ✗ | −0.012 [−0.038, 0.011] ✗ |
| **dct − none** | −0.019 [−0.040, 0.003] ✗ | −0.022 [−0.048, 0.003] ✗ |
| gray − none | −0.037 [−0.054, −0.020] ✓ (worse) | −0.034 [−0.055, −0.015] ✓ (worse) |
| hf − gray | +0.030 [0.007, 0.056] ✓ | +0.022 [0.002, 0.046] ✓ |
| **dino − none** | +0.051 [0.001, 0.101] ✓ (borderline) | +0.039 [−0.015, 0.096] ✗ |

## Conclusions
1. **The historical "frequency gain" is entirely an in-domain fine-tuning and capacity effect.**
   - Training the fusion layers with **no extra input** (`none`) raises IoU by +0.18 over vanilla.
   - HF and DCT add **nothing beyond that** (CIs include 0, point estimates slightly negative).
   - HF's best-threshold F1 (0.687) is no better than vanilla (0.688).
   - **The frequency hypothesis is rejected under controlled conditions. Close this direction.**
2. **"HF beats gray" doesn't rescue it.** Gray is significantly *worse* than `none`: an uninformative branch adds noise. HF simply loses less.
3. **DINOv2 gives a small, borderline gain over the capacity control.**
   - IoU +0.051, CI lower bound 0.001; F1@0.5 not significant; consistent across seeds; best validation (0.598 vs 0.535).
   - It roughly doubles the false-positive area on reals (0.021 vs 0.010), back to about vanilla's level (0.019).
   - **This is weak preliminary support for direction D, not evidence of generalization.**

## Limitations (do not over-claim)
- **In-domain only:** train and test are both CocoGlide, the same GLIDE generator. Nothing here measures cross-dataset or cross-generator generalization.
- **Small test set:** 52 test fakes and a single split. Seed variance is reduced by averaging, not modelled in the CI.
- **Multiple comparisons:** about 24 tests were run without correction. The dino − none IoU result (CI lower bound 0.001) would not survive a Bonferroni correction.
- **Different from the historical runs:** the branches are smaller (about 1M vs 6.2M parameters) and the split differs. The absolute numbers differ from the historical 0.60 pooled IoU; the comparison *between variants* is the result.
