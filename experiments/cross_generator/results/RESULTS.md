# D1 cross-generator results (Colab T4, 2026-12-01)

## Protocol and deviations
- **Training:** SD1.5-inpainting paste-back, 1,190 fakes and 1,190 reals; validation 149 + 149.
- **Model:** frozen TruFor (official weights) plus a zero-init fusion adapter, 8 epochs, checkpoint chosen on validation.
- **Deviation 1: SD2 dropped.** The SD2 generation step produced no usable images (0/300 passed QC; the model is most likely unavailable on Hugging Face). That leaves 3 unseen sets instead of 4.
- **Deviation 2: 2 of 3 planned seeds (0 and 1).** Stopped for time. Per-set IoU seed SD is ≤ 0.011.
- The source copy is in Drive: `cross_generator/results/summary.json`.

## IoU on fakes (seed mean) and false-alarm area on reals

| Set | Vanilla IoU | none IoU | dino IoU | Vanilla FP | none FP | dino FP |
|---|---|---|---|---|---|---|
| test_in (SD1.5, seen) | .530 | .663 | .680 | .041 | .009 | .009 |
| SDXL (unseen) | .749 | .713 | .755 | .043 | .010 | .010 |
| LaMa (unseen) | .430 | .503 | .575 | .039 | .007 | .008 |
| CocoGlide (unseen) | .294 | .164 | .263 | .025 | .044 | .035 |

## Paired bootstrap, dino − none IoU, Holm over the unseen sets

| Set | diff | Holm p |
|---|---|---|
| SDXL | +.042 | .0003 |
| LaMa | +.072 | .0003 |
| CocoGlide | +.100 | .0003 |

## TruFor-paper F1 (best threshold) and image AUC

| Set | Vanilla F1 / AUC | dino F1 / AUC |
|---|---|---|
| SDXL | .911 / .942 | .904 / .983 |
| LaMa | .710 / .733 | .841 / .932 |
| CocoGlide | .720 / .752 | .570 / .800 |

- The vanilla AUC uses TruFor's detection score.
- The dino AUC uses the maximum of the localization map.

## Verdict
- **The pre-registered rule as coded gives NOT SUPPORTED.**
- All 3 unseen sets show a significant gain of at least +.03.
- The false-alarm condition fails on CocoGlide: dino .035 vs vanilla .025.
- **A per-set reading of the written rule gives SUPPORTED.** SDXL and LaMa each meet both conditions.
- The rule is ambiguous between these two readings, so both are reported. Neither is chosen after the fact.

## Verified findings
1. A frozen DINOv2 stream significantly improves cross-generator localization over a capacity-matched control on every unseen generator (+.04 to +.10 IoU, p < .001).
2. Fine-tuning on a single generator hurts on GLIDE/CocoGlide. Both adapters fall below vanilla TruFor in IoU and in F1. The extra false alarms come from the fine-tuning (none .044 > dino .035), and DINOv2 recovers part of the loss.
3. Against vanilla TruFor, dino is clearly better on LaMa, about equal on SDXL, and worse on CocoGlide.

## Hypotheses (not tested)
- Training on several generators would remove the CocoGlide degradation.

# D2 multi-generator training (fast mode: dino only, 1 seed, 2026-12-01)
- **Run A:** SD1.5 + half LaMa. **Run B:** SD1.5 + half SDXL.
- The half split is by source image. Held-out images only.
- **Deviations from the D2 plan:** the `none` control and the second seed were skipped for time, so the secondary test was not run.

## IoU / real-image false-alarm area

| Set | Images | Vanilla | dino_single (D1) | dino_multi |
|---|---|---|---|---|
| A: SDXL (unseen) | 300 | .749 / .043 | .755 / .010 | .732 / .007 |
| A: LaMa (held-out half, generator seen) | 150 | .425 / .044 | .561 / .007 | .620 / .005 |
| A: CocoGlide | 512 | .294 / .025 | .263 / .035 | .234 / .020 |
| B: LaMa (unseen) | 300 | .430 / .039 | .575 / .008 | .569 / .005 |
| B: SDXL (held-out half, generator seen) | 150 | .743 / .038 | .749 / .007 | .762 / .006 |
| B: CocoGlide | 512 | .294 / .025 | .263 / .035 | .244 / .021 |

## Verdict (pre-registered)
- **NOT FIXED** (0 of 2 runs).
- The CocoGlide false-alarm condition now passes: .020/.021 vs vanilla .025 (it was .035 in D1).
- The IoU condition fails: .234/.244 vs vanilla .294.

## Findings (1 seed; descriptive)
1. Adding a second generator helps on that generator's held-out images (LaMa +.06, SDXL +.01) and lowers false alarms everywhere.
2. It does not improve the truly unseen generator (SDXL −.02, LaMa −.01 vs single).
3. On CocoGlide it is a trade-off, not a fix: false alarms drop below vanilla, but IoU falls further.
4. **Hypothesis, untested:** the GLIDE gap reflects a domain difference specific to CocoGlide (image source, resolution, generation pipeline), not a lack of generator diversity.
