# Round 2: ensemble, flip TTA and stress tests

Raw p > 0.5. Fakes: mean IoU. Reals: mean false-alarm area (share of pixels flagged). AUC: fakes vs reals of the same set, top-1% score.


## test_coco: mean IoU on fakes

| model | clean | jpeg75 | social | feather4 | feather8 | vae_full |
|---|---|---|---|---|---|---|
| vanilla | 0.314 | 0.159 | 0.064 | nan | nan | nan |
| lora_b | 0.613 | 0.548 | 0.471 | nan | nan | nan |
| lora_b_s1 | 0.619 | 0.556 | 0.436 | nan | nan | nan |
| ens | 0.630 | 0.562 | 0.446 | nan | nan | nan |
| ens_tta | 0.641 | 0.576 | 0.463 | nan | nan | nan |

## test_coco: false-alarm area on reals / image AUC (fake cond = real cond)

| model | clean | jpeg75 | social | vae_rt |
|---|---|---|---|---|
| vanilla | 0.0222 / 0.749 | 0.0127 / 0.683 | 0.0074 / 0.607 | nan / nan |
| lora_b | 0.0152 / 0.959 | 0.0486 / 0.918 | 0.0742 / 0.851 | nan / nan |
| lora_b_s1 | 0.0090 / 0.967 | 0.0339 / 0.905 | 0.0477 / 0.832 | nan / nan |
| ens | 0.0061 / 0.970 | 0.0259 / 0.930 | 0.0378 / 0.863 | nan / nan |
| ens_tta | 0.0072 / 0.975 | 0.0272 / 0.934 | 0.0404 / 0.867 | nan / nan |

## test_in: mean IoU on fakes

| model | clean | jpeg75 | social | feather4 | feather8 | vae_full |
|---|---|---|---|---|---|---|
| vanilla | 0.546 | 0.188 | 0.106 | 0.503 | 0.518 | 0.088 |
| lora_b | 0.698 | 0.562 | 0.492 | 0.699 | 0.694 | 0.398 |
| lora_b_s1 | 0.718 | 0.561 | 0.461 | 0.715 | 0.714 | 0.430 |
| ens | 0.715 | 0.562 | 0.462 | 0.714 | 0.711 | 0.433 |
| ens_tta | 0.729 | 0.569 | 0.471 | 0.729 | 0.719 | 0.442 |

## test_in: false-alarm area on reals / image AUC (fake cond = real cond)

| model | clean | jpeg75 | social | vae_rt |
|---|---|---|---|---|
| vanilla | 0.0386 / 0.799 | 0.0311 / 0.571 | 0.0215 / 0.530 | 0.0343 / 0.493 |
| lora_b | 0.0024 / 0.990 | 0.0124 / 0.945 | 0.0210 / 0.891 | 0.1602 / 0.734 |
| lora_b_s1 | 0.0026 / 0.992 | 0.0080 / 0.960 | 0.0128 / 0.900 | 0.1561 / 0.735 |
| ens | 0.0007 / 0.993 | 0.0042 / 0.963 | 0.0086 / 0.923 | 0.1310 / 0.801 |
| ens_tta | 0.0005 / 0.993 | 0.0043 / 0.964 | 0.0075 / 0.923 | 0.1298 / 0.812 |

## test_lama: mean IoU on fakes

| model | clean | jpeg75 | social | feather4 | feather8 | vae_full |
|---|---|---|---|---|---|---|
| vanilla | 0.401 | 0.061 | 0.033 | 0.394 | 0.408 | 0.021 |
| lora_b | 0.605 | 0.448 | 0.393 | 0.560 | 0.527 | 0.319 |
| lora_b_s1 | 0.532 | 0.409 | 0.330 | 0.505 | 0.465 | 0.344 |
| ens | 0.559 | 0.425 | 0.353 | 0.516 | 0.480 | 0.347 |
| ens_tta | 0.581 | 0.436 | 0.360 | 0.531 | 0.491 | 0.361 |

## test_lama: false-alarm area on reals / image AUC (fake cond = real cond)

| model | clean | jpeg75 | social | vae_rt |
|---|---|---|---|---|
| vanilla | 0.0402 / 0.720 | 0.0331 / 0.506 | 0.0285 / 0.496 | 0.0262 / 0.493 |
| lora_b | 0.0020 / 0.972 | 0.0083 / 0.896 | 0.0160 / 0.832 | 0.1491 / 0.724 |
| lora_b_s1 | 0.0006 / 0.970 | 0.0048 / 0.880 | 0.0068 / 0.815 | 0.1618 / 0.584 |
| ens | 0.0001 / 0.976 | 0.0033 / 0.897 | 0.0057 / 0.841 | 0.1273 / 0.730 |
| ens_tta | 0.0000 / 0.977 | 0.0021 / 0.908 | 0.0040 / 0.853 | 0.1276 / 0.773 |

## test_sdxl: mean IoU on fakes

| model | clean | jpeg75 | social | feather4 | feather8 | vae_full |
|---|---|---|---|---|---|---|
| vanilla | 0.717 | 0.470 | 0.197 | 0.594 | 0.602 | 0.190 |
| lora_b | 0.744 | 0.648 | 0.546 | 0.711 | 0.695 | 0.417 |
| lora_b_s1 | 0.769 | 0.677 | 0.578 | 0.727 | 0.730 | 0.438 |
| ens | 0.759 | 0.675 | 0.582 | 0.727 | 0.726 | 0.440 |
| ens_tta | 0.771 | 0.692 | 0.596 | 0.730 | 0.733 | 0.450 |

## test_sdxl: false-alarm area on reals / image AUC (fake cond = real cond)

| model | clean | jpeg75 | social | vae_rt |
|---|---|---|---|---|
| vanilla | 0.0449 / 0.923 | 0.0342 / 0.802 | 0.0258 / 0.630 | 0.0289 / 0.622 |
| lora_b | 0.0048 / 0.990 | 0.0133 / 0.976 | 0.0311 / 0.932 | 0.1637 / 0.828 |
| lora_b_s1 | 0.0018 / 0.992 | 0.0059 / 0.979 | 0.0111 / 0.944 | 0.1749 / 0.825 |
| ens | 0.0014 / 0.993 | 0.0047 / 0.985 | 0.0096 / 0.952 | 0.1442 / 0.865 |
| ens_tta | 0.0015 / 0.994 | 0.0046 / 0.987 | 0.0098 / 0.951 | 0.1470 / 0.882 |

## Paired bootstrap on fakes, IoU difference [95% CI] (* = CI excludes 0)

| comparison | set | cond | diff [CI] |
|---|---|---|---|
| ens - lora_b | test_coco | clean | +0.017 [+0.001, +0.034] * |
| ens - lora_b | test_coco | jpeg75 | +0.014 [-0.008, +0.033] |
| ens - lora_b | test_coco | social | -0.024 [-0.051, +0.000] |
| ens - lora_b | test_in | clean | +0.017 [-0.004, +0.037] |
| ens - lora_b | test_in | jpeg75 | +0.001 [-0.027, +0.026] |
| ens - lora_b | test_in | social | -0.029 [-0.059, -0.002] * |
| ens - lora_b | test_in | feather4 | +0.015 [-0.010, +0.039] |
| ens - lora_b | test_in | feather8 | +0.017 [-0.005, +0.038] |
| ens - lora_b | test_in | vae_full | +0.035 [+0.021, +0.049] * |
| ens - lora_b | test_lama | clean | -0.046 [-0.080, -0.015] * |
| ens - lora_b | test_lama | jpeg75 | -0.023 [-0.057, +0.007] |
| ens - lora_b | test_lama | social | -0.040 [-0.073, -0.006] * |
| ens - lora_b | test_lama | feather4 | -0.044 [-0.079, -0.014] * |
| ens - lora_b | test_lama | feather8 | -0.047 [-0.082, -0.017] * |
| ens - lora_b | test_lama | vae_full | +0.028 [+0.011, +0.045] * |
| ens - lora_b | test_sdxl | clean | +0.015 [+0.000, +0.026] * |
| ens - lora_b | test_sdxl | jpeg75 | +0.028 [+0.012, +0.042] * |
| ens - lora_b | test_sdxl | social | +0.037 [+0.014, +0.060] * |
| ens - lora_b | test_sdxl | feather4 | +0.016 [-0.004, +0.033] |
| ens - lora_b | test_sdxl | feather8 | +0.031 [+0.012, +0.050] * |
| ens - lora_b | test_sdxl | vae_full | +0.023 [+0.015, +0.033] * |
| ens_tta - lora_b | test_coco | clean | +0.029 [+0.011, +0.047] * |
| ens_tta - lora_b | test_coco | jpeg75 | +0.028 [+0.005, +0.049] * |
| ens_tta - lora_b | test_coco | social | -0.008 [-0.034, +0.016] |
| ens_tta - lora_b | test_in | clean | +0.031 [+0.009, +0.051] * |
| ens_tta - lora_b | test_in | jpeg75 | +0.008 [-0.021, +0.034] |
| ens_tta - lora_b | test_in | social | -0.021 [-0.052, +0.008] |
| ens_tta - lora_b | test_in | feather4 | +0.030 [+0.001, +0.060] * |
| ens_tta - lora_b | test_in | feather8 | +0.025 [-0.001, +0.051] |
| ens_tta - lora_b | test_in | vae_full | +0.043 [+0.024, +0.063] * |
| ens_tta - lora_b | test_lama | clean | -0.024 [-0.055, +0.006] |
| ens_tta - lora_b | test_lama | jpeg75 | -0.012 [-0.044, +0.019] |
| ens_tta - lora_b | test_lama | social | -0.033 [-0.068, +0.000] |
| ens_tta - lora_b | test_lama | feather4 | -0.029 [-0.064, +0.003] |
| ens_tta - lora_b | test_lama | feather8 | -0.036 [-0.071, -0.002] * |
| ens_tta - lora_b | test_lama | vae_full | +0.042 [+0.024, +0.061] * |
| ens_tta - lora_b | test_sdxl | clean | +0.027 [+0.010, +0.043] * |
| ens_tta - lora_b | test_sdxl | jpeg75 | +0.044 [+0.023, +0.067] * |
| ens_tta - lora_b | test_sdxl | social | +0.050 [+0.025, +0.076] * |
| ens_tta - lora_b | test_sdxl | feather4 | +0.020 [-0.002, +0.040] |
| ens_tta - lora_b | test_sdxl | feather8 | +0.038 [+0.014, +0.062] * |
| ens_tta - lora_b | test_sdxl | vae_full | +0.033 [+0.023, +0.044] * |
| ens_tta - vanilla | test_coco | clean | +0.328 [+0.279, +0.381] * |
| ens_tta - vanilla | test_coco | jpeg75 | +0.416 [+0.366, +0.465] * |
| ens_tta - vanilla | test_coco | social | +0.399 [+0.350, +0.450] * |
| ens_tta - vanilla | test_in | clean | +0.182 [+0.132, +0.233] * |
| ens_tta - vanilla | test_in | jpeg75 | +0.381 [+0.321, +0.437] * |
| ens_tta - vanilla | test_in | social | +0.365 [+0.305, +0.422] * |
| ens_tta - vanilla | test_in | feather4 | +0.226 [+0.174, +0.277] * |
| ens_tta - vanilla | test_in | feather8 | +0.201 [+0.140, +0.259] * |
| ens_tta - vanilla | test_in | vae_full | +0.354 [+0.308, +0.400] * |
| ens_tta - vanilla | test_lama | clean | +0.180 [+0.111, +0.249] * |
| ens_tta - vanilla | test_lama | jpeg75 | +0.375 [+0.319, +0.431] * |
| ens_tta - vanilla | test_lama | social | +0.327 [+0.273, +0.380] * |
| ens_tta - vanilla | test_lama | feather4 | +0.138 [+0.061, +0.212] * |
| ens_tta - vanilla | test_lama | feather8 | +0.083 [+0.008, +0.158] * |
| ens_tta - vanilla | test_lama | vae_full | +0.339 [+0.305, +0.376] * |
| ens_tta - vanilla | test_sdxl | clean | +0.054 [+0.012, +0.096] * |
| ens_tta - vanilla | test_sdxl | jpeg75 | +0.222 [+0.168, +0.275] * |
| ens_tta - vanilla | test_sdxl | social | +0.399 [+0.347, +0.449] * |
| ens_tta - vanilla | test_sdxl | feather4 | +0.137 [+0.089, +0.186] * |
| ens_tta - vanilla | test_sdxl | feather8 | +0.131 [+0.079, +0.182] * |
| ens_tta - vanilla | test_sdxl | vae_full | +0.260 [+0.214, +0.309] * |

## Shortcut probe: false-alarm area, VAE round-trip reals minus clean reals [95% CI]

| model | set | clean FP | VAE FP | diff [CI] |
|---|---|---|---|---|
| vanilla | test_in | 0.0386 | 0.0343 | -0.004 [-0.014, +0.004] |
| vanilla | test_lama | 0.0402 | 0.0262 | -0.014 [-0.023, -0.005] * |
| vanilla | test_sdxl | 0.0449 | 0.0289 | -0.016 [-0.026, -0.008] * |
| lora_b | test_in | 0.0024 | 0.1602 | +0.158 [+0.135, +0.181] * |
| lora_b | test_lama | 0.0020 | 0.1491 | +0.147 [+0.128, +0.167] * |
| lora_b | test_sdxl | 0.0048 | 0.1637 | +0.159 [+0.138, +0.180] * |
| ens_tta | test_in | 0.0005 | 0.1298 | +0.129 [+0.109, +0.152] * |
| ens_tta | test_lama | 0.0000 | 0.1276 | +0.128 [+0.110, +0.146] * |
| ens_tta | test_sdxl | 0.0015 | 0.1470 | +0.146 [+0.123, +0.170] * |

## Clean IoU by edit size (all sets pooled)

| model | small <2% | medium 2-10% | large >10% |
|---|---|---|---|
| vanilla | nan (n=0) | 0.486 (n=324) | 0.504 (n=276) |
| lora_b | nan (n=0) | 0.564 (n=324) | 0.784 (n=276) |
| lora_b_s1 | nan (n=0) | 0.546 (n=324) | 0.793 (n=276) |
| ens | nan (n=0) | 0.556 (n=324) | 0.794 (n=276) |
| ens_tta | nan (n=0) | 0.579 (n=324) | 0.799 (n=276) |

## Seed disagreement as a reliability signal (fakes, ens_tta)

AUROC of disagreement (1 - IoU of the two seeds' maps) for predicting a miss (IoU < 0.3). 0.5 = useless, 1 = perfect.

| cond | AUROC | miss rate | mean disagree (hit / miss) |
|---|---|---|---|
| clean | 0.972 | 0.130 | 0.202 / 0.924 |
| jpeg75 | 0.919 | 0.218 | 0.273 / 0.862 |
| social | 0.905 | 0.323 | 0.335 / 0.856 |
| feather4 | 0.974 | 0.164 | 0.200 / 0.956 |
| feather8 | 0.970 | 0.196 | 0.208 / 0.957 |
| vae_full | 0.741 | 0.389 | 0.300 / 0.483 |