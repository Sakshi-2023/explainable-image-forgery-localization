# Pending experiments: robustness, second seed, no-augmentation ablation

Raw p > 0.5. Fakes: mean IoU. Reals: mean false-alarm area. AUC from the top-1% image score.


## test_coco: mean IoU per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 | drop clean->jpeg75 |
|---|---|---|---|---|---|---|---|
| vanilla | 0.314 | 0.184 | 0.159 | 0.161 | 0.143 | 0.162 | 0.154 |
| lora_b | 0.613 | 0.574 | 0.548 | 0.516 | 0.505 | 0.535 | 0.064 |
| lora_b_s1 | 0.619 | 0.587 | 0.556 | 0.520 | 0.503 | 0.551 | 0.063 |
| lora_b_noaug | 0.328 | 0.067 | 0.014 | 0.003 | 0.047 | 0.120 | 0.314 |

## test_coco: image AUC / false-alarm area per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 |
|---|---|---|---|---|---|---|
| vanilla | 0.749 / 0.0222 | 0.697 / 0.0134 | 0.683 / 0.0127 | 0.628 / 0.0202 | 0.520 / 0.0661 | 0.521 / 0.0746 |
| lora_b | 0.959 / 0.0152 | 0.947 / 0.0272 | 0.918 / 0.0486 | 0.880 / 0.0738 | 0.883 / 0.0375 | 0.928 / 0.0202 |
| lora_b_s1 | 0.967 / 0.0090 | 0.943 / 0.0207 | 0.905 / 0.0339 | 0.861 / 0.0518 | 0.857 / 0.0362 | 0.904 / 0.0340 |
| lora_b_noaug | 0.828 / 0.0212 | 0.780 / 0.0014 | 0.737 / 0.0000 | 0.682 / 0.0000 | 0.759 / 0.0005 | 0.661 / 0.0486 |

## test_in: mean IoU per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 | drop clean->jpeg75 |
|---|---|---|---|---|---|---|---|
| vanilla | 0.546 | 0.205 | 0.188 | 0.164 | 0.182 | 0.231 | 0.358 |
| lora_b | 0.698 | 0.596 | 0.562 | 0.483 | 0.541 | 0.539 | 0.136 |
| lora_b_s1 | 0.718 | 0.612 | 0.561 | 0.498 | 0.530 | 0.571 | 0.156 |
| lora_b_noaug | 0.744 | 0.334 | 0.076 | 0.015 | 0.041 | 0.077 | 0.667 |

## test_in: image AUC / false-alarm area per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 |
|---|---|---|---|---|---|---|
| vanilla | 0.799 / 0.0386 | 0.626 / 0.0301 | 0.571 / 0.0311 | 0.535 / 0.0364 | 0.465 / 0.0949 | 0.495 / 0.1095 |
| lora_b | 0.990 / 0.0024 | 0.975 / 0.0064 | 0.945 / 0.0124 | 0.903 / 0.0159 | 0.946 / 0.0105 | 0.967 / 0.0025 |
| lora_b_s1 | 0.992 / 0.0026 | 0.979 / 0.0045 | 0.960 / 0.0080 | 0.927 / 0.0119 | 0.931 / 0.0093 | 0.962 / 0.0043 |
| lora_b_noaug | 0.992 / 0.0000 | 0.932 / 0.0000 | 0.848 / 0.0000 | 0.710 / 0.0000 | 0.677 / 0.0002 | 0.738 / 0.0008 |

## test_lama: mean IoU per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 | drop clean->jpeg75 |
|---|---|---|---|---|---|---|---|
| vanilla | 0.401 | 0.036 | 0.061 | 0.065 | 0.108 | 0.130 | 0.340 |
| lora_b | 0.605 | 0.477 | 0.448 | 0.390 | 0.442 | 0.423 | 0.157 |
| lora_b_s1 | 0.532 | 0.419 | 0.409 | 0.397 | 0.399 | 0.381 | 0.123 |
| lora_b_noaug | 0.484 | 0.071 | 0.015 | 0.003 | 0.007 | 0.030 | 0.469 |

## test_lama: image AUC / false-alarm area per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 |
|---|---|---|---|---|---|---|
| vanilla | 0.720 / 0.0402 | 0.497 / 0.0293 | 0.506 / 0.0331 | 0.479 / 0.0492 | 0.483 / 0.0956 | 0.507 / 0.1061 |
| lora_b | 0.972 / 0.0020 | 0.915 / 0.0047 | 0.896 / 0.0083 | 0.867 / 0.0111 | 0.900 / 0.0077 | 0.901 / 0.0017 |
| lora_b_s1 | 0.970 / 0.0006 | 0.905 / 0.0020 | 0.880 / 0.0048 | 0.829 / 0.0088 | 0.856 / 0.0057 | 0.875 / 0.0025 |
| lora_b_noaug | 0.952 / 0.0000 | 0.758 / 0.0000 | 0.672 / 0.0000 | 0.623 / 0.0000 | 0.655 / 0.0005 | 0.665 / 0.0006 |

## test_sdxl: mean IoU per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 | drop clean->jpeg75 |
|---|---|---|---|---|---|---|---|
| vanilla | 0.717 | 0.565 | 0.470 | 0.355 | 0.211 | 0.250 | 0.247 |
| lora_b | 0.744 | 0.678 | 0.648 | 0.587 | 0.581 | 0.586 | 0.097 |
| lora_b_s1 | 0.769 | 0.719 | 0.677 | 0.624 | 0.607 | 0.631 | 0.091 |
| lora_b_noaug | 0.678 | 0.494 | 0.334 | 0.154 | 0.150 | 0.156 | 0.344 |

## test_sdxl: image AUC / false-alarm area per condition

| model | clean | jpeg90 | jpeg75 | jpeg50 | resize0.5 | blur1 |
|---|---|---|---|---|---|---|
| vanilla | 0.923 / 0.0449 | 0.864 / 0.0254 | 0.802 / 0.0342 | 0.722 / 0.0411 | 0.541 / 0.0892 | 0.555 / 0.1103 |
| lora_b | 0.990 / 0.0048 | 0.985 / 0.0101 | 0.976 / 0.0133 | 0.956 / 0.0195 | 0.950 / 0.0176 | 0.955 / 0.0038 |
| lora_b_s1 | 0.992 / 0.0018 | 0.986 / 0.0043 | 0.979 / 0.0059 | 0.964 / 0.0083 | 0.943 / 0.0076 | 0.963 / 0.0038 |
| lora_b_noaug | 0.977 / 0.0001 | 0.969 / 0.0001 | 0.941 / 0.0000 | 0.890 / 0.0000 | 0.852 / 0.0016 | 0.830 / 0.0002 |

## Paired bootstrap, IoU difference [95% CI] (significant if the CI excludes 0)

| comparison | set | cond | diff | CI |
|---|---|---|---|---|
| lora_b - vanilla | test_coco | clean | +0.299 | [+0.246, +0.351] * |
| lora_b - vanilla | test_coco | jpeg75 | +0.389 | [+0.337, +0.437] * |
| lora_b - vanilla | test_coco | jpeg50 | +0.355 | [+0.309, +0.403] * |
| lora_b - vanilla | test_coco | resize0.5 | +0.363 | [+0.305, +0.415] * |
| lora_b - vanilla | test_in | clean | +0.152 | [+0.102, +0.199] * |
| lora_b - vanilla | test_in | jpeg75 | +0.373 | [+0.317, +0.432] * |
| lora_b - vanilla | test_in | jpeg50 | +0.320 | [+0.270, +0.370] * |
| lora_b - vanilla | test_in | resize0.5 | +0.359 | [+0.308, +0.407] * |
| lora_b - vanilla | test_lama | clean | +0.204 | [+0.133, +0.269] * |
| lora_b - vanilla | test_lama | jpeg75 | +0.387 | [+0.334, +0.439] * |
| lora_b - vanilla | test_lama | jpeg50 | +0.325 | [+0.273, +0.378] * |
| lora_b - vanilla | test_lama | resize0.5 | +0.334 | [+0.281, +0.387] * |
| lora_b - vanilla | test_sdxl | clean | +0.027 | [-0.014, +0.069] |
| lora_b - vanilla | test_sdxl | jpeg75 | +0.178 | [+0.125, +0.228] * |
| lora_b - vanilla | test_sdxl | jpeg50 | +0.231 | [+0.178, +0.282] * |
| lora_b - vanilla | test_sdxl | resize0.5 | +0.370 | [+0.318, +0.423] * |
| lora_b_s1 - vanilla | test_coco | clean | +0.305 | [+0.252, +0.355] * |
| lora_b_s1 - vanilla | test_coco | jpeg75 | +0.396 | [+0.345, +0.448] * |
| lora_b_s1 - vanilla | test_coco | jpeg50 | +0.359 | [+0.307, +0.409] * |
| lora_b_s1 - vanilla | test_coco | resize0.5 | +0.360 | [+0.300, +0.417] * |
| lora_b_s1 - vanilla | test_in | clean | +0.172 | [+0.123, +0.224] * |
| lora_b_s1 - vanilla | test_in | jpeg75 | +0.373 | [+0.313, +0.434] * |
| lora_b_s1 - vanilla | test_in | jpeg50 | +0.334 | [+0.276, +0.389] * |
| lora_b_s1 - vanilla | test_in | resize0.5 | +0.348 | [+0.297, +0.398] * |
| lora_b_s1 - vanilla | test_lama | clean | +0.131 | [+0.056, +0.203] * |
| lora_b_s1 - vanilla | test_lama | jpeg75 | +0.348 | [+0.289, +0.405] * |
| lora_b_s1 - vanilla | test_lama | jpeg50 | +0.332 | [+0.277, +0.382] * |
| lora_b_s1 - vanilla | test_lama | resize0.5 | +0.292 | [+0.238, +0.345] * |
| lora_b_s1 - vanilla | test_sdxl | clean | +0.052 | [+0.009, +0.095] * |
| lora_b_s1 - vanilla | test_sdxl | jpeg75 | +0.208 | [+0.154, +0.262] * |
| lora_b_s1 - vanilla | test_sdxl | jpeg50 | +0.269 | [+0.220, +0.318] * |
| lora_b_s1 - vanilla | test_sdxl | resize0.5 | +0.396 | [+0.344, +0.448] * |
| lora_b_s1 - lora_b | test_coco | clean | +0.006 | [-0.022, +0.035] |
| lora_b_s1 - lora_b | test_coco | jpeg75 | +0.008 | [-0.024, +0.039] |
| lora_b_s1 - lora_b | test_coco | jpeg50 | +0.005 | [-0.030, +0.039] |
| lora_b_s1 - lora_b | test_coco | resize0.5 | -0.003 | [-0.038, +0.033] |
| lora_b_s1 - lora_b | test_in | clean | +0.020 | [-0.014, +0.052] |
| lora_b_s1 - lora_b | test_in | jpeg75 | -0.000 | [-0.039, +0.037] |
| lora_b_s1 - lora_b | test_in | jpeg50 | +0.014 | [-0.018, +0.048] |
| lora_b_s1 - lora_b | test_in | resize0.5 | -0.011 | [-0.048, +0.025] |
| lora_b_s1 - lora_b | test_lama | clean | -0.072 | [-0.115, -0.029] * |
| lora_b_s1 - lora_b | test_lama | jpeg75 | -0.039 | [-0.076, -0.000] * |
| lora_b_s1 - lora_b | test_lama | jpeg50 | +0.007 | [-0.031, +0.042] |
| lora_b_s1 - lora_b | test_lama | resize0.5 | -0.042 | [-0.083, -0.002] * |
| lora_b_s1 - lora_b | test_sdxl | clean | +0.024 | [+0.003, +0.045] * |
| lora_b_s1 - lora_b | test_sdxl | jpeg75 | +0.030 | [+0.005, +0.055] * |
| lora_b_s1 - lora_b | test_sdxl | jpeg50 | +0.038 | [+0.010, +0.065] * |
| lora_b_s1 - lora_b | test_sdxl | resize0.5 | +0.026 | [-0.002, +0.053] |
| lora_b - lora_b_noaug | test_coco | clean | +0.285 | [+0.242, +0.327] * |
| lora_b - lora_b_noaug | test_coco | jpeg75 | +0.534 | [+0.489, +0.577] * |
| lora_b - lora_b_noaug | test_coco | jpeg50 | +0.513 | [+0.467, +0.555] * |
| lora_b - lora_b_noaug | test_coco | resize0.5 | +0.459 | [+0.413, +0.506] * |
| lora_b - lora_b_noaug | test_in | clean | -0.046 | [-0.081, -0.009] * |
| lora_b - lora_b_noaug | test_in | jpeg75 | +0.485 | [+0.437, +0.533] * |
| lora_b - lora_b_noaug | test_in | jpeg50 | +0.468 | [+0.421, +0.513] * |
| lora_b - lora_b_noaug | test_in | resize0.5 | +0.500 | [+0.452, +0.546] * |
| lora_b - lora_b_noaug | test_lama | clean | +0.121 | [+0.064, +0.181] * |
| lora_b - lora_b_noaug | test_lama | jpeg75 | +0.433 | [+0.384, +0.479] * |
| lora_b - lora_b_noaug | test_lama | jpeg50 | +0.387 | [+0.341, +0.434] * |
| lora_b - lora_b_noaug | test_lama | resize0.5 | +0.435 | [+0.383, +0.484] * |
| lora_b - lora_b_noaug | test_sdxl | clean | +0.066 | [+0.023, +0.110] * |
| lora_b - lora_b_noaug | test_sdxl | jpeg75 | +0.314 | [+0.261, +0.367] * |
| lora_b - lora_b_noaug | test_sdxl | jpeg50 | +0.432 | [+0.387, +0.479] * |
| lora_b - lora_b_noaug | test_sdxl | resize0.5 | +0.432 | [+0.386, +0.474] * |

## Seed stability (mean IoU, two seeds)

| set | cond | seed 0 | seed 1 | mean ± half-range |
|---|---|---|---|---|
| test_coco | clean | 0.613 | 0.619 | 0.616 ± 0.003 |
| test_coco | jpeg75 | 0.548 | 0.556 | 0.552 ± 0.004 |
| test_in | clean | 0.698 | 0.718 | 0.708 ± 0.010 |
| test_in | jpeg75 | 0.562 | 0.561 | 0.562 ± 0.000 |
| test_lama | clean | 0.605 | 0.532 | 0.569 ± 0.036 |
| test_lama | jpeg75 | 0.448 | 0.409 | 0.428 ± 0.019 |
| test_sdxl | clean | 0.744 | 0.769 | 0.756 ± 0.012 |
| test_sdxl | jpeg75 | 0.648 | 0.677 | 0.663 ± 0.015 |

lora_b: best val IoU 0.764 at epoch 3

lora_b_s1: best val IoU 0.810 at epoch 4

lora_b_noaug: best val IoU 0.857 at epoch 4