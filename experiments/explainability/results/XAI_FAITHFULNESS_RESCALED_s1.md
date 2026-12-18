# Faithfulness, rescaled deletion (lower = more faithful; 0 = instant drop to the authentic level)

Kept images with an authentic-vs-fake mass gap >= 0.2 and GT fraction <= 0.3. "n" = kept / total fakes.


## test_coco

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 27/60 | 0.70 | 0.58 | 1.09 | 0.96 | 0.34 | 1.00 | pred -0.41 [-0.65,-0.19]; gc3 +0.10 [-0.17,+0.37]; gc4 -0.03 [-0.25,+0.16]; occ -0.66 [-0.84,-0.49] |

## test_in

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 50/60 | 0.84 | 0.33 | 0.51 | 0.92 | 0.34 | 0.99 | pred -0.66 [-0.73,-0.56]; gc3 -0.47 [-0.59,-0.33]; gc4 -0.07 [-0.17,+0.03]; occ -0.65 [-0.76,-0.54] |

## test_lama

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 51/60 | 0.88 | 0.39 | 1.00 | 0.87 | 0.36 | 1.26 | pred -0.86 [-1.19,-0.61]; gc3 -0.26 [-0.48,-0.02]; gc4 -0.38 [-0.78,-0.08]; occ -0.90 [-1.26,-0.61] |

## test_sdxl

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 56/60 | 0.88 | 0.26 | 0.43 | 0.90 | 0.36 | 0.85 | pred -0.59 [-0.65,-0.52]; gc3 -0.42 [-0.49,-0.33]; gc4 +0.05 [-0.02,+0.13]; occ -0.48 [-0.56,-0.40] |

## Overshoot: share of curves rising above 1.05 (restoring patches made the image look MORE fake)

| model | gc3 | gc4 | occ | oracle | pred | random |
|---|---|---|---|---|---|---|
| dino | 0.44 | 0.39 | 0.14 | 0.43 | 0.39 | 0.43 |