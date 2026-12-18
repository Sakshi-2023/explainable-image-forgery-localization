# Faithfulness, rescaled deletion (lower = more faithful; 0 = instant drop to the authentic level)

Kept images with an authentic-vs-fake mass gap >= 0.2 and GT fraction <= 0.3. "n" = kept / total fakes.


## test_coco

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 24/60 | 0.73 | 0.62 | 1.35 | 1.03 | 0.40 | 1.06 | pred -0.44 [-0.63,-0.26]; gc3 +0.28 [-0.13,+0.87]; gc4 -0.03 [-0.20,+0.15]; occ -0.67 [-0.80,-0.55] |
| vanilla | 24/60 | 0.56 | 0.75 | 0.51 | 0.87 | 0.19 | 0.54 | pred +0.21 [-0.10,+0.56]; gc3 -0.02 [-0.22,+0.17]; gc4 +0.34 [-0.01,+0.76]; occ -0.34 [-0.46,-0.22] |

## test_in

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 49/60 | 0.89 | 0.34 | 0.57 | 0.88 | 0.33 | 1.06 | pred -0.72 [-0.80,-0.65]; gc3 -0.49 [-0.58,-0.38]; gc4 -0.18 [-0.32,-0.06]; occ -0.72 [-0.92,-0.58] |
| vanilla | 27/60 | 0.61 | 0.71 | 0.63 | 0.50 | 0.43 | 0.87 | pred -0.17 [-0.58,+0.49]; gc3 -0.24 [-0.51,+0.06]; gc4 -0.37 [-0.67,-0.03]; occ -0.45 [-0.76,-0.10] |

## test_lama

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 51/60 | 0.88 | 0.46 | 0.90 | 0.87 | 0.40 | 1.21 | pred -0.76 [-1.01,-0.55]; gc3 -0.31 [-0.51,-0.10]; gc4 -0.34 [-0.69,-0.06]; occ -0.81 [-1.11,-0.57] |
| vanilla | 26/60 | 0.49 | 0.95 | 0.48 | 0.34 | 0.75 | 0.70 | pred +0.25 [-0.34,+0.99]; gc3 -0.22 [-0.42,-0.01]; gc4 -0.36 [-0.59,-0.12]; occ +0.05 [-0.64,+1.01] |

## test_sdxl

| model | n | median gap | pred | gc3 | gc4 | occ | random | map minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|
| dino | 55/60 | 0.92 | 0.25 | 0.48 | 0.81 | 0.32 | 0.88 | pred -0.63 [-0.70,-0.57]; gc3 -0.39 [-0.48,-0.31]; gc4 -0.06 [-0.15,+0.02]; occ -0.56 [-0.62,-0.49] |
| vanilla | 39/60 | 0.69 | 0.19 | 0.43 | 0.39 | 0.25 | 0.64 | pred -0.46 [-0.59,-0.32]; gc3 -0.22 [-0.39,-0.02]; gc4 -0.26 [-0.44,-0.02]; occ -0.40 [-0.53,-0.24] |

## Overshoot: share of curves rising above 1.05 (restoring patches made the image look MORE fake)

| model | gc3 | gc4 | occ | oracle | pred | random |
|---|---|---|---|---|---|---|
| dino | 0.43 | 0.35 | 0.12 | 0.41 | 0.40 | 0.42 |
| vanilla | 0.58 | 0.61 | 0.26 | 0.53 | 0.62 | 0.39 |