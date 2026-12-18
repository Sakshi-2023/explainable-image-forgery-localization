# Explainable Image Forgery Detection and Localization

B.Tech project (BTP) by Sakshi Saxena.

Diffusion inpainting can change one part of a photo and leave the rest authentic, so a useful detector has to show *where* the edit is. This project extends [TruFor](https://github.com/grip-unina/TruFor) to localize AI inpainting from generators it was not trained on, keeps it working after JPEG compression, and explains its output to experts and non-experts.

![Localization and explanation maps for an SD1.5 edit](docs/maps_sd15.png)

*Left to right: edited image, ground truth, predicted map, Seg-Grad-CAM (stages 3 and 4), occlusion map, unreliability map. Shown for the first DINOv2-S adapter.*

## Results

Mean IoU on edited images at a fixed 0.5 threshold, 150 edited images per set. The model is trained only on Stable Diffusion 1.5 edits.

| Test set | TruFor, clean | Ours, clean | TruFor, JPEG 75 | Ours, JPEG 75 |
|---|---|---|---|---|
| SD1.5 (seen generator) | 0.546 | **0.698** | 0.188 | **0.562** |
| SDXL (unseen) | 0.717 | 0.744 | 0.470 | **0.648** |
| LaMa (unseen) | 0.401 | **0.605** | 0.061 | **0.448** |
| CocoGlide / GLIDE (unseen) | 0.314 | **0.613** | 0.159 | **0.548** |

Bold: the paired-bootstrap 95% CI of the gain excludes zero. "Ours" is `lora_b`, seed 0. A second seed gives 0.718 / 0.769 / 0.532 / 0.619 on clean images. Full tables: [IMPROVE_TABLES.md](experiments/improve/results/IMPROVE_TABLES.md), [PENDING_TABLES.md](experiments/improve/results/PENDING_TABLES.md).

## Method

- **Base:** official TruFor weights, kept frozen.
- **Added stream:** DINOv2-B (with registers), tuned with LoRA (r = 16), fused into TruFor at four scales through a zero-initialised adapter.
- **Training:** cross-entropy + Dice loss with JPEG, resize, blur and noise augmentation.
- **Data:** COCO val2017 photos inpainted with SD1.5, SDXL and LaMa, then pasted back so only masked pixels change. Splits are disjoint by source photo, and CocoGlide source images are excluded.

## What the experiments showed

1. **Baseline reproduced.** TruFor on CocoGlide gives pixel F1 0.720 (best threshold) and image AUC 0.752, the same as the paper.
2. **Frequency branches did not help.** High-pass and DCT branches were no better than a capacity-matched control with no extra input (−0.007 and −0.019 IoU, CIs include zero). [Details](experiments/frequency_closure/results/RESULTS.md)
3. **DINOv2 features did.** Against the same kind of control, they added +0.04 to +0.10 IoU on three unseen generators. [Details](experiments/cross_generator/results/RESULTS.md)
4. **The first adapter had learned a shortcut.** Its IoU on SD1.5 fell from 0.67 to 0.12 at JPEG 90. Without augmentation the larger model also collapses (0.744 to 0.076 at JPEG 75), so augmentation is what fixes it. [Details](experiments/explainability/results/ROBUST_TABLES.md)
5. **Not every explanation map is faithful.** For the DINOv2-S adapter, the prediction and occlusion maps pass a restoration-deletion test on all four sets; stage-4 Grad-CAM is weak. [Details](experiments/explainability/results/XAI_FAITHFULNESS_RESCALED.md)
6. **Plain-language cards with a calibrated reliability statement.** The stated reliability is within 0.03 of observed accuracy on average. [Details](experiments/lay/lay/LAY_TABLES.md)

## Limitations

- The model still flags about 15% of an unedited photo that has passed through the Stable Diffusion VAE, so some VAE shortcut remains. `V2_Colab.ipynb` is set up to address this; its results are not included yet. [Details](experiments/improve/results/ROUND2_TABLES.md)
- The gain over TruFor on clean SDXL images is not significant for seed 0.
- The plain-language cards have only been evaluated automatically, not with users.

## Repository layout

| Folder | Contents |
|---|---|
| `experiments/track_a_benchmark` | TruFor benchmark on CocoGlide and IMD2020 |
| `experiments/frequency_closure` | Controlled test of frequency branches |
| `experiments/gen_inpaint` | Inpainting dataset generation |
| `experiments/cross_generator` | DINOv2 adapter, tested on unseen generators |
| `experiments/explainability` | Explanation maps, faithfulness and robustness tests |
| `experiments/improve` | Final LoRA model, ablations and stress tests |
| `experiments/lay` | Plain-language explanation cards |
| `notebooks` | Early exploration, outputs removed |

## Running it

The experiments were run on a Google Colab T4. Each `*_Colab.ipynb` contains its own setup and scripts; the first cells list the files it expects in Google Drive. Run them in this order:

1. `gen_inpaint/GenerateInpaint_Colab.ipynb`
2. `cross_generator/CrossGenerator_Colab.ipynb`
3. `explainability/Explainability_Colab.ipynb`
4. `improve/Improve_Colab.ipynb`, then `Pending_Colab.ipynb` and `Round2_Colab.ipynb`
5. `lay/Lay_Colab.ipynb`

Datasets and weights are not included. Get TruFor and CocoGlide from the [TruFor repository](https://github.com/grip-unina/TruFor), DINOv2 from [facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), and images from [COCO](https://cocodataset.org). Each has its own licence; check TruFor's terms before any non-research use.

## References

- Guillaro et al., *TruFor: Leveraging All-Round Clues for Trustworthy Image Forgery Detection and Localization*, CVPR 2023
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022
- Xu et al., *FakeShield: Explainable Image Forgery Detection and Localization via Multi-modal Large Language Models*, ICLR 2025
