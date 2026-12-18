# Plain-language layer: automatic evaluation

Model `lora_b`. Rules fitted on the SD1.5 val split only:
```
{
 "t": 0.7,
 "tau": 0.9877931475639343,
 "margin": 0.01,
 "stab": 0.9,
 "q_low": 80,
 "min_rel": 0.7,
 "val_miss": {
  "clean": 0.10067114093959731,
  "jpeg75": 0.2483221476510067
 },
 "stab_gap_val": 0.04450139794967378,
 "rel": {
  "a0c0u0n0": 0.9056589996349033,
  "a0c0u0n1": 0.8166953528399311,
  "a0c1u0n0": 0.8047103668912939,
  "a0c1u0n1": 0.6521084337349398,
  "a1c0u0n0": 0.9838664421997755,
  "a1c0u0n1": 0.8298898071625345,
  "a1c0u1n0": 0.990530303030303,
  "a1c0u1n1": 0.7785812672176309,
  "a1c1u0n0": 0.956008953168044,
  "a1c1u0n1": 0.8036796536796537,
  "a1c1u1n0": 0.8632756132756133,
  "a1c1u1n1": 0.6251803751803752,
  "a0c0u1n0": 0.8433734939759037,
  "a0c0u1n1": 0.8433734939759037,
  "a0c1u1n0": 0.8433734939759037,
  "a0c1u1n1": 0.8433734939759037
 },
 "rel_n_val": {
  "a0c1u0n0": 167,
  "a0c0u0n0": 155,
  "a1c0u1n0": 82,
  "a1c1u0n0": 78,
  "a1c0u0n0": 44,
  "a1c1u0n1": 25,
  "a1c0u1n1": 12,
  "a1c1u1n1": 11,
  "a1c1u1n0": 11,
  "a0c1u0n1": 6,
  "a0c0u0n1": 4,
  "a1c0u0n1": 1
 }
}
```

## 1. Verdicts

Fakes should be "edited", reals "none". "Decided acc." = accuracy when the tool does not say inconclusive. "Binary acc." = plain score >= tau, for comparison.

| set | cond | fakes: edited / inconcl. / none | reals: edited / inconcl. / none | decided acc. | coverage | binary acc. |
|---|---|---|---|---|---|---|
| test_coco | clean | 81% / 0% / 19% | 4% / 0% / 96% | 0.883 | 100% | 0.883 |
| test_coco | jpeg75 | 65% / 14% / 21% | 3% / 7% / 90% | 0.866 | 90% | 0.847 |
| test_in | clean | 91% / 0% / 9% | 1% / 0% / 99% | 0.953 | 100% | 0.953 |
| test_in | jpeg75 | 74% / 9% / 17% | 1% / 8% / 91% | 0.901 | 91% | 0.860 |
| test_lama | clean | 77% / 0% / 23% | 0% / 0% / 100% | 0.887 | 100% | 0.887 |
| test_lama | jpeg75 | 54% / 13% / 33% | 2% / 2% / 96% | 0.809 | 93% | 0.787 |
| test_sdxl | clean | 91% / 0% / 9% | 1% / 0% / 99% | 0.947 | 100% | 0.947 |
| test_sdxl | jpeg75 | 86% / 5% / 9% | 3% / 5% / 92% | 0.937 | 95% | 0.913 |

## 2. Is the reliability badge honest?

Honest = what the card promised matches how often the tool was actually right (right = flags a fake with IoU >= 0.3, or leaves a real unflagged).

| cond | badge | n | promised (fitted on val) | observed (test) |
|---|---|---|---|---|
| clean | High | 440 | 0.99 | 0.99 |
| clean | Low | 96 | 0.79 | 0.75 |
| clean | Medium | 664 | 0.91 | 0.88 |
| jpeg75 | High | 266 | 0.96 | 0.97 |
| jpeg75 | Low | 899 | 0.79 | 0.79 |
| jpeg75 | Medium | 35 | 0.86 | 0.83 |

Every card says "answers like this were right about N times out of 10". Calibration error (weighted mean |promised - observed| over buckets): 0.032. Inconclusive cards are included.

Reals the tool calls "edited" (false alarms) per badge: High 4, Medium 3, Low 17

## 3. Are the text's claims true? (fakes called "edited")

| set | cond | outline touches the real edit | stated location = true location (3x3 grid) | stated size within 2x of true size |
|---|---|---|---|---|
| test_coco | clean | 100% | 77% | 93% |
| test_coco | jpeg75 | 100% | 77% | 88% |
| test_in | clean | 100% | 91% | 95% |
| test_in | jpeg75 | 100% | 85% | 91% |
| test_lama | clean | 100% | 93% | 97% |
| test_lama | jpeg75 | 100% | 86% | 94% |
| test_sdxl | clean | 100% | 93% | 99% |
| test_sdxl | jpeg75 | 99% | 92% | 91% |

## 4. Readability of the full (level-3) text

Flesch Reading Ease 73 (60-70 = plain English), Flesch-Kincaid grade 5.3, 145 words on average.

Why the badge was lowered (share of all test images): compressed 50%, unstable 17%, borderline 13%