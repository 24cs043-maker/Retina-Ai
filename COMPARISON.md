For the current release, see [Ensemble versus Patch](PATCHES.md). Earlier results follow.

# Fusion and Ensemble | Test results

**Ensemble correctly graded 5,620 of 7,962 photographs (70.59%).** It gained 101 correct grades over Fusion. Reaching 90% on this set would require another 1,546 correct grades. The external FDR26 score was 26.04%, down from 26.41%. These are exploratory results from previously examined public benchmarks. Do not use the software for patient care.

## Choosing a research mode

- **Ensemble** achieved the highest exact five-grade accuracy here. It recognized 24 of 533 mild photographs. It missed every mild grade in the DDR, EyePACS and IDRiD grading subsets. A high score on the more frequent grades hides that weakness.
- **Ensemble Mild review** recognized 59 mild grades. Of 222 predictions of mild disease, only 59 were correct. Compared with Fusion, it mislabeled 78 additional normal images as mild. It still graded 389 mild photographs as normal. It is useful for examining errors and cannot rule out disease.
- **Region** adds a separate lesion overlay to any grader. The comparisons use Fusion as the baseline. The original default and all earlier grading modes remain available.

## Grading on the same five internal sets

| Grader | Correct | Accuracy | Balanced accuracy | Mild correct | Mild recall | Mild precision | Normal called mild | Mild called normal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fusion | 5519 | 69.32% | 39.91% | 19 | 3.56% | 50.00% | 3 | 421 |
| Mild specialist | 5487 | 68.91% | 44.41% | 50 | 9.38% | 25.25% | 105 | 367 |
| Ordinal Hierarchical | 5583 | 70.12% | 41.25% | 28 | 5.25% | 49.12% | 14 | 415 |
| Ensemble | 5620 | 70.59% | 43.72% | 24 | 4.50% | 61.54% | 5 | 414 |
| Ensemble Mild review | 5575 | 70.02% | 44.55% | 59 | 11.07% | 26.58% | 81 | 389 |

The 7,962 images include 533 mild and 4,690 normal photographs. All predictions count, including uncertain results. These scores precede the application's quality and fundus checks. Balanced accuracy averages recall across grades. Mild recall measures the proportion of all true grade 1 cases correctly graded. Mild precision measures the proportion of grade 1 predictions that were correct.

Using a separate binary test at a summed grade 2–4 score of 0.50, sensitivity fell from 54.87% to 53.45% for Ensemble and 50.20% for Mild review. Specificity rose from 93.74% to 95.33% and 96.09%. This threshold test measures a different task.

### Exact five-grade agreement

| Test set | Images | Fusion | Mild specialist | Ordinal Hierarchical | Ensemble | Ensemble Mild review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All five test sets | 7962 | 69.32% | 68.91% | 70.12% | 70.59% | 70.02% |
| DDR | 3690 | 66.10% | 67.62% | 66.42% | 66.91% | 66.86% |
| EyePACS | 3442 | 73.45% | 70.89% | 74.87% | 75.16% | 74.14% |
| RetinaMNIST+ | 400 | 61.50% | 61.50% | 60.50% | 61.75% | 62.50% |
| APTOS filtered | 328 | 75.00% | 75.61% | 79.88% | 79.27% | 78.35% |
| IDRiD cleaned | 102 | 58.82% | 56.86% | 50.00% | 55.88% | 48.04% |
| FDR26 · external | 2999 | 26.41% | 26.81% | 25.04% | 26.04% | 27.41% |
| DDR · 8 flagged images excluded | 3682 | 66.11% | 67.65% | 66.40% | 66.92% | 66.87% |

The first row pools the five internal sets by image count. FDR26 uses a different grading protocol and is reported separately. The last DDR row checks the effect of excluding eight possible near-matches. Do not add these last two rows to the pooled result.

### Number of mild cases assigned grade 1

| Test set | Mild photos | Fusion | Mild specialist | Ordinal Hierarchical | Ensemble | Ensemble Mild review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| All five test sets | 533 | 19 | 50 | 28 | 24 | 59 |
| DDR | 189 | 0 | 0 | 0 | 0 | 4 |
| EyePACS | 255 | 0 | 23 | 0 | 0 | 10 |
| RetinaMNIST+ | 46 | 0 | 3 | 3 | 1 | 15 |
| APTOS filtered | 38 | 19 | 24 | 25 | 23 | 28 |
| IDRiD cleaned | 5 | 0 | 0 | 0 | 0 | 2 |
| FDR26 · external | 701 | 4 | 64 | 1 | 5 | 51 |
| DDR · 8 flagged images excluded | 187 | 0 | 0 | 0 | 0 | 4 |

## Lesion detection

| Cohort | Lesion | Version | Tiny hits | All hits | Missed | Extra marks | Precision | Recall | F1 | Pixel Dice |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IDRiD (27) | Microaneurysms | Fusion | 109 / 276 | 652 | 391 | 664 | 49.54% | 62.51% | 55.28% | 47.89% |
| IDRiD (27) | Microaneurysms | Region | 145 / 276 | 682 | 361 | 629 | 52.02% | 65.39% | 57.94% | 49.35% |
| IDRiD (27) | Haemorrhages | Fusion | 0 / 7 | 323 | 195 | 809 | 28.53% | 62.36% | 39.15% | 42.92% |
| IDRiD (27) | Haemorrhages | Region | 0 / 7 | 357 | 161 | 602 | 37.23% | 68.92% | 48.34% | 51.35% |
| DDR (30) | Microaneurysms | Fusion | 54 / 128 | 133 | 113 | 441 | 23.17% | 54.07% | 32.44% | 23.63% |
| DDR (30) | Microaneurysms | Region | 63 / 128 | 139 | 107 | 477 | 22.56% | 56.50% | 32.25% | 22.43% |
| DDR (30) | Haemorrhages | Fusion | 2 / 221 | 151 | 579 | 362 | 29.43% | 20.68% | 24.30% | 20.42% |
| DDR (30) | Haemorrhages | Region | 9 / 221 | 162 | 568 | 176 | 47.93% | 22.19% | 30.34% | 22.57% |

The Region layer found 36 more tiny microaneurysms on IDRiD and nine more on DDR. Microaneurysm false marks fell by 35 on IDRiD and increased by 36 on DDR. On DDR, microaneurysm F1 dipped slightly. Tiny haemorrhage detection remains particularly weak. The Region layer found none of seven on IDRiD and nine of 221 on DDR.

A tiny lesion is a connected reference region with 1–6 pixels on a 512 × 512 mask. Any overlap counts and each region can match once. An extra mark is an unmatched predicted region. Merged lesions allow ambiguous matches. Regions within a photograph are correlated. The two small sets do not establish clinical performance.

## Reproducing and inspecting the results

Open **Training results** to switch models, inspect the five-by-five confusion matrices and compare both lesion sets. The two CSV files at the project root contain the underlying metrics as fractions. The frozen results and model hashes are under model/studies/local28. See [ENSEMBLE-TRAINING.md](ENSEMBLE-TRAINING.md) for the training splits, source terms and commands.
