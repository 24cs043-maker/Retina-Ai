# RetinaAI V1.0 | Local combination study

The combined grader assigned the exact reference grade to **5,519 of 7,962 photographs (69.32%)**. Against the Pilot pilot it corrected 636 grades and lost 369, a net gain of 267. The largest test sets, DDR and EyePACS, contributed 7,132 photos. The combined model led on EyePACS and trailed at least one individual model on each of the other four internal sets. Accuracy fell to **26.41%** on FDR26. The 90% target remains open.

**Research only.** All 19 correct mild grades came from APTOS. The combination assigned grade 0 to 421 of 533 grade 1 photographs. The external score, missed lesions and loss of sensitivity make these results unsuitable for patient care. The original default is unchanged.

## Matched grading comparisons

Each row uses the same images for all four graders. Exact agreement means the model's highest scoring grade matches the reference label from 0 through 4. These results precede the application’s quality and fundus checks. They include predictions flagged as uncertain.

| Cohort | Images | Spatial | Spatial Three-source | Pilot pilot | Fusion |
| --- | ---: | ---: | ---: | ---: | ---: |
| Five sets pooled | 7,962 | 63.18% | 63.24% | 65.96% | 69.32% |
| DDR | 3,690 | 54.88% | 56.48% | 68.51% | 66.10% |
| EyePACS | 3,442 | 70.34% | 69.35% | 64.44% | 73.45% |
| APTOS filtered | 328 | 78.66% | 77.74% | 71.04% | 75.00% |
| RetinaMNIST+ | 400 | 66.00% | 61.25% | 55.75% | 61.50% |
| IDRiD cleaned | 102 | 60.78% | 62.75% | 49.02% | 58.82% |
| DDR without eight flagged images | 3,682 | 54.83% | 56.49% | 68.52% | 66.11% |
| FDR26 external | 2,999 | 23.11% | 21.91% | 27.88% | 26.41% |

The pooled result counts each internal test photograph once. The filtered DDR row removes possible near-matches flagged in the earlier study. It overlaps the DDR row. FDR26 uses a different grading protocol and has 2,999 matched identifiers. All graders were re-evaluated on the same padded 224 × 224 RGB arrays converted to 8-bit values. Differences in saved input precision and preprocessing can change results slightly from archived comparisons.

| Grader | Correct | Mild correct | Balanced accuracy | Sensitivity | Specificity | Quadratic kappa |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | 5030 | 39 / 533 | 39.35% | 37.90% | 95.25% | 0.480 |
| Spatial Three-source | 5035 | 43 / 533 | 39.10% | 35.78% | 95.29% | 0.481 |
| DDR pilot | 5252 | 4 / 533 | 39.67% | 64.40% | 84.26% | 0.584 |
| Fusion | 5519 | 19 / 533 | 39.91% | 54.87% | 93.74% | 0.595 |

Balanced accuracy averages the recall of the five grades. Sensitivity and specificity use a separate binary measure where the sum of grade 2–4 probabilities must reach 0.50. The Fusion model improved specificity and reduced sensitivity relative to the pilot. The binary measure cannot be used as five-grade accuracy.

## How the models were combined

The frozen Spatial, Spatial Three-source and Pilot CPU pilot graders each process an image and its horizontal reflection. The app shares the matching early layers and checks equivalence against each full network on startup of this mode. A fitted multinomial logistic regression combines their calibrated class scores and internal features. Large disagreements or grades on opposite sides of the grade 2 boundary mark the result uncertain. Grad-CAM and optional Integrated Gradients use all three networks and both orientations. The maps explain scores and are separate from the lesion detections.

The local CPU fit used 6,436 images from the original validation partitions. These images now serve as training data for the combination. Four grouped folds compared 15 settings for model inputs, regularization and grade weighting. The selection score used pooled and per-source accuracy, balanced accuracy, mild recall and log loss. Temperature was chosen using out-of-fold scores. EyePACS images share groups by patient filename. Other sources use image groups, so patient separation across all sets is unverified. The fitting program does not load the test or external files. Earlier development has examined these benchmarks. A new independent patient-level evaluation is still needed.

## Red lesion review

The Spatial high-resolution network runs on the original, horizontally flipped, vertically flipped and doubly flipped views. The code restores orientation, averages the score maps, then combines local means, peaks and support from the Spatial and Pilot filters. The new rules were selected on 11 IDRiD validation images. No new lesion network was trained. The additional layers leave the existing grade, standard combined overlay and area estimates unchanged.

| Lesion | Version | Tiny hits | All hits | Missed | Extra | Precision | Recall | F1 | Pixel Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Microaneurysms | Spatial | 105 / 276 | 655 | 388 | 783 | 45.55% | 62.80% | 52.80% | 45.33% |
| Microaneurysms | Pilot | 107 / 276 | 662 | 381 | 799 | 45.31% | 63.47% | 52.88% | 44.85% |
| Microaneurysms | Fusion | 109 / 276 | 652 | 391 | 664 | 49.54% | 62.51% | 55.28% | 47.89% |
| Haemorrhages | Spatial | 0 / 7 | 349 | 169 | 1298 | 21.19% | 67.37% | 32.24% | 40.18% |
| Haemorrhages | Pilot | 0 / 7 | 357 | 161 | 1031 | 25.72% | 68.92% | 37.46% | 41.50% |
| Haemorrhages | Fusion | 0 / 7 | 323 | 195 | 809 | 28.53% | 62.36% | 39.15% | 42.92% |

These 27 previously examined IDRiD test photographs provide limited evidence. Tiny means 1–6 connected pixels on a 512 × 512 reference mask. One overlapping pixel permits a match. Each region can match once. Merged regions can have ambiguous assignments. Four views found two more tiny microaneurysms in total than Pilot and reduced extra marks for both types. They also missed ten more microaneurysms and 34 more haemorrhages across all sizes. Every filter missed all seven tiny haemorrhages.

## Reproducibility

See [the data credits](gpu/CREDITS.md), [Spatial experiments](EXPERIMENTS.md) and [Pilot notes](PILOT.md) for earlier training, split checks and limitations. The new weights, selection scores, results, confusion matrices and lesion rules are in `model/studies/fusion`. No case records or raw datasets are shipped.

To reproduce the study locally, use a separate working copy. These optional commands overwrite its research outputs. Install requirements and supply authorized data matching `gpu/sources.json` under grading_data and the FDR26 files from `tools/public_sources.json` under external_data. Prepare the IDRiD patch cache as described in the Spatial notes. Keep all intermediate data private. Run from the project root.

```sh
python -m gpu.extract24 grading_data external_data runs/features24
python -m gpu.fit24 runs/features24
python -m gpu.evaluate24 runs/features24
python -m tools.lesion_views PATCH_CACHE runs/lesion24
python -m tools.select_views runs/lesion24
python -m unittest discover -s tests -v
```

No Colab runtime or GPU is required. Use the packaged parameters for inference. A fresh fit may vary by software and hardware.
