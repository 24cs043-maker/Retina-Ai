# RetinaAI V1.0 research results

This release freezes the available models. The default remains Original 224. The new optional grader is the CPU pilot checkpoint. These exploratory results do not establish safety for diagnosis or treatment. The 90% exact five-grade accuracy goal remains open.

## What finished

- The local pilot started from Spatial Spatial, then updated EfficientNet block 6d and the grading layers on 1,536 DDR photographs for two epochs. It selected epoch 2 on a separate 384-image validation sample. Accuracy on that sample rose from 61.20% to 78.13%, with only one of 30 mild cases correctly graded. Validation was also used for temperature calibration.
- A separate experiment in Google Colab verified TensorFlow 2.22 on an NVIDIA Tesla T4. It prepared 37,326 training, 6,436 validation and 7,962 test examples from five datasets. The first epoch produced a checkpoint and a measured change of 0.50559 in the final block's weight norm difference. The last observed session was still executing. No final GPU export or final GPU scores were recovered. No GPU checkpoint is included or used in these comparisons.
- The public DDR and EyePACS inputs contained 47,630 labeled examples. Excluding every occurrence of exact repeated file bytes removed 193 entries. The prepared splits group both eyes of each EyePACS patient by filename. That does not establish patient separation across all other sources. No local patient records were used for training.

## Test results

Each accuracy is the percentage of photographs with the exact reference grade, from 0 to 4. Grade 1 is mild. Rows use matching photographs for the two models. Inference averages log probabilities over two orientations and applies the temperature from the corresponding model card. Results precede the application's image quality and fundus checks.

| Test set | Images | Spatial Spatial | DDR pilot | Mild correct, Spatial | Mild correct, pilot |
| --- | ---: | ---: | ---: | ---: | ---: |
| DDR | 3,690 | 54.88% | 68.51% | 8 / 189 | 1 / 189 |
| DDR sensitivity check | 3,682 | 54.83% | 68.52% | 7 / 187 | 1 / 187 |
| EyePACS | 3,442 | 70.34% | 64.44% | 7 / 255 | 2 / 255 |
| RetinaMNIST+ | 400 | 66.00% | 55.75% | 10 / 46 | 1 / 46 |
| IDRiD cleaned | 102 | 61.76% | 49.02% | 0 / 5 | 0 / 5 |
| APTOS filtered | 328 | 78.66% | 71.04% | 14 / 38 | 0 / 38 |
| FDR26 external | 2,999 | 23.21% | 27.94% | 64 / 701 | 10 / 701 |

The DDR sensitivity check removes eight possible near-matches flagged against the larger five-source training pool. It overlaps the main DDR row. The audit compared green-channel images resized to 64 × 64 after subtracting a Gaussian blur with sigma 1.3. It used normalized correlation of at least 0.95 in the central 40 × 40 pixels. Eleven validation images were also flagged across DDR and EyePACS. The flags are possible matches, not proof of duplicates. This check cannot rule out other overlap.

The pilot did not train on EyePACS. It inherits the Spatial model's earlier training, including the other three sources. Older benchmarks have informed development. FDR26 uses a different grading protocol, and only the 2,999 matched image identifiers were evaluated. See EXPERIMENTS.md for the earlier splits, filtering and limitations.

## Small red lesions

The Spatial network and its standard combined mask remain in place. The separate Pilot review layers reuse the same score maps. Eleven IDRiD validation images were used to choose component size, score threshold and whether a high peak can retain a small component. The search allowed no increase in unmatched regions on validation. It retained at least 95% of validation pixel Dice and allowed an absolute F1 drop of at most 0.01. The selection score was F1 plus 0.45 times tiny-region recall plus 0.15 times Dice.

The following comparison uses 27 previously examined IDRiD test photographs. Tiny means one to six connected reference pixels on the 512 × 512 mask. It is a computational definition, with no physical size implied. Any pixel overlap can count. Each region can be matched once. Multiple assignments may be possible when regions merge.

| Type | Filter | Tiny matches | All matches | Missed | Extra | Precision | Recall | Pixel Dice |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Microaneurysms | Spatial | 105 / 276 | 655 | 388 | 783 | 45.55% | 62.80% | 45.33% |
| Microaneurysms | Pilot review | 107 / 276 | 662 | 381 | 799 | 45.31% | 63.47% | 44.85% |
| Haemorrhages | Spatial | 0 / 7 | 349 | 169 | 1298 | 21.19% | 67.37% | 40.18% |
| Haemorrhages | Pilot review | 0 / 7 | 357 | 161 | 1031 | 25.72% | 68.92% | 41.50% |

No overlay changes the predicted grade. Do not infer disease absence from a negative mask. The new filter is an exploratory comparison. It can miss lesions and produce additional marks.

## Files and reproduction

The weights, calibration, history, validation and test matrices are under model/studies/pilot. The test counts added after the CPU training report are in heldout.json, reference_sets.json and external.json. The two lesion filters and their validation and test metrics are in model/studies/detail/peak_review.json. The original Colab notebook and training ZIP were saved separately. Neither is required to use the app.

Run from the project root in the installed environment. Use a fresh directory for any new experiment. These optional commands are for reproducing research only. Training and data downloads never start automatically with the app.

- Read gpu/CREDITS.md before fetching data. The manifests in gpu/sources.json and tools/public_sources.json identify sources and SHA-256 hashes. Raw photographs are excluded.
- To reproduce the CPU pilot run `python -m gpu.train --pilot --work runs/replay`. This starts from the original Spatial weights and writes under runs/replay. New runs may vary across machines.
- With the first 18 inputs from gpu/sources.json in a directory called grading_data, run `python -m gpu.compare_frozen grading_data test`. With verified fdr.zip and fdr.xlsx in external_data, run `python -m gpu.compare_frozen external_data external`. These regenerate evaluation JSON files in the pilot directory, so run in a working copy.
- Follow EXPERIMENTS.md to prepare the IDRiD patch cache, then run `python -m tools.lesion_review PATCH_CACHE` in a working copy to regenerate the alternative filter analysis.
- For a new independent assessment, use a separate patient-level cohort with adjudicated labels and retain per-grade results. The current release is for non-commercial academic research.
