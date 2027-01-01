# RetinaAI V1.0 training record

## Main result

The target was at least 90% exact agreement across five severity grades. None of the graders met it. The original default and all 12 Keras files from the Baseline release are unchanged. Three new Keras networks are supplied for research. These scores describe individual experiments, with no evidence of safety for clinical use.

| Grader-only test | Images | Baseline Mixed | Spatial Three-source | Spatial |
| --- | ---: | ---: | ---: | ---: |
| RetinaMNIST+ | 400 | 64.00% | 61.25% | 66.00% |
| IDRiD cleaned | 102 | 57.84% | 62.75% | 61.76% |
| APTOS filtered | 328 | 45.43% | 77.74% | 78.66% |
| FDR26 external | 2,999 | 26.81% | 21.94% | 23.21% |

**Transfer is a major limitation.** Both new models assigned zero of five mild IDRiD cases to the correct grade. The Spatial model correctly graded only 10 of 46 mild RetinaMNIST+ images. The wider distribution of FDR26 images, grading conventions, camera differences and preprocessing warrant further study. This experiment cannot isolate the reason for poor transfer. The mixed grader is the comparison model from Baseline, distinct from the older default classifier.

Each row compares the same images before quality and fundus checks. A correct grade is the largest class probability matching the reference. Thresholded referral scores, ROC AUC and lesion overlap answer separate questions. Full confusion matrices, threshold metrics and calibration errors appear under model/studies/multi and model/studies/spatial. In the app open Training results, then Errors by grade and dataset.

## Grading methods

- RetinaMNIST+ and cleaned IDRiD retain the exact Baseline assignments. The IDRiD grading set had six duplicate pairs removed in Baseline. The older test results informed further development and the spatial experiment followed inspection of Three-source results. These comparisons are exploratory.
- The additional 224-pixel APTOS distribution had 3,662 images. A conservative perceptual similarity screen excluded 1,479 images with another candidate at Hamming distance at most four from their 63-bit DCT signature. This can remove distinct eyes with similar appearance and bias scores. It does not prove all excluded images are duplicates. Stratified splits after exclusion produced 1,637 training, 218 validation and 328 test images. The APTOS score cannot be extrapolated to the complete dataset.
- In total 3,046 photos were used for fitting and 411 for validation. The models used published image-level splits or local stratified splits. Patient separation and cross-source overlap remain unverified. Neither model was trained on patient records from the app.
- Three-source used frozen EfficientNetB0 features with four nonlinear heads trained for 18 epochs. Validation selected two heads from epoch 12. The saved network combines them within a single dense layer pair. Spatial uses frozen intermediate EfficientNetB0 maps with two learned convolution layers ahead of global pooling. It ran 24 epochs, retaining epoch 12. Both retain a frozen ImageNet backbone. Model selection used mean validation accuracy across the three sources minus 0.025 times mean validation log loss.
- Horizontal reflections were used during training. Inference averages logits from the padded image and its horizontal reflection, then applies temperature scaling fitted on validation data. Use the application or tools.bridge to reproduce this two-view prediction. A single forward pass through the Keras file omits this step. The displayed gradient explanations describe only the original orientation.
- FDR26 was reserved for external evaluation. Matching by identifier left 2,999 labelled images out of 3,000 files and 3,000 metadata rows. One mismatched row and file were excluded without guessing their correspondence. No FDR26 labels entered training or calibration. The recorded reference grades use ALFEDIAM stages 0 through 4. Comparability with the other grading protocols is uncertain.

## Red lesion model

A new U-Net uses two green-channel contrast scales and a red-channel contrast signal, with local variance normalization. Training used 43 IDRiD and 29 DDR photographs with both mask types. The DDR examples were complete downloads from a randomly ordered subset of the training partition. The training run used 2,100 updates with eight 96 × 96 patches each, prioritizing annotated regions. Input maps are 1,536 × 1,024 pixels. The selected checkpoint at step 1,800 and thresholds of 0.36 for microaneurysms and 0.72 for haemorrhages were selected on the same 11 IDRiD validation images as Baseline.

The same 27 IDRiD test photos and 512 × 512 ground-truth masks were used for all rows. The new model sees more source detail before its probability maps are reduced to that comparison grid. The app requires at least 768 pixels on the shorter side for the detail branch. This is an engineering guardrail, with no clinical validation.

| Region | Method | Pixel Dice | Region precision | Region recall | Extra regions | Missed regions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Microaneurysms | Baseline | 0.79% | 2.93% | 23.30% | 8,060 | 800 |
| Microaneurysms | Spatial raw | 43.47% | 30.53% | 77.28% | 1,834 | 237 |
| Microaneurysms | Spatial filtered | 45.33% | 45.55% | 62.80% | 783 | 388 |
| Haemorrhages | Baseline | 11.31% | 9.20% | 35.91% | 1,836 | 332 |
| Haemorrhages | Spatial raw | 39.38% | 13.35% | 80.12% | 2,693 | 103 |
| Haemorrhages | Spatial filtered | 40.18% | 21.19% | 67.37% | 1,298 | 169 |

The region check uses 8-connected components and one-to-one maximum matching for any pixel overlap. This permissive criterion can count marginal contact and neighbouring lesions may merge. Region recall does not establish that an entire lesion was segmented. Pixel Dice pools foreground overlap across the test set. Empty predictions cannot exclude disease.

After inspecting unfiltered results, an exploratory size filter was added. The minimum area was selected on validation data by maximizing region F1 among cutoffs preserving at least 98% of unfiltered validation Dice. The selected minima were 6 and 16 pixels respectively on the scoring grid. These filters discard some true small objects. Training results exposes both operating points. The combined overlay uses the filtered maps. Thresholds, histories and raw counts are under model/studies/detail. Vessel, exudate and disc models remain as in Baseline. Mask output is never an input to either grader.

## Reproduction

Use Python 3.12 in the project environment. The download manifest includes 103 source files totalling 2,803,573,229 bytes for both releases. The ZIP omits raw data, cached features and local databases. Use a fresh data folder and empty run paths. The scripts use the included Baseline backbone. Numerical results can vary between systems. Keep the same source versions, class mapping and fold assignments. The downloader checks byte counts and SHA-256 and leaves existing mismatched files alone.

```text
python -m tools.fetch_public public_data --only retina grading lesions aptos ddr fdr
python -m tools.fetch_public public_data --check --only retina grading lesions aptos ddr fdr
python -m tools.grade_data public_data runs/features aptos idrid retina
python -m tools.multi_grade runs/features runs/multi
python -m tools.spatial public_data runs/spatial_cache runs/spatial
python -m tools.transfer22 public_data runs/features runs/multi
python -m tools.transfer22 public_data runs/features runs/spatial --spatial
python -m tools.red_data public_data runs/patches
python -m tools.red_train runs/patches runs/detail
python -m tools.objects22 public_data runs/patches runs/detail
python -m tools.red_filter runs/patches runs/detail
```

Keep the runs directory separate from installed weights. For further improvement, obtain patient-grouped examples with expert adjudication of mild and adjacent grades, and a new external evaluation set. Test across sites and cameras before considering clinical use.

## Additional sources and attribution

- Asia Pacific Tele-Ophthalmology Society, [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection). The [bumbledeep distribution](https://huggingface.co/datasets/bumbledeep/aptos) credits Sovit Ranjan Rath and marks its resized release MIT. Check the original data terms independently before redistribution.
- Tao Li and colleagues, [DDR](https://github.com/nkicsl/DDR-dataset), [Information Sciences, 2019](https://doi.org/10.1016/j.ins.2019.06.011). Downloaded via the [ctmedtech mirror](https://huggingface.co/datasets/ctmedtech/DDR-dataset). The original DDR authors specify [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The detailed red lesion branch is supplied on these non-commercial share-alike terms. See model/studies/detail/NOTICE.md.
- Sanae Lamti, [FDR26](https://doi.org/10.5281/zenodo.23101200), 2026, CC BY 4.0. Source metadata also uses the earlier name FDR25.
- See [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and STUDIES.md for the original datasets and model credits. Processing changes are described above. No endorsement by the data providers is implied.
