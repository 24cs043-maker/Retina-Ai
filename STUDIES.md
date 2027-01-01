# RetinaAI V1.0 experiments

These are archived results. For new models and the active red lesion layers see **EXPERIMENTS.md**.

These are local research runs using public benchmark data. Trained files, test metrics and metadata are in **model/studies**. See **Training results** in the app for the comparisons and downloadable class counts. The seven original Keras archives are unchanged and the original 224-pixel classifier remains selected by default. No model in this package has demonstrated safety for patient care.

## What changed when the data changed?

Both new graders reuse frozen ImageNet EfficientNetB0 features. Training fitted a new five-class multinomial logistic head, then exported it as a Keras softmax layer. Only the training split was augmented by horizontal reflection. The predicted grade is the largest individual probability. Sensitivity and specificity below assess a separate binary rule using the sum of probabilities for grades 2–4 at a threshold of 0.50.

| Images | Grader | Correct grade | Accuracy | Sensitivity | Specificity | ROC AUC | Quadratic kappa |
| --- | --- | --- | --- | --- | --- | --- | --- |
| RetinaMNIST+ | Original | 180/400 | 45.00% | 60.00% | 82.27% | .788 | .527 |
| RetinaMNIST+ | Retina only | 259/400 | 64.75% | 76.67% | 94.09% | .937 | .766 |
| RetinaMNIST+ | Mixed | 256/400 | 64.00% | 75.56% | 94.55% | .940 | .776 |
| IDRiD cleaned | Original | 45/102 | 44.12% | 82.54% | 76.92% | .854 | .607 |
| IDRiD cleaned | Retina only | 20/102 | 19.61% | 55.56% | 92.31% | .869 | .529 |
| IDRiD cleaned | Mixed | 59/102 | 57.84% | 85.71% | 74.36% | .909 | .688 |

These comparisons cover every image in each listed subset before quality rejection. The original model's training data and class order are unverified. The app assumes the original project's grade order. The two sources differ in cropping and image characteristics. Patient separation and overlap across sources could not be established. Exact-file checks cannot detect all near duplicates or paired eyes. Treat all results as exploratory.

1. The first model used RetinaMNIST+ at 224 pixels, with 1,080 training images, 120 validation images and 400 test images. Six regularization settings were compared using validation log loss. The selected C was 0.03. The C=1 trial hit its iteration limit. Temperature was fitted on the same validation split used for selection. The binary rule missed 42 of 180 positives. All 400 passed the fundus detector, 379 passed the quality checks and all passed the optional reference test alone. The reference profile uses PCA and shrinkage covariance on training features and a validation 99th percentile cutoff. It has no validated ability to reject unfamiliar images.
2. Applying that first grader to the 103-image IDRiD test partition gave only 19.42% five-grade accuracy. The original transfer check remains in idrid_grading.json. Before training with IDRiD, inspection of the full 413/103 release found six duplicate byte pairs. One crossed partitions and three pairs had conflicting labels. Excluding every occurrence removed eleven development images and one test image. The table uses the same cleaned set for all three graders.
3. The mixed experiment added 329 IDRiD training images and 73 validation images from a stratified split with seed 42, for totals of 1,409 and 193. Its head reused C=0.03. Temperature was fitted again using validation images. Both temperature fits chose approximately 1.013 on the same grid. The mixed study followed inspection of the earlier test results, so these test sets have influenced development. An untouched external test is required before broader conclusions.
4. The mixed model missed 44 of 180 binary positives on RetinaMNIST+ and 9 of 63 on IDRiD. It predicted no grade 1 on IDRiD. Of five reference grade 1 eyes, three were assigned grade 0 and two grade 2. Its specificity on IDRiD was lower than the original model's. The dashboard includes full confusion counts, error by grade and optional filtering. Model selection is explicit on each screening. No private screening or clinician feedback is used for training.

## Segmentation and tabular runs

The three small U-Nets were each trained for 22 epochs. Epoch and per-channel cutoffs were selected on validation masks. Test Dice below pools all annotated pixels at the reduced resolution. Overlap scores are sensitive to resizing, missing masks and threshold choice. Scores from different tasks are not directly comparable.

| Network | Training / validation / test | Test Dice |
| --- | --- | --- |
| CHASE_DB1 vessels, 384 px | 16 / 4 / 8 | Vessels .719 |
| HRF-Seg+ centred crops, 160 px | 30 / 6 / 9 | Optic disc .916, cup .801 |
| IDRiD, 512 px | 43 / 11 / 27 | Microaneurysms .008, haemorrhages .113, hard exudates .577, soft exudates .310, optic disc .783 |

CHASE_DB1 uses observer 1 and keeps both eyes together by subject, with subjects 09–10 for validation and 11–14 for testing. The HRF-Seg+ run uses the supplied centred crops and ignores empty annotation channels in its loss and scoring. Disc and cup predictions are for centred crops only. IDRiD uses image-based splits with a fixed development subset for validation. IDRiD grading and segmentation can share photographs. Their outputs are evaluated independently. No masks feed the graders. Inspect the split lists, curves and thresholds in each metrics.json. **Small lesion masks are unreliable.** They are disabled by default. Empty masks cannot rule out disease. No neovascularization or macula model was trained.

The separate Debrecen classifier uses the 19 numerical features in the UCI file. After removing five duplicate rows, a stratified 916/230 split produced test accuracy 73.91% and ROC AUC .812. The scaler was fitted on training rows. Use `python -m tools.tabular features.csv` to score a headerless CSV with all 19 features in source order and no target. Coefficients and standardization values are in uci.json. This model cannot accept photographs.

## Sources and credit

The data files remain with their distributors. This package provides a downloader, aggregate results and trained parameters. The source datasets are credited under [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/). Check source terms before further redistribution. The sources have not endorsed these models. Changes included image resizing, reflection, duplicate filtering, mask conversion, feature extraction and model fitting as described above.

- Jiancheng Yang and colleagues, [MedMNIST v2](https://www.nature.com/articles/s41597-022-01721-8), [MedMNIST+ release](https://zenodo.org/records/10519652). RetinaMNIST derives from the DeepDRiD challenge.
- Prasanna Porwal and colleagues, [Indian Diabetic Retinopathy Image Dataset](https://doi.org/10.21227/H25W98), [challenge](https://idrid.grand-challenge.org/Data/). Parquet distributions by [amin-nejad](https://huggingface.co/datasets/amin-nejad/idrid-disease-grading) and [MedOtter](https://huggingface.co/datasets/MedOtter/IDRiD).
- Kingston University and St George's, University of London, CHASE_DB1. M. M. Fraz and colleagues, [IEEE TBME, 2012](https://doi.org/10.1109/TBME.2012.2205687). [MedOtter distribution](https://huggingface.co/datasets/MedOtter/CHASE_DB1).
- Najdavan Kako, [HRF-Seg+, 2025](https://doi.org/10.5281/zenodo.16744782), based on the [HRF database](https://www5.cs.fau.de/research/data/fundus-images/).
- Balint Antal and Andras Hajdu, [Diabetic Retinopathy Debrecen, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/329/diabetic+retinopathy+debrecen).
- EfficientNet by Mingxing Tan and Quoc V. Le. The two image graders use [Keras EfficientNetB0](https://keras.io/api/applications/efficientnet/) with ImageNet initialization.

## Reproduce from the project root

Use Python 3.12 with requirements.txt installed. The recorded runs used TensorFlow 2.20, Keras 3.16, scikit-learn 1.10 and CPU execution. Training requires more time and memory than inference. Use an empty working directory for each experiment. Keras needs the ImageNet initialization weights cached or available online. The 13 original data files total 845,996,381 bytes. To download only those files add --only retina grading uci disc vessels lesions. The Spatial manifest also covers APTOS, DDR and FDR26. tools/public_sources.json lists source URLs, revisions where available, file sizes and SHA-256 values. The downloader stops using a file if its bytes differ. No website login is required for these particular inputs as retrieved for this release.

```text
python -m tools.fetch_public public_data
python -m tools.fetch_public public_data --check
python -m tools.grade_study public_data/retina224.npz runs/retina --cache runs/cache
python -m tools.compare public_data/retina224.npz runs/cache --study runs/retina
python -m tools.external public_data --out runs/external --study runs/retina
python -m tools.combined public_data runs/cache runs/mixed
python -m tools.seg_study vessels public_data runs/vessels --epochs 22
python -m tools.seg_study disc public_data runs/disc --epochs 22
python -m tools.seg_study lesions public_data runs/lesions --epochs 22
```

Use `--only retina grading` with the downloader for just the image grading data. The external tool also needs the uci group. The combined script uses the first study's feature cache and the shipped Retina-only grader for its comparison column. Keep the cache specific to this release. Numeric results may vary across hardware and software versions. Outputs in runs are separate from the application's installed models. Do not overwrite the packaged weights with unverified reruns.
