# RetinaAI V1.0 · Grading and tiny spot experiments

[Results by dataset](docs/comparison.csv) · [Screening workspace](https://gnanu-retina-ai.streamlit.app/) · [Interactive benchmarks](https://24cs043-maker.github.io/Retina-Ai/#results)

The website keeps the existing portable classifiers. No tested classifier reached 90% exact five-grade accuracy. The research spot view is an optional research overlay. It never changes a grade, referral suggestion, stored image or downloaded report. Do not use these results for patient care.

## Data and grading

The grading experiments compare the same held-out images for each method before website upload or abstention checks. No symptom fields, patient metadata, filenames, synthetic clinical context or masks enter the classifier. Inputs are padded to 224 × 224. We average the two views of the frozen portable backbone and concatenate its existing ten class scores. The backbone itself was not fine-tuned.

- [Messidor-2](https://huggingface.co/datasets/OctoMed/Messidor2) from the Messidor project, OctoMed packaged splits. We use the answer column for five-class grading. The training split has 1,394 records and the test split has 350.
- [IDRiD](https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset) by Porwal et al. We use the original grading split of 413 training and 103 test images. Training and test filenames are namespaced separately.
- [FDR26](https://zenodo.org/records/23101200) from Oujda, Morocco. We verified the downloaded image archive against its published checksum. Its ALFEDIAM grades are used as supplied. This is an external comparison. The project had already seen historical summary metrics for this dataset.
- We excluded an additional repackaged dataset. For 2,007 of 3,146 matching IDs, grades disagreed with the [APTOS labels](https://huggingface.co/datasets/Tejaswini628/aptos-fundus-images). This check establishes conflict and does not establish which image and grade belong together.

Duplicate screening removes both members of exact matches on the prepared RGB image and near matches using centered feature cosine similarity of at least 0.99995. This removed 20 records from the first two grading datasets. We stratified development images into 1,431 for fitting and 358 for validation. The remaining 349 Messidor-2 and 102 IDRiD test images were kept out of fitting. FDR26 all includes 2,999 exact ID matches from 3,000 images. One unmatched file was omitted. FDR26 filtered excludes another 324 images flagged by duplicate screening against development and the external set itself. High feature similarity alone cannot confirm a duplicate. The two rows are overlapping analyses of one dataset. These are image-level comparisons. Participant identifiers were unavailable for grouping throughout. Duplicate filtering can miss related images or remove distinct similar ones. Older models may have seen some images, especially from IDRiD and DDR. There is no claim of a new independent clinical validation.

We fitted a five-class linear classifier, an Extra Trees classifier and a class-balanced mild-versus-other linear classifier. We chose blend weights using validation accuracy, mild recall, normal false alarms and missed higher grades. We fitted a temperature by validation log loss. A second conservative rule increases the weight of grade zero until validation false positives are no greater than the baseline. We examined the initial results before adding the conservative experiment. Its numbers are exploratory. Normal false positives are reference grade zero called any DR. Higher grades missed are reference grades 2–4 called 0–1. Historical scores and current test results use different cohorts.

## Tiny-region evaluation

We used the [DDR lesion dataset](https://huggingface.co/datasets/ctmedtech/DDR-dataset) by Li et al. for noncommercial research and IDRiD segmentation annotations. We sampled 110 DDR training, 35 validation and 65 test images by shuffling the published file list separately in each split with Python seed 65. IDRiD contributed 54 training and 27 test images. The two tasks are separate. Never combine image counts across tasks as a patient count.

The private detail network produced two maps across 24 tiles. We max-pooled each 2 × 3 cell and downsampled microaneurysm and hemorrhage masks by area, retaining any foreground. At 512 × 512, 8-connected regions in the union were matched one-to-one by maximum bipartite matching on any overlap. Tiny means one to six reference pixels. This does not assess lesion type, clinical significance, localization distance or pixel-perfect boundaries. Unmatched marks can include unannotated findings.

The offline region classifier trained on 21,846 candidate regions using shape, location, intensity and local contrast. Its extra marks increased on IDRiD. It stays offline. For the optional live view we separately searched 81 threshold pairs on validation images. We prioritized tiny matches without exceeding the standard unmatched count. The resulting cyan and amber thresholds are 0.15 and 0.90, compared with 0.43 and 0.64 for the original. Both datasets showed more tiny matches and fewer unmatched marks, but most marks were still unmatched. These exploratory comparisons reuse the test sets across experiments. Prospective confirmation is needed.

## Reproduce locally

Use an isolated Python 3.12 environment with the web dependencies plus onnx 1.24, scikit-learn 1.8, OpenCV headless 5.1, pyarrow 27, openpyxl Refined and joblib 1.5. Use a new private directory outside the repo for each run. Only process vetted, authorized archives. Keep the two verified ONNX files in the private runtime directory. Never commit caches, clinical data or fitted model files.

Place the four Messidor-2 training shards as mess0.parquet through mess3.parquet and the test shard as mess.parquet. Supply IDRiD grading.zip, Fundus_FDR26.zip and metadata_classification_DR.xlsx. For region experiments put original JPGs and aligned masks named with _MA.tif and _HE.tif suffixes under train, val and test. Preserve official splits and missing IDRiD hemorrhage masks as empty only where no hemorrhage was annotated.

```sh
python tools/prepare50.py /private/study
python tools/grading50.py /private/study
python tools/regions50.py /private/study
python tools/compare_spots50.py /private/study
```

Each experiment prints aggregate JSON. The two fitting scripts save private joblib files. Only load artifacts from a trusted training run. There is no model upload in the website.

### Baseline reproducibility

The current ONNX rerun on all 2,999 matched FDR26 records gave 761 exact hits (25.38%). The previously archived result was 24.27%. The archived per-image inputs are unavailable to reconcile this difference. The model comparison uses the freshly recomputed baseline and identical inputs for every classifier. The Experimental flagged 144 of 504 normal photographs and missed 1,001 of 1,794 higher grades, compared with 5 and 913 for the current baseline. This rules out replacing the live grader.
