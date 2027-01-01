# RetinaAI V1.0 · Evaluation and methods

**The 90% target was missed.** On 5,242 matched internal photos, Combined correctly graded 3,613, compared with 3,610 for Balanced. Three extra correct grades are too few to establish a general improvement. Balanced accuracy fell from 48.02% to 47.10%. External agreement on 2,999 FDR26 images also fell. Do not use this prototype for clinical decisions.

## Choosing a model

| Mode | Exact grade | Correct mild out of 335 | Normal called mild | Normal called any DR | FDR26 |
|---|---:|---:|---:|---:|---:|
| Ensemble | 68.24% | 24 | 5 | 92 | 26.04% |
| Balanced | 68.87% | 39 | 28 | 162 | 27.84% |
| Combined ensemble | 68.92% | 39 | 31 | 129 | 26.88% |
| Balanced mild review | 67.30% | 78 | 99 | 186 | 29.51% |
| Early review | 68.08% | 67 | 60 | 141 | 27.54% |
| Consensus · portable | 68.01% | 23 | 6 | 137 | 24.27% |
| Mild review · portable | 65.57% | 55 | 47 | 90 | 23.14% |

Of the 2,692 normal photographs, fewer received a DR prediction from Combined than Balanced. Three more were labeled mild. For the most mild cases found among these options, keep the desktop Balanced mild review available. For fewer false mild calls with some loss of sensitivity, compare Early review. Do not choose a grade according to which output looks most favourable.

The retained original 224 classifier correctly graded 2,801 of 5,242 images (53.43%). The Baseline RetinaMNIST classifier found 163 mild cases, but it labeled 1,210 normal photographs as mild and scored only 37.14% overall. We therefore retain it as a comparison option. The Refined mixture does not include the single-view originals.

The [full CSV](docs/scores.csv) covers each dataset and earlier combined models. The [legacy replay](docs/legacy.csv) compares the remaining single-view originals. Older models may have seen development photos. The older 7,962-image comparison includes different EyePACS coverage. FDR26 follows a separate grading protocol. The portable figures here use prepared inputs before browser image resizing and its separate fundus check.

## Small regions

| Desktop layers on 87 photos | Tiny microaneurysms | Tiny haemorrhages | Unmatched regions of all sizes |
|---|---:|---:|---:|
| Patch Tiny review | 299 / 489 | 30 / 550 | 3,637 |
| Refined Recheck | 294 / 489 | 13 / 550 | 3,079 |
| Refined Recheck for microaneurysms and Extended for haemorrhages | 294 / 489 | 79 / 550 | 3,703 |

Recheck removed 558 unmatched marks while losing five tiny microaneurysms and 17 tiny haemorrhages. The Extended haemorrhage layer found 49 more tiny haemorrhages than Patch with 1,461 unmatched haemorrhage marks versus 1,097. Combined totals use exactly one layer per lesion type. Never add marks from competing views. Tiny means 1–6 pixels on a 512 × 512 reference mask. An overlapping region can match one annotation. Use these exploratory overlays to inspect errors. Most tiny haemorrhages are missed.

The browser has its own single-view, 24-tile preview of the earlier detail network with contrast enhancement and overlapping margins. It does not run the heavier four-view desktop recheck. Browser colour thresholds are for display only. The desktop scores in the table do not apply to this preview.

## Method

1. The CPU run reuses the verified Patch caches and image order. APTOS, RetinaMNIST+, IDRiD, three EyePACS shards and DDR contribute 6,933 training, 1,357 development and 5,242 test photos after the earlier audit. All test photos count, regardless of uncertainty. No additional patient records were obtained.
2. Original and mirrored views pass through the retained Spatial, Pilot and Multi networks. Global means and maxima expand the transfer representation from 495 to 3,439 values. Seven regularized classifiers use different feature subsets, class weights and penalties. Development selection searches 4,800 voting combinations and calibrates temperature.
3. Two desktop modes combine seven predictors from Ordinal, Ensemble, Patch and Refined. We searched 4,000 settings using development labels. The portable model comparison motivated the second experiment. Earlier benchmarks have been examined, so results are exploratory. No test labels were used for fitting weights or selecting numeric thresholds. Historical models and unverified patient identities limit independence.
4. Two verification classifiers learned from 24,094 microaneurysm and 21,270 haemorrhage proposals across 171 training images. We selected thresholds with 27 development masks. The follow-up budget caps additional haemorrhage proposals at three per image. The extended option preserves the first experiment. The test groups contain 27 IDRiD, 30 DDR and 30 additional DDR photographs. The follow-up revision was motivated by the first experiment, so independent replication is needed.
5. The Refined benchmark artifacts include full confusion matrices in the private model pack. The public site displays only aggregate results. Raw datasets, patient records, keys, private model files and model parameters are excluded from the release tree.

## Reproduction

Use Python 3.12 with the packaged requirements and a disposable copy of the private model pack. These commands overwrite the derived artifacts. Start with the verified caches in [PATCH-TRAINING.md](PATCH-TRAINING.md), including FDR26 and the lesion holdout. The Refined steps use CPU inference and local fitting.

```bash
python -m tools.encode31 runs/features runs/views --external runs/external
python -m tools.grade31 runs/features runs/views fit
python -m tools.grade31 runs/features runs/views test
python -m tools.grade31 runs/features runs/views external
python -m tools.blend31 runs/features runs/views
python -m tools.check31 runs/regions runs/holdout runs/recheck
python -m tools.limit31 runs/regions runs/holdout runs/recheck
python -m tools.bench31
python -m tools.legacy31 runs/features
```

The optional exporter requires tf2onnx 1.18.0, ONNX 1.24.0 and ONNX Runtime 1.32.0. Run `python -m tools.export31` offline for a new browser pack. It writes two models outside docs and updates the browser checksums. The release verifier requires the original files, so use a separate folder for experiments.

## Validation scope

130 automated checks passed on Linux CPU. All four new modes produced grades on a public research photograph. Additional checks covered a duplicate bilateral upload, an unreadable JPEG, low resolution, a rejected second eye, transfer validation and high-resolution overlays. Chromium tests covered wide and mobile layouts, the magnifier, local model selection, both predictions, the tiled map, score download and clearing an image. No external requests were seen during that localhost exercise. Export checks used synthetic inputs for TensorFlow versus ONNX comparison. A fresh source checkout with the private pack passed all 130 checks again. The browser also rejected missing or wrong-size model files and a blank image. These checks do not establish prospective model performance, clinical safety, physical camera support or a clean Windows or Android installation.
