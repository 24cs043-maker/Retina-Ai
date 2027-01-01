# Reproducing the local experiments

The app uses the supplied parameters offline after setup. No training step or Google account is required for use. For the research commands below, use a separate copy because training overwrites the study artifacts. Raw public inputs, personal records, caches and credentials are excluded from this archive.

## Data and attribution

Read [the existing data credits](gpu/CREDITS.md), [the DDR notice](model/studies/detail/NOTICE.md), [the Spatial study](EXPERIMENTS.md) and [the Fusion comparison](FUSION.md) first. Use only authorized research data. The added DDR images and adapted models follow the original CC BY-NC-SA 4.0 research terms described there. The [DDR distribution](https://huggingface.co/datasets/ctmedtech/DDR-dataset) supplies additional annotations from the OIA-DDR study by Tao Li and colleagues. We used 45 additional training images and 30 test images with two binary masks each. The additional lesion files are separate from the grading inputs. These are additional examples from existing sources. No new independent clinical cohort was collected.

The archive retains the original download manifests and adds two SHA-256 manifests in model/studies/local28. Do not rename the remote folder named “tet” in the test manifest. That spelling comes from the upstream annotations. The experimental overlay uses green-channel contrast features and four registered views of the Spatial detail network. It does not consume image grades.

## Grading

Use Python 3.12 and the bundled requirements. Place all verified files from gpu/sources.json in grading_data, and the external FDR26 files from tools/public_sources.json in external_data. The first step below recreates the Fusion caches. All commands run locally on CPU. Run from the project root. Keep sensitive intermediates private.

```sh
python -m gpu.extract24 grading_data external_data runs/prior
python -m gpu.expand28 grading_data runs/local
python -m gpu.retinal28 grading_data external_data runs/local
python -m gpu.fit28 runs/prior runs/local
python -m gpu.evaluate28 runs/prior runs/local
```

- The previous validation folds contain 6,436 images and served as training material in Fusion. We added 4,635 DDR photos excluding the earlier pilot training sample and 10,082 EyePACS training photos including all 1,952 grade 1 cases in that training partition. Only the new models on top of the frozen networks were fitted. These weights use no live case data.
- Model selection reserved 1,609 of the former validation photographs for development and used the rest and the additional training data for fitting. The search scored 392 configurations across model families and chose temperature scaling on the development fold. Selection balanced exact accuracy, accuracy across sources, balanced accuracy and mild recall and F1. Mild review allowed a larger loss of exact accuracy. We then refitted on all 21,153 training examples. The selection table is in model/studies/local28/selection.json. The Fusion results and previous models had already been reviewed. The development scores do not estimate clinical accuracy.
- EyePACS groups use the patient portion of filenames. Training and test group IDs are checked for overlap, as are the new DDR and EyePACS image hashes against their validation and test partitions. Other datasets lack verified patient separation. Eight previously flagged DDR images are also excluded in a separate sensitivity analysis. Exact duplicate filtering cannot rule out every near-match. The grading test and FDR26 data are excluded from the fitting program.
- The Specialist model combines a regularized five-grade classifier and a LightGBM normal-versus-mild classifier. The latter gives more weight to rare cases and difficult training examples. In Ordinal, four ordered thresholds are combined with a disease-presence classifier and a conditional severity classifier. They use 41 extra features including contrast-normalized green-channel responses, multiscale dark and bright blob counts, a heuristic bright-disc exclusion and suppression of elongated vessel-like shapes. These measurements are imperfect proxies for lesions. The high-resolution Region candidate counts do not directly change grading.
- The two Ensemble settings share a confidence-dependent combination of the linear, specialist, hierarchical and boosted classifiers. The boosted component averages a LightGBM model and an XGBoost model. The optional 4 × 4 occlusion map replaces one image block at a time with median color and shows positive reductions in the selected score. Neither its highlights nor a high weighted score confirm pathology.

## Lesions

Prepare the original patch cache as documented in EXPERIMENTS.md. The second command retrieves only the additional 225 DDR files. Use the optional --check argument for an existing download. Use fresh output folders on each run.

```sh
python -m tools.lesion_views PATCH_CACHE runs/views
python -m tools.extra28 runs/local
python -m tools.candidates28 PATCH_CACHE runs/views runs/local/new runs/local/candidates
python -m tools.fit_regions28 runs/local/candidates
python -m tools.check_ddr28 runs/local/ddrtest
python -m unittest discover -s tests -v
```

The Region classifier uses overlapping high-resolution tiles, four orientations, local measurements at two radii and 24 features per proposed region. Two LightGBM models were fitted on 117 training photos including 43 IDRiD and 74 DDR images. Challenging negative regions were given additional weight. Training labels use any overlap. The 240 candidate rules per lesion type were selected on 11 IDRiD validation photos. The test metric uses one-to-one maximum matching by any pixel overlap. Both rules were chosen before scoring 27 IDRiD test photos and the separate sample of 30 DDR test photos. The latter do not overlap the lesion training photographs by file hash. Lesion and grading studies are separate tasks. Independence of patients across all datasets cannot be established.

Hardware, image decoding and library versions can cause small differences on reruns. Test output JSON files are regenerated by the commands. The Markdown and CSV summaries describe the shipped run.
