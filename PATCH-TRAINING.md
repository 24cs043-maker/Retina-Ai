# Local training and evaluation for RetinaAI V1.0

The app runs with the included models. To reproduce the research, use a separate copy of the release with a clean workspace. Fitting commands overwrite its model artifacts. Keep the unmodified release and its score files for comparison. Python 3.12, CPU TensorFlow, LightGBM, XGBoost and the remaining dependencies are specified in requirements.txt. No hosted notebook is required. Install dependencies first and run from the RetinaAI directory.

Use only authorized research data. See [source credits](gpu/CREDITS.md), [DDR and IDRiD attribution](model/studies/detail/NOTICE.md), [training sources](ENSEMBLE-TRAINING.md) and [older experiments](EXPERIMENTS.md). The additional DDR-derived material follows the non-commercial attribution and share-alike terms described in the notice. Input files are excluded. The full run needs multiple gigabytes of downloads and additional local space for caches. The original release used staged downloads. Access depends on the public hosts.

## Verified inputs

The commands below use a separate directory for each group. Append `--check` to verify an existing download without fetching it. Do not mix the extra, base, other or holdout directories. The application never downloads these files during screening.

```bash
python -m tools.inputs30 runs/grades grades
python -m tools.inputs30 runs/external external
python -m tools.inputs30 runs/base base
python -m tools.inputs30 runs/other other
python -m tools.inputs30 runs/extra extra
python -m tools.inputs30 runs/holdout holdout --prepare
```

The three EyePACS files are shards 00–02. DDR uses the verified grading ZIP and official split lists. The earlier row indices for filtered APTOS and IDRiD and the supplied RetinaMNIST+ splits are retained. External FDR26 uses 2,999 matched images. The unmatched filename and different protocol are documented in earlier studies. Extra masks come from 70 additional DDR segmentation training photographs. The supplemental test includes 30 distinct DDR segmentation test photos. Image names and byte checksums are recorded under model/studies/v30.

## Grading pipeline

```bash
python -m tools.features30 runs/grades runs/features
python -m tools.expand30 runs/grades runs/features eye
python -m tools.expand30 runs/grades runs/features ddr
python -m tools.audit30 runs/features
python -m tools.patch30 runs/features --official runs/grades --folders runs/base/ddr runs/other runs/extra
python -m tools.grade30 runs/features
python -m tools.grade30 runs/features --mode test
python -m tools.external30 runs/external runs/features
python -m tools.grade30 runs/features --mode external
```

- A frozen three-network backbone extracts features for original and mirrored images. The new training covers the transfer heads and regional models. The backbone weights are unchanged.
- EyePACS uses the existing patient hash buckets. DDR training and development sampling stays inside the official partitions. Grade-aware sampling and weighting address class imbalance. The training split contains 2,613 grade 0, 1,080 grade 1, 2,079 grade 2, 605 grade 3 and 556 grade 4 photos after filtering.
- The audit scanned 13,583 internal rows. It found zero exact pixel duplicates at this stage. Perceptual neighbours required a second check on central high-frequency detail. One pair crossed splits. The conservative filter removed 37 fitting and 14 development rows. Nine flagged test rows remained in the denominator. No conflicting labels were found among these matched pairs. This audit cannot establish patient separation for unidentified subjects or undo previous training.
- The auxiliary spot classifier used 11,424 proposed sites from 102 DDR photos with masks, restricted to official grading training filenames. It uses normalized multiscale colour and spatial measurements. The grader receives summary features from the 224-pixel image. The 1536 × 1024 display overlays are separate from those features.
- Each variant fits a compact neural head with focal weighting, soft teacher targets and four ordered exceedance logits. A multiclass booster and two binary classifiers target normal versus mild and normal versus moderate, with extra weight on earlier training mistakes. The neural parameters are stored in NumPy arrays and evaluated without pickle. Validation searches 2,200 combinations for each feature variant and calibrates temperatures on the development set. Only the chosen rules feed the two new modes. The previous teacher may have seen development rows. The development scores are selection scores only.
- The 5,242 internal test images and 2,999 matched FDR26 images are excluded from the new grading fits. Retain per-source scores alongside pooled results. Some of these datasets were inspected in earlier releases.

## High-resolution overlays

```bash
python -m tools.red_data runs/base runs/patches
python -m tools.lesion_cache30 runs/patches runs/other runs/extra runs/regions
python -m tools.regions30 runs/regions
python -m tools.regions30 runs/regions --test
python -m tools.tiny30 runs/regions
python -m tools.tiny_he30 runs/regions
python -m tools.tiny30 runs/regions --mode test
python -m tools.tiny30 runs/holdout --mode additional
```

1. Reuse the detail network, overlapping inference, four registered views and green-channel contrast. Keep lesion and grade partitions distinct. Train the detailed detector on 171 photos. Select thresholds on 27 other photos, including 16 from the new training pool.
2. Score candidate patches using separate convolutional models and boosted trees. Focal weighting, sampled hard negatives, image flips, rotations and contrast changes target small regions. Structure and local brightness cues help distinguish elongated or bright patterns. Suppression remains imperfect.
3. Tiny review retains the prior marks, then adds small disconnected candidates chosen using development masks. A specialist trained on 58,274 proposals, including 177 positive examples, adds up to three distinct haemorrhage candidates per photo. False marks can increase. Displayed candidate scores are ranking scores only.
4. The original two lesion test groups prompted the decision to investigate higher sensitivity. The additional 30 photos were held out of model fitting and threshold selection. The methods and comparisons are exploratory. Both the first and revised result files are retained. The additional group is from the same DDR source and does not constitute independent clinical validation.

The resulting files live in model/studies/v30. Training can vary slightly with CPU libraries and scheduling. Use fresh cache directories after any change to input data or upstream models. For functional tests, run `python -m unittest discover -s tests -v`.
