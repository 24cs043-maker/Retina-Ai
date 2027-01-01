# Research and verification notes

See **EXPERIMENTS.md** for Spatial and **STUDIES.md** for the Baseline public training experiments, source credits, results and limitations. The archival results below refer to the earlier project.

## Supplied evidence

The original model directory is intact. model/registry.json records the file names, save metadata and SHA-256 hashes for the seven original Keras archives and eight additional research networks across the Baseline and Spatial experiments. The custom ensemble archive is retained for provenance. The application runs the three component CNNs and averages their fundus scores. Fundus recognition and DR classification are different tasks.

The original metrics.json reports accuracy 0.5629 without reliable split or weight provenance. In model/grading/confusion_matrix.csv, 305 of 1,690 images labelled grades 2–4 have a top prediction in grades 2–4, about 18.0% recall. This is an archival hard-class calculation, not a clinical estimate for the active model. Do not deploy this material for unsupervised decisions. The separate segmentation research CSV does not establish the performance or channel names of the bundled U-Net.

The following are research goals only. Sensitivity ≥95%, specificity ≥90%, ROC AUC ≥0.95, quadratic weighted kappa ≥0.85 and review time under 30 seconds have not been demonstrated. The new public studies provide preliminary labels, masks and calibration data. A local independent cohort and a clinician timing study remain outstanding.

## Pipeline

- File validation and image quality check blur, brightness, contrast, clipping, coverage and aspect ratio. The fundus gate withholds grading when mean score is below 0.70 or the range exceeds 0.55. These research thresholds require validation. The optional reference profile adds a population-distance gate.
- The default EfficientNet and optional Lite classifier receive 224 and 160 pixel padded RGB inputs respectively. They use the original project's five-class order. Verify the order with training metadata before interpreting scores. CLAHE enhancement is display-only. Low maximum score or a small gap between the top two classes triggers review. Entropy is normalized by log(5). No temperature is assumed for the supplied models.
- Grad-CAM and Grad-CAM++ use the final spatial tensor and the selected class logit. The ++ calculation uses an exponential score and locally linear head. Optional Integrated Gradients uses a black baseline and 16 trapezoidal steps. Blank activation maps may be unavailable. The viewer supports wheel or button zoom, drag or arrow-key pan, opacity and reset. No attribution proves lesion presence.
- Vessel candidates use green-channel morphology. Disc and macular proposals rely on brightness and geometry. These are visual aids. The default U-Net assumes a 256-pixel RGB input scaled to 0–1. Its five sigmoid outputs are numbered. A mask area is the full-frame fraction above 0.5. Segmentation, vessel and landmark layers do not determine the grade. The older validated-feature interfaces remain closed without appropriate evidence.
- A bilateral examination keeps separate grades and does not average the eyes. Rejected images have no grade. One-eye visits label the other side as unassessed. Progression displays visits without registration of retinal fields or claims of disease change.

## Reproduce a study

Use only appropriately authorized and de-identified cohorts. Align the grading scheme, laterality, camera type, patient grouping and labels before combining sources. APTOS, EyePACS, DDR, IDRiD, DRIVE, Messidor-2 and local Indian cohorts are candidate sources for different tasks, not included datasets. DRIVE vessel masks cannot provide five-class grading labels. Use distinct patients and images for development, calibration and independent testing. Retain site, camera and patient grouping in a protected source manifest. A digest cannot detect every re-encoded duplicate.

Use CSV columns image_path,label,patient_id. Paths are relative to that CSV or absolute. Labels are integers from 0 through 4. The trainer creates grouped partitions, trains the head, fine-tunes the backbone, fits temperature on validation and scores the held-out test partition. Each run needs a fresh output directory.

```text
python -m tools.study train development.csv --epochs 20 --output runs/train01
python -m tools.study evaluate external.csv --model model/final_model.keras --training-manifest development.csv --calibration separate_calibration.csv --output runs/external01
python -m tools.domain reference.csv reference_holdout.csv runs/domain.npz
```

For an already trained model, omit --calibration for raw evaluation. If the development manifest is unavailable, omit --training-manifest and document unverified independence. The evaluation CLI measures the classifier on supplied images, without the gate. Report rejected cases and end-to-end performance separately. Upload scores.csv to Validation. The referable endpoint uses labels ≥2 and a sum of class 2–4 scores ≥0.5. The UI also reports accuracy, ECE, Brier score, quadratic kappa and the confusion matrix. Add site to the scores file for stratification. Validate patient-level confidence intervals, failure modes, device shift, fairness and workload independently before making claims.

RETINAAI_MODEL_PATH selects a trusted 224-pixel Keras classifier. Set RETINAAI_MODEL_METADATA_PATH to the matching metadata file and RETINAAI_METRICS_PATH to the corresponding evidence. Calibration files include a model hash. A profile created by tools.domain uses a 32-component PCA projection with shrinkage covariance and a 99th percentile held-out distance threshold. Use at least 100 disjoint known-domain examples per partition. Set RETINAAI_DOMAIN_PROFILE to the resulting NPZ and restart. A profile must match the selected grader, so unset it for Lite unless a matching profile is supplied. Test on independent out-of-domain samples. No profile is included.

## Mask training

```text
python -m tools.masks masks.csv runs/masks01 --epochs 30
```

The CSV needs image_path,patient_id,split and one or more mask columns with the exact names below. Each column points to a same-sized binary image. Nonzero pixels are positive. All rows need annotations for each selected column. Use split values train, validation and test with separate patients and no repeated photographs.

- Microaneurysms, Haemorrhages, Hard exudates, Soft exudates, Neovascularization
- Vessels, Optic disc, Optic cup, Fovea, Macula

Training uses binary cross-entropy and Dice loss. The output contains unet.keras and unet_metadata.json with the ordered channels, input scale, model digest and per-channel test Dice and IoU. Set RETINAAI_SEGMENTATION_PATH to that trusted model and restart. Named channels are still research candidates. Never infer the channel order of a different model from this list.

## District experiment and MATLAB

The Streamlit district twin models arrivals, capture and review queues with a reproducible seed, gamma service times, one possible repeat per patient and simulated referral flags. Compare scenarios and export daily counts and scenario.json. The default run creates 120,000 arrivals. It does not benchmark clinical throughput or validate district assumptions.

In MATLAB open the matlab folder. Use the supplied scenario or the exported JSON. Run in a fresh working directory with the scripts on the path. Generated SLX files require a local MATLAB installation.

```matlab
T = runDistrict('scenario.json');
mdl = buildDistrict('scenario.json');
open_system(mdl);
events = buildEvents('scenario.json');
open_system(events);
sim(events);
info = analyzeRetina('example.png','inspection');
```

- runDistrict creates a daily aggregate CSV that can be opened in District twin. buildDistrict creates RetinaDistrict.slx using standard Simulink blocks and compares the backlog to the MATLAB daily equations.
- buildEvents requires SimEvents. It builds RetinaEvents.slx as a constant-rate patient queue comparison, with a departure counter. Block library paths and port names may vary by release. See [Entity Generator](https://www.mathworks.com/help/simevents/ref/entitygenerator.html) and [Entity Server](https://www.mathworks.com/help/simevents/ref/entityserver.html).
- analyzeRetina uses the Image Processing Toolbox. It exports quality measures and image-processing proposals. An optional third argument can point to a MAT file containing a compatible Deep Learning Toolbox dlnetwork named net, with a 224×224 RGB input in the 0–255 range and five probability outputs. No converted MAT weights are supplied. This is a separate research pipeline, without automatic Python-to-MATLAB inference or certified parity.
- The three simulations differ in time resolution and arrival assumptions. Compare trends and patient conservation, not exact waiting times across implementations.

### MATLAB to Python

For a MATLAB release supporting the installed Python version, select the project's Python interpreter using pyenv before importing Python modules. Add the matlab folder to the path, then call `inspectWithPython('example.png','Right','mixed')`. Choices are original, lite, retina, mixed, multi and spatial. The wrapper calls tools.bridge in compact mode, returns a JSON-decoded structure without image layers and saves no visit. Use only authorized, de-identified example images. The Python bridge has been exercised locally. The MATLAB wrapper and simulation scripts require testing in MATLAB.

## Checks on the packaged code

The Baseline release suite covered 74 tests on Linux with Python 3.12, including model loading, held-out count checks, source verification, encrypted storage, consent checks, mocked reminders, reply deduplication, per-eye review, reports and staffing. Browser checks covered sign-in, administrator navigation, report preparation, the two WebGL viewers, hidden model output during review and Kannada navigation. Both research graders and the new overlays ran on public validation images and generated PDFs. The test sessions, downloaded images, databases, keys and generated reports are excluded.

Windows Python 3.12 dependency resolution passed. Windows execution, physical Android and emulator behavior, MATLAB, Simulink, SimEvents and live service delivery were not tested. The mobile debug package was built and signature checked separately. No independent medical or security validation has been performed.

## Spatial checks

The Linux Python 3.12 suite passed 81 tests. Browser checks covered the updated Training results screen, the raw region toggle and selecting the Spatial grader. Both new graders were run on real public images. For each grader, the app's calibrated probabilities matched the cached feature calculation on four validation examples to within 0.00002. A paired high-resolution and low-resolution exam exercised both the detailed maps and the resolution guard and generated a PDF. Tests and public benchmarks establish software behavior only. The Spatial desktop launchers, Android build and MATLAB integration have not been run on their target devices in this iteration.
