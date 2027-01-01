# RetinaAI 5.2.3

[Open the screening workspace](https://gnanu-retina-ai.streamlit.app/) · [Project and benchmarks](https://24cs043-maker.github.io/Retina-Ai/) · [Model evaluation](RELEASE31.md)

This non-commercial research project cannot confirm or rule out disease. Use only authorized de-identified photographs and fictional records. Independent professional review is essential. Do not use for patient care.

## V5.2.3 demonstration visits

Home and Screening offer five fictional profiles. Choose a profile, check the example answers, then choose **Continue to images → Analyze image**. To review previously recorded readings, open History or Analytics and choose **Demo only**. **My records** hides demos. The last 20 demo runs stay within the current tab, outside staff records, encrypted backups and benchmark calculations. Download the individual PDFs or export a demo profile from Patients.

Three photos come from the public [IDRiD dataset](https://doi.org/10.21227/H25W98) by Prasanna Porwal, Samiksha Pachade and Manesh Kokare, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reports resize and enhance the images for display. All profile details, eye labels and visit dates are illustrative. The image labels are separate from the scores and do not enter the prediction function.

| Profile | Teaching photo | Reference grade |
|---|---|---|
| Asha | IDRiD_238 | 0 · No DR |
| Kiran | APTOS 2019 · server only | 1 · Mild |
| Meera | IDRiD_003 | 2 · Moderate |
| Ravi | DDR test 007-6276-300 | 3 · Severe |
| Tara | IDRiD_007 | 4 · Proliferative |

Kiran’s case uses the [APTOS 2019 Blindness Detection](https://www.kaggle.com/c/aptos2019-blindness-detection/rules) training set from Aravind Eye Hospital for noncommercial education. The server checks a pinned image against its checksum and runs both classifiers independently. Visitors receive scores and a seven-page report with a score comparison on page 3. This case omits the original photo, previews, overlays and image downloads. Do not commit the image or put it in a public archive. For authorized local use, the private cache filename is `demo-photos/aptos-teaching.png`.

Ravi’s severe case comes from [OIA-DDR](https://github.com/nkicsl/DDR-dataset) by Tao Li, Yingqi Gao, Kai Wang, Song Guo, Hanruo Liu and Hong Kang. See [Diagnostic Assessment of Deep Learning Algorithms for Diabetic Retinopathy Screening](https://doi.org/10.1016/j.ins.2019.06.011), Information Sciences 501 (2019), pp. 511–522. The photograph and its adapted views are under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Use them only for noncommercial purposes.

These are selected teaching cases. The three IDRiD images come from the training split. The DDR case was selected after examining predictions on the published test split. Keep all five out of independent evaluation. Kiran’s example shows a tentative mild DR estimate with low confidence. A clear grade requires agreement, a score of at least 60% from each classifier and a lead of at least 15 percentage points over each runner-up. The same rules apply to uploads. Scores in `demo_readings.json` come from the 3.1 portable model on unmodified JPEG or PNG files. The server verifies the length and SHA-256 of each pinned photo from the IDRiD archive, the APTOS research dataset or [DDR mirror](https://huggingface.co/datasets/ctmedtech/DDR-dataset). It can also read these exact files from a private `demo-photos/` folder alongside the app or in the model cache. With no photo access, recorded scores remain visible and new image analysis stops.

The sticky menu preserves the Streamlit session. Phone layouts put the seven page links in two rows. The GitHub Pages landing page also keeps its links visible.

## V5.1.1 private model recovery

Configure **Streamlit → App settings → Secrets** once as described under Deployment. Every new host can then load both verified models from private GitHub storage on first use. The loader retries temporary failures and incomplete transfers, verifies both hashes, opens both sessions and saves a private local cache where possible. A damaged cache triggers recovery. No grades or report layout changed.

Reboot the app, confirm **Analysis ready**, then run **Try a demo photo** through report generation. If the cache is gone and recovery fails, check the host logs. HTTP 401, 403 or 404 warrants checking token expiry, Contents read access, repository and file names. Rotate the credential in Secrets before expiry. A checksum failure requires restoring the approved release in private storage. Never disable verification.

## V5.0 research release

Choose **Explore tiny spots · V5** in the image explorer for a second view of an eligible photograph. Its thresholds were selected on a validation subset. The standard overlay, report and deployed grade classifiers are unchanged. See **Analytics → Benchmarks** for the new grading trials, including errors and the reasons the experimental classifiers remain offline.

[Study design and limitations](RESEARCH50.md) · [Comparison CSV](docs/research50.csv)

## 4.2 web release

The guest workspace is temporary. Start with a fictional alias, answer the required questions and check the selected eyes. Use **Session options** for backup or to end the session. **Reading options** adds bilingual prompts and a patient summary in English, Kannada, Hindi, Telugu or Tamil. The detailed report, technical explanations and parts of the interface remain in English. Translations and image checks are experimental.

| Release | Workflow changes |
| --- | --- |
| 3.7.1 | Eye layers bound to the visit, report and eye. Exact patient and report routing. New duplicate, date, review order, draft and PDF checks. |
| 3.8 | Registration drafts, explicit duplicate review, linked profiles with distinct histories, symptom pause and recovery, optional follow-up prefill. |
| 3.9 | Examples of photo quality, label swapping, alerts for repeat photographs, transformed-copy checks, synchronized zoom, staff comparison of up to five photos per eye. |
| 4.0 | Separate per-eye estimates, original PDF preview, optional protected download, plain-text summaries and a combined clinician review package. |
| 4.1 | Visit comparisons, retake lineage, date ranges, sorting, review queues, filtered calendar reminders and session feedback. |
| 4.2 | Recycle bin, optional encrypted questionnaire recovery, staff idle lock, reference grading and aggregate evaluation. Retinal artwork, accessible navigation and responsive layouts across the web workspace. |

**Recovery.** Choose Patients → Backup & restore. Confirm your new passphrase and optionally include an active questionnaire. Keep the originals separately. Restore a questionnaire into an empty session and reconfirm permission. Merging imports only saved records. Backups are independent snapshots. Previous deletions are recoverable only within the active session and subject to workspace limits and date checks. Linking duplicate profiles never changes a signed or saved document. Exact reuse alerts apply to newly fingerprinted photographs. A different crop or encoding may evade them. Always check the original, eye label and absence of identifying text. The application has no automatic laterality or text-redaction guarantee.

**Reports.** Use Preview, print or protect your report to view the PDF, print with your PDF viewer or save an AES-protected copy. This derivative differs from the unmodified report and will not match the original file check. Standard downloads, including patient ZIP files and review packages, are unencrypted. Use a unique passphrase. An unrecoverable passphrase makes its protected file inaccessible.

**Private installations.** Operators can register and screen. The optional staff boolean `manage_records` controls profile management, removal and backup import. It defaults to true for a clinician and false for an operator. Anyone in the same team can still see and export the team's records. The idle check runs on interactions and periodically while connected. Sign out on shared devices. Independent grades require an authorized clinician and confirmation of permission for evaluation. These labels are separate from follow-up decisions. Never use the public workspace for real patient data.

### Testing and accuracy

Run `python -m unittest discover -s tests -v` with the private model pair installed for full coverage. Test images include the public sample and synthetic variations. These are software tests only. The historical aggregate matrices in `docs/portable-metrics.json` come from the 3.1 focus31 and mild31 evaluations. They do not measure the new input filters or the complete current decision path.

Use `python tools/evaluate42.py /private/holdout/cases.csv --development-ids /private/development.txt` on an authorized independent holdout. Supply a nonempty exclusion list of all pseudonymous training and validation participant IDs, one per line. CSV columns are `image,patient_id,grade,red_mask`. Image paths are relative to the CSV. Use grade 0–4. An optional red lesion mask is an aligned grayscale 512 × 512 PNG with nonzero foreground. The evaluator reports technical rejections, inconclusive cases, mild precision, false positives, grade matrices and hits per submission. It scores the union of the two actual web candidate layers against annotations using one-to-one connected-region overlap, including tiny regions of 1–6 reference pixels. It reports mask coverage separately. No data is sent or trained. Ensure label quality, split integrity and alignment independently. The two web layers do not establish lesion type. Keep manifests, masks and model files private.


## Web workspace

Select or register a fictional patient, complete the examination questions and confirm permission. Then upload or capture one photograph per selected eye. For a guided demonstration, select the demo patient. The server runs both classifiers automatically. Upload a single JPEG or PNG per eye, 512 pixels or more on each side, up to 12 MB and 24 MP. Check the eye labels manually. A spot preview runs automatically when the shorter side reaches 768 pixels. A 5 × 5 occlusion view measures score changes when part of the input is covered.

Use the top navigation to switch pages. The footer opens the privacy policy without leaving a screening.

Choose **Download report** for the seven-page PDF. Page 6 uses the same result-based specialist suggestion as the screen. The app applies rules to both models across all submitted eyes and the symptom answers. It does not ask patients to select a doctor or provide appointment details. Page 7 is an unsigned PDF worksheet for a licensed clinician. Nothing is automatically prescribed, signed, scheduled or sent. Download a copy before leaving the session. Edits in a PDF viewer do not update the stored report. Historical reports keep their original content.

The 60% top-score and 15-point margin criteria come from V1. If both models rank mild DR first with a lead of at least 15 percentage points each and either scores below 60%, the app shows **Possible mild DR · Low confidence** and recommends prompt eye doctor review. Other uncertain results remain inconclusive. Both categories remain flagged for review and excluded from clear grade counts. This display rule applies to each eye independently and leaves evaluation and referral priorities unchanged. These are unvalidated research checks. Sudden vision symptoms take priority over model scores. See [National Eye Institute warning signs](https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/retinal-detachment) and [finding an eye doctor](https://www.nei.nih.gov/eye-health-information/healthy-vision/finding-eye-doctor).

The application keeps records and reports in the current server session. A reload or disconnect may discard them. Use Patients → Backup & restore for passphrase-encrypted backups. Store the passphrase safely. Only open trusted backups. An empty session can restore a backup directly. In a non-empty workspace, check the backup and confirm the merge. Conflicting patient details and reports are blocked. PDF, CSV and patient ZIP downloads are unencrypted. Clear the workspace from About project before sharing a device. The public demo has no patient directory shared across sessions.

This release changes the workflow. It retains the 3.1 portable models. Consensus scored 68.01% on 5,242 internal images and 24.27% on FDR26. Mild review scored 65.57% and 23.14%. Neither is validated for clinical use. The 68.92% Cross-version ensemble remains desktop only. Photo quality guide image from [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.retina) by Mikael Häggström, CC0. Archived V1 grading metrics are separate from web results.

## Using version 3.7

**3.4 — Screening.** Start on Home, select a patient, answer the required questions, and add the labelled images. The progress bar identifies the current step. The top navigation retains one active draft, including the original photos in session memory. Home offers **Resume screening** or **View latest result**. Remove an individual photo to replace it or switch to camera. After analysis, **Retake photographs** starts a new visit with the same answers and keeps the previous report. Starting over, choosing another patient or running the demo replaces the active visit.

**3.5 — Records.** Open a patient to compare two different visits for the same eye. Use **View patient history** or **Open this visit in History** to jump to the matching records. Clear filters to show all visits again. Search by alias, image name, patient ID or report ID. The most recent patient deletion can be undone during this session. Backups contain saved records, reports and previews. Original photographs are excluded. Version 4.2 allows optional questionnaire recovery. Keep your original images separately.

**3.6 — Results and clinician review.** Results show each eye, any unassessed side and the next step above the detailed scores. Patient summaries include a short action in the selected language. Technical labels and the complete report remain in English. The translations have not been clinically validated. On configured installations a clinician can record findings, a referral destination and a reminder. The printable review is a separate addendum linked by report ID. It does not modify the original seven-page report, issue medication or book an appointment.

**3.7 — Reliability.** Duplicate and conflicting imports, stale team versions, unavailable models, failed previews, retakes, new upload sources and session isolation are covered by regression tests. To exercise the web release locally, use a web checkout with the private ONNX files available and run the web test modules listed below. The model weights, inference thresholds and historical benchmarks remain unchanged.

## Changes in 3.3.1 through 3.3.9

The seven-page design, navigation, dashboard and existing private model format are preserved. Earlier reports stay in their original form.

| Area | Available in this release |
| --- | --- |
| 3.3.1 Patient intake | New registration clears the previous form and consents. Name, age, dates, contact details and duplicate checks run before saving. |
| 3.3.2 Photography | Colour, coverage, contrast, exposure and fine detail checks. Likely duplicates across eyes are blocked, including many recompressed and reflected copies. |
| 3.3.3 Questionnaire | Session drafts, optional health history, date checks and an early pause for reported or uncertain sudden symptoms. The extra measurements are recorded for review and do not change classifier scores. |
| 3.3.4 Explanations | Automatic candidate maps and masking previews in the PDF when available. Coordinates use the top left of a normalized map. Counts represent highlighted regions and cannot confirm clinical lesions. |
| 3.3.5 Records | Edit, pause or renew permission, compare visits by eye, search by report ID and export matching eyes. Encrypted backups can cover a single patient or the session. Undo the latest screening removal within the same session. |
| 3.3.6 Review | Compare an original PDF against its stored copy. The QR contains only a report ID. Configured staff can review pending cases, record referrals and download calendar reminders. |
| 3.3.7 Reading | Optional large text and contrast. Separate one-page patient summaries support English, Kannada, Hindi, Telugu and Tamil. Specialist information and technical terms remain in English. Indic PDF rendering requires Pillow with libraqm, the bundled fonts and the FriBidi runtime (libfribidi0 on Debian, provided via packages.txt). |
| 3.3.8 Evaluation | Benchmarks show historical missed grades and false positives. The offline evaluator counts rejected and inconclusive images separately. |
| 3.3.9 Reliability | Smaller reports, bounded concurrent model operations, recovery from damaged local model copies when a verified source is available, and tests for private account isolation and conflicting writes. |

**Limitations.** Image checks are heuristics. Bad images may pass and usable pictures may be rejected. Eye identity, grade and lesion locations require independent review. The app cannot verify which eye was photographed. Use the top navigation within the same tab to retain active photos. Refreshing, starting another visit, editing the examination or changing patients can clear them. The historical benchmarks predate the new quality filters. No clinical or accuracy improvement is established.

### Private research installation

Public sessions have no staff logins or common patient store by default. For an isolated authorized installation run `python tools/setup_workspace.py reviewer Clinician /absolute/private/directory` on the server outside any public directory. Use a new private directory and a unique password. The tool creates a private workspace.toml. Add its settings to the installation's private Streamlit secrets. Never commit or share this file. Keep an independent protected copy of the encryption key. Losing the key makes saved work unreadable. Use a persistent private volume with restricted access. Do not rely on Community Cloud local files for durability.

An Operator can record visits. Only a Clinician can attest reviews. Workspaces default to separate accounts. To opt in to shared records on a private installation, set the same team value under each authorized workspace.staff account in private Streamlit secrets. Team IDs accept 1–48 letters, numbers, dashes or underscores. A team uses its own encrypted records. Joining a team does not copy the account’s prior records. Anyone assigned to the team can see its records. Restrict membership accordingly. Sign in before creating records. To transfer de-identified cases, use the encrypted patient export and restore it into an empty workspace. Staff access expires after 20 minutes idle, checked periodically and on interaction. Sign out before leaving a shared device. A concurrent edit blocks the stale save. Back up the conflicting session before reloading. The activity list covers the last 500 events and is not an immutable audit log.

Review receipts bind the staff entry to the stored report using a workspace authentication key. They do not verify professional credentials or replace a legally signed prescription. Changes made outside the app will fail the original PDF comparison. Calendar reminders are manual downloads. No email, SMS, pharmacy or hospital service is connected.

### Independent evaluation without Colab

Run `python tools/evaluate33.py /private/holdout/cases.csv` with the verified local model pair and an authorized, independently graded, patient-disjoint holdout. Use a CSV header of `image,grade` and one relative image path plus integer grade 0–4 per row. Keep each site's data separate. The tool rejects repeated image bytes. Verify participant separation independently. The output includes five-grade confusion matrices, recall by grade, mild misses, false positives, sensitivity and specificity at grade 2, and coverage. Highest signal uses the larger model grade for analysis. Clear agreement is a subset. Neither is a replacement for all-case evaluation. No patient images or filenames are included in the aggregate JSON.

## Deployment for maintainers

GitHub Pages serves `main/docs`. Streamlit Community Cloud runs `app.py` on Python 3.14 with `requirements.txt`. Keep the repo and deployed code under trusted control. Do not expose the private release directory through a static web server. Only the two verified ONNX files belong on the inference host. The runtime validates their size and SHA-256 before constructing CPU sessions. No model file or access credential is sent to screening visitors.

For automatic recovery on a fresh host, mount `browser-models/` outside any public file serving path beside app.py, or place grade.onnx and detail.onnx at the root of a separate **private** GitHub repository. Add the following to Streamlit app secrets, using a fine-grained read-only Contents token scoped only to that private repository. Never commit the token or weights.

```toml
[models]
repository = "OWNER/PRIVATE-REPO"
token = "REPLACE_IN_STREAMLIT_SECRETS_ONLY"
```

For an isolated running instance, a maintainer may run `python tools/build_runtime.py PATH_TO_EXTRACTED_BROWSER_MODELS` locally and submit the resulting private bundle at the app's `?service=provision` maintenance view. It installs only the exact two preapproved byte sequences, has no download or replacement operation for an installed release, and accepts no user-supplied paths. This cache is ephemeral on Community Cloud. A replacement instance needs the private repository connection or provisioning again. Check Model information → Check analysis service and run the demo after deployment. No predictions are fabricated when the service is unavailable.

Run `python -m unittest discover -s tests -p 'test_private32.py' -v`, `python -m unittest discover -s tests -p 'test_cloud_entry.py' -v`, `python -m unittest discover -s tests -p 'test_v33.py' -v` and `python -m unittest discover -s tests -p 'test_v37.py' -v` on a web checkout. Some tests are skipped without the private models. Keep desktop installations separate.

## Run the complete desktop workstation

The desktop launchers use `requirements-desktop.txt`, which includes the Streamlit pin and the original Python 3.12 machine learning dependencies. For a manual installation use `python -m pip install -r requirements-desktop.txt` in your Python 3.12 environment.

1. Download the source and extract **RetinaAI-3.1-Private-Models.zip** beside **app.py**. This gives you **model/** and **browser-models/**. The pack is distributed separately to authorized users. Never move it into **docs/**.
2. Install Python 3.12. Use **Start_RetinaAI.bat** on Windows or **bash start.sh** on Linux. The launchers check the private desktop files. Back up existing databases with their key before upgrading. Use an empty test database for demonstrations.
3. Under **New screening → Model and explanations** choose **3.1 Cross-version** or **3.1 Early review** explicitly. Earlier options remain available. Turn off Compact mode and enable research vessel and lesion candidates, four views, candidate checks and patch comparison for the Recheck and Extended overlays.
4. For a release check, run `python tools/verify_pack.py` and `python -m unittest discover -s tests -v` from an activated environment. Retraining instructions are in the release notes.

The GitHub tree contains project source, runtime assets, aggregate reports and verification hashes. Model parameters are private. The Android companion is supplied as source. The public app runs server-side inference. The desktop installation remains local for authentication, records, audit, encrypted exchange, bilateral screening, PDF reports and full model comparison.

## Earlier release documentation

The sections below describe prior distributions with bundled models and refer to files in the separate private pack. Follow the 3.1 instructions above for this release.

## RetinaAI 3.0

A local Streamlit research workstation for diabetic retinopathy screening. The project keeps the seven original Keras files, the original patient and history foundations and the evaluation artifacts. The new interface groups the workflow by role. It contains no patient database, preset staff password or live clinical integration.

**Non-commercial academic use only.** See model/studies/detail/NOTICE.md for the DDR attribution and share-alike terms. The supplied weights have no independently verified clinical performance. Use synthetic or authorized de-identified data. A low score, empty mask or missing image cannot exclude disease. Do not use these outputs to make clinical decisions.

## Start here for 3.0

- Read [2.9 versus 3.0](RELEASE30.md) for outcomes and [end-user validation](VALIDATION30.md) for checks and limitations. The 90% target remains unmet. This project is for academic research only.
- Extract the entire ZIP into a new writable folder. Use Python 3.12. On Windows run **Start_RetinaAI.bat**. On Linux run **bash start.sh**. The initial dependency installation requires network access or a prepared package cache. Inference runs locally. Keep copies of the original databases and key together before any upgrade.
- Open **New screening → Model and explanations → 3.0 Balanced** or **3.0 Mild review**. The original default remains available. Select a 3.0 mode explicitly. Both new modes request independent review for every prediction.
- For detailed maps, turn off Compact mode and enable **Show research vessel and lesion candidates**. Leave the four-view, 2.6 and 3.0 checkboxes enabled. The shorter image side must have at least 768 pixels. Use the layer list to compare original, 3.0 patches and 3.0 Tiny review. The patch finder jumps to a selected candidate at 600% zoom. Use opacity to inspect the underlying photograph. Do not add the counts from different layers.
- Open **Training results** for the matched cohorts and **Validation** for your own authorized de-identified CSV. See [CPU reproduction](REPRODUCE30.md) to retrain in a disposable copy. Pretrained models are bundled. No Colab account is needed.

## Earlier 2.9 release

See [2.8 versus 2.9](RELEASE29.md) for the five fixes, usage changes and comparable results. [Validation](VALIDATION29.md) covers the tested workflows, known limitations and reproduction commands. The trained model versions keep their original names.

For a clean setup use Python 3.12 and follow the installation instructions below. To upgrade, close 2.8 and extract 2.9 into a new folder. Back up both encrypted databases and the matching key together. Test with copies using the storage settings below. Reuse your existing key for existing databases. The app adds a table and triggers for temporary consultation downloads when it opens the copy. Keep your original backup separate. Never include your key or database in a shared project ZIP.

## Local CPU upgrade through 2.8

Start with [COMPARISON.md](COMPARISON.md) for exact results. The best pooled accuracy was 70.59% and mild recall remains low. No GPU or Colab runtime is needed. The raw datasets are excluded. Keep the folder structure intact and install the updated requirements, including LightGBM and XGBoost.

1. Open **New screening → Model and explanations** and select **2.8 Ensemble** for the pooled comparison or **2.8 Mild review** to inspect early-grade errors. The 2.5 specialist and 2.7 hierarchical grader are also selectable. The original 224 model remains the default. The technical and fundus checks still apply. New models flag every graded result as uncertain for independent review.
2. For the 2.6 overlays, turn off **Compact mode**. Enable **Show research vessel and lesion candidates**, **Combine four views for red lesions · 2.4** and **Check and count lesion candidates · 2.6**. Use an authorized, high-resolution image with a shorter side of at least 768 pixels. The viewer shows lesion counts, the original layers and the new candidates. The area table uses the earlier standard masks.
3. For the new graders, the optional occlusion map recomputes scores with different blocks hidden. The older neural graders retain their original explanation tools. For Python or MATLAB use the grader names `mild25`, `ordinal27`, `local28` or `early28` in the bridge.
4. In **Training results**, inspect the exact grade, confusion matrix, mild errors and IDRiD or DDR lesion results. [REPRODUCE28.md](REPRODUCE28.md) describes the local methods and limitations.

## Earlier combined models in 2.4

The optional combined grader reached 69.32% exact five-grade accuracy on 7,962 test photographs, up from 65.96% for the strongest single grader on that data. It graded only 19 of 533 mild photographs correctly. The original default and all 16 Keras models are preserved. No Colab session, Google account or GPU is needed.

1. In **New screening → Model and explanations**, choose **Combined 224 · 2.4 research**. Expand **Compare the three research graders** in the results. The Python bridge also accepts `fusion`.
2. For red lesion overlays, turn off **Compact mode**, enable **Show research vessel and lesion candidates** and **Combine four views for red lesions · 2.4**. Use an authorized photo at least 768 pixels on its shorter side. Compare the separate 2.2, 2.3 and 2.4 layers. Four views take longer and can miss lesions that the earlier overlays found.
3. Open **Training results** for per-dataset results, grade errors and lesion counts. See [RESULTS24.md](RESULTS24.md) for the evaluation and limitations. The 90% goal is still open.

## Earlier 2.3 pilot

- Start the app locally with the instructions below. A GPU and Google account are unnecessary for inference. All 15 earlier Keras files and the original default are preserved.
- Open **Training results** to compare the CPU pilot with 2.2 Spatial on six datasets. Expand **Review errors by severity** to see mild cases and the confusion matrix. See [RESULTS23.md](RESULTS23.md) for the full comparison, the interrupted T4 run and limitations. The new weights came from the completed CPU experiment. No final GPU weights were recovered.
- In **New screening → Model and explanations**, use **DDR pilot 224 · CPU research** for the new comparison. The Python bridge also accepts the grader name `pilot`.
- For the additional lesion review layers, disable Compact mode and enable **Show research vessel and lesion candidates**. Use an authorized image with a shorter side of at least 768 pixels. Inspect each **2.3 small-region review** layer alongside the original and the 2.2 overlay. The review filters have mixed results and do not change the combined mask, grade or area estimates.
- See [gpu/CREDITS.md](gpu/CREDITS.md) for data attribution and research-use conditions. The source manifests and scripts are included for reproducibility. The raw public data and user databases are excluded.

## Earlier 2.2 models

**The 90% exact five-grade accuracy target was not reached.** The new graders miss mild cases and generalize poorly to the external FDR26 collection. The study is for error analysis. Do not use it for diagnosis, triage or treatment decisions.

1. Open **Training results** to compare the archived 2.1 Mixed grader with **Three-source** and **Spatial**. Review the confusion matrices, external results and false-positive counts. See **EXPERIMENTS22.md** for commands and exact benchmarks.
2. Under **New screening**, select a consented test record and open **Model and explanations**. Select **Spatial 224 · research** or **Three-source 224 · research**. Both combine two orientations. Explanations show the original orientation. The original model remains selected by default.
3. Turn off Compact mode and enable the 2.2 vessel and lesion option. Use a de-identified, authorized high-resolution fundus photograph. The detailed red lesion maps require at least 768 pixels on the shorter side. They are skipped on smaller files. Do not upsample small files to bypass this check.
4. For accepted photos, inspect the research layers beside the original. Microaneurysm and haemorrhage candidates are size-filtered in the combined overlay and pixel coverage table. The **unfiltered** layers keep more small marks and produce more false positives. The masks never change the grade.

## Other features

- Clinicians can hide the model output and outside opinions during review, then record a grade per eye. The review queue still uses model priorities. Original scores are retained. Reports and Analytics show clinician grades and aggregate agreement. No automated retraining uses local records.
- **District twin** can estimate the number of stations and reviewers needed at a target average utilization, then simulate the comparison. **Reminders** shows upcoming and overdue follow-ups. Sidebar navigation and common controls support five languages, with English fallback. Technical content and some forms remain English.
- **STUDIES.md** documents the 2.1 training, benchmarks, attribution, source downloads and reproducible commands. The raw datasets are excluded. Inference uses the bundled model files offline. The separate numeric classifier runs through tools.tabular.
- The **android** folder contains source and a signed debug companion APK for local file checks. It has no on-device grader. See **android/README.md**.

If you already run an earlier version, extract this version into a new folder. Stop the old app and back up both databases and their key together before testing with copies. Point the environment settings below at the copies and their matching key. Keep the old installation intact. Never run both versions on the same database concurrently. Use a fresh virtual environment.

## Start on Windows

1. Install 64-bit Python 3.12 with the Windows Python launcher. Extract the entire ZIP into a writable local folder. Keep the directory structure together.
2. Double-click **Start_RetinaAI.bat**. On the first launch it creates a virtual environment and installs the dependencies. TensorFlow is large, so allow time and disk space. If the browser stays closed, open the local URL printed in the window, usually http://127.0.0.1:8501.
3. Create the first administrator locally. Use a private password of at least 12 characters. Open **Team access** and create a separate **Clinician** account to review cases.
4. Register a test patient under **Patients** and record both consents. Choose **New screening**, select the patient and upload distinct right and left captures. For one eye, select its side explicitly. Use JPG or PNG, minimum 224 pixels on each axis, up to 20 MB and 40 megapixels per image.
5. Select **Analyse and save**. Check technical warnings, inspect the layers and open **Reports**. Sign out and sign in as the clinician to record findings and a decision. Prepare fresh reports after review or referral changes.

For VS Code, open the extracted RetinaAI folder. Run these commands from that folder in PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

On Linux with Python 3.12 run `bash start.sh`. For the remaining commands activate the environment first. Use `.\.venv\Scripts\Activate.ps1` or `source .venv/bin/activate`. Run `python -m unittest discover -s tests -v` to check the installation.

### Offline use

Inference, reports, the included fonts, the dashboard graphic and the district simulation run locally after installation. Select **Compact mode** to reduce preview resolution, skip U-Net and avoid the dashboard animation after sign-in. External services are disabled by default. Configured meeting links open only on request. Sending appointment reminders requires a separate, explicitly enabled command. A standard webcam requires suitable retinal imaging equipment.

For an offline installation, use another machine with the same Python version, CPU architecture and OS. Download wheels with `python -m pip download --only-binary=:all: -r requirements-desktop.txt -d wheels`. Copy the wheels directory with the project and install inside a Python 3.12 environment with `python -m pip install --no-index --find-links wheels -r requirements-desktop.txt`. Training a new EfficientNet backbone uses ImageNet initialization and needs those weights cached or available. The ZIP contains the project and model weights, not a Python runtime or wheel cache.

## Access and storage

| Role | Access |
| --- | --- |
| Admin | Staff, system checks, audit, patient export and deletion, consent changes and screening operations |
| Clinician | Screening operations, clinical review, referrals and external opinions |
| Operator | Registration, screening, reports, history, scheduling, preparation and receipt of consultations |
| Analyst | Aggregate counts, model evidence, validation, scenario analysis and documentation |

Research pages are shared. Staff with patient access can see the local site's records. Only the Clinician role can approve a review. This is site-level access, without per-provider patient assignment or credential verification. Validate real professional identity independently. The audit table logs sign-ins, page openings and key operations. It is local and mutable by a database administrator. A session checks for inactivity over 20 minutes on the next interaction. Sign out and lock the workstation before leaving it.

The server binds to loopback by default. Complete first-run setup on a trusted local workstation. Never expose first-run registration or the development server publicly. Account passwords use Argon2id. Change your own password from the sidebar. Changing a password signs out that account on its next app interaction. SQLCipher protects the patient and legacy history databases. The default key is generated in `.private/local.key`. Back up this file separately and restrict access to the project directory. Loss of the key makes the database unreadable. For managed storage set RETINAAI_KEY_FILE outside the application folder, or supply RETINAAI_DB_KEY as 64 random hex characters through a secret manager before first use. Keep the same key across restarts. Do not share a working installation containing keys, databases or reports.

Use RETINAAI_PATIENT_DB and RETINAAI_HISTORY_DB to choose persistent database locations. V2 stores de-identified-by-workflow previews only when the source has already been de-identified by the operator. Stored JPEGs are resized, with metadata removed. Burned-in text can remain. Keep original captures separately if required. Prepared PDFs, CSVs and patient ZIP exports are ordinary unencrypted downloads. Protect or remove these separately. Patient deletion requires a fresh export and explicit confirmation. It removes linked local records and verification references, but does not recall downloads, audit events, outside copies or backups. Consent withdrawal blocks new screening and outgoing cases. It does not remove existing records. Review retention separately.

### Import an older installation

The source archive contained no populated databases. Do not copy a plaintext SQLite file over a V2 database. Stop the old app, back up its files, and run the following **before** first use, with new output paths.

```text
python -m tools.migrate /path/to/old/retinaai_health.sqlite retinaai_health.sqlite
python -m tools.migrate /path/to/old/prediction_history.db prediction_history.db
```

Run only for stores that exist. The originals are retained. Legacy reports are separate files and require the original paths under the local reports directory. Legacy prediction history is visible to Admin in History. Missing V1 eye information, images and review records are never fabricated.

### Review and exchange

- The queue orders cases by model grade and review flags. Inspect quality, the original preview, and overlays before recording independent findings. A saved review preserves the AI output. A referral decision creates a pending referral. Enter provider details and priority in Referrals. The scheduler stores local appointments.
- Reports produces an English clinical report and patient copies in English, Kannada, Hindi, Telugu or Tamil. The administrative UI, grade names, some identifying fields and provider text remain English or as entered. Translations need local review. A QR contains an opaque receipt code. Enter it under Verify report to check issuance or upload the PDF to check the exact bytes. A receipt is local to the originating database. It is neither proof of clinical validity nor an external digital signature.
- For store-and-forward teleconsultation, obtain permission and remove identifiers from images. Prepare a .rai case, convey the encrypted file and unique passphrase through separate approved channels. A clinician at another installation opens it and generates an encrypted reply. Import the reply once at the originating clinic. Verify the sender separately. The response is an external opinion and cannot approve the case. Compact transfers include only original previews and scores. The optional shared-folder mode can automate the delivery of replies. It never replicates the patient database.

## Optional integrations

No provider accounts, messages, patient records, access tokens or shared secrets are included. Validate these options using a dedicated test environment and dummy contacts. Use approved infrastructure and independently verify identity and consent before any live use.

- Calendar export requires a pending visit with reminder consent. It creates a private all-day ICS entry with an alarm one day before. The receiving calendar controls notifications. Dates use the workstation's local calendar.
- Run `python -m tools.reminders` for an offline count of eligible appointments for tomorrow. The optional sender requires an approved HTTPS endpoint in RETINAAI_REMINDER_URL and a secret in RETINAAI_REMINDER_TOKEN. Configure a gateway accepting bearer-authenticated POST requests with an Idempotency-Key header and JSON fields channel, destination and message. Enable delivery only with explicit authorization using `--send --channel email`, `sms` or `whatsapp`. The project stores general reminder consent. The gateway must enforce channel-specific consent and opt-outs. A successful HTTP response means accepted by the gateway. Confirm delivery separately. Reservations and ambiguous failures prevent automatic retries. Reconcile those with the gateway before retrying. No recurring task is installed.
- Set RETINAAI_MEETING_BASE to a trusted HTTPS room prefix. Generate a random code and share it through an approved channel. Authentication, waiting rooms and access controls depend on that provider.
- RETINAAI_OUTBOX and RETINAAI_INBOX point to pre-existing access-controlled folders. Configure the same strong, random RETINAAI_SITE_SECRET at the paired sites through a secret manager. Use separate directories for opposite directions. Folder transport and permissions are external. Choose the configured folder in **Consultations** to queue a case or reply. At the originating site, use **Reminders** for manual inbox checks or 60-second polling while the page is open. Only recognized pending replies are attached. A shared secret cannot identify individual authors. Manual exchange with a distinct passphrase per case remains available.

## Model evidence and experiments

See **RESEARCH.md** for training, model selection, segmentation, calibration, MATLAB and Simulink. The district simulator uses hypothetical rates. It is not a live district data feed. The dashboard artwork is decorative and never enters the inference pipeline. Noto fonts and their license are included in assets/fonts.

Relevant guidance includes the [ADA 2026 retinopathy recommendations](https://doi.org/10.2337/dc26-S012) and [OWASP password storage guidance](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html). The software has not been certified, independently security assessed or cleared for patient care.
