# RetinaAI V1.0 end-user validation

**123 automated tests passed** on Linux CPU with Python 3.12 and Streamlit 1.68.0. These include the 111 prior tests and 12 release-specific checks. Chromium exercises, model replays and the database upgrade rehearsal were additional checks. Staff and patient identities were synthetic. No real messages or consultations were sent.

| Workflow | What was checked | Result |
| --- | --- | --- |
| Upgrade | Opened a disposable encrypted Ensemble database in Patch. Signed in and reloaded the saved assessment, review, old receipt and encrypted packet. | Passed |
| Authentication | Invalid setup password, five failed sign-ins, lockout recovery, expiry, disabled account and password change. | Passed |
| Role access | Chromium opened each available page for Admin, Clinician, Operator and Analyst. Restricted menu visibility and unauthorized actions were checked. | Passed |
| Patients | Consent, normalized names, age-only duplicates, distinct birth dates, explicit override, retained inputs on warning and reset after saving. | Passed |
| Capture | Corrupt JPEG, undersized image, duplicate bilateral capture, dark rejected image, one usable eye and two distinct photos. | Passed |
| Inference | Each of 14 grading choices returned an output on a valid test image. Checked the quality gate, compact previews and Patch high-resolution mode. | Passed |
| Lesion research | Verified mask denominators, empty maps, non-merging extra regions, isolated haemorrhage proposals and invalid imported coordinates. Opened the patch finder and verified 600% zoom in Chromium. | Passed |
| Review | Hidden model evidence, saved clinician grades in both eyes, immutable AI output, duplicate review rejection, plan and referral. | Passed |
| Reports | Downloaded an updated patient report from a tab opened before another session signed off. Generated English clinical and English, Kannada, Hindi, Telugu and Tamil patient PDFs. Decoded all six QR receipts and rejected altered bytes. | Passed |
| Visits | Checked pending, completed, cancelled and booked visits. Confirmed closed visits stayed off PDFs. Calendar export and simulated reminder delivery obeyed tested permissions. | Passed |
| Consultation | Full and compact encrypted exchange, reply import, malformed file, replay, wrong password, expiry, password rotation, patient deletion and consent withdrawal from a different session. | Passed |
| Storage | Two-visit history, progression page, stable archive fingerprint, both clinical PDFs, export integrity and linked-record deletion. | Passed |
| Analytics | Training results, per-cohort comparisons, district simulation, CPU system check, daily totals, audit export and malformed and valid validation CSVs with JSON download. | Passed |
| Android companion | Checked unchanged APK hash and archive integrity. | File checks passed |

## Scope

The functional tests verify software behavior. They do not establish diagnostic safety, full translation quality or generalization. The external FDR26 scores remain low. The 90% grading target was missed. Tiny haemorrhages are frequently missed. Review [the comparison](PATCHES.md) before interpreting scores.

A clean Windows installation, physical fundus camera, Android device or emulator, live reminder provider, video service, cross-site deployment, MATLAB execution, independent security audit and clinical study remain unverified. Previously released downloads cannot be recalled.

## Repeat locally

From the extracted RetinaAI directory, activate the Python environment and run the following commands. Poppler's pdftotext is required for three additional text-extraction checks within the suite. They are skipped when unavailable.

```bash
python -m pip check
python -m compileall -q .
python -m unittest discover -s tests -v
```

The UI exercise used disposable local records and separately obtained public test images. No browser state, temporary credentials, database keys, test photos or personally identifying records are distributed.
