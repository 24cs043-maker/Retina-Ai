# RetinaAI V1.0 | End-user validation

27 December 2026 · Local Linux CPU · Python 3.12 · Streamlit 1.68.0 · Chromium

This is a software test report for the research prototype. Staff identities, dates, reviews and patient records were synthetic. Image checks used public research photographs and deliberately unsuitable inputs. The tests used isolated storage and did not send any patient messages. The validation scripts did not train models or use Colab.

## Results by workflow

| Area | Test performed | Outcome |
| --- | --- | --- |
| Installation and upgrade | Checked Python dependencies, compiled sources and opened Ensemble against a test database created by Ensemble. Repeated initialization and signed in. | Passed. Previous review, exam, PDF receipts and import of the existing encrypted case remained available. An old packet could not acquire a new download grant automatically. |
| Access | Invalid setup password, account creation, wrong password, lock after five failures, timed recovery, 20-minute idle timeout, disable and password rotation. | Passed. Expiry and account changes cleared the session on the next app run. |
| Page access | Opened all visible pages for Admin (19), Clinician (17), Operator (16) and Analyst (7), including dashboards. Checked restricted menu entries. | Passed in Chromium. This is a navigation check. Action tests are listed separately. |
| Registration | Missing consent, matching name with DOB or phone, matching age, age zero, differing birthdays, override and search. | Passed. The browser retained the warning form and cleared details and consent after successful override. Age matches are suggestions for human review. |
| Capture and grading | Valid left and right examples, two different images, identical bilateral images, corrupted JPEG, undersized image, unsuitable capture, one rejected eye and valid fellow eye. | Passed. Invalid uploads and duplicates were blocked. The unsuitable eye received no grade. A bilateral case was saved from the browser. |
| Model selection | Ran all 12 selectable grading paths on a retinal image with compact previews. Exercised detailed local inference, occlusion and the four-view lesion pipeline. | Passed. The test verified output structure and the presence of maps and counts. It did not certify any individual grade. |
| Clinician review | Priority queue, hidden model output, two per-eye grades, ungradable, duplicate sign-off, prohibited role, plan, referral and follow-up. | Passed. Stored model outputs were unchanged. A different browser session downloaded the updated patient copy from an already-open report tab for that same screening. |
| Reports | English clinical PDF plus patient copies in English, Kannada, Hindi, Telugu and Tamil. Tested corrected grades, rejected eye, plan, active bookings, missing follow-up, region counts, maps and unavailable evidence. | Passed. Extracted text from all six copies. Visually inspected the Kannada copy and clinical evidence page. Grade names and some status fields remain in English. |
| Verification | Decoded each first-page QR code, compared the local receipt and file hash, then modified PDF bytes. | Passed. All six references matched. Edited copies failed exact matching. The browser also accepted the original and rejected the edited example. |
| Scheduling | Follow-ups with and without reminder permission, multiple dates, completion, cancellation, booked referral, private calendar, simulated reminder delivery and revoked permission. | Passed. Active dates appeared on reports. A closed appointment could not produce a new calendar file. |
| Consultations | Full and compact packets, incorrect passphrase, malformed import, response, replay, local folder delivery, deletion, expiry, wrong actor, altered packet, disabled account and withdrawal of each consent followed by restoration. | Passed. The open Chromium tab downloaded a permitted packet and then failed to generate another copy after consent withdrawal. Existing files outside the app remain outside its control. |
| History and export | Two visits, progression page, archive contents and stable export fingerprint, linked-record removal, older storage migration and encryption checks. | Passed. The two-visit archive contained both clinical copies. Deleting the test patient removed linked case data, receipts, consultation grants and scheduled records. |
| Analytics and administration | Ran CPU shape checks. Exported audit, daily totals and district simulation CSV files. Checked model registry, prior results, review counts and simulated queue accounting. | Passed. Simulated capacity is an estimate. |
| Evaluation | Invalid CSV columns, valid per-site file, single-class site, absent grades, false mild alerts, mild misses and JSON export. | Passed. Single-class sites were marked ineligible for referral metrics and undefined grade rates were left unavailable. |
| Android companion | Compared the bundled APK checksum to the companion README and checked ZIP integrity. | Passed file checks only. The Android Baseline companion was preserved. |

## Repeat the checks

From the extracted RetinaAI directory, activate the Python environment described in README.md.

```bash
python -m pip check
python -m compileall -q .
python -m unittest discover -s tests -v
```

The release suite contains 97 existing tests and 14 new tests. All 111 passed with Poppler's pdftotext available. Three text-extraction tests are skipped if that executable is absent. The browser exercises, QR decoding, migration rehearsal and dataset replays are additional checks outside this count.

The optional local replay uses existing data. Replace both directory arguments with the appropriate local paths. Either argument can be omitted to run only one check.

```bash
python -m tools.recheck29 --grades /path/to/grading-data --regions /path/to/patches
```

The grading directory needs retina224.npz, aptos.parquet, ind_train.parquet and ind_test.parquet matching gpu/sources.json. The patches directory needs the prepared IDRiD test arrays and split.json used by the Spatial lesion pipeline. The command checks grading file hashes and lesion split names, then compares every recorded test confusion matrix or lesion metric with the baseline. The ZIP contains [the aggregate output](test_replay29.json). Source image datasets are excluded. See [the release comparison](WORKFLOW.md) for sample sizes, error counts and interpretation.

## Remaining checks outside this environment

- A clean Windows workstation install, actual fundus camera, physical Android device or emulator and other browser engines.
- Live delivery through a clinic messaging service, actual video service, cross-site infrastructure and MATLAB execution. Local or simulated checks cover only the parts above.
- Independent security assessment, concurrent clinic load, professional translation review and independent clinical validation. No patient-care readiness or 90% accuracy claim follows from these tests.
