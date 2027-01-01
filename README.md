# RetinaAI V1.0

Explainable diabetic retinopathy screening for a college research demonstration.

[Screening workspace](https://gnanu-retina-ai.streamlit.app/) · [Project website](https://24cs043-maker.github.io/Retina-Ai/) · [Methods](METHODS.md) · [Evaluation](SPOT-STUDY.md)

## Try a screening

1. Choose a demonstration or select a patient. Complete the health questions and confirm permission to use the photographs.
2. Check the eye label and image quality. Analyze the photograph and compare Consensus with Mild review.
3. Explore candidate regions alongside the original. Review any uncertainty or referral guidance, then download the seven-page report. Use History to review saved screenings.

| Demonstration | Reference grade |
| --- | --- |
| Asha | No DR |
| Kiran | Mild DR |
| Meera | Moderate DR |
| Ravi | Severe DR |
| Tara | Proliferative DR |

These are selected teaching examples with fictional profiles. Their results do not estimate accuracy. Kiran illustrates a low-confidence result requiring professional review. Tiny-spot highlights can include false positives and do not change the screening grade. See the [evaluation tables](docs/comparison.csv) for results across datasets. This prototype cannot diagnose disease or issue prescriptions. Use only authorized, de-identified images.

## Workspace and privacy

The hosted workspace uses private server-side inference. Save an encrypted backup before ending a temporary session. Keep its password safe. Only aggregate measurements, checksums and source belong in this repository. Keep private models, clinical files and secrets out of public hosting.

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

1. Download the source and extract the **private desktop model pack** beside **app.py**. This gives you **model/** and **browser-models/**. The pack is distributed separately to authorized users. Never move it into **docs/**.
2. Install Python 3.12. Use **Start_RetinaAI.bat** on Windows or **bash start.sh** on Linux. The launchers check the private desktop files. Back up existing databases with their key before upgrading. Use an empty test database for demonstrations.
3. Under **New screening → Model and explanations** choose **Combined ensemble** or **Early review** explicitly. Earlier options remain available. Turn off Compact mode and enable research vessel and lesion candidates, four views, candidate checks and patch comparison for the Recheck and Extended overlays.
4. For a release check, run `python tools/verify_pack.py` and `python -m unittest discover -s tests -v` from an activated environment. Retraining instructions are in the release notes.

The GitHub tree contains project source, runtime assets, aggregate reports and verification hashes. Model parameters are private. The Android companion is supplied as source. The public app runs server-side inference. The desktop installation remains local for authentication, records, audit, encrypted exchange, bilateral screening, PDF reports and full model comparison.


## Access and storage

| Role | Access |
| --- | --- |
| Admin | Staff, system checks, audit, patient export and deletion, consent changes and screening operations |
| Clinician | Screening operations, clinical review, referrals and external opinions |
| Operator | Registration, screening, reports, history, scheduling, preparation and receipt of consultations |
| Analyst | Aggregate counts, model evidence, validation, scenario analysis and documentation |

Research pages are shared. Staff with patient access can see the local site's records. Only the Clinician role can approve a review. This is site-level access, without per-provider patient assignment or credential verification. Validate real professional identity independently. The audit table logs sign-ins, page openings and key operations. It is local and mutable by a database administrator. A session checks for inactivity over 20 minutes on the next interaction. Sign out and lock the workstation before leaving it.

The server binds to loopback by default. Complete first-run setup on a trusted local workstation. Never expose first-run registration or the development server publicly. Account passwords use Argon2id. Change your own password from the sidebar. Changing a password signs out that account on its next app interaction. SQLCipher protects the patient and legacy history databases. The default key is generated in `.private/local.key`. Back up this file separately and restrict access to the project directory. Loss of the key makes the database unreadable. For managed storage set RETINAAI_KEY_FILE outside the application folder, or supply RETINAAI_DB_KEY as 64 random hex characters through a secret manager before first use. Keep the same key across restarts. Do not share a working installation containing keys, databases or reports.

Use RETINAAI_PATIENT_DB and RETINAAI_HISTORY_DB to choose persistent database locations. research stores de-identified-by-workflow previews only when the source has already been de-identified by the operator. Stored JPEGs are resized, with metadata removed. Burned-in text can remain. Keep original captures separately if required. Prepared PDFs, CSVs and patient ZIP exports are ordinary unencrypted downloads. Protect or remove these separately. Patient deletion requires a fresh export and explicit confirmation. It removes linked local records and verification references, but does not recall downloads, audit events, outside copies or backups. Consent withdrawal blocks new screening and outgoing cases. It does not remove existing records. Review retention separately.

### Import an older installation

The source archive contained no populated databases. Do not copy a plaintext SQLite file over a research database. Stop the old app, back up its files, and run the following **before** first use, with new output paths.

```text
python -m tools.migrate /path/to/old/retinaai_health.sqlite retinaai_health.sqlite
python -m tools.migrate /path/to/old/prediction_history.db prediction_history.db
```

Run only for stores that exist. The originals are retained. Legacy reports are separate files and require the original paths under the local reports directory. Legacy prediction history is visible to Admin in History. Missing imported eye information, images and review records are never fabricated.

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
