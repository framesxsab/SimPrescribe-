# SimpliScribe faculty demonstration

Prepared 11 October 2026. Use only synthetic data on this Windows machine. This is a demonstration of a prescription review aid, not clinical approval. Read [the gap report](PRESENTATION_GAP_REPORT.md) before presenting.

## Environment and safe preparation

Run from `C:\Users\singa\Desktop\simpliscribe` in PowerShell. Keep the existing `v0.2.0-rc.1` tag unchanged. The presentation work is on `presentation-readiness-20261011`.

```powershell
$DemoPython = (Resolve-Path '.\.venv-windows-rc\Scripts\python.exe').Path
& $DemoPython -c "import sys,importlib.metadata as m; assert sys.version_info[:2] == (3,11); assert [m.version(p) for p in ['paddlepaddle','paddleocr','paddlex']] == ['3.2.2','3.4.0','3.4.3']; print(sys.executable)"
& $DemoPython -m pip check
& $DemoPython -m scripts.presentation_demo prepare --port 8765
```

`prepare` first checks whether the port can bind without stopping any process. If occupied, choose another port, for example `--port 8766`. It creates a new `tmp/presentation-demo-*` directory, generates local passwords/session secret, applies both Alembic migrations, seeds the approved pharmacy, and creates fixtures. It never copies `.env` or uses the normal application database. There is no global Python fallback.

The current rehearsal directory is `tmp/presentation-demo-ougzjtss` (port `8767`); its credentials are in its ignored `demo.json`. The original evidence in `evidence-fresh` is preserved. The final post-change Chromium captures, logs, PDF, countercase and offline backup are in `evidence-review-completion`. To use that prepared directory, first run the reset command below. Alternatively prepare a new directory and use the path/port it prints.

Use the exact `DEMO_DIRECTORY=` printed by preparation:

```powershell
$DemoDir = 'C:\Users\singa\Desktop\simpliscribe\tmp\presentation-demo-<generated-suffix>'
$Demo = Get-Content -LiteralPath (Join-Path $DemoDir 'demo.json') -Raw | ConvertFrom-Json
& $DemoPython -m scripts.presentation_demo serve --directory $DemoDir
```

Run the server in a dedicated terminal. `serve` explicitly binds `127.0.0.1`, enables authentication, uses local fallback structuring and real CPU PaddleOCR, disables external alternatives and OIDC, and keeps retained prescriptions inside the disposable directory. Temporary upload copies use the application's existing `uploads` spool and are removed by the normal upload handler; unrelated uploads are not reset or deleted. No product setting or `.env` is rewritten.

Existing cache: `tmp/ocr-cache/paddlex/official_models`, with all five cached models. Existing indexes: `data/medicine_lexicon.sqlite` and `data/medicine_optional_references.sqlite`. Keep these files. If `/api/health` reports `lexicon_index_ready=false`, validate the CSVs and rebuild only that index with the explicit interpreter:

```powershell
& $DemoPython -m scripts.validate_datasets
& $DemoPython -m simpliscribe.build_lexicon_index
# Only when optional references are missing/stale:
& $DemoPython -m simpliscribe.build_optional_reference_index
```

In a second terminal, check readiness before the audience arrives:

```powershell
Invoke-RestMethod 'http://127.0.0.1:8765/api/live'
Invoke-RestMethod 'http://127.0.0.1:8765/api/health'
```

Expect `alive`, then health `ready`, `ocr_ready=true`, `lexicon_index_ready=true`, `configured_provider=fallback`, and `authentication_required=true`. In the final post-change rehearsals, first liveness took 3.613 seconds and OCR became ready 18.959 seconds after process launch. Wait for readiness; do not claim models are ready merely because the login screen loads.

## Accounts and fixture

Passwords exist only in the ignored local `demo.json`. Read them locally before presenting; never display or commit this file. The account emails are synthetic:

| Role | Email | Preparation |
| --- | --- | --- |
| Patient | `presentation-patient@example.test` | Register through the UI using `DEMO_PATIENT_PASSWORD`; account is not pre-created. |
| Approved pharmacist | `presentation-pharmacy@example.test` | Seeded using `DEMO_PHARMACY_PASSWORD`. |
| Optional administrator | `presentation-admin@example.test` | Local bootstrap login using `ADMIN_PASSWORD`; use only for approval demonstration. |

The newest real-OCR evidence is in `tmp/presentation-demo-ougzjtss/evidence-review-completion/`. For the prepared demo database, reset the marked directory before presenting, then run:

```powershell
& $DemoPython -m scripts.presentation_demo reset --directory tmp/presentation-demo-ougzjtss
& $DemoPython -m scripts.presentation_demo serve --directory tmp/presentation-demo-ougzjtss
```

The seed pharmacy will have 20 Paracetamol 500 strips and 10 Amoxycillin 500 strips. Database rows and patient registrations are cleared; `demo.json`, models, source fixtures, screenshot evidence and backups are preserved. The server uses the generated local credentials in that file and binds only its configured loopback port.

Patient registration: synthetic full name, phone `0000000000`, PIN `400001`. No actual patient, licence, pharmacy credentials, or address is used. The seed pharmacy licence is explicitly `DEMO-*` and does not represent a real licence.

Fixture: `$DemoDir\synthetic-prescription.png`. It is a printed synthetic image, visibly marked **SYNTHETIC DEMO - NOT A REAL PRESCRIPTION**, with `Tab Paracetamol 500 mg 1-0-1 for 3 days`. OCR genuinely reads the image; no result is seeded or overwritten. This fixture does not demonstrate handwriting accuracy.

Seed inventory, verified against `scripts/seed_marketplace.py`:

| Exact inventory name | Unit | Synthetic unit price | Stock |
| --- | --- | --- | --- |
| Paracetamol 500 | strip | Rs 25.00 | 20 |
| Amoxycillin 500 | strip | Rs 80.00 | 10 |

Pharmacy: **SimpliScribe Demo Pharmacy**, PIN `400001`, pickup and local delivery enabled. The rehearsal quotes **two inventory units** at Rs 25 each to demonstrate total calculation and stock protection. This is test data, not a clinically determined dispensing quantity.

## Browser preparation

Use a normal Chrome window for the patient and an Incognito window for the pharmacist, or two separate browser profiles. Two tabs in one profile share the login. Multiple Incognito windows also share their Incognito session.

Open the pharmacist at `http://127.0.0.1:<configured-port>/login` and sign in before starting the walkthrough. Open patient registration at `/register/patient`. Relevant pages are `/`, `/marketplace`, `/history`, `/pharmacy`, `/orders`, and optionally `/admin/pharmacies`. Analysis and order URLs are generated by the app; do not copy an ID from a database that has been reset.

Pre-open the pages so Tailwind CDN and font assets load. The current UI depends on those external assets even though OCR/structuring are local. Fully offline styling was not established. Keep the screenshot backup open on disk before presenting.

## Five-minute walkthrough

| Time | Actions and expected screens |
| --- | --- |
| 0:00-0:45 | Explain the review-aid problem and synthetic-only boundary. Register the patient, then sign in. Show the dashboard and private history. |
| 0:45-1:55 | Choose the fixture, show that Start review requires consent, check consent, and submit once. Show the persisted processing page. Explain original-source retention and human review while OCR runs. Budget 45-60 seconds; the latest upload-to-review runs took 43.370 and 34.103 seconds. |
| 1:55-2:30 | Open the original. OCR extracted `Paracetamol` with strength `500 mg` and `twice daily`. Normalize the reviewed medicine name to the exact inventory name `Paracetamol 500`; enter the source timing `1-0-1`. Save, refresh, and confirm. The Add/Remove controls are available on this screen. |
| 2:30-3:45 | Find pharmacies near me. Show the approved matching PIN and `1/1` inventory availability. Select Pickup and request a pharmacist quote. Switch to the separate pharmacist session, open the request, open/download the original, select exact inventory, enter quantity `2`, unit price `25.00`, and a synthetic verification note. Submit the verified quote. |
| 3:45-4:30 | Switch to patient, refresh the order and show Rs 50.00. Accept COD quote. Stock changes 20 to 18. Switch to pharmacist: Start preparing -> Mark ready for pickup -> Mark fulfilled. Patient opens Orders and sees Fulfilled with the persisted timeline. |
| 4:30-5:00 | Explain FastAPI/Jinja, real PaddleOCR plus transparent fallback structuring, SQLite locally/PostgreSQL for production, medicine indexes, ownership/CSRF protections, and the open-source RC. State the limitations below. |

The clear fixture has high OCR confidence but still requires review; do not pretend it contains a low-confidence field. Its single source medicine is correctly detected. In both post-change real-OCR rehearsals, the browser exercised Add by removing that row and re-entering the same source-supported medicine as a patient-entered line; saving, refresh, confirmation, PDF, pharmacy discovery and fulfillment all used that line. This verifies the Add path but is not evidence that OCR missed a medicine. To show the live control without creating a duplicate, open the blank Add form and remove it without submitting.

False-positive removal was tested separately in Chromium with a controlled OCR-shaped analysis: the synthetic original listed Paracetamol while a clearly labeled test-only `NotInSource 90` line was seeded into the analysis. The patient removed that row, saved, refreshed and confirmed; only Paracetamol remained in the confirmed list while the original OCR-shaped snapshot and source stayed preserved. Evidence is in `controlled-row-removal-before.png`, `controlled-row-removal-after-refresh.png`, `controlled-row-removal-confirmed.png`, and `controlled-row-removal.json`. This is a UI/persistence test, not a real OCR result; do not present it as newly generated OCR.

The review page, details, order page and PDF mark manually entered lines for pharmacist verification. An empty medicine list cannot be confirmed or ordered. The real OCR countercase `synthetic-prescription-650.png` again preserved 650 mg, omitted the conflicting dataset entry, and marked review through confirmation/details in 29.433 seconds. Uncertainty labeling is also covered by synthetic golden cases, and unreadable input was tested with real OCR. Patient/doctor/date metadata remained `N/A` for the main fixture. Golden 10/10 is an extraction regression score, not clinical validation.

Demonstrate at most two negative cases: the disabled button before consent, and optionally an excessive quote quantity (`21` with stock `20`) producing a safe stock error. Restore `2` and submit. Keep corrupt-file, unauthorized-access, and stock-change-at-acceptance tests in the technical report.

## Reset and recovery

Repeat on a warm server only after processing has finished and users have stopped interacting:

```powershell
& $DemoPython -m scripts.presentation_demo reset --directory $DemoDir
```

The reset verifies the directory prefix, marker, database URL and resolved file/storage boundaries, refuses active uploaded/processing records, clears only that demo database's application rows in a transaction, and reseeds inventory. It preserves the Alembic schema, generated credentials, cached models, protected synthetic files, and captured evidence. Sign out and use fresh browser sessions; register the patient again. Rehearsal B used this reset while the same OCR reader stayed warm.

One order is retained per prescription/pharmacy, including after fulfillment; an identical request returns that order. A different mode for the same prescription/pharmacy conflicts. Reset or upload a new synthetic prescription for another live run; do not force a completed order backwards.

- During processing, refresh/back/forward reads the same analysis. Submit the upload once. If a failure page appears, retry from its saved source. A blank/unreadable source will remain a controlled failure; upload the valid fixture instead.
- If native OCR fails or the process exits, preserve the log and failed analysis. Do not fabricate a result. Restart only this demo server using the same command. If a record remains stuck in processing after a hard crash, use a fresh `prepare` directory and the screenshot backup; do not modify database states manually.
- If processing exceeds the available segment, say: **These screenshots show our previously verified synthetic application flow; they are not newly generated live results.** Continue with the backup.
- If stock changes, the server returns the order to Requested for a new pharmacist quote. Do not bypass acceptance checks.
- A port conflict means choose an unused port and prepare another directory. Do not terminate unrelated processes.

## Backup and cleanup

Verified evidence is retained locally in `tmp/presentation-demo-ougzjtss/evidence-review-completion/`. Open its `BACKUP.html` locally; it uses eight actual post-change rehearsal-B screenshots without a server or network and labels them as previously verified synthetic output. The backup includes the updated patient-entered review screen. The controlled row-removal captures are kept separate as technical evidence. Strength-conflict screenshots `C-01` through `C-03`, raw OCR records, order timelines, timing JSON, PDF and logs stay beside the backup. All are ignored runtime artifacts, not source-controlled screenshots.

After rehearsal, stop the dedicated server with Ctrl+C. Reset synthetic rows if desired. Leave the marked directory/evidence in place until the presentation; complete cleanup is optional. Do not run recursive cleanup against `data`, `uploads`, caches, production configuration, or an inferred path.

## Technical summary and faculty questions

Three demonstrated accomplishments: persisted real OCR with refresh-safe review; protected, authenticated patient-to-pharmacist handoff; integer-paise quotes with stock rechecking and audited fulfillment.

Three limitations: CPU OCR takes tens of seconds; exact inventory names may need patient normalization and source verification; synthetic software tests do not establish clinical accuracy or real-world pharmacy operations. Web asset dependence is an additional presentation risk.

| Likely question | Accurate answer |
| --- | --- |
| Is this an LLM or medical advice system? | The presentation uses real PaddleOCR and local rule-based fallback structuring. It reads an existing prescription and requires human review; it does not diagnose or prescribe. |
| Does 99.6% confidence mean clinical accuracy? | No. That is the engine's confidence for this clear synthetic image. Ten golden text cases are regression evidence, not clinical validation. |
| Why correct the extracted name? | The parser separates name and strength; marketplace inventory matches exact normalized names. We compare with the original and enter the supported exact inventory name. |
| Did OCR miss a medicine in the live fixture? | No. Its one source line was detected. Add was verified by re-entering that source-supported line as patient-entered; false-positive removal was tested separately with a clearly labeled seeded OCR-shaped case. |
| How does the app handle a reference strength conflict? | A synthetic 650 mg real-OCR countercase retained 650 mg, suppressed the 500 mg dataset reference and showed a review warning through confirmation/details. Compound and concentration cases also fail closed in regression tests. |
| Why is quantity two? | It is a synthetic test quantity to show server totals and stock updates. A qualified pharmacist must determine real dispensing quantities. |
| What does COD acceptance do? | It accepts a verified quote and reserves/decrements stock. No online payment is collected. |
| Does delivery track a courier? | Only pharmacy-entered fulfillment states were verified. No GPS or real logistics integration exists. |
| Is it safe for real patients now? | No clinical approval is established. Independent clinical evaluation, onboarding, privacy/regulatory review, consent governance, security operations, and production readiness remain separate. |
| What was released? | Open-source pre-release `v0.2.0-rc.1` at `db1ecd5`; this presentation branch does not change that tag or publish another release. |
