# Final presentation readiness and MVP gap report

11 October 2026. Baseline: `db1ecd5b326c2b9316245574fbcb17ca4f991765`, released tag `v0.2.0-rc.1`. Work branch: `presentation-readiness-20261011`. The tag was not altered. No push, release, or public deployment is part of this work.

**Presentation judgment: DEMO READY — DOCUMENTED LIMITATIONS.** Two fresh post-change Chromium rehearsals completed patient registration through real OCR, patient-entered row review, confirmation, pharmacy quote, acceptance, pickup fulfillment, and history. A separate controlled Chromium case verified false-positive removal and persistence. Plan around the measured OCR delay and preflight the existing web assets; keep the local screenshot backup ready.

**MVP judgment: MVP REQUIREMENTS SATISFIED.** The agreed synthetic software flow is verified, including adding a patient-entered medicine line, removing a false-positive row, preserving the original OCR snapshot, and carrying the confirmed list through the pharmacist quote and fulfillment flow. The live fixture correctly extracted its one line, so the missed/false-positive cases are identified as controlled UI verification rather than claimed as real OCR outcomes.

**NOT CLINICALLY VALIDATED / NOT APPROVED FOR REAL-WORLD PATIENT DEPLOYMENT.** No independent evidence changing that judgment was supplied or created.

## Evidence and method

Current post-change evidence directory: `tmp/presentation-demo-ougzjtss/evidence-review-completion/` (ignored, local, synthetic only). The earlier `evidence-fresh/` directory remains preserved.

- `results.json`: both post-change full rehearsals, actual OCR text/lines/confidence/provider, timings, stock before/after, patient-entered confirmed line, final orders/timelines, desktop/mobile reflow observations, and browser errors (none).
- `controlled-row-removal.json` and `controlled-row-removal-*`: actual Chromium UI removal/save/refresh/confirmation using an explicitly seeded OCR-shaped false positive. This is not OCR output and is not presented as such.
- `C-650-records.json` and `C-*`: post-change real OCR countercase with 650 mg dosage, a visible review warning, no conflicting 500 mg composition/reference, and the same protection after confirmation/details. Its source image is synthetic.
- `server.log`: actual localhost Uvicorn requests for A/B/C; no response was fabricated.
- `A-*` and `B-*` PNGs: actual rendered post-change application states. `BACKUP.html` displays eight selected B captures locally, including the changed review screen.
- `A-report.pdf`, `B-report.pdf`: successful PDF response bodies. B's extracted PDF text includes the patient-entered verification note; the focused PDF regression verifies this behavior.
- Final pytest run: 220 tests passed. Golden regression: 10/10. Accessibility suite: ten states, 10/10, zero violations; real browser runs also recorded zero page errors and no responsive overflow.

The browser automation used real Chromium with separate patient/pharmacist cookie contexts against `simpliscribe.main:app`, `APP_ENV=development`, authentication enabled, real cached CPU PaddleOCR, fallback structuring, and external alternatives disabled. The two primary OCR/order runs used no test app, OCR stub, seeded analysis, or direct order-state mutation. Only the separate false-positive removal UI case used a labeled seeded OCR-shaped record; it did not create or mutate an order. The accessibility suite uses its existing seeded accessibility app and is a separate gate, not evidence of real OCR.

Rehearsal A used a fresh migrated database and clean sessions. Rehearsal B reset only the marked synthetic database while the application and OCR reader remained warm, then repeated the workflow with fresh sessions. In each, real OCR detected the fixture's single Paracetamol line; the patient removed it and re-entered the same source-supported line, explicitly marked patient-entered. Both preserved the original OCR/raw-text evidence, saved and refreshed the draft, confirmed the one-line list, generated details/PDF, found the approved PIN-matched pharmacy, requested and accepted the quote, and completed pickup through history. The separate controlled browser case removed the first OCR-shaped row and verified the remaining original line retained source index 1 across save, refresh and confirmation.

Initial automation attempts encountered response-capture/navigation assumptions, a confirmation-conflict status expectation, and a screenshot wait on external fonts. These were harness failures, not evidence that the product failed. Their local evidence remains outside the final evidence directory. Later supplemental harness assumptions about completed-order reuse and the history response shape were corrected against the source; completed-order deduplication was retained. No product behavior was weakened to make a test pass.

## Requirements matrix

Classifications apply to the evidence actually gathered in this run. A test of a synthetic actor does not validate a real professional or business.

| Requirement | Classification | Actual evidence/result |
| --- | --- | --- |
| Patient registration, invalid fields and bad login | COMPLETE AND VERIFIED | Browser registration 201, invalid registration 400, visible invalid-login message; login, refresh, logout and re-login passed A/B. |
| Authenticated upload and explicit consent | COMPLETE AND VERIFIED | Button disabled without consent, missing-consent API 400, real fixture upload 201 in A/B. |
| Real OCR initialization and liveness | COMPLETE AND VERIFIED | Cached PaddleOCR reached ready; liveness stayed responsive during initializing. Actual OCR text/lines and confidence were saved. |
| Processing progress, refresh/back/forward, no duplicate analysis | COMPLETE AND VERIFIED | Persisted processing/review states; A/B each retained one analysis for one valid upload. |
| Patient correction, add/remove rows, saved draft and confirmation | COMPLETE AND VERIFIED | Real browser added a source-supported patient-entered row, saved/refreshed, confirmed and carried it downstream. A separate labeled OCR-shaped browser case removed the first false-positive row, saved/refreshed, confirmed only the retained line, and preserved its source index plus original OCR/raw text. Empty confirmation is rejected. |
| Details, protected original, prescription history, PDF response | COMPLETE AND VERIFIED | Owner source bytes matched fixture; confirmed details show the patient-entered marker, history is revisitable, and B's PDF contains the correct medicine plus pharmacist-verification note. |
| Medicine reference loading infrastructure | COMPLETE AND VERIFIED | Current required index and optional-details HTTP 200 cold/warm; this proves loading, not reference-strength fidelity. |
| Strength-conflicting dataset information | COMPLETE AND VERIFIED within tested scope | Real OCR countercase preserves 650 mg, omits the mismatched composition/insight and alternatives, and flags review through confirmation/details/PDF. Compound and concentration cases are regression-tested fail-closed. |
| Empty medicine list safety | COMPLETE AND VERIFIED | Empty drafts remain empty across refresh; the UI shows a recovery message and disables confirmation. The API rejects empty confirmation, and marketplace order creation rejects an empty confirmed list. |
| Approved pharmacies and PIN coverage | COMPLETE AND VERIFIED | Seed pharmacy matched `400001`; outside-PIN discovery empty; pending pharmacy excluded and login rejected. |
| Exact-name inventory, quantities and prices | COMPLETE AND VERIFIED | Paracetamol 500 inventory persisted; 20 starting units, manual quote quantity 2 at 2500 paise. |
| Quote request and selected pharmacist source access | COMPLETE AND VERIFIED | Browser request and pharmacist queue; source 403 before request and 200 after selection. |
| Server-calculated quote, acceptance and stock recheck | COMPLETE AND VERIFIED | 5000-paise total; acceptance stock 20 -> 18; changed stock rejected 409 without decrement and returned request for re-quote. |
| Pickup fulfillment and order history | COMPLETE AND VERIFIED | A/B persisted requested -> quoted -> accepted -> preparing -> ready_for_pickup -> fulfilled; patient history showed Fulfilled. |
| Local-delivery workflow state machine | COMPLETE AND VERIFIED | Supplemental same-prescription order to a separate approved synthetic pharmacy reached out_for_delivery then fulfilled through pharmacy buttons. No real courier was involved. |
| Administrator pharmacy approval | COMPLETE AND VERIFIED | Browser pharmacy registration, pending 401, admin approval 200, then approved pharmacy login. Licence verification remained synthetic. |
| Retained professional correction workflow | COMPLETE AND VERIFIED | Authorized admin/staff uploaded through the live API with real OCR, corrected through the browser, refreshed, and retained original evidence. Reviewer-only permission is covered by automated tests; separate OIDC login is not rehearsed. |
| Unsupported/corrupt/unreadable inputs and retry | COMPLETE AND VERIFIED | Unsupported and corrupt files 400 with user errors; blank real OCR 422, saved failure, retry 422 on the same source/analysis with unchanged count. |
| Unauthorized sources/details and duplicate submissions | COMPLETE AND VERIFIED | Anonymous source 401; other patient source 403/details 404; unrelated approved pharmacy source 403; repeated request returned same order, repeated valid quote/acceptance 409. |
| Desktop/mobile visible experience | COMPLETE AND VERIFIED | 1366px and 390px review/order/history without page overflow; long-name inventory mobile check passed. Essential controls worked; no browser page errors or missing internal assets observed in A/B. |
| Clinical accuracy, real dispensing, licence/onboarding and operational compliance | NOT CLINICALLY / OPERATIONALLY VALIDATED | Only synthetic sources and actors were used; independent evidence is required. |
| Payments, GPS, real logistics, diagnosis/prescribing, automatic substitution, external notifications/password reset | DEFERRED BY DESIGN | Explicitly outside the agreed MVP; absence is not a software defect. |

The transaction, patient row reconciliation, and reference-strength conflict flows passed after the changes. No known agreed essential software MVP gap remains in the tested synthetic workflow. That result does not establish OCR clinical accuracy or real pharmacist behavior; those require external validation and are reported separately below.

## A. Demo blockers

**P0: None observed after two post-change full rehearsals and the controlled row-removal check.** Add/remove review, strength protection, pharmacy matching, quote acceptance and fulfillment all passed. No native Paddle crash occurred; that does not resolve the previously reported historical crash cause.

Conditional presentation risk: existing Tailwind/font network assets must load. A screenshot capture previously waited on a font; final evidence captured the actual rendered page without waiting for font downloads. The offline screenshot backup avoids this dependency. A fully offline live application was not established.

## B. MVP requirement gaps

Patient registration -> real OCR -> add/edit/remove review -> confirmation -> approved pharmacy -> quote -> acceptance -> fulfillment -> history all worked. Add was exercised in the real-OCR flow with a source-supported line explicitly re-entered as patient-entered; removal used a separate controlled OCR-shaped row and is labeled accordingly. Supplemental administrator, delivery and staff-review behavior also ran in the prior release baseline. The 650 mg countercase still returns an explicit review flag and suppresses conflicting reference metadata. An independently assessed clinical reference dataset has not been established.

Expected behavior is strength-consistent reference information or an explicit conflict warning. The fix preserves OCR dosage, removes contradictory composition/class/substitute metadata and insight, flags review, and prevents details, PDF, alternatives or edited records from restoring it. A real synthetic 650 mg OCR case passed through confirmation/details, and unit cases cover equivalent mass units plus ambiguous compounds/concentrations. It is no longer an open strength-conflict defect.

The review gap identified in the prior baseline is closed. Patients can add a blank row with no inferred clinical values, remove an extracted row, save an empty draft safely, and confirm a nonempty reviewed list. Server-side cleaning maps existing rows by stable source index, labels new rows as patient-entered, strips client-supplied marketplace fields, and retains original extraction/raw text/version history. Tests and browser evidence show only confirmed rows propagate to details, PDF and marketplace. The live one-line fixture did not naturally contain a missed or spurious medicine; false-positive removal was deliberately seeded and is not represented as OCR evidence.

## C. Known technical limitations and incomplete verification

Every item here includes expected/actual behavior, evidence, impact, presentation effect, and the smallest appropriate response. These are not all software defects.

| Capability/status | Expected and actual behavior | Evidence | User impact / demo blocker | Smallest appropriate response |
| --- | --- | --- | --- | --- |
| P1: OCR latency, COMPLETE AND VERIFIED with a measured limit | Review took 43.370 s (A) and 34.103 s (B), including upload, queue wait, real OCR, fallback structuring and browser processing refresh/back/forward checks. | `results.json` A/B timings and real OCR records. | Audience wait; not a blocker in the revised segment. | Preflight/warm the local app, budget 45-60 seconds, and use the backup if the allotted segment expires. No model/version change is justified. |
| P1: Live UI has a known network dependency; offline live styling is unverified | Current pages request Tailwind CDN/Google fonts. Online captures worked; offline live styling was not tested or established. The separate offline screenshot fallback was verified. | Templates; earlier font-wait failure; final real screenshots and backup check. | Network loss can affect layout. Conditional blocker if presenting without usable assets. | Pre-open/check pages and keep local backup; vendor existing assets only if offline live operation becomes a requirement. |
| P2: Broad header extraction, PARTIALLY IMPLEMENTED capability outside essential marketplace identity | Patient/doctor/date fields exist; this printed fixture's header metadata remained `N/A` while medicine extraction succeeded. | Actual OCR snapshots in `A-ocr-history.json`/`B-ocr-history.json`. | Informational headers can be missing. Account ownership still uses authenticated identity. Not a demo blocker. | State the limitation; do not infer identity from OCR. Extend parsing only with a representative failing fixture if required. |
| P2: Exact inventory naming, COMPLETE AND VERIFIED with a limit | Matching uses exact normalized medicine names, not name-plus-strength equivalence. The name required human normalization from Paracetamol to Paracetamol 500. | Original OCR vs patient-edited order snapshot; `marketplace.py`. | Availability may be missed with different labels. Not a blocker after honest source review. | Maintain exact supported inventory names and show the correction explicitly. Do not introduce automatic substitutions. |
| P2: Optional reference coverage, limited dataset-dependent capability | Valid optional index/details calls work, but no substitute/use/side-effect hits were shown for the edited name Paracetamol 500. Composition came from required data. | Confirmed details HTML, negative-case reference text, optional-index tests. | No reference candidate is better than inventing one. Not a core demo blocker. | Label references optional; do not claim this medicine's optional fields were demonstrated. Expand alias coverage only with an evidence-backed case. |
| P2: Repeat ordering, COMPLETE AND VERIFIED with a limit | Duplicate requests reuse one prescription/pharmacy order even after fulfillment; a changed mode conflicts. | `create_order` source and live completed-order duplicate response 200. | A repeat/reordered transaction needs a new prescription or isolated demo reset. Not a blocker. | Use supported reset/new-upload flow; consider reorder semantics only if requested. |
| P2: OIDC reviewer login and production PostgreSQL operation, IMPLEMENTED BUT UNVERIFIED live in this run | Code/tests exist. Fresh browser work used local native users/admin and SQLite; no external OIDC provider or production restore drill ran. | Configuration/security source, current test suite, rehearsal environment. | Cannot claim a production staff identity/deployment demonstration. Not a local presentation blocker. | Test those services separately if they are to be presented or deployed. |
| EXTERNAL VALIDATION: Actual projector, screen reader and independent usability | Desktop 1366px/mobile 390px and axe were checked; physical faculty projector and a real screen reader were not. | Screenshot/reflow/axe evidence. | Hardware/usability evidence remains missing. Not a demonstrated software failure. | One on-site check at the intended zoom/resolution before presenting. |

## Performance

All values below are current measurements, not reused release benchmarks.

| Operation | Rehearsal A | Rehearsal B |
| --- | --- | --- |
| Upload to review, including POST-to-review and processing refresh/back/forward checks | 43.370 s | 34.103 s |
| Warm details page navigation | 166 ms | 199 ms |
| Pharmacy discovery to visible result | 91 ms | 105 ms |
| Quote request to requested order page | 325 ms | 243 ms |
| Quote submit to quoted page | 214 ms | 218 ms |
| Acceptance to accepted page | 261 ms | 236 ms |
| Order history page load | 140 ms | 117 ms |
| PDF response | 86 ms | 68 ms |
| Automated full rehearsal after server readiness | 64.344 s | 50.533 s |

First liveness was 3.613 s after process launch; OCR became ready after 18.959 s. A separate warm real-OCR strength countercase took 29.433 s. Liveness remained responsive during OCR initialization. A/B upload timers begin at the upload click, end when the reviewed page returns after refresh/back/forward, and include queue wait, OCR and fallback structuring. OCR warmup ran concurrently with browser setup; its exact overlap with A upload is not separately timestamped, so A may include any remaining initialization. B used the warm runtime.

Historical 17.3-second upload-to-review and 1.06-second cold/217-ms warm details are machine-specific observations, not thresholds. The final timer starts at upload click and ends at the persisted review page after refresh/back/forward; it includes queue wait, real OCR and fallback structuring. A and B use the same timer boundaries, but A may overlap with remaining OCR warmup while B uses a warm reader. The longer current wait is explicitly budgeted, not described as an improvement. No meaningful regression was isolated, so no model/index optimization or package change was made.

## D. Deferred features

**OUT OF SCOPE / DEFERRED BY DESIGN:** online payments/refunds, GPS/maps/routing, real courier/logistics integration, split orders, email/SMS/notifications/reminders, password reset/email verification, diagnosis, prescribing, interaction decisioning, and automatic medicine substitution. Their absence is not classified as a defect. COD acceptance is not an online payment.

## E. Clinical and operational requirements

**EXTERNAL VALIDATION:** ten synthetic golden text cases and the final application test suite do not establish clinical accuracy, handwriting reliability, appropriate dispensing, medicine equivalence, regulatory permission, or authorization to use identifiable patient data. The strength-guard regression uncovered a golden-case coverage hole; its 10/10 score remains extraction evidence only. The source image that exercised the fix is synthetic and visibly labeled.

Real pharmacy onboarding/licence verification, a qualified clinical evaluation with representative prescriptions, privacy and regulatory review for the deployment, consent governance, retention/audit ownership, dataset governance, incident response/security operations, encrypted managed storage, production deployment and recovery validation remain separate requirements. The test pharmacist/admin were synthetic actors, not independent professional validators. Local-delivery status changes do not prove logistics service exists.

## F. Recommended future work

This is a ranked follow-up list, not a new development roadmap:

1. **EXTERNAL VALIDATION:** obtain qualified clinical and operational evaluation before any real-patient use; restrict current operation to synthetic demonstrations.
2. **P1:** preflight the actual projector and network assets, keep the eight-screen offline backup available, and use the measured OCR budget.
3. **P2:** if later evidence shows user value, address exact-label friction and reference/header coverage with failing fixtures and narrow regression tests.
4. **P2 / EXTERNAL VALIDATION:** rehearse OIDC, PostgreSQL recovery, screen-reader and real staff workflows before making claims about those modes.
5. **OUT OF SCOPE:** consider deferred commerce/logistics features only after an explicit scope decision.

## Changes and quality gates

Product code now includes source-indexed patient add/remove review, patient-entered provenance and the verified reference-strength guard. OCR model versions, package pins, medicine indexes and the released tag are unchanged. The primary OCR/order path used the guarded synthetic setup and exact-name pharmacy seed; only the separate removal check seeded an OCR-shaped false positive, and no order state was seeded or rewritten. Runtime evidence and credentials remain ignored local files.

Final gates: 220 pytest passed, golden regression 10/10, accessibility 10/10, Ruff, compilation, git diff check, and fresh Alembic head `0002_marketplace`. Two post-change real-browser full flows passed with totals of 5000 paise and stock 20 -> 18; a separate Chromium removal case passed; the 650 mg real OCR countercase passed. The focused PDF regression confirms the patient-entered verification note is present. The only test warning is the existing non-failing Starlette TestClient deprecation.

The focused presentation-readiness commit and final working tree are reported with delivery; the release tag still identifies the original baseline.
