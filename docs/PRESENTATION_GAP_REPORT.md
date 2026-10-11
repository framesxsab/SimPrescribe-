# Final presentation readiness and MVP gap report

11 October 2026. Baseline: `db1ecd5b326c2b9316245574fbcb17ca4f991765`, released tag `v0.2.0-rc.1`. Work branch: `presentation-readiness-20261011`. The tag was not altered. No push, release, or public deployment is part of this work.

**Presentation judgment: DEMO READY WITH DOCUMENTED LIMITATIONS.** Two real-browser rehearsals completed patient registration through real OCR, review, confirmation, pharmacy quote, acceptance, pickup fulfillment, and history. Plan around the measured OCR delay and preflight the existing web assets; keep the local screenshot backup ready.

**MVP judgment: MVP REQUIREMENTS PARTIALLY SATISFIED.** The patient-to-pharmacy transaction flow is verified and the reproduced strength-reference conflict now fails closed, including in the PDF report. A separate review limit remains: patients can edit extracted rows but cannot add a medicine OCR omitted or remove a spurious line, although the screen tells patients to fix missing content. The single-line presentation fixture did not exercise that limitation.

**NOT CLINICALLY VALIDATED / NOT APPROVED FOR REAL-WORLD PATIENT DEPLOYMENT.** No independent evidence changing that judgment was supplied or created.

## Evidence and method

Current evidence directory: `tmp/presentation-demo-ougzjtss/evidence-fresh/` (ignored, local, synthetic only).

- `results.json`: both full rehearsals, actual OCR text/lines/confidence/provider, timings, stock before/after, final orders and timelines, 12 desktop/mobile reflow observations, and browser errors (none).
- `negative-results.json`: controlled failure checks, administrator approval, local-delivery order/timeline, optional-details timings, unreadable retry and staff correction evidence.
- `C-650-records.json` and `C-*`: real OCR countercase with 650 mg dosage, a visible review warning, removed conflicting composition/alternatives, and the same protection after confirmation/details. Its source image is explicitly synthetic.
- `server.log`, `negative-server.log`, `finish-server.log`: actual localhost Uvicorn requests; no response was fabricated.
- `A-*` and `B-*` PNGs: actual rendered application states. `BACKUP.html` displays eight selected captures locally.
- `A-report.pdf`, `B-report.pdf`: successful PDF response bodies. PDF export passed HTTP/content checks; this run did not review printed PDF layout.
- `pytest.log`: 218 tests passed. `golden-final.json`: ten synthetic text cases, 10/10. Accessibility suite: ten states, 10/10, zero violations; actual fulfilled pharmacist pages also had zero axe violations in A/B.

The browser automation used real Chromium with separate patient/pharmacist cookie contexts against `simpliscribe.main:app`, `APP_ENV=development`, authentication enabled, real cached CPU PaddleOCR, fallback structuring, and external alternatives disabled. The accessibility suite uses its existing seeded accessibility app; it is a separate accessibility gate, not evidence of real OCR. The primary OCR/order flow used no test app, OCR stub, seeded analysis, or direct order-state mutation.

Rehearsal A used a fresh migrated database and clean sessions. Rehearsal B reset only the marked synthetic database while the application and OCR reader remained warm, then repeated the workflow with fresh sessions. Both saved one analysis for the valid patient upload, survived processing refresh/back/forward, preserved a saved edit across refresh, and revisited a confirmed prescription from history.

Initial automation attempts encountered response-capture/navigation assumptions, a confirmation-conflict status expectation, and a screenshot wait on external fonts. These were harness failures, not evidence that the product failed. Their local evidence remains outside the final evidence directory. Later supplemental harness assumptions about completed-order reuse and the history response shape were corrected against the source; completed-order deduplication was retained. No product behavior was weakened to make a test pass.

## Requirements matrix

Classifications apply to the evidence actually gathered in this run. A test of a synthetic actor does not validate a real professional or business.

| Requirement | Classification | Actual evidence/result |
| --- | --- | --- |
| Patient registration, invalid fields and bad login | COMPLETE AND VERIFIED | Browser registration 201, invalid registration 400, visible invalid-login message; login, refresh, logout and re-login passed A/B. |
| Authenticated upload and explicit consent | COMPLETE AND VERIFIED | Button disabled without consent, missing-consent API 400, real fixture upload 201 in A/B. |
| Real OCR initialization and liveness | COMPLETE AND VERIFIED | Cached PaddleOCR reached ready; liveness stayed responsive during initializing. Actual OCR text/lines and confidence were saved. |
| Processing progress, refresh/back/forward, no duplicate analysis | COMPLETE AND VERIFIED | Persisted processing/review states; A/B each retained one analysis for one valid upload. |
| Patient corrections, saved draft, confirmation | COMPLETE AND VERIFIED for existing rows | Changed existing name/timing against source, saved/refreshed, confirmed; original OCR medications retained separately. |
| Details, protected original, prescription history, PDF response | COMPLETE AND VERIFIED | Owner source bytes matched fixture; confirmed details and revisits passed; PDFs returned 200 and `%PDF` bodies. |
| Medicine reference loading infrastructure | COMPLETE AND VERIFIED | Current required index and optional-details HTTP 200 cold/warm; this proves loading, not reference-strength fidelity. |
| Strength-conflicting dataset information | COMPLETE AND VERIFIED within tested scope | Real OCR countercase preserves 650 mg, omits the mismatched composition/insight and alternatives, and flags review through confirmation/details/PDF. Compound and concentration cases are regression-tested fail-closed. |
| Patient correction of medicine count | PARTIALLY IMPLEMENTED | Patient and staff can edit fields on existing rows; add/remove controls are absent, and draft/confirmation require the submitted row count to equal the extracted row count. |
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

The transaction and reference-strength conflict flows passed after the guard. The patient review workflow still cannot reconcile the medicine-row count with the original, leaving a patient-facing gap in the agreed review outcome. This is why MVP requirements remain partially satisfied; it is separate from OCR clinical accuracy and intentionally deferred features.

## A. Demo blockers

**P0: None observed after the two complete rehearsals and controlled checks.** The strength guard is verified. The fixed-row-count review limitation does not block the verified fixture or this week’s controlled demo. No native Paddle crash occurred; this does not resolve the previously reported historical crash cause.

Conditional presentation risk: existing Tailwind/font network assets must load. A screenshot capture previously waited on a font; final evidence captured the actual rendered page without waiting for font downloads. The offline screenshot backup avoids this dependency. A fully offline live application was not established.

## B. MVP requirement gaps

Patient registration -> real OCR -> review -> confirmation -> approved pharmacy -> quote -> acceptance -> fulfillment -> history all worked. Supplemental administrator, delivery and staff-review behavior also ran. The 650 mg countercase now returns an explicit review flag and suppresses conflicting reference metadata. An independently assessed clinical reference dataset has not been established.

Expected behavior is strength-consistent reference information or an explicit conflict warning. The fix preserves OCR dosage, removes contradictory composition/class/substitute metadata and insight, flags review, and prevents details, PDF, alternatives or edited records from restoring it. A real synthetic 650 mg OCR case passed through confirmation/details, and unit cases cover equivalent mass units plus ambiguous compounds/concentrations. It is no longer an open strength-conflict defect.

The PRD and patient review copy invite correction of missing content. For now, patient and staff editors only modify the existing extracted rows; the JSON handlers reject a different number of rows. Patients cannot add a dropped medicine or remove a spurious one. On a source that needs this, users must upload a clearer copy or seek professional help. This is a genuine MVP gap, even though the controlled one-line demonstration works.

## C. Known technical limitations and incomplete verification

Every item here includes expected/actual behavior, evidence, impact, presentation effect, and the smallest appropriate response. These are not all software defects.

| Capability/status | Expected and actual behavior | Evidence | User impact / demo blocker | Smallest appropriate response |
| --- | --- | --- | --- | --- |
| P1: OCR latency, COMPLETE AND VERIFIED with a measured limit | A review should complete within the planned segment. Observed 49.393/40.541 seconds including refresh/back/forward; tens of seconds remain necessary. | `results.json` A/B timings. | Audience wait; not a blocker within the revised segment. | Warm before presenting, budget about a minute, use backup if the allotted segment expires. No model/version change justified. |
| P1: Patient cannot fix the medicine row count, PARTIALLY IMPLEMENTED | The UI says to fix missing content, but only edits existing rows; server draft/confirmation require the same row count. | `patient_review.html`, `web.py` handlers, and the captured review UI. | A missed or spurious OCR line cannot be repaired in place. It did not occur in the clear demo fixture. | Add/removal controls and permit 1–50 reviewed rows in both draft and confirmation; preserve original extraction, audit versions and ownership checks, with focused regressions. |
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
| Upload to review, including processing navigation checks | 49.393 s | 40.541 s |
| Warm details page navigation | 286 ms | 222 ms |
| Pharmacy discovery to visible result | 128 ms | 101 ms |
| Quote request to requested order page | 419 ms | 334 ms |
| Quote submit to quoted page | 290 ms | 372 ms |
| Acceptance to accepted page | 283 ms | 282 ms |
| Order history page load | 175 ms | 143 ms |
| PDF response | 150 ms | 77 ms |
| Automated full rehearsal, excluding initial server startup | 79.006 s | 58.377 s |

First liveness: 3.621 s after process launch. OCR ready: 16.484 s after launch. During initialization, recorded liveness polls ranged from 2 to 320 ms. A separate cold details response measured 579 ms, warm 9 ms; those HTTP timings exclude browser assets.

Historical 17.3-second upload-to-review and 1.06-second cold/217-ms warm details remain reference observations, not thresholds. Current OCR timing uses a newly generated 1200x800 fixture and includes refresh/back/forward checks, so it is not a controlled same-fixture performance comparison. The longer wait is explicitly budgeted rather than described as improved. No cause has been isolated as a product regression, and no broad OCR/index optimization or package change was undertaken.

## D. Deferred features

**OUT OF SCOPE / DEFERRED BY DESIGN:** online payments/refunds, GPS/maps/routing, real courier/logistics integration, split orders, email/SMS/notifications/reminders, password reset/email verification, diagnosis, prescribing, interaction decisioning, and automatic medicine substitution. Their absence is not classified as a defect. COD acceptance is not an online payment.

## E. Clinical and operational requirements

**EXTERNAL VALIDATION:** ten synthetic golden text cases and the final application test suite do not establish clinical accuracy, handwriting reliability, appropriate dispensing, medicine equivalence, regulatory permission, or authorization to use identifiable patient data. The strength-guard regression uncovered a golden-case coverage hole; its 10/10 score remains extraction evidence only. The source image that exercised the fix is synthetic and visibly labeled.

Real pharmacy onboarding/licence verification, a qualified clinical evaluation with representative prescriptions, privacy and regulatory review for the deployment, consent governance, retention/audit ownership, dataset governance, incident response/security operations, encrypted managed storage, production deployment and recovery validation remain separate requirements. The test pharmacist/admin were synthetic actors, not independent professional validators. Local-delivery status changes do not prove logistics service exists.

## F. Recommended future work

This is a ranked follow-up list, not a new development roadmap:

1. **EXTERNAL VALIDATION:** obtain qualified clinical and operational evaluation before any real-patient use; restrict current operation to synthetic demonstrations.
2. **P1:** finish patient add/remove-row review so missing/spurious OCR lines can be corrected without discarding the separate original extraction.
3. **P1:** preflight the actual projector and network assets, keep the eight-screen offline backup available, and use the measured OCR budget.
4. **P2:** if representative user evidence requires it, address exact-label friction and reference/header coverage with failing fixtures and narrow regression tests.
5. **P2 / EXTERNAL VALIDATION:** rehearse OIDC, PostgreSQL recovery, screen-reader and real staff workflows before making claims about those modes.
6. **OUT OF SCOPE:** consider deferred commerce/logistics features only after an explicit scope decision.

## Changes and quality gates

Product code now includes the verified reference-strength guard. OCR model selection, dependency pins, indexes and the released tag remain unchanged. The presentation setup reuses the guarded synthetic setup/serve/reset utility. The old seed script is reused for the approved pharmacy and prices; no OCR or order result is seeded or rewritten for the demonstration.

Final gates: 218 pytest, golden 10/10, accessibility 10/10, Ruff and compilation passed, fresh Alembic head `0002_marketplace`. A report-PDF regression now verifies mismatched manufacturer/substitute claims are omitted and the strength-warning text is present. Two fresh real-browser pickup runs and a third real-OCR reference-conflict review/details run passed. The single non-failing Starlette TestClient deprecation warning remains. The patient row-count limitation is documented and not repaired in this turn. Screenshots, databases, passwords, source fixtures, OCR caches and logs remain only in ignored runtime directories.

Commit identification is available with `git log -1 --oneline` on the presentation branch and is reported with delivery; the release tag still identifies the original baseline.
