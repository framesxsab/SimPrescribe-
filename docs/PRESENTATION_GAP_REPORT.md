# Final presentation readiness and MVP gap report

11 October 2026. Baseline: `db1ecd5b326c2b9316245574fbcb17ca4f991765`, released tag `v0.2.0-rc.1`. Work branch: `presentation-readiness-20261011`. The tag was not altered. No push, release, or public deployment is part of this work.

**Presentation judgment: DEMO READY WITH DOCUMENTED LIMITATIONS.** Two real-browser rehearsals completed patient registration through real OCR, review, confirmation, pharmacy quote, acceptance, pickup fulfillment, and history. Plan around the measured OCR delay and preflight the existing web assets; keep the local screenshot backup ready.

**MVP judgment: MVP REQUIREMENTS PARTIALLY SATISFIED.** The agreed patient-to-pharmacy transaction workflow is verified, but follow-up review reproduced an in-scope medicine-reference defect: a 650 mg extraction receives a 500 mg dataset composition and insight without a medicine-level review flag. The controlled 500 mg presentation still works; that success does not establish complete medicine-summary fidelity.

**NOT CLINICALLY VALIDATED / NOT APPROVED FOR REAL-WORLD PATIENT DEPLOYMENT.** No independent evidence changing that judgment was supplied or created.

## Evidence and method

Evidence directory: `tmp/presentation-demo-49uoev_n/evidence-final/` (ignored, local, synthetic only).

- `results.json`: both full rehearsals, actual OCR text/lines/confidence/provider, timings, stock before/after, final orders and timelines, 12 desktop/mobile reflow observations, and browser errors (none).
- `negative-results.json`: controlled failure checks, administrator approval, local-delivery order/timeline, optional-details timings, unreadable retry and staff correction evidence.
- `reference-strength-reproduction.json`: fresh Python 3.11.15 fallback reproduction using synthetic OCR text, not a real OCR/browser rehearsal; dosage 650 mg, composition Paracetamol (500mg), medicine review flag false, global human review true.
- `server.log`, `negative-server.log`, `finish-server.log`: actual localhost Uvicorn requests; no response was fabricated.
- `A-*` and `B-*` PNGs: actual rendered application states. `BACKUP.html` displays eight selected captures locally.
- `A-report.pdf`, `B-report.pdf`: successful PDF response bodies. PDF export passed HTTP/content checks; this run did not review printed PDF layout.
- `pytest.log`: final 203-test pass. `golden.json`: ten synthetic text cases, 10/10. Accessibility runner: ten states, 10/10, zero violations; actual fulfilled pharmacist pages also had zero axe violations in both real rehearsals.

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
| Patient corrections, saved draft, confirmation | COMPLETE AND VERIFIED | Changed existing name/timing against source, saved/refreshed, confirmed; original OCR medications retained separately. |
| Details, protected original, prescription history, PDF response | COMPLETE AND VERIFIED | Owner source bytes matched fixture; confirmed details and revisits passed; PDFs returned 200 and `%PDF` bodies. |
| Medicine reference loading infrastructure | COMPLETE AND VERIFIED | Current required index and optional-details HTTP 200 cold/warm; this proves loading, not reference-strength fidelity. |
| Strength-consistent composition and medicine insight | BROKEN | Fresh fallback output for `Paracetamol 650 tab od 5 days` displays Paracetamol (500mg) and a 500mg insight with medicine `requires_review=false`. Global human review remains true. |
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

The transactional workflow passed, but the follow-up strength/reference counterexample is a reproducible software defect. It is separate from external clinical validation and from deliberately deferred features; the complete MVP judgment is therefore partial.

## A. Demo blockers

**P0: None observed after the two complete rehearsals and controlled checks.** No product code fix was necessary for the controlled presentation flow. The P1 reference-strength defect remains unresolved. No native Paddle crash occurred in these runs. This does not resolve the previously reported historical native crash cause.

Conditional presentation risk: existing Tailwind/font network assets must load. A screenshot capture previously waited on a font; final evidence captured the actual rendered page without waiting for font downloads. The offline screenshot backup avoids this dependency. A fully offline live application was not established.

## B. MVP requirement gaps

Patient registration -> real OCR -> review -> confirmation -> approved pharmacy -> quote -> acceptance -> fulfillment -> history all worked. Supplemental administrator, delivery and staff-review behavior also ran. Accurate medicine-reference summaries remain incomplete: the synthetic 650 mg case displays a conflicting 500 mg dataset composition as a statement about what the medicine contains.

Expected behavior is strength-consistent reference information or an explicit unresolved-conflict state. Actual behavior preserves extracted dosage 650 mg but presents `Paracetamol (500mg)` and `Contains Paracetamol (500mg). Take once daily for 5 days.` without a medicine-specific review flag. Evidence is the saved golden output and fresh `reference-strength-reproduction.json`; name-only lookup in `inference.py` supplies the composition used by `build_insight`, and details renders it. This can mislead a reader of the summary/report. It does not block the verified 500 mg demo fixture, but it blocks an unqualified claim that the MVP's reference summaries are complete. The smallest appropriate fix is to reject or omit strength-conflicting metadata, label the conflict for review, and cover the 650/500 case with a focused regression test. Product code was not changed in this follow-up.

The PRD requires human review and exact-name inventory, not autonomous clinical interpretation or perfect OCR. For this fixture, the parser returned `Paracetamol` and a separate `500 mg` strength. The seeded inventory is `Paracetamol 500`; a legitimate patient review normalized the name before matching. Without that correction, exact inventory availability can be missed. This is an actual known matching limit, not a claim of automatic medicine equivalence.

## C. Known technical limitations and incomplete verification

Every item here includes expected/actual behavior, evidence, impact, presentation effect, and the smallest appropriate response. These are not all software defects.

| Capability/status | Expected and actual behavior | Evidence | User impact / demo blocker | Smallest appropriate response |
| --- | --- | --- | --- | --- |
| P1: OCR latency, COMPLETE AND VERIFIED with a measured limit | A review should complete within the planned segment. Observed 43.262/49.388 seconds including refresh/back/forward; tens of seconds remain necessary. | `results.json` A/B timings. | Audience wait; not a blocker within the revised segment. | Warm before presenting, budget about a minute, use backup if the allotted segment expires. No model/version change justified. |
| P1: Strength-consistent medicine references, BROKEN | Expected matching strength or explicit unresolved metadata. Actual 650 mg dosage is paired with 500 mg composition/insight and no medicine-level flag; global review remains required. | Fresh synthetic parser reproduction and saved golden output. | Conflicting medicine information; not a blocker for the verified 500 mg fixture. | Omit/reject conflicting metadata, add a review reason and a focused strength-mismatch test before claiming complete reference fidelity. |
| P1: Live UI has a known network dependency; offline live styling is unverified | Current pages request Tailwind CDN/Google fonts. Online captures worked; offline live styling was not tested or established. The separate offline screenshot fallback was verified. | Templates; earlier font-wait failure; final real screenshots and backup check. | Network loss can affect layout. Conditional blocker if presenting without usable assets. | Pre-open/check pages and keep local backup; vendor existing assets only if offline live operation becomes a requirement. |
| P2: Broad header extraction, PARTIALLY IMPLEMENTED capability outside essential marketplace identity | Patient/doctor/date fields exist; this printed fixture's header metadata remained `N/A` while medicine extraction succeeded. | Actual OCR snapshots in `A-ocr-history.json`/`B-ocr-history.json`. | Informational headers can be missing. Account ownership still uses authenticated identity. Not a demo blocker. | State the limitation; do not infer identity from OCR. Extend parsing only with a representative failing fixture if required. |
| P2: Arbitrary prescription-row repair, limited capability | Existing extracted fields can be corrected; adding/removing medicine rows is not supported by patient draft/confirmation count checks. | `web.py` save/confirmation validation. Code limit; no omitted row occurred in this fixture. | A missed/spurious row needs a clearer upload or professional assistance; no arbitrary full-list editor. Not a blocker for verified fixture. | Keep the review scope explicit; add list editing only if agreed and safely tested. Do not invent omitted medicines. |
| P2: Exact inventory naming, COMPLETE AND VERIFIED with a limit | Matching uses exact normalized medicine names, not name-plus-strength equivalence. The name required human normalization from Paracetamol to Paracetamol 500. | Original OCR vs patient-edited order snapshot; `marketplace.py`. | Availability may be missed with different labels. Not a blocker after honest source review. | Maintain exact supported inventory names and show the correction explicitly. Do not introduce automatic substitutions. |
| P2: Optional reference coverage, limited dataset-dependent capability | Valid optional index/details calls work, but no substitute/use/side-effect hits were shown for the edited name Paracetamol 500. Composition came from required data. | Confirmed details HTML, negative-case reference text, optional-index tests. | No reference candidate is better than inventing one. Not a core demo blocker. | Label references optional; do not claim this medicine's optional fields were demonstrated. Expand alias coverage only with an evidence-backed case. |
| P2: Repeat ordering, COMPLETE AND VERIFIED with a limit | Duplicate requests reuse one prescription/pharmacy order even after fulfillment; a changed mode conflicts. | `create_order` source and live completed-order duplicate response 200. | A repeat/reordered transaction needs a new prescription or isolated demo reset. Not a blocker. | Use supported reset/new-upload flow; consider reorder semantics only if requested. |
| P2: OIDC reviewer login and production PostgreSQL operation, IMPLEMENTED BUT UNVERIFIED live in this run | Code/tests exist. Fresh browser work used local native users/admin and SQLite; no external OIDC provider or production restore drill ran. | Configuration/security source, current test suite, rehearsal environment. | Cannot claim a production staff identity/deployment demonstration. Not a local presentation blocker. | Test those services separately if they are to be presented or deployed. |
| EXTERNAL VALIDATION: Actual projector, screen reader and independent usability | Desktop 1366px/mobile 390px and axe were checked; physical faculty projector and a real screen reader were not. | Screenshot/reflow/axe evidence. | Hardware/usability evidence remains missing. Not a demonstrated software failure. | One on-site check at the intended zoom/resolution before presenting. |

## Performance

All values below are current measurements, not reused release benchmarks.

| Operation | Rehearsal A | Rehearsal B |
| --- | --- | --- |
| Upload to review, including processing navigation checks | 43.262 s | 49.388 s |
| Warm details page navigation | 168 ms | 233 ms |
| Pharmacy discovery to visible result | 105 ms | 158 ms |
| Quote request to requested order page | 312 ms | 316 ms |
| Quote submit to quoted page | 199 ms | 286 ms |
| Acceptance to accepted page | 229 ms | 302 ms |
| Order history page load | 119 ms | 147 ms |
| PDF response | 123 ms | 653 ms |
| Automated full rehearsal, excluding initial server startup | 66.986 s | 67.110 s |

First liveness: 5.073 s after process launch. OCR ready: 17.507 s after launch (about 12.434 s after first liveness). During initialization liveness samples were 2-364 ms with no recorded poll failure. Supplemental fresh-process optional-details HTML responses were 579 ms cold / 9 ms warm; these HTTP response timings do not include browser asset loading.

Historical 17.3-second upload-to-review and 1.06-second cold/217-ms warm details remain reference observations, not thresholds. Current OCR timing uses a newly generated 1200x800 fixture and includes refresh/back/forward checks, so it is not a controlled same-fixture performance comparison. The longer wait is explicitly budgeted rather than described as improved. No cause has been isolated as a product regression, and no broad OCR/index optimization or package change was undertaken.

## D. Deferred features

**OUT OF SCOPE / DEFERRED BY DESIGN:** online payments/refunds, GPS/maps/routing, real courier/logistics integration, split orders, email/SMS/notifications/reminders, password reset/email verification, diagnosis, prescribing, interaction decisioning, and automatic medicine substitution. Their absence is not classified as a defect. COD acceptance is not an online payment.

## E. Clinical and operational requirements

**EXTERNAL VALIDATION:** ten synthetic golden text cases and 203 application tests do not establish clinical accuracy, handwriting reliability, appropriate dispensing, medicine equivalence, regulatory permission, or authorization to use identifiable patient data. The clean 650 mg golden case checks extracted fields but does not expect composition fidelity, so it passes despite the observed 500 mg contradiction. This concrete software defect must not be dismissed as only an external-validation gap.

Real pharmacy onboarding/licence verification, a qualified clinical evaluation with representative prescriptions, privacy and regulatory review for the deployment, consent governance, retention/audit ownership, dataset governance, incident response/security operations, encrypted managed storage, production deployment and recovery validation remain separate requirements. The test pharmacist/admin were synthetic actors, not independent professional validators. Local-delivery status changes do not prove logistics service exists.

## F. Recommended future work

This is a ranked follow-up list, not a new development roadmap:

1. **EXTERNAL VALIDATION:** obtain qualified clinical and operational evaluation before any real-patient use; restrict current operation to synthetic demonstrations.
2. **P1:** preflight the actual projector and network assets, keep the eight-screen offline backup available, and use the measured OCR budget.
3. **P1:** correct the reproduced strength/reference contradiction before claiming complete medicine-reference fidelity; use the existing 650 mg counterexample and a narrow regression test. Keep this week's demonstrated fixture and limitation statement explicit.
4. **P2:** if representative user evidence requires it, address missed/spurious medicine rows, exact-label friction, and reference/header coverage with failing fixtures and narrow regression tests.
5. **P2 / EXTERNAL VALIDATION:** rehearse OIDC, PostgreSQL recovery, screen-reader and real staff workflows before making claims about those modes.
6. **OUT OF SCOPE:** consider deferred commerce/logistics features only after an explicit scope decision.

## Changes and quality gates

Product code, OCR model selection, dependency pins, indexes and released tag remain unchanged. The necessary presentation change is a guarded synthetic setup/serve/reset utility plus a reset-scope regression test and documentation. The old seed script is reused for the approved pharmacy and prices. It does not create fake OCR analyses or order states.

Recorded preparation gates: **203 pytest passed**, **golden 10/10**, **accessibility 10/10**, **Ruff passed**, **Python compilation passed**, **fresh Alembic head `0002_marketplace`**, **two real-browser pickup flows passed**, **supplemental delivery/failures/staff review passed**, and desktop/mobile checks passed. These gates were not broadly rerun for the documentation-only follow-up and do not cover the reproduced reference-strength defect. There is one non-failing Starlette TestClient deprecation warning. Reset-scope and active-processing guards have focused regression tests. The offline backup's eight image files and navigation were verified in Chromium. Screenshots, databases, passwords, source fixtures, OCR caches and logs remain only in ignored runtime directories.

Commit identification is available with `git log -1 --oneline` on the presentation branch and is reported with delivery; the release tag still identifies the original baseline.
