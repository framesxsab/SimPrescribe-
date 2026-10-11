# Delivery Phases

## Completed foundation

OCR, structured medication summaries, uncertainty labels, alternatives as reference candidates, professional review, PDF reports, authentication controls, audit events, and prescription history.

## Marketplace MVP

1. Native patient/pharmacy accounts and admin pharmacy approval.
2. Protected source retention plus versioned patient confirmation.
3. Pharmacy profiles, PIN matching, and exact-name inventory.
4. Quote, acceptance, stock recheck, COD pickup/delivery, and timelines.
5. Automated tests, browser smoke evidence, privacy/threat documentation, and migration verification. Live browser OCR now completes from the ignored writable runtime cache; structured results remain explicitly review-required.

## Deferred

Payments, refunds, logistics, maps, split fulfillment, external notifications, password reset/email verification, and any clinical decision functionality.

## Final presentation preparation — 11 October 2026

Two fresh-session browser rehearsals passed real OCR through pickup fulfillment/history; the second reset synthetic rows while the app remained warm. Approval, delivery states, stock rechecks, unauthorized sources, unreadable retries and staff correction were also checked. Current gates: 203 pytest, golden 10/10, accessibility 10/10, Ruff, compilation and fresh Alembic. A guarded repeatable setup, [runbook](docs/DEMO_RUNBOOK.md), [gap report](docs/PRESENTATION_GAP_REPORT.md) and ignored screenshot backup are prepared. OCR took 43.262/49.388 seconds; live UI web assets and external validation remain limitations. The existing RC tag is unchanged; no public deployment occurred.

Presentation follow-up: the transaction workflow remains verified, but a fresh synthetic parser reproduction exposed 650 mg dosage paired with a 500 mg dataset composition/insight without a medicine-level flag. This is a documented P1 reference-fidelity gap, not a blocker for the verified 500 mg presentation fixture. The MVP judgment is now partially satisfied; product code and the release tag were not changed.

## Prescription core stabilization checkpoint

Persisted processing states, private source and OCR checkpoints, owner-scoped retry, patient review and saved edits, atomic confirmation, and the confirmation-gated pharmacy handoff are implemented. The patient upload hands off to a dedicated page that shows saved progress; refresh, retry, back/forward navigation, and confirmation were checked in the browser. The OCR cache is rooted to the project runtime directory, and the clean-browser OCR pass reached review. The development checkpoint passed automated tests, the synthetic golden gate, axe scans, keyboard checks, and mobile reflow checks. This does not establish clinical validation or production readiness; operational security and prospective clinical validation remain required before production use.
