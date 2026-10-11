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

Two fresh-session browser rehearsals passed real OCR through pickup fulfillment/history; the second reset synthetic rows while the app remained warm. A third real OCR countercase passed with review warning and reference suppression. Approval, delivery, stock rechecks, authorization, unreadable retries, staff correction and reference-strength report coverage were also checked. Current gates: 218 pytest, golden 10/10, accessibility 10/10, Ruff, compilation and fresh Alembic. OCR took 49.393/40.541 seconds. Patient list add/remove remains a documented MVP gap. The latest runbook/evidence paths are recorded below; the released tag and no-deployment boundary remain intact.

Presentation follow-up: conflicting strength metadata is suppressed and flagged by a shared reference guard at extraction, edit, details and PDF. Rehearsal C used real OCR on a synthetic 650 mg source and showed the warning through confirmation/details. Rehearsals A/B completed pickup/history with stock 20 to 18. Gates after the fix: 218 pytest, golden 10/10, accessibility 10/10, Ruff, compilation and fresh Alembic. Patient review still cannot add/remove medicine rows; this remains an MVP gap.

## Prescription core stabilization checkpoint

Persisted processing states, private source and OCR checkpoints, owner-scoped retry, patient review and saved edits, atomic confirmation, and the confirmation-gated pharmacy handoff are implemented. The patient upload hands off to a dedicated page that shows saved progress; refresh, retry, back/forward navigation, and confirmation were checked in the browser. The OCR cache is rooted to the project runtime directory, and the clean-browser OCR pass reached review. The development checkpoint passed automated tests, the synthetic golden gate, axe scans, keyboard checks, and mobile reflow checks. This does not establish clinical validation or production readiness; operational security and prospective clinical validation remain required before production use.
