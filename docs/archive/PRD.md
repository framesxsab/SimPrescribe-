# SimpliScribe Product Requirements

## Product promise

Convert difficult-to-read prescriptions into structured medicine requirements and connect patients with approved local pharmacies for understanding, availability, pharmacist verification, and ordering.

The platform helps patients understand and fulfil an existing prescription; it does not perform medical diagnosis.

## Users and outcomes

- Patients register, upload, review, and retain short-lived prescription history; find pharmacies by PIN; request and accept COD pickup/delivery quotes; and track orders.
- Pharmacies register for approval, maintain exact-name inventory, verify the original prescription, quote every line, and update fulfillment.
- Administrators approve pharmacies. Reviewers retain the existing professional prescription-review workflow.

## Safety boundaries

- OCR and patient edits never become clinical authority. Pharmacists compare all requested lines with the source document.
- Generic/equivalent entries are clearly labeled information and cannot be ordered as automatic substitutes.
- No diagnosis, prescribing, online payments, split orders, GPS claims, reminders, interactions, logistics, email, or SMS.

## Presentation verification

The 11 October 2026 local synthetic rehearsal verified the agreed patient-to-pharmacy software workflow twice with real OCR, plus approval, stock conflicts, delivery states and staff correction. See [presentation evidence and limits](docs/PRESENTATION_GAP_REPORT.md) and the [demo runbook](docs/DEMO_RUNBOOK.md). Clinical and real-world operational validation remain separate.

The strength guard passed fallback, details/PDF, patient/staff edit and real-browser OCR countercase checks. One MVP review gap remains: a patient cannot add a missed OCR row or remove a spurious row, although the review page invites corrections for missing content. The product remains **DEMO READY WITH DOCUMENTED LIMITATIONS**; the MVP is **PARTIALLY SATISFIED** until patient row-count correction is supported and verified.
