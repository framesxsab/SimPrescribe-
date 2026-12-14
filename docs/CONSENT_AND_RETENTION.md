# Consent and retention (operations)

SimpliScribe is a prescription **review aid**. It must not be operated as a diagnosis, prescribing, reminder, or drug-interaction decision system.

This note is for operators. It is not a privacy policy, DPIA, or legal advice.

## Consent (application)

- Upload processing requires an explicit checkbox: “I consent to processing this prescription for OCR and medication review.” (`consent` form field; `web.start_analysis` rejects missing consent with HTTP 400).
- The UI states that results require confirmation against the original document.
- The temporary upload copy is deleted after saving a generated-name copy in private, non-static prescription storage (`PRESCRIPTION_STORAGE_DIR`) for source verification during review.
- Do not enable identifiable patient uploads until a documented lawful basis (or equivalent) exists for the deployment’s jurisdiction.

## What the product stores

- Structured analysis JSON (OCR text, extracted fields, pipeline metadata, review versions) in PostgreSQL/SQLite `analyses.payload`
- Protected prescription files with SHA-256 hashes and expiry metadata in `prescription_files`
- Owner-scoped audit events (`login_succeeded`, `analysis_created`, `analysis_reviewed`, `report_downloaded`, `prescription_source_viewed`) without raw images
- Session cookies (signed, HTTP-only in production)

It does not implement consultation/diagnosis records, clinical decisioning, or automatic substitution.

## Retention

- `RETENTION_DAYS` (default 30, minimum 1) sets `analyses.expires_at` at insert time (`storage._insert_record`) and `prescription_files.expires_at` at upload time.
- `purge_expired()` and `purge_expired_prescription_files()` delete expired rows; they run on startup (`lifespan`) and when history is loaded.
- Reducing `RETENTION_DAYS` does not rewrite existing rows. Expired rows are removed on the next purge.
- Audit events are not expired by this setting; treat them as operator-controlled records and purge them in the approved operations process if required.
- Backups follow the same sensitivity as the live database. Recovery drills must use a disposable restore database (see `PRODUCTION_RECOVERY.md`).

## Access model

- Production (`APP_ENV=production`) or `AUTH_REQUIRED=true` enforces signed session authentication via the configured `ADMIN_EMAIL` and `ADMIN_PASSWORD`.
- `owner_id` isolates analyses per signed-in identity (`local` when unauthenticated in development mode). Unauthenticated local mode is strictly for single-user development.

## Operator checklist before identifiable data

1. Named retention owner and deletion process
2. Consent / lawful-basis text approved for the deployment
3. Incident process and backup/restore drill recorded
4. Threat model reviewed (`simpliscribe-threat-model.md`)
5. Dataset licensing confirmed (`DATASET_PROVENANCE.md`)
