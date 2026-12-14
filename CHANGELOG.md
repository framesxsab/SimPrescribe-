# Changelog

This changelog records user-visible release changes. Dates use ISO 8601.

## [Unreleased]

### Removed

- Removed the pharmacy marketplace MVP, patient/pharmacy registration, orders/inventory, OIDC, and multi-role RBAC; retained single bootstrap admin login and owner-scoped `/api/audit` (+ CSV export).
- Removed the semantic vector cache / similarity retrieval (`retrieval.py`, `scripts/build_embeddings.py`, `vector_cache` table), off-box web/model alternatives (`alternatives.py`, `ddgs`), `huggingface` inference provider, custom `local_model_server.py`, legacy `/api/analyze` route, and Parquet benchmark loader.
- Removed runtime `ensure_schema()` bootstrap and squashed Alembic migrations into `0001_initial`.

### Changed

- Merged `optional_reference_index.py` into `simpliscribe/lexicon_index.py` (`data/medicine_lexicon.sqlite`) and moved source CSVs under `data/`.
- Isolated PostgreSQL recovery runbook tests behind `@pytest.mark.ops` so default `pytest` runs without Postgres CLI binaries.

## [0.2.0-rc.1] - 2026-09-28

### Added

- Persisted prescription processing and retry, patient review versions, confirmation, and a PIN-based pharmacy marketplace.
- Fingerprinted SQLite indexes for required medicine matching and optional reference enrichment.
- Patient-facing processing, review, details, pharmacy, and order workflows with accessibility checks.
- Windows and WSL/Linux setup guidance, strict production migration steps, and PostgreSQL backup/restore verification.

### Changed

- OCR reader initialization runs as background warmup; readiness reports initializing and ready without blocking liveness.
- Optional reference detail lookups use targeted SQLite access instead of loading the full CSV in a request.
- Docker and CI fetch Git LFS datasets and build required indexes from them.

### Fixed

- Pharmacy/order transitions validate state and stock transactionally to protect against competing requests.
- Production startup now requires an explicitly migrated database; demo schema bootstrap remains for local development and tests.
- Windows runtime setup pins the validated Python 3.11 OCR stack and keeps its venv separate from WSL/Linux.

### Security

- Added private GitHub vulnerability reporting and clarified that prescription/OCR results require human review.
- Tightened production secret requirements and documented source-data licensing separately from the MIT code license.
