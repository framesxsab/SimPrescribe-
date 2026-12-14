# SimpliScribe

![Quality workflow](https://github.com/framesxsab/SimPrescribe-/actions/workflows/quality.yml/badge.svg)

**Pre-release:** `0.2.0-rc.1`; this is not a stable or clinically validated release.

> **Safety Notice:** SimpliScribe is a **human-in-the-loop prescription review aid**, not a diagnostic, prescribing, dispensing, or autonomous clinical decision system. Every extracted medicine name, strength, frequency, duration, and dataset reference must be verified against the original prescription by a qualified human reviewer.

## Architecture Summary

SimpliScribe processes prescription images and PDFs locally using a staged pipeline:

1. **Upload & Storage (`POST /api/analyses/start`)**: Validates file headers, page/pixel bounds, and consent; stores the protected source copy in `PRESCRIPTION_STORAGE_DIR` and creates an `uploaded` record.
2. **Async OCR & Structuring (`POST /api/analyses/{id}/process` & `/retry`)**: Transitions `uploaded` → `processing` → `review_required` (or `processing_failed` with checkpointed OCR text so failed structuring can be retried without re-uploading).
   - **OCR**: Local CPU/GPU `PaddleOCR` (`simpliscribe/ocr.py`), warmed in the background on app startup.
   - **Structuring**: `INFERENCE_PROVIDER=fallback` (local rule-based parser + fuzzy/exact dataset matching) or `INFERENCE_PROVIDER=endpoint` (external OpenAI/JSON HTTP `MODEL_API_URL`), both normalizing output via `simpliscribe/inference.py` and `simpliscribe/schemas.py`.
   - **Lexicon**: Single fingerprinted SQLite database (`data/medicine_lexicon.sqlite`) built from `data/A_Z_medicines_dataset_of_India.csv` and `data/medicine_database.csv`. Core alias lookups run fast in-pipeline; optional reference fields (substitutes, uses, side effects) are queried lazily on demand after confirmation.
3. **Human Review & Export**: Reviewers inspect and correct medications in `/details/{id}` (`PATCH /api/analyses/{id}/review` transitions `review_required` → `confirmed`), export PDF reports (`GET /api/report/{id}`), and export owner-scoped audit logs (`GET /api/audit`, `GET /api/audit/export?format=csv`).

### Key Modules

- `app.py` / `simpliscribe/main.py`: FastAPI entrypoint, security headers/session middleware, routes, and `/api/live`, `/api/health`, `/api/metrics`.
- `simpliscribe/web.py`: Upload validation, staged processing, human review, protected source download, and PDF/CSV export handlers.
- `simpliscribe/ocr.py`: Bounded PDF/image validation and local `PaddleOCR` extraction.
- `simpliscribe/inference.py` & `simpliscribe/lexicon_index.py`: Heuristic/endpoint medication structuring, strength-conflict checks, and unified SQLite lexicon builder/lookup.
- `simpliscribe/storage.py` & `alembic/`: SQLAlchemy Core tables (`analyses`, `audit_events`, `prescription_files`) managed exclusively via Alembic migrations.
- `simpliscribe/security.py`: Signed session auth (single bootstrap `ADMIN_EMAIL` / `ADMIN_PASSWORD` when `AUTH_REQUIRED=true` or `APP_ENV=production`) and CSRF protection.

## Local Setup (Python 3.11–3.13)

Ensure Git LFS datasets are pulled (`git lfs pull`), then:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env

# 1. Build the unified medicine lexicon SQLite index
python -m simpliscribe.build_lexicon_index

# 2. Apply database migrations (required before starting the app)
alembic upgrade head

# 3. Start the server
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

## Testing & Quality Gates

```bash
# Lint
ruff check app.py simpliscribe tests scripts

# Default unit & integration suite (excludes ops/Postgres-binary tests)
pytest -q

# Ops / PostgreSQL recovery runbook tests
pytest -q -m ops

# Synthetic golden regression gate
INFERENCE_PROVIDER=fallback python -m simpliscribe.benchmark --cases data/golden_cases.v1.json --min-f1 0.85 --max-hallucination-rate 0.10
```

## Documentation

- [Consent and Retention](docs/CONSENT_AND_RETENTION.md)
- [Dataset Provenance and Licensing](docs/DATASET_PROVENANCE.md)
- [Production Recovery Verification](docs/PRODUCTION_RECOVERY.md)
- [Threat Model](docs/simpliscribe-threat-model.md)
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
