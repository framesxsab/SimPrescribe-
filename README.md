# SimpliScribe

![Quality workflow](https://github.com/framesxsab/SimPrescribe-/actions/workflows/quality.yml/badge.svg)

**Pre-release:** `0.2.0-rc.1`; this is not a stable or clinically validated release.

> **Safety Notice:** SimpliScribe is a **human-in-the-loop prescription review aid**, not a diagnostic, prescribing, dispensing, or autonomous clinical decision system. Every extracted medicine name, strength, frequency, duration, and dataset reference must be verified against the original prescription by a qualified human reviewer.

## Architecture Summary

SimpliScribe processes prescription images and PDFs locally using a staged pipeline:

1. **Upload & Storage (`POST /api/analyses/start`)**: Validates file headers, page/pixel bounds, and consent; stores the protected source copy in `PRESCRIPTION_STORAGE_DIR` and creates an `uploaded` record.
2. **Async OCR & Structuring (`POST /api/analyses/{id}/process` & `/retry`)**: Transitions `uploaded` → `processing` → `review_required` (or `processing_failed` with checkpointed OCR text so failed structuring can be retried without re-uploading).
   - **Pre-OCR Quality Gate & Preprocessing (`simpliscribe/image_preprocess.py`)**: Fast-rejects blank, washed-out, or severely blurred uploads in `< 100 ms` (`422 UNUSABLE_PRESCRIPTION`), applies gated shadow flattening/CLAHE when uneven lighting is detected, and deskews with bounded canvas dimensions and exact inverse-affine polygon mapping.
   - **OCR**: Local CPU/GPU `PaddleOCR` (`simpliscribe/ocr.py`), warmed in the background on app startup.
   - **Structuring & Grounding**: `INFERENCE_PROVIDER=fallback` (local rule-based parser + OCR-aware FTS5 trigram/phonetic entity linker, high-alert LASA risk guard, and duplicate-salt detector) or `INFERENCE_PROVIDER=endpoint` (external JSON HTTP `MODEL_API_URL`), plus deterministic Indian sig-code compilation (`1-0-1`, `BD PC`, `HS`, `SOS`, `STAT`, `x/7`) and dosing sanity flags.
   - **Optional Document-VLM Consensus (`CONSENSUS_MODE=ocr_only|dual_consensus|vlm_fallback`)**: Fail-open OpenAI-compatible `/v1/chat/completions` Vision client (`simpliscribe/vision_client.py`) paired with deterministic reconciliation (`simpliscribe/consensus.py`) that grounds VLM outputs through the same lexicon/LASA/sig checks and surfaces field-level disagreements (`consensus_diff`) without silently overwriting OCR readings.
   - **Lexicon**: Single fingerprinted SQLite database (`data/medicine_lexicon.sqlite`) built from `data/A_Z_medicines_dataset_of_India.csv` and `data/medicine_database.csv`. Core alias lookups run fast in-pipeline; optional reference fields (substitutes, uses, side effects) are queried lazily on demand after confirmation.
3. **Human Review & Export**: Reviewers inspect synchronized source-scan bounding boxes (`static/bbox_canvas.js`), resolve any OCR-vs-Vision field conflicts one-click in `/details/{id}`, confirm/correct medications (`PATCH /api/analyses/{id}/review`), export PDF reports with daily dosing schedules and consensus traces (`GET /api/report/{id}`), and export owner-scoped audit logs (`GET /api/audit`, `GET /api/audit/export?format=csv`).

### Key Modules

- `app.py` / `simpliscribe/main.py`: FastAPI entrypoint, security headers/session middleware, routes, and `/api/live`, `/api/health`, `/api/metrics`.
- `simpliscribe/web.py`: Upload validation, staged processing, human review, protected source download/image rendering, and PDF/CSV export handlers.
- `simpliscribe/image_preprocess.py` & `simpliscribe/ocr.py`: Pre-OCR quality gate, gated OpenCV preprocessing, bounded PDF/image validation, and local `PaddleOCR` extraction with normalized line provenance.
- `simpliscribe/entity_linker.py` & `simpliscribe/sig_compiler.py`: OCR-confusion weighted FTS5 entity linker, LASA salt-margin guard, cross-brand duplicate-salt detector, and deterministic Indian sig-code compiler.
- `simpliscribe/vision_client.py` & `simpliscribe/consensus.py`: Optional provider-agnostic OpenAI-compatible Vision-LLM client and deterministic dual-path reconciliation engine.
- `simpliscribe/inference.py`, `simpliscribe/lexicon_index.py`, & `simpliscribe/reporting.py`: Heuristic/endpoint medication structuring, strength-conflict checks, unified SQLite lexicon builder/lookup, and ReportLab PDF report generator.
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

# Synthetic golden & hard-text regression gates (no GPU/Vision API required)
INFERENCE_PROVIDER=fallback CONSENSUS_MODE=ocr_only python -m simpliscribe.benchmark --cases data/golden_cases.v1.json --min-f1 1.0 --max-hallucination-rate 0.0
INFERENCE_PROVIDER=fallback CONSENSUS_MODE=ocr_only python -m simpliscribe.benchmark --cases data/eval_hard_text.v1.json --min-f1 0.95 --max-hallucination-rate 0.05

# Playwright + axe accessibility verification
npm run test:a11y
```

## Documentation

- [Consent and Retention](docs/CONSENT_AND_RETENTION.md)
- [Dataset Provenance and Licensing](docs/DATASET_PROVENANCE.md)
- [Production Recovery Verification](docs/PRODUCTION_RECOVERY.md)
- [Threat Model](docs/simpliscribe-threat-model.md)
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [Third-Party Notices](THIRD_PARTY_NOTICES.md)
## Summary
Major scope cleanup and architecture simplification for SimpliScribe (`0.2.0-rc.1`), narrowing the repository to its core prescription OCR, staged async review pipeline, unified local lexicon lookup, and golden regression gate.

### Key Changes
- **Removed out-of-scope / redundant subsystems:**
  - Removed similarity/vector cache (`retrieval.py`, `build_embeddings.py`, `/api/retrieval/similar`, `vector_cache` table) — also eliminates a clinical safety risk where `0.98` similarity matches could return a prior prescription's medications for a near-identical scan.
  - Cut pharmacy marketplace MVP (`marketplace.py`, marketplace routes/templates/e2e/seed scripts, `0002_marketplace` tables).
  - Cut OIDC / multi-role RBAC and `users` table; retained single bootstrap admin login and `/api/audit` CSV export.
  - Removed custom `local_model_server.py` (`torch`/`transformers`), `huggingface` inference provider, off-box web/model alternatives (`ddgs`), legacy synchronous `/api/analyze`, and unused Parquet benchmark paths (`pandas`/`pyarrow`).
- **Consolidated core paths:**
  - Squashed migrations into a clean `0001_initial` (`analyses`, `audit_events`, `prescription_files`), removed `ensure_schema()`, and added `tests/test_schema_parity.py`.
  - Merged the two lexicon SQLite builders into a single `data/medicine_lexicon.sqlite` (lazy optional reference lookups preserved) and relocated LFS datasets under `data/` (`medicine_database.csv`, `A_Z_medicines_dataset_of_India.csv`).
  - Defaulted `INFERENCE_PROVIDER` in code to `fallback` to match `.env.example`.
  - Split `503 OCR_FAILED` (engine exception) from `422 UNUSABLE_PRESCRIPTION` (blank/unreadable input) in `simpliscribe/web.py`.
  - Fixed offline button contrast in `static/workspace.css` for the review sidebar.
- **Dev/CI & docs hygiene:**
  - Marked Postgres recovery tests with `@pytest.mark.ops` so default `pytest` runs without Postgres CLI binaries.
  - Trimmed `pyproject.toml`, `README.md`, `.env.example`, and `.github/workflows/quality.yml` to match the cleaned codebase.
