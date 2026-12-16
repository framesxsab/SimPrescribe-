# Changelog

This changelog records user-visible release changes. Dates use ISO 8601.

## [Unreleased]

## [0.3.0] - 2026-12-16

### Added

- **M1 Evaluation Harness (`simpliscribe/benchmark.py`, `data/eval_hard_text.v1.json`):** Multi-tier stress-test benchmark suite with field accuracy, LASA, duplicate-salt, sig-slot, and latency metrics plus `--compare` baseline deltas.
- **M2 OCR-Aware Entity Linker & Clinical Guards (`simpliscribe/entity_linker.py`):** FTS5 trigram and phonetic candidate retrieval, OCR-confusion weighted edit distance, high-alert LASA salt-margin guard, and cross-brand duplicate-salt detection.
- **M3 Indian Sig Compiler & Dosing Cards (`simpliscribe/sig_compiler.py`, `simpliscribe/reporting.py`):** Deterministic parsing of Indian dosing notation (`1-0-1`, `BD PC`, `HS`, `SOS`, `STAT`, `x/7`), dosing sanity flags, and visual daily schedule tables in the review UI and PDF reports.
- **M4 Pre-OCR Quality Gate & BBox Provenance Canvas (`simpliscribe/image_preprocess.py`, `static/bbox_canvas.js`):** `< 100 ms` rejection of unreadable/blank/blurred scans, OpenCV shadow flattening + deskew with exact inverse-affine polygon mapping, and interactive zoom/pan source-scan bounding-box highlighting.
- **M5 Document-VLM Consensus Engine (`simpliscribe/vision_client.py`, `simpliscribe/consensus.py`):** Fail-open OpenAI-compatible Vision-LLM client (`CONSENSUS_MODE=ocr_only|dual_consensus|vlm_fallback`) with mandatory deterministic grounding, field-level conflict detection, one-click OCR-vs-Vision resolution in `/details/{id}`, and consensus telemetry in benchmarks and PDF traces.
- **M6 Live Clinical Re-Evaluation, Multi-Page PDFs & Chromium E2E (`simpliscribe/inference.py`, `simpliscribe/web.py`, `static/bbox_canvas.js`, `tests/e2e.spec.mjs`):** Live deterministic clinical re-evaluation via `POST /api/analyses/{id}/preview-review` (and on `PATCH /api/analyses/{id}/review`), `GET /api/analyses/{id}/report.pdf`, multi-page PDF `?page=N` canvas navigation with `VISION_MAX_PAGES=3` Vision encoding, container volume ownership hardening, and full Chromium upload-to-confirm E2E tests (`npm run test:e2e`).
- **CI Browser & Production Compose Smoke Gates (`.github/workflows/quality.yml`, `scripts/smoke_prod_compose.py`, `nginx.conf`):** Added automated Playwright accessibility + Chromium E2E (`browser-e2e-and-a11y`), hardened `nginx.conf` (`X-Forwarded-Proto` preservation and `120s` timeouts), and added an end-to-end production Docker Compose smoke test (`prod-compose-smoke`) verifying Postgres 16, Alembic, non-root volume persistence across container restarts, and PDF output.

### Fixed

- Fixed M4 preprocessor `p95` tail latency by gating morphological shadow flattening/CLAHE to uneven/low-contrast scans and capping deskew output dimensions while keeping inverse-affine coordinate mapping exact.

### Removed

- Removed the pharmacy marketplace MVP, patient/pharmacy registration, orders/inventory, OIDC, and multi-role RBAC; retained single bootstrap admin login and owner-scoped `/api/audit` (+ CSV export).
- Removed the semantic vector cache / similarity retrieval (`retrieval.py`, `scripts/build_embeddings.py`, `vector_cache` table), off-box web/model alternatives (`alternatives.py`, `ddgs`), `huggingface` inference provider, custom `local_model_server.py`, legacy `/api/analyze` route, and Parquet benchmark loader.
- Removed runtime `ensure_schema()` bootstrap and squashed Alembic migrations into `0001_initial`.

### Changed

- Replaced the heavy `paddlepaddle` + `paddleocr` + `paddlex` OCR stack with lightweight `rapidocr` (v3.x + `onnxruntime`, PP-OCRv6), caching ONNX models under `OCR_CACHE_DIR/rapidocr`.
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
