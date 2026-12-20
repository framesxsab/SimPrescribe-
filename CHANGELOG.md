# Changelog

This changelog records user-visible release changes. Dates use ISO 8601.

## [Unreleased]

## [0.6.0] - 2026-12-20

### Added

- **Confirmation-gated Patient-Ready Schedule export (`simpliscribe/reporting.py`, `simpliscribe/web.py`, `simpliscribe/main.py`, `templates/print_patient.html`):** Extended `GET /api/analyses/{id}/report.pdf` (and `/api/report/{id}`) with `?mode=review|patient` and `?inline=1`, added standalone A4 printable preview `GET /details/{id}/print`, and enforced `409 CONFIRMATION_REQUIRED` for unconfirmed or rejected prescriptions. Patient handouts strictly exclude raw OCR text, confidence %, provider names, consensus diffs, withheld VLM reads, dataset names, substitutes, and prior review states — PR #25.
- **ReportLab PDF overhaul (`simpliscribe/reporting.py`):** Exact `182 mm` alignment via `BaseDocTemplate` with zero frame padding and single-cell `Table` callouts, cohesive clinical teal palette (`#0f766e`), crisp square `_BrandMark` logo, `_NumberedCanvas` (`Page X of Y` footers), `repeatRows=1`, height-safe `KeepTogether`, and review-trace enrichment (`prescription_state`, `reviewed_at`, `reviewed_by`, `suppressed_vlm_ungrounded_count`) — PR #25.

### Fixed

- **PDF formatting & glyph defects:** Fixed literal `Duration &amp; Total Units` double-escape, non-WinAnsi tofu glyphs (`₹` → `Rs. `, `✓` → `[ok]`, `→` → `->`), overlapping amber callouts, `safe_text(0)`, and `ocr_confidence` formatting (`87%` vs `8700%`).
- **37s → instant print/export latency:** Removed unused `hydrate_medication_references()` calls on patient-only routes (`/details/{id}/print` and `?mode=patient`) and offloaded PDF generation via `asyncio.to_thread(...)`.
- **Sticky-header overlap & cross-page UI polish (`static/workspace.css`, `static/workspace.js`, `templates/*.html`):** Added `:root` design tokens, `scroll-padding-top`, dynamic `--header-h` sync (`ResizeObserver`), aligned `nav_max_width` containers, de-cluttered `details.html` (unified `.metadata-strip`, compact `.safety-strip`, single-row `.bbox-toolbar`, fluid 3-column grid, live-unlocking **Patient Schedule** button + **Review PDF**), fixed broken icons/styles on `processing.html`, unified `login.html`, resolved `dashboard.html` corner-radius mismatch and PDF preview overlap, and tightened `history.html` card headers.

### Verified

- **Quality gates:** All 5 CI gates + `GitGuardian Security Checks` green on PR #25, `238` passing pytest checks (`tests/test_patient_export.py` using runtime `secrets.token_hex(16)`), `6/6` Playwright axe-core routes (`0` critical/serious/moderate violations, plus `0` on `/details/{id}/print`), and passing Chromium RapidOCR E2E.

## [0.5.0] - 2026-12-20

### Added

- **1-click `ambiguous_fuzzy` candidate chips (`templates/details.html`, `static/workspace.js`, `static/workspace.css`, `static/bbox_canvas.js`):** Interactive candidate chips in the live human review drawer with live `preview-review` re-evaluation, preserved `raw_extracted_name`, and `bbox-state-warning` classification — PR #23.
- **Collapsible "Withheld Vision-only reads" disclosure (`#withheld-vlm-panel`):** DOM-safe 1-click restore, strict `restored_vlm_index` validation on `PATCH /review` (rejecting arbitrary/duplicate appends with `400`), consensus counter reconciliation, and exclusion from active alerts/exports until saved — PR #24.

### Verified

- **Accessibility & E2E verification:** Playwright axe-core coverage (`0` critical/serious/moderate violations across all 6 routes, including visible candidate chips and both collapsed/expanded withheld-panel states) and `227` passing pytest checks.

## [0.4.0] - 2026-12-19

### Added

- **Real-Handwriting VLM Comparison Harness (`scripts/eval_handwriting_vlm.py`, `tests/test_eval_handwriting_vlm.py`):** Side-by-side local evaluation runner comparing `ocr_only`, `vlm_fallback`, and `dual_consensus` across real prescription scans with disagreement reporting and JSON snapshots.
- **M7 LASA-Safe Cursive Fuzzy Grounding (`simpliscribe/entity_linker.py`, `simpliscribe/inference.py`):** Stage 5 orthographic + phonetic fuzzy grounding for out-of-lexicon near-misses with non-space length guards (`>= 4` chars, blocking short tokens like `"M &FI"` → `M Fix`), strict score margins (`>= 0.03`), curated LASA confusion-pair blocks (`0.08` margin), `ambiguous_fuzzy` candidate suggestions on ties, raw extracted name preservation, and mandatory `requires_review=True`.
- **Vision Downscale Guard & Parser Telemetry (`simpliscribe/vision_client.py`, `simpliscribe/config.py`, `.env.example`):** Added `VISION_MAX_IMAGE_EDGE=1280` aspect-preserving resize before base64 encoding, `<think>` tag stripping, `skipped_unnamed_count` telemetry, and numbered dosage-form prefix junk filtering (`1.Tab`).
- **Deterministic VLM Decoding & Ungrounded `vlm_only` Precision Gate (`simpliscribe/vision_client.py`, `simpliscribe/consensus.py`):** Added `"seed": 0` alongside `"temperature": 0.0` for repeatable Vision-LLM calls, and withheld completely ungrounded `vlm_only` rows (zero lexicon hit and zero OCR token overlap) from top-level `medications` into `consensus["suppressed_vlm_ungrounded"]`, `consensus["suppressed_vlm_ungrounded_count"]`, and review warnings.

### Changed

- **OCR↔VLM Fuzzy Deduplication (`simpliscribe/consensus.py`):** Upgraded `_alignment_score()` with Jaro-Winkler similarity, token overlap, and positional proximity to merge OCR/VLM near-misses into a single `conflict` row without merging LASA pairs or distinct exact-matched salts.
- **Two-Pass Name-First Eval Alignment (`simpliscribe/benchmark.py`, `scripts/eval_handwriting_vlm.py`):** Switched `score_case()` to name-first two-pass matching to eliminate false `rescued`/`dropped` artifacts.

### Verified Metrics (`RxHandBD` 15-sheet, `qwen3-vl:4b-instruct`, `baseline → m7 → m7-precision`)

- `ocr_only` F1: `0.1067 → 0.3544 → 0.3544` (Prec `0.5385`, Rec `0.2642`, Halluc `0.8182 → 0.4615`)
- `vlm_fallback` F1: `0.1856 → 0.3469 → 0.3617` (Prec `0.4146`, Rec `0.3208`, `unmatched_vlm_only`: `4 → 0`)
- `dual_consensus` F1: `0.1923 → 0.3396 → 0.3564` (Prec `0.3750`, Rec `0.3396`, `unmatched_vlm_only`: `5 → 0`)
- Golden (`10/10`) and hard-text (`35/35`) benchmarks held at `F1=1.0000`, `unreadable_rejection=1.0000`; `pytest -q` `225 passed, 2 deselected`.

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
