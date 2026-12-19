from __future__ import annotations

import argparse
import inspect
import json
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import settings
from .consensus import normalize_consensus_mode, run_consensus_pipeline
from .image_preprocess import UnusablePrescriptionError
from .inference import structure_medications
from .ocr import extract_ocr_result, extract_ocr_text

DEFAULT_BENCHMARK_CASES = settings.data_dir / "benchmark_cases.sample.json"
DEFAULT_GOLDEN_CASES = settings.data_dir / "golden_cases.v1.json"
DEFAULT_BENCHMARK_OUTPUT_DIR = settings.data_dir / "benchmark_runs"
SUPPORTED_SCHEMA_VERSIONS = {"1.0"}
SCORABLE_FIELDS = ("name", "type", "dosage", "frequency", "duration")
SIG_SLOT_FIELDS = ("morning", "afternoon", "evening", "night", "meal_relation", "duration_days", "total_units")


def normalize_for_score(value: Any) -> str:
    return " ".join(str(value or "").strip().lower().split())


@dataclass
class CaseScore:
    case_id: str
    label: str
    score: float
    matched_fields: int
    total_fields: int
    expected_count: int
    actual_count: int
    field_results: list[dict[str, Any]]
    raw_text: str
    source_kind: str
    source_path: str
    actual: list[dict[str, Any]]
    medication_results: list[dict[str, Any]]
    tags: list[str]
    expected_rejection: bool
    rejected: bool
    error: str = ""
    latency_ms: float = 0.0
    expected_duplicate_salts: list[str] = field(default_factory=list)
    actual_duplicate_salts: list[str] = field(default_factory=list)
    consensus: dict[str, Any] | None = None


def load_case_bundle(cases_path: Path, limit: int | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    payload = json.loads(cases_path.read_text(encoding="utf-8"))
    metadata: dict[str, Any] = {"schema_version": "legacy", "dataset": cases_path.stem}
    if isinstance(payload, dict):
        schema_version = str(payload.get("schema_version") or "")
        if schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported benchmark schema_version: {schema_version or 'missing'}.")
        cases = payload.get("cases")
        if not isinstance(cases, list):
            raise ValueError("Versioned benchmark files must contain a cases array.")
        metadata = {key: value for key, value in payload.items() if key != "cases"}
        payload = cases
    if not isinstance(payload, list):
        raise ValueError("Benchmark cases file must contain a JSON array or versioned benchmark object.")
    seen_ids: set[str] = set()
    for index, case in enumerate(payload):
        if not isinstance(case, dict):
            raise ValueError(f"Benchmark case at index {index} must be an object.")
        case_id = str(case.get("id") or "").strip()
        if not case_id:
            raise ValueError(f"Benchmark case at index {index} is missing an id.")
        if case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case id: {case_id}.")
        seen_ids.add(case_id)
        if not isinstance(case.get("expected_medications", []), list):
            raise ValueError(f"Benchmark case {case_id} expected_medications must be a list.")
    if limit is not None:
        payload = payload[:limit]
    return metadata, payload


def load_cases(cases_path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    return load_case_bundle(cases_path, limit=limit)[1]


def merge_case_bundles(
    primary: tuple[dict[str, Any], list[dict[str, Any]]],
    extra: tuple[dict[str, Any], list[dict[str, Any]]] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    metadata, cases = primary
    if extra is None:
        return metadata, cases
    extra_metadata, extra_cases = extra
    if not extra_cases:
        return metadata, cases
    seen_ids = {str(case.get("id") or "").strip() for case in cases}
    merged = list(cases)
    for case in extra_cases:
        case_id = str(case.get("id") or "").strip()
        if case_id in seen_ids:
            raise ValueError(f"Duplicate benchmark case id: {case_id}.")
        seen_ids.add(case_id)
        merged.append(case)
    combined = dict(metadata)
    combined["extra_dataset"] = extra_metadata.get("dataset")
    return combined, merged


def _normalize_salts(values: Any) -> list[str]:
    if not isinstance(values, (list, tuple, set)):
        return []
    seen = {normalize_for_score(item) for item in values if normalize_for_score(item)}
    return sorted(seen)


def _score_sig_slots(expected_sig: Any, actual_sig: Any) -> tuple[int, int]:
    if not isinstance(expected_sig, dict) or not expected_sig:
        return 0, 0
    actual_map = actual_sig if isinstance(actual_sig, dict) else {}
    matched = 0
    total = 0
    for slot in SIG_SLOT_FIELDS:
        if slot not in expected_sig:
            continue
        total += 1
        expected_value = expected_sig[slot]
        if slot not in actual_map:
            continue
        actual_value = actual_map[slot]
        if expected_value is None:
            if actual_value is None:
                matched += 1
        elif isinstance(expected_value, (int, float)) and isinstance(actual_value, (int, float)):
            if float(expected_value) == float(actual_value):
                matched += 1
        elif normalize_for_score(expected_value) == normalize_for_score(actual_value):
            matched += 1
    return matched, total


def score_case(
    case: dict[str, Any],
    actual: list[dict[str, Any]],
    actual_duplicate_salts: list[str] | None = None,
) -> CaseScore:
    expected = case.get("expected_medications") or []
    if not isinstance(expected, list):
        raise ValueError("expected_medications must be a list.")

    field_results: list[dict[str, Any]] = []
    medication_results: list[dict[str, Any]] = []
    matched_fields = 0
    total_fields = 0

    # Extraction order is not clinically meaningful. Align exact normalized
    # drug-name matches first (so an unmatched expected row cannot steal an
    # actual drug that belongs to a later expected row), then pair any
    # remaining rows by the most matching labelled fields.
    unmatched_actual = list(enumerate(actual))
    paired_expected: dict[int, tuple[dict[str, Any], int]] = {}
    used_actual_positions: set[int] = set()

    def _field_match_count(exp_med: dict[str, Any], act_med: dict[str, Any]) -> int:
        return sum(
            normalize_for_score(exp_med.get(field, ""))
            == normalize_for_score(act_med.get(field, ""))
            and bool(normalize_for_score(exp_med.get(field, "")))
            for field in SCORABLE_FIELDS
        )

    # Pass 1: exact normalized drug-name matches.
    for exp_idx, expected_med in enumerate(expected):
        exp_name = normalize_for_score(expected_med.get("name", ""))
        if not exp_name:
            continue
        name_candidates = [
            (actual_position, actual_med)
            for actual_position, actual_med in unmatched_actual
            if actual_position not in used_actual_positions
            and normalize_for_score(actual_med.get("name", "")) == exp_name
        ]
        if name_candidates:
            actual_position, actual_med = max(
                name_candidates,
                key=lambda item: _field_match_count(expected_med, item[1]),
            )
            used_actual_positions.add(actual_position)
            paired_expected[exp_idx] = (actual_med, actual_position)

    # Pass 2: best remaining field overlap for unmatched rows.
    remaining_actual = [
        item for item in unmatched_actual if item[0] not in used_actual_positions
    ]
    aligned_rows: list[tuple[dict[str, Any], dict[str, Any], int | None]] = []
    for exp_idx, expected_med in enumerate(expected):
        if exp_idx in paired_expected:
            actual_med, actual_position = paired_expected[exp_idx]
            aligned_rows.append((expected_med, actual_med, actual_position))
        elif remaining_actual:
            actual_position, actual_med = max(
                remaining_actual,
                key=lambda item: _field_match_count(expected_med, item[1]),
            )
            remaining_actual.remove((actual_position, actual_med))
            aligned_rows.append((expected_med, actual_med, actual_position))
        else:
            aligned_rows.append((expected_med, {}, None))
    aligned_rows.extend(({}, actual_med, actual_position) for actual_position, actual_med in remaining_actual)

    for index, (expected_med, actual_med, actual_position) in enumerate(aligned_rows):
        name_matched = bool(expected_med) and normalize_for_score(expected_med.get("name")) == normalize_for_score(actual_med.get("name"))
        sig_matched, sig_total = _score_sig_slots(expected_med.get("expected_sig"), actual_med.get("sig"))
        medication_results.append({
            "expected_medication_index": index if expected_med else None,
            "actual_medication_index": actual_position,
            "name_matched": name_matched,
            "requires_review_expected": bool(expected_med.get("requires_review", False)),
            "requires_review_actual": bool(actual_med.get("requires_review", False)),
            "lasa_risk_expected": bool(expected_med.get("lasa_risk", False)),
            "lasa_risk_actual": bool(actual_med.get("lasa_risk", False)),
            "sig_slot_matched": sig_matched,
            "sig_slot_total": sig_total,
        })
        for field in SCORABLE_FIELDS:
            expected_value = normalize_for_score(expected_med.get(field, ""))
            actual_value = normalize_for_score(actual_med.get(field, ""))
            # Expected fields measure extraction accuracy. Fields on an extra
            # medication are false positives and must also count against the
            # score; otherwise a model can hallucinate drugs and still earn 1.0.
            if expected_value or (not expected_med and actual_value):
                total_fields += 1
            matched = expected_value == actual_value and expected_value != ""
            if matched:
                matched_fields += 1
            field_results.append(
                {
                    "medication_index": index,
                    "actual_medication_index": actual_position,
                    "field": field,
                    "matched": matched,
                    "expected": expected_med.get(field, ""),
                    "actual": actual_med.get(field, ""),
                }
            )

    score = 1.0 if total_fields == 0 else matched_fields / total_fields
    has_file_path = bool(str(case.get("file_path") or "").strip())
    return CaseScore(
        case_id=str(case.get("id") or f"case-{case.get('label', 'unknown')}").strip(),
        label=str(case.get("label") or case.get("id") or "Unlabeled case").strip(),
        score=score,
        matched_fields=matched_fields,
        total_fields=total_fields,
        expected_count=len(expected),
        actual_count=len(actual),
        field_results=field_results,
        raw_text=str(case.get("raw_text") or ""),
        source_kind="file" if has_file_path else "text",
        source_path=str(case.get("file_path") or ""),
        actual=actual,
        medication_results=medication_results,
        tags=[str(tag) for tag in case.get("tags", [])],
        expected_rejection=bool(case.get("expected_rejection", False)),
        rejected=bool(case.get("expected_rejection", False) and not actual),
        expected_duplicate_salts=_normalize_salts(case.get("expected_duplicate_salts")),
        actual_duplicate_salts=_normalize_salts(actual_duplicate_salts),
    )


def build_failed_case_score(case: dict[str, Any], error: str, latency_ms: float = 0.0) -> CaseScore:
    expected = case.get("expected_medications") or []
    has_file_path = bool(str(case.get("file_path") or "").strip())
    return CaseScore(
        case_id=str(case.get("id") or f"case-{case.get('label', 'unknown')}").strip(),
        label=str(case.get("label") or case.get("id") or "Unlabeled case").strip(),
        score=0.0,
        matched_fields=0,
        total_fields=max(len(expected), 1) * len(SCORABLE_FIELDS),
        expected_count=len(expected) if isinstance(expected, list) else 0,
        actual_count=0,
        field_results=[],
        raw_text=str(case.get("raw_text") or ""),
        source_kind="file" if has_file_path else "text",
        source_path=str(case.get("file_path") or ""),
        actual=[],
        medication_results=[],
        tags=[str(tag) for tag in case.get("tags", [])],
        expected_rejection=bool(case.get("expected_rejection", False)),
        rejected=bool(case.get("expected_rejection", False)),
        error=error,
        latency_ms=latency_ms,
        expected_duplicate_salts=_normalize_salts(case.get("expected_duplicate_salts")),
        actual_duplicate_salts=[],
    )


def _resolve_case_file_path(case: dict[str, Any], base_dir: Path) -> Path | None:
    file_path_value = str(case.get("file_path") or "").strip()
    if not file_path_value:
        return None
    file_path = Path(file_path_value)
    if not file_path.is_absolute():
        file_path = (base_dir / file_path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Benchmark file does not exist: {file_path}")
    return file_path


def resolve_case_raw_text(case: dict[str, Any], base_dir: Path) -> str:
    raw_text = str(case.get("raw_text") or "").strip()
    if raw_text:
        return raw_text

    file_path = _resolve_case_file_path(case, base_dir)
    if file_path is None:
        raise ValueError(f"Benchmark case {case.get('id', 'unknown')} must include raw_text or file_path.")

    return extract_ocr_text(file_path)


def run_case(
    case: dict[str, Any],
    base_dir: Path | None = None,
    retries: int = 1,
    retry_delay_seconds: float = 1.5,
    *,
    consensus_mode: str = "",
    vision_extractor: Callable[..., Any] | None = None,
) -> CaseScore:
    resolved_base_dir = base_dir or Path.cwd()
    started = time.perf_counter()
    effective_mode = (
        normalize_consensus_mode(consensus_mode)
        if str(consensus_mode or "").strip()
        else normalize_consensus_mode(getattr(settings, "consensus_mode", "ocr_only"))
    )
    use_consensus = effective_mode != "ocr_only" or vision_extractor is not None
    case_file_path = _resolve_case_file_path(case, resolved_base_dir)
    ocr_confidence: float | None = case.get("ocr_confidence")
    ocr_lines: Any = None

    try:
        if use_consensus and not str(case.get("raw_text") or "").strip() and case_file_path is not None:
            ocr_res = extract_ocr_result(case_file_path)
            raw_text = ocr_res.text
            ocr_confidence = ocr_res.confidence
            ocr_lines = ocr_res.lines
        else:
            raw_text = resolve_case_raw_text(case, resolved_base_dir)
    except UnusablePrescriptionError:
        hydrated_case = dict(case)
        hydrated_case["raw_text"] = ""
        scored = score_case(hydrated_case, [], actual_duplicate_salts=[])
        scored.rejected = bool(case.get("expected_rejection", False))
        scored.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return scored

    if not raw_text.strip() and case.get("expected_rejection") and not use_consensus:
        hydrated_case = dict(case)
        hydrated_case["raw_text"] = raw_text
        scored = score_case(hydrated_case, [], actual_duplicate_salts=[])
        scored.rejected = True
        scored.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return scored

    last_error = ""
    for attempt in range(retries + 1):
        try:
            if not raw_text.strip() and use_consensus:
                result: Any = {
                    "patient_name": "N/A",
                    "doctor_name": "N/A",
                    "date": "N/A",
                    "medications": [],
                    "pipeline": {"requested_provider": settings.inference_provider, "used_provider": "vision", "warnings": []},
                }
            elif ocr_lines is not None and "ocr_lines" in inspect.signature(structure_medications).parameters:
                result = structure_medications(raw_text, ocr_lines=ocr_lines)
            else:
                result = structure_medications(raw_text)

            if use_consensus and isinstance(result, dict):
                result = run_consensus_pipeline(
                    ocr_parsed=result,
                    file_path=case_file_path,
                    ocr_confidence=ocr_confidence,
                    raw_text=raw_text,
                    consensus_mode=effective_mode,
                    vision_extractor=vision_extractor,
                )

            actual = result.get("medications", []) if isinstance(result, dict) else result
            if not isinstance(actual, list):
                raise ValueError("Extraction pipeline returned an invalid medication list.")
            actual_dups = None
            consensus_meta = None
            if isinstance(result, dict):
                pipeline = result.get("pipeline")
                actual_dups = result.get("duplicate_salts")
                if actual_dups is None and isinstance(pipeline, dict):
                    actual_dups = pipeline.get("duplicate_salts")
                if isinstance(pipeline, dict) and isinstance(pipeline.get("consensus"), dict):
                    consensus_meta = dict(pipeline["consensus"])
            if not raw_text.strip() and not actual and case.get("expected_rejection"):
                hydrated_case = dict(case)
                hydrated_case["raw_text"] = raw_text
                scored = score_case(hydrated_case, [], actual_duplicate_salts=[])
                scored.rejected = True
                scored.consensus = consensus_meta
                scored.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                return scored
            hydrated_case = dict(case)
            hydrated_case["raw_text"] = raw_text
            scored = score_case(hydrated_case, actual, actual_duplicate_salts=actual_dups)
            scored.consensus = consensus_meta
            scored.latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return scored
        except Exception as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(retry_delay_seconds)

    hydrated_case = dict(case)
    hydrated_case["raw_text"] = raw_text
    return build_failed_case_score(hydrated_case, last_error, latency_ms=round((time.perf_counter() - started) * 1000.0, 2))


def _detection_stats(case_scores: list[CaseScore]) -> dict[str, Any]:
    true_positives = sum(sum(1 for row in item.medication_results if row["name_matched"]) for item in case_scores)
    expected_total = sum(item.expected_count for item in case_scores)
    actual_total = sum(item.actual_count for item in case_scores)
    false_positives = max(actual_total - true_positives, 0)
    false_negatives = max(expected_total - true_positives, 0)
    precision = true_positives / actual_total if actual_total else (1.0 if expected_total == 0 else 0.0)
    recall = true_positives / expected_total if expected_total else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "hallucination_rate": round(false_positives / actual_total, 4) if actual_total else 0.0,
    }


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return round(sorted_values[0], 2)
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = rank - low
    value = sorted_values[low] + (sorted_values[high] - sorted_values[low]) * fraction
    return round(value, 2)


def calculate_metrics(
    case_scores: list[CaseScore],
    *,
    consensus_mode: str = "",
    provider_label: str = "",
) -> dict[str, Any]:
    detection = _detection_stats(case_scores)

    field_accuracy: dict[str, dict[str, Any]] = {}
    for field_name in SCORABLE_FIELDS:
        labelled = [
            result for item in case_scores for result in item.field_results
            if result["field"] == field_name and normalize_for_score(result["expected"])
        ]
        matched = sum(1 for result in labelled if result["matched"])
        field_accuracy[field_name] = {
            "matched": matched,
            "total": len(labelled),
            "accuracy": round(matched / len(labelled), 4) if labelled else None,
        }

    review_rows = [
        row for item in case_scores for row in item.medication_results if row["requires_review_expected"]
    ]
    lasa_rows = [
        row for item in case_scores for row in item.medication_results if row.get("lasa_risk_expected")
    ]
    non_lasa_rows = [
        row
        for item in case_scores
        for row in item.medication_results
        if not row.get("lasa_risk_expected") and row.get("actual_medication_index") is not None
    ]
    sig_total = sum(int(row.get("sig_slot_total", 0)) for item in case_scores for row in item.medication_results)
    sig_matched = sum(int(row.get("sig_slot_matched", 0)) for item in case_scores for row in item.medication_results)

    expected_salt_total = sum(len(item.expected_duplicate_salts) for item in case_scores)
    matched_salt_total = sum(
        len(set(item.expected_duplicate_salts) & set(item.actual_duplicate_salts))
        for item in case_scores
        if item.expected_duplicate_salts
    )

    by_tag: dict[str, dict[str, Any]] = {}
    tag_buckets: dict[str, list[CaseScore]] = {}
    for item in case_scores:
        for tag in item.tags:
            tag_buckets.setdefault(tag, []).append(item)
    for tag in sorted(tag_buckets):
        tagged_cases = tag_buckets[tag]
        tag_stats = _detection_stats(tagged_cases)
        by_tag[tag] = {
            "case_count": len(tagged_cases),
            "name_precision": tag_stats["precision"],
            "name_recall": tag_stats["recall"],
            "name_f1": tag_stats["f1"],
            "hallucination_rate": tag_stats["hallucination_rate"],
        }

    latencies = sorted(float(item.latency_ms) for item in case_scores)
    rejection_cases = [item for item in case_scores if item.expected_rejection]
    metrics_payload: dict[str, Any] = {
        "medication_detection": detection,
        "field_accuracy": field_accuracy,
        "by_tag": by_tag,
        "review_flag_recall": round(
            sum(1 for row in review_rows if row["requires_review_actual"]) / len(review_rows), 4
        ) if review_rows else None,
        "lasa_flag_recall": round(
            sum(1 for row in lasa_rows if row.get("lasa_risk_actual")) / len(lasa_rows), 4
        ) if lasa_rows else None,
        "lasa_false_positive_rate": round(
            sum(1 for row in non_lasa_rows if row.get("lasa_risk_actual")) / len(non_lasa_rows), 4
        ) if non_lasa_rows else None,
        "duplicate_salt_recall": round(matched_salt_total / expected_salt_total, 4) if expected_salt_total else None,
        "sig_slot_accuracy": round(sig_matched / sig_total, 4) if sig_total else None,
        "unreadable_rejection_rate": round(
            sum(1 for item in rejection_cases if item.rejected) / len(rejection_cases), 4
        ) if rejection_cases else None,
        "latency_ms": {
            "p50_ms": _percentile(latencies, 50.0),
            "p95_ms": _percentile(latencies, 95.0),
            "mean_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        },
    }

    consensus_cases = [item.consensus for item in case_scores if isinstance(item.consensus, dict)]
    if consensus_cases or str(consensus_mode or "").strip():
        agreed_total = sum(int(c.get("agreed_count") or 0) for c in consensus_cases)
        conflict_total = sum(int(c.get("conflict_count") or 0) for c in consensus_cases)
        ocr_only_total = sum(int(c.get("ocr_only_count") or 0) for c in consensus_cases)
        vlm_only_total = sum(int(c.get("vlm_only_count") or 0) for c in consensus_cases)
        vision_latencies = [
            float(c.get("vision_latency_ms") or 0.0)
            for c in consensus_cases
            if c.get("vision_used")
        ]
        denom = agreed_total + conflict_total + ocr_only_total + vlm_only_total
        resolved_mode = consensus_mode or str(consensus_cases[0].get("mode") if consensus_cases else "ocr_only")
        metrics_payload["consensus"] = {
            "mode": resolved_mode,
            "provider_label": provider_label or resolved_mode,
            "vision_used_cases": sum(1 for c in consensus_cases if c.get("vision_used")),
            "agreed_medications": agreed_total,
            "conflict_medications": conflict_total,
            "ocr_only_medications": ocr_only_total,
            "vlm_only_medications": vlm_only_total,
            "agreement_rate": round(agreed_total / denom, 4) if denom else None,
            "conflict_rate": round(conflict_total / denom, 4) if denom else None,
            "mean_vision_latency_ms": round(sum(vision_latencies) / len(vision_latencies), 2) if vision_latencies else 0.0,
        }
    return metrics_payload


def run_benchmark(
    cases: list[dict[str, Any]],
    base_dir: Path | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    consensus_mode: str = "",
    provider_label: str = "",
    vision_extractor: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    case_scores: list[CaseScore] = []
    for case in cases:
        case_scores.append(
            run_case(
                case,
                base_dir=base_dir,
                consensus_mode=consensus_mode,
                vision_extractor=vision_extractor,
            )
        )

    average_score = sum(item.score for item in case_scores) / len(case_scores) if case_scores else 0.0
    result = {
        "schema_version": "1.0",
        "dataset": metadata or {},
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "case_count": len(case_scores),
        "success_count": sum(1 for item in case_scores if not item.error),
        "failure_count": sum(1 for item in case_scores if item.error),
        "average_score": average_score,
        "cases": [
            {
                "id": item.case_id,
                "label": item.label,
                "score": round(item.score, 4),
                "matched_fields": item.matched_fields,
                "total_fields": item.total_fields,
                "expected_count": item.expected_count,
                "actual_count": item.actual_count,
                "source_kind": item.source_kind,
                "source_path": item.source_path,
                "raw_text": item.raw_text,
                "actual": item.actual,
                "medication_results": item.medication_results,
                "field_results": item.field_results,
                "tags": item.tags,
                "expected_rejection": item.expected_rejection,
                "rejected": item.rejected,
                "latency_ms": item.latency_ms,
                "expected_duplicate_salts": item.expected_duplicate_salts,
                "actual_duplicate_salts": item.actual_duplicate_salts,
                **({"consensus": item.consensus} if item.consensus is not None else {}),
                "error": item.error,
            }
            for item in case_scores
        ],
    }
    result["metrics"] = calculate_metrics(
        case_scores,
        consensus_mode=consensus_mode,
        provider_label=provider_label,
    )
    return result


def evaluate_quality_gates(result: dict[str, Any], minimum_f1: float, maximum_hallucination_rate: float) -> list[str]:
    detection = result["metrics"]["medication_detection"]
    failures: list[str] = []
    if detection["f1"] < minimum_f1:
        failures.append(f"medication F1 {detection['f1']:.4f} is below {minimum_f1:.4f}")
    if detection["hallucination_rate"] > maximum_hallucination_rate:
        failures.append(
            f"hallucination rate {detection['hallucination_rate']:.4f} exceeds {maximum_hallucination_rate:.4f}"
        )
    return failures


def save_benchmark_result(result: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")


def _fmt_metric(value: float | None, precision: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{precision}f}"


def format_scoreboard(result: dict[str, Any]) -> str:
    metrics = result.get("metrics") or {}
    det = metrics.get("medication_detection") or {}
    fields = metrics.get("field_accuracy") or {}
    latency = metrics.get("latency_ms") or {}
    lines = [
        "=== Benchmark Scoreboard ===",
        f"Cases: {result.get('case_count', 0)} (ok={result.get('success_count', 0)}, err={result.get('failure_count', 0)}) | "
        f"Name P={_fmt_metric(det.get('precision'))} R={_fmt_metric(det.get('recall'))} "
        f"F1={_fmt_metric(det.get('f1'))} Halluc={_fmt_metric(det.get('hallucination_rate'))}",
        f"Field Accuracy: dosage={_fmt_metric((fields.get('dosage') or {}).get('accuracy'))} "
        f"frequency={_fmt_metric((fields.get('frequency') or {}).get('accuracy'))} "
        f"duration={_fmt_metric((fields.get('duration') or {}).get('accuracy'))}",
        f"Clinical/Safety: lasa_flag_recall={_fmt_metric(metrics.get('lasa_flag_recall'))} "
        f"lasa_fp_rate={_fmt_metric(metrics.get('lasa_false_positive_rate'))} "
        f"duplicate_salt_recall={_fmt_metric(metrics.get('duplicate_salt_recall'))} "
        f"sig_slot_accuracy={_fmt_metric(metrics.get('sig_slot_accuracy'))} "
        f"unreadable_rejection={_fmt_metric(metrics.get('unreadable_rejection_rate'))}",
        f"Latency (ms): p50={_fmt_metric(latency.get('p50_ms'), 2)} p95={_fmt_metric(latency.get('p95_ms'), 2)}",
    ]
    consensus = metrics.get("consensus")
    if isinstance(consensus, dict):
        lines.append(
            f"Consensus ({consensus.get('provider_label') or consensus.get('mode')}): "
            f"agreed={consensus.get('agreed_medications', 0)} "
            f"conflicts={consensus.get('conflict_medications', 0)} "
            f"ocr_only={consensus.get('ocr_only_medications', 0)} "
            f"vlm_only={consensus.get('vlm_only_medications', 0)} "
            f"agreement_rate={_fmt_metric(consensus.get('agreement_rate'))}"
        )
    by_tag = metrics.get("by_tag") or {}
    if by_tag:
        lines.append("")
        lines.append(f"{'Tag':<22} {'Cases':>5} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Halluc':>8}")
        lines.append("-" * 64)
        for tag, stats in by_tag.items():
            lines.append(
                f"{tag:<22} {stats['case_count']:>5} "
                f"{_fmt_metric(stats.get('name_precision')):>8} "
                f"{_fmt_metric(stats.get('name_recall')):>8} "
                f"{_fmt_metric(stats.get('name_f1')):>8} "
                f"{_fmt_metric(stats.get('hallucination_rate')):>8}"
            )
    return "\n".join(lines)


def _comparison_rows(current: dict[str, Any], baseline: dict[str, Any]) -> list[tuple[str, float | None, float | None, int]]:
    cur_m = current.get("metrics") or {}
    base_m = baseline.get("metrics") or {}
    cur_det = cur_m.get("medication_detection") or {}
    base_det = base_m.get("medication_detection") or {}
    cur_fields = cur_m.get("field_accuracy") or {}
    base_fields = base_m.get("field_accuracy") or {}
    cur_lat = cur_m.get("latency_ms") or {}
    base_lat = base_m.get("latency_ms") or {}

    rows: list[tuple[str, float | None, float | None, int]] = [
        ("name_precision", base_det.get("precision"), cur_det.get("precision"), 4),
        ("name_recall", base_det.get("recall"), cur_det.get("recall"), 4),
        ("name_f1", base_det.get("f1"), cur_det.get("f1"), 4),
        ("hallucination_rate", base_det.get("hallucination_rate"), cur_det.get("hallucination_rate"), 4),
        ("field.dosage", (base_fields.get("dosage") or {}).get("accuracy"), (cur_fields.get("dosage") or {}).get("accuracy"), 4),
        ("field.frequency", (base_fields.get("frequency") or {}).get("accuracy"), (cur_fields.get("frequency") or {}).get("accuracy"), 4),
        ("field.duration", (base_fields.get("duration") or {}).get("accuracy"), (cur_fields.get("duration") or {}).get("accuracy"), 4),
        ("lasa_flag_recall", base_m.get("lasa_flag_recall"), cur_m.get("lasa_flag_recall"), 4),
        ("lasa_false_positive_rate", base_m.get("lasa_false_positive_rate"), cur_m.get("lasa_false_positive_rate"), 4),
        ("duplicate_salt_recall", base_m.get("duplicate_salt_recall"), cur_m.get("duplicate_salt_recall"), 4),
        ("sig_slot_accuracy", base_m.get("sig_slot_accuracy"), cur_m.get("sig_slot_accuracy"), 4),
        ("unreadable_rejection_rate", base_m.get("unreadable_rejection_rate"), cur_m.get("unreadable_rejection_rate"), 4),
        ("latency.p50_ms", base_lat.get("p50_ms"), cur_lat.get("p50_ms"), 2),
        ("latency.p95_ms", base_lat.get("p95_ms"), cur_lat.get("p95_ms"), 2),
    ]
    base_cons = base_m.get("consensus") or {}
    cur_cons = cur_m.get("consensus") or {}
    if base_cons or cur_cons:
        rows.append(("consensus.agreement_rate", base_cons.get("agreement_rate"), cur_cons.get("agreement_rate"), 4))
        rows.append(("consensus.conflict_rate", base_cons.get("conflict_rate"), cur_cons.get("conflict_rate"), 4))
    all_tags = sorted(set(base_m.get("by_tag") or {}) | set(cur_m.get("by_tag") or {}))
    for tag in all_tags:
        b_tag = (base_m.get("by_tag") or {}).get(tag) or {}
        c_tag = (cur_m.get("by_tag") or {}).get(tag) or {}
        rows.append((f"tag.{tag}.f1", b_tag.get("name_f1"), c_tag.get("name_f1"), 4))
    return rows


def format_comparison_table(current: dict[str, Any], baseline: dict[str, Any]) -> str:
    lines = [
        "=== Comparison vs Baseline ===",
        f"{'Metric':<30} {'Baseline':>10} {'Current':>10} {'Delta':>10}",
        "-" * 64,
    ]
    for label, base_val, cur_val, prec in _comparison_rows(current, baseline):
        if base_val is not None and cur_val is not None:
            delta_str = f"{cur_val - base_val:+.{prec}f}"
        else:
            delta_str = "n/a"
        lines.append(
            f"{label:<30} {_fmt_metric(base_val, prec):>10} {_fmt_metric(cur_val, prec):>10} {delta_str:>10}"
        )
    return "\n".join(lines)


def print_summary(result: dict[str, Any]) -> None:
    print(json.dumps({
        "generated_at": result["generated_at"],
        "case_count": result["case_count"],
        "success_count": result["success_count"],
        "failure_count": result["failure_count"],
        "average_score": round(result["average_score"], 4),
    }, indent=2))
    print(format_scoreboard(result))
    for case in result["cases"]:
        suffix = f" error={case['error']}" if case.get("error") else ""
        print(f"- {case['label']}: score={case['score']:.4f} ({case['matched_fields']}/{case['total_fields']}){suffix}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a local extraction benchmark against sample prescription cases.")
    parser.add_argument("--cases", default=str(DEFAULT_BENCHMARK_CASES), help="Path to benchmark cases JSON file.")
    parser.add_argument(
        "--extra-cases",
        default="",
        help="Optional additional JSON bundle to append. Empty clinician files are ignored. Never use this to replace --cases.",
    )
    parser.add_argument("--output", default="", help="Optional path to write benchmark results JSON.")
    parser.add_argument("--compare", default="", help="Optional path to a baseline benchmark JSON to print side-by-side deltas.")
    parser.add_argument("--limit", type=int, default=0, help="Optional maximum number of cases to run. Use 0 for all cases.")
    parser.add_argument("--min-f1", type=float, default=0.0, help="Fail when medication-name F1 is below this value.")
    parser.add_argument("--max-hallucination-rate", type=float, default=1.0, help="Fail when the hallucination rate exceeds this value.")
    parser.add_argument(
        "--consensus-mode",
        choices=["", "ocr_only", "dual_consensus", "vlm_fallback"],
        default="",
        help="Optional consensus mode override (defaults to CONSENSUS_MODE env setting).",
    )
    parser.add_argument(
        "--provider-label",
        default="",
        help="Optional human-readable Vision provider/model label recorded in benchmark consensus telemetry.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cases_path = Path(args.cases)
    output_path = Path(args.output) if args.output else DEFAULT_BENCHMARK_OUTPUT_DIR / "latest.json"

    extra = None
    if args.extra_cases:
        extra = load_case_bundle(Path(args.extra_cases), limit=args.limit or None)
    metadata, cases = merge_case_bundles(load_case_bundle(cases_path, limit=args.limit or None), extra)
    result = run_benchmark(
        cases,
        base_dir=cases_path.parent,
        metadata=metadata,
        consensus_mode=args.consensus_mode,
        provider_label=args.provider_label,
    )
    save_benchmark_result(result, output_path)
    print_summary(result)
    if args.compare:
        baseline = json.loads(Path(args.compare).read_text(encoding="utf-8"))
        print(format_comparison_table(result, baseline))
    print(f"Saved benchmark report to {output_path}")
    failures = evaluate_quality_gates(result, args.min_f1, args.max_hallucination_rate)
    if failures:
        raise SystemExit("Benchmark quality gate failed: " + "; ".join(failures))


if __name__ == "__main__":
    main()
