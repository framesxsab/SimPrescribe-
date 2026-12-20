"""Deterministic cross-engine consensus and diff engine for PaddleOCR + Document-VLM."""

from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .config import settings
from .entity_linker import (
    are_lasa_confusion_pair,
    detect_duplicate_salts,
    extract_brand_stem,
    jaro_winkler_similarity,
    normalize_for_linking,
    normalized_salt_set,
    ocr_similarity,
)
from .inference import (
    DEFAULT_INSIGHT,
    build_insight,
    build_medication_record,
    canonicalize_medicine_name,
    extract_duration,
    extract_frequency,
    filter_junk_medications,
    find_medicine_match,
    is_junk_medication,
    normalize_dosage_value,
    normalize_duration_value,
    normalize_frequency_value,
    normalize_medication_type,
    title_case,
)
from .schemas import coerce_header_value
from .vision_client import VisionExtractionResult, extract_medications_with_vision

VALID_CONSENSUS_MODES = frozenset({"ocr_only", "dual_consensus", "vlm_fallback"})
DIFFABLE_FIELDS = ("name", "dosage", "frequency", "duration")

_OCR_ONLY_REASON = "Detected by OCR only (not confirmed by Vision model) — verify against the original prescription."
_VLM_ONLY_REASON = "Detected by Vision model only (missed by OCR) — verify against the original prescription."
_UNGROUNDED_VLM_REASON = (
    "Vision model proposed an ungrounded name not found in the reference lexicon or OCR text — "
    "demoted to review notes."
)
_GROUNDED_VLM_METHODS = frozenset({"exact", "alias", "fuzzy_ocr", "fuzzy_ground", "ambiguous_fuzzy"})


def normalize_consensus_mode(mode: str | None) -> str:
    cleaned = str(mode if mode is not None else settings.consensus_mode).strip().lower()
    if cleaned in VALID_CONSENSUS_MODES:
        return cleaned
    return "ocr_only"


def _normalize_vlm_frequency(raw_frequency: str, raw_line: str) -> str:
    freq_text = str(raw_frequency or "").strip()
    if not freq_text or freq_text.upper() == "N/A":
        if raw_line:
            return extract_frequency(raw_line)
        return "Refer to prescription"
    if re.search(r"\b(?:ac|bf|pc|af|od|bd|bid|tds|tid|qid|hs|qhs|sos|prn|stat|qod|q6h|q8h|q12h)\b", freq_text, re.IGNORECASE):
        extracted = extract_frequency(freq_text)
        if extracted != "Refer to prescription":
            return extracted
    normalized = normalize_frequency_value(freq_text)
    if normalized == "Refer to prescription" and raw_line:
        return extract_frequency(raw_line)
    return normalized


def _normalize_vlm_duration(raw_duration: str, raw_line: str) -> str:
    dur_text = str(raw_duration or "").strip()
    normalized = normalize_duration_value(dur_text)
    if normalized == "N/A" and raw_line:
        return extract_duration(raw_line)
    return normalized


def ground_vlm_medications(raw_vlm_meds: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ground raw VLM JSON items through entity_linker, LASA guard, and sig_compiler."""
    grounded: list[dict[str, Any]] = []
    for item in raw_vlm_meds:
        if not isinstance(item, Mapping):
            continue
        raw_name = str(item.get("name") or "").strip()
        if not raw_name or is_junk_medication(raw_name):
            continue

        raw_line = str(item.get("raw_line") or item.get("raw_segment") or "").strip()
        candidate_name = canonicalize_medicine_name(raw_name)
        if is_junk_medication(candidate_name):
            continue

        raw_type = str(item.get("type") or "Medication").strip()
        med_type = normalize_medication_type(raw_type, None)
        dosage = normalize_dosage_value(str(item.get("dosage") or "N/A"), med_type)
        frequency = _normalize_vlm_frequency(str(item.get("frequency") or ""), raw_line)
        duration = _normalize_vlm_duration(str(item.get("duration") or ""), raw_line)

        match = find_medicine_match(candidate_name, dosage=dosage, dosage_form=med_type)
        entry = match.entry if match else None
        resolved_name = candidate_name
        if match is not None and match.method in {"fuzzy_ocr", "fuzzy_ground"} and match.matched_stem:
            resolved_name = title_case(match.matched_stem)
        elif entry is not None and resolved_name == "Unknown medication":
            resolved_name = canonicalize_medicine_name(entry.name)

        resolved_type = med_type
        if entry and entry.dosage_form and resolved_type == "Medication":
            resolved_type = normalize_medication_type(entry.dosage_form, entry)

        category = entry.category.title() if entry and entry.category else "General"
        segment_text = raw_line or f"{resolved_name} {dosage} {frequency} {duration}".strip()
        insight = build_insight(entry, frequency, duration, resolved_type)

        record = build_medication_record(
            name=resolved_name,
            category=category,
            medication_type=resolved_type,
            dosage=dosage,
            frequency=frequency,
            duration=duration,
            insight=insight or DEFAULT_INSIGHT,
            entry=entry,
            match=match,
            include_optional=False,
            raw_extracted_name=raw_name,
            raw_segment=segment_text,
            source_line_indices=[],
            source_bboxes=[],
            ocr_line_confidence=None,
        )
        record["_entry_composition"] = entry.composition if entry else ""
        grounded.append(record)

    return filter_junk_medications(grounded)


def should_invoke_vision(
    *,
    consensus_mode: str,
    ocr_confidence: float | None,
    ocr_medications: Sequence[Mapping[str, Any]],
    raw_text: str = "",
    min_ocr_confidence: float | None = None,
) -> bool:
    """Decide whether to invoke the Document-VLM endpoint for the configured consensus mode."""
    mode = normalize_consensus_mode(consensus_mode)
    if mode == "ocr_only":
        return False
    if mode == "dual_consensus":
        return True

    threshold = float(min_ocr_confidence if min_ocr_confidence is not None else settings.min_ocr_confidence)
    if not str(raw_text or "").strip() or not ocr_medications:
        return True
    if ocr_confidence is None or float(ocr_confidence) < threshold:
        return True

    for med in ocr_medications:
        if str(med.get("match_method") or "") != "exact":
            return True
        line_conf = med.get("ocr_line_confidence")
        if line_conf is not None and float(line_conf) < threshold:
            return True
    return False


def _canonical_salts_for_med(med: Mapping[str, Any]) -> frozenset[str]:
    comp = str(med.get("composition") or med.get("_entry_composition") or "").strip()
    return normalized_salt_set(comp)


def _token_overlap(a: str, b: str) -> float:
    t1 = set(normalize_for_linking(a).split())
    t2 = set(normalize_for_linking(b).split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / max(len(t1 | t2), 1)


def _alignment_score(
    ocr_med: Mapping[str, Any],
    vlm_med: Mapping[str, Any],
    *,
    o_idx: int = 0,
    v_idx: int = 0,
) -> float:
    ocr_stem = extract_brand_stem(str(ocr_med.get("name") or ""))
    vlm_stem = extract_brand_stem(str(vlm_med.get("name") or ""))
    if ocr_stem and vlm_stem and ocr_stem == vlm_stem:
        return 3.0

    ocr_salts = _canonical_salts_for_med(ocr_med)
    vlm_salts = _canonical_salts_for_med(vlm_med)
    if ocr_salts and vlm_salts and ocr_salts == vlm_salts:
        return 2.0

    # Never fuzzy-merge known LASA confusion pairs or two distinct exact-matched drugs with different salts.
    ocr_method = str(ocr_med.get("match_method") or "")
    vlm_method = str(vlm_med.get("match_method") or "")
    if ocr_stem and vlm_stem and are_lasa_confusion_pair(ocr_stem, vlm_stem):
        return 0.0
    if ocr_method == "exact" and vlm_method == "exact" and ocr_salts and vlm_salts and ocr_salts != vlm_salts:
        return 0.0

    pos_gap = abs(o_idx - v_idx)
    pos_bonus = 0.08 if pos_gap == 0 else (0.04 if pos_gap == 1 else 0.0)

    stem_pairs: list[tuple[str, str]] = []
    if ocr_stem and vlm_stem:
        stem_pairs.append((ocr_stem, vlm_stem))
    raw_ocr_stem = extract_brand_stem(str(ocr_med.get("raw_extracted_name") or ""))
    raw_vlm_stem = extract_brand_stem(str(vlm_med.get("raw_extracted_name") or ""))
    if raw_ocr_stem and raw_vlm_stem and (raw_ocr_stem, raw_vlm_stem) not in stem_pairs:
        stem_pairs.append((raw_ocr_stem, raw_vlm_stem))
    if ocr_stem and raw_vlm_stem and (ocr_stem, raw_vlm_stem) not in stem_pairs:
        stem_pairs.append((ocr_stem, raw_vlm_stem))
    if raw_ocr_stem and vlm_stem and (raw_ocr_stem, vlm_stem) not in stem_pairs:
        stem_pairs.append((raw_ocr_stem, vlm_stem))

    best_fuzzy = 0.0
    both_exact_different = ocr_method == "exact" and vlm_method == "exact"
    for s1, s2 in stem_pairs:
        if are_lasa_confusion_pair(s1, s2):
            continue
        sim = ocr_similarity(s1, s2)
        jw = jaro_winkler_similarity(s1, s2)
        tok = _token_overlap(s1, s2)
        if sim >= 0.72 or tok >= 0.60:
            best_fuzzy = max(best_fuzzy, 1.0 + max(sim, tok) + pos_bonus)
        elif (
            not both_exact_different
            and min(len(s1), len(s2)) >= 5
            and ((sim >= 0.60 and jw >= 0.74) or (sim >= 0.68 and jw >= 0.85))
        ):
            # Merge OCR vs. VLM cursive near-misses (e.g. Neyroxew/Nexxoxen, Desolo?/Desolen)
            # into a single conflict row instead of emitting duplicate rows.
            best_fuzzy = max(best_fuzzy, 1.0 + (0.5 * (sim + jw)) + pos_bonus)
    return best_fuzzy


def _normalized_field_for_diff(field: str, value: Any) -> str:
    text = str(value or "").strip()
    if field == "name":
        return extract_brand_stem(text) or normalize_for_linking(text)
    if field == "dosage":
        cleaned = re.sub(r"\s+", "", text.lower())
        return "" if cleaned in {"", "n/a", "na"} else cleaned
    if field == "frequency":
        cleaned = normalize_for_linking(text)
        return "" if cleaned in {"", "refer to prescription", "n a", "na"} else cleaned
    if field == "duration":
        cleaned = normalize_for_linking(text)
        return "" if cleaned in {"", "n a", "na"} else cleaned
    return normalize_for_linking(text)


def _compute_field_diff(ocr_med: Mapping[str, Any], vlm_med: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    diff: dict[str, dict[str, str]] = {}
    for field in DIFFABLE_FIELDS:
        ocr_raw = str(ocr_med.get(field) or "").strip()
        vlm_raw = str(vlm_med.get(field) or "").strip()
        if _normalized_field_for_diff(field, ocr_raw) != _normalized_field_for_diff(field, vlm_raw):
            diff[field] = {"ocr": ocr_raw or "N/A", "vlm": vlm_raw or "N/A"}
    return diff


def _append_reason(med: dict[str, Any], reason: str) -> None:
    reasons = list(med.get("review_reasons") or [])
    if reason not in reasons:
        reasons.append(reason)
    med["review_reasons"] = reasons


def _union_lasa_risk(primary: dict[str, Any], secondary: Mapping[str, Any]) -> None:
    if not secondary.get("lasa_risk"):
        return
    primary["lasa_risk"] = True
    existing = list(primary.get("lasa_neighbors") or [])
    seen = {str(item.get("name") or "").lower() for item in existing if isinstance(item, Mapping)}
    for neighbor in secondary.get("lasa_neighbors") or []:
        if isinstance(neighbor, Mapping):
            name = str(neighbor.get("name") or "")
            if name.lower() not in seen:
                seen.add(name.lower())
                existing.append(dict(neighbor))
    primary["lasa_neighbors"] = existing
    for reason in secondary.get("review_reasons") or []:
        if str(reason).startswith("Look-alike/sound-alike"):
            _append_reason(primary, str(reason))


def _has_ocr_text_overlap(vlm_med: Mapping[str, Any], ocr_raw_text: str) -> bool:
    norm_ocr = normalize_for_linking(str(ocr_raw_text or ""))
    if not norm_ocr:
        return False
    padded_ocr = f" {norm_ocr} "
    ocr_tokens = {tok for tok in norm_ocr.split() if len(tok) >= 4}
    for key in ("name", "raw_extracted_name"):
        stem = extract_brand_stem(str(vlm_med.get(key) or "")) or normalize_for_linking(str(vlm_med.get(key) or ""))
        if not stem or len(stem.replace(" ", "")) < 4:
            continue
        if f" {stem} " in padded_ocr:
            return True
        if any(tok in ocr_tokens for tok in stem.split() if len(tok) >= 4):
            return True
    return False


def _is_vlm_medication_grounded(vlm_med: Mapping[str, Any]) -> bool:
    method = str(vlm_med.get("match_method") or "").strip().lower()
    if method in _GROUNDED_VLM_METHODS:
        return True
    return bool(str(vlm_med.get("composition") or "").strip() or vlm_med.get("dataset_match"))


def reconcile_medications(
    ocr_medications: Sequence[Mapping[str, Any]],
    vlm_medications: Sequence[Mapping[str, Any]] | None,
    *,
    mode: str,
    vision_used: bool,
    vision_latency_ms: float = 0.0,
    existing_warnings: Sequence[str] = (),
    vision_warning: str | None = None,
    ocr_raw_text: str = "",
) -> dict[str, Any]:
    """Fuse grounded Path A (PaddleOCR) and Path B (Document-VLM) medication records."""
    resolved_mode = normalize_consensus_mode(mode)
    warnings = [str(w) for w in existing_warnings if str(w).strip()]
    if vision_warning and vision_warning not in warnings:
        warnings.append(vision_warning)

    if not vision_used or resolved_mode == "ocr_only":
        reconciled: list[dict[str, Any]] = []
        fallback_compositions: list[str] = []
        for med in ocr_medications:
            item = deepcopy(dict(med))
            fallback_compositions.append(str(item.pop("_entry_composition", "") or ""))
            item["consensus_status"] = "single_engine"
            item["consensus_diff"] = {}
            item["consensus_sources"] = ["ocr"]
            reconciled.append(item)

        duplicate_salts, duplicate_salt_warnings = detect_duplicate_salts(
            reconciled,
            fallback_compositions=fallback_compositions,
        )
        return {
            "medications": reconciled,
            "duplicate_salts": duplicate_salts,
            "duplicate_salt_warnings": duplicate_salt_warnings,
            "warnings": warnings,
            "consensus": {
                "mode": resolved_mode,
                "vision_used": False,
                "agreed_count": 0,
                "conflict_count": 0,
                "ocr_only_count": len(reconciled) if resolved_mode != "ocr_only" else 0,
                "vlm_only_count": 0,
                "suppressed_vlm_ungrounded_count": 0,
                "suppressed_vlm_ungrounded": [],
                "vision_latency_ms": round(float(vision_latency_ms or 0.0), 2),
            },
        }

    ocr_items = [deepcopy(dict(med)) for med in ocr_medications]
    vlm_raw_list = list(vlm_medications or [])
    # Ground raw VLM items unless callers already passed grounded records with sig/match_method.
    if vlm_raw_list and all("match_method" in item and "sig" in item for item in vlm_raw_list):
        vlm_items = [deepcopy(dict(med)) for med in vlm_raw_list]
    else:
        vlm_items = ground_vlm_medications(vlm_raw_list)

    pair_candidates: list[tuple[float, int, int]] = []
    for o_idx, o_med in enumerate(ocr_items):
        for v_idx, v_med in enumerate(vlm_items):
            score = _alignment_score(o_med, v_med, o_idx=o_idx, v_idx=v_idx)
            if score > 0.0:
                pair_candidates.append((score, o_idx, v_idx))
    pair_candidates.sort(key=lambda row: (-row[0], row[1], row[2]))

    matched_ocr: dict[int, int] = {}
    used_vlm: set[int] = set()
    for _score, o_idx, v_idx in pair_candidates:
        if o_idx in matched_ocr or v_idx in used_vlm:
            continue
        matched_ocr[o_idx] = v_idx
        used_vlm.add(v_idx)

    agreed_count = 0
    conflict_count = 0
    ocr_only_count = 0
    vlm_only_count = 0
    suppressed_vlm_ungrounded: list[dict[str, str]] = []
    reconciled_records: list[dict[str, Any]] = []
    fallback_compositions = []

    for o_idx, ocr_med in enumerate(ocr_items):
        comp_hint = str(ocr_med.pop("_entry_composition", "") or "")
        v_idx = matched_ocr.get(o_idx)
        if v_idx is not None:
            vlm_med = vlm_items[v_idx]
            vlm_comp_hint = str(vlm_med.pop("_entry_composition", "") or "")
            if not comp_hint and vlm_comp_hint:
                comp_hint = vlm_comp_hint
            _union_lasa_risk(ocr_med, vlm_med)
            diff = _compute_field_diff(ocr_med, vlm_med)
            if diff:
                conflict_count += 1
                ocr_med["consensus_status"] = "conflict"
                ocr_med["consensus_diff"] = diff
                ocr_med["consensus_sources"] = ["ocr", "vlm"]
                ocr_med["requires_review"] = True
                fields_label = ", ".join(diff.keys())
                _append_reason(
                    ocr_med,
                    f"OCR and Vision models disagreed on {fields_label} — verify against the original prescription.",
                )
            else:
                agreed_count += 1
                ocr_med["consensus_status"] = "agreed"
                ocr_med["consensus_diff"] = {}
                ocr_med["consensus_sources"] = ["ocr", "vlm"]
        else:
            ocr_only_count += 1
            ocr_med["consensus_status"] = "ocr_only"
            ocr_med["consensus_diff"] = {}
            ocr_med["consensus_sources"] = ["ocr"]
            ocr_med["requires_review"] = True
            _append_reason(ocr_med, _OCR_ONLY_REASON)

        fallback_compositions.append(comp_hint)
        reconciled_records.append(ocr_med)

    for v_idx, vlm_med in enumerate(vlm_items):
        if v_idx in used_vlm:
            continue
        comp_hint = str(vlm_med.pop("_entry_composition", "") or "")
        if not _is_vlm_medication_grounded(vlm_med) and not _has_ocr_text_overlap(vlm_med, ocr_raw_text):
            display_name = str(vlm_med.get("name") or vlm_med.get("raw_extracted_name") or "").strip() or "Unknown"
            suppressed_vlm_ungrounded.append({
                "name": display_name,
                "raw_extracted_name": str(vlm_med.get("raw_extracted_name") or display_name).strip(),
                "type": str(vlm_med.get("type") or "Medication").strip() or "Medication",
                "dosage": str(vlm_med.get("dosage") or "N/A").strip() or "N/A",
                "frequency": str(vlm_med.get("frequency") or "Refer to prescription").strip() or "Refer to prescription",
                "duration": str(vlm_med.get("duration") or "N/A").strip() or "N/A",
                "reason": _UNGROUNDED_VLM_REASON,
            })
            note = (
                f"Unverified Vision-only hint withheld from medication list: '{display_name}' "
                "(not found in reference lexicon or OCR text) — verify against the original prescription."
            )
            if note not in warnings:
                warnings.append(note)
            continue
        vlm_only_count += 1
        vlm_med["consensus_status"] = "vlm_only"
        vlm_med["consensus_diff"] = {}
        vlm_med["consensus_sources"] = ["vlm"]
        vlm_med["requires_review"] = True
        _append_reason(vlm_med, _VLM_ONLY_REASON)
        fallback_compositions.append(comp_hint)
        reconciled_records.append(vlm_med)

    duplicate_salts, duplicate_salt_warnings = detect_duplicate_salts(
        reconciled_records,
        fallback_compositions=fallback_compositions,
    )
    return {
        "medications": reconciled_records,
        "duplicate_salts": duplicate_salts,
        "duplicate_salt_warnings": duplicate_salt_warnings,
        "warnings": warnings,
        "consensus": {
            "mode": resolved_mode,
            "vision_used": True,
            "agreed_count": agreed_count,
            "conflict_count": conflict_count,
            "ocr_only_count": ocr_only_count,
            "vlm_only_count": vlm_only_count,
            "suppressed_vlm_ungrounded_count": len(suppressed_vlm_ungrounded),
            "suppressed_vlm_ungrounded": suppressed_vlm_ungrounded,
            "vision_latency_ms": round(float(vision_latency_ms or 0.0), 2),
        },
    }


def _merge_header_field(ocr_val: Any, vlm_val: Any) -> str:
    primary = coerce_header_value(ocr_val)
    if primary != "N/A":
        return primary
    return coerce_header_value(vlm_val)


def run_consensus_pipeline(
    *,
    ocr_parsed: Mapping[str, Any],
    file_path: Path | None = None,
    image_bgr: np.ndarray | None = None,
    ocr_confidence: float | None = None,
    raw_text: str = "",
    consensus_mode: str | None = None,
    vision_extractor: Callable[..., VisionExtractionResult] | None = None,
) -> dict[str, Any]:
    """Run Path B Vision extraction when warranted and fuse with Path A OCR extraction."""
    mode = normalize_consensus_mode(consensus_mode)
    ocr_meds = list(ocr_parsed.get("medications") or [])
    ocr_pipeline = dict(ocr_parsed.get("pipeline") or {})
    existing_warnings = list(ocr_pipeline.get("warnings") or [])

    invoke = should_invoke_vision(
        consensus_mode=mode,
        ocr_confidence=ocr_confidence,
        ocr_medications=ocr_meds,
        raw_text=raw_text,
    )

    vision_res = VisionExtractionResult()
    if invoke:
        extractor = vision_extractor or extract_medications_with_vision
        vision_res = extractor(file_path=file_path, image_bgr=image_bgr)

    reconciled = reconcile_medications(
        ocr_meds,
        vision_res.medications if vision_res.used else None,
        mode=mode,
        vision_used=vision_res.used,
        vision_latency_ms=vision_res.latency_ms,
        existing_warnings=existing_warnings,
        vision_warning=vision_res.warning,
        ocr_raw_text=raw_text,
    )

    pipeline = dict(ocr_pipeline)
    pipeline["warnings"] = reconciled["warnings"]
    pipeline["human_review_required"] = True
    pipeline["consensus"] = reconciled["consensus"]
    if vision_res.error_code and not vision_res.used:
        pipeline["vision_error_code"] = vision_res.error_code
    if reconciled["duplicate_salts"]:
        pipeline["duplicate_salts"] = reconciled["duplicate_salts"]
    else:
        pipeline.pop("duplicate_salts", None)
    if reconciled["duplicate_salt_warnings"]:
        pipeline["duplicate_salt_warnings"] = reconciled["duplicate_salt_warnings"]
    else:
        pipeline.pop("duplicate_salt_warnings", None)

    return {
        "patient_name": _merge_header_field(ocr_parsed.get("patient_name"), vision_res.patient_name),
        "doctor_name": _merge_header_field(ocr_parsed.get("doctor_name"), vision_res.doctor_name),
        "date": _merge_header_field(ocr_parsed.get("date"), vision_res.date),
        "medications": reconciled["medications"],
        "duplicate_salts": reconciled["duplicate_salts"],
        "duplicate_salt_warnings": reconciled["duplicate_salt_warnings"],
        "pipeline": pipeline,
    }
