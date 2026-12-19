import csv
import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Mapping, Sequence

import httpx

from .config import settings
from .entity_linker import (
    check_lasa_risk,
    detect_duplicate_salts,
    link_medication_candidate,
)
from .schemas import build_pipeline_metadata, coerce_extraction_result, empty_extraction_result
from .sig_compiler import _extract_numeric_slots, _parse_duration_days, compile_sig

logger = logging.getLogger(__name__)
_lexicon_lock = Lock()
_optional_reference_lock = Lock()
_persistent_index_lock = Lock()

DEFAULT_INSIGHT = "Use this medication exactly as prescribed and confirm unclear instructions with your clinician."

FORM_MAP = {
    "tab": "tablet",
    "tabs": "tablet",
    "tablet": "tablet",
    "cap": "capsule",
    "caps": "capsule",
    "capsule": "capsule",
    "syp": "syrup",
    "syr": "syrup",
    "syrup": "syrup",
    "susp": "suspension",
    "suspension": "suspension",
    "inj": "injection",
    "injection": "injection",
    "tr": "tincture",
    "tinct": "tincture",
    "tincture": "tincture",
    "sol": "solution",
    "solution": "solution",
    "soluton": "solution",
    "elix": "elixir",
    "elixir": "elixir",
    "lot": "lotion",
    "lotion": "lotion",
    "cream": "cream",
    "ointment": "ointment",
    "drops": "drops",
    "eye drops": "eye drops",
    "inhaler": "inhaler",
    "rotacap": "capsule",
}

FORM_PATTERN = r"tab(?:s)?|tablet|cap(?:s)?|capsule|syp|syr|syrup|susp|suspension|inj|injection|tr|tinct(?:ure)?|sol(?:uton|ution)?|elix(?:ir)?|lot(?:ion)?|cream|ointment|eye\s+drops|drops|inhaler|rotacap"

FREQUENCY_MAP = {
    "od": "once daily",
    "bd": "twice daily",
    "bid": "twice daily",
    "tds": "three times daily",
    "tid": "three times daily",
    "qid": "four times daily",
    "hs": "at bedtime",
    "qhs": "at bedtime",
    "sos": "as needed",
    "prn": "as needed",
    "stat": "immediately",
    "qod": "alternate days",
    "q6h": "four times daily",
    "q8h": "three times daily",
    "q12h": "twice daily",
}

MEAL_MAP = {
    "ac": "before food",
    "bf": "before food",
    "pc": "after food",
    "af": "after food",
}

STOP_TOKENS = set(FREQUENCY_MAP) | set(MEAL_MAP) | {
    "x",
    "for",
    "days",
    "day",
    "wk",
    "wks",
    "week",
    "weeks",
    "month",
    "months",
    "alt",
    "morning",
    "night",
    "empty",
    "stomach",
    "with",
}

GENERIC_NAME_TOKENS = set(FORM_MAP) | {
    "medicine",
    "medication",
    "oral",
    "strip",
    "vial",
    "bottle",
    "pack",
    "of",
}


@dataclass(frozen=True)
class MedicineEntry:
    name: str
    composition: str
    category: str
    dosage_form: str
    manufacturer: str
    pack_size: str
    therapeutic_class: str
    chemical_class: str
    action_class: str
    substitutes: tuple[str, ...]
    uses: tuple[str, ...]
    side_effects: tuple[str, ...]
    sources: tuple[str, ...]


@dataclass(frozen=True)
class MedicineMatch:
    entry: MedicineEntry | None
    confidence: float
    method: str
    matched_alias: str
    matched_stem: str = ""
    suggestions: tuple[dict[str, Any], ...] = ()


_DOSING_CONTINUATION_EXTRA = {
    "and", "or", "with", "daily", "once", "twice", "thrice",
    "bedtime", "food", "meal", "meals", "before", "after", "only",
}


def _preprocess_ocr_segment(segment: str) -> str:
    text = str(segment or "").strip()
    text = re.sub(r"^\s*(?:\d{1,2}[.)]\s+|[-*•]+\s+)", "", text)
    # Split glued form prefixes (e.g. TabMetformin -> Tab Metformin) and glued strengths (Metformin500mg -> Metformin 500 mg).
    text = re.sub(rf"(?i)^({FORM_PATTERN})(?=[A-Z][a-z]|[a-z]{{3,}})", r"\1 ", text)
    text = re.sub(
        r"(\d+(?:\.\d+)?)\s*(mg|ml|mcg|g)\s*(OD|BD|BID|TID|TDS|QID|HS|SOS|STAT|PRN|AC|PC)\b",
        r"\1 \2 \3",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(
        r"\b(OD|BD|BID|TID|TDS|QID|HS|SOS|STAT|PRN|AC|PC)[x×](?=\s*\d)",
        r"\1 x ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"(?<=[A-Za-z])(\d+(?:\.\d+)?)(mg|ml|mcg|g)\b", r" \1 \2", text, flags=re.IGNORECASE)
    text = re.sub(r"(?<=[A-Za-z])(?=\d+(?:\.\d+)?\s*(?:mg|ml|mcg|g|iu|me)\b)", " ", text, flags=re.IGNORECASE)

    # Fix OCR O/o and I/l confusions inside strength tokens (e.g. 65O mg -> 650 mg, 5OO mg -> 500 mg).
    def _fix_strength_digits(match: re.Match[str]) -> str:
        raw_num, unit = match.group(1), match.group(2)
        if not any(ch.isdigit() for ch in raw_num) or not any(ch in "OoIl" for ch in raw_num):
            return match.group(0)
        fixed = raw_num.replace("O", "0").replace("o", "0").replace("I", "1").replace("l", "1")
        return f"{fixed} {unit}"

    text = re.sub(r"\b([0-9OoIl]{1,4})\s*(mg|ml|mcg|g|me)\b", _fix_strength_digits, text, flags=re.IGNORECASE)

    # Fix OCR confusions inside 0-1-0 timing patterns (e.g. l-0-1 -> 1-0-1, 1–0–1 -> 1-0-1).
    def _fix_timing(match: re.Match[str]) -> str:
        table = str.maketrans("OoIl", "0011")
        return f"{match.group(1).translate(table)}-{match.group(2).translate(table)}-{match.group(3).translate(table)}"

    text = re.sub(r"\b([01OoIl])\s*[-–—]\s*([01OoIl])\s*[-–—]\s*([01OoIl])\b", _fix_timing, text)
    return re.sub(r"\s+", " ", text).strip()


def _is_dosing_continuation(segment: str) -> bool:
    cleaned = _preprocess_ocr_segment(segment)
    if not cleaned:
        return False
    tokens = re.split(r"\s+", cleaned.lower())
    allowed = STOP_TOKENS | set(FORM_MAP) | _DOSING_CONTINUATION_EXTRA
    has_dosing_signal = False
    for token in tokens:
        norm = normalize_text(token)
        if not norm:
            continue
        if (
            norm in allowed
            or re.fullmatch(r"\d+(?:d|w|wk|wks|day|days|week|weeks|month|months)?", norm)
            or re.fullmatch(r"\d{1,2}/7", token)
            or _extract_numeric_slots(token) is not None
        ):
            if norm in STOP_TOKENS or re.fullmatch(r"\d{1,2}/7", token) or _extract_numeric_slots(token) is not None:
                has_dosing_signal = True
            continue
        return False
    return has_dosing_signal


def _is_junk_line(segment: str) -> bool:
    cleaned = _preprocess_ocr_segment(segment)
    if not cleaned:
        return True
    if re.search(
        r"(?i)\b(?:opd|ipd|uhid|mrn|token|counter|gst|gstin|bill\s*no|consultation\s*fee|hba1c|fbs|ppbs|rbs|cbc|lft|kft|lipid\s*profile|mmhg|mg/dl|spo2|investigations?|steam\s+inhalation|gargles?|oral\s+fluids|voice\s+rest|helpline|referred\s+from|allergies|medico-legal|digitally\s+signed|not\s+valid)\b",
        cleaned,
    ):
        return True
    if re.search(r"(?i)^(?:gm\s+or\s+ml|lot\s+no)\b", cleaned):
        return True
    if re.search(r"(?i)(?:^|[\s.])dr\.[a-z]", cleaned):
        return True
    if re.search(r"(?i)^(?:bp|pr|hr|rr|temp|wt|ht)\s*[:=]", cleaned):
        return True
    if re.search(r"(?i)^(?:review|follow\s*up)\s+(?:with|after)\b", cleaned):
        return True
    return False


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", value.lower())).strip()


def title_case(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().title()


def canonicalize_medicine_name(value: str) -> str:
    tokens = [token for token in re.split(r"\s+", str(value or "").strip()) if token]
    while tokens:
        normalized = normalize_text(tokens[-1])
        if not normalized:
            tokens.pop()
            continue
        if normalized in GENERIC_NAME_TOKENS or re.fullmatch(r"\d+(?:\.\d+)?(?:mg|ml|mcg|g|me)?", normalized):
            tokens.pop()
            continue
        break
    cleaned = " ".join(tokens)
    return title_case(cleaned or str(value or "").strip())


def extract_candidate_name(segment: str) -> str:
    cleaned_segment = _preprocess_ocr_segment(segment)
    tokens: list[str] = []
    for token in re.split(r"\s+", cleaned_segment):
        if _extract_numeric_slots(token) is not None:
            break
        normalized = normalize_text(token)
        if not normalized:
            continue
        if normalized in FORM_MAP or normalized in STOP_TOKENS or normalized in {"mg", "ml", "mcg", "g", "me", "iu"}:
            if tokens and (normalized in STOP_TOKENS or normalized in {"mg", "ml", "mcg", "g", "me", "iu"}):
                break
            continue
        if re.fullmatch(r"\d+/\d+", token.strip()):
            num_a, num_b = token.strip().split("/", 1)
            if int(num_b) == 7:
                break
            if tokens and (int(num_a) >= 10 or int(num_b) >= 10):
                tokens.append(token)
                if len(tokens) == 3:
                    break
                continue
            if tokens:
                break
            continue
        if re.fullmatch(r"\d+(?:mg|ml|mcg|g|me|d|w|wk|wks|day|days|week|weeks|month|months)?", normalized):
            break
        if re.fullmatch(r"[01]-[01]-[01]", normalized):
            break
        tokens.append(token)
        if len(tokens) == 3:
            break
    return canonicalize_medicine_name(" ".join(tokens)) if tokens else "Unknown medication"


def build_match_candidates(value: str) -> list[str]:
    stripped = re.sub(
        r"(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])(?:\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl]))?",
        " ",
        _preprocess_ocr_segment(value),
    )
    stripped = re.sub(r"(?<!\d)[0-9OoIl]\.[0-9OoIl]\.[0-9OoIl](?:\.[0-9OoIl])?(?!\d)", " ", stripped)
    normalized = normalize_text(stripped)
    if not normalized:
        return []

    tokens = [
        token
        for token in normalized.split()
        if token not in FORM_MAP
        and token not in STOP_TOKENS
        and token not in {"mg", "ml", "mcg", "g", "me", "iu"}
        and not re.fullmatch(r"\d+(?:mg|ml|mcg|g|me|d|w|wk|wks|day|days|week|weeks|month|months)?", token)
        and not re.fullmatch(r"[01]-[01]-[01]", token)
    ]
    if not tokens:
        return []

    candidates: list[str] = []
    max_size = min(4, len(tokens))
    for size in range(max_size, 0, -1):
        candidate = " ".join(tokens[:size])
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates


def compact_composition(*parts: str) -> str:
    filtered = [part.strip() for part in parts if part and part.strip()]
    return " + ".join(filtered)


def clean_value(value: str | None) -> str:
    text = str(value or "").strip()
    if not text or text.upper() == "NA":
        return ""
    if " " not in text and "\t" not in text and "\n" not in text and "\r" not in text:
        return text
    return re.sub(r"\s+", " ", text)


def collect_series(row: dict[str, Any], prefix: str, limit: int) -> tuple[str, ...]:
    values: list[str] = []
    for index in range(limit):
        raw = row.get(f"{prefix}{index}")
        if not raw:
            continue
        value = clean_value(raw)
        if value and value not in values:
            values.append(value)
    return tuple(values)


def merge_entries(existing: MedicineEntry | None, incoming: MedicineEntry) -> MedicineEntry:
    if existing is None:
        return incoming

    def pick(current: str, new: str) -> str:
        return current or new

    def merge_tuple(current: tuple[str, ...], new: tuple[str, ...]) -> tuple[str, ...]:
        merged = list(current)
        for item in new:
            if item and item not in merged:
                merged.append(item)
        return tuple(merged)

    return MedicineEntry(
        name=pick(existing.name, incoming.name),
        composition=pick(existing.composition, incoming.composition),
        category=pick(existing.category, incoming.category),
        dosage_form=pick(existing.dosage_form, incoming.dosage_form),
        manufacturer=pick(existing.manufacturer, incoming.manufacturer),
        pack_size=pick(existing.pack_size, incoming.pack_size),
        therapeutic_class=pick(existing.therapeutic_class, incoming.therapeutic_class),
        chemical_class=pick(existing.chemical_class, incoming.chemical_class),
        action_class=pick(existing.action_class, incoming.action_class),
        substitutes=merge_tuple(existing.substitutes, incoming.substitutes),
        uses=merge_tuple(existing.uses, incoming.uses),
        side_effects=merge_tuple(existing.side_effects, incoming.side_effects),
        sources=merge_tuple(existing.sources, incoming.sources),
    )


def _dataset_rows(path: Path):
    if path.exists():
        with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
            yield from csv.DictReader(handle)


@lru_cache(maxsize=1)
def _load_medicine_lexicon() -> dict[str, MedicineEntry]:
    alias_to_key: dict[str, str] = {}
    entries: dict[str, MedicineEntry] = {}
    normalized_cache: dict[str, str] = {}

    def normalize_cached(value: str) -> str:
        key = str(value)
        try:
            return normalized_cache[key]
        except KeyError:
            normalized = normalize_text(value)
            normalized_cache[key] = normalized
            return normalized

    def add_alias(alias: str, key: str) -> None:
        normalized = normalize_cached(alias)
        if normalized and normalized not in alias_to_key:
            alias_to_key[normalized] = key

    def upsert_entry(entry: MedicineEntry) -> str:
        key = normalize_cached(entry.name)
        if not key:
            return ""
        entries[key] = merge_entries(entries.get(key), entry)
        return key

    for row in _dataset_rows(settings.india_medicine_dataset):
        name = clean_value(row.get("name"))
        if not name:
            continue
        dosage_form = clean_value(row.get("pack_size_label")) or clean_value(row.get("type")) or "Medication"
        composition = compact_composition(
            clean_value(row.get("short_composition1")),
            clean_value(row.get("short_composition2")),
        )
        entry = MedicineEntry(
            name=name,
            composition=composition,
            category=clean_value(row.get("type")) or "General",
            dosage_form=dosage_form,
            manufacturer=clean_value(row.get("manufacturer_name")),
            pack_size=clean_value(row.get("pack_size_label")),
            therapeutic_class="",
            chemical_class="",
            action_class="",
            substitutes=(),
            uses=(),
            side_effects=(),
            sources=("India Medicines Dataset",),
        )
        key = upsert_entry(entry)
        if not key:
            continue
        add_alias(name, key)

        short_alias = re.sub(r"\b(tablet|capsule|syrup|cream|suspension|injection|oral suspension)\b", "", name, flags=re.IGNORECASE).strip()
        add_alias(short_alias, key)

    for row in _dataset_rows(settings.medicine_database_dataset):
        name = clean_value(row.get("name"))
        if not name:
            continue
        entry = MedicineEntry(
            name=title_case(name),
            composition="",
            category=clean_value(row.get("Therapeutic Class")) or "General",
            dosage_form="Medication",
            manufacturer="",
            pack_size="",
            therapeutic_class=clean_value(row.get("Therapeutic Class")),
            chemical_class=clean_value(row.get("Chemical Class")),
            action_class=clean_value(row.get("Action Class")),
            substitutes=(),
            uses=(),
            side_effects=(),
            sources=("Medicine Database",),
        )
        key = upsert_entry(entry)
        if not key:
            continue
        add_alias(name, key)
        for substitute_key in ("substitute0", "substitute1", "substitute2", "substitute3", "substitute4"):
            add_alias(clean_value(row.get(substitute_key)), key)

    return {alias: entries[key] for alias, key in alias_to_key.items() if key in entries}


def load_medicine_lexicon() -> dict[str, MedicineEntry]:
    with _lexicon_lock:
        try:
            return _load_medicine_lexicon()
        except Exception:
            logger.warning("Medicine lexicon failed to load; error_code=LEXICON_FAILED")
            return {}


OPTIONAL_REFERENCE_FIELDS = ("substitutes", "uses", "side_effects")
_optional_reference_warning_sent = False


def _warn_optional_reference_unavailable() -> None:
    global _optional_reference_warning_sent
    with _optional_reference_lock:
        if _optional_reference_warning_sent:
            return
        _optional_reference_warning_sent = True
    logger.warning(
        "Optional medicine reference information is unavailable; "
        "error_code=OPTIONAL_REFERENCE_INDEX_UNAVAILABLE"
    )


def _merge_optional_reference_fields(
    entry: MedicineEntry,
    optional: dict[str, Any] | None,
) -> MedicineEntry:
    if not optional:
        return entry
    return merge_entries(entry, MedicineEntry(
        name=entry.name, composition="", category="", dosage_form="", manufacturer="", pack_size="",
        therapeutic_class="", chemical_class="", action_class="",
        substitutes=tuple(optional.get("substitutes") or ()),
        uses=tuple(optional.get("uses") or ()),
        side_effects=tuple(optional.get("side_effects") or ()),
        sources=(),
    ))


def load_optional_reference_fields(medicine_name: str) -> dict[str, Any] | None:
    from .lexicon_index import load_current_optional_index

    try:
        index = load_current_optional_index()
        if index is None:
            _warn_optional_reference_unavailable()
            return None
        return index.lookup(normalize_text(str(medicine_name or ""))) or {
            "substitutes": (),
            "uses": (),
            "side_effects": (),
            "provenance": (),
        }
    except Exception:
        _warn_optional_reference_unavailable()
        return None


def hydrate_medicine_entry(entry: MedicineEntry | None) -> MedicineEntry | None:
    if entry is None or any(getattr(entry, field) for field in OPTIONAL_REFERENCE_FIELDS):
        return entry
    optional = load_optional_reference_fields(entry.name)
    return _merge_optional_reference_fields(entry, optional)


def hydrate_medication_references(medications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from .lexicon_index import load_current_optional_index

    try:
        optional_index = load_current_optional_index()
    except Exception:
        optional_index = None
    references_unavailable = optional_index is None
    if references_unavailable:
        _warn_optional_reference_unavailable()

    for medication in medications:
        match = find_medicine_match(str(medication.get("name") or ""))
        entry = match.entry if match else None
        if reject_conflicting_references(medication, entry):
            continue
        if entry is not None and optional_index is not None:
            try:
                optional = optional_index.lookup(normalize_text(entry.name))
            except Exception:
                optional_index = None
                references_unavailable = True
                _warn_optional_reference_unavailable()
            else:
                entry = _merge_optional_reference_fields(entry, optional)
        reference = dataset_payload(entry, match, include_optional=False)
        for field in OPTIONAL_REFERENCE_FIELDS:
            if reference[field] and not medication.get(field):
                medication[field] = reference[field]
    if references_unavailable:
        for medication in medications:
            medication["optional_references_unavailable"] = True
    return medications


@lru_cache(maxsize=1)
def medicine_prefix_index() -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for alias in load_medicine_lexicon():
        grouped.setdefault(alias[:3], []).append(alias)
    return {prefix: tuple(aliases) for prefix, aliases in grouped.items()}


@lru_cache(maxsize=1)
def _load_persistent_lexicon_index():
    from .lexicon_index import default_index_path, open_current_index

    if settings.app_env.strip().lower() == "test":
        return None
    path = default_index_path()
    index = open_current_index(path)
    if index is None and path.exists():
        logger.warning("Required lexicon index is missing or stale; using CSV construction", extra={"error_code": "LEXICON_INDEX_STALE"})
    return index


def load_persistent_lexicon_index():
    with _persistent_index_lock:
        return _load_persistent_lexicon_index()


def _entry_from_index_row(row: dict[str, Any]) -> MedicineEntry:
    return MedicineEntry(
        name=str(row["name"]),
        composition=str(row["composition"]),
        category=str(row["category"]),
        dosage_form=str(row["dosage_form"]),
        manufacturer=str(row["manufacturer"]),
        pack_size=str(row["pack_size"]),
        therapeutic_class=str(row["therapeutic_class"]),
        chemical_class=str(row["chemical_class"]),
        action_class=str(row["action_class"]),
        substitutes=(),
        uses=(),
        side_effects=(),
        sources=tuple(row["sources"]),
    )


def _find_medicine_match_from_index(
    segment: str,
    index,
    *,
    dosage: str = "",
    dosage_form: str = "",
) -> MedicineMatch | None:
    candidates = build_match_candidates(segment)
    if not candidates:
        return None
    linked = link_medication_candidate(
        candidates,
        dosage=dosage,
        dosage_form=dosage_form,
        index=index,
    )
    if linked is None:
        return None
    entry_data = linked.get("entry_data")
    return MedicineMatch(
        _entry_from_index_row(entry_data) if entry_data is not None else None,
        float(linked["confidence"]),
        str(linked["method"]),
        str(linked["matched_alias"]),
        str(linked.get("matched_stem") or ""),
        tuple(linked.get("suggestions") or ()),
    )


def find_medicine_match(
    segment: str,
    *,
    dosage: str = "",
    dosage_form: str = "",
) -> MedicineMatch | None:
    if _is_junk_line(segment):
        return None
    persistent_index = load_persistent_lexicon_index()
    if persistent_index is not None:
        return _find_medicine_match_from_index(segment, persistent_index, dosage=dosage, dosage_form=dosage_form)
    lexicon = load_medicine_lexicon()
    if not lexicon:
        return None

    candidates = build_match_candidates(segment)
    if not candidates:
        return None

    linked = link_medication_candidate(
        candidates,
        dosage=dosage,
        dosage_form=dosage_form,
        lexicon=lexicon,
    )
    if linked is None:
        return None
    return MedicineMatch(
        linked.get("entry"),
        float(linked["confidence"]),
        str(linked["method"]),
        str(linked["matched_alias"]),
        str(linked.get("matched_stem") or ""),
        tuple(linked.get("suggestions") or ()),
    )


def find_best_medicine_match(segment: str) -> MedicineEntry | None:
    match = find_medicine_match(segment)
    return match.entry if match else None


def split_segments(raw_text: str) -> list[str]:
    normalized = raw_text.replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized).strip()
    if not normalized:
        return []

    chunks = [chunk.strip(" ,.-") for chunk in re.split(r"(?:\n+|;|•)", normalized) if chunk.strip(" ,.-")]
    if len(chunks) > 1:
        return chunks

    cleaned = re.sub(r"\s+", " ", normalized)
    chunks = re.split(
        rf"\s+(?=(?:[A-Z][A-Za-z0-9.+/-]*(?:\s+[A-Z0-9][A-Za-z0-9.+/-]*){{0,3}}\s+(?:{FORM_PATTERN})\b))",
        cleaned,
    )
    return [chunk.strip(" ,.-") for chunk in chunks if chunk.strip(" ,.-")]


def extract_form(segment: str) -> str:
    match = re.search(rf"\b({FORM_PATTERN})\b", segment, flags=re.IGNORECASE)
    if not match:
        return "Medication"
    key = re.sub(r"\s+", " ", match.group(1).lower()).strip()
    return FORM_MAP.get(key, "Medication").title()


def extract_dosage(segment: str, form: str) -> str:
    cleaned = _preprocess_ocr_segment(segment)
    ratio_match = re.search(r"\b(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*(mg|ml|mcg|g|me)\b", cleaned, flags=re.IGNORECASE)
    if ratio_match:
        unit = re.sub(r"(?i)me$", "mg", ratio_match.group(3))
        return f"{ratio_match.group(1)} {unit}"

    match = re.search(r"\b\d+(?:\.\d+)?\s?(?:mg|ml|mcg|g|me)\b", cleaned, flags=re.IGNORECASE)
    if match:
        value = match.group(0).replace("  ", " ")
        return re.sub(r"(?i)me$", "mg", value)

    # Avoid misreading slot patterns, hourly codes, or duration numbers ("30 days", "10/7") as bare mg strengths.
    without_slots = re.sub(
        r"(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl])(?:\s*[-–—]\s*(?:\d+/\d+|\d+(?:\.\d+)?|[0-9OoIl]))?",
        " ",
        cleaned,
    )
    without_slots = re.sub(r"(?<!\d)[0-9OoIl]\.[0-9OoIl]\.[0-9OoIl](?:\.[0-9OoIl])?(?!\d)", " ", without_slots)
    without_slots = re.sub(r"\bq(?:6|8|12)h\b", " ", without_slots, flags=re.IGNORECASE)
    without_durations = re.sub(
        r"\b\d+\s*/\s*7\b|\b\d+\s*(?:d|day|days|w|wk|wks|week|weeks|m|mo|mos|month|months)\b",
        " ",
        without_slots,
        flags=re.IGNORECASE,
    )
    bare_strength = re.search(r"\b(\d{1,4})\b", without_durations)
    if bare_strength and form.lower() in {"tablet", "capsule"}:
        if not re.search(r"\b\d+/\d+\b", without_durations) or int(bare_strength.group(1)) >= 10:
            return f"{bare_strength.group(1)} mg"
    return "N/A"


def extract_duration(segment: str) -> str:
    slash_seven = re.search(r"(?:(?:\bx|\bfor)\s*)?\b(\d{1,2})\s*/\s*7\b(?!\s*/\s*\d)", segment, flags=re.IGNORECASE)
    if slash_seven:
        amount = int(slash_seven.group(1))
        return f"{amount} day" if amount == 1 else f"{amount} days"
    match = re.search(
        r"(?:x|for)?\s*(\d+)\s*(d|day|days|w|wk|wks|week|weeks|mo|mos|month|months)\b",
        segment,
        flags=re.IGNORECASE,
    )
    if not match:
        return "N/A"
    amount = match.group(1)
    unit = match.group(2).lower()
    if unit in {"d", "day", "days"}:
        return f"{amount} days"
    if unit in {"mo", "mos", "month", "months"}:
        return f"{amount} month" if amount == "1" else f"{amount} months"
    return f"{amount} weeks"


def extract_frequency(segment: str) -> str:
    lower_segment = _preprocess_ocr_segment(segment).lower()

    def _meal_suffix(text: str) -> str:
        if re.search(r"\bafter\s+(food|meal|meals|eating)\b|\bwith\s+(food|meal|meals)\b|\b(?:pc|af)\b", text):
            return " after food"
        if re.search(r"\bbefore\s+(food|meal|meals|eating)\b|\bempty\s+stomach\b|\b(?:ac|bf)\b", text):
            return " before food"
        return ""

    # Natural language patterns (check before shorthand map to catch "thrice a day" etc.)
    natural_patterns = [
        (r"\bonce\s+a?\s*day\b|\bdaily\b|\bod\b", "once daily"),
        (r"\btwice\s+a?\s*day\b|\bbd\b|\bbid\b|\bq12h\b|\btwo\s+times\b", "twice daily"),
        (r"\bthrice\s+a?\s*day\b|\btds\b|\btid\b|\bq8h\b|\bthree\s+times\b", "three times daily"),
        (r"\bfour\s+times\b|\bqid\b|\bq6h\b", "four times daily"),
        (r"\bat\s+bedtime\b|\bbedtime\b|\bnight\b|\bq?hs\b", "at bedtime"),
        (r"\bsos\b|\bas\s+needed\b|\bwhen\s+needed\b|\bprn\b", "as needed"),
        (r"\bimmediately\b|\bstat\b", "immediately"),
        (r"\bqod\b|\balt(?:ernate)?\s+days?\b|\bevery\s+other\s+day\b", "alternate days"),
        (r"\bmorning\s+(and\s+)?night\b|\bmorning\s+(and\s+)?evening\b", "twice daily"),
        (r"\bmorning\b", "once daily in the morning"),
    ]

    for pattern, result in natural_patterns:
        if re.search(pattern, lower_segment):
            return result + _meal_suffix(lower_segment)

    for shorthand, expanded in FREQUENCY_MAP.items():
        if re.search(rf"\b{re.escape(shorthand)}\b", lower_segment):
            meal_suffix = ""
            for meal_key, meal_text in MEAL_MAP.items():
                if re.search(rf"\b{re.escape(meal_key)}\b", lower_segment):
                    meal_suffix = f" {meal_text}"
                    break
            return f"{expanded}{meal_suffix}".strip()

    slots = _extract_numeric_slots(lower_segment)
    if slots is not None:
        m, a, e, n = slots
        active_slots = sum(1 for v in (m, a, e, n) if v > 0)
        if active_slots == 1:
            if m > 0:
                base_timing = "once daily in the morning"
            elif a > 0:
                base_timing = "once daily in the afternoon"
            elif e > 0:
                base_timing = "once daily in the evening"
            else:
                base_timing = "once daily at night"
        elif active_slots == 2:
            base_timing = "twice daily"
        elif active_slots == 3:
            base_timing = "three times daily"
        elif active_slots == 4:
            base_timing = "four times daily"
        else:
            base_timing = "Refer to prescription"
        if base_timing != "Refer to prescription":
            return base_timing + _meal_suffix(lower_segment)
        return base_timing

    return "Refer to prescription"


def derive_name(segment: str, entry: MedicineEntry | None, match: MedicineMatch | None = None) -> str:
    if match is not None and match.method in {"fuzzy_ocr", "fuzzy_ground"}:
        if match.matched_stem:
            return title_case(match.matched_stem)
        if entry is not None:
            return canonicalize_medicine_name(entry.name)
    derived_name = extract_candidate_name(segment)
    if derived_name != "Unknown medication":
        return derived_name
    if entry is not None:
        return canonicalize_medicine_name(entry.name)
    return "Unknown medication"


def build_insight(entry: MedicineEntry | None, frequency: str, duration: str, form: str) -> str:
    parts: list[str] = []
    if entry and entry.composition:
        parts.append(f"Contains {entry.composition}.")
    if frequency != "Refer to prescription":
        message = f"Take {frequency}"
        if duration != "N/A":
            message += f" for {duration}"
        parts.append(f"{message}.")
    elif form != "Medication":
        parts.append(f"Prescription form identified as {form.lower()}.")
    if not parts:
        parts.append(DEFAULT_INSIGHT)
    return " ".join(parts)


def dataset_payload(entry: MedicineEntry | None, match: MedicineMatch | None = None, *, include_optional: bool = True) -> dict[str, Any]:
    if include_optional:
        entry = hydrate_medicine_entry(entry)
    if entry is None:
        return {
            "source": "OCR only",
            "source_datasets": [],
            "composition": "",
            "manufacturer": "",
            "pack_size": "",
            "therapeutic_class": "",
            "chemical_class": "",
            "action_class": "",
            "substitutes": [],
            "uses": [],
            "side_effects": [],
            "dataset_match": None,
        }

    return {
        "source": ", ".join(entry.sources),
        "source_datasets": list(entry.sources),
        "composition": entry.composition,
        "manufacturer": entry.manufacturer,
        "pack_size": entry.pack_size,
        "therapeutic_class": entry.therapeutic_class,
        "chemical_class": entry.chemical_class,
        "action_class": entry.action_class,
        "substitutes": list(entry.substitutes),
        "uses": list(entry.uses),
        "side_effects": list(entry.side_effects),
        "dataset_match": {
            "method": match.method,
            "confidence": round(match.confidence, 4),
            "matched_alias": match.matched_alias,
        } if match else None,
    }


REFERENCE_STRENGTH_REVIEW_REASON = "Dataset reference strength could not be verified against this prescription. Check the original with a pharmacist."


def reject_conflicting_references(medication: dict[str, Any], entry: MedicineEntry | None = None) -> bool:
    strength_pattern = r"(\d+(?:\.\d+)?)\s*(mcg|mg|g)\b"
    prescribed = re.fullmatch(strength_pattern, str(medication.get("dosage") or "").strip(), flags=re.IGNORECASE)
    conflict = False
    verified = False
    if prescribed:
        scales = {"g": Decimal(1000), "mg": Decimal(1), "mcg": Decimal("0.001")}
        amount = Decimal(prescribed[1]) * scales[prescribed[2].lower()]
        for composition in (str(medication.get("composition") or ""), entry.composition if entry else ""):
            strengths = re.findall(strength_pattern, composition, flags=re.IGNORECASE)
            if not strengths and "%" not in composition:
                continue
            # Multiple ingredients and concentrations do not establish dose equivalence.
            ambiguous = len(strengths) != 1 or "%" in composition or re.search(r"(?:mcg|mg|g)\s*\)?\s*(?:/|per\b)|\d+(?:\.\d+)?\s*(?:ml|l)\b", composition, flags=re.IGNORECASE)
            if ambiguous or Decimal(strengths[0][0]) * scales[strengths[0][1].lower()] != amount:
                conflict = True
            else:
                verified = True
    reasons = list(medication.get("review_reasons") or [])
    if conflict or (medication.get("reference_strength_conflict") and not verified):
        medication.update(dataset_payload(None, include_optional=False))
        medication["insight"] = build_insight(None, str(medication.get("frequency") or "Refer to prescription"), str(medication.get("duration") or "N/A"), str(medication.get("type") or "Medication"))
        medication["reference_strength_conflict"] = True
        if REFERENCE_STRENGTH_REVIEW_REASON not in reasons:
            reasons.append(REFERENCE_STRENGTH_REVIEW_REASON)
        medication["review_reasons"] = reasons
        medication["requires_review"] = True
        return True
    if verified and medication.pop("reference_strength_conflict", False):
        medication["review_reasons"] = [reason for reason in reasons if reason != REFERENCE_STRENGTH_REVIEW_REASON]
        medication["requires_review"] = bool(medication["review_reasons"])
    return False


def normalize_medication_type(value: str, entry: MedicineEntry | None = None) -> str:
    normalized = normalize_text(value)
    type_map = {
        "tab": "Tablet",
        "tabs": "Tablet",
        "tablet": "Tablet",
        "tablets": "Tablet",
        "tabular": "Tablet",
        "cap": "Capsule",
        "caps": "Capsule",
        "capsule": "Capsule",
        "capsules": "Capsule",
        "syr": "Syrup",
        "syp": "Syrup",
        "syrup": "Syrup",
        "susp": "Suspension",
        "suspension": "Suspension",
        "inj": "Injection",
        "injection": "Injection",
        "cream": "Cream",
        "ointment": "Ointment",
        "drops": "Drops",
        "drop": "Drops",
        "eye drops": "Eye Drops",
        "inhaler": "Inhaler",
        "rotacap": "Capsule",
        "medication": "Medication",
        "medicine": "Medication",
    }
    if normalized in type_map:
        return type_map[normalized]

    if entry and entry.dosage_form:
        entry_type = normalize_medication_type(entry.dosage_form)
        if entry_type != "Medication":
            return entry_type

    return "Medication"


def normalize_frequency_value(value: str) -> str:
    text = clean_value(value)
    normalized = normalize_text(text)
    if not normalized:
        return "Refer to prescription"

    for shorthand, expanded in FREQUENCY_MAP.items():
        if normalized == shorthand:
            return expanded

    canonical_patterns = {
        r"once (a|per)? day|daily|every day|1x day": "once daily",
        r"twice (a|per)? day|2x day|two times daily|q12h|bid": "twice daily",
        r"three times daily|thrice daily|3x day|q8h": "three times daily",
        r"four times daily|4x day|q6h": "four times daily",
        r"at bedtime|bedtime|q?hs": "at bedtime",
        r"as needed|when needed|prn|sos": "as needed",
        r"immediately|stat": "immediately",
        r"alternate days|alt days|qod": "alternate days",
    }
    for pattern, replacement in canonical_patterns.items():
        if re.fullmatch(pattern, normalized):
            return replacement

    slots = _extract_numeric_slots(text)
    if slots is not None and re.fullmatch(r"[\d./\s\-–—oOil]+", text):
        m, a, e, n = slots
        active_slots = sum(1 for v in (m, a, e, n) if v > 0)
        if active_slots == 1:
            if m > 0:
                return "once daily in the morning"
            if a > 0:
                return "once daily in the afternoon"
            if e > 0:
                return "once daily in the evening"
            return "once daily at night"
        if active_slots == 2:
            return "twice daily"
        if active_slots == 3:
            return "three times daily"
        if active_slots == 4:
            return "four times daily"

    return text or "Refer to prescription"


def normalize_duration_value(value: str) -> str:
    text = clean_value(value)
    normalized = normalize_text(text)
    if not normalized or normalized in {"na", "n a", "none", "unknown"}:
        return "N/A"

    slash_seven = re.search(r"\b(\d{1,2})\s*/\s*7\b", text)
    if slash_seven:
        amount = slash_seven.group(1)
        return f"{amount} day" if amount == "1" else f"{amount} days"

    match = re.search(r"(\d+)\s*(day|days|d|week|weeks|wks|wk|w|month|months|mos|mo)", normalized)
    if not match:
        return text or "N/A"

    amount = match.group(1)
    unit = match.group(2)
    if unit in {"day", "days", "d"}:
        return f"{amount} day" if amount == "1" else f"{amount} days"
    if unit in {"month", "months", "mos", "mo"}:
        return f"{amount} month" if amount == "1" else f"{amount} months"
    return f"{amount} week" if amount == "1" else f"{amount} weeks"


def normalize_dosage_value(value: str, medication_type: str) -> str:
    text = clean_value(value)
    if not text:
        return "N/A"

    strength_match = re.search(r"\b\d+(?:\.\d+)?\s?(?:mg|ml|mcg|g)\b", text, flags=re.IGNORECASE)
    if strength_match:
        return strength_match.group(0).replace("  ", " ")

    count_match = re.search(r"\b\d+(?:\.\d+)?\s?(?:tablet|tablets|capsule|capsules|drop|drops|puff|puffs)\b", text, flags=re.IGNORECASE)
    if count_match:
        return count_match.group(0).replace("  ", " ")

    bare_number = re.fullmatch(r"\d{2,4}", normalize_text(text))
    if bare_number and medication_type in {"Tablet", "Capsule"}:
        return f"{bare_number.group(0)} mg"

    return text


def build_medication_record(
    *,
    name: str,
    category: str,
    medication_type: str,
    dosage: str,
    frequency: str,
    duration: str,
    insight: str,
    entry: MedicineEntry | None,
    match: MedicineMatch | None = None,
    include_optional: bool = True,
    raw_extracted_name: str = "",
    raw_segment: str = "",
    source_line_indices: list[int] | None = None,
    source_bboxes: list[list[float]] | None = None,
    ocr_line_confidence: float | None = None,
) -> dict[str, Any]:
    resolved_category = category.strip() or "General"
    if resolved_category.lower() == "general" and entry and entry.category:
        resolved_category = entry.category.title()

    normalized_type = normalize_medication_type(medication_type, entry)
    normalized_frequency = normalize_frequency_value(frequency)
    normalized_duration = normalize_duration_value(duration)
    normalized_dosage = normalize_dosage_value(dosage, normalized_type)

    match_method = match.method if match is not None else ("exact" if entry is not None else "unmatched")
    match_score = round(float(match.confidence), 4) if match is not None else (1.0 if entry is not None else 0.0)
    raw_name = (raw_extracted_name or name).strip() or "Unknown medication"

    payload = {
        "name": name.strip() or "Unknown medication",
        "raw_extracted_name": raw_name,
        "match_method": match_method,
        "match_score": match_score,
        "category": resolved_category,
        "type": normalized_type,
        "dosage": normalized_dosage,
        "frequency": normalized_frequency,
        "duration": normalized_duration,
        "insight": insight.strip() or DEFAULT_INSIGHT,
        "lasa_risk": False,
        "lasa_neighbors": [],
    }
    review_reasons: list[str] = []
    if match is not None and match.method == "ambiguous_fuzzy":
        cand_labels = ", ".join(
            str(s.get("name") or s.get("stem") or "").strip()
            for s in match.suggestions[:3]
            if str(s.get("name") or s.get("stem") or "").strip()
        )
        reason = "Ambiguous medicine name — multiple close candidates found; verify against the original prescription"
        if cand_labels:
            reason += f" (candidates: {cand_labels})."
        else:
            reason += "."
        review_reasons.append(reason)
        payload["candidate_suggestions"] = [dict(s) for s in match.suggestions]
    elif payload["name"] == "Unknown medication" or entry is None:
        review_reasons.append("Medicine name was not confirmed against the reference datasets.")
    elif match_method != "exact":
        review_reasons.append("Medicine name was fuzzy-matched from OCR text and must be confirmed.")
        if match is not None and match.suggestions:
            payload["candidate_suggestions"] = [dict(s) for s in match.suggestions]
    for field in ("dosage", "duration"):
        if payload[field] == "N/A":
            review_reasons.append(f"{field.title()} was not captured.")
    if payload["frequency"] == "Refer to prescription":
        review_reasons.append("Frequency was not captured.")

    if entry is not None:
        persistent_index = load_persistent_lexicon_index()
        lasa_info = check_lasa_risk(
            payload["name"],
            entry.composition,
            matched_alias=match.matched_alias if match is not None else "",
            match_method=match_method,
            index=persistent_index,
            lexicon=None if persistent_index is not None else load_medicine_lexicon(),
        )
        if lasa_info["lasa_risk"]:
            payload["lasa_risk"] = True
            payload["lasa_neighbors"] = lasa_info["lasa_neighbors"]
            top_neighbors = ", ".join(item["name"] for item in lasa_info["lasa_neighbors"][:2])
            review_reasons.append(f"Look-alike/sound-alike (LASA) risk: verify against {top_neighbors}.")

    payload.update(dataset_payload(entry, match, include_optional=include_optional))
    compiled_sig, dosing_flags = compile_sig(
        frequency=payload["frequency"],
        duration=payload["duration"],
        raw_text=raw_segment,
        dosage=payload["dosage"],
        dosage_form=payload["type"],
        medication_name=payload["name"],
        composition=entry.composition if entry else str(payload.get("composition") or ""),
        therapeutic_class=entry.therapeutic_class if entry else str(payload.get("therapeutic_class") or ""),
        category=payload["category"],
    )
    payload["sig"] = compiled_sig
    payload["dosing_flags"] = dosing_flags
    payload["source_line_indices"] = list(source_line_indices or [])
    payload["source_bboxes"] = [list(box) for box in (source_bboxes or [])]
    payload["ocr_line_confidence"] = ocr_line_confidence
    for flag in dosing_flags:
        if flag not in review_reasons:
            review_reasons.append(flag)

    payload["requires_review"] = bool(review_reasons) or match_method != "exact"
    payload["review_reasons"] = review_reasons
    reject_conflicting_references(payload, entry)
    return payload


def build_structuring_prompt(raw_text: str) -> str:
    return f"""
You are a medical prescription parser. Extract structured medication data from OCR text of a doctor's prescription.
Return ONLY valid JSON — no markdown, no comments, no explanation.

IMPORTANT RULES:
- `medications` must ONLY contain actual medicine/drug names. Do NOT include:
  * Clinic names, hospital names, addresses, phone numbers
  * Doctor's name, patient's name, registration numbers, dates
  * Words like "Clinic", "Hospital", "Health", "Care", "Center", "Labs", "Pharmacy"
- For `patient_name`: look for "Patient:", "Name:", or a name near "Age:" or "D.O.B"
- For `doctor_name`: look for "Dr.", "Doctor:", or a name near "Reg No", "MBBS", "MD"
- For `date`: look for "Date:", "Dt:" or a date pattern (DD/MM/YYYY or MM/DD/YYYY)
- Medicine `name` must be a real drug name only (e.g. "Ibuprofen", "Paracetamol", "Amoxicillin")
- `dosage`: strength or amount only — e.g. `500 mg`, `5 ml`, `1 tablet`. Never include instructions in dosage.
- `frequency`: convert natural language to standard short form:
  * "Once a day / OD / Daily" → "once daily"
  * "Twice a day / BD / BID" → "twice daily"
  * "Thrice a day / TDS / TID / Three times" → "three times daily"
  * "Four times / QID" → "four times daily"
  * "At bedtime / HS / Night" → "at bedtime"
  * "SOS / As needed / When needed" → "as needed"
  * "Before meals / AC" → "once daily before food" (combine with timing)
  * "After meals / PC" → "once daily after food" (combine with timing)
  * If timing pattern like "1-0-1" is found, convert appropriately
- `duration`: e.g. `5 days`, `2 weeks`, `1 month`, or `N/A`
- `type`: must be one of: `Tablet`, `Capsule`, `Syrup`, `Suspension`, `Injection`, `Cream`, `Ointment`, `Drops`, `Medication`
- `category`: short drug category (e.g. "Antibiotic", "Analgesic", "Antacid"). Use "General" if unknown.
- `insight`: one short patient safety note tailored to the specific medicine. Keep it under 15 words.
- If you are unsure about a field, use `N/A` rather than guessing.

OCR Text:
---
{raw_text}
---

Schema:
{{
  "patient_name": "name of patient or N/A",
  "doctor_name": "name of doctor with title (e.g. Dr. Smith) or N/A",
  "date": "prescription date or N/A",
  "medications": [
    {{
      "name": "drug name only",
      "category": "drug category",
      "type": "type",
      "dosage": "strength or amount",
      "frequency": "standard frequency",
      "duration": "duration",
      "insight": "one short safety note"
    }}
  ]
}}

Example:
OCR Text: `Patient: John Doe  Dr. Ashley Stone MBBS  Date: 04/15/2023
Health Choice Clinic
Rx:
1. Ibuprofen 400mg Tab - Twice a day after meals x 5 days
2. Amoxicillin 500mg Cap - Thrice a day x 7 days`

Output:
{{
    "patient_name": "John Doe",
    "doctor_name": "Dr. Ashley Stone",
    "date": "04/15/2023",
    "medications": [
        {{
            "name": "Ibuprofen",
            "category": "Analgesic",
            "type": "Tablet",
            "dosage": "400 mg",
            "frequency": "twice daily after food",
            "duration": "5 days",
            "insight": "Take with food to reduce stomach upset."
        }},
        {{
            "name": "Amoxicillin",
            "category": "Antibiotic",
            "type": "Capsule",
            "dosage": "500 mg",
            "frequency": "three times daily",
            "duration": "7 days",
            "insight": "Complete the full course even if you feel better."
        }}
    ]
}}
""".strip()


def normalize_llm_json(raw_response: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw_response or ""), flags=re.DOTALL | re.IGNORECASE).strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned.replace("```json", "", 1).strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.replace("```", "", 1).strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("The model response did not contain valid JSON.")

    return json.loads(cleaned[start : end + 1])


JUNK_NAME_PATTERNS = [
    # Clinic / hospital / institution / billing / vitals / lab names
    r"(?i)\b(clinic|hospital|health\s*care|health\s*choice|medical\s*center|nursing|laboratory|labs?|pharmacy|dispensary|polyclinic|opd|ipd|uhid|mrn|token|counter|gst|gstin|hba1c|fbs|ppbs|rbs|cbc|lft|kft|mmhg|spo2|investigations?|helpline)\b",
    # Doctor / patient form fields
    r"(?i)\b(?:mr|mrs|ms|miss|dr|prof)\.?(?=\s|$)|\b(?:patient|doctor|prescri|signature|address|phone|tel|fax|email|reg\s*no|registration|mbbs|md|licence|license|card|bill|fee|paid|allergies|referred)\b",
    # Frequency/timing phrases misidentified as names
    r"(?i)^(once\s+a|twice\s+a|thrice\s+a|after\s+(food|meal)|before\s+(food|meal)|morning|evening|night|daily|bedtime)",
    # Generic form text
    r"(?i)^(rx|sig|seg|sign|directions?|instructions?|date|age|sex|gender|weight|diagnosis|complaint|history|follow\s*up|next\s*visit|advice|steam\s+inhalation|warm\s+saline|plenty\s+of)\b",
    r"(?i)^(?:gm\s+or\s+ml|lot\s+no|no)\s*[:.]?",
    # Numbered dosage-form prefixes (e.g. "1.Tab", "2. Cap")
    r"(?i)^\d+\.\s*(?:tab|cap|syp|inj|susp)\b",
    # Pure numbers, single characters, or very short junk
    r"^[\d\s.,:;/\-\(\)\[\]]+$",
    # Unknown medication placeholder
    r"(?i)^unknown\s+medication$",
]

JUNK_NAME_EXACT = {
    "unknown", "unknown medication", "medication", "n/a", "na", "none",
    "rx", "sig", "sign", "directions", "instruction", "instructions", "date", "age", "sex", "name", "patient", "doctor",
    "health", "clinic", "hospital", "pharmacy", "lab", "labs",
    "address", "phone", "signature", "diagnosis",
}


def is_junk_medication(name: str) -> bool:
    """Return True if name is NOT a real medication."""
    if not name or not name.strip():
        return True

    cleaned = name.strip()

    # Exact match blocklist
    if cleaned.lower() in JUNK_NAME_EXACT:
        return True

    # Too short to be a real medicine
    if len(cleaned) <= 2:
        return True

    # Regex pattern match
    for pattern in JUNK_NAME_PATTERNS:
        if re.search(pattern, cleaned):
            return True

    # Contains slashes between words (form field patterns like Age/Sex), but allow numeric ratios like 50/500
    if re.search(r"[A-Za-z]+[/\\][A-Za-z]+", cleaned):
        return True

    return False


def filter_junk_medications(medications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Remove entries that are clearly not real medications."""
    filtered = []
    for med in medications:
        name = str(med.get("name") or "").strip()
        if is_junk_medication(name):
            continue
        # Clean up the name: remove leading frequency text
        cleaned_name = re.sub(r"(?i)^(once|twice|thrice|daily)\s+(a\s+)?(day\s+)?", "", name).strip()
        cleaned_name = re.sub(r"(?i)^(after|before)\s+(food|meals?)\s*", "", cleaned_name).strip()
        cleaned_name = re.sub(r"[\[\]\(\),]+$", "", cleaned_name).strip()
        cleaned_name = re.sub(r"^[\[\]\(\),]+", "", cleaned_name).strip()
        if not cleaned_name or is_junk_medication(cleaned_name):
            continue
        med["name"] = title_case(cleaned_name)
        filtered.append(med)
    return filtered


def enrich_medications(medications: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for medication in medications:
        name = str(medication.get("name") or "Unknown medication").strip()
        match = find_medicine_match(name)
        entry = match.entry if match else None
        normalized.append(
            build_medication_record(
                name=name,
                category=str(medication.get("category") or "General"),
                medication_type=str(medication.get("type") or "Medication"),
                dosage=str(medication.get("dosage") or "N/A"),
                frequency=str(medication.get("frequency") or "N/A"),
                duration=str(medication.get("duration") or "N/A"),
                insight=str(medication.get("insight") or DEFAULT_INSIGHT),
                entry=entry,
                match=match,
            )
        )
    return normalized


def _normalize_ocr_line_entry(item: Any, fallback_index: int) -> dict[str, Any]:
    if isinstance(item, Mapping):
        raw_idx = item.get("line_index")
        line_index = int(raw_idx) if raw_idx is not None else fallback_index
        text = str(item.get("text") or "")
        conf_val = item.get("confidence")
        bbox = item.get("bbox")
        raw_page = item.get("page_index")
    else:
        raw_idx = getattr(item, "line_index", None)
        line_index = int(raw_idx) if raw_idx is not None else fallback_index
        text = str(getattr(item, "text", "") or "")
        conf_val = getattr(item, "confidence", None)
        bbox = getattr(item, "bbox", None)
        raw_page = getattr(item, "page_index", 0)

    try:
        page_index = max(0, int(raw_page or 0))
    except (TypeError, ValueError):
        page_index = 0

    norm_bbox: list[float] | None = None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        try:
            norm_bbox = [float(v) for v in bbox]
        except (TypeError, ValueError):
            norm_bbox = None

    confidence: float | None = None
    if conf_val is not None:
        try:
            score = float(conf_val)
            if 0.0 <= score <= 1.0:
                confidence = score
        except (TypeError, ValueError):
            confidence = None

    return {
        "line_index": line_index,
        "text": text,
        "confidence": confidence,
        "bbox": norm_bbox,
        "page_index": page_index,
    }


def _provenance_for_line_indices(
    line_indices: list[int],
    line_map: dict[int, dict[str, Any]],
) -> tuple[list[int], list[list[float]], float | None]:
    unique_indices: list[int] = []
    bboxes: list[list[float]] = []
    confidences: list[float] = []
    for idx in line_indices:
        if idx not in unique_indices:
            unique_indices.append(idx)
            entry = line_map.get(idx)
            if entry is not None:
                if entry["bbox"] is not None:
                    bboxes.append(list(entry["bbox"]))
                if entry["confidence"] is not None:
                    confidences.append(float(entry["confidence"]))
    mean_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
    return unique_indices, bboxes, mean_conf


def _segment_items_with_lines(
    raw_text: str,
    ocr_lines: Sequence[Any] | None,
) -> tuple[list[tuple[str, list[int]]], dict[int, dict[str, Any]]]:
    if not ocr_lines:
        return [(segment, []) for segment in split_segments(raw_text)], {}

    line_map: dict[int, dict[str, Any]] = {}
    items: list[tuple[str, list[int]]] = []
    for pos, raw_line in enumerate(ocr_lines):
        normalized = _normalize_ocr_line_entry(raw_line, pos)
        idx = normalized["line_index"]
        line_map[idx] = normalized
        line_text = normalized["text"].strip()
        if not line_text:
            continue
        sub_segments = split_segments(line_text)
        if sub_segments:
            for sub in sub_segments:
                items.append((sub, [idx]))
        else:
            items.append((line_text, [idx]))
    if not items and raw_text.strip():
        return [(segment, []) for segment in split_segments(raw_text)], line_map
    return items, line_map


def refine_model_medications(
    raw_text: str,
    medications: list[dict[str, Any]],
    *,
    ocr_lines: Sequence[Any] | None = None,
) -> list[dict[str, Any]]:
    try:
        fallback_result = fallback_extract(raw_text, ocr_lines=ocr_lines)
        heuristic_medications = fallback_result.get("medications", []) if isinstance(fallback_result, dict) else fallback_result
    except Exception:
        return medications

    refined: list[dict[str, Any]] = []
    for index, medication in enumerate(medications):
        merged = dict(medication)
        heuristic = heuristic_medications[index] if index < len(heuristic_medications) else None
        if heuristic is None:
            refined.append(merged)
            continue

        heuristic_name = str(heuristic.get("name") or "").strip()
        current_name = str(merged.get("name") or "").strip()
        if heuristic_name and not current_name:
            merged["name"] = heuristic_name

        heuristic_type = str(heuristic.get("type") or "").strip()
        current_type = normalize_medication_type(str(merged.get("type") or ""), None)
        if heuristic_type and heuristic_type != "Medication" and heuristic_type != current_type:
            merged["type"] = heuristic_type

        heuristic_frequency = str(heuristic.get("frequency") or "").strip()
        current_frequency = normalize_frequency_value(str(merged.get("frequency") or ""))
        if heuristic_frequency and heuristic_frequency != "Refer to prescription" and heuristic_frequency != current_frequency:
            merged["frequency"] = heuristic_frequency

        heuristic_duration = str(heuristic.get("duration") or "").strip()
        current_duration = normalize_duration_value(str(merged.get("duration") or ""))
        if heuristic_duration and heuristic_duration != "N/A" and current_duration == "N/A":
            merged["duration"] = heuristic_duration

        heuristic_dosage = str(heuristic.get("dosage") or "").strip()
        current_dosage = normalize_dosage_value(
            str(merged.get("dosage") or ""),
            normalize_medication_type(str(merged.get("type") or ""), None),
        )
        if heuristic_dosage and heuristic_dosage != "N/A" and current_dosage == "N/A":
            merged["dosage"] = heuristic_dosage

        if not merged.get("source_line_indices") and heuristic.get("source_line_indices"):
            merged["source_line_indices"] = list(heuristic["source_line_indices"])
            merged["source_bboxes"] = [list(box) for box in (heuristic.get("source_bboxes") or [])]
            merged["ocr_line_confidence"] = heuristic.get("ocr_line_confidence")

        refined.append(merged)

    return refined


def call_http_endpoint(raw_text: str, *, ocr_lines: Sequence[Any] | None = None) -> dict[str, Any]:
    if not settings.model_api_url:
        raise ValueError("MODEL_API_URL is required when INFERENCE_PROVIDER=endpoint.")

    headers = {"Content-Type": "application/json"}
    if settings.model_api_key:
        headers["Authorization"] = f"Bearer {settings.model_api_key}"

    payload = {"input": raw_text, "prompt": build_structuring_prompt(raw_text)}
    with httpx.Client(timeout=settings.request_timeout_seconds) as client:
        response = client.post(settings.model_api_url, headers=headers, json=payload)
        response.raise_for_status()
        data = response.json()

    if isinstance(data, dict) and "medications" in data:
        parsed = data
        medications = data["medications"]
    elif isinstance(data, dict) and "output" in data:
        parsed = normalize_llm_json(str(data["output"]))
        medications = parsed.get("medications", [])
    else:
        raise ValueError("Endpoint response format is not supported.")

    if not isinstance(medications, list):
        raise ValueError("Endpoint returned an invalid medications payload.")
    medications = refine_model_medications(raw_text, medications, ocr_lines=ocr_lines)
    enriched = filter_junk_medications(enrich_medications(medications))
    for idx, med in enumerate(enriched):
        if idx < len(medications):
            src_med = medications[idx]
            if src_med.get("source_line_indices"):
                med["source_line_indices"] = list(src_med["source_line_indices"])
                med["source_bboxes"] = [list(box) for box in (src_med.get("source_bboxes") or [])]
                med["ocr_line_confidence"] = src_med.get("ocr_line_confidence")
    parsed["medications"] = enriched
    for key in ["patient_name", "doctor_name", "date"]:
        if key not in parsed:
            parsed[key] = "N/A"
    return parsed


def fallback_extract(raw_text: str, *, ocr_lines: Sequence[Any] | None = None) -> dict[str, Any]:
    raw_items, line_map = _segment_items_with_lines(raw_text, ocr_lines)
    candidates: list[tuple[str, list[int]]] = []
    index = 0
    while index < len(raw_items):
        segment, line_indices = raw_items[index]
        merged_indices = list(line_indices)
        if (
            re.fullmatch(r"\d{1,4}", segment)
            and index + 1 < len(raw_items)
            and re.fullmatch(r"(?i)(?:mg|ml|mcg|g|me)", raw_items[index + 1][0])
        ):
            next_seg, next_indices = raw_items[index + 1]
            segment = f"{segment} {next_seg}"
            merged_indices.extend(next_indices)
            index += 1
        if candidates and (re.fullmatch(r"(?i)\d+(?:\.\d+)?\s?(?:mg|ml|mcg|g|me)", segment) or _is_dosing_continuation(segment)):
            prev_seg, prev_indices = candidates[-1]
            candidates[-1] = (f"{prev_seg} {segment}", prev_indices + merged_indices)
        else:
            candidates.append((segment, merged_indices))
        index += 1
    medications: list[dict[str, Any]] = []
    matched_compositions: list[str] = []
    for raw_segment, seg_line_indices in candidates:
        segment = _preprocess_ocr_segment(raw_segment)
        if _is_junk_line(segment):
            continue
        dosage_form = extract_form(segment)
        dosage = extract_dosage(segment, dosage_form)
        derived_name = extract_candidate_name(segment)
        if derived_name != "Unknown medication" and is_junk_medication(derived_name):
            continue
        match = find_medicine_match(
            derived_name if derived_name != "Unknown medication" else segment,
            dosage=dosage,
            dosage_form=dosage_form,
        )
        entry = match.entry if match else None
        has_strength_or_timing = bool(
            re.search(r"\b\d+(?:\.\d+)?\s?(?:mg|ml|mcg|g|me)\b", segment, flags=re.IGNORECASE)
            or _extract_numeric_slots(segment) is not None
        )
        # Do not turn a clinician/header/noise line into a medicine requirement.
        # Unknown medicine text must carry at least one prescription signal.
        has_prescription_marker = bool(re.search(rf"(?i)\b(?:{FORM_PATTERN})\b", segment))
        duration = extract_duration(segment)
        frequency = extract_frequency(segment)
        if (
            dosage_form == "Medication"
            and not has_strength_or_timing
            and not has_prescription_marker
            and duration == "N/A"
            and frequency == "Refer to prescription"
            and len(derived_name) <= 4
        ):
            continue
        if entry is None and dosage_form == "Medication" and not has_strength_or_timing and not has_prescription_marker:
            continue
        name = derive_name(segment, entry, match)
        category = entry.category.title() if entry and entry.category else "General"
        medication_type = dosage_form if dosage_form != "Medication" else "Medication"
        if entry and entry.dosage_form and dosage_form == "Medication":
            medication_type = title_case(entry.dosage_form)
        src_indices, src_bboxes, line_conf = _provenance_for_line_indices(seg_line_indices, line_map)
        med_record = build_medication_record(
            name=name,
            category=category,
            medication_type=medication_type,
            dosage=dosage,
            frequency=frequency,
            duration=duration,
            insight=build_insight(entry, frequency, duration, dosage_form),
            entry=entry,
            match=match,
            include_optional=False,
            raw_extracted_name=derived_name,
            raw_segment=segment,
            source_line_indices=src_indices,
            source_bboxes=src_bboxes,
            ocr_line_confidence=line_conf,
        )
        med_record["_entry_composition"] = entry.composition if entry else ""
        medications.append(med_record)
        if len(medications) >= 6:
            break

    medications = filter_junk_medications(medications)
    matched_compositions = [str(med.pop("_entry_composition", "") or "") for med in medications]
    duplicate_salts, duplicate_salt_warnings = detect_duplicate_salts(
        medications, fallback_compositions=matched_compositions,
    )
    return {
        "patient_name": "N/A",
        "doctor_name": "N/A",
        "date": "N/A",
        "medications": medications,
        "duplicate_salts": duplicate_salts,
        "duplicate_salt_warnings": duplicate_salt_warnings,
    }


def add_pipeline_metadata(
    result: dict[str, Any],
    *,
    requested_provider: str,
    used_provider: str,
    warnings: list[str] | None = None,
    degraded: bool = False,
    error_code: str | None = None,
) -> dict[str, Any]:
    payload = coerce_extraction_result(result)
    duplicate_salts = result.get("duplicate_salts") if isinstance(result, dict) else None
    duplicate_salt_warnings = result.get("duplicate_salt_warnings") if isinstance(result, dict) else None
    if duplicate_salts is None and payload["medications"]:
        duplicate_salts, duplicate_salt_warnings = detect_duplicate_salts(payload["medications"])
    payload["pipeline"] = build_pipeline_metadata(
        requested_provider=requested_provider,
        used_provider=used_provider,
        warnings=warnings,
        degraded=degraded,
        error_code=error_code,
        duplicate_salts=duplicate_salts,
        duplicate_salt_warnings=duplicate_salt_warnings,
    )
    return payload


def _heuristic_result(
    raw_text: str,
    *,
    requested_provider: str,
    warnings: list[str],
    error_code: str | None = None,
    ocr_lines: Sequence[Any] | None = None,
) -> dict[str, Any]:
    try:
        extracted = fallback_extract(raw_text, ocr_lines=ocr_lines)
        degraded = requested_provider != "fallback" or bool(error_code)
        return add_pipeline_metadata(
            extracted,
            requested_provider=requested_provider,
            used_provider="fallback",
            warnings=warnings,
            degraded=degraded,
            error_code=error_code,
        )
    except Exception:
        logger.warning("Heuristic extraction failed; error_code=HEURISTIC_FAILED")
        next_warnings = list(warnings) + ["Rule-based extraction failed; every field requires manual review."]
        return add_pipeline_metadata(
            empty_extraction_result(),
            requested_provider=requested_provider,
            used_provider="fallback",
            warnings=next_warnings,
            degraded=True,
            error_code=error_code or "HEURISTIC_FAILED",
        )


def structure_medications(raw_text: str, *, ocr_lines: Sequence[Any] | None = None) -> dict[str, Any]:
    if not raw_text.strip():
        raise ValueError("No readable text was extracted from the uploaded document.")

    provider = settings.inference_provider.strip().lower()
    if provider not in {"endpoint", "fallback"}:
        logger.warning("Unsupported inference provider configured; using the heuristic parser.")
        return _heuristic_result(
            raw_text,
            requested_provider=provider or "unknown",
            warnings=["The configured inference provider is unsupported; rule-based extraction was used."],
            error_code="UNSUPPORTED_PROVIDER",
            ocr_lines=ocr_lines,
        )

    if provider == "endpoint":
        try:
            parsed = call_http_endpoint(raw_text, ocr_lines=ocr_lines)
            medications = parsed.get("medications")
            if not isinstance(medications, list):
                raise ValueError("The endpoint returned an invalid medications payload.")
            return add_pipeline_metadata(
                parsed, requested_provider=provider, used_provider="endpoint"
            )
        except Exception:
            logger.warning("Endpoint inference failed; error_code=PROVIDER_FAILED")
            return _heuristic_result(
                raw_text,
                requested_provider=provider,
                warnings=["The configured model endpoint was unavailable; rule-based extraction was used."],
                ocr_lines=ocr_lines,
            )

    return _heuristic_result(raw_text, requested_provider=provider, warnings=[], ocr_lines=ocr_lines)


EDITABLE_MEDICATION_FIELDS = ("name", "type", "dosage", "frequency", "duration")


def reevaluate_medications(
    medications: Sequence[Mapping[str, Any]],
    edits: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Re-run entity linking, LASA salt guard, sig compilation, and duplicate-salt checks on edited rows."""
    evaluated: list[dict[str, Any]] = []
    fallback_compositions: list[str] = []
    persistent_index = load_persistent_lexicon_index()
    memory_lexicon = None if persistent_index is not None else load_medicine_lexicon()

    for idx, base_row in enumerate(medications):
        med = deepcopy(dict(base_row))
        orig_name = str(med.get("name") or "").strip()
        orig_duration = str(med.get("duration") or "").strip()

        duration_edited = False
        if edits is not None and idx < len(edits):
            edit = edits[idx]
            if isinstance(edit, Mapping):
                for field in EDITABLE_MEDICATION_FIELDS:
                    if field in edit:
                        new_val = str(edit[field]).strip()[:500]
                        if field == "duration" and new_val != orig_duration:
                            duration_edited = True
                        med[field] = new_val

        typed_name = str(med.get("name") or "").strip()
        typed_type = str(med.get("type") or "Medication").strip() or "Medication"
        typed_dosage = str(med.get("dosage") or "N/A").strip() or "N/A"
        typed_frequency = str(med.get("frequency") or "Refer to prescription").strip() or "Refer to prescription"
        typed_duration = str(med.get("duration") or "N/A").strip() or "N/A"

        norm_type = normalize_medication_type(typed_type, None)
        norm_dosage = normalize_dosage_value(typed_dosage, norm_type)
        name_changed = normalize_text(typed_name) != normalize_text(orig_name)

        match = (
            find_medicine_match(typed_name, dosage=norm_dosage, dosage_form=norm_type)
            if typed_name
            else None
        )
        entry = match.entry if match else None

        if entry is not None:
            med.update(dataset_payload(entry, match, include_optional=False))
            med["category"] = entry.category.title() if entry.category else (med.get("category") or "General")
            med["match_method"] = match.method if match is not None else "exact"
            med["match_score"] = round(float(match.confidence), 4) if match is not None else 1.0
            if name_changed:
                for opt_field in OPTIONAL_REFERENCE_FIELDS:
                    med[opt_field] = []
                med.pop("reference_strength_conflict", None)
        else:
            if name_changed or not med.get("composition"):
                med.update(dataset_payload(None, include_optional=False))
                med.pop("reference_strength_conflict", None)
            med["match_method"] = "unmatched"
            med["match_score"] = 0.0

        lasa_comp = entry.composition if entry is not None else str(med.get("composition") or "")
        lasa_info = check_lasa_risk(
            typed_name,
            lasa_comp,
            matched_alias=match.matched_alias if match is not None else "",
            match_method=str(med.get("match_method") or "exact"),
            index=persistent_index,
            lexicon=memory_lexicon,
        )
        med["lasa_risk"] = bool(lasa_info["lasa_risk"])
        med["lasa_neighbors"] = list(lasa_info["lasa_neighbors"])

        freq_has_dur = _parse_duration_days(typed_frequency) is not None
        dur_has_dur = _parse_duration_days(typed_duration) is not None
        effective_duration = (
            typed_frequency
            if (freq_has_dur and (not dur_has_dur or not duration_edited))
            else typed_duration
        )

        compiled_sig, dosing_flags = compile_sig(
            frequency=typed_frequency,
            duration=effective_duration,
            raw_text=typed_frequency,
            dosage=typed_dosage,
            dosage_form=norm_type,
            medication_name=typed_name,
            composition=lasa_comp,
            therapeutic_class=entry.therapeutic_class if entry else str(med.get("therapeutic_class") or ""),
            category=str(med.get("category") or "General"),
        )
        med["sig"] = compiled_sig
        med["dosing_flags"] = dosing_flags

        review_reasons: list[str] = []
        if match is not None and match.method == "ambiguous_fuzzy":
            cand_labels = ", ".join(
                str(s.get("name") or s.get("stem") or "").strip()
                for s in match.suggestions[:3]
                if str(s.get("name") or s.get("stem") or "").strip()
            )
            reason = "Ambiguous medicine name — multiple close candidates found; verify against the original prescription"
            reason += f" (candidates: {cand_labels})." if cand_labels else "."
            review_reasons.append(reason)
            med["candidate_suggestions"] = [dict(s) for s in match.suggestions]
            med["match_method"] = "ambiguous_fuzzy"
            med["match_score"] = round(float(match.confidence), 4)
        elif not typed_name or typed_name == "Unknown medication" or entry is None:
            review_reasons.append("Medicine name was not confirmed against the reference datasets.")
            med.pop("candidate_suggestions", None)
        elif med.get("match_method") != "exact":
            review_reasons.append("Medicine name was fuzzy-matched from OCR text and must be confirmed.")
            if match is not None and match.suggestions:
                med["candidate_suggestions"] = [dict(s) for s in match.suggestions]
        else:
            med.pop("candidate_suggestions", None)
        if norm_dosage == "N/A":
            review_reasons.append("Dosage was not captured.")
        if effective_duration in {"", "N/A"} and compiled_sig.get("duration_days") is None:
            review_reasons.append("Duration was not captured.")
        if (
            not compiled_sig.get("is_sos")
            and not compiled_sig.get("is_stat")
            and not compiled_sig.get("daily_units")
        ):
            review_reasons.append("Frequency was not captured.")
        if med["lasa_risk"]:
            top_neighbors = ", ".join(item["name"] for item in med["lasa_neighbors"][:2])
            review_reasons.append(f"Look-alike/sound-alike (LASA) risk: verify against {top_neighbors}.")
        for flag in dosing_flags:
            if flag not in review_reasons:
                review_reasons.append(flag)

        med["review_reasons"] = review_reasons
        med["requires_review"] = bool(review_reasons) or med.get("match_method") != "exact"

        # Capture true active composition BEFORE reject_conflicting_references may blank display composition.
        fallback_comp = entry.composition if entry is not None else str(med.get("composition") or "")
        reject_conflicting_references(med, entry)

        if name_changed or not med.get("insight"):
            med["insight"] = build_insight(
                entry if not med.get("reference_strength_conflict") else None,
                normalize_frequency_value(typed_frequency),
                normalize_duration_value(typed_duration),
                norm_type,
            )

        evaluated.append(med)
        fallback_compositions.append(fallback_comp)

    duplicate_salts, duplicate_salt_warnings = detect_duplicate_salts(
        evaluated,
        fallback_compositions=fallback_compositions,
    )
    return {
        "medications": evaluated,
        "duplicate_salts": duplicate_salts,
        "duplicate_salt_warnings": duplicate_salt_warnings,
    }
