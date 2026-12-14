"""Deterministic Indian sig-code compiler and review-aid dosing sanity checks."""

from __future__ import annotations

import math
import re
from typing import Any

NON_SPLITTABLE_FORMS = frozenset({
    "capsule",
    "injection",
    "inhaler",
    "eye drops",
})

ANTIMICROBIAL_MARKERS = frozenset({
    "antibiotic",
    "antimicrobial",
    "anti-infective",
    "anti infective",
    "cephalosporin",
    "penicillin",
    "macrolide",
    "fluoroquinolone",
    "nitroimidazole",
    "amoxycillin",
    "amoxicillin",
    "clavulan",
    "azithromycin",
    "azithral",
    "augmentin",
    "moxikind",
    "cefixime",
    "taxim",
    "cefuroxime",
    "cefpodoxime",
    "ciprofloxacin",
    "ofloxacin",
    "levofloxacin",
    "metronidazole",
    "metrogyl",
    "ornidazole",
    "doxycycline",
    "clarithromycin",
    "clindamycin",
    "linezolid",
    "nitrofurantoin",
    "norfloxacin",
})

_UNICODE_FRACTIONS = {
    "½": 0.5,
    "¼": 0.25,
    "¾": 0.75,
}

_SLOT_ATOM = r"(?:\d+/\d+|\d+(?:\.\d+)?|[½¼¾]|[0-9OoIl])"
_SLOT_SEP = r"\s*[-–—]\s*"
_FOUR_SLOT_DASH_RE = re.compile(
    rf"(?<![\dA-Za-z./-])({_SLOT_ATOM}){_SLOT_SEP}({_SLOT_ATOM}){_SLOT_SEP}({_SLOT_ATOM}){_SLOT_SEP}({_SLOT_ATOM})(?![\dA-Za-z./-])"
)
_THREE_SLOT_DASH_RE = re.compile(
    rf"(?<![\dA-Za-z./-])({_SLOT_ATOM}){_SLOT_SEP}({_SLOT_ATOM}){_SLOT_SEP}({_SLOT_ATOM})(?![\dA-Za-z./-])"
)
_FOUR_SLOT_DOT_RE = re.compile(
    r"(?<!\d)(?<!\.)([0-9OoIl])\.([0-9OoIl])\.([0-9OoIl])\.([0-9OoIl])(?!\d)(?!\.)"
)
_THREE_SLOT_DOT_RE = re.compile(
    r"(?<!\d)(?<!\.)([0-9OoIl])\.([0-9OoIl])\.([0-9OoIl])(?!\d)(?!\.)"
)

_FRAC_DOSE_RE = re.compile(
    r"(?<![\d.])([1-3]/[24]|[½¼¾])\s*(?:tabs?|tablets?|caps?|capsules?|puffs?|drops?)\b",
    flags=re.IGNORECASE,
)
_DEC_DOSE_RE = re.compile(
    r"(?<![\d.])(\d+\.\d+)\s*(?:tabs?|tablets?|caps?|capsules?|puffs?|drops?)\b",
    flags=re.IGNORECASE,
)
_INT_DOSE_RE = re.compile(
    r"(?<![\d.])([1-9])\s*(?:tabs?|tablets?|caps?|capsules?|puffs?|drops?)\b",
    flags=re.IGNORECASE,
)


def _clean_number(value: float) -> int | float:
    rounded = round(value)
    if abs(value - rounded) < 1e-9:
        return int(rounded)
    return round(value, 2)


def _format_num(value: int | float) -> str:
    cleaned = _clean_number(float(value))
    return str(cleaned)


def _parse_slot_atom(token: str) -> float | None:
    raw = str(token or "").strip()
    if not raw:
        return None
    if raw in _UNICODE_FRACTIONS:
        return _UNICODE_FRACTIONS[raw]

    translated = raw.translate(str.maketrans("OoIl", "0011"))
    if "/" in translated:
        parts = translated.split("/", 1)
        if len(parts) != 2 or not parts[0].isdigit() or not parts[1].isdigit():
            return None
        num, den = int(parts[0]), int(parts[1])
        if den <= 0 or num < 0 or num > 20 or den > 16:
            return None
        return num / den

    if translated.isdigit():
        if len(translated) >= 2 and translated.startswith("0"):
            return None
        if len(translated) > 2:
            return None
        val = float(int(translated))
        return val if 0.0 <= val <= 20.0 else None

    try:
        val = float(translated)
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0.0 or val > 20.0:
        return None
    return val


def _detect_per_dose_units(*texts: str) -> tuple[float, bool]:
    for text in texts:
        if not text:
            continue
        frac_match = _FRAC_DOSE_RE.search(text)
        if frac_match:
            val = _parse_slot_atom(frac_match.group(1))
            if val is not None and val > 0:
                return val, (val % 1 != 0)
        dec_match = _DEC_DOSE_RE.search(text)
        if dec_match:
            val = float(dec_match.group(1))
            if 0 < val < 10:
                return val, (val % 1 != 0)
        int_match = _INT_DOSE_RE.search(text)
        if int_match:
            val = float(int(int_match.group(1)))
            return val, False
    return 1.0, False


def _extract_numeric_slots(text: str) -> tuple[float, float, float, float] | None:
    if not text:
        return None

    for pattern, is_four in (
        (_FOUR_SLOT_DASH_RE, True),
        (_THREE_SLOT_DASH_RE, False),
        (_FOUR_SLOT_DOT_RE, True),
        (_THREE_SLOT_DOT_RE, False),
    ):
        for match in pattern.finditer(text):
            if not any(ch.isdigit() for ch in match.group(0)):
                continue
            atoms = [_parse_slot_atom(group) for group in match.groups()]
            if any(atom is None for atom in atoms):
                continue
            if is_four:
                m, a, e, n = atoms  # type: ignore[misc]
                return (float(m), float(a), float(e), float(n))  # type: ignore[arg-type]
            m, a, n = atoms  # type: ignore[misc]
            return (float(m), float(a), 0.0, float(n))  # type: ignore[arg-type]
    return None


def _is_non_splittable_form(dosage_form: str, raw_text: str) -> tuple[bool, str]:
    form_lower = str(dosage_form or "").strip().lower()
    raw_lower = str(raw_text or "").strip().lower()
    checks = (
        ("eye drops", ("eye drop", "eye drops", "ophthalmic")),
        ("inhaler", ("inhaler", "rotacap")),
        ("injection", ("injection", "inj")),
        ("capsule", ("capsule", "cap", "caps")),
    )
    for label, markers in checks:
        for marker in markers:
            if re.search(rf"\b{re.escape(marker)}\b", form_lower) or re.search(rf"\b{re.escape(marker)}\b", raw_lower):
                if label in NON_SPLITTABLE_FORMS:
                    return True, label
    return False, ""


def _parse_duration_days(*texts: str) -> int | None:
    for text in texts:
        if not text:
            continue
        slash_seven = re.search(r"(?:(?:\bx|\bfor)\s*)?\b(\d{1,2})\s*/\s*7\b(?!\s*/\s*\d)", text, flags=re.IGNORECASE)
        if slash_seven:
            return int(slash_seven.group(1))
        months = re.search(r"(?:(?:\bx|\bfor)\s*)?\b(\d{1,3})\s*(?:months?|mos?|mths?)\b", text, flags=re.IGNORECASE)
        if months:
            return int(months.group(1)) * 30
        weeks = re.search(r"(?:(?:\bx|\bfor)\s*)?\b(\d{1,3})\s*(?:weeks?|wks?|w)\b", text, flags=re.IGNORECASE)
        if weeks:
            return int(weeks.group(1)) * 7
        days = re.search(r"(?:(?:\bx|\bfor)\s*)?\b(\d{1,4})\s*(?:days?|d)\b", text, flags=re.IGNORECASE)
        if days:
            return int(days.group(1))
    return None


def _detect_meal_relation(combined: str) -> tuple[str, bool]:
    lower = combined.lower()
    empty_stomach = bool(re.search(r"\bempty\s+stomach\b", lower))
    if empty_stomach or re.search(
        r"\b(?:ac|bf)\b|\ba\.c\.|\bb\.f\.|\bbefore\s+(?:food|meal|meals|breakfast|lunch|dinner|eating)\b",
        lower,
    ):
        return "before_food", empty_stomach
    if re.search(
        r"\b(?:pc|af)\b|\bp\.c\.|\ba\.f\.|\bafter\s+(?:food|meal|meals|breakfast|lunch|dinner|eating)\b|\bwith\s+(?:food|meal|meals)\b",
        lower,
    ):
        return "after_food", False
    return "any", False


def _has_antimicrobial_context(*texts: str) -> bool:
    combined = " ".join(str(t or "").lower() for t in texts)
    return any(marker in combined for marker in ANTIMICROBIAL_MARKERS)


def _build_human_schedule(
    *,
    morning: float,
    afternoon: float,
    evening: float,
    night: float,
    meal_relation: str,
    empty_stomach: bool,
    duration_days: int | None,
    total_units: int | float | None,
    is_sos: bool,
    is_stat: bool,
    is_bedtime: bool,
    is_alternate_days: bool,
    has_schedule: bool,
) -> str:
    if not has_schedule:
        base = "Incomplete dosing schedule — refer to prescription"
    elif is_sos:
        base = "As needed (SOS)"
    elif is_stat:
        base = f"{_format_num(morning)} single dose immediately (STAT)"
    else:
        slot_parts: list[str] = []
        for count, label in (
            (morning, "morning"),
            (afternoon, "afternoon"),
            (evening, "evening"),
            (night, "night"),
        ):
            if count > 0:
                slot_parts.append(f"{_format_num(count)} {label}")
        base = ", ".join(slot_parts) if slot_parts else "Refer to prescription"
        if is_alternate_days:
            base += " (alternate days)"
        elif is_bedtime and meal_relation == "any":
            base += " (at bedtime)"

    parts = [base]
    if meal_relation == "before_food":
        parts.append("on an empty stomach" if empty_stomach else "before food")
    elif meal_relation == "after_food":
        parts.append("after food")

    if duration_days is not None and not is_stat:
        unit_word = "day" if duration_days == 1 else "days"
        dur_text = f"for {duration_days} {unit_word}"
        if total_units is not None:
            units_word = "unit" if float(total_units) == 1.0 else "units"
            dur_text += f" ({_format_num(total_units)} {units_word})"
        parts.append(dur_text)
    elif total_units is not None:
        units_word = "unit" if float(total_units) == 1.0 else "units"
        parts.append(f"({_format_num(total_units)} {units_word})")

    return " — ".join(parts)


def compile_sig(
    *,
    frequency: str = "",
    duration: str = "",
    raw_text: str = "",
    dosage: str = "",
    dosage_form: str = "",
    medication_name: str = "",
    composition: str = "",
    therapeutic_class: str = "",
    category: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """Compile raw/normalized prescription instructions into structured slots and review flags."""
    raw = str(raw_text or "").strip()
    freq = str(frequency or "").strip()
    dur = str(duration or "").strip()

    per_dose, explicit_fractional_dose = _detect_per_dose_units(raw, dosage)

    morning = 0.0
    afternoon = 0.0
    evening = 0.0
    night = 0.0
    is_sos = False
    is_stat = False
    is_bedtime = False
    is_alternate_days = False
    has_schedule = False

    combined_schedule_text = " ".join(part for part in (raw, freq) if part).lower()

    numeric_slots = _extract_numeric_slots(raw) or _extract_numeric_slots(freq)
    if numeric_slots is not None:
        morning, afternoon, evening, night = numeric_slots
        has_schedule = True
        if re.search(r"\b(?:hs|qhs|bedtime)\b|\bat\s+night\b", combined_schedule_text):
            is_bedtime = True
    else:
        for candidate in (raw.lower(), freq.lower()):
            if not candidate:
                continue
            if re.search(r"\b(?:sos|prn)\b|\b(?:as|when)\s+needed\b", candidate):
                is_sos = True
                has_schedule = True
                break
            if re.search(r"\bstat\b|\bimmediately\b", candidate):
                morning = per_dose
                is_stat = True
                has_schedule = True
                break
            if re.search(r"\bqod\b|\balt(?:ernate)?\s+days?\b|\bevery\s+other\s+day\b", candidate):
                if re.search(r"\b(?:hs|qhs|bedtime)\b|\bat\s+night\b", combined_schedule_text):
                    night = per_dose
                    is_bedtime = True
                else:
                    morning = per_dose
                is_alternate_days = True
                has_schedule = True
                break
            if re.search(r"\b(?:qid|q6h)\b|\b(?:four|4)\s*times\s*(?:daily|a\s*day)\b|\b4x\s*day\b", candidate):
                morning = afternoon = evening = night = per_dose
                has_schedule = True
                break
            if re.search(r"\b(?:tid|tds|q8h)\b|\b(?:thrice|three|3)\s*times?\s*(?:daily|a\s*day)\b|\bthrice\s+(?:daily|a\s+day)\b|\b3x\s*day\b", candidate):
                morning = afternoon = night = per_dose
                has_schedule = True
                break
            if re.search(r"\b(?:bd|bid|q12h)\b|\b(?:twice|two|2)\s*times?\s*(?:daily|a\s*day)\b|\btwice\s+(?:daily|a\s+day)\b|\b2x\s*day\b", candidate):
                morning = night = per_dose
                has_schedule = True
                break
            if re.search(r"\b(?:hs|qhs|bedtime)\b|\bat\s+(?:bedtime|night)\b|\bonce\s+daily\s+at\s+night\b", candidate):
                night = per_dose
                is_bedtime = True
                has_schedule = True
                break
            if re.search(r"\bonce\s+daily\s+in\s+the\s+afternoon\b", candidate):
                afternoon = per_dose
                has_schedule = True
                break
            if re.search(r"\bonce\s+daily\s+in\s+the\s+evening\b", candidate):
                evening = per_dose
                has_schedule = True
                break
            if re.search(r"\b(?:od|daily)\b|\bonce\s+(?:daily|a\s+day)\b|\bonce\s+daily\s+in\s+the\s+morning\b|\bmorning\b", candidate):
                morning = per_dose
                has_schedule = True
                break

    meal_relation, empty_stomach = _detect_meal_relation(f"{raw} {freq}")
    if is_sos:
        timing_label = "SOS"
    elif is_stat:
        timing_label = "STAT"
    elif meal_relation == "before_food":
        timing_label = "Empty stomach" if empty_stomach else "Before food"
    elif meal_relation == "after_food":
        timing_label = "After food"
    elif is_bedtime:
        timing_label = "At bedtime"
    else:
        timing_label = ""

    duration_days = _parse_duration_days(dur, raw)
    if duration_days is None and is_stat:
        duration_days = 1

    daily_units: int | float | None
    total_units: int | float | None
    if is_sos or not has_schedule:
        daily_units = None
        total_units = None
    elif is_alternate_days:
        per_dose_day = morning + afternoon + evening + night
        daily_units = _clean_number(per_dose_day / 2.0)
        if duration_days is not None and per_dose_day > 0:
            total_units = _clean_number(math.ceil(duration_days / 2) * per_dose_day)
        else:
            total_units = None
    else:
        daily_units = _clean_number(morning + afternoon + evening + night)
        if duration_days is not None and daily_units > 0:
            total_units = _clean_number(float(daily_units) * duration_days)
        else:
            total_units = None

    human_schedule = _build_human_schedule(
        morning=morning,
        afternoon=afternoon,
        evening=evening,
        night=night,
        meal_relation=meal_relation,
        empty_stomach=empty_stomach,
        duration_days=duration_days,
        total_units=total_units,
        is_sos=is_sos,
        is_stat=is_stat,
        is_bedtime=is_bedtime,
        is_alternate_days=is_alternate_days,
        has_schedule=has_schedule,
    )

    dosing_flags: list[str] = []
    has_fractional_slot = any((slot % 1) != 0 for slot in (morning, afternoon, evening, night)) or explicit_fractional_dose
    non_splittable, non_splittable_label = _is_non_splittable_form(dosage_form, raw)
    if has_fractional_slot and non_splittable:
        dosing_flags.append(
            f"Fractional dose specified for non-splittable {non_splittable_label} form — verify with pharmacist/clinician."
        )

    if duration_days is not None:
        if duration_days > 365:
            dosing_flags.append(
                f"Duration exceeds 365 days ({duration_days} days) — verify with pharmacist/clinician."
            )
        elif duration_days > 90 and _has_antimicrobial_context(medication_name, composition, therapeutic_class, category):
            dosing_flags.append(
                f"Extended antimicrobial duration ({duration_days} days) — verify with pharmacist/clinician."
            )

    max_slot = max(morning, afternoon, evening, night)
    if max_slot > 4 or (daily_units is not None and float(daily_units) > 12):
        dosing_flags.append(
            "Unusually high unit count per slot or day — verify with pharmacist/clinician."
        )

    if not has_schedule:
        dosing_flags.append(
            "Incomplete dosing instructions (missing frequency/slots and SOS/STAT marker) — verify with pharmacist/clinician."
        )

    sig = {
        "morning": _clean_number(morning),
        "afternoon": _clean_number(afternoon),
        "evening": _clean_number(evening),
        "night": _clean_number(night),
        "meal_relation": meal_relation,
        "timing_label": timing_label,
        "duration_days": duration_days,
        "daily_units": daily_units,
        "total_units": total_units,
        "is_sos": is_sos,
        "is_stat": is_stat,
        "is_bedtime": is_bedtime,
        "is_alternate_days": is_alternate_days,
        "human_schedule": human_schedule,
    }
    return sig, dosing_flags
