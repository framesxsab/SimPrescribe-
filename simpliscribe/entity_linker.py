"""OCR-aware fuzzy entity linker, LASA salt-margin guard, and duplicate-salt detector."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Mapping

STEM_STRIP_TOKENS = frozenset({
    "tab", "tabs", "tablet", "tablets",
    "cap", "caps", "capsule", "capsules",
    "syr", "syp", "syrup", "syrups",
    "susp", "suspension", "inj", "injection",
    "cream", "ointment", "gel", "drop", "drops",
    "medication", "medicine", "oral", "solution", "for",
    "strip", "vial", "bottle", "pack", "of",
    "dispersible", "dt", "duo", "kid", "kids",
    "sr", "xr", "er", "cr", "mr", "dr", "pr", "rf", "ds", "forte", "plus",
})

DOSAGE_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?(?:mg|ml|mcg|g|iu|me)?$")

# Common OCR substitution pairs weighted at 0.25 edit cost instead of 1.0.
_SINGLE_OCR_CONFUSIONS: frozenset[tuple[str, str]] = frozenset({
    ("0", "o"), ("o", "0"),
    ("1", "l"), ("l", "1"),
    ("1", "i"), ("i", "1"),
    ("i", "l"), ("l", "i"),
    ("5", "s"), ("s", "5"),
    ("8", "b"), ("b", "8"),
    ("6", "g"), ("g", "6"),
    ("2", "z"), ("z", "2"),
})

_DIGRAM_OCR_CONFUSIONS: frozenset[tuple[str, str]] = frozenset({
    ("rn", "m"), ("m", "rn"),
    ("vv", "w"), ("w", "vv"),
    ("cl", "d"), ("d", "cl"),
    ("ii", "u"), ("u", "ii"),
})

_SALT_NOISE_SUFFIXES = (
    "hydrochloride", "hcl", "sodium", "potassium", "calcium", "magnesium",
    "succinate", "tartrate", "maleate", "fumarate", "besylate", "mesylate",
    "proxetil", "axetil", "trihydrate", "dihydrate", "monohydrate",
    "anhydrous", "phosphate", "sulphate", "sulfate", "acetate",
    "extended release", "sustained release", "ip", "bp", "usp",
)

_SALT_ALIASES = {
    "acetaminophen": "paracetamol",
    "amoxicillin": "amoxycillin",
    "acetylsalicylic acid": "aspirin",
    "levothyroxine": "thyroxine",
    "chlordiazepoxide": "chlordiazepoxide",
    "clavulanate": "clavulanic acid",
}

# Curated high-alert LASA brand/generic confusion pairs mapped symmetrically.
HIGH_ALERT_LASA_PAIRS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "lasix": (("losar", "Losar 50 Tablet", "Losartan (50mg)"),),
    "losar": (("lasix", "Lasix Tablet", "Furosemide (40mg)"),),
    "atarax": (("ativan", "Ativan 2mg Tablet", "Lorazepam (2mg)"),),
    "ativan": (("atarax", "Atarax 25mg Tablet", "Hydroxyzine (25mg)"),),
    "celebrex": (("celexa", "Celexa 10mg Tablet", "Citalopram (10mg)"),),
    "celexa": (("celebrex", "Celebrex 200mg Capsule", "Celecoxib (200mg)"),),
    "metolar": (("metrogyl", "Metrogyl 400 Tablet", "Metronidazole (400mg)"),),
    "metrogyl": (("metolar", "Metolar XR 25 Capsule", "Metoprolol Succinate (23.75mg)"),),
    "lamictal": (("lamisil", "Lamisil 250mg Tablet", "Terbinafine (250mg)"),),
    "lamisil": (("lamictal", "Lamictal 25mg Dispersible Tablet", "Lamotrigine (25mg)"),),
    "taxim o": (("taxim", "Taxim 1gm Injection", "Cefotaxime (1000mg)"),),
    "taxim": (("taxim o", "Taxim-O 200 Tablet", "Cefixime (200mg)"),),
    "amaryl": (("reminyl", "Reminyl 4mg Tablet", "Galantamine (4mg)"),),
    "glipizide": (("glyburide", "Glyburide 5mg Tablet", "Glibenclamide (5mg)"),),
    "glyburide": (("glipizide", "Glipizide 5mg Tablet", "Glipizide (5mg)"),),
    "cefixime": (("cefuroxime", "Cefuroxime 500mg Tablet", "Cefuroxime (500mg)"),),
    "cefuroxime": (("cefixime", "Cefixime 200mg Tablet", "Cefixime (200mg)"),),
    "hydroxyzine": (("hydralazine", "Hydralazine 25mg Tablet", "Hydralazine (25mg)"),),
    "hydralazine": (("hydroxyzine", "Hydroxyzine 25mg Tablet", "Hydroxyzine (25mg)"),),
    "tramadol": (("trazodone", "Trazodone 50mg Tablet", "Trazodone (50mg)"),),
    "trazodone": (("tramadol", "Tramadol 50mg Capsule", "Tramadol (50mg)"),),
}

DUPLICATE_SALT_MESSAGE = "Duplicate active ingredient detected — verify with pharmacist/clinician"
LASA_REVIEW_REASON_PREFIX = "Look-alike/sound-alike (LASA) risk: verify against "


def normalize_for_linking(value: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(value or "").lower())).strip()


def extract_brand_stem(value: str) -> str:
    normalized = normalize_for_linking(value)
    if not normalized:
        return ""
    tokens = normalized.split()
    while len(tokens) > 1:
        tail = tokens[-1]
        if tail in STEM_STRIP_TOKENS or DOSAGE_TOKEN_RE.fullmatch(tail):
            tokens.pop()
            continue
        break
    while len(tokens) > 1 and tokens[-1] in STEM_STRIP_TOKENS:
        tokens.pop()
    return " ".join(tokens).strip()


def ocr_normalize_variants(text: str) -> list[str]:
    base = normalize_for_linking(text)
    if not base:
        return []
    digram_fixed = (
        base.replace("rn", "m")
        .replace("vv", "w")
        .replace("cl", "d")
        .replace("ii", "u")
    )
    primary = (
        digram_fixed.replace("0", "o")
        .replace("5", "s")
        .replace("8", "b")
        .replace("1", "l")
    )
    variants = [base, primary]
    if "1" in digram_fixed:
        variants.append(
            digram_fixed.replace("0", "o")
            .replace("5", "s")
            .replace("8", "b")
            .replace("1", "i")
        )
    deduped: list[str] = []
    for item in variants:
        cleaned = " ".join(item.split())
        if cleaned and cleaned not in deduped:
            deduped.append(cleaned)
    return deduped


def phonetic_key(text: str) -> str:
    letters = re.sub(r"[^a-z]+", "", normalize_for_linking(text))
    if not letters:
        return ""
    transformed = (
        letters.replace("ph", "f")
        .replace("ck", "k")
        .replace("qu", "k")
        .replace("q", "k")
        .replace("z", "s")
        .replace("x", "ks")
        .replace("v", "f")
        .replace("y", "i")
    )
    transformed = re.sub(r"c(?=[ei])", "s", transformed)
    transformed = transformed.replace("c", "k")
    collapsed: list[str] = []
    for ch in transformed:
        if not collapsed or collapsed[-1] != ch:
            collapsed.append(ch)
    if not collapsed:
        return ""
    head = collapsed[0]
    tail = [ch for ch in collapsed[1:] if ch not in {"a", "e", "i", "o", "u"}]
    return head + "".join(tail)


def extract_trigrams(text: str) -> list[str]:
    cleaned = normalize_for_linking(text)
    if len(cleaned) < 3:
        return []
    seen: list[str] = []
    for idx in range(len(cleaned) - 2):
        gram = cleaned[idx : idx + 3]
        if gram not in seen:
            seen.append(gram)
    return seen


def ocr_weighted_distance(a: str, b: str) -> float:
    """Compute OCR-confusion weighted edit distance between two normalized strings."""
    s1 = normalize_for_linking(a)
    s2 = normalize_for_linking(b)
    if s1 == s2:
        return 0.0
    n, m = len(s1), len(s2)
    if n == 0:
        return float(m)
    if m == 0:
        return float(n)

    dp: list[list[float]] = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        ch = s1[i - 1]
        dp[i][0] = dp[i - 1][0] + (0.20 if ch == " " else 1.0)
    for j in range(1, m + 1):
        ch = s2[j - 1]
        dp[0][j] = dp[0][j - 1] + (0.20 if ch == " " else 1.0)

    for i in range(1, n + 1):
        c1 = s1[i - 1]
        for j in range(1, m + 1):
            c2 = s2[j - 1]
            if c1 == c2:
                sub_cost = 0.0
            elif (c1, c2) in _SINGLE_OCR_CONFUSIONS:
                sub_cost = 0.25
            else:
                sub_cost = 1.0

            del_cost = 0.20 if c1 == " " else 1.0
            ins_cost = 0.20 if c2 == " " else 1.0

            best = min(
                dp[i - 1][j] + del_cost,
                dp[i][j - 1] + ins_cost,
                dp[i - 1][j - 1] + sub_cost,
            )

            # Multi-character OCR digrams (rn<->m, vv<->w, cl<->d, ii<->u).
            if i >= 2 and (s1[i - 2 : i], c2) in _DIGRAM_OCR_CONFUSIONS:
                best = min(best, dp[i - 2][j - 1] + 0.25)
            if j >= 2 and (c1, s2[j - 2 : j]) in _DIGRAM_OCR_CONFUSIONS:
                best = min(best, dp[i - 1][j - 2] + 0.25)

            # Adjacent transposition.
            if i >= 2 and j >= 2 and s1[i - 1] == s2[j - 2] and s1[i - 2] == s2[j - 1] and c1 != c2:
                best = min(best, dp[i - 2][j - 2] + 0.50)

            dp[i][j] = best

    return dp[n][m]


# LASA-safe cursive fuzzy grounding thresholds (used only when exact + OCR-normalized lookup miss).
FUZZY_GROUND_MIN_EDIT_SIM = 0.74
FUZZY_GROUND_MIN_JW = 0.88
FUZZY_GROUND_MIN_SCORE = 0.86
FUZZY_GROUND_MIN_MARGIN = 0.03
FUZZY_GROUND_MAX_EDIT_DIST = 2
FUZZY_GROUND_LASA_MARGIN = 0.08
FUZZY_GROUND_MAX_SUGGESTIONS = 5


def ocr_similarity(a: str, b: str) -> float:
    s1 = normalize_for_linking(a)
    s2 = normalize_for_linking(b)
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    denom = max(len(s1), len(s2), 1)
    return max(0.0, 1.0 - (ocr_weighted_distance(s1, s2) / denom))


def jaro_winkler_similarity(a: str, b: str) -> float:
    """Compute Jaro-Winkler similarity (0.0 to 1.0) on normalized strings."""
    s1 = normalize_for_linking(a)
    s2 = normalize_for_linking(b)
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0
    len1, len2 = len(s1), len(s2)
    match_dist = max(max(len1, len2) // 2 - 1, 0)
    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        lo = max(0, i - match_dist)
        hi = min(i + match_dist + 1, len2)
        for j in range(lo, hi):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break
    if not matches:
        return 0.0
    transpositions = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1
    jaro = (matches / len1 + matches / len2 + (matches - transpositions / 2.0) / matches) / 3.0
    prefix = 0
    for c1, c2 in zip(s1, s2):
        if c1 == c2 and prefix < 4:
            prefix += 1
        else:
            break
    return jaro + prefix * 0.1 * (1.0 - jaro)


def are_lasa_confusion_pair(stem_a: str, stem_b: str) -> bool:
    """Return True when two brand/generic stems belong to a curated LASA confusion pair."""
    a = extract_brand_stem(stem_a) or normalize_for_linking(stem_a)
    b = extract_brand_stem(stem_b) or normalize_for_linking(stem_b)
    if not a or not b or a == b:
        return False
    for neighbor_stem, _disp, _comp in HIGH_ALERT_LASA_PAIRS.get(a, ()):
        if neighbor_stem == b:
            return True
    for neighbor_stem, _disp, _comp in HIGH_ALERT_LASA_PAIRS.get(b, ()):
        if neighbor_stem == a:
            return True
    return False


def parse_strength_mg(text: str) -> float | None:
    if not text:
        return None
    matches = re.findall(r"(\d+(?:\.\d+)?)\s*(mcg|mg|g)\b", str(text), flags=re.IGNORECASE)
    if len(matches) != 1:
        return None
    raw_num, unit = matches[0]
    scales = {"g": 1000.0, "mg": 1.0, "mcg": 0.001}
    return float(raw_num) * scales[unit.lower()]


def _extract_candidate_form(candidate_name: str, candidate_form: str) -> str:
    combined = f"{candidate_name} {candidate_form}".lower()
    for token, canonical in (
        ("tablet", "tablet"),
        ("capsule", "capsule"),
        ("syrup", "syrup"),
        ("suspension", "suspension"),
        ("injection", "injection"),
        ("cream", "cream"),
        ("ointment", "ointment"),
        ("gel", "gel"),
        ("drops", "drops"),
    ):
        if re.search(rf"\b{token}s?\b", combined):
            return canonical
    return ""


def coherence_adjustment(
    candidate_name: str,
    candidate_composition: str,
    candidate_form: str,
    expected_dosage: str = "",
    expected_form: str = "",
) -> float:
    """Boost candidates whose strength/form agrees with the prescription line."""
    delta = 0.0
    exp_mg = parse_strength_mg(expected_dosage)
    if exp_mg is not None:
        comp_mg = parse_strength_mg(candidate_composition)
        name_mg = parse_strength_mg(candidate_name)
        cand_mg = comp_mg if comp_mg is not None else name_mg
        if cand_mg is not None:
            if abs(cand_mg - exp_mg) < 1e-6:
                delta += 0.06
            else:
                delta -= 0.08

    exp_form = str(expected_form or "").strip().lower()
    if exp_form and exp_form != "medication":
        cand_form = _extract_candidate_form(candidate_name, candidate_form)
        if cand_form:
            if cand_form == exp_form:
                delta += 0.03
            else:
                delta -= 0.05
    return delta


def parse_active_salts(composition: str) -> list[tuple[str, float | None, str]]:
    """Parse normalized active ingredient names and optional single mg strengths."""
    text = str(composition or "").strip()
    if not text:
        return []
    parts = [part.strip() for part in re.split(r"\s*\+\s*", text) if part.strip()]
    salts: list[tuple[str, float | None, str]] = []
    for part in parts:
        strength_match = re.search(r"(\d+(?:\.\d+)?\s*(?:mcg|mg|g|iu|ml|%))", part, flags=re.IGNORECASE)
        strength_text = strength_match.group(1).strip() if strength_match else ""
        strength_mg = parse_strength_mg(part)
        cleaned = re.sub(r"\([^)]*\)", " ", part)
        cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mcg|mg|g|iu|ml|%)(?:/\d+(?:\.\d+)?\s*(?:ml|l))?\b", " ", cleaned, flags=re.IGNORECASE)
        cleaned = normalize_for_linking(cleaned)
        for suffix in _SALT_NOISE_SUFFIXES:
            cleaned = re.sub(rf"\b{re.escape(suffix)}\b", " ", cleaned).strip()
        cleaned = " ".join(cleaned.split())
        cleaned = _SALT_ALIASES.get(cleaned, cleaned)
        if cleaned:
            salts.append((cleaned, strength_mg, strength_text))
    return salts


def normalized_salt_set(composition: str) -> frozenset[str]:
    return frozenset(salt for salt, _mg, _raw in parse_active_salts(composition))


@lru_cache(maxsize=1)
def _build_memory_stem_cache_keyed(lexicon_id: int) -> dict[str, Any]:
    return {"id": lexicon_id, "built": False}


_MEMORY_STEM_CACHE: dict[int, dict[str, Any]] = {}


def _get_memory_stem_index(lexicon: Mapping[str, Any]) -> dict[str, Any]:
    lex_id = id(lexicon)
    cached = _MEMORY_STEM_CACHE.get(lex_id)
    if cached is not None and cached.get("len") == len(lexicon):
        return cached

    stems: dict[str, tuple[str, Any]] = {}
    phonetic_map: dict[str, list[str]] = {}
    trigram_map: dict[str, list[str]] = {}
    variants_map: dict[str, list[tuple[str, Any]]] = {}

    for alias, entry in lexicon.items():
        stem = extract_brand_stem(alias)
        if len(stem) < 2:
            continue
        variants_map.setdefault(stem, []).append((alias, entry))
        existing = stems.get(stem)
        if existing is None or (not getattr(existing[1], "composition", "") and getattr(entry, "composition", "")):
            stems[stem] = (alias, entry)

    for _alias, entry in lexicon.items():
        comp = str(getattr(entry, "composition", "") or "").strip()
        if not comp:
            continue
        salts = parse_active_salts(comp)
        if len(salts) == 1:
            salt_stem = salts[0][0]
            if len(salt_stem) >= 3 and salt_stem not in stems:
                stems[salt_stem] = (salt_stem, entry)

    for stem in stems:
        pkey = phonetic_key(stem)
        if pkey:
            phonetic_map.setdefault(pkey, []).append(stem)
        for gram in extract_trigrams(stem):
            trigram_map.setdefault(gram, []).append(stem)

    payload = {
        "len": len(lexicon),
        "stems": stems,
        "phonetic": phonetic_map,
        "trigrams": trigram_map,
        "variants": variants_map,
    }
    _MEMORY_STEM_CACHE.clear()
    _MEMORY_STEM_CACHE[lex_id] = payload
    return payload


def _entry_fields(entry_or_row: Any) -> tuple[str, str, str]:
    if isinstance(entry_or_row, Mapping):
        return (
            str(entry_or_row.get("name") or ""),
            str(entry_or_row.get("composition") or ""),
            str(entry_or_row.get("dosage_form") or ""),
        )
    return (
        str(getattr(entry_or_row, "name", "") or ""),
        str(getattr(entry_or_row, "composition", "") or ""),
        str(getattr(entry_or_row, "dosage_form", "") or ""),
    )


def _passes_confidence_floor(query: str, stem: str, base_sim: float) -> bool:
    if not query or not stem:
        return False
    min_len = min(len(query), len(stem))
    if min_len < 3:
        return False
    has_ocr_markers = bool(re.search(r"[0-9]", query)) or any(
        digram in query for digram in ("rn", "vv", "cl", "ii")
    )
    if not has_ocr_markers:
        return base_sim >= 0.86 and ocr_weighted_distance(query, stem) <= 0.5
    if len(query) <= 4 or len(stem) <= 4:
        return base_sim >= 0.78 and ocr_weighted_distance(query, stem) <= 1.25
    return base_sim >= 0.78


def _best_variant_for_stem(
    stem: str,
    fallback_obj: Any,
    *,
    dosage: str = "",
    dosage_form: str = "",
    index: Any = None,
    lexicon: Mapping[str, Any] | None = None,
) -> tuple[Any, str]:
    best_obj = fallback_obj
    best_alias = stem
    best_variant_score = -999.0
    if index is not None:
        variants = index.variants_for_stem(stem, limit=25)
    elif lexicon is not None:
        variants = _get_memory_stem_index(lexicon)["variants"].get(stem, [])[:25]
    else:
        variants = []

    for alias, obj in variants:
        name, comp, form = _entry_fields(obj)
        v_score = coherence_adjustment(name, comp, form, dosage, dosage_form)
        if comp:
            v_score += 0.01
        if v_score > best_variant_score:
            best_variant_score = v_score
            best_obj = obj
            best_alias = alias
    return best_obj, best_alias


def _make_link_result(
    obj: Any,
    *,
    confidence: float,
    method: str,
    matched_alias: str,
    matched_stem: str,
    from_index: bool,
    suggestions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    key = "entry_data" if from_index else "entry"
    result = {
        key: obj,
        "confidence": confidence,
        "method": method,
        "matched_alias": matched_alias,
        "matched_stem": matched_stem,
    }
    if suggestions is not None:
        result["suggestions"] = suggestions
    return result


def _collect_fuzzy_candidates(
    ocr_queries: list[str],
    *,
    index: Any = None,
    mem: dict[str, Any] | None = None,
    trigram_limit: int = 80,
    phonetic_limit: int = 60,
) -> dict[str, Any]:
    candidate_stems: dict[str, Any] = {}
    if index is not None:
        for stem, row in index.search_trigrams(ocr_queries, limit=trigram_limit):
            candidate_stems.setdefault(stem, row)
        for variant in ocr_queries:
            pkey = phonetic_key(variant)
            if pkey:
                for stem, row in index.search_phonetic(pkey, limit=phonetic_limit):
                    candidate_stems.setdefault(stem, row)
    elif mem is not None:
        from collections import Counter

        stems_dict = mem["stems"]
        trigram_hits: Counter[str] = Counter()
        for variant in ocr_queries:
            for gram in extract_trigrams(variant):
                for stem in mem["trigrams"].get(gram, ()):
                    trigram_hits[stem] += 1
        for stem, _count in trigram_hits.most_common(trigram_limit):
            if stem not in candidate_stems:
                candidate_stems[stem] = stems_dict[stem][1]
        for variant in ocr_queries:
            pkey = phonetic_key(variant)
            if pkey:
                for stem in mem["phonetic"].get(pkey, ())[:phonetic_limit]:
                    if stem not in candidate_stems:
                        candidate_stems[stem] = stems_dict[stem][1]
    return candidate_stems


def _format_suggestion(stem: str, obj: Any, score: float) -> dict[str, Any]:
    name, comp, _form = _entry_fields(obj)
    return {
        "name": name or stem.title(),
        "stem": stem,
        "composition": comp,
        "score": round(float(score), 4),
    }


def link_medication_candidate(
    candidate_strings: list[str],
    *,
    dosage: str = "",
    dosage_form: str = "",
    index: Any = None,
    lexicon: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Link a medication candidate list via exact lookup, then OCR-aware fuzzy re-ranking."""
    if not candidate_strings:
        return None

    # 1. Exact alias lookup.
    for cand in candidate_strings:
        if index is not None:
            row = index.exact(cand)
            if row is not None:
                return _make_link_result(row, confidence=1.0, method="exact", matched_alias=cand, matched_stem=extract_brand_stem(cand), from_index=True)
        elif lexicon is not None and cand in lexicon:
            return _make_link_result(lexicon[cand], confidence=1.0, method="exact", matched_alias=cand, matched_stem=extract_brand_stem(cand), from_index=False)

    # 2. O(1) exact brand/generic stem lookup (B-tree on brand_stems.stem).
    mem = _get_memory_stem_index(lexicon) if (index is None and lexicon is not None) else None
    for cand in candidate_strings:
        cand_stem = extract_brand_stem(cand)
        if len(cand_stem) < 2:
            continue
        if index is not None:
            row = index.exact_stem(cand_stem)
            if row is not None:
                best_obj, best_alias = _best_variant_for_stem(cand_stem, row, dosage=dosage, dosage_form=dosage_form, index=index)
                return _make_link_result(best_obj, confidence=1.0, method="exact", matched_alias=best_alias, matched_stem=cand_stem, from_index=True)
        elif mem is not None and cand_stem in mem["stems"]:
            entry = mem["stems"][cand_stem][1]
            best_obj, best_alias = _best_variant_for_stem(cand_stem, entry, dosage=dosage, dosage_form=dosage_form, lexicon=lexicon)
            return _make_link_result(best_obj, confidence=1.0, method="exact", matched_alias=best_alias, matched_stem=cand_stem, from_index=False)

    # 3. O(1) OCR-normalized stem lookup before FTS5 scan.
    primary_query = candidate_strings[0]
    query_stem = extract_brand_stem(primary_query) or primary_query
    if len(query_stem) < 3:
        return None

    ocr_queries = ocr_normalize_variants(query_stem)
    for variant in ocr_queries:
        if variant == query_stem or len(variant) < 3:
            continue
        if index is not None:
            row = index.exact_stem(variant)
            if row is not None:
                best_obj, best_alias = _best_variant_for_stem(variant, row, dosage=dosage, dosage_form=dosage_form, index=index)
                conf = round(min(0.99, max(0.0, ocr_similarity(query_stem, variant))), 4)
                return _make_link_result(best_obj, confidence=conf, method="fuzzy_ocr", matched_alias=best_alias, matched_stem=variant, from_index=True)
        elif mem is not None and variant in mem["stems"]:
            entry = mem["stems"][variant][1]
            best_obj, best_alias = _best_variant_for_stem(variant, entry, dosage=dosage, dosage_form=dosage_form, lexicon=lexicon)
            conf = round(min(0.99, max(0.0, ocr_similarity(query_stem, variant))), 4)
            return _make_link_result(best_obj, confidence=conf, method="fuzzy_ocr", matched_alias=best_alias, matched_stem=variant, from_index=False)

    # 4. Candidate retrieval via FTS5 trigram + phonetic index (or lazy memory cache).
    candidate_stems = _collect_fuzzy_candidates(ocr_queries, index=index, mem=mem)

    best_stem = ""
    best_base_sim = 0.0
    best_rank_score = -1.0
    best_obj: Any = None

    for stem, obj in candidate_stems.items():
        base_sim = ocr_similarity(query_stem, stem)
        if not _passes_confidence_floor(query_stem, stem, base_sim):
            continue
        name, comp, form = _entry_fields(obj)
        rank_score = base_sim + coherence_adjustment(name, comp, form, dosage, dosage_form)
        if rank_score > best_rank_score:
            best_rank_score = rank_score
            best_base_sim = base_sim
            best_stem = stem
            best_obj = obj

    if best_stem and best_obj is not None:
        best_obj, best_alias = _best_variant_for_stem(
            best_stem, best_obj, dosage=dosage, dosage_form=dosage_form, index=index, lexicon=lexicon,
        )
        confidence = round(min(0.99, max(0.0, best_base_sim)), 4)
        return _make_link_result(
            best_obj,
            confidence=confidence,
            method="fuzzy_ocr",
            matched_alias=best_alias,
            matched_stem=best_stem,
            from_index=index is not None,
        )

    # 5. LASA-safe cursive fuzzy grounding for out-of-lexicon 1-2 char near-misses.
    # Sort and enforce margins strictly on pure orthographic + phonetic similarity
    # (never let dosage-form heuristics snap a tied antibiotic vs. cough syrup pair).
    # Ignore whitespace so short abbreviations like "M &FI" ("m fi", 3 letters)
    # do not fuzzy-ground onto 4-letter brands such as "M Fix".
    if len(query_stem.replace(" ", "")) < 4:
        return None
    query_pkey = phonetic_key(query_stem)
    scored_ground: list[tuple[float, str, Any, frozenset[str]]] = []
    for stem, obj in candidate_stems.items():
        if len(stem.replace(" ", "")) < 4:
            continue
        plain_ed = _plain_levenshtein(query_stem, stem)
        if plain_ed > FUZZY_GROUND_MAX_EDIT_DIST:
            continue
        edit_sim = ocr_similarity(query_stem, stem)
        jw_sim = jaro_winkler_similarity(query_stem, stem)
        if edit_sim < FUZZY_GROUND_MIN_EDIT_SIM or jw_sim < FUZZY_GROUND_MIN_JW:
            continue
        same_phonetic = bool(query_pkey and phonetic_key(stem) == query_pkey)
        base_combo = (0.5 * edit_sim) + (0.5 * jw_sim) + (0.04 if same_phonetic else 0.0)
        if base_combo < FUZZY_GROUND_MIN_SCORE:
            continue
        _name, comp, _form = _entry_fields(obj)
        scored_ground.append((base_combo, stem, obj, normalized_salt_set(comp)))

    if not scored_ground:
        return None

    scored_ground.sort(key=lambda row: (-row[0], row[1]))
    top_base, top_stem, top_obj, top_salts = scored_ground[0]
    suggestions = [
        _format_suggestion(stem, obj, base_combo)
        for base_combo, stem, obj, _salts in scored_ground[:FUZZY_GROUND_MAX_SUGGESTIONS]
    ]

    is_ambiguous = False
    if len(scored_ground) >= 2:
        second_base, second_stem, _second_obj, _second_salts = scored_ground[1]
        if (top_base - second_base) < FUZZY_GROUND_MIN_MARGIN:
            is_ambiguous = True
        else:
            for cand_base, cand_stem, _cand_obj, cand_salts in scored_ground[1:]:
                if (top_base - cand_base) > FUZZY_GROUND_LASA_MARGIN:
                    break
                if are_lasa_confusion_pair(top_stem, cand_stem) and (
                    not top_salts or not cand_salts or top_salts != cand_salts
                ):
                    is_ambiguous = True
                    break

    if is_ambiguous:
        return _make_link_result(
            None,
            confidence=round(min(0.99, max(0.0, top_base)), 4),
            method="ambiguous_fuzzy",
            matched_alias="",
            matched_stem="",
            from_index=index is not None,
            suggestions=suggestions,
        )

    best_obj, best_alias = _best_variant_for_stem(
        top_stem, top_obj, dosage=dosage, dosage_form=dosage_form, index=index, lexicon=lexicon,
    )
    confidence = round(min(0.99, max(0.0, top_base)), 4)
    return _make_link_result(
        best_obj,
        confidence=confidence,
        method="fuzzy_ground",
        matched_alias=best_alias,
        matched_stem=top_stem,
        from_index=index is not None,
        suggestions=suggestions[:3],
    )


_LASA_CACHE: dict[tuple[str, str, frozenset[str], str], dict[str, Any]] = {}


def _plain_levenshtein(a: str, b: str) -> int:
    s1 = normalize_for_linking(a)
    s2 = normalize_for_linking(b)
    if s1 == s2:
        return 0
    if not s1:
        return len(s2)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def _shares_brand_root(stem: str, cand_stem: str) -> bool:
    s1 = normalize_for_linking(stem)
    s2 = normalize_for_linking(cand_stem)
    if not s1 or not s2:
        return False
    if s2.startswith(s1) or s1.startswith(s2):
        return True
    tok1 = s1.split()[0]
    tok2 = s2.split()[0]
    return min(len(tok1), len(tok2)) >= 3 and tok1[:3] == tok2[:3]


def _distinct_medicine_count(
    cand_stem: str,
    *,
    index: Any = None,
    mem: dict[str, Any] | None = None,
) -> int:
    if index is not None:
        if hasattr(index, "distinct_medicine_count_for_stem"):
            return int(index.distinct_medicine_count_for_stem(cand_stem))
        return len({
            normalize_for_linking(_entry_fields(row)[0])
            for _alias, row in index.variants_for_stem(cand_stem, limit=10)
        })
    if mem is not None:
        return len({
            normalize_for_linking(_entry_fields(entry)[0])
            for _alias, entry in mem["variants"].get(cand_stem, ())
        })
    return 0


def check_lasa_risk(
    matched_name: str,
    matched_composition: str,
    *,
    matched_alias: str = "",
    match_method: str = "exact",
    index: Any = None,
    lexicon: Mapping[str, Any] | None = None,
    limit: int = 3,
) -> dict[str, Any]:
    """Flag look-alike/sound-alike neighbors that carry a DIFFERENT active salt."""
    stem = extract_brand_stem(matched_alias or matched_name)
    if len(stem) < 3:
        return {"lasa_risk": False, "lasa_neighbors": []}

    my_salts = normalized_salt_set(matched_composition)
    if not my_salts:
        # Infer salt when the matched name itself is a single-ingredient generic.
        my_salts = frozenset({_SALT_ALIASES.get(stem, stem)}) if stem in HIGH_ALERT_LASA_PAIRS else frozenset()

    backend_tag = str(getattr(index, "path", "")) if index is not None else f"mem:{len(lexicon) if lexicon is not None else 0}"
    method_key = str(match_method or "exact")
    cache_key = (backend_tag, stem, my_salts, method_key)
    cached = _LASA_CACHE.get(cache_key)
    if cached is not None:
        return cached

    candidates: list[tuple[str, str, str, float]] = []
    seen_stems: set[str] = {stem}

    # 1. Curated high-alert clinical LASA pairs.
    for neighbor_stem, display_name, fallback_comp in HIGH_ALERT_LASA_PAIRS.get(stem, ()):
        comp = fallback_comp
        if index is not None:
            variants = index.variants_for_stem(neighbor_stem, limit=3)
            for _alias, row in variants:
                if row.get("composition"):
                    display_name = row["name"]
                    comp = row["composition"]
                    break
        elif lexicon is not None:
            for _alias, entry in _get_memory_stem_index(lexicon)["variants"].get(neighbor_stem, ())[:3]:
                if getattr(entry, "composition", ""):
                    display_name = entry.name
                    comp = entry.composition
                    break
        cand_salts = normalized_salt_set(comp)
        if cand_salts and my_salts and cand_salts == my_salts:
            continue
        seen_stems.add(neighbor_stem)
        candidates.append((neighbor_stem, display_name, comp, round(max(0.85, ocr_similarity(stem, neighbor_stem)), 4)))

    # 2. Dynamic lexicon neighbors via phonetic key first, then FTS5 trigram only if not already flagged.
    if not candidates:
        dynamic_rows: list[tuple[str, Any]] = []
        mem: dict[str, Any] | None = None
        if index is not None:
            pkey = phonetic_key(stem)
            if pkey:
                dynamic_rows.extend(index.search_phonetic(pkey, limit=25))
            if not dynamic_rows:
                dynamic_rows.extend(index.search_trigrams([stem], limit=25))
            is_large_lexicon = hasattr(index, "stem_count") and index.stem_count() >= 100
        elif lexicon is not None:
            mem = _get_memory_stem_index(lexicon)
            stems_dict = mem["stems"]
            pkey = phonetic_key(stem)
            if pkey:
                for cand_stem in mem["phonetic"].get(pkey, ())[:25]:
                    dynamic_rows.append((cand_stem, stems_dict[cand_stem][1]))
            if not dynamic_rows:
                for gram in extract_trigrams(stem):
                    for cand_stem in mem["trigrams"].get(gram, ())[:20]:
                        dynamic_rows.append((cand_stem, stems_dict[cand_stem][1]))
            is_large_lexicon = len(lexicon) >= 500
        else:
            is_large_lexicon = False

        my_pkey = phonetic_key(stem)
        for cand_stem, obj in dynamic_rows:
            if cand_stem in seen_stems or len(cand_stem) < 4 or len(stem) < 4:
                continue
            name, comp, _form = _entry_fields(obj)
            cand_salts = normalized_salt_set(comp)
            if not cand_salts or not my_salts:
                continue
            # Same active salt is NOT a LASA hazard.
            if cand_salts == my_salts:
                continue
            # Suppress combo/superset extensions of the same brand root (e.g., Telma -> Telmi A, Azithral -> Azithral-A).
            if my_salts < cand_salts and _shares_brand_root(stem, cand_stem):
                continue
            # Filter obscure single-entry noise neighbors in large production lexicons.
            if is_large_lexicon and _distinct_medicine_count(cand_stem, index=index, mem=mem) < 2:
                continue

            sim = ocr_similarity(stem, cand_stem)
            if len(stem) <= 5:
                if not (sim >= 0.90 and ocr_weighted_distance(stem, cand_stem) <= 0.45):
                    continue
            elif method_key == "exact":
                if not (sim >= 0.88 and _plain_levenshtein(stem, cand_stem) <= 1):
                    continue
            else:
                same_phonetic = bool(my_pkey and phonetic_key(cand_stem) == my_pkey)
                if not (sim >= 0.80 or (same_phonetic and sim >= 0.72)):
                    continue

            seen_stems.add(cand_stem)
            candidates.append((cand_stem, name, comp, round(sim, 4)))

    candidates.sort(key=lambda item: (-item[3], item[1]))
    top = [
        {"name": name, "composition": comp, "similarity": sim}
        for _stem, name, comp, sim in candidates[:limit]
    ]
    result = {"lasa_risk": bool(top), "lasa_neighbors": top}
    if len(_LASA_CACHE) >= 2048:
        _LASA_CACHE.clear()
    _LASA_CACHE[cache_key] = result
    return result


def detect_duplicate_salts(
    medications: list[dict[str, Any]],
    fallback_compositions: list[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Detect shared active ingredients across 2+ medications on the same prescription."""
    salt_occurrences: dict[str, list[tuple[int, dict[str, Any], float | None, str]]] = {}

    for index, med in enumerate(medications):
        composition = str(med.get("composition") or "").strip()
        if not composition and fallback_compositions and index < len(fallback_compositions):
            composition = str(fallback_compositions[index] or "").strip()
        salts = parse_active_salts(composition)
        if not salts:
            # Fallback for unmatched generic names when composition wasn't hydrated.
            stem = extract_brand_stem(str(med.get("name") or ""))
            canonical_salt = _SALT_ALIASES.get(stem, stem)
            if canonical_salt and canonical_salt not in {"unknown", "unknown medication"} and len(canonical_salt) >= 4:
                dosage_str = str(med.get("dosage") or "")
                salts = [(canonical_salt, parse_strength_mg(dosage_str), dosage_str if dosage_str != "N/A" else "")]
        seen_in_med: set[str] = set()
        for salt_name, strength_mg, strength_raw in salts:
            if salt_name in seen_in_med:
                continue
            seen_in_med.add(salt_name)
            salt_occurrences.setdefault(salt_name, []).append((index, med, strength_mg, strength_raw))

    duplicate_salts: list[str] = []
    warnings: list[dict[str, Any]] = []

    for salt_name in sorted(salt_occurrences):
        occurrences = salt_occurrences[salt_name]
        if len(occurrences) < 2:
            continue
        duplicate_salts.append(salt_name)
        involved_meds: list[dict[str, str]] = []
        mg_values: list[float] = []
        all_numeric = True
        for _idx, med, strength_mg, strength_raw in occurrences:
            med_strength = strength_raw or str(med.get("dosage") or "N/A")
            involved_meds.append({"name": str(med.get("name") or "Unknown"), "strength": med_strength})
            if strength_mg is None:
                all_numeric = False
            else:
                mg_values.append(strength_mg)

            med["requires_review"] = True
            reasons = list(med.get("review_reasons") or [])
            if DUPLICATE_SALT_MESSAGE not in reasons:
                reasons.append(DUPLICATE_SALT_MESSAGE)
            med["review_reasons"] = reasons

        warnings.append({
            "salt": salt_name,
            "display_salt": salt_name.title(),
            "medications": involved_meds,
            "cumulative_strength_mg": round(sum(mg_values), 2) if all_numeric and mg_values else None,
            "message": DUPLICATE_SALT_MESSAGE,
        })

    return duplicate_salts, warnings
