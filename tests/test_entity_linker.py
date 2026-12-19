from __future__ import annotations

from pathlib import Path

import fitz
from fastapi.testclient import TestClient

from simpliscribe import inference
from simpliscribe.entity_linker import (
    DUPLICATE_SALT_MESSAGE,
    check_lasa_risk,
    detect_duplicate_salts,
    link_medication_candidate,
    ocr_similarity,
    ocr_weighted_distance,
    parse_active_salts,
)
from simpliscribe.inference import MedicineEntry, structure_medications
from simpliscribe.lexicon_index import RequiredLexiconIndex, is_current, write_index
from simpliscribe.main import app
from simpliscribe.reporting import build_pdf_report


def _entry(
    name: str,
    composition: str,
    dosage_form: str = "Tablet",
) -> MedicineEntry:
    return MedicineEntry(
        name=name,
        composition=composition,
        category="Allopathy",
        dosage_form=dosage_form,
        manufacturer="Synthetic Pharma",
        pack_size="10 tablets",
        therapeutic_class="",
        chemical_class="",
        action_class="",
        substitutes=(),
        uses=(),
        side_effects=(),
        sources=("Synthetic Test",),
    )


def test_ocr_weighted_distance_discounts_ocr_confusions():
    assert ocr_weighted_distance("d0l0", "dolo") == 0.5
    assert ocr_similarity("d0l0", "dolo") > 0.85
    assert ocr_weighted_distance("augrnentin", "augmentin") == 0.25
    assert ocr_weighted_distance("w0rld", "vv0rld") <= 0.5
    assert ocr_weighted_distance("clolo", "dolo") <= 0.25
    assert ocr_weighted_distance("ii", "u") == 0.25
    assert ocr_weighted_distance("58", "sb") == 0.5
    assert ocr_similarity("dolo", "xyzq") < 0.30


def test_sqlite_fts5_trigram_linker_and_dosage_form_reranking(tmp_path):
    dolo_250_syp = _entry("Dolo 250 Oral Suspension", "Paracetamol (250mg)", "Syrup")
    dolo_650_tab = _entry("Dolo 650 Tablet", "Paracetamol (650mg)", "Tablet")
    azithral_500 = _entry("Azithral 500 Tablet", "Azithromycin (500mg)", "Tablet")

    lexicon = {
        "dolo 250 oral suspension": dolo_250_syp,
        "dolo 250": dolo_250_syp,
        "dolo 650 tablet": dolo_650_tab,
        "dolo 650": dolo_650_tab,
        "azithral 500 tablet": azithral_500,
        "azithral 500": azithral_500,
    }
    index_path = tmp_path / "lexicon.sqlite"
    write_index(index_path, lexicon, "test-fp")
    index = RequiredLexiconIndex(index_path)

    linked_dolo = link_medication_candidate(
        ["d0l0"],
        dosage="650 mg",
        dosage_form="Tablet",
        index=index,
    )
    assert linked_dolo is not None
    assert linked_dolo["method"] == "fuzzy_ocr"
    assert linked_dolo["entry_data"]["name"] == "Dolo 650 Tablet"

    linked_azith = link_medication_candidate(
        ["azithra1"],
        dosage="500 mg",
        dosage_form="Tablet",
        index=index,
    )
    assert linked_azith is not None
    assert linked_azith["method"] == "fuzzy_ocr"
    assert linked_azith["entry_data"]["name"] == "Azithral 500 Tablet"

    # Strict confidence floor rejects unrelated garbage words.
    garbage = link_medication_candidate(["polyclinic"], index=index)
    assert garbage is None


def test_lasa_guard_flags_different_salt_and_suppresses_same_salt(tmp_path):
    azithral = _entry("Azithral 500 Tablet", "Azithromycin (500mg)")
    azee = _entry("Azee 500 Tablet", "Azithromycin (500mg)")
    azithro_b = _entry("Azithril 500 Tablet", "Azithromycin (500mg)")
    lasix = _entry("Lasix Tablet", "Furosemide (40mg)")
    losar = _entry("Losar 50 Tablet", "Losartan (50mg)")
    cefixime = _entry("Cefixime 200 Tablet", "Cefixime (200mg)")
    cefuroxime = _entry("Cefuroxime 500 Tablet", "Cefuroxime (500mg)")

    lexicon = {
        "azithral 500": azithral,
        "azee 500": azee,
        "azithril 500": azithro_b,
        "lasix": lasix,
        "losar 50": losar,
        "cefixime 200": cefixime,
        "cefuroxime 500": cefuroxime,
    }
    index_path = tmp_path / "lasa.sqlite"
    write_index(index_path, lexicon, "test-fp")
    index = RequiredLexiconIndex(index_path)

    # Same active salt: NOT a LASA hazard.
    same_salt = check_lasa_risk("Azithral", "Azithromycin (500mg)", matched_alias="azithral 500", index=index)
    assert same_salt["lasa_risk"] is False
    assert same_salt["lasa_neighbors"] == []

    # Different active salts in high-alert / tight edit-distance band: flagged.
    diff_salt = check_lasa_risk("Lasix", "Furosemide (40mg)", matched_alias="lasix", index=index)
    assert diff_salt["lasa_risk"] is True
    assert any("Losar" in item["name"] for item in diff_salt["lasa_neighbors"])

    cefix_lasa = check_lasa_risk("Cefixime", "Cefixime (200mg)", matched_alias="cefixime 200", index=index)
    assert cefix_lasa["lasa_risk"] is True
    assert any("Cefuroxime" in item["name"] for item in cefix_lasa["lasa_neighbors"])


def test_exact_match_lasa_and_noisy_header_rejection_in_structure_medications():
    result = structure_medications(
        "OPD Card #9081\nBP: 142/88 mmHg\nHbA1c: 7.4% | FBS: 138 mg/dL\n"
        "Tab Lasix 40 mg OD 7 days\nTab Losar 50 mg OD 30 days\n"
        "Investigations: CBC, LFT, KFT"
    )
    meds = result["medications"]
    assert [m["name"] for m in meds] == ["Lasix", "Losar"]
    assert all(m["lasa_risk"] is True for m in meds)
    assert all(m["requires_review"] is True for m in meds)


def test_detect_duplicate_salts_for_fdc_and_cumulative_dose():
    salts = parse_active_salts("Aceclofenac (100mg) + Paracetamol (325mg)")
    assert [(s, mg) for s, mg, _ in salts] == [("aceclofenac", 100.0), ("paracetamol", 325.0)]

    meds = [
        {"name": "Zerodol-P", "dosage": "N/A", "composition": "Aceclofenac (100mg) + Paracetamol (325mg)", "review_reasons": []},
        {"name": "Hifenac-P", "dosage": "N/A", "composition": "Aceclofenac (100mg) + Paracetamol (325mg)", "review_reasons": []},
    ]
    dup_names, warnings = detect_duplicate_salts(meds)
    assert dup_names == ["aceclofenac", "paracetamol"]
    assert len(warnings) == 2
    assert warnings[0]["message"] == DUPLICATE_SALT_MESSAGE
    assert warnings[0]["cumulative_strength_mg"] == 200.0
    assert warnings[1]["cumulative_strength_mg"] == 650.0
    assert all(med["requires_review"] is True for med in meds)


def test_details_page_and_pdf_render_lasa_badge_and_duplicate_salt_banner(monkeypatch):
    record = {
        "id": "synthetic-m2-ui-pdf",
        "filename": "synthetic-m2.png",
        "created_at": "2026-12-14T10:00:00+00:00",
        "prescription_state": "review_required",
        "patient_name": "Synthetic Case",
        "doctor_name": "Dr. Synthetic",
        "date": "14-12-2026",
        "medications": [
            {
                "name": "Dolo",
                "raw_extracted_name": "D0l0",
                "match_method": "fuzzy_ocr",
                "match_score": 0.875,
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "twice daily",
                "duration": "5 days",
                "composition": "Paracetamol (650mg)",
                "lasa_risk": True,
                "lasa_neighbors": [{"name": "Dolo-M", "composition": "Mefenamic Acid (500mg)", "similarity": 0.85}],
                "requires_review": True,
                "review_reasons": ["Look-alike/sound-alike (LASA) risk: verify against Dolo-M."],
            },
            {
                "name": "Crocin",
                "raw_extracted_name": "Crocin",
                "match_method": "exact",
                "match_score": 1.0,
                "type": "Tablet",
                "dosage": "500 mg",
                "frequency": "as needed",
                "duration": "3 days",
                "composition": "Paracetamol (500mg)",
                "lasa_risk": False,
                "lasa_neighbors": [],
                "requires_review": True,
                "review_reasons": [DUPLICATE_SALT_MESSAGE],
            },
        ],
        "pipeline": {
            "requested_provider": "fallback",
            "used_provider": "fallback",
            "human_review_required": True,
            "duplicate_salts": ["paracetamol"],
            "duplicate_salt_warnings": [
                {
                    "salt": "paracetamol",
                    "display_salt": "Paracetamol",
                    "medications": [
                        {"name": "Dolo", "strength": "650mg"},
                        {"name": "Crocin", "strength": "500mg"},
                    ],
                    "cumulative_strength_mg": 1150.0,
                    "message": DUPLICATE_SALT_MESSAGE,
                }
            ],
        },
    }
    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_args, **_kwargs: record)
    monkeypatch.setattr(inference, "hydrate_medication_references", lambda meds: meds)

    html = TestClient(app).get("/details/synthetic-m2-ui-pdf").text
    assert "Duplicate active ingredient detected" in html
    assert "1150.0 mg" in html
    assert "LASA risk" in html
    assert "Dolo-M" in html
    assert "OCR text: D0l0" in html

    pdf_bytes = build_pdf_report(record, "SimpliScribe")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(page.get_text() for page in pdf_doc)
    assert "Duplicate active ingredient detected" in pdf_text
    assert "LASA" in pdf_text
    assert "Dolo-M" in pdf_text


def test_real_medicine_lexicon_sqlite_is_current_with_fts5():
    index_path = Path("data/medicine_lexicon.sqlite")
    if index_path.is_file():
        assert is_current(index_path)


def test_lasa_suppresses_combo_superset_and_everyday_staples(tmp_path):
    telma = _entry("Telma 40 Tablet", "Telmisartan (40mg)")
    telmi_a = _entry("Telmi A 40mg/5mg Tablet", "Telmisartan (40mg) + Amlodipine (5mg)")
    azithral = _entry("Azithral 500 Tablet", "Azithromycin (500mg)")
    azithral_a = _entry("Azithral-A 500 Tablet SR", "Azithromycin (500mg) + Ambroxol (75mg)")
    dolo = _entry("Dolo 650 Tablet", "Paracetamol (650mg)")
    dool = _entry("Dool 500mg Tablet", "Ornidazole (500mg)")
    crocin = _entry("Crocin 1000mg Tablet", "Paracetamol (1000mg)")
    corcin = _entry("Corcin 500mg Injection", "Amikacin (500mg)")

    lexicon = {
        "telma 40": telma,
        "telmi a 40mg 5mg": telmi_a,
        "azithral 500": azithral,
        "azithral a 500": azithral_a,
        "dolo 650": dolo,
        "dool 500mg": dool,
        "crocin 1000mg": crocin,
        "corcin 500mg": corcin,
    }
    index_path = tmp_path / "lasa_specificity.sqlite"
    write_index(index_path, lexicon, "test-fp")
    index = RequiredLexiconIndex(index_path)

    # Combo/superset extensions sharing the brand root are not LASA hazards.
    assert check_lasa_risk("Telma", "Telmisartan (40mg)", matched_alias="telma 40", match_method="fuzzy_ocr", index=index)["lasa_risk"] is False
    assert check_lasa_risk("Azithral", "Azithromycin (500mg)", matched_alias="azithral 500", match_method="exact", index=index)["lasa_risk"] is False
    assert check_lasa_risk("Dolo", "Paracetamol (650mg)", matched_alias="dolo 650", match_method="exact", index=index)["lasa_risk"] is False
    assert check_lasa_risk("Crocin", "Paracetamol (1000mg)", matched_alias="crocin 1000mg", match_method="exact", index=index)["lasa_risk"] is False


def test_real_lexicon_staples_clear_while_true_lasa_pairs_fire():
    staples = structure_medications(
        "Tab Dolo 650 mg 1-0-1 5 days\n"
        "Tab Crocin 500 mg SOS 3 days\n"
        "Tab Telma 40 mg OD 30 days\n"
        "Tab Azithral 500 mg OD 3 days"
    )
    assert [m["name"] for m in staples["medications"]] == ["Dolo", "Crocin", "Telma", "Azithral"]
    assert all(m["lasa_risk"] is False for m in staples["medications"])

    true_lasa = structure_medications(
        "Tab Lasix 40 mg OD 7 days\n"
        "Tab Losar 50 mg OD 30 days\n"
        "Tab Atarax 25 mg HS 5 days\n"
        "Tab Ativan 2 mg HS 5 days\n"
        "Cap Celebrex 200 mg BD 5 days\n"
        "Tab Celexa 10 mg OD 14 days"
    )
    assert len(true_lasa["medications"]) == 6
    assert all(m["lasa_risk"] is True for m in true_lasa["medications"])

    more_lasa = structure_medications(
        "Cap Metolar XR 25 mg OD 30 days\n"
        "Tab Metrogyl 400 mg TID 5 days\n"
        "Tab Lamictal 25 mg OD 14 days\n"
        "Tab Taxim-O 200 mg BD 5 days\n"
        "Tab Amaryl 2 mg OD 30 days"
    )
    assert len(more_lasa["medications"]) == 5
    assert all(m["lasa_risk"] is True for m in more_lasa["medications"])


def test_lasa_safe_fuzzy_grounding_snaps_clear_miss_and_refuses_ambiguous_or_lasa(tmp_path):
    telmiva = _entry("Telmiva 40mg Tablet", "Telmisartan (40mg)")
    desolon = _entry("Desolon 0.02mg Tablet", "Ethinyl Estradiol (0.02mg) + Desogestrel (0.15mg)")
    melpred = _entry("Melpred 1000mg Injection", "Methylprednisolone (1000mg)")
    brodin = _entry("Brodin Syrup", "Bromhexine (8mg)")
    broden = _entry("Broden 250mg Tablet", "Ciprofloxacin (250mg)")
    lasix = _entry("Lasix Tablet", "Furosemide (40mg)")
    losar = _entry("Losar 50 Tablet", "Losartan (50mg)")

    m_fix = _entry("M Fix 200mg Tablet", "Cefixime (200mg)")

    lexicon = {
        "telmiva 40mg tablet": telmiva,
        "desolon 0.02mg tablet": desolon,
        "melpred 1000mg injection": melpred,
        "brodin syrup": brodin,
        "broden 250mg tablet": broden,
        "lasix tablet": lasix,
        "losar 50 tablet": losar,
        "m fix 200mg tablet": m_fix,
    }
    index_path = tmp_path / "fuzzy_ground.sqlite"
    write_index(index_path, lexicon, "test-fp")
    index = RequiredLexiconIndex(index_path)

    # Clear 1-char cursive near-miss snaps cleanly with fuzzy_ground.
    for raw_q, expected_stem in (("temiva", "telmiva"), ("desolen", "desolon"), ("melprid", "melpred")):
        res = link_medication_candidate([raw_q], dosage_form="Tablet", index=index)
        assert res is not None
        assert res["method"] == "fuzzy_ground"
        assert res["matched_stem"] == expected_stem

    # Exact valid lexicon drug is NEVER rewritten.
    exact_res = link_medication_candidate(["lasix"], index=index)
    assert exact_res is not None
    assert exact_res["method"] == "exact"
    assert exact_res["matched_stem"] == "lasix"

    # Tied antibiotic vs. cough syrup (Brodn -> Broden/Brodin) MUST stay ambiguous_fuzzy.
    tie_res = link_medication_candidate(["brodn"], dosage_form="Tablet", index=index)
    assert tie_res is not None
    assert tie_res["method"] == "ambiguous_fuzzy"
    assert tie_res["entry_data"] is None
    assert {s["stem"] for s in tie_res["suggestions"]} >= {"broden", "brodin"}

    # Short spaced abbreviations ("M &FI" -> "m fi", 3 letters) MUST NOT snap to "M Fix".
    assert link_medication_candidate(["M &FI"], index=index) is None

    # Real lexicon check: end-to-end build preserves raw_extracted_name and flags requires_review=True.
    parsed = structure_medications("1. Tab Desolen OD x 5 days\n2. Tab Temiva OD x 5 days")
    by_raw = {m["raw_extracted_name"]: m for m in parsed["medications"]}
    assert by_raw["Desolen"]["name"] == "Desolon"
    assert by_raw["Desolen"]["match_method"] == "fuzzy_ground"
    assert by_raw["Desolen"]["requires_review"] is True
    assert by_raw["Temiva"]["name"] == "Temiva"
    assert by_raw["Temiva"]["match_method"] == "ambiguous_fuzzy"
    assert by_raw["Temiva"]["requires_review"] is True
    assert by_raw["Temiva"].get("candidate_suggestions")


def test_junk_filter_rejects_numbered_dosage_form_prefixes():
    for noise in ("1.Tab", "1. Tab", "2.Cap", "3. Syp", "4.Inj", "5.Susp"):
        assert inference.is_junk_medication(noise) is True
    assert inference.is_junk_medication("Ambrox") is False
    parsed = structure_medications("1.Tab\nFuπOH 1-1-1 x 5 days\nAmbrox OD x 5 days")
    assert all(m["name"] != "1.Tab" for m in parsed["medications"])
    assert any(m["name"] == "Ambrox" for m in parsed["medications"])
