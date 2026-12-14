from __future__ import annotations

import fitz
import pytest
from fastapi.testclient import TestClient

from simpliscribe import inference
from simpliscribe.benchmark import (
    format_comparison_table,
    format_scoreboard,
    run_benchmark,
)
from simpliscribe.inference import enrich_medications, structure_medications
from simpliscribe.main import app
from simpliscribe.reporting import build_pdf_report
from simpliscribe.schemas import MedicationItem
from simpliscribe.sig_compiler import compile_sig


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        (
            "Tab Pan 40 mg 1-0-1 AC x 5d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "before_food", "duration_days": 5, "daily_units": 2, "total_units": 10},
        ),
        (
            "Tab Rosuvas 10 mg 0-0-1 HS x 14d",
            {"morning": 0, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 14, "daily_units": 1, "total_units": 14, "is_bedtime": True},
        ),
        (
            "Tab Telma 40 mg 1-0-0 x 30d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 30, "daily_units": 1, "total_units": 30},
        ),
        (
            "Tab Paracetamol 500 mg 0-1-0 x 3d",
            {"morning": 0, "afternoon": 1, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 3, "daily_units": 1, "total_units": 3},
        ),
        (
            "Tab Dolo 650 mg 1-0-1-0 PC x 5d",
            {"morning": 1, "afternoon": 0, "evening": 1, "night": 0, "meal_relation": "after_food", "duration_days": 5, "daily_units": 2, "total_units": 10},
        ),
        (
            "Tab Zerodol-P BD PC x 7d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "after_food", "duration_days": 7, "daily_units": 2, "total_units": 14},
        ),
        (
            "Tab Metformin 500 mg BID AF x 2 wks",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "after_food", "duration_days": 14, "daily_units": 2, "total_units": 28},
        ),
        (
            "Tab Dolo 650 mg 1/2 tab SOS x 3d",
            {"morning": 0, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 3, "daily_units": None, "total_units": None, "is_sos": True},
        ),
        (
            "Tab Crocin 500 mg PRN x 5d",
            {"morning": 0, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 5, "daily_units": None, "total_units": None, "is_sos": True},
        ),
        (
            "Tab Metrogyl 400 mg TID x 3d",
            {"morning": 1, "afternoon": 1, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 3, "daily_units": 3, "total_units": 9},
        ),
        (
            "Tab Augmentin 625 mg TDS PC x 10/7",
            {"morning": 1, "afternoon": 1, "evening": 0, "night": 1, "meal_relation": "after_food", "duration_days": 10, "daily_units": 3, "total_units": 30},
        ),
        (
            "Tab Paracetamol 500 mg QID x 5d",
            {"morning": 1, "afternoon": 1, "evening": 1, "night": 1, "meal_relation": "any", "duration_days": 5, "daily_units": 4, "total_units": 20},
        ),
        (
            "Tab Ecosprin 75 mg stat",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 1, "daily_units": 1, "total_units": 1, "is_stat": True},
        ),
        (
            "Tab Augmentin 625 mg Q8H x 5d",
            {"morning": 1, "afternoon": 1, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 5, "daily_units": 3, "total_units": 15},
        ),
        (
            "Tab Paracetamol 500 mg Q6H x 2d",
            {"morning": 1, "afternoon": 1, "evening": 1, "night": 1, "meal_relation": "any", "duration_days": 2, "daily_units": 4, "total_units": 8},
        ),
        (
            "Tab Metformin 500 mg Q12H with food x 1 month",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "after_food", "duration_days": 30, "daily_units": 2, "total_units": 60},
        ),
        (
            "Tab Thyronorm 50 mcg OD empty stomach x 30d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "before_food", "duration_days": 30, "daily_units": 1, "total_units": 30},
        ),
        (
            "Tab Pan 40 mg OD BF for 1 week",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "before_food", "duration_days": 7, "daily_units": 1, "total_units": 7},
        ),
        (
            "Tab Atorva 10 mg QHS x 14d",
            {"morning": 0, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 14, "daily_units": 1, "total_units": 14, "is_bedtime": True},
        ),
        (
            "Tab Shelcal 500 mg QOD x 10d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 10, "daily_units": 0.5, "total_units": 5, "is_alternate_days": True},
        ),
        (
            "Tab Shelcal 500 mg Alt days x 6d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "meal_relation": "any", "duration_days": 6, "daily_units": 0.5, "total_units": 3, "is_alternate_days": True},
        ),
        (
            "Tab Amoxycillin 500 mg 1-1-1 x 1 week",
            {"morning": 1, "afternoon": 1, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 7, "daily_units": 3, "total_units": 21},
        ),
        (
            "Tab Glycomet 500 mg 1.0.1 x 5d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 5, "daily_units": 2, "total_units": 10},
        ),
        (
            "Tab Metformin 500 mg 1 - 0 - 1 x 5d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 5, "daily_units": 2, "total_units": 10},
        ),
        (
            "Tab Metformin 500 mg 1–0–1 x 5d",
            {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "meal_relation": "any", "duration_days": 5, "daily_units": 2, "total_units": 10},
        ),
        (
            "Tab Dolo 650 mg 2-0-2 x 3d",
            {"morning": 2, "afternoon": 0, "evening": 0, "night": 2, "meal_relation": "any", "duration_days": 3, "daily_units": 4, "total_units": 12},
        ),
        (
            "Tab Aten 25 mg 1/2-0-1/2 x 10d",
            {"morning": 0.5, "afternoon": 0, "evening": 0, "night": 0.5, "meal_relation": "any", "duration_days": 10, "daily_units": 1, "total_units": 10},
        ),
        (
            "Tab Aten 25 mg 0.5-0-0.5 x 5d",
            {"morning": 0.5, "afternoon": 0, "evening": 0, "night": 0.5, "meal_relation": "any", "duration_days": 5, "daily_units": 1, "total_units": 5},
        ),
    ],
)
def test_compile_sig_supported_patterns(raw_text, expected):
    sig, flags = compile_sig(raw_text=raw_text)
    for key, expected_value in expected.items():
        assert sig[key] == expected_value, f"{raw_text} mismatch for {key}: got {sig[key]}"
    assert flags == []


@pytest.mark.parametrize(
    ("frequency", "duration", "expected"),
    [
        ("once daily", "5 days", {"morning": 1, "afternoon": 0, "evening": 0, "night": 0, "daily_units": 1, "total_units": 5}),
        ("twice daily", "7 days", {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "daily_units": 2, "total_units": 14}),
        ("thrice daily", "3 days", {"morning": 1, "afternoon": 1, "evening": 0, "night": 1, "daily_units": 3, "total_units": 9}),
        ("at bedtime", "14 days", {"morning": 0, "afternoon": 0, "evening": 0, "night": 1, "daily_units": 1, "total_units": 14, "is_bedtime": True}),
        ("as needed", "5 days", {"morning": 0, "afternoon": 0, "evening": 0, "night": 0, "daily_units": None, "total_units": None, "is_sos": True}),
        ("twice daily", "N/A", {"morning": 1, "afternoon": 0, "evening": 0, "night": 1, "daily_units": 2, "total_units": None}),
    ],
)
def test_compile_sig_natural_language_and_unknown_duration_math(frequency, duration, expected):
    sig, flags = compile_sig(frequency=frequency, duration=duration)
    for key, expected_value in expected.items():
        assert sig[key] == expected_value
    assert flags == []


def test_dispensing_math_halves_and_human_schedule():
    sig, flags = compile_sig(raw_text="Tab Pan 40 mg 1-0-1 PC x 5d")
    assert sig["daily_units"] == 2
    assert sig["total_units"] == 10
    assert "1 morning, 1 night" in sig["human_schedule"]
    assert "after food" in sig["human_schedule"]
    assert "for 5 days (10 units)" in sig["human_schedule"]
    assert flags == []

    half_sig, half_flags = compile_sig(raw_text="Tab Aten 25 mg 1/2-0-0 x 5d", dosage_form="Tablet")
    assert half_sig["daily_units"] == 0.5
    assert half_sig["total_units"] == 2.5
    assert half_flags == []


@pytest.mark.parametrize("form", ["Capsule", "Injection", "Inhaler", "Eye Drops"])
def test_flag_fractional_unsplit_form_escalates_review(form):
    sig, flags = compile_sig(raw_text="0.5-0-0.5 x 5d", dosage_form=form)
    assert sig["daily_units"] == 1
    assert any("non-splittable" in flag.lower() and "verify with pharmacist/clinician" in flag.lower() for flag in flags)

    # Tablets are splittable and should not trigger this flag.
    _tab_sig, tab_flags = compile_sig(raw_text="0.5-0-0.5 x 5d", dosage_form="Tablet")
    assert tab_flags == []


def test_flag_extreme_duration_antimicrobial_and_any_drug():
    _sig, abx_flags = compile_sig(
        raw_text="Tab Azithral 500 mg OD x 100d",
        medication_name="Azithral",
        composition="Azithromycin (500mg)",
    )
    assert any("antimicrobial" in flag.lower() and "verify with pharmacist/clinician" in flag.lower() for flag in abx_flags)

    _sig_long, long_flags = compile_sig(
        raw_text="Tab Shelcal 500 mg OD x 400d",
        medication_name="Shelcal",
    )
    assert any("365 days" in flag and "verify with pharmacist/clinician" in flag.lower() for flag in long_flags)

    # Chronic 30-day statin should NOT trigger extreme duration.
    _sig_ok, ok_flags = compile_sig(
        raw_text="Tab Atorva 10 mg HS x 30d",
        medication_name="Atorva",
    )
    assert ok_flags == []


def test_flag_high_unit_count_anomaly():
    _sig_slot, slot_flags = compile_sig(raw_text="Tab Dolo 650 mg 5-0-0 x 3d")
    assert any("unit count" in flag.lower() and "verify with pharmacist/clinician" in flag.lower() for flag in slot_flags)

    _sig_day, day_flags = compile_sig(raw_text="Tab Dolo 650 mg 4-4-4-4 x 3d")
    assert any("unit count" in flag.lower() and "verify with pharmacist/clinician" in flag.lower() for flag in day_flags)


def test_flag_incomplete_dosing_instructions_and_pipeline_escalation():
    result = structure_medications("Tab Atorvastatin 10 mg for 30 days")
    med = result["medications"][0]
    assert med["requires_review"] is True
    assert any("incomplete dosing instructions" in flag.lower() for flag in med["dosing_flags"])
    assert any("verify with pharmacist/clinician" in reason.lower() for reason in med["review_reasons"])

    # Fractional capsule escalates requires_review=True via pipeline.
    cap_result = structure_medications("Cap Omez 20 mg 1/2-0-0 x 5d")
    cap_med = cap_result["medications"][0]
    assert cap_med["requires_review"] is True
    assert any("non-splittable" in flag.lower() for flag in cap_med["dosing_flags"])

    # Endpoint enrich_medications path also compiles sig and flags.
    enriched = enrich_medications([
        {
            "name": "Pan",
            "category": "Gastro",
            "type": "Tablet",
            "dosage": "40 mg",
            "frequency": "twice daily",
            "duration": "5 days",
            "insight": "Take before food.",
        },
        {
            "name": "Omez",
            "category": "Gastro",
            "type": "Capsule",
            "dosage": "0.5 capsule",
            "frequency": "once daily",
            "duration": "5 days",
            "insight": "Take before food.",
        },
    ])
    assert enriched[0]["sig"]["total_units"] == 10
    assert enriched[1]["dosing_flags"]
    assert enriched[1]["requires_review"] is True


def test_medication_item_schema_backward_compatibility():
    legacy = MedicationItem(name="Paracetamol", dosage="500 mg", frequency="once daily", duration="5 days")
    assert legacy.sig is None
    assert legacy.dosing_flags == []

    sig, flags = compile_sig(raw_text="Tab Pan 40 mg 1-0-1 AC x 5d")
    compiled = MedicationItem(name="Pan", dosage="40 mg", sig=sig, dosing_flags=flags)
    assert compiled.sig is not None
    assert compiled.sig.total_units == 10
    assert compiled.sig.meal_relation == "before_food"


def test_details_ui_and_pdf_render_with_and_without_sig(monkeypatch):
    sig, _ = compile_sig(raw_text="Tab Pan 40 mg 1-0-1 AC x 5d")
    record_with_sig = {
        "id": "synthetic-m3-ui-pdf",
        "filename": "synthetic-m3.png",
        "created_at": "2026-12-14T10:00:00+00:00",
        "prescription_state": "review_required",
        "patient_name": "Synthetic Patient",
        "doctor_name": "Dr. Synthetic",
        "date": "14-12-2026",
        "medications": [
            {
                "name": "Pan",
                "type": "Tablet",
                "dosage": "40 mg",
                "frequency": "twice daily before food",
                "duration": "5 days",
                "sig": sig,
                "dosing_flags": [],
                "requires_review": False,
            },
            {
                "name": "Omez",
                "type": "Capsule",
                "dosage": "20 mg",
                "frequency": "once daily",
                "duration": "7 days",
                "dosing_flags": ["Fractional dose specified for non-splittable capsule form — verify with pharmacist/clinician."],
                "requires_review": True,
                "review_reasons": ["Fractional dose specified for non-splittable capsule form — verify with pharmacist/clinician."],
            },
        ],
        "pipeline": {"requested_provider": "fallback", "used_provider": "fallback", "human_review_required": True},
    }
    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_args, **_kwargs: record_with_sig)
    monkeypatch.setattr(inference, "hydrate_medication_references", lambda meds: meds)

    html = TestClient(app).get("/details/synthetic-m3-ui-pdf").text
    assert "Daily dosing slots" in html
    assert "Before food" in html
    assert "10 units total" in html
    assert "non-splittable capsule form" in html

    pdf_bytes = build_pdf_report(record_with_sig, "SimpliScribe")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf_doc:
        pdf_text = "\n".join(page.get_text() for page in pdf_doc)
    assert "Daily Dosing Schedule (Verify Before Use)" in pdf_text
    assert "Before food" in pdf_text
    assert "10 units" in pdf_text
    assert "Dosing check:" in pdf_text

    # Backward-compatible legacy record without any `sig` field on medications.
    legacy_record = {
        "id": "synthetic-m3-legacy",
        "filename": "legacy.png",
        "created_at": "2026-12-14T10:00:00+00:00",
        "prescription_state": "confirmed",
        "medications": [
            {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"}
        ],
    }
    legacy_pdf = build_pdf_report(legacy_record, "SimpliScribe")
    with fitz.open(stream=legacy_pdf, filetype="pdf") as legacy_doc:
        legacy_text = "\n".join(page.get_text() for page in legacy_doc)
    assert "Daily Dosing Schedule (Verify Before Use)" in legacy_text
    assert "Dolo" in legacy_text


def test_benchmark_reports_lasa_false_positive_rate(monkeypatch):
    cases = [
        {
            "id": "c-lasa",
            "tags": ["lasa_ambiguity"],
            "raw_text": "lasa",
            "expected_medications": [{"name": "Lasix", "lasa_risk": True}],
        },
        {
            "id": "c-non-lasa",
            "tags": ["sig_codes"],
            "raw_text": "nonlasa",
            "expected_medications": [{"name": "Pan"}, {"name": "Shelcal"}],
        },
    ]
    responses = {
        "lasa": {"medications": [{"name": "Lasix", "lasa_risk": True}]},
        "nonlasa": {"medications": [{"name": "Pan", "lasa_risk": True}, {"name": "Shelcal", "lasa_risk": False}]},
    }
    monkeypatch.setattr("simpliscribe.benchmark.structure_medications", lambda text: responses[text])

    result = run_benchmark(cases)
    assert result["metrics"]["lasa_flag_recall"] == 1.0
    assert result["metrics"]["lasa_false_positive_rate"] == 0.5
    assert "lasa_fp_rate=0.5000" in format_scoreboard(result)
    assert "lasa_false_positive_rate" in format_comparison_table(result, result)
