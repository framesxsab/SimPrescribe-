from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from scripts.generate_eval_scans import generate_eval_scans
from simpliscribe.benchmark import (
    format_comparison_table,
    format_scoreboard,
    load_case_bundle,
    main as benchmark_main,
    run_benchmark,
)
from simpliscribe.config import settings


def test_hard_text_benchmark_bundle_schema_and_categories():
    hard_path = settings.data_dir / "eval_hard_text.v1.json"
    metadata, cases = load_case_bundle(hard_path)

    assert metadata["schema_version"] == "1.0"
    assert 30 <= len(cases) <= 40

    all_tags = {tag for case in cases for tag in case.get("tags", [])}
    assert {"ocr_glyph_noise", "lasa_ambiguity", "sig_codes", "duplicate_salt", "noisy_layout"}.issubset(all_tags)

    lasa_cases = [case for case in cases if "lasa_ambiguity" in case.get("tags", [])]
    assert lasa_cases and all(
        any(med.get("lasa_risk") is True for med in case["expected_medications"]) for case in lasa_cases
    )

    sig_cases = [case for case in cases if "sig_codes" in case.get("tags", [])]
    assert sig_cases and all(
        any(isinstance(med.get("expected_sig"), dict) for med in case["expected_medications"]) for case in sig_cases
    )

    dup_cases = [case for case in cases if "duplicate_salt" in case.get("tags", [])]
    assert dup_cases and all(case.get("expected_duplicate_salts") for case in dup_cases)


def test_generate_eval_scans_is_deterministic_across_runs(tmp_path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    manifest_a = generate_eval_scans(dir_a, seed=42)
    manifest_b = generate_eval_scans(dir_b, seed=42)

    assert manifest_a.read_bytes() == manifest_b.read_bytes()

    metadata, cases = load_case_bundle(manifest_a)
    assert metadata["schema_version"] == "1.0"
    assert len(cases) == 12
    assert {tag for case in cases for tag in case.get("tags", [])} == {
        "clean_printed",
        "phone_photo",
        "degraded_scan",
        "unreadable",
    }

    for case in cases:
        file_a = dir_a / case["file_path"]
        file_b = dir_b / case["file_path"]
        assert file_a.is_file()
        assert hashlib.sha256(file_a.read_bytes()).hexdigest() == hashlib.sha256(file_b.read_bytes()).hexdigest()


def test_benchmark_reports_per_tag_forward_metrics_and_latency(monkeypatch):
    cases = [
        {
            "id": "t-lasa",
            "tags": ["lasa_ambiguity"],
            "raw_text": "lasa",
            "expected_medications": [{"name": "Lasix", "dosage": "40 mg", "lasa_risk": True}],
        },
        {
            "id": "t-sig",
            "tags": ["sig_codes"],
            "raw_text": "sig",
            "expected_medications": [
                {
                    "name": "Pan",
                    "dosage": "40 mg",
                    "frequency": "twice daily before food",
                    "duration": "5 days",
                    "expected_sig": {
                        "morning": 1,
                        "afternoon": 0,
                        "evening": 0,
                        "night": 1,
                        "meal_relation": "before_food",
                        "duration_days": 5,
                        "total_units": 10,
                    },
                }
            ],
        },
        {
            "id": "t-dup",
            "tags": ["duplicate_salt"],
            "raw_text": "dup",
            "expected_duplicate_salts": ["paracetamol"],
            "expected_medications": [{"name": "Dolo"}, {"name": "Crocin"}],
        },
    ]
    responses = {
        "lasa": {"medications": [{"name": "Lasix", "dosage": "40 mg", "lasa_risk": True}]},
        "sig": {
            "medications": [
                {
                    "name": "Pan",
                    "dosage": "40 mg",
                    "frequency": "twice daily before food",
                    "duration": "5 days",
                    "sig": {
                        "morning": 1,
                        "afternoon": 0,
                        "evening": 0,
                        "night": 1,
                        "meal_relation": "before_food",
                        "duration_days": 5,
                        "total_units": 10,
                    },
                }
            ]
        },
        "dup": {
            "medications": [{"name": "Dolo"}],
            "pipeline": {"duplicate_salts": ["paracetamol"]},
        },
    }
    monkeypatch.setattr("simpliscribe.benchmark.structure_medications", lambda text: responses[text])

    result = run_benchmark(cases)
    metrics = result["metrics"]

    assert metrics["lasa_flag_recall"] == 1.0
    assert metrics["duplicate_salt_recall"] == 1.0
    assert metrics["sig_slot_accuracy"] == 1.0
    assert metrics["latency_ms"]["p50_ms"] >= 0.0
    assert metrics["latency_ms"]["p95_ms"] >= metrics["latency_ms"]["p50_ms"]

    assert metrics["by_tag"]["lasa_ambiguity"]["name_f1"] == 1.0
    assert metrics["by_tag"]["sig_codes"]["name_f1"] == 1.0
    assert metrics["by_tag"]["duplicate_salt"]["name_recall"] == 0.5

    scoreboard = format_scoreboard(result)
    assert "lasa_ambiguity" in scoreboard
    assert "sig_slot_accuracy=1.0000" in scoreboard


def test_benchmark_compare_cli_prints_delta_table(monkeypatch, tmp_path, capsys):
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(
        json.dumps({
            "schema_version": "1.0",
            "cases": [
                {
                    "id": "c1",
                    "tags": ["sig_codes"],
                    "raw_text": "Paracetamol 650 tab od 5 days",
                    "expected_medications": [
                        {"name": "Paracetamol", "type": "Tablet", "dosage": "650 mg", "frequency": "once daily", "duration": "5 days"}
                    ],
                }
            ],
        }),
        encoding="utf-8",
    )
    baseline = {
        "metrics": {
            "medication_detection": {"precision": 0.5, "recall": 0.5, "f1": 0.5, "hallucination_rate": 0.5},
            "field_accuracy": {
                "dosage": {"accuracy": 0.5},
                "frequency": {"accuracy": 0.5},
                "duration": {"accuracy": 0.5},
            },
            "lasa_flag_recall": None,
            "duplicate_salt_recall": None,
            "sig_slot_accuracy": None,
            "latency_ms": {"p50_ms": 10.0, "p95_ms": 20.0},
            "by_tag": {"sig_codes": {"name_f1": 0.5}},
        }
    }
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
    output_path = tmp_path / "current.json"

    table = format_comparison_table(
        {
            "metrics": {
                "medication_detection": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "hallucination_rate": 0.0},
                "field_accuracy": {"dosage": {"accuracy": 1.0}, "frequency": {"accuracy": 1.0}, "duration": {"accuracy": 1.0}},
                "latency_ms": {"p50_ms": 5.0, "p95_ms": 8.0},
                "by_tag": {"sig_codes": {"name_f1": 1.0}},
            }
        },
        baseline,
    )
    assert "name_f1" in table
    assert "+0.5000" in table

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "simpliscribe.benchmark",
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--compare",
            str(baseline_path),
        ],
    )
    benchmark_main()
    stdout = capsys.readouterr().out
    assert "Comparison vs Baseline" in stdout
    assert "+0.5000" in stdout
    assert Path(output_path).is_file()
