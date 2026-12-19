"""Offline unit tests for the real-handwriting VLM comparison harness."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from PIL import Image

from scripts import eval_handwriting_vlm
from simpliscribe import benchmark
from simpliscribe.image_preprocess import UnusablePrescriptionError
from simpliscribe.ocr import OCRLine, OCRResult


def _write_dummy_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (320, 180), (255, 255, 255)).save(path, format="PNG")


def _write_manifest(dataset_dir: Path, cases: list[dict]) -> Path:
    manifest_path = dataset_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps({"schema_version": "1.0", "dataset": "real_handwriting_mock", "cases": cases}, indent=2),
        encoding="utf-8",
    )
    return manifest_path


def test_eval_handwriting_vlm_compares_modes_rescues_and_hallucinations(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "real_handwriting"
    img_rescue = dataset_dir / "rx_rescue.png"
    img_rejected = dataset_dir / "rx_blurry.png"
    _write_dummy_png(img_rescue)
    _write_dummy_png(img_rejected)

    manifest_path = _write_manifest(
        dataset_dir,
        [
            {
                "id": "hw-01",
                "label": "Handwritten Dolo + Azithral",
                "file_path": "rx_rescue.png",
                "expected_medications": [
                    {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"},
                    {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily", "duration": "3 days"},
                ],
            },
            {
                "id": "hw-02",
                "label": "Blurry rejected scan",
                "file_path": "rx_blurry.png",
                "expected_rejection": True,
                "expected_medications": [],
            },
        ],
    )

    def fake_ocr_result(file_path: Path, **_kwargs) -> OCRResult:
        if file_path.name == "rx_blurry.png":
            raise UnusablePrescriptionError("blurry scan", image_quality={"usable": False, "reason": "blur"})
        text = "1. Tab Dolo 650 mg BD x 5 days"
        return OCRResult(
            text=text,
            confidence=0.92,
            lines=(OCRLine(line_index=0, text=text, confidence=0.92, bbox=(0.1, 0.2, 0.8, 0.3), page_index=0),),
            warnings=(),
        )

    def fake_ocr_text(file_path: Path, **kwargs) -> str:
        return fake_ocr_result(file_path, **kwargs).text

    monkeypatch.setattr(benchmark, "extract_ocr_result", fake_ocr_result)
    monkeypatch.setattr(benchmark, "extract_ocr_text", fake_ocr_text)

    class FakeHttpClient:
        def __init__(self, timeout: float):
            self.timeout = timeout

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict[str, str], json: dict[str, object]):  # noqa: A002
            payload = {
                "choices": [{
                    "message": {
                        "content": (
                            '{"patient_name":"N/A","doctor_name":"N/A","date":"N/A","medications":['
                            '{"name":"Dolo","type":"Tablet","dosage":"650 mg","frequency":"twice daily","duration":"5 days"},'
                            '{"name":"Azithral","type":"Tablet","dosage":"500 mg","frequency":"once daily","duration":"3 days"},'
                            '{"name":"Metformin","type":"Tablet","dosage":"500 mg","frequency":"once daily","duration":"30 days"}'
                            "]}"
                        )
                    }
                }]
            }
            return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr("simpliscribe.vision_client.httpx.Client", FakeHttpClient)

    output_json = tmp_path / "eval_out.json"
    exit_code = eval_handwriting_vlm.main([
        "--dataset-dir", str(dataset_dir),
        "--manifest", str(manifest_path),
        "--vision-api-base", "http://mock-vlm.local",
        "--vision-model", "qwen3-vl:8b",
        "--output", str(output_json),
    ])
    assert exit_code == 0
    assert output_json.exists()

    report = json.loads(output_json.read_text(encoding="utf-8"))
    summaries = {row["mode"]: row for row in report["summaries"]}
    assert set(summaries) == {"ocr_only", "vlm_fallback", "dual_consensus"}

    # ocr_only detects 1/2 (Dolo); VLM modes rescue Azithral and hallucinate Metformin.
    assert summaries["ocr_only"]["f1"] < summaries["dual_consensus"]["f1"]
    assert summaries["ocr_only"]["quality_gate_rejection_rate"] == 0.5
    assert summaries["dual_consensus"]["quality_gate_rejection_rate"] == 0.5
    assert summaries["dual_consensus"]["p50_ms"] is not None
    assert summaries["dual_consensus"]["p95_ms"] is not None
    assert summaries["ocr_only"]["lasa_false_positive_rate"] == 0.0

    diffs = report["disagreements"]
    assert any(d["mode"] == "dual_consensus" and d["outcome"] == "rescued" and d["drug"] == "Azithral" for d in diffs)
    assert any(d["mode"] == "dual_consensus" and d["outcome"] == "hallucinated" and d["drug"] == "Metformin" for d in diffs)

    rendered = eval_handwriting_vlm.format_comparison_report(report)
    assert "Real Handwriting VLM Evaluation" in rendered
    assert "rescued" in rendered
    assert "hallucinated" in rendered


def test_gitignore_blocks_tmp_real_handwriting_directory():
    gitignore_lines = [line.strip() for line in Path(".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "tmp/" in gitignore_lines


def test_score_case_name_first_alignment_avoids_false_rescue_and_drop():
    case = {
        "id": "rxhb-01",
        "label": "RxHandBD sheet 01",
        "expected_medications": [
            {"name": "Ambrox", "type": "Tablet", "dosage": "", "frequency": "once daily", "duration": "5 days"},
            {"name": "Inderal", "type": "Tablet", "dosage": "", "frequency": "once daily", "duration": "7 days"},
            {"name": "Azibact", "type": "Tablet", "dosage": "", "frequency": "twice daily", "duration": "3 days"},
            {"name": "Tenocab", "type": "Tablet", "dosage": "", "frequency": "three times daily", "duration": "5 days"},
        ],
    }
    ocr_actual = [
        {"name": "Ambrox", "type": "Medication", "dosage": "N/A", "frequency": "Refer to prescription", "duration": "N/A"},
        {"name": "Azibact", "type": "Medication", "dosage": "N/A", "frequency": "Refer to prescription", "duration": "N/A"},
    ]
    vlm_actual = [
        {"name": "Ambrox", "type": "Medication", "dosage": "N/A", "frequency": "Refer to prescription", "duration": "N/A"},
        {"name": "Azibact", "type": "Medication", "dosage": "N/A", "frequency": "Refer to prescription", "duration": "N/A"},
        {"name": "Indocin", "type": "Tablet", "dosage": "N/A", "frequency": "once daily", "duration": "7 days"},
        {"name": "Meraill", "type": "Tablet", "dosage": "N/A", "frequency": "three times daily", "duration": "5 days"},
    ]

    ocr_scored = benchmark.score_case(case, ocr_actual)
    vlm_scored = benchmark.score_case(case, vlm_actual)
    ocr_matched = {fr["expected"] for fr in ocr_scored.field_results if fr["field"] == "name" and fr["matched"]}
    vlm_matched = {fr["expected"] for fr in vlm_scored.field_results if fr["field"] == "name" and fr["matched"]}
    assert ocr_matched == {"Ambrox", "Azibact"}
    assert vlm_matched == {"Ambrox", "Azibact"}

    diffs = eval_handwriting_vlm.collect_vlm_disagreements({
        "ocr_only": {"cases": [{"id": "rxhb-01", "label": "Rx 01", "actual": ocr_actual, "field_results": ocr_scored.field_results}]},
        "vlm_fallback": {"cases": [{"id": "rxhb-01", "label": "Rx 01", "actual": vlm_actual, "field_results": vlm_scored.field_results}]},
    })
    assert not any(d["outcome"] in {"rescued", "dropped"} for d in diffs)
    assert {d["drug"] for d in diffs if d["outcome"] == "hallucinated"} == {"Indocin", "Meraill"}
