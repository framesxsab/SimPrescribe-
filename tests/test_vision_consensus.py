from __future__ import annotations

from pathlib import Path

import fitz
import httpx
import pytest
from PIL import Image, ImageDraw

from simpliscribe.benchmark import format_comparison_table, run_benchmark
from simpliscribe.config import Settings
from simpliscribe.consensus import (
    ground_vlm_medications,
    reconcile_medications,
    run_consensus_pipeline,
    should_invoke_vision,
)
from simpliscribe.inference import normalize_llm_json, structure_medications
from simpliscribe.reporting import build_pdf_report
from simpliscribe.vision_client import (
    MAX_VISION_IMAGE_DIM,
    MAX_VISION_RESPONSE_BYTES,
    VisionExtractionResult,
    build_vision_request_payload,
    encode_document_for_vision,
    extract_medications_with_vision,
    parse_vision_chat_response,
    resolve_vision_endpoint_url,
)


def _create_sample_png(path: Path, size: tuple[int, int] = (2400, 1600)) -> Path:
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((80, 120), "1. Tab Dolo 650 mg 1-0-1 x 5 days", fill=(20, 20, 20))
    img.save(path, format="PNG")
    return path


def test_settings_validate_runtime_enforces_vision_url_for_consensus(tmp_path):
    cache_dir = tmp_path / "cache"
    cfg_ok = Settings(
        ocr_cache_dir=cache_dir,
        consensus_mode="ocr_only",
        vision_api_url="",
    )
    cfg_ok.validate_runtime()

    cfg_missing_url = Settings(
        ocr_cache_dir=cache_dir,
        consensus_mode="dual_consensus",
        vision_api_url="",
    )
    with pytest.raises(RuntimeError, match="VISION_API_URL"):
        cfg_missing_url.validate_runtime()

    cfg_bad_mode = Settings(
        ocr_cache_dir=cache_dir,
        consensus_mode="invalid_mode",
    )
    with pytest.raises(RuntimeError, match="CONSENSUS_MODE"):
        cfg_bad_mode.validate_runtime()


def test_vision_endpoint_url_and_payload_formatting(tmp_path):
    assert resolve_vision_endpoint_url("http://localhost:11434") == "http://localhost:11434/v1/chat/completions"
    assert resolve_vision_endpoint_url("http://localhost:8000/v1/") == "http://localhost:8000/v1/chat/completions"
    assert resolve_vision_endpoint_url("https://api.example.com/v1/chat/completions") == "https://api.example.com/v1/chat/completions"

    png_path = _create_sample_png(tmp_path / "rx.png", size=(2400, 1600))
    data_uris = encode_document_for_vision(file_path=png_path)
    assert isinstance(data_uris, list)
    assert len(data_uris) == 1
    data_uri = data_uris[0]
    assert data_uri.startswith("data:image/jpeg;base64,")

    import base64
    from io import BytesIO

    decoded = Image.open(BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))
    assert max(decoded.size) <= MAX_VISION_IMAGE_DIM

    payload = build_vision_request_payload(data_uris, "Qwen/Qwen2.5-VL-7B-Instruct")
    assert payload["model"] == "Qwen/Qwen2.5-VL-7B-Instruct"
    assert payload["temperature"] == 0.0
    assert payload["seed"] == 0
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][1]["content"][1]["image_url"]["url"] == data_uri


def test_vision_client_supports_pdf_page1_and_bearer_auth(tmp_path, monkeypatch):
    pdf_path = tmp_path / "rx.pdf"
    doc = fitz.open()
    page = doc.new_page(width=400, height=300)
    page.insert_text((36, 72), "1. Tab Dolo 650 mg OD x 5 days")
    doc.save(pdf_path)
    doc.close()

    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, timeout: float):
            captured["timeout"] = timeout

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict[str, str], json: dict[str, object]):
            captured["url"] = url
            captured["headers"] = headers
            captured["payload"] = json
            body = {
                "choices": [
                    {
                        "message": {
                            "content": '{"patient_name":"Jane Doe","doctor_name":"Dr. Sen","date":"14-12-2026","medications":[{"name":"Dolo","type":"Tablet","dosage":"650 mg","frequency":"once daily","duration":"5 days","raw_line":"1. Tab Dolo 650 mg OD x 5 days"}]}'
                        }
                    }
                ]
            }
            return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("simpliscribe.vision_client.httpx.Client", FakeClient)

    result = extract_medications_with_vision(
        file_path=pdf_path,
        api_url="http://localhost:8000",
        api_key="secret-token",
        model="PaddleOCR-VL",
        timeout_seconds=12.0,
    )
    assert result.used is True
    assert result.error_code is None
    assert captured["url"] == "http://localhost:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer secret-token"
    assert captured["timeout"] == 12.0
    assert result.patient_name == "Jane Doe"
    assert len(result.medications) == 1
    assert result.medications[0]["name"] == "Dolo"


@pytest.mark.parametrize(
    ("mode_exc", "expected_code"),
    [
        ("timeout", "VISION_TIMEOUT"),
        ("http500", "VISION_HTTP_500"),
        ("network", "VISION_NETWORK_ERROR"),
        ("bad_json", "VISION_INVALID_RESPONSE"),
        ("oversize", "VISION_RESPONSE_TOO_LARGE"),
    ],
)
def test_vision_client_fail_open_degradation(tmp_path, monkeypatch, mode_exc: str, expected_code: str):
    png_path = _create_sample_png(tmp_path / "rx.png", size=(600, 400))

    class FailingClient:
        def __init__(self, timeout: float):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict[str, str], json: dict[str, object]):
            req = httpx.Request("POST", url)
            if mode_exc == "timeout":
                raise httpx.ReadTimeout("timed out", request=req)
            if mode_exc == "http500":
                return httpx.Response(500, text="server error", request=req)
            if mode_exc == "network":
                raise httpx.ConnectError("connection refused", request=req)
            if mode_exc == "bad_json":
                return httpx.Response(200, json={"choices": [{"message": {"content": "not json at all"}}]}, request=req)
            oversized = b"x" * (MAX_VISION_RESPONSE_BYTES + 16)
            return httpx.Response(200, content=oversized, request=req)

    monkeypatch.setattr("simpliscribe.vision_client.httpx.Client", FailingClient)

    result = extract_medications_with_vision(
        file_path=png_path,
        api_url="http://localhost:11434/v1/chat/completions",
        model="Qwen2.5-VL",
    )
    assert result.used is False
    assert result.error_code == expected_code
    assert result.warning
    assert result.medications == []


def test_consensus_agreement_and_dosage_conflict_preservation():
    ocr_parsed = structure_medications("1. Tab Dolo 650 mg 1-0-1 x 5 days\n2. Tab Azithral 500 mg OD PC x 3 days")
    vlm_result = VisionExtractionResult(
        medications=[
            {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days", "raw_line": "1. Tab Dolo 650 mg 1-0-1 x 5 days"},
            {"name": "Azithral", "type": "Tablet", "dosage": "250 mg", "frequency": "once daily after food", "duration": "3 days", "raw_line": "2. Tab Azithral 250 mg OD PC x 3 days"},
        ],
        used=True,
        latency_ms=145.0,
    )
    fused = run_consensus_pipeline(
        ocr_parsed=ocr_parsed,
        ocr_confidence=0.92,
        raw_text="1. Tab Dolo 650 mg 1-0-1 x 5 days\n2. Tab Azithral 500 mg OD PC x 3 days",
        consensus_mode="dual_consensus",
        vision_extractor=lambda **_kw: vlm_result,
    )
    meds = fused["medications"]
    assert meds[0]["consensus_status"] == "agreed"
    assert meds[0]["consensus_diff"] == {}
    assert meds[0]["consensus_sources"] == ["ocr", "vlm"]

    assert meds[1]["consensus_status"] == "conflict"
    assert meds[1]["dosage"] == "500 mg"
    assert meds[1]["consensus_diff"] == {"dosage": {"ocr": "500 mg", "vlm": "250 mg"}}
    assert meds[1]["requires_review"] is True
    assert any("disagreed on dosage" in reason for reason in meds[1]["review_reasons"])

    summary = fused["pipeline"]["consensus"]
    assert summary["mode"] == "dual_consensus"
    assert summary["vision_used"] is True
    assert summary["agreed_count"] == 1
    assert summary["conflict_count"] == 1
    assert summary["ocr_only_count"] == 0
    assert summary["vlm_only_count"] == 0


def test_consensus_single_engine_hallucination_grounding_and_duplicate_salt():
    assert ground_vlm_medications([{"name": "Health Clinic", "dosage": "N/A"}]) == []
    ocr_parsed = structure_medications("1. Tab Dolo 650 mg OD x 5 days\n2. Tab Pan 40 mg OD AC x 14 days")
    vlm_result = VisionExtractionResult(
        medications=[
            {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "once daily", "duration": "5 days"},
            {"name": "Crocin", "type": "Tablet", "dosage": "500 mg", "frequency": "SOS", "duration": "3 days"},
            {"name": "InventedHallucinator", "type": "Tablet", "dosage": "10 mg", "frequency": "once daily", "duration": "5 days"},
        ],
        used=True,
        latency_ms=210.0,
    )
    fused = run_consensus_pipeline(
        ocr_parsed=ocr_parsed,
        ocr_confidence=0.88,
        raw_text="1. Tab Dolo 650 mg OD x 5 days\n2. Tab Pan 40 mg OD AC x 14 days",
        consensus_mode="dual_consensus",
        vision_extractor=lambda **_kw: vlm_result,
    )
    by_name = {m["name"]: m for m in fused["medications"]}
    assert by_name["Dolo"]["consensus_status"] == "agreed"
    assert by_name["Pan"]["consensus_status"] == "ocr_only"
    assert by_name["Pan"]["requires_review"] is True

    assert by_name["Crocin"]["consensus_status"] == "vlm_only"
    assert by_name["Crocin"]["requires_review"] is True

    # Hallucinated drug name with zero lexicon hit and zero OCR overlap MUST be demoted to review notes/telemetry.
    assert "Inventedhallucinator" not in by_name
    cons = fused["pipeline"]["consensus"]
    assert cons["vlm_only_count"] == 1
    assert cons["suppressed_vlm_ungrounded_count"] == 1
    assert cons["suppressed_vlm_ungrounded"][0]["name"] == "Inventedhallucinator"
    assert any("Inventedhallucinator" in w for w in fused["pipeline"]["warnings"])

    # Re-running detect_duplicate_salts catches Paracetamol shared by OCR Dolo + VLM Crocin.
    assert "paracetamol" in fused["duplicate_salts"]
    assert fused["pipeline"]["duplicate_salts"] == fused["duplicate_salts"]


def test_vlm_fallback_mode_only_invokes_vision_when_ocr_is_weak():
    clean_meds = [{"name": "Dolo", "match_method": "exact", "ocr_line_confidence": 0.96}]
    assert should_invoke_vision(
        consensus_mode="vlm_fallback",
        ocr_confidence=0.95,
        ocr_medications=clean_meds,
        raw_text="Tab Dolo 650 mg",
        min_ocr_confidence=0.80,
    ) is False
    assert should_invoke_vision(
        consensus_mode="vlm_fallback",
        ocr_confidence=0.68,
        ocr_medications=clean_meds,
        raw_text="Tab Dolo 650 mg",
        min_ocr_confidence=0.80,
    ) is True
    assert should_invoke_vision(
        consensus_mode="vlm_fallback",
        ocr_confidence=0.95,
        ocr_medications=[{"name": "Dolo", "match_method": "fuzzy_ocr", "ocr_line_confidence": 0.95}],
        raw_text="Tab D0l0 650 mg",
        min_ocr_confidence=0.80,
    ) is True

    called = {"count": 0}

    def fail_if_called(**_kw):
        called["count"] += 1
        return VisionExtractionResult(used=True)

    ocr_parsed = structure_medications("1. Tab Dolo 650 mg OD x 5 days")
    result = run_consensus_pipeline(
        ocr_parsed=ocr_parsed,
        ocr_confidence=0.96,
        raw_text="1. Tab Dolo 650 mg OD x 5 days",
        consensus_mode="vlm_fallback",
        vision_extractor=fail_if_called,
    )
    assert called["count"] == 0
    assert result["medications"][0]["consensus_status"] == "single_engine"
    assert result["medications"][0]["requires_review"] is False
    assert result["pipeline"]["consensus"]["vision_used"] is False


def test_pdf_report_verification_consensus_line_only_when_dual_engine():
    base_med = {
        "name": "Dolo",
        "type": "Tablet",
        "dosage": "650 mg",
        "frequency": "once daily",
        "duration": "5 days",
        "requires_review": False,
    }
    pdf_ocr_only = build_pdf_report(
        {
            "id": "pdf-ocr-only",
            "pipeline": {"requested_provider": "fallback", "used_provider": "fallback"},
            "medications": [base_med],
        },
        "SimpliScribe",
    )
    with fitz.open(stream=pdf_ocr_only, filetype="pdf") as doc:
        text_ocr_only = " ".join(" ".join(page.get_text() for page in doc).split()).upper()
    assert "VERIFICATION CONSENSUS" not in text_ocr_only

    pdf_dual = build_pdf_report(
        {
            "id": "pdf-dual",
            "pipeline": {
                "requested_provider": "fallback",
                "used_provider": "fallback",
                "consensus": {
                    "mode": "dual_consensus",
                    "vision_used": True,
                    "agreed_count": 1,
                    "conflict_count": 1,
                    "ocr_only_count": 0,
                    "vlm_only_count": 0,
                },
            },
            "medications": [base_med],
        },
        "SimpliScribe",
    )
    with fitz.open(stream=pdf_dual, filetype="pdf") as doc:
        text_dual = " ".join(" ".join(page.get_text() for page in doc).split())
    assert "VERIFICATION CONSENSUS" in text_dual.upper()
    assert "dual_consensus" in text_dual


def test_synthetic_handwriting_consensus_benchmark_with_mocked_vlm(tmp_path, monkeypatch):
    # Simulates: (1) handwriting rescue where OCR missed/garbled Azithral,
    # (2) dosage conflict on Pan (OCR 40 mg vs VLM 20 mg), (3) VLM hallucination attempt.
    cases = [
        {
            "id": "hw-rescue-01",
            "label": "Handwritten antibiotic rescue + agreement",
            "tags": ["handwriting"],
            "raw_text": "1. Tab Dolo 650 mg 1-0-1 x 5 days\n2. illegible smear",
            "ocr_confidence": 0.65,
            "expected_medications": [
                {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"},
                {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily after food", "duration": "3 days"},
            ],
        },
        {
            "id": "hw-conflict-02",
            "label": "Dosage conflict and hallucination grounding",
            "tags": ["handwriting"],
            "raw_text": "1. Tab Pan 40 mg OD AC x 14 days",
            "ocr_confidence": 0.72,
            "expected_medications": [
                {"name": "Pan", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily before food", "duration": "14 days"},
            ],
        },
    ]

    baseline = run_benchmark(cases, consensus_mode="ocr_only")
    assert baseline["metrics"]["medication_detection"]["f1"] == pytest.approx(0.8, abs=1e-4)

    responses = iter([
        VisionExtractionResult(
            medications=[
                {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"},
                {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily after food", "duration": "3 days"},
            ],
            used=True,
            latency_ms=110.0,
        ),
        VisionExtractionResult(
            medications=[
                {"name": "Pan", "type": "Tablet", "dosage": "20 mg", "frequency": "once daily before food", "duration": "14 days"},
                {"name": "Health Clinic", "type": "Tablet", "dosage": "10 mg", "frequency": "once daily", "duration": "5 days"},
            ],
            used=True,
            latency_ms=130.0,
        ),
    ])

    consensus_run = run_benchmark(
        cases,
        consensus_mode="dual_consensus",
        provider_label="mock-qwen2.5-vl",
        vision_extractor=lambda **_kw: next(responses),
    )
    assert consensus_run["metrics"]["medication_detection"]["f1"] == 1.0
    cons = consensus_run["metrics"]["consensus"]
    assert cons["provider_label"] == "mock-qwen2.5-vl"
    assert cons["agreed_medications"] == 1
    assert cons["conflict_medications"] == 1
    assert cons["vlm_only_medications"] == 1
    assert consensus_run["cases"][1]["actual"][0]["consensus_status"] == "conflict"
    assert consensus_run["cases"][1]["actual"][0]["consensus_diff"] == {"dosage": {"ocr": "40 mg", "vlm": "20 mg"}}

    table = format_comparison_table(consensus_run, baseline)
    assert "consensus.agreement_rate" in table


def test_consensus_fuzzy_deduplicates_near_misses_and_blocks_lasa_merge():
    ocr_meds = [
        {"name": "Neyroxew", "raw_extracted_name": "Neyroxew", "match_method": "unmatched", "type": "Medication", "dosage": "N/A", "frequency": "three times daily", "duration": "5 days", "composition": "", "sig": {}, "review_reasons": []},
        {"name": "Desolo?", "raw_extracted_name": "Desolo?", "match_method": "unmatched", "type": "Medication", "dosage": "N/A", "frequency": "once daily", "duration": "7 days", "composition": "", "sig": {}, "review_reasons": []},
    ]
    vlm_meds = [
        {"name": "Nexxoxen", "raw_extracted_name": "Nexxoxen", "match_method": "unmatched", "type": "Tablet", "dosage": "N/A", "frequency": "three times daily", "duration": "5 days", "composition": "", "sig": {}, "review_reasons": []},
        {"name": "Desolen", "raw_extracted_name": "Desolen", "match_method": "unmatched", "type": "Tablet", "dosage": "N/A", "frequency": "once daily", "duration": "7 days", "composition": "", "sig": {}, "review_reasons": []},
    ]
    reconciled = reconcile_medications(ocr_meds, vlm_meds, mode="dual_consensus", vision_used=True)
    assert len(reconciled["medications"]) == 2
    assert reconciled["consensus"]["conflict_count"] == 2
    assert reconciled["consensus"]["ocr_only_count"] == 0
    assert reconciled["consensus"]["vlm_only_count"] == 0
    assert all(m["consensus_status"] == "conflict" for m in reconciled["medications"])
    assert all(m["requires_review"] is True for m in reconciled["medications"])

    # Known LASA pair (Celebrex vs Celexa / Lasix vs Losar) must NEVER fuzzy-merge.
    lasa_ocr = [{"name": "Lasix", "raw_extracted_name": "Lasix", "match_method": "exact", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily", "duration": "7 days", "composition": "Furosemide (40mg)", "sig": {}, "review_reasons": []}]
    lasa_vlm = [{"name": "Losar", "raw_extracted_name": "Losar", "match_method": "exact", "type": "Tablet", "dosage": "50 mg", "frequency": "once daily", "duration": "30 days", "composition": "Losartan (50mg)", "sig": {}, "review_reasons": []}]
    lasa_reconciled = reconcile_medications(lasa_ocr, lasa_vlm, mode="dual_consensus", vision_used=True)
    assert len(lasa_reconciled["medications"]) == 2
    assert lasa_reconciled["consensus"]["conflict_count"] == 0
    assert lasa_reconciled["consensus"]["ocr_only_count"] == 1
    assert lasa_reconciled["consensus"]["vlm_only_count"] == 1


def test_consensus_keeps_grounded_and_ocr_overlapping_vlm_only_but_demotes_ungrounded():
    vlm_meds = [
        {"name": "Desolon", "raw_extracted_name": "Desolen", "match_method": "fuzzy_ground", "type": "Tablet", "dosage": "N/A", "frequency": "once daily", "duration": "5 days", "composition": "Desogestrel", "sig": {}, "review_reasons": []},
        {"name": "Brodn", "raw_extracted_name": "Brodn", "match_method": "ambiguous_fuzzy", "type": "Medication", "dosage": "N/A", "frequency": "Refer to prescription", "duration": "N/A", "composition": "", "sig": {}, "review_reasons": []},
        {"name": "Xylodrug", "raw_extracted_name": "Xylodrug", "match_method": "unmatched", "type": "Tablet", "dosage": "10 mg", "frequency": "once daily", "duration": "3 days", "composition": "", "sig": {}, "review_reasons": []},
        {"name": "Ghostmed", "raw_extracted_name": "Ghostmed", "match_method": "unmatched", "type": "Tablet", "dosage": "5 mg", "frequency": "once daily", "duration": "5 days", "composition": "", "sig": {}, "review_reasons": []},
    ]
    reconciled = reconcile_medications(
        [],
        vlm_meds,
        mode="dual_consensus",
        vision_used=True,
        ocr_raw_text="Rx\n1. Tab Xylodrug 10 mg OD x 3 days",
    )
    kept_names = [m["name"] for m in reconciled["medications"]]
    assert kept_names == ["Desolon", "Brodn", "Xylodrug"]
    assert all(m["consensus_status"] == "vlm_only" and m["requires_review"] is True for m in reconciled["medications"])
    cons = reconciled["consensus"]
    assert cons["vlm_only_count"] == 3
    assert cons["suppressed_vlm_ungrounded_count"] == 1
    assert [row["name"] for row in cons["suppressed_vlm_ungrounded"]] == ["Ghostmed"]
    assert any("Ghostmed" in w for w in reconciled["warnings"])


def test_vision_max_image_edge_downscales_preserving_aspect_ratio(tmp_path, monkeypatch):
    import base64
    from io import BytesIO

    png_path = _create_sample_png(tmp_path / "oversized.png", size=(2560, 1280))
    assert Settings(ocr_cache_dir=tmp_path / "cache").vision_max_image_edge == 1280
    with pytest.raises(RuntimeError, match="VISION_MAX_IMAGE_EDGE"):
        Settings(ocr_cache_dir=tmp_path / "cache", vision_max_image_edge=0).validate_runtime()

    monkeypatch.setattr("simpliscribe.vision_client.settings", Settings(ocr_cache_dir=tmp_path / "cache"))
    uri = encode_document_for_vision(file_path=png_path)[0]
    img = Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert img.size == (1280, 640)

    monkeypatch.setattr("simpliscribe.vision_client.settings", Settings(ocr_cache_dir=tmp_path / "cache", vision_max_image_edge=800))
    uri_800 = encode_document_for_vision(file_path=png_path)[0]
    img_800 = Image.open(BytesIO(base64.b64decode(uri_800.split(",", 1)[1])))
    assert img_800.size == (800, 400)


def test_parse_vision_chat_response_tracks_unnamed_rows_and_strips_think_tags():
    raw = '<think>reading handwriting</think>\n{"patient_name":"N/A","doctor_name":"N/A","date":"19/12/2026","medications":[{"name":"N/A","type":"Tablet","dosage":"N/A","frequency":"OD","duration":"5 days"}]}'
    assert normalize_llm_json(raw)["date"] == "19/12/2026"
    parsed = parse_vision_chat_response({"choices": [{"message": {"content": raw}}]})
    assert parsed["medications"] == []
    assert parsed["skipped_unnamed_count"] == 1
