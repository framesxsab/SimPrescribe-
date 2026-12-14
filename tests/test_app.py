from io import BytesIO
from copy import deepcopy
import re
import sys
from types import SimpleNamespace
from uuid import uuid4

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from simpliscribe.main import app, format_patient_datetime
from simpliscribe.inference import fallback_extract
from simpliscribe.inference import build_medication_record
from simpliscribe.inference import refine_model_medications
from simpliscribe.ocr import OCRLine, OCRResult
from simpliscribe import ocr
from simpliscribe.storage import append_audit_event, append_history, get_prescription_file, load_history, save_history, update_analysis_record
from simpliscribe.storage import get_analysis_record
from simpliscribe.config import Settings, settings
from tests.helpers import run_staged_analysis


client = TestClient(app)


def csrf_for(test_client) -> str:
    response = test_client.get("/login")
    match = re.search(r'name="csrf" value="([^"]+)"', response.text)
    return match.group(1) if match else ""


def test_ocr_configures_rapidocr_ppocrv6_and_cache_dir(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class FakeRapidOCR:
        def __init__(self, params=None):
            captured.update(params or {})

    class FakeEnum:
        PPOCRV6 = "PP-OCRv6"

    monkeypatch.setattr(ocr, "_ocr_reader", None)
    monkeypatch.setattr(
        "simpliscribe.ocr.settings",
        SimpleNamespace(ocr_cache_dir=tmp_path, ocr_preprocess_enabled=True, ocr_language="en", ocr_use_gpu=False),
    )
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR, OCRVersion=FakeEnum))

    ocr.get_ocr_reader()

    assert captured["EngineConfig.onnxruntime.use_cuda"] is False
    assert captured["Det.ocr_version"] == "PP-OCRv6"
    assert captured["Rec.ocr_version"] == "PP-OCRv6"
    assert captured["Global.model_root_dir"] == str(tmp_path / "rapidocr")


def test_dashboard_route():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/static/favicon.svg"' in response.text
    assert client.get("/static/favicon.svg").status_code == 200
    assert 'id="processing-overlay"' in response.text
    assert 'id="analyze-error"' in response.text
    assert 'id="pipeline-status"' in response.text
    assert 'id="processing-consent"' in response.text
    assert "med-local-alts" in response.text
    assert "SimpliScribeUI" in client.get("/static/workspace.js").text
    assert client.get("/static/workspace.js").status_code == 200
    assert client.get("/static/workspace.css").status_code == 200


def test_patient_datetime_filter_is_human_readable():
    formatted = format_patient_datetime("2026-09-22T15:28:43.645734+00:00")
    assert formatted.startswith("22 Sep 2026, ")
    assert "T15:28:43" not in formatted


def test_history_api_route():
    response = client.get("/api/history")
    assert response.status_code == 200
    assert "analyses" in response.json()


def test_history_page_exposes_review_triage():
    from datetime import datetime, timezone

    record = {
        "id": "history-triage-record",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "filename": "triage.pdf",
        "review_status": "needs_review",
        "medications": [],
    }
    try:
        append_history(record)
        response = client.get("/history")

        assert response.status_code == 200
        assert 'id="history-search"' in response.text
        assert 'id="review-filter"' in response.text
        assert 'data-review-status="needs_review"' in response.text
    finally:
        save_history([])


def test_audit_api_returns_only_local_owner_events():
    local_event_id = str(uuid4())
    other_event_id = str(uuid4())
    append_audit_event(local_event_id, "local", "analysis_reviewed", "test-analysis", status="confirmed")
    append_audit_event(other_event_id, "other-owner", "analysis_reviewed", "test-analysis", status="confirmed")

    response = client.get("/api/audit")

    assert response.status_code == 200
    event = next(item for item in response.json()["events"] if item["id"] == local_event_id)
    assert event == {
        "id": local_event_id,
        "analysis_id": "test-analysis",
        "event_type": "analysis_reviewed",
        "created_at": event["created_at"],
        "metadata": {"status": "confirmed"},
    }
    assert all(item["id"] != other_event_id for item in response.json()["events"])


def test_health_route_exposes_review_boundary():
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["clinical_use"] == "human_review_required"
    assert payload["ocr_state"] in {"not_started", "initializing", "ready", "failed"}
    assert isinstance(payload["ocr_ready"], bool)
    assert isinstance(payload["lexicon_index_ready"], bool)


def test_authentication_redirects_and_creates_secure_session():
    original_required = settings.auth_required
    original_email = settings.admin_email
    original_password = settings.admin_password
    object.__setattr__(settings, "auth_required", True)
    object.__setattr__(settings, "admin_email", "reviewer@example.test")
    object.__setattr__(settings, "admin_password", "correct horse battery staple")
    auth_client = TestClient(app)
    try:
        response = auth_client.get("/", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/login"
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-frame-options"] == "DENY"

        login_page = auth_client.get("/login")
        csrf = re.search(r'name="csrf" value="([^"]+)"', login_page.text).group(1)
        login_response = auth_client.post(
            "/login",
            data={"email": "reviewer@example.test", "password": "correct horse battery staple", "csrf": csrf},
            follow_redirects=False,
        )
        assert login_response.status_code == 303
        assert login_response.headers["location"] == "/"
        dashboard = auth_client.get("/")
        assert dashboard.status_code == 200
        assert auth_client.get("/api/audit").status_code == 200
        logout_csrf = re.search(r'action="/logout"[\s\S]*?name="csrf" value="([^"]+)"', dashboard.text).group(1)
        logout_response = auth_client.post("/logout", data={"csrf": logout_csrf}, follow_redirects=False)
        assert logout_response.status_code == 303
        assert logout_response.headers["location"] == "/login"
        assert auth_client.get("/", follow_redirects=False).status_code == 303
    finally:
        object.__setattr__(settings, "auth_required", original_required)
        object.__setattr__(settings, "admin_email", original_email)
        object.__setattr__(settings, "admin_password", original_password)


def test_production_configuration_fails_closed_without_required_secrets():
    with pytest.raises(RuntimeError, match="Unsafe runtime configuration"):
        Settings(
            app_env="production",
            database_url="sqlite:///data/simpliscribe.db",
            session_secret="development-only-change-me",
            admin_password="",
        ).validate_runtime()


def test_production_configuration_requires_an_admin_email():
    with pytest.raises(RuntimeError, match="ADMIN_EMAIL is required"):
        Settings(
            app_env="production",
            database_url="postgresql://example.test/simpliscribe",
            session_secret="a" * 32,
            admin_email=" ",
            admin_password="correct horse battery staple",
        ).validate_runtime()


def test_production_configuration_requires_postgresql():
    with pytest.raises(RuntimeError, match="DATABASE_URL must use PostgreSQL"):
        Settings(
            app_env="production",
            database_url="mysql://example.test/simpliscribe",
            session_secret="a" * 32,
            admin_password="correct horse battery staple",
        ).validate_runtime()


def test_runtime_configuration_rejects_an_invalid_session_lifetime():
    with pytest.raises(RuntimeError, match="SESSION_MAX_AGE_SECONDS must be at least 1"):
        Settings(session_max_age_seconds=0).validate_runtime()


def test_staged_analysis_preserves_parsed_contract_and_pipeline_metadata(monkeypatch):
    original_history = load_history()
    threaded_functions = []

    async def run_inline(func, *args, **kwargs):
        threaded_functions.append(func)
        return func(*args, **kwargs)

    def fake_ocr(_):
        return OCRResult(
            "Paracetamol 650 mg tab od 5 days",
            0.94,
            (OCRLine("Paracetamol 650 mg tab od 5 days", 0.94),),
            (),
        )

    def fake_structure(_):
        return {
            "patient_name": "A Patient",
            "doctor_name": "Dr. B",
            "date": "2026-07-10",
            "medications": [{"name": "Paracetamol", "requires_review": True}],
            "pipeline": {"used_provider": "fallback", "warnings": []},
        }

    monkeypatch.setattr("simpliscribe.web.asyncio.to_thread", run_inline)
    monkeypatch.setattr(
        "simpliscribe.web.extract_ocr_result",
        fake_ocr,
    )
    monkeypatch.setattr("simpliscribe.web.structure_medications", fake_structure)

    image_buffer = BytesIO()
    Image.new("RGB", (1, 1), "white").save(image_buffer, format="PNG")
    image = image_buffer.getvalue()
    analysis_id = None
    try:
        start_resp, process_resp, payload = run_staged_analysis(client, image, "rx.png", csrf=csrf_for(client))
        assert start_resp.status_code == 201
        analysis_id = start_resp.json()["analysis_id"]
        assert process_resp.status_code == 200
        assert process_resp.headers["cache-control"] == "no-store"
        assert payload["medications"] == [{"name": "Paracetamol", "requires_review": True}]
        assert payload["patient_name"] == "A Patient"
        assert payload["pipeline"]["ocr_confidence"] == 0.94
        assert payload["review_status"] == "needs_review"
        assert payload["prescription_state"] == "review_required"
        assert threaded_functions == [fake_ocr, fake_structure]
    finally:
        if analysis_id:
            source = get_prescription_file(analysis_id)
            if source:
                (settings.prescription_storage_dir / source["storage_name"]).unlink(missing_ok=True)
        save_history(original_history)


def test_start_analysis_rejects_spoofed_image_and_removes_upload():
    before = {path.name for path in settings.uploads_dir.iterdir()}

    response = client.post("/api/analyses/start", data={"consent": "true", "csrf": csrf_for(client)}, files={"file": ("fake.png", b"not an image", "image/png")})

    assert response.status_code == 400
    assert "not a valid supported image" in response.json()["detail"]
    assert {path.name for path in settings.uploads_dir.iterdir()} == before


def test_start_analysis_requires_explicit_consent():
    response = client.post("/api/analyses/start", data={"csrf": csrf_for(client)}, files={"file": ("rx.png", b"not an image", "image/png")})
    assert response.status_code == 400
    assert response.json()["detail"] == "Explicit processing consent is required."


def test_start_analysis_rejects_corrupt_pdf_and_unsupported_extension():
    from simpliscribe import main as main_module

    main_module._request_times.clear()
    token = csrf_for(client)
    try:
        corrupt_pdf = client.post(
            "/api/analyses/start",
            data={"consent": "true", "csrf": token},
            files={"file": ("rx.pdf", b"not a pdf", "application/pdf")},
        )
        assert corrupt_pdf.status_code == 400
        assert corrupt_pdf.json()["detail"] == "The uploaded file is not a valid PDF."

        unsupported = client.post(
            "/api/analyses/start",
            data={"consent": "true", "csrf": token},
            files={"file": ("rx.txt", b"Paracetamol 650 mg", "text/plain")},
        )
        assert unsupported.status_code == 400
        assert unsupported.json()["detail"] == "Unsupported file type."
    finally:
        main_module._request_times.clear()


def test_storage_isolates_analysis_owners():
    owner_a = "test-owner-a"
    owner_b = "test-owner-b"
    record = {"id": "owner-isolation-record", "created_at": "2026-07-11T00:00:00+00:00", "medications": []}
    try:
        append_history(record, owner_id=owner_a)
        assert get_analysis_record(record["id"], owner_a) == record
        assert get_analysis_record(record["id"], owner_b) is None
    finally:
        save_history([], owner_a)


def test_storage_rejects_stale_analysis_update():
    record = {"id": "stale-update-record", "created_at": "2026-07-11T00:00:00+00:00", "medications": []}
    try:
        append_history(record)
        first_copy = get_analysis_record(record["id"])
        stale_copy = get_analysis_record(record["id"])
        updated = deepcopy(first_copy)
        updated["review_status"] = "confirmed"

        assert update_analysis_record(record["id"], "local", updated, expected_record=first_copy)
        stale_copy["review_status"] = "rejected"
        assert not update_analysis_record(record["id"], "local", stale_copy, expected_record=stale_copy)
    finally:
        save_history([])


def test_review_endpoint_updates_owned_analysis():
    original_history = load_history()
    record = {
        "id": "review-test-id",
        "created_at": "2026-07-11T00:00:00+00:00",
        "medications": [{"name": "Paracetmol", "type": "Tablet", "dosage": "650 mg", "frequency": "once daily", "duration": "5 days"}],
    }
    try:
        append_history(record)
        response = client.patch(
            "/api/analyses/review-test-id/review",
            json={"status": "corrected", "medications": [{"name": "Paracetamol"}]},
            headers={"X-CSRF-Token": csrf_for(client)},
        )
        assert response.status_code == 200
        updated = get_analysis_record("review-test-id")
        assert updated["review_status"] == "corrected"
        assert updated["medications"][0]["name"] == "Paracetamol"
        assert updated["reviewed_by"] == "local"
        assert updated["review_versions"] == [
            {
                "version": 1,
                "recorded_at": updated["review_versions"][0]["recorded_at"],
                "status": "needs_review",
                "reviewed_at": None,
                "reviewed_by": None,
                "medications": [{"name": "Paracetmol", "type": "Tablet", "dosage": "650 mg", "frequency": "once daily", "duration": "5 days"}],
            }
        ]
        response = client.patch("/api/analyses/review-test-id/review", json={"status": "confirmed"}, headers={"X-CSRF-Token": csrf_for(client)})
        assert response.status_code == 200
        updated = get_analysis_record("review-test-id")
        assert updated["review_versions"][1]["status"] == "corrected"
        assert updated["review_versions"][1]["medications"][0]["name"] == "Paracetamol"
    finally:
        save_history(original_history)


def test_staged_analysis_removes_upload_when_ocr_is_unusable(monkeypatch):
    before = {path.name for path in settings.uploads_dir.iterdir()}
    monkeypatch.setattr("simpliscribe.web.extract_ocr_result", lambda _: (_ for _ in ()).throw(ValueError("unusable")))
    image_buffer = BytesIO()
    Image.new("RGB", (2, 2), "white").save(image_buffer, format="PNG")
    original_history = load_history()
    analysis_id = None
    try:
        start_resp, process_resp, _ = run_staged_analysis(client, image_buffer.getvalue(), "rx.png", csrf=csrf_for(client))
        assert start_resp.status_code == 201
        analysis_id = start_resp.json()["analysis_id"]
        assert process_resp.status_code == 422
        assert process_resp.json()["error_code"] == "UNUSABLE_PRESCRIPTION"
        assert {path.name for path in settings.uploads_dir.iterdir()} == before
    finally:
        if analysis_id:
            source = get_prescription_file(analysis_id)
            if source:
                (settings.prescription_storage_dir / source["storage_name"]).unlink(missing_ok=True)
        save_history(original_history)


def test_fallback_extract_handles_multiline_prescriptions():
    raw_text = "Paracetamol 650 tab od 5 days\nAmoxycillin 500 cap bd 5 days"
    medications = fallback_extract(raw_text)["medications"]

    assert len(medications) >= 2
    assert medications[0]["name"]
    assert medications[0]["frequency"] == "once daily"


def test_fallback_extract_skips_clinician_headers_and_unstructured_noise():
    raw_text = """Dr. S Patel
MBBS MD
Fox
Tab Omeprazole 500mg 1-0-0
Tab Paracetamol 10mg 0-1-0
Tab Pantoprazole 200mg 0-0-1"""

    medications = fallback_extract(raw_text)["medications"]

    assert [item["name"] for item in medications] == ["Omeprazole", "Paracetamol", "Pantoprazole"]


def test_fallback_extract_preserves_legacy_prescription_forms_without_dataset_matches():
    raw_text = """Tr Belledonna
15 me
Amphogel gsad
120me
M &FI Soluton
Sig: 5ml tid a.c."""

    medications = fallback_extract(raw_text)["medications"]
    names = [item["name"] for item in medications]

    assert any("Belledonna" in name for name in names)
    assert any("Amphogel" in name for name in names)
    assert any("M" in name for name in names)
    assert medications[0]["dosage"] == "15 mg"
    assert medications[1]["dosage"] == "120mg"
    assert all(item["name"] != "Sig:" for item in medications)


def test_fallback_extract_scans_past_long_prescription_headers():
    raw_text = """DD
FORM
1289
1 NOV 71
DOD PRESCRIPTION
John R. Doe, HM3, USN
U.S.S. Neverforgotten
MEDICAL FACILITY
DATE
23 JAN99
R (Superscription)
gm or ml
(Inscription)
Tr Belledonna
15 me
Amphogel gsad
120me
(Subscription)
M &FI Soluton
(Signa)
Sig: 5ml tid a.c.
MFGR: Wyeth"""

    medications = fallback_extract(raw_text)["medications"]

    assert [item["name"] for item in medications] == ["Belledonna", "Amphogel Gsad", "M &Fi"]


def test_build_medication_record_normalizes_model_output_fields():
    record = build_medication_record(
        name="Paracetamol",
        category="General",
        medication_type="Tabular",
        dosage="650 mg daily for 5 days",
        frequency="od",
        duration="for 5 day",
        insight="Follow the prescription exactly as written.",
        entry=None,
    )

    assert record["type"] == "Tablet"
    assert record["dosage"] == "650 mg"
    assert record["frequency"] == "once daily"
    assert record["duration"] == "5 days"


def test_refine_model_medications_uses_ocr_heuristics_for_shorthand_fields():
    raw_text = "Amoxycillin 500 cap bd 5 days\nCetirizine 10 tab hs 3 days"
    model_medications = [
        {
            "name": "Amoxycillin",
            "category": "General",
            "type": "Tablet",
            "dosage": "500 mg",
            "frequency": "twice daily",
            "duration": "5 days",
            "insight": "Follow the prescription exactly as written.",
        },
        {
            "name": "Cetirizine",
            "category": "General",
            "type": "Tablet",
            "dosage": "10 mg",
            "frequency": "three times daily",
            "duration": "3 days",
            "insight": "Follow the prescription exactly as written.",
        },
    ]

    refined = refine_model_medications(raw_text, model_medications)

    assert refined[0]["type"] == "Capsule"
    assert refined[1]["frequency"] == "at bedtime"


def test_report_download_route_returns_pdf():
    original_history = load_history()
    record = {
        "id": "test-report-id",
        "filename": "sample-prescription.pdf",
        "created_at": "2026-03-11T12:00:00+00:00",
        "raw_text": "Paracetamol 650 tab od 5 days",
        "medications": [
            {
                "name": "Paracetamol",
                "category": "General",
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "once daily",
                "duration": "5 days",
                "insight": "Use as directed.",
                "source": "OCR only",
                "source_datasets": [],
                "composition": "Paracetamol",
                "manufacturer": "",
                "pack_size": "",
                "therapeutic_class": "",
                "chemical_class": "",
                "action_class": "",
                "substitutes": [],
                "uses": [],
                "side_effects": [],
            }
        ],
    }

    try:
        append_history(record)
        response = client.get("/api/report/test-report-id")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/pdf"
        assert response.content.startswith(b"%PDF")
    finally:
        save_history(original_history)


def test_report_download_pdf_contains_expected_content():
    original_history = load_history()
    record = {
        "id": "test-report-content-id",
        "filename": "sample prescription.pdf",
        "created_at": "2026-03-11T12:00:00+00:00",
        "patient_name": "Ananya Sharma",
        "doctor_name": "Dr. Meera Rao",
        "date": "2026-03-11",
        "review_status": "needs_review",
        "review_versions": [{"version": 1}],
        "pipeline": {"ocr_confidence": 0.87},
        "raw_text": "Paracetamol 650 tab od 5 days",
        "medications": [
            {
                "name": "Paracetamol",
                "category": "Analgesic",
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "once daily",
                "duration": "5 days",
                "insight": "Use as directed.",
                "source": "OCR + dataset match",
                "source_datasets": ["India Medicines Dataset"],
                "composition": "Paracetamol",
                "manufacturer": "ABC Pharma",
                "pack_size": "15 tablets",
                "therapeutic_class": "Pain relief",
                "chemical_class": "Anilide",
                "action_class": "Analgesic",
                "substitutes": ["Dolo 650"],
                "uses": ["Fever"],
                "side_effects": ["Nausea"],
                "requires_review": True,
                "review_reasons": ["Medicine name must be confirmed."],
            }
        ],
    }

    try:
        append_history(record)
        response = client.get("/api/report/test-report-content-id")

        assert response.status_code == 200
        assert 'filename="sample_prescription_report.pdf"' in response.headers["content-disposition"]

        document = fitz.open(stream=response.content, filetype="pdf")
        extracted_text = "\n".join(page.get_text() for page in document)
        normalized_text = " ".join(extracted_text.split())

        assert "Prescription Analysis Report" in extracted_text
        assert "Ananya Sharma" in extracted_text
        assert "Dr. Meera Rao" in extracted_text
        assert "87%" in extracted_text
        assert "Paracetamol" in extracted_text
        assert "ABC Pharma" not in extracted_text
        assert "Dataset reference strength could not be verified against this prescription." in normalized_text
        assert "Dolo 650" not in extracted_text
        assert "Take once daily for 5 days." in normalized_text
        assert "Contains Paracetamol (500mg)" not in normalized_text
        assert "Paracetamol 650 tab od 5 days" in extracted_text
        assert "Needs review" in extracted_text
        assert "PRIOR REVIEW STATES" in extracted_text.upper()
        assert "1" in extracted_text
        assert "Medicine name must be confirmed." in extracted_text
    finally:
        save_history(original_history)
