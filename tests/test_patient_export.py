from __future__ import annotations

import re
import secrets

import fitz
import pytest
from fastapi.testclient import TestClient

from simpliscribe.config import settings
from simpliscribe.main import app
from simpliscribe.storage import append_history, load_history, save_history

client = TestClient(app)


def _sample_record(
    record_id: str,
    *,
    prescription_state: str = "confirmed",
    review_status: str = "confirmed",
) -> dict:
    return {
        "id": record_id,
        "filename": "patient handout.png",
        "created_at": "2026-12-18T08:00:00+00:00",
        "reviewed_at": "2026-12-18T09:15:00+00:00",
        "reviewed_by": "pharmacist-alice",
        "prescription_state": prescription_state,
        "review_status": review_status,
        "patient_name": "Rohan Kulkarni",
        "doctor_name": "Dr. Priya Nair",
        "date": "2026-12-18",
        "raw_text": "SECRET_RAW_OCR_LINE_98765 Tab Dolo 650 1-0-1",
        "review_versions": [{"version": 1, "status": "needs_review"}],
        "pipeline": {
            "ocr_confidence": 0.88,
            "requested_provider": "custom-endpoint-provider",
            "used_provider": "internal-llm-v9",
            "duplicate_salt_warnings": [
                {
                    "salt": "paracetamol",
                    "display_salt": "Paracetamol",
                    "cumulative_strength_mg": 1150.0,
                    "medications": [
                        {"name": "Dolo", "strength": "650 mg"},
                        {"name": "Calpol", "strength": "500 mg"},
                    ],
                }
            ],
            "consensus": {
                "mode": "dual_consensus",
                "vision_used": True,
                "agreed_count": 1,
                "conflict_count": 1,
                "ocr_only_count": 0,
                "vlm_only_count": 0,
                "suppressed_vlm_ungrounded_count": 1,
                "suppressed_vlm_ungrounded": [{"name": "WithheldPhantomMed"}],
            },
        },
        "medications": [
            {
                "name": "Dolo",
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "twice daily after food",
                "duration": "5 days",
                "source_datasets": ["InternalDatasetX"],
                "substitutes": ["SecretSubstituteAlt"],
                "lasa_risk": True,
                "lasa_neighbors": [{"name": "Dolo-M", "composition": "Paracetamol + Mefenamic"}],
                "dosing_flags": ["Verify maximum daily paracetamol dose."],
                "consensus_status": "conflict",
                "consensus_diff": {"dosage": {"ocr": "650 mg", "vlm": "500 mg"}},
                "sig": {
                    "morning": 1,
                    "afternoon": 0,
                    "evening": 0,
                    "night": 1,
                    "meal_relation": "after_food",
                    "timing_label": "After food",
                    "total_units": 10.0,
                    "human_schedule": "1 morning, 1 night after food for 5 days (10 units).",
                },
            },
            {
                "name": "Calpol",
                "type": "Tablet",
                "dosage": "500 mg",
                "frequency": "as needed",
                "duration": "3 days",
                "patient_entered": True,
                "sig": {
                    "morning": 0,
                    "afternoon": 0,
                    "evening": 0,
                    "night": 0,
                    "meal_relation": "any",
                    "timing_label": "SOS",
                    "is_sos": True,
                    "total_units": None,
                    "human_schedule": "Take as needed for fever.",
                },
            },
        ],
    }


@pytest.mark.parametrize(
    ("state", "status"),
    [
        ("review_required", "needs_review"),
        ("review_required", "rejected"),
        ("confirmed", "rejected"),
        ("confirmed", "needs_review"),
    ],
)
def test_patient_pdf_export_blocks_unconfirmed_records(state: str, status: str):
    original_history = load_history()
    record_id = f"pat-gate-{state}-{status}"
    try:
        append_history(_sample_record(record_id, prescription_state=state, review_status=status))
        resp = client.get(f"/api/analyses/{record_id}/report.pdf?mode=patient")
        assert resp.status_code == 409
        assert resp.json()["error_code"] == "CONFIRMATION_REQUIRED"

        print_resp = client.get(f"/details/{record_id}/print")
        assert print_resp.status_code == 409
        assert "Confirmation required" in print_resp.text
        assert "SECRET_RAW_OCR_LINE_98765" not in print_resp.text
        assert "WithheldPhantomMed" not in print_resp.text
    finally:
        save_history(original_history)


def test_patient_export_invalid_mode_returns_400():
    resp = client.get("/api/report/any-id?mode=invalid")
    assert resp.status_code == 400


@pytest.mark.parametrize("review_status", ["confirmed", "corrected"])
def test_patient_pdf_export_confirmed_content_and_strict_exclusions(review_status: str):
    original_history = load_history()
    record_id = f"pat-ok-{review_status}"
    try:
        append_history(_sample_record(record_id, prescription_state="confirmed", review_status=review_status))

        # Default download (attachment)
        resp = client.get(f"/api/analyses/{record_id}/report.pdf?mode=patient")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.headers["content-disposition"].startswith("attachment;")
        assert 'filename="patient_handout_medication_schedule.pdf"' in resp.headers["content-disposition"]
        assert resp.headers["cache-control"] == "no-store"
        assert resp.headers["x-content-type-options"] == "nosniff"

        # Inline preview via alias endpoint
        inline_resp = client.get(f"/api/report/{record_id}?mode=patient&inline=1")
        assert inline_resp.status_code == 200
        assert inline_resp.headers["content-disposition"].startswith("inline;")

        with fitz.open(stream=resp.content, filetype="pdf") as doc:
            text = "\n".join(page.get_text() for page in doc)
            first_page = doc[0].get_text()

        # Required patient-facing content
        assert "PATIENT MEDICATION SCHEDULE" in text
        assert "REVIEWED & CONFIRMED" in text
        assert "Rohan Kulkarni" in text
        assert "Dr. Priya Nair" in text
        assert "18 Dec 2026, 09:15 UTC" in text
        assert "Dolo" in text
        assert "Calpol" in text
        assert "After food" in text
        assert "As needed (SOS)" in text
        assert "10 units" in text
        assert "10.0 units" not in text
        assert "Duplicate active ingredient detected" in text
        assert "LASA" in text
        assert "Dolo-M" in text
        assert "Dosing check:" in text
        assert "Patient-entered line" in text
        assert "Important Reminders" in text
        assert "Page 1 of" in first_page

        # Strictly excluded internal/review clutter
        lowered = text.lower()
        assert "SECRET_RAW_OCR_LINE_98765" not in text
        assert "88%" not in text
        assert "internal-llm-v9" not in text
        assert "custom-endpoint-provider" not in text
        assert "dual_consensus" not in text
        assert "engine disagreement" not in lowered
        assert "consensus_diff" not in lowered
        assert "WithheldPhantomMed" not in text
        assert "suppressed_vlm_ungrounded" not in lowered
        assert "InternalDatasetX" not in text
        assert "SecretSubstituteAlt" not in text
        assert "prior review states" not in lowered
        assert "report trace" not in lowered
        assert "pharmacist-alice" not in text
    finally:
        save_history(original_history)


def test_patient_print_html_renders_clean_schedule_when_confirmed():
    original_history = load_history()
    record_id = "pat-print-html-ok"
    try:
        append_history(_sample_record(record_id, prescription_state="confirmed", review_status="confirmed"))
        resp = client.get(f"/details/{record_id}/print")
        assert resp.status_code == 200
        html = resp.text

        assert "Patient Medication Schedule" in html
        assert "Rohan Kulkarni" in html
        assert "Dr. Priya Nair" in html
        assert "18 Dec 2026, 09:15 UTC" in html
        assert "Dolo" in html
        assert "Calpol" in html
        assert "Morning" in html
        assert "Afternoon" in html
        assert "Evening" in html
        assert "Night" in html
        assert "After food" in html
        assert "As needed (SOS)" in html
        assert "Duplicate active ingredient detected" in html
        assert "Dolo-M" in html
        assert "Dosing check:" in html
        assert f"/api/analyses/{record_id}/report.pdf?mode=patient" in html
        assert f"/api/analyses/{record_id}/report.pdf?mode=patient&amp;inline=1" in html
        assert f"/details/{record_id}" in html

        # Strictly excluded internal clutter
        assert "SECRET_RAW_OCR_LINE_98765" not in html
        assert "WithheldPhantomMed" not in html
        assert "internal-llm-v9" not in html
        assert "dual_consensus" not in html
        assert "InternalDatasetX" not in html
        assert "SecretSubstituteAlt" not in html
        assert "prior review states" not in html.lower()
        assert "report trace" not in html.lower()
    finally:
        save_history(original_history)


def test_patient_export_and_print_respect_auth_and_ownership():
    from simpliscribe import main as main_module

    original_history = load_history()
    original_required = settings.auth_required
    original_email = settings.admin_email
    original_password = settings.admin_password
    record_id = "pat-auth-owner-test"
    main_module._login_times.clear()
    main_module._request_times.clear()
    test_password = secrets.token_hex(16)
    object.__setattr__(settings, "auth_required", True)
    object.__setattr__(settings, "admin_email", "reviewer@example.test")
    object.__setattr__(settings, "admin_password", test_password)
    auth_client = TestClient(app)
    try:
        # Stored under a different owner than the authenticated admin user
        append_history(
            _sample_record(record_id, prescription_state="confirmed", review_status="confirmed"),
            owner_id="other-owner-id",
        )

        # Unauthenticated redirects / 401
        assert auth_client.get(f"/api/analyses/{record_id}/report.pdf?mode=patient", follow_redirects=False).status_code == 401
        assert auth_client.get(f"/details/{record_id}/print", follow_redirects=False).status_code == 303

        # Sign in as reviewer@example.test (different owner)
        login_page = auth_client.get("/login")
        csrf = re.search(r'name="csrf" value="([^"]+)"', login_page.text).group(1)
        login_resp = auth_client.post(
            "/login",
            data={"email": "reviewer@example.test", "password": test_password, "csrf": csrf},
            follow_redirects=False,
        )
        assert login_resp.status_code == 303

        # Should receive 404 (ownership isolation)
        assert auth_client.get(f"/api/analyses/{record_id}/report.pdf?mode=patient").status_code == 404
        assert auth_client.get(f"/details/{record_id}/print").status_code == 404
    finally:
        object.__setattr__(settings, "auth_required", original_required)
        object.__setattr__(settings, "admin_email", original_email)
        object.__setattr__(settings, "admin_password", original_password)
        save_history(original_history)
