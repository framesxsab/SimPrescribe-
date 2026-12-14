from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO

import fitz
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from simpliscribe import inference
from simpliscribe.config import settings
from simpliscribe.inference import structure_medications
from simpliscribe.main import app
from simpliscribe.ocr import OCRLine, _collect_paddle_lines
from simpliscribe.storage import append_history, get_prescription_file, load_history, save_history, save_prescription_file
from tests.test_app import csrf_for

client = TestClient(app)


def test_collect_paddle_lines_parses_v3_polys_and_applies_inverse_affine():
    # Simulate an image rotated 90 degrees / shifted via inverse_affine, falling back across rec_polys -> dt_polys -> rec_boxes.
    results = [
        {
            "rec_texts": ["Tab Dolo 650 mg 1-0-1", "x 5 days", "Tab Pan 40 mg OD"],
            "rec_scores": [0.96, 0.88, 0.91],
            "rec_polys": [np.array([[100, 100], [500, 100], [500, 140], [100, 140]]), None, None],
            "dt_polys": [None, np.array([[100, 150], [260, 150], [260, 185], [100, 185]]), None],
            "rec_boxes": [None, None, np.array([100, 220, 460, 260])],
        }
    ]
    # Shift x by +20 and y by +10 in inverse transform.
    inv_affine = ((1.0, 0.0, 20.0), (0.0, 1.0, 10.0))
    lines = _collect_paddle_lines(
        results,
        inverse_affine=inv_affine,
        image_width=1000,
        image_height=500,
        page_index=0,
    )
    assert len(lines) == 3
    assert [line.line_index for line in lines] == [0, 1, 2]
    assert lines[0].bbox == (0.12, 0.22, 0.52, 0.3)
    assert lines[1].bbox == (0.12, 0.32, 0.28, 0.39)
    assert lines[2].bbox == (0.12, 0.46, 0.48, 0.54)
    assert all(0.0 <= coord <= 1.0 for line in lines for coord in line.bbox)


def test_structure_medications_threads_line_provenance_including_continuations():
    ocr_lines = [
        OCRLine(text="Tab Dolo 650 mg", confidence=0.95, line_index=0, bbox=(0.10, 0.20, 0.45, 0.26)),
        OCRLine(text="1-0-1 x 5 days", confidence=0.85, line_index=1, bbox=(0.10, 0.27, 0.35, 0.33)),
        OCRLine(text="Tab Azithral 500 mg OD 3 days", confidence=0.92, line_index=2, bbox=(0.10, 0.40, 0.55, 0.46)),
    ]
    result = structure_medications(
        "\n".join(line.text for line in ocr_lines),
        ocr_lines=ocr_lines,
    )
    meds = result["medications"]
    assert len(meds) == 2

    assert meds[0]["name"] == "Dolo"
    assert meds[0]["source_line_indices"] == [0, 1]
    assert meds[0]["source_bboxes"] == [[0.10, 0.20, 0.45, 0.26], [0.10, 0.27, 0.35, 0.33]]
    assert meds[0]["ocr_line_confidence"] == 0.9

    assert meds[1]["name"] == "Azithral"
    assert meds[1]["source_line_indices"] == [2]
    assert meds[1]["source_bboxes"] == [[0.10, 0.40, 0.55, 0.46]]
    assert meds[1]["ocr_line_confidence"] == 0.92


def test_source_image_endpoint_serves_png_renders_pdf_and_enforces_auth_and_expiry(tmp_path):
    original_history = load_history()
    original_required = settings.auth_required
    original_email = settings.admin_email
    original_password = settings.admin_password
    original_storage_dir = settings.prescription_storage_dir
    object.__setattr__(settings, "prescription_storage_dir", tmp_path)

    png_analysis_id = "prov-png-analysis"
    pdf_analysis_id = "prov-pdf-analysis"
    expired_analysis_id = "prov-expired-analysis"
    other_owner_id = "prov-other-owner-analysis"

    png_buf = BytesIO()
    Image.new("RGB", (240, 120), (240, 248, 255)).save(png_buf, format="PNG")
    (tmp_path / "rx.png").write_bytes(png_buf.getvalue())

    pdf_path = tmp_path / "rx.pdf"
    doc = fitz.open()
    page = doc.new_page(width=200, height=120)
    page.insert_text((20, 50), "Tab Dolo 650 mg")
    doc.save(pdf_path)
    doc.close()

    (tmp_path / "expired.png").write_bytes(png_buf.getvalue())
    (tmp_path / "other.png").write_bytes(png_buf.getvalue())

    now = datetime.now(timezone.utc)
    try:
        for aid, storage_name, owner, ctype, exp in (
            (png_analysis_id, "rx.png", "local", "image/png", now + timedelta(days=1)),
            (pdf_analysis_id, "rx.pdf", "local", "application/pdf", now + timedelta(days=1)),
            (expired_analysis_id, "expired.png", "local", "image/png", now - timedelta(minutes=5)),
            (other_owner_id, "other.png", "someone-else", "image/png", now + timedelta(days=1)),
        ):
            append_history({"id": aid, "created_at": now.isoformat(), "filename": storage_name, "medications": []}, owner_id=owner)
            save_prescription_file({
                "id": f"file-{aid}",
                "analysis_id": aid,
                "owner_id": owner,
                "storage_name": storage_name,
                "original_name": storage_name,
                "content_type": ctype,
                "sha256": "0" * 64,
                "created_at": now,
                "expires_at": exp,
            })

        png_resp = client.get(f"/api/analyses/{png_analysis_id}/source-image")
        assert png_resp.status_code == 200
        assert png_resp.headers["content-type"].startswith("image/png")
        assert "private" in png_resp.headers["cache-control"]
        assert "no-store" in png_resp.headers["cache-control"]

        pdf_resp = client.get(f"/api/analyses/{pdf_analysis_id}/source-image")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("image/png")
        assert pdf_resp.content.startswith(b"\x89PNG")

        expired_resp = client.get(f"/api/analyses/{expired_analysis_id}/source-image")
        assert expired_resp.status_code == 404

        missing_resp = client.get("/api/analyses/does-not-exist/source-image")
        assert missing_resp.status_code == 404

        # Enforce 401 when auth is enabled and unauthenticated, and 403 for another owner's file.
        object.__setattr__(settings, "auth_required", True)
        object.__setattr__(settings, "admin_email", "reviewer@example.test")
        object.__setattr__(settings, "admin_password", "correct horse battery staple")
        auth_client = TestClient(app)

        unauth_resp = auth_client.get(f"/api/analyses/{png_analysis_id}/source-image")
        assert unauth_resp.status_code == 401

        csrf = csrf_for(auth_client)
        login_resp = auth_client.post(
            "/login",
            data={"email": "reviewer@example.test", "password": "correct horse battery staple", "csrf": csrf},
            follow_redirects=False,
        )
        assert login_resp.status_code == 303

        forbidden_resp = auth_client.get(f"/api/analyses/{other_owner_id}/source-image")
        assert forbidden_resp.status_code == 403
    finally:
        object.__setattr__(settings, "auth_required", original_required)
        object.__setattr__(settings, "admin_email", original_email)
        object.__setattr__(settings, "admin_password", original_password)
        object.__setattr__(settings, "prescription_storage_dir", original_storage_dir)
        save_history(original_history)
        save_history([], owner_id="someone-else")
        assert get_prescription_file(png_analysis_id) is not None


def test_legacy_analysis_without_ocr_lines_hides_canvas_and_renders_cleanly(monkeypatch):
    legacy_record = {
        "id": "legacy-no-bboxes",
        "filename": "legacy.png",
        "created_at": "2026-12-14T10:00:00+00:00",
        "prescription_state": "confirmed",
        "raw_text": "Tab Dolo 650 mg OD",
        "medications": [
            {
                "name": "Dolo",
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "once daily",
                "duration": "5 days",
                "requires_review": False,
            }
        ],
        "pipeline": {"used_provider": "fallback", "human_review_required": True},
    }
    monkeypatch.setattr("simpliscribe.web.get_analysis_record", lambda *_a, **_kw: legacy_record)
    monkeypatch.setattr(inference, "hydrate_medication_references", lambda meds: meds)
    monkeypatch.setattr("simpliscribe.web._has_accessible_source_image", lambda *_a, **_kw: False)

    resp = client.get("/details/legacy-no-bboxes")
    assert resp.status_code == 200
    assert 'id="provenance-canvas-panel"' not in resp.text
    assert "/static/bbox_canvas.js" not in resp.text
