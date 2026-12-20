from __future__ import annotations

import base64
import secrets
from datetime import datetime, timedelta, timezone
from io import BytesIO

import fitz
import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from simpliscribe import inference
from simpliscribe.config import Settings, settings
from simpliscribe.inference import reevaluate_medications, structure_medications
from simpliscribe.main import app
from simpliscribe.storage import (
    append_history,
    get_analysis_record,
    load_history,
    save_history,
    save_prescription_file,
)
from simpliscribe.vision_client import (
    MAX_VISION_IMAGE_DIM,
    build_vision_request_payload,
    encode_document_for_vision,
    extract_medications_with_vision,
)
from tests.test_app import csrf_for

client = TestClient(app)


def _seed_review_record(analysis_id: str, raw_text: str, owner: str = "local") -> dict:
    parsed = structure_medications(raw_text)
    record = {
        "id": analysis_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "filename": "rx.png",
        "prescription_state": "review_required",
        "processing_stage": "review_ready",
        "review_status": "needs_review",
        "raw_text": raw_text,
        "patient_name": parsed.get("patient_name", "N/A"),
        "doctor_name": parsed.get("doctor_name", "N/A"),
        "date": parsed.get("date", "N/A"),
        "medications": parsed["medications"],
        "pipeline": parsed["pipeline"],
    }
    append_history(record, owner_id=owner)
    return record


def test_reevaluate_dolo_to_combiflam_raises_duplicate_paracetamol_on_preview_and_save():
    original_history = load_history()
    analysis_id = "m6-dup-paracetamol-test"
    try:
        _seed_review_record(
            analysis_id,
            "1. Tab Dolo 650 mg 1-0-1 x 5 days\n2. Tab Calpol 500 mg SOS x 3 days",
        )
        # Note: Both Dolo 650 and Calpol 500 already share Paracetamol; verify editing Dolo -> Combiflam
        # preserves the typed name "Combiflam" and detects Paracetamol duplication, and changing to Pan clears it.
        # First start with Azithral + Calpol (no duplicate), then edit Azithral -> Combiflam.
        save_history(original_history)
        _seed_review_record(
            analysis_id,
            "1. Tab Azithral 500 mg OD x 3 days\n2. Tab Calpol 500 mg SOS x 3 days",
        )
        initial = get_analysis_record(analysis_id)
        assert not initial["pipeline"].get("duplicate_salts")

        csrf = csrf_for(client)
        preview_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    {"name": "Combiflam", "type": "Tablet", "dosage": "N/A", "frequency": "twice daily", "duration": "5 days"},
                    {"name": "Calpol", "type": "Tablet", "dosage": "500 mg", "frequency": "as needed", "duration": "3 days"},
                ]
            },
        )
        assert preview_resp.status_code == 200
        preview_data = preview_resp.json()
        assert preview_data["medications"][0]["name"] == "Combiflam"
        assert "paracetamol" in preview_data["duplicate_salts"]
        assert any(w["salt"] == "paracetamol" for w in preview_data["duplicate_salt_warnings"])

        # Preview must NOT mutate persisted DB record.
        unchanged = get_analysis_record(analysis_id)
        assert unchanged["medications"][0]["name"] == "Azithral"
        assert not unchanged["pipeline"].get("duplicate_salts")

        # Save via PATCH and verify persisted flags + PDF banner.
        save_resp = client.patch(
            f"/api/analyses/{analysis_id}/review",
            headers={"X-CSRF-Token": csrf},
            json={
                "status": "corrected",
                "medications": [
                    {"name": "Combiflam", "type": "Tablet", "dosage": "N/A", "frequency": "twice daily", "duration": "5 days"},
                ],
            },
        )
        assert save_resp.status_code == 200
        saved = get_analysis_record(analysis_id)
        assert saved["medications"][0]["name"] == "Combiflam"
        assert "paracetamol" in saved["duplicate_salts"]
        assert "paracetamol" in saved["pipeline"]["duplicate_salts"]

        pdf_resp = client.get(f"/api/analyses/{analysis_id}/report.pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"].startswith("application/pdf")
        with fitz.open(stream=pdf_resp.content, filetype="pdf") as doc:
            pdf_text = " ".join(page.get_text() for page in doc)
        assert "Duplicate active ingredient detected" in pdf_text
        assert "Paracetamol" in pdf_text

        # Changing Combiflam -> Pan clears the duplicate-Paracetamol warning on save.
        clear_resp = client.patch(
            f"/api/analyses/{analysis_id}/review",
            headers={"X-CSRF-Token": csrf},
            json={
                "status": "confirmed",
                "medications": [
                    {"name": "Pan", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily before food", "duration": "14 days"},
                ],
            },
        )
        assert clear_resp.status_code == 200
        cleared = get_analysis_record(analysis_id)
        assert cleared["duplicate_salts"] == []
        assert "duplicate_salts" not in cleared["pipeline"]
        assert "duplicate_salt_warnings" not in cleared["pipeline"]
    finally:
        save_history(original_history)


def test_reevaluate_frequency_bd_to_1_1_1_x_5d_updates_sig_and_pdf_schedule():
    original_history = load_history()
    analysis_id = "m6-sig-recompute-test"
    try:
        _seed_review_record(
            analysis_id,
            "1. Tab Dolo 650 mg BD x 5 days",
        )
        csrf = csrf_for(client)
        preview_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "1-1-1 x 5d", "duration": "5 days"},
                ]
            },
        )
        assert preview_resp.status_code == 200
        sig = preview_resp.json()["medications"][0]["sig"]
        assert sig["morning"] == 1
        assert sig["afternoon"] == 1
        assert sig["evening"] == 0
        assert sig["night"] == 1
        assert sig["duration_days"] == 5
        assert sig["total_units"] == 15

        save_resp = client.patch(
            f"/api/analyses/{analysis_id}/review",
            headers={"X-CSRF-Token": csrf},
            json={
                "status": "confirmed",
                "medications": [
                    {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "1-1-1 x 5d", "duration": "5 days"},
                ],
            },
        )
        assert save_resp.status_code == 200
        saved = get_analysis_record(analysis_id)
        assert saved["medications"][0]["sig"]["total_units"] == 15
        assert saved["prescription_state"] == "confirmed"

        pdf_resp = client.get(f"/api/analyses/{analysis_id}/report.pdf")
        assert pdf_resp.status_code == 200
        with fitz.open(stream=pdf_resp.content, filetype="pdf") as doc:
            pdf_text = " ".join(" ".join(page.get_text() for page in doc).split())
        assert "15 units" in pdf_text
    finally:
        save_history(original_history)


def test_preview_review_enforces_auth_and_csrf_and_lasa_recheck():
    original_history = load_history()
    original_required = settings.auth_required
    original_email = settings.admin_email
    original_password = settings.admin_password
    analysis_id = "m6-preview-auth-test"
    try:
        # Direct helper test for LASA re-evaluation.
        lasa_res = reevaluate_medications(
            [{"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "OD", "duration": "5 days"}],
            [{"name": "Lasix", "dosage": "40 mg"}],
        )
        assert lasa_res["medications"][0]["lasa_risk"] is True
        assert lasa_res["medications"][0]["lasa_neighbors"]

        # Without CSRF header -> 403.
        _seed_review_record(analysis_id, "1. Tab Dolo 650 mg OD x 5 days", owner="reviewer@example.test")
        no_csrf = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            json={"medications": [{"name": "Dolo"}]},
        )
        assert no_csrf.status_code == 403

        # With auth enabled and unauthenticated -> 401.
        object.__setattr__(settings, "auth_required", True)
        object.__setattr__(settings, "admin_email", "reviewer@example.test")
        object.__setattr__(settings, "admin_password", secrets.token_hex(24))
        auth_client = TestClient(app)
        unauth = auth_client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            json={"medications": [{"name": "Dolo"}]},
        )
        assert unauth.status_code == 401
    finally:
        object.__setattr__(settings, "auth_required", original_required)
        object.__setattr__(settings, "admin_email", original_email)
        object.__setattr__(settings, "admin_password", original_password)
        save_history(original_history)
        save_history([], owner_id="reviewer@example.test")


def test_multipage_pdf_source_image_pagination_and_details_controls(tmp_path, monkeypatch):
    original_history = load_history()
    original_storage_dir = settings.prescription_storage_dir
    object.__setattr__(settings, "prescription_storage_dir", tmp_path)

    pdf_id = "m6-multipage-pdf"
    png_id = "m6-singlepage-png"

    pdf_path = tmp_path / "multipage.pdf"
    doc = fitz.open()
    p0 = doc.new_page(width=400, height=300)
    p0.insert_text((36, 80), "1. Tab Dolo 650 mg 1-0-1 x 5 days")
    p1 = doc.new_page(width=400, height=300)
    p1.insert_text((36, 80), "2. Tab Azithral 500 mg OD x 3 days")
    doc.save(pdf_path)
    doc.close()

    png_buf = BytesIO()
    Image.new("RGB", (240, 120), (255, 255, 255)).save(png_buf, format="PNG")
    (tmp_path / "single.png").write_bytes(png_buf.getvalue())

    now = datetime.now(timezone.utc)
    try:
        append_history(
            {
                "id": pdf_id,
                "created_at": now.isoformat(),
                "filename": "multipage.pdf",
                "prescription_state": "review_required",
                "page_count": 2,
                "ocr_lines": [
                    {"line_index": 0, "text": "1. Tab Dolo 650 mg 1-0-1 x 5 days", "confidence": 0.96, "bbox": [0.1, 0.2, 0.8, 0.3], "page_index": 0},
                    {"line_index": 1, "text": "2. Tab Azithral 500 mg OD x 3 days", "confidence": 0.94, "bbox": [0.1, 0.2, 0.8, 0.3], "page_index": 1},
                ],
                "medications": [
                    {
                        "name": "Dolo",
                        "type": "Tablet",
                        "dosage": "650 mg",
                        "frequency": "twice daily",
                        "duration": "5 days",
                        "source_line_indices": [0],
                        "source_bboxes": [[0.1, 0.2, 0.8, 0.3]],
                    },
                    {
                        "name": "Azithral",
                        "type": "Tablet",
                        "dosage": "500 mg",
                        "frequency": "once daily",
                        "duration": "3 days",
                        "source_line_indices": [1],
                        "source_bboxes": [[0.1, 0.2, 0.8, 0.3]],
                    },
                ],
            },
            owner_id="local",
        )
        save_prescription_file({
            "id": "file-m6-pdf",
            "analysis_id": pdf_id,
            "owner_id": "local",
            "storage_name": "multipage.pdf",
            "original_name": "multipage.pdf",
            "content_type": "application/pdf",
            "sha256": "0" * 64,
            "created_at": now,
            "expires_at": now + timedelta(days=1),
        })

        append_history({"id": png_id, "created_at": now.isoformat(), "filename": "single.png", "medications": []}, owner_id="local")
        save_prescription_file({
            "id": "file-m6-png",
            "analysis_id": png_id,
            "owner_id": "local",
            "storage_name": "single.png",
            "original_name": "single.png",
            "content_type": "image/png",
            "sha256": "0" * 64,
            "created_at": now,
            "expires_at": now + timedelta(days=1),
        })

        p0_resp = client.get(f"/api/analyses/{pdf_id}/source-image?page=0")
        assert p0_resp.status_code == 200
        assert p0_resp.content.startswith(b"\x89PNG")
        assert p0_resp.headers["x-page-count"] == "2"
        assert p0_resp.headers["x-page-index"] == "0"

        p1_resp = client.get(f"/api/analyses/{pdf_id}/source-image?page=1")
        assert p1_resp.status_code == 200
        assert p1_resp.content.startswith(b"\x89PNG")
        assert p1_resp.headers["x-page-index"] == "1"
        assert p1_resp.content != p0_resp.content

        assert client.get(f"/api/analyses/{pdf_id}/source-image?page=2").status_code == 404
        assert client.get(f"/api/analyses/{pdf_id}/source-image?page=-1").status_code == 400
        assert client.get(f"/api/analyses/{png_id}/source-image?page=1").status_code == 404

        status_resp = client.get(f"/api/analyses/{pdf_id}/status")
        assert status_resp.status_code == 200
        assert status_resp.json()["page_count"] == 2

        monkeypatch.setattr(inference, "hydrate_medication_references", lambda meds: meds)
        details_resp = client.get(f"/details/{pdf_id}")
        assert details_resp.status_code == 200
        assert 'id="bbox-page-prev"' in details_resp.text
        assert 'id="bbox-page-next"' in details_resp.text
        assert "Page 1 of 2" in details_resp.text
        assert '"pageCount": 2' in details_resp.text
    finally:
        object.__setattr__(settings, "prescription_storage_dir", original_storage_dir)
        save_history(original_history)


def test_multipage_vision_encoding_and_payload_blocks(tmp_path, monkeypatch):
    pdf_path = tmp_path / "five_pages.pdf"
    doc = fitz.open()
    for page_num in range(5):
        page = doc.new_page(width=1200, height=900)
        page.insert_text((60, 120), f"Page {page_num + 1}: Tab Dolo 650 mg OD")
    doc.save(pdf_path)
    doc.close()

    uris_3 = encode_document_for_vision(file_path=pdf_path, max_pages=3)
    assert len(uris_3) == 3
    assert len(set(uris_3)) == 3
    for uri in uris_3:
        assert uri.startswith("data:image/jpeg;base64,")
        decoded = Image.open(BytesIO(base64.b64decode(uri.split(",", 1)[1])))
        assert max(decoded.size) <= MAX_VISION_IMAGE_DIM

    uris_2 = encode_document_for_vision(file_path=pdf_path, max_pages=2)
    assert len(uris_2) == 2

    payload = build_vision_request_payload(uris_3, "Qwen/Qwen2.5-VL-7B-Instruct")
    content = payload["messages"][1]["content"]
    assert content[0]["type"] == "text"
    image_blocks = [item for item in content if item["type"] == "image_url"]
    assert len(image_blocks) == 3
    assert [item["image_url"]["url"] for item in image_blocks] == uris_3

    captured: dict[str, object] = {}

    class FakeClient:
        def __init__(self, timeout: float):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def post(self, url: str, headers: dict[str, str], json: dict[str, object]):
            captured["payload"] = json
            body = {
                "choices": [{
                    "message": {
                        "content": '{"patient_name":"N/A","doctor_name":"N/A","date":"N/A","medications":[{"name":"Dolo","type":"Tablet","dosage":"650 mg","frequency":"once daily","duration":"5 days"}]}'
                    }
                }]
            }
            return httpx.Response(200, json=body, request=httpx.Request("POST", url))

    monkeypatch.setattr("simpliscribe.vision_client.httpx.Client", FakeClient)
    res = extract_medications_with_vision(
        file_path=pdf_path,
        api_url="http://localhost:8000",
        model="Qwen2.5-VL",
    )
    assert res.used is True
    sent_blocks = captured["payload"]["messages"][1]["content"]
    assert len([b for b in sent_blocks if b["type"] == "image_url"]) == settings.vision_max_pages

    with pytest.raises(RuntimeError, match="VISION_MAX_PAGES"):
        Settings(ocr_cache_dir=tmp_path / "cache", vision_max_pages=0).validate_runtime()


def test_ambiguous_fuzzy_candidate_chips_ssr_preview_and_resolve():
    original_history = load_history()
    analysis_id = "v05-ambiguous-candidate-chips"
    try:
        ambiguous_med = {
            "name": "Brodn",
            "raw_extracted_name": "Brodn",
            "type": "Tablet",
            "dosage": "250 mg",
            "frequency": "Twice daily",
            "duration": "5 days",
            "match_method": "ambiguous_fuzzy",
            "match_score": 0.94,
            "requires_review": True,
            "lasa_risk": False,
            "candidate_suggestions": [
                {
                    "name": "Broden 250mg Tablet",
                    "stem": "broden",
                    "composition": "Ciprofloxacin (250mg)",
                    "score": 0.94,
                },
                {
                    "name": "Brodin Syrup",
                    "stem": "brodin",
                    "composition": "Bromhexine (8mg/10ml) + Guaifenesin (100mg/10ml)",
                    "score": 0.94,
                },
            ],
            "review_reasons": [
                "Ambiguous medicine name — multiple close candidates found; verify against the original prescription (candidates: Broden 250mg Tablet, Brodin Syrup).",
            ],
            "dosing_flags": [],
        }
        append_history(
            {
                "id": analysis_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "filename": "ambiguous-rx.png",
                "prescription_state": "review_required",
                "processing_stage": "review_ready",
                "review_status": "needs_review",
                "raw_text": "1. Tab Brodn 250 mg BD x 5 days",
                "medications": [ambiguous_med],
                "pipeline": {"human_review_required": True},
            },
            owner_id="local",
        )

        # 1. SSR renders badge, candidate panel, and 1-click buttons with score + composition.
        page_resp = client.get(f"/details/{analysis_id}")
        assert page_resp.status_code == 200
        html = page_resp.text
        assert "Ambiguous match" in html
        assert "Ambiguous match — choose candidate" in html
        assert 'data-candidate-apply="true"' in html
        assert 'data-value="Broden 250mg Tablet"' in html
        assert 'data-value="Brodin Syrup"' in html
        assert "Ciprofloxacin (250mg)" in html
        assert "94%" in html

        # 2. Editing frequency while leaving the ambiguous name keeps ambiguous_fuzzy + candidates.
        csrf = csrf_for(client)
        unresolved_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    {"name": "Brodn", "type": "Tablet", "dosage": "250 mg", "frequency": "1-0-1", "duration": "5 days"},
                ]
            },
        )
        assert unresolved_resp.status_code == 200
        unresolved_med = unresolved_resp.json()["medications"][0]
        assert unresolved_med["match_method"] == "ambiguous_fuzzy"
        assert unresolved_med["requires_review"] is True
        assert [c["stem"] for c in unresolved_med["candidate_suggestions"]] == ["broden", "brodin"]

        # 3. Picking a candidate chip resolves exact match, clears suggestions, and preserves raw_extracted_name.
        resolved_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    {
                        "name": "Broden 250mg Tablet",
                        "type": "Tablet",
                        "dosage": "250 mg",
                        "frequency": "Twice daily",
                        "duration": "5 days",
                    },
                ]
            },
        )
        assert resolved_resp.status_code == 200
        resolved_med = resolved_resp.json()["medications"][0]
        assert resolved_med["match_method"] == "exact"
        assert resolved_med["raw_extracted_name"] == "Brodn"
        assert "Ciprofloxacin" in resolved_med["composition"]
        assert "candidate_suggestions" not in resolved_med

        # 4. Saving persists the resolved selection and drops the ambiguous badge on reload.
        save_resp = client.patch(
            f"/api/analyses/{analysis_id}/review",
            headers={"X-CSRF-Token": csrf},
            json={
                "status": "corrected",
                "medications": [
                    {
                        "name": "Broden 250mg Tablet",
                        "type": "Tablet",
                        "dosage": "250 mg",
                        "frequency": "Twice daily",
                        "duration": "5 days",
                    },
                ],
            },
        )
        assert save_resp.status_code == 200
        saved = get_analysis_record(analysis_id)
        assert saved["medications"][0]["match_method"] == "exact"
        assert saved["medications"][0]["raw_extracted_name"] == "Brodn"
        reloaded = client.get(f"/details/{analysis_id}")
        assert reloaded.status_code == 200
        assert "Ambiguous match — choose candidate" not in reloaded.text or 'data-candidate-panel="0" data-med-number="1" hidden' in reloaded.text
        assert '<div class="ambiguous-badge">Ambiguous match</div>' not in reloaded.text
    finally:
        save_history(original_history)


def test_suppressed_vlm_panel_ssr_preview_restore_and_reject_invalid_append():
    original_history = load_history()
    analysis_id = "v05-suppressed-vlm-restore"
    try:
        base_med = {
            "name": "Azithral",
            "raw_extracted_name": "Azithral",
            "type": "Tablet",
            "dosage": "500 mg",
            "frequency": "Once daily",
            "duration": "3 days",
            "match_method": "exact",
            "match_score": 1.0,
            "requires_review": False,
            "lasa_risk": False,
            "dosing_flags": [],
            "consensus_status": "ocr_only",
            "consensus_diff": {},
            "consensus_sources": ["ocr"],
        }
        withheld_item = {
            "name": "Novacurex",
            "raw_extracted_name": "Novacurex",
            "type": "Tablet",
            "dosage": "50 mg",
            "frequency": "Once daily",
            "duration": "5 days",
            "reason": "Unverified Vision-only hint (not found in lexicon or OCR text).",
        }
        withheld_warning = (
            "Unverified Vision-only hint withheld from medication list: 'Novacurex' "
            "(not found in reference lexicon or OCR text) — verify against the original prescription."
        )
        append_history(
            {
                "id": analysis_id,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "filename": "withheld-vlm-rx.png",
                "prescription_state": "review_required",
                "processing_stage": "review_ready",
                "review_status": "needs_review",
                "raw_text": "1. Tab Azithral 500 mg OD x 3 days",
                "medications": [base_med],
                "pipeline": {
                    "human_review_required": True,
                    "warnings": [withheld_warning],
                    "consensus": {
                        "mode": "dual_consensus",
                        "vision_used": True,
                        "agreed_count": 0,
                        "conflict_count": 0,
                        "ocr_only_count": 1,
                        "vlm_only_count": 0,
                        "suppressed_vlm_ungrounded_count": 1,
                        "suppressed_vlm_ungrounded": [withheld_item],
                        "vision_latency_ms": 140.0,
                    },
                },
            },
            owner_id="local",
        )

        # 1. SSR renders collapsed disclosure in review drawer while excluding withheld item from active table.
        page_resp = client.get(f"/details/{analysis_id}")
        assert page_resp.status_code == 200
        html = page_resp.text
        assert 'id="withheld-vlm-panel"' in html
        assert "Withheld Vision-only reads (1)" in html
        assert "Ungrounded · Not in lexicon" in html
        assert 'data-withheld-vlm-add="true"' in html
        assert "Add to review" in html
        assert "1 medication identified" in html
        table_section = html.split("data-med-table-body", 1)[1].split("</tbody>", 1)[0]
        assert "Azithral" in table_section
        assert "Novacurex" not in table_section

        csrf = csrf_for(client)

        # 2. Invalid/unmarked/out-of-range/duplicate append requests are rejected with 400.
        base_edit = {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "Once daily", "duration": "3 days"}
        for bad_extra in (
            {"name": "ArbitraryMed", "type": "Tablet"},
            {"name": "Novacurex", "restored_vlm_index": 5},
            {"name": "Novacurex", "restored_vlm_index": True},
        ):
            bad_resp = client.post(
                f"/api/analyses/{analysis_id}/preview-review",
                headers={"X-CSRF-Token": csrf},
                json={"medications": [base_edit, bad_extra]},
            )
            assert bad_resp.status_code == 400
        dup_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    base_edit,
                    {"name": "Novacurex", "restored_vlm_index": 0},
                    {"name": "Novacurex", "restored_vlm_index": 0},
                ]
            },
        )
        assert dup_resp.status_code == 400

        # 3. Preview restore evaluates the appended row without mutating persisted state.
        preview_resp = client.post(
            f"/api/analyses/{analysis_id}/preview-review",
            headers={"X-CSRF-Token": csrf},
            json={
                "medications": [
                    base_edit,
                    {
                        "name": "Novacurex",
                        "type": "Tablet",
                        "dosage": "50 mg",
                        "frequency": "Once daily",
                        "duration": "5 days",
                        "restored_vlm_index": 0,
                    },
                ]
            },
        )
        assert preview_resp.status_code == 200
        preview_meds = preview_resp.json()["medications"]
        assert len(preview_meds) == 2
        assert preview_meds[1]["name"] == "Novacurex"
        assert preview_meds[1]["consensus_status"] == "vlm_only"
        assert preview_meds[1]["restored_from_suppressed_vlm"] is True
        assert preview_meds[1]["requires_review"] is True

        unchanged = get_analysis_record(analysis_id)
        assert len(unchanged["medications"]) == 1
        assert unchanged["pipeline"]["consensus"]["suppressed_vlm_ungrounded_count"] == 1

        # 4. Save via PATCH /review persists restored row, clears withheld entry & stale warning, updates counts.
        save_resp = client.patch(
            f"/api/analyses/{analysis_id}/review",
            headers={"X-CSRF-Token": csrf},
            json={
                "status": "corrected",
                "medications": [
                    base_edit,
                    {
                        "name": "Novacurex",
                        "type": "Tablet",
                        "dosage": "50 mg",
                        "frequency": "Once daily",
                        "duration": "5 days",
                        "restored_vlm_index": 0,
                    },
                ],
            },
        )
        assert save_resp.status_code == 200
        save_json = save_resp.json()
        assert save_json["suppressed_vlm_ungrounded_count"] == 0
        assert save_json["suppressed_vlm_ungrounded"] == []
        assert len(save_json["medications"]) == 2

        saved = get_analysis_record(analysis_id)
        assert [m["name"] for m in saved["medications"]] == ["Azithral", "Novacurex"]
        assert saved["pipeline"]["consensus"]["suppressed_vlm_ungrounded_count"] == 0
        assert saved["pipeline"]["consensus"]["suppressed_vlm_ungrounded"] == []
        assert saved["pipeline"]["consensus"]["vlm_only_count"] == 1
        assert not any("Novacurex" in w for w in saved["pipeline"].get("warnings") or [])

        reloaded = client.get(f"/details/{analysis_id}")
        assert reloaded.status_code == 200
        assert 'id="withheld-vlm-panel"' not in reloaded.text
        assert "Novacurex" in reloaded.text
        assert "Restored from withheld Vision read" in reloaded.text
    finally:
        save_history(original_history)
