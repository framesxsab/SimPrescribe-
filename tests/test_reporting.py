"""Smoke tests for the PDF report generator."""

from simpliscribe.reporting import build_pdf_report, paragraph, safe_text


def test_build_pdf_report_produces_valid_pdf_with_medication():
    analysis = {
        "id": "report-test",
        "patient_name": "N/A",
        "doctor_name": "N/A",
        "date": "2026-08-12",
        "ocr_confidence": 0.9,
        "provider": "fallback",
        "medications": [
            {
                "name": "Paracetamol",
                "type": "Tablet",
                "dosage": "650 mg",
                "frequency": "once daily",
                "duration": "5 days",
                "insight": "Take as prescribed.",
                "requires_review": False,
                "review_reasons": [],
                "source": "Medicine Database",
                "composition": "",
                "substitutes": [],
                "uses": [],
                "side_effects": [],
            }
        ],
    }
    pdf_bytes = build_pdf_report(analysis, "SimpliScribe")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 500


def test_patient_entered_line_pdf_requires_pharmacist_source_verification():
    import fitz

    pdf_bytes = build_pdf_report({
        "id": "patient-entered-report",
        "patient_name": "Synthetic Patient",
        "medications": [{
            "name": "Paracetamol 500", "type": "Tablet", "dosage": "500 mg",
            "frequency": "once daily", "duration": "3 days", "patient_entered": True,
            "requires_review": True,
        }],
    }, "SimpliScribe")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        text = " ".join(page.get_text() for page in document)
    finally:
        document.close()
    assert "Patient-entered line" in text
    assert "A pharmacist must verify it against the original prescription" in text


def test_build_pdf_report_renders_local_substitutes_and_pipeline_metadata():
    import re
    import fitz

    analysis = {
        "id": "report-local-subs",
        "patient_name": "N/A",
        "doctor_name": "N/A",
        "date": "N/A",
        "pipeline": {"requested_provider": "endpoint", "used_provider": "fallback", "degraded": True, "error_code": "PROVIDER_FAILED"},
        "medications": [
            {
                "name": "Imaginarin",
                "type": "Tablet",
                "dosage": "25 mg",
                "frequency": "twice daily",
                "duration": "7 days",
                "requires_review": True,
                "substitutes": ["GenericAlt 25"],
            }
        ],
    }
    pdf_bytes = build_pdf_report(analysis, "SimpliScribe")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        text = " ".join(page.get_text() for page in document)
    finally:
        document.close()
    normalized = re.sub(r"\s+", " ", text).upper()
    assert "GENERICALT 25" in normalized
    assert "USED PROVIDER" in normalized
    assert "FALLBACK" in normalized
    assert "PROVIDER_FAILED" in normalized


def test_paragraph_escapes_html():
    from io import BytesIO

    import fitz
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate

    style = getSampleStyleSheet()["BodyText"]
    buffer = BytesIO()
    SimpleDocTemplate(buffer).build([paragraph("A <script>alert(1)</script> & B", style)])
    document = fitz.open(stream=buffer.getvalue(), filetype="pdf")
    try:
        text = "".join(page.get_text() for page in document)
    finally:
        document.close()
    assert "alert(1)" in text
    assert "<script>" in text


def test_safe_text_falls_back():
    assert safe_text("") == "Not available"
    assert safe_text("x") == "x"
    assert safe_text(None) == "Not available"


def test_display_timestamp_compacts_iso_values():
    from simpliscribe.reporting import display_timestamp

    assert display_timestamp("2026-09-16T04:43:31.456537+00:00") == "16 Sep 2026, 04:43 UTC"


def test_empty_report_explains_missing_structured_medicines():
    import fitz

    pdf_bytes = build_pdf_report({"id": "empty-report", "created_at": "2026-09-16T04:43:31+00:00", "raw_text": "OCR captured text", "medications": []}, "SimpliScribe")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        text = " ".join(page.get_text() for page in document)
        assert "NO MEDICATIONS" in text and "STRUCTURED" in text
        assert "Review the original prescription" in text
        assert document.page_count >= 2
    finally:
        document.close()


def test_multi_medication_cards_do_not_split_detail_rows():
    import fitz

    medications = []
    for name in ("Paracetamol", "Amoxycillin", "Cetirizine"):
        medications.append({
            "name": name, "type": "Tablet", "category": "General", "dosage": "500 mg",
            "frequency": "once daily", "duration": "3 days", "insight": "Use as prescribed.",
            "requires_review": True, "review_reasons": ["Confirm against original."],
            "composition": f"{name} composition", "source": "OCR only", "uses": ["General"],
        })
    pdf_bytes = build_pdf_report({"id": "multi-layout", "created_at": "2026-09-16T04:43:31+00:00", "raw_text": "line 1\nline 2", "medications": medications}, "SimpliScribe")
    document = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        assert document.page_count == 3
        assert all("Medication summary" not in page.get_text() for page in document[1:])
        assert "Report trace" in document[-1].get_text()
        assert "Page 1 of 3" in document[0].get_text()
        assert "Page 3 of 3" in document[-1].get_text()
    finally:
        document.close()


def test_safe_text_preserves_zero_and_sanitizes_unicode():
    assert safe_text(0) == "0"
    assert safe_text(0.0) == "0.0"
    assert safe_text("₹20 ✓ → ½ —") == "Rs. 20 [ok] -> ½ —"


def test_review_pdf_geometry_sanitization_and_trace_details():
    import fitz
    from reportlab.lib.units import mm

    analysis = {
        "id": "geometry-trace-test",
        "filename": "rx_check.png",
        "created_at": "2026-09-16T04:43:31+00:00",
        "prescription_state": "confirmed",
        "review_status": "confirmed",
        "reviewed_at": "2026-09-16T05:00:00+00:00",
        "reviewed_by": "clinician-1",
        "ocr_confidence": 0.91,
        "raw_text": "Pan 40 mg ₹20 ✓ → take before food",
        "pipeline": {
            "requested_provider": "fallback",
            "used_provider": "fallback",
            "consensus": {
                "mode": "dual_consensus",
                "vision_used": True,
                "agreed_count": 1,
                "conflict_count": 0,
                "ocr_only_count": 0,
                "vlm_only_count": 0,
                "suppressed_vlm_ungrounded_count": 1,
                "suppressed_vlm_ungrounded": [{"name": "GhostMed"}],
            },
        },
        "medications": [
            {
                "name": "Pan",
                "type": "Tablet",
                "dosage": "40 mg",
                "frequency": "twice daily",
                "duration": "5 days",
                "pack_size": "strip of 10 ₹20 ✓ → ok",
                "requires_review": True,
                "review_reasons": ["Verify price ₹20 ✓."],
                "dosing_flags": ["Check fractional dosing."],
                "sig": {
                    "morning": 1,
                    "afternoon": 0,
                    "evening": 0,
                    "night": 1,
                    "meal_relation": "before_food",
                    "timing_label": "Before food",
                    "total_units": 10.0,
                    "human_schedule": "1 morning, 1 night before food for 5 days (10 units).",
                },
            }
        ],
    }
    pdf_bytes = build_pdf_report(analysis, "SimpliScribe")
    with fitz.open(stream=pdf_bytes, filetype="pdf") as document:
        full_text = "\n".join(page.get_text() for page in document)
        assert "Duration & Total Units" in full_text
        assert "&amp;" not in full_text
        assert "Rs. 20" in full_text
        assert "[ok]" in full_text
        assert "->" in full_text
        assert "91%" in full_text
        assert "10 units" in full_text
        assert "10.0 units" not in full_text
        assert "clinician-1" in full_text
        assert "GhostMed" in full_text
        assert "1 withheld" in full_text
        assert "Page 1 of 2" in document[0].get_text()
        assert "Page 2 of 2" in document[1].get_text()

        # Verify zero overhang past exact 182mm content bounds (14mm .. 196mm)
        expected_left = 14 * mm
        expected_right = 196 * mm
        for page in document:
            for drawing in page.get_drawings():
                rect = drawing.get("rect")
                if rect is None or rect.width < 1:
                    continue
                assert rect.x0 >= expected_left - 2.0, f"Left overhang: {rect.x0} < {expected_left}"
                assert rect.x1 <= expected_right + 2.0, f"Right overhang: {rect.x1} > {expected_right}"
