from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timedelta, timezone
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

from simpliscribe.config import settings
from simpliscribe.storage import append_history, save_prescription_file


def _render_a11y_scan_png() -> bytes:
    img = Image.new("RGB", (900, 520), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=24)
    draw.text((60, 40), "SYNTHETIC A11Y CLINIC | RX", fill=(15, 23, 42), font=font)
    draw.text((60, 120), "1. Tab Paracetamol 500 mg OD x 3 days", fill=(15, 23, 42), font=font)
    draw.text((60, 210), "2. Tab Lasix 40 mg OD x 7 days", fill=(15, 23, 42), font=font)
    draw.text((60, 300), "3. Tab Brodn 250 mg BD x 5 days", fill=(15, 23, 42), font=font)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def seed_accessibility_fixture() -> dict[str, str]:
    now = datetime.now(timezone.utc)
    now_iso = now.isoformat()
    owner = os.environ["A11Y_EMAIL"].strip().lower()
    settings.prescription_storage_dir.mkdir(parents=True, exist_ok=True)
    scan_bytes = _render_a11y_scan_png()
    scan_sha256 = hashlib.sha256(scan_bytes).hexdigest()

    ocr_lines = [
        {
            "line_index": 0,
            "text": "SYNTHETIC A11Y CLINIC | RX",
            "confidence": 0.98,
            "bbox": [0.0667, 0.0769, 0.5556, 0.1442],
            "polygon": [[0.0667, 0.0769], [0.5556, 0.0769], [0.5556, 0.1442], [0.0667, 0.1442]],
            "page_index": 0,
        },
        {
            "line_index": 1,
            "text": "1. Tab Paracetamol 500 mg OD x 3 days",
            "confidence": 0.96,
            "bbox": [0.0667, 0.2308, 0.7111, 0.3077],
            "polygon": [[0.0667, 0.2308], [0.7111, 0.2308], [0.7111, 0.3077], [0.0667, 0.3077]],
            "page_index": 0,
        },
        {
            "line_index": 2,
            "text": "2. Tab Lasix 40 mg OD x 7 days",
            "confidence": 0.94,
            "bbox": [0.0667, 0.4038, 0.5889, 0.4808],
            "polygon": [[0.0667, 0.4038], [0.5889, 0.4038], [0.5889, 0.4808], [0.0667, 0.4808]],
            "page_index": 0,
        },
        {
            "line_index": 3,
            "text": "3. Tab Brodn 250 mg BD x 5 days",
            "confidence": 0.76,
            "bbox": [0.0667, 0.5769, 0.6222, 0.6538],
            "polygon": [[0.0667, 0.5769], [0.6222, 0.5769], [0.6222, 0.6538], [0.0667, 0.6538]],
            "page_index": 0,
        },
    ]

    medication = {
        "name": "Paracetamol 500",
        "type": "Tablet",
        "dosage": "500 mg",
        "frequency": "Once daily",
        "duration": "3 days",
        "match_method": "exact",
        "requires_review": False,
        "lasa_risk": False,
        "dosing_flags": [],
        "source_line_indices": [1],
        "source_bboxes": [ocr_lines[1]["bbox"]],
        "ocr_line_confidence": 0.96,
        "consensus_status": "agreed",
        "consensus_diff": {},
        "consensus_sources": ["ocr", "vlm"],
    }
    lasa_medication = {
        "name": "Lasix",
        "type": "Tablet",
        "dosage": "40 mg",
        "frequency": "Once daily",
        "duration": "7 days",
        "match_method": "exact",
        "requires_review": True,
        "lasa_risk": True,
        "lasa_neighbors": [{"name": "Losar 50 Tablet", "composition": "Losartan (50mg)", "similarity": 0.85}],
        "review_reasons": [
            "Look-alike/sound-alike (LASA) risk: verify against Losar 50 Tablet.",
            "OCR and Vision models disagreed on dosage — verify against the original prescription.",
        ],
        "dosing_flags": [],
        "source_line_indices": [2],
        "source_bboxes": [ocr_lines[2]["bbox"]],
        "ocr_line_confidence": 0.94,
        "consensus_status": "conflict",
        "consensus_diff": {"dosage": {"ocr": "40 mg", "vlm": "20 mg"}},
        "consensus_sources": ["ocr", "vlm"],
    }
    ambiguous_medication = {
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
        "source_line_indices": [3],
        "source_bboxes": [ocr_lines[3]["bbox"]],
        "ocr_line_confidence": 0.76,
        "consensus_status": "ocr_only",
        "consensus_diff": {},
        "consensus_sources": ["ocr"],
    }
    analysis_ids: dict[str, str] = {}
    records = {
        "processing": {
            "prescription_state": "processing",
            "processing_stage": "ocr",
            "processing_started_at": now_iso,
            "medications": [],
        },
        "review": {
            "prescription_state": "review_required",
            "processing_stage": "review_ready",
            "raw_text": "\n".join(line["text"] for line in ocr_lines),
            "ocr_lines": ocr_lines,
            "image_width": 900,
            "image_height": 520,
            "medications": [medication, lasa_medication, ambiguous_medication],
            "original_medications": [medication, lasa_medication, ambiguous_medication],
            "pipeline": {
                "requested_provider": "fallback",
                "used_provider": "fallback",
                "human_review_required": True,
                "consensus": {
                    "mode": "dual_consensus",
                    "vision_used": True,
                    "agreed_count": 1,
                    "conflict_count": 1,
                    "ocr_only_count": 1,
                    "vlm_only_count": 0,
                    "suppressed_vlm_ungrounded_count": 1,
                    "suppressed_vlm_ungrounded": [
                        {
                            "name": "Novacurex",
                            "raw_extracted_name": "Novacurex",
                            "type": "Tablet",
                            "dosage": "50 mg",
                            "frequency": "Once daily",
                            "duration": "5 days",
                            "reason": "Unverified Vision-only hint (not found in lexicon or OCR text).",
                        }
                    ],
                    "vision_latency_ms": 120.0,
                },
            },
        },
        "details": {
            "prescription_state": "confirmed",
            "review_status": "confirmed",
            "raw_text": "\n".join(line["text"] for line in ocr_lines[:2]),
            "ocr_lines": ocr_lines[:2],
            "image_width": 900,
            "image_height": 520,
            "medications": [medication],
        },
    }
    for state, payload in records.items():
        analysis_id = str(uuid.uuid4())
        analysis_ids[state] = analysis_id
        filename = "Synthetic accessibility " + state + " record.png"
        append_history({
            "id": analysis_id,
            "created_at": now_iso,
            "filename": filename,
            **payload,
        }, owner_id=owner)
        if state in {"review", "details"}:
            storage_name = f"{uuid.uuid4().hex}.png"
            (settings.prescription_storage_dir / storage_name).write_bytes(scan_bytes)
            save_prescription_file({
                "id": str(uuid.uuid4()),
                "analysis_id": analysis_id,
                "owner_id": owner,
                "storage_name": storage_name,
                "original_name": filename,
                "content_type": "image/png",
                "sha256": scan_sha256,
                "created_at": now,
                "expires_at": now + timedelta(days=7),
            })

    return {
        "A11Y_PROCESSING_ID": analysis_ids["processing"],
        "A11Y_REVIEW_ID": analysis_ids["review"],
        "A11Y_DETAILS_ID": analysis_ids["details"],
    }


if __name__ == "__main__":
    print(json.dumps(seed_accessibility_fixture()))
