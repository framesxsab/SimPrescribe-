from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone

from simpliscribe.storage import append_history


def seed_accessibility_fixture() -> dict[str, str]:
    now_iso = datetime.now(timezone.utc).isoformat()
    owner = os.environ["A11Y_EMAIL"].strip().lower()

    medication = {
        "name": "Paracetamol 500",
        "type": "Tablet",
        "dosage": "500 mg",
        "frequency": "Once daily",
        "duration": "3 days",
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
            "medications": [medication],
            "original_medications": [medication],
        },
        "details": {
            "prescription_state": "confirmed",
            "review_status": "confirmed",
            "medications": [medication],
        },
    }
    for state, payload in records.items():
        analysis_id = str(uuid.uuid4())
        analysis_ids[state] = analysis_id
        append_history({
            "id": analysis_id,
            "created_at": now_iso,
            "filename": "Synthetic accessibility " + state + " record.png",
            **payload,
        }, owner_id=owner)

    return {
        "A11Y_PROCESSING_ID": analysis_ids["processing"],
        "A11Y_REVIEW_ID": analysis_ids["review"],
        "A11Y_DETAILS_ID": analysis_ids["details"],
    }


if __name__ == "__main__":
    print(json.dumps(seed_accessibility_fixture()))
