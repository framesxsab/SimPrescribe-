from __future__ import annotations

from typing import Any, Mapping
from pydantic import BaseModel, ConfigDict, Field

HEADER_FIELDS = ("patient_name", "doctor_name", "date")
PIPELINE_CORE_FIELDS = (
    "requested_provider",
    "used_provider",
    "warnings",
    "human_review_required",
)


class CompiledSig(BaseModel):
    model_config = ConfigDict(extra="allow")

    morning: float | int = 0
    afternoon: float | int = 0
    evening: float | int = 0
    night: float | int = 0
    meal_relation: str = "any"
    timing_label: str = ""
    duration_days: int | None = None
    daily_units: float | int | None = None
    total_units: float | int | None = None
    is_sos: bool = False
    is_stat: bool = False
    is_bedtime: bool = False
    is_alternate_days: bool = False
    human_schedule: str = ""


class MedicationItem(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "Unknown medication"
    type: str = "Medication"
    dosage: str = "N/A"
    frequency: str = "Refer to prescription"
    duration: str = "N/A"
    category: str = "General"
    insight: str = ""
    requires_review: bool = False
    review_reasons: list[str] = Field(default_factory=list)
    sig: CompiledSig | None = None
    dosing_flags: list[str] = Field(default_factory=list)
    source_line_indices: list[int] = Field(default_factory=list)
    source_bboxes: list[list[float]] = Field(default_factory=list)
    ocr_line_confidence: float | None = None
    consensus_status: str = "single_engine"
    consensus_diff: dict[str, dict[str, str]] = Field(default_factory=dict)
    consensus_sources: list[str] = Field(default_factory=lambda: ["ocr"])


class LiveResponse(BaseModel):
    status: str = Field(default="alive", description="Service liveness state.")


class HealthResponse(BaseModel):
    status: str = Field(description="Service readiness state ('ready' or 'degraded').")
    datasets_ready: bool = Field(description="Whether local medicine reference datasets are loaded.")
    database_ready: bool = Field(description="Whether primary database ping succeeded.")
    lexicon_index_ready: bool = Field(description="Whether the required fingerprinted medicine index is current.")
    configured_provider: str = Field(description="Inference provider setting (fallback/endpoint).")
    provider_ready: bool = Field(description="Whether the configured inference credentials/model are ready.")
    clinical_use: str = Field(default="human_review_required", description="Clinical safety statement.")
    authentication_required: bool = Field(description="Whether session auth is enforced.")
    ocr_state: str = Field(default="not_started", description="OCR engine lifecycle state.")
    ocr_ready: bool = Field(default=False, description="Whether the OCR engine is ready for inference.")
    ocr_error_code: str | None = Field(default=None, description="Safe OCR readiness error code, if failed.")


class ReviewRequest(BaseModel):
    status: str = Field(description="Review decision ('confirmed', 'corrected', 'rejected').")
    medications: list[dict[str, Any]] | None = Field(default=None, description="Optional medication field corrections.")


class ReviewResponse(BaseModel):
    analysis_id: str = Field(description="Analysis UUID.")
    review_status: str = Field(description="Updated review status.")
    reviewed_at: str = Field(description="ISO timestamp of review.")
    review_version: int = Field(description="Incremental review revision number.")


def empty_extraction_result() -> dict[str, Any]:
    return {
        "patient_name": "N/A",
        "doctor_name": "N/A",
        "date": "N/A",
        "medications": [],
    }


def coerce_header_value(value: Any) -> str:
    text = str(value or "").strip()
    if not text or text.lower() in {"na", "n/a", "none", "unknown"}:
        return "N/A"
    return text


def coerce_extraction_result(result: Mapping[str, Any] | None) -> dict[str, Any]:
    payload = empty_extraction_result()
    if not isinstance(result, Mapping):
        return payload
    for field in HEADER_FIELDS:
        payload[field] = coerce_header_value(result.get(field))
    medications = result.get("medications")
    payload["medications"] = medications if isinstance(medications, list) else []
    if isinstance(result.get("pipeline"), dict):
        payload["pipeline"] = dict(result["pipeline"])
    return payload


def build_pipeline_metadata(
    *,
    requested_provider: str,
    used_provider: str,
    warnings: list[str] | None = None,
    degraded: bool = False,
    error_code: str | None = None,
    duplicate_salts: list[str] | None = None,
    duplicate_salt_warnings: list[dict[str, Any]] | None = None,
    image_quality: dict[str, Any] | None = None,
    consensus: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pipeline: dict[str, Any] = {
        "requested_provider": requested_provider,
        "used_provider": used_provider,
        "warnings": list(warnings or []),
        "human_review_required": True,
    }
    if degraded:
        pipeline["degraded"] = True
    if error_code:
        pipeline["error_code"] = error_code
    if duplicate_salts:
        pipeline["duplicate_salts"] = list(duplicate_salts)
    if duplicate_salt_warnings:
        pipeline["duplicate_salt_warnings"] = list(duplicate_salt_warnings)
    if image_quality is not None:
        pipeline["image_quality"] = dict(image_quality)
    if consensus is not None:
        pipeline["consensus"] = dict(consensus)
    return pipeline


def analysis_output_contract(record: Mapping[str, Any]) -> dict[str, Any]:
    payload = dict(record)
    payload.setdefault("id", "")
    payload.setdefault("filename", "upload")
    payload.setdefault("created_at", "")
    payload.setdefault("raw_text", "")
    payload["patient_name"] = coerce_header_value(payload.get("patient_name"))
    payload["doctor_name"] = coerce_header_value(payload.get("doctor_name"))
    payload["date"] = coerce_header_value(payload.get("date"))
    medications = payload.get("medications")
    payload["medications"] = medications if isinstance(medications, list) else []
    pipeline = payload.get("pipeline")
    payload["pipeline"] = dict(pipeline) if isinstance(pipeline, dict) else {}
    payload["pipeline"]["human_review_required"] = True
    payload.setdefault("review_status", "needs_review")
    try:
        page_count = max(1, int(payload.get("page_count") or 1))
    except (TypeError, ValueError):
        page_count = 1
    ocr_lines = payload.get("ocr_lines")
    if isinstance(ocr_lines, list):
        for line in ocr_lines:
            if isinstance(line, Mapping):
                try:
                    page_count = max(page_count, int(line.get("page_index") or 0) + 1)
                except (TypeError, ValueError):
                    continue
    payload["page_count"] = page_count
    return payload
