import asyncio
import hashlib
import inspect
import json
import logging
import re
import shutil
import time
import uuid
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import quote

import fitz
from fastapi import HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response

from .config import settings
from .consensus import normalize_consensus_mode, run_consensus_pipeline
from .inference import (
    hydrate_medication_references,
    reevaluate_medications,
    structure_medications,
)
from .ocr import PDF_RENDER_SCALE, extract_ocr_result, get_ocr_state, ocr_analysis_id, validate_document
from .reporting import (
    _collect_duplicate_warnings,
    _format_lasa_message,
    _format_number,
    _format_slot_value,
    _format_timing_and_duration,
    build_pdf_report,
    display_timestamp,
    safe_list,
    safe_text,
)
from .schemas import analysis_output_contract
from .security import current_user, owner_id, public_user_context, require_user, verify_csrf
from .storage import (
    append_audit_event,
    get_analysis_record,
    get_prescription_file,
    load_history,
    save_prescription_file,
    try_append_history,
    update_analysis_record,
)


logger = logging.getLogger(__name__)


@contextmanager
def timed_stage(analysis_id: str, stage: str, provider: str = "local"):
    started = time.monotonic()
    try:
        yield
    except Exception:
        logger.warning("analysis_id=%s stage=%s duration_ms=%d provider=%s status=error error_code=STAGE_FAILED", analysis_id, stage, round((time.monotonic() - started) * 1000), provider)
        raise
    else:
        logger.info("analysis_id=%s stage=%s duration_ms=%d provider=%s status=ok", analysis_id, stage, round((time.monotonic() - started) * 1000), provider)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def sanitize_filename(filename: str) -> str:
    basename = Path(filename or "upload").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", basename)
    return cleaned or "upload"


def safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.exists():
            path.unlink(missing_ok=True)
    except OSError:
        time.sleep(0.05)
        try:
            if path.exists():
                path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not immediately delete temporary processing file")


async def save_upload(file: UploadFile) -> Path:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a name.")

    safe_name = sanitize_filename(file.filename)
    extension = Path(safe_name).suffix.lower()
    allowed_extensions = {".png", ".jpg", ".jpeg", ".pdf", ".webp"}
    if extension not in allowed_extensions:
        raise HTTPException(status_code=400, detail="Unsupported file type.")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > settings.max_upload_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded file exceeds the {settings.max_upload_mb} MB limit.")

    stored_name = f"{uuid.uuid4()}_{safe_name}"
    file_path = settings.uploads_dir / stored_name
    try:
        file_path.write_bytes(contents)
        validate_document(file_path)
    except ValueError as exc:
        safe_unlink(file_path)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        safe_unlink(file_path)
        raise
    return file_path


async def render_dashboard(request: Request, templates) -> HTMLResponse:
    owner = owner_id(request)
    return templates.TemplateResponse(
        request,
        "dashboard.html",
        {
            "recent_analyses": load_history(owner)[:5],
            "max_upload_mb": settings.max_upload_mb,
            "app_name": settings.app_name,
            **public_user_context(request),
        },
    )


async def render_history(request: Request, templates) -> HTMLResponse:
    owner = owner_id(request)
    return templates.TemplateResponse(
        request,
        "history.html",
        {
            "analyses": load_history(owner),
            "app_name": settings.app_name,
            **public_user_context(request),
        },
    )


async def render_details(request: Request, analysis_id: str, templates) -> HTMLResponse:
    owner = owner_id(request)
    analysis = get_analysis_record(analysis_id, owner)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if analysis.get("prescription_state") in {"uploaded", "processing"}:
        started = analysis.get("processing_started_at") or analysis.get("created_at")
        try:
            stale = bool(started and datetime.now(timezone.utc) - datetime.fromisoformat(started) > timedelta(minutes=5))
        except ValueError:
            stale = False
        if stale:
            previous = deepcopy(analysis)
            analysis["prescription_state"] = "processing_failed"
            analysis["error_code"] = "PROCESSING_INTERRUPTED"
            if not update_analysis_record(analysis_id, owner, analysis, expected_record=previous):
                analysis = get_analysis_record(analysis_id, owner) or analysis
    if analysis.get("prescription_state") in {"uploaded", "processing", "processing_failed"}:
        with timed_stage(analysis_id, "template_render"):
            return templates.TemplateResponse(request, "processing.html", {
                "analysis": analysis, "app_name": settings.app_name, **public_user_context(request),
            })
    user = current_user(request)
    can_edit = (user is not None) or (not settings.authentication_enabled)
    if analysis.get("prescription_state") != "review_required":
        analysis["medications"] = await asyncio.to_thread(
            hydrate_medication_references, analysis.get("medications") or []
        )
    has_source_image = _has_accessible_source_image(analysis_id, owner)
    page_count = _resolve_source_page_count(analysis, analysis_id, owner)
    ocr_lines = analysis.get("ocr_lines") or []
    has_provenance_canvas = bool(has_source_image and ocr_lines)
    provenance_json = ""
    if has_provenance_canvas:
        provenance_payload = {
            "analysisId": analysis_id,
            "pageCount": page_count,
            "imageWidth": analysis.get("image_width"),
            "imageHeight": analysis.get("image_height"),
            "ocrLines": ocr_lines,
            "medications": [
                {
                    "index": idx,
                    "name": med.get("name") or "Unknown medication",
                    "type": med.get("type") or "Medication",
                    "match_method": med.get("match_method") or "",
                    "requires_review": bool(med.get("requires_review", False)),
                    "lasa_risk": bool(med.get("lasa_risk", False)),
                    "dosing_flags": list(med.get("dosing_flags") or []),
                    "consensus_status": str(med.get("consensus_status") or "single_engine"),
                    "consensus_diff": dict(med.get("consensus_diff") or {}),
                    "source_line_indices": list(med.get("source_line_indices") or []),
                    "source_bboxes": list(med.get("source_bboxes") or []),
                    "ocr_line_confidence": med.get("ocr_line_confidence"),
                }
                for idx, med in enumerate(analysis.get("medications") or [])
            ],
        }
        provenance_json = json.dumps(provenance_payload).replace("<", "\\u003c")
    breadcrumbs = [
        {"href": "/", "label": "Dashboard"},
        {"href": "/history", "label": "Prescriptions"},
        {"href": "", "label": analysis.get("filename", "Analysis")},
    ]
    with timed_stage(analysis_id, "template_render"):
        return templates.TemplateResponse(
            request,
            "details.html",
            {
                "analysis": analysis,
                "app_name": settings.app_name,
                "can_edit": can_edit,
                "has_source_image": has_source_image,
                "has_provenance_canvas": has_provenance_canvas,
                "page_count": page_count,
                "provenance_json": provenance_json,
                "breadcrumbs": breadcrumbs,
                **public_user_context(request),
            },
        )


async def history_payload(request: Request) -> dict[str, Any]:
    return {"analyses": load_history(owner_id(request))}


def _is_patient_schedule_confirmed(analysis: Mapping[str, Any]) -> bool:
    return (
        analysis.get("prescription_state") == "confirmed"
        and analysis.get("review_status") in {"confirmed", "corrected"}
    )


def _build_patient_print_context(analysis: dict[str, Any], analysis_id: str) -> dict[str, Any]:
    medications = analysis.get("medications") if isinstance(analysis.get("medications"), list) else []
    pipeline = analysis.get("pipeline") if isinstance(analysis.get("pipeline"), dict) else {}
    duplicate_warnings_raw = _collect_duplicate_warnings(analysis, pipeline)
    duplicate_warnings: list[dict[str, Any]] = []
    for dup in duplicate_warnings_raw:
        meds_text = ", ".join(
            f"{safe_text(item.get('name'), 'Unknown')} ({safe_text(item.get('strength'), 'N/A')})"
            for item in (dup.get("medications") or [])
            if isinstance(item, dict)
        )
        cum = dup.get("cumulative_strength_mg")
        duplicate_warnings.append(
            {
                "salt": safe_text(dup.get("display_salt"), "Shared ingredient"),
                "medications_text": meds_text,
                "cumulative_mg": _format_number(cum) if cum is not None else "",
            }
        )

    safety_notes: list[str] = []
    schedule_rows: list[dict[str, Any]] = []
    for med in medications:
        if not isinstance(med, dict):
            continue
        med_name = safe_text(med.get("name"), "Unknown medication")
        dose = safe_text(med.get("dosage"), "")
        med_type = safe_text(med.get("type"), "")
        meta_bits = [b for b in (dose if dose != "N/A" else "", med_type) if b]
        sig = med.get("sig") if isinstance(med.get("sig"), dict) else None
        slots: list[dict[str, Any]] = []
        for slot_key in ("morning", "afternoon", "evening", "night"):
            val = sig.get(slot_key) if sig else None
            active = isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0
            slots.append({"label": _format_slot_value(val) if active else "—", "active": active})
        timing_text, duration_text = _format_timing_and_duration(med, sig)
        human_schedule = safe_text(sig.get("human_schedule"), "") if sig else ""
        if not human_schedule:
            freq = safe_text(med.get("frequency"), "")
            dur = safe_text(med.get("duration"), "")
            parts = [p for p in (freq, f"for {dur}" if dur and dur != "N/A" else "") if p]
            human_schedule = " ".join(parts)
        patient_entered = bool(med.get("patient_entered"))
        schedule_rows.append(
            {
                "name": med_name,
                "meta": " • ".join(meta_bits),
                "human_schedule": human_schedule,
                "patient_entered": patient_entered,
                "slots": slots,
                "timing": timing_text,
                "duration": duration_text,
            }
        )
        if patient_entered:
            safety_notes.append(
                f"{med_name}: Patient-entered line. A pharmacist must verify it against the original prescription."
            )
        if med.get("lasa_risk"):
            safety_notes.append(f"{med_name}: {_format_lasa_message(med)}")
        for flag in safe_list(med.get("dosing_flags")):
            safety_notes.append(f"{med_name}: Dosing check: {flag}")

    return {
        "analysis_id": analysis_id,
        "patient_name": safe_text(analysis.get("patient_name")),
        "doctor_name": safe_text(analysis.get("doctor_name")),
        "prescription_date": safe_text(analysis.get("date")),
        "confirmed_at": display_timestamp(analysis.get("reviewed_at") or analysis.get("created_at")),
        "duplicate_warnings": duplicate_warnings,
        "safety_notes": safety_notes,
        "schedule_rows": schedule_rows,
    }


async def render_patient_print(request: Request, analysis_id: str, templates, mode: str = "patient") -> HTMLResponse:
    owner = owner_id(request)
    analysis = get_analysis_record(analysis_id, owner)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    normalized_mode = (mode or "patient").strip().lower()
    if normalized_mode not in {"patient"}:
        raise HTTPException(status_code=400, detail="Invalid print mode. Use 'patient'.")
    if not _is_patient_schedule_confirmed(analysis):
        return templates.TemplateResponse(
            request,
            "print_patient.html",
            {
                "app_name": settings.app_name,
                "analysis_id": analysis_id,
                "confirmation_required": True,
                "confirmation_message": "Confirm the human review before viewing or printing a patient-ready medication schedule.",
                **public_user_context(request),
            },
            status_code=409,
        )
    patient_context = _build_patient_print_context(analysis, analysis_id)
    return templates.TemplateResponse(
        request,
        "print_patient.html",
        {
            "app_name": settings.app_name,
            "confirmation_required": False,
            **patient_context,
            **public_user_context(request),
        },
    )


async def download_report(
    request: Request,
    analysis_id: str,
    mode: str = "review",
    inline: bool = False,
) -> Response:
    normalized_mode = (mode or "review").strip().lower()
    if normalized_mode not in {"review", "patient"}:
        raise HTTPException(status_code=400, detail="Invalid report mode. Use 'review' or 'patient'.")
    owner = owner_id(request)
    analysis = get_analysis_record(analysis_id, owner)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    if analysis.get("prescription_state") in {"uploaded", "processing", "processing_failed"}:
        return JSONResponse(status_code=503, content={"error_code": "REPORT_UNAVAILABLE", "analysis_id": analysis_id, "error": "The prescription is not ready for a report."})
    if normalized_mode == "patient" and not _is_patient_schedule_confirmed(analysis):
        return JSONResponse(
            status_code=409,
            content={
                "detail": "Confirm the human review before exporting a patient-ready medication schedule.",
                "error_code": "CONFIRMATION_REQUIRED",
            },
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    try:
        if normalized_mode == "review":
            analysis["medications"] = await asyncio.to_thread(
                hydrate_medication_references, analysis.get("medications") or []
            )
        with timed_stage(analysis_id, "report_generation"):
            pdf_bytes = await asyncio.to_thread(
                build_pdf_report, analysis, settings.app_name, mode=normalized_mode
            )
    except Exception:
        logger.warning("analysis_id=%s stage=report_generation status=error error_code=REPORT_UNAVAILABLE", analysis_id)
        return JSONResponse(
            status_code=503,
            content={
                "error": "The PDF report is temporarily unavailable. Review the on-screen analysis against the original prescription.",
                "error_code": "REPORT_UNAVAILABLE",
                "analysis_id": analysis_id,
            },
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )
    try:
        append_audit_event(
            str(uuid.uuid4()),
            owner,
            "patient_schedule_downloaded" if normalized_mode == "patient" else "report_downloaded",
            analysis_id,
        )
    except Exception:
        logger.warning("analysis_id=%s stage=report_audit status=error error_code=AUDIT_FAILED", analysis_id)
    safe_name = sanitize_filename(str(analysis.get("filename") or "analysis"))
    suffix = "_medication_schedule.pdf" if normalized_mode == "patient" else "_report.pdf"
    download_name = f"{Path(safe_name).stem}{suffix}"
    encoded_name = quote(download_name)
    disposition = "inline" if inline else "attachment"
    headers = {
        "Content-Disposition": f"{disposition}; filename=\"{download_name}\"; filename*=UTF-8''{encoded_name}",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    return Response(content=pdf_bytes, media_type="application/pdf", headers=headers)


async def start_analysis(request: Request, file: UploadFile, consent: bool, csrf: str | None) -> JSONResponse:
    require_user(request)
    owner = owner_id(request)
    verify_csrf(request, request.headers.get("X-CSRF-Token") or csrf)
    if not consent:
        raise HTTPException(status_code=400, detail="Explicit processing consent is required.")
    analysis_id = str(uuid.uuid4())
    try:
        with timed_stage(analysis_id, "upload_validation"):
            stored_file = await save_upload(file)
    except OSError:
        return JSONResponse(status_code=503, content={"error_code": "STORAGE_FAILED", "error": "Upload storage is unavailable. Please retry."})
    record = analysis_output_contract({
        "id": analysis_id,
        "filename": stored_file.name.split("_", 1)[1] if "_" in stored_file.name else stored_file.name,
        "created_at": utc_now_iso(),
        "prescription_state": "uploaded",
        "processing_stage": "upload_saved",
    })
    try:
        with timed_stage(analysis_id, "initial_database_write"):
            if not try_append_history(record, owner_id=owner):
                return JSONResponse(status_code=503, content={"error_code": "STORAGE_FAILED", "error": "Prescription could not be saved. Please retry."})
        settings.prescription_storage_dir.mkdir(parents=True, exist_ok=True)
        storage_name = f"{uuid.uuid4().hex}{stored_file.suffix.lower()}"
        protected_path = settings.prescription_storage_dir / storage_name
        with timed_stage(analysis_id, "private_source_storage"):
            try:
                shutil.copy2(stored_file, protected_path)
                save_prescription_file({
                    "id": str(uuid.uuid4()), "analysis_id": analysis_id, "owner_id": owner,
                    "storage_name": storage_name, "original_name": record["filename"],
                    "content_type": file.content_type or "application/octet-stream",
                    "sha256": hashlib.sha256(protected_path.read_bytes()).hexdigest(),
                    "created_at": datetime.now(timezone.utc),
                    "expires_at": datetime.now(timezone.utc) + timedelta(days=settings.retention_days),
                })
            except Exception:
                safe_unlink(protected_path)
                raise
        return JSONResponse(status_code=201, content={"analysis_id": analysis_id, "prescription_state": "uploaded"})
    except Exception:
        logger.warning("analysis_id=%s stage=private_source_storage status=error error_code=STORAGE_FAILED", analysis_id)
        record["prescription_state"] = "processing_failed"
        record["error_code"] = "STORAGE_FAILED"
        try:
            update_analysis_record(analysis_id, owner, record)
        except Exception:
            pass
        return JSONResponse(status_code=503, content={"error_code": "STORAGE_FAILED", "error": "Prescription source could not be stored."})
    finally:
        safe_unlink(stored_file)


async def retry_processing(request: Request, analysis_id: str, *, allow_uploaded: bool = False) -> JSONResponse:
    owner = owner_id(request)
    verify_csrf(request, request.headers.get("X-CSRF-Token"))
    record = get_analysis_record(analysis_id, owner)
    if record is None:
        raise HTTPException(status_code=404, detail="Prescription analysis not found.")
    allowed = {"uploaded"} if allow_uploaded else {"processing_failed"}
    if record.get("prescription_state") not in allowed:
        raise HTTPException(status_code=409, detail="Prescription processing has already started or is not ready for retry.")
    original = deepcopy(record)
    record["prescription_state"] = "processing"
    record["processing_stage"] = "structuring" if record.get("raw_text") else ("ocr_initializing" if not get_ocr_state()["ready"] else "ocr")
    record["processing_started_at"] = utc_now_iso()
    if not update_analysis_record(analysis_id, owner, record, expected_record=original):
        raise HTTPException(status_code=409, detail="Prescription changed. Reload and try again.")
    try:
        consensus_mode = normalize_consensus_mode(getattr(settings, "consensus_mode", "ocr_only"))
        source_path: Path | None = None
        if not record.get("raw_text") or consensus_mode != "ocr_only":
            source = get_prescription_file(analysis_id)
            if source and source["owner_id"] == owner:
                candidate_path = (settings.prescription_storage_dir / source["storage_name"]).resolve()
                if candidate_path.parent == settings.prescription_storage_dir.resolve() and candidate_path.is_file():
                    source_path = candidate_path

        ocr_warnings: list[str] = []
        if not record.get("raw_text"):
            if source_path is None:
                raise FileNotFoundError("Protected source is unavailable")
            with timed_stage(analysis_id, "ocr_retry", "rapidocr"):
                token = ocr_analysis_id.set(analysis_id)
                try:
                    ocr_result = await asyncio.to_thread(extract_ocr_result, source_path)
                finally:
                    ocr_analysis_id.reset(token)
            ocr_warnings = list(getattr(ocr_result, "warnings", ()) or ())
            record["raw_text"] = ocr_result.text
            record["ocr_confidence"] = ocr_result.confidence
            record["ocr_engine"] = getattr(ocr_result, "ocr_engine", "rapidocr-ppocrv6")
            record["ocr_lines"] = [
                line.to_dict() if hasattr(line, "to_dict") else {
                    "line_index": idx,
                    "text": line.text,
                    "confidence": line.confidence,
                    "bbox": None,
                    "polygon": [],
                    "page_index": 0,
                }
                for idx, line in enumerate(ocr_result.lines)
            ]
            if getattr(ocr_result, "image_width", None) is not None:
                record["image_width"] = ocr_result.image_width
            if getattr(ocr_result, "image_height", None) is not None:
                record["image_height"] = ocr_result.image_height
            if getattr(ocr_result, "image_quality", None) is not None:
                record["image_quality"] = dict(ocr_result.image_quality)
            record["page_count"] = max(1, int(getattr(ocr_result, "page_count", 1) or 1))
            if not ocr_result.text.strip():
                if consensus_mode == "ocr_only":
                    raise ValueError("Unreadable prescription")
                parsed = await asyncio.to_thread(
                    run_consensus_pipeline,
                    ocr_parsed={
                        "patient_name": "N/A",
                        "doctor_name": "N/A",
                        "date": "N/A",
                        "medications": [],
                        "pipeline": {
                            "requested_provider": settings.inference_provider,
                            "used_provider": "vision",
                            "warnings": ocr_warnings,
                        },
                    },
                    file_path=source_path,
                    ocr_confidence=ocr_result.confidence,
                    raw_text="",
                    consensus_mode=consensus_mode,
                )
                if not parsed.get("medications"):
                    raise ValueError("Unreadable prescription")
            else:
                parsed = None
            record["processing_stage"] = "structuring"
            if not update_analysis_record(analysis_id, owner, record):
                raise RuntimeError("Could not save OCR output")
        else:
            parsed = None

        if parsed is None:
            with timed_stage(analysis_id, "structuring_retry", settings.inference_provider):
                if "ocr_lines" in inspect.signature(structure_medications).parameters:
                    parsed = await asyncio.to_thread(
                        structure_medications, record["raw_text"], ocr_lines=record.get("ocr_lines")
                    )
                else:
                    parsed = await asyncio.to_thread(structure_medications, record["raw_text"])
            if consensus_mode != "ocr_only":
                parsed = await asyncio.to_thread(
                    run_consensus_pipeline,
                    ocr_parsed=parsed,
                    file_path=source_path,
                    ocr_confidence=record.get("ocr_confidence"),
                    raw_text=record.get("raw_text") or "",
                    consensus_mode=consensus_mode,
                )
        medications = parsed.get("medications")
        if not isinstance(medications, list) or not medications:
            raise RuntimeError("No structured medicines")
        pipeline_meta = {
            **(parsed.get("pipeline") or {}),
            "ocr_confidence": record.get("ocr_confidence"),
            "ocr_engine": record.get("ocr_engine") or "rapidocr-ppocrv6",
            "human_review_required": True,
        }
        if record.get("image_quality") is not None:
            pipeline_meta["image_quality"] = record["image_quality"]
        record.update({
            "patient_name": parsed.get("patient_name", "N/A"),
            "doctor_name": parsed.get("doctor_name", "N/A"),
            "date": parsed.get("date", "N/A"),
            "medications": medications,
            "original_medications": deepcopy(medications),
            "pipeline": pipeline_meta,
            "prescription_state": "review_required",
            "processing_stage": "review_ready",
        })
        record.pop("error_code", None)
        if not update_analysis_record(analysis_id, owner, record):
            raise RuntimeError("Could not save structured result")
        return JSONResponse(content={"analysis_id": analysis_id, "prescription_state": "review_required"})
    except asyncio.CancelledError:
        record["prescription_state"] = "processing_failed"
        record["error_code"] = "PROCESSING_INTERRUPTED"
        try:
            update_analysis_record(analysis_id, owner, record)
        except Exception:
            pass
        raise
    except FileNotFoundError:
        record["prescription_state"] = "processing_failed"
        record["error_code"] = "STORAGE_FAILED"
        update_analysis_record(analysis_id, owner, record)
        return JSONResponse(status_code=503, content={"analysis_id": analysis_id, "error_code": "STORAGE_FAILED"})
    except ValueError as exc:
        record["prescription_state"] = "processing_failed"
        record["error_code"] = "UNUSABLE_PRESCRIPTION"
        image_quality = getattr(exc, "image_quality", None)
        if isinstance(image_quality, dict):
            record["image_quality"] = image_quality
        update_analysis_record(analysis_id, owner, record)
        payload: dict[str, Any] = {"analysis_id": analysis_id, "error_code": "UNUSABLE_PRESCRIPTION"}
        if isinstance(image_quality, dict):
            payload["image_quality"] = image_quality
        return JSONResponse(status_code=422, content=payload)
    except Exception:
        record["prescription_state"] = "processing_failed"
        record["error_code"] = "STRUCTURING_FAILED" if record.get("raw_text") else "OCR_FAILED"
        logger.warning("analysis_id=%s stage=%s status=error error_code=%s", analysis_id, record["processing_stage"], record["error_code"])
        try:
            update_analysis_record(analysis_id, owner, record)
        except Exception:
            pass
        return JSONResponse(status_code=503, content={"analysis_id": analysis_id, "error_code": record["error_code"]})


def _build_restored_vlm_base_row(item: Mapping[str, Any]) -> dict[str, Any]:
    raw_name = str(item.get("raw_extracted_name") or item.get("name") or "").strip() or "Unknown medication"
    display_name = str(item.get("name") or raw_name).strip() or raw_name
    return {
        "name": display_name,
        "raw_extracted_name": raw_name,
        "type": str(item.get("type") or "Medication").strip() or "Medication",
        "dosage": str(item.get("dosage") or "N/A").strip() or "N/A",
        "frequency": str(item.get("frequency") or "Refer to prescription").strip() or "Refer to prescription",
        "duration": str(item.get("duration") or "N/A").strip() or "N/A",
        "consensus_status": "vlm_only",
        "consensus_diff": {},
        "consensus_sources": ["vlm"],
        "restored_from_suppressed_vlm": True,
        "requires_review": True,
        "review_reasons": [
            str(
                item.get("reason")
                or "Restored from withheld Vision-only read — verify against the original prescription."
            )
        ],
    }


def _resolve_review_medications_and_edits(
    analysis: Mapping[str, Any],
    medications: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[int]]:
    if not isinstance(medications, list) or len(medications) > 50:
        raise HTTPException(status_code=400, detail="Invalid medications payload.")
    existing = list(analysis.get("medications") or [])
    consensus_meta = (analysis.get("pipeline") or {}).get("consensus") or {}
    suppressed = list(consensus_meta.get("suppressed_vlm_ungrounded") or [])

    base_medications = deepcopy(existing)
    validated_edits: list[dict[str, Any]] = []
    restored_indices: set[int] = set()

    for index, correction in enumerate(medications):
        if not isinstance(correction, dict):
            raise HTTPException(status_code=400, detail="Invalid medication correction.")
        if index < len(existing):
            validated_edits.append(correction)
            continue

        raw_vlm_idx = correction.get("restored_vlm_index")
        if (
            not isinstance(raw_vlm_idx, int)
            or isinstance(raw_vlm_idx, bool)
            or raw_vlm_idx < 0
            or raw_vlm_idx >= len(suppressed)
            or raw_vlm_idx in restored_indices
        ):
            raise HTTPException(status_code=400, detail="Invalid medication correction.")
        item = suppressed[raw_vlm_idx]
        if not isinstance(item, Mapping):
            raise HTTPException(status_code=400, detail="Invalid medication correction.")
        base_medications.append(_build_restored_vlm_base_row(item))
        restored_indices.add(raw_vlm_idx)
        validated_edits.append(correction)

    return base_medications, validated_edits, restored_indices


def _validate_medication_edits(analysis: Mapping[str, Any], medications: Any) -> list[dict[str, Any]]:
    _base, validated, _restored = _resolve_review_medications_and_edits(analysis, medications)
    return validated


async def preview_review_analysis(request: Request, analysis_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    require_user(request)
    owner = owner_id(request)
    verify_csrf(request, request.headers.get("X-CSRF-Token"))
    analysis = get_analysis_record(analysis_id, owner)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    raw_medications = payload.get("medications")
    if raw_medications is None:
        raise HTTPException(status_code=400, detail="Medications payload is required.")
    base_medications, validated, _restored = _resolve_review_medications_and_edits(analysis, raw_medications)
    reevaluated = await asyncio.to_thread(
        reevaluate_medications, base_medications, validated
    )
    return {
        "analysis_id": analysis_id,
        "medications": reevaluated["medications"],
        "duplicate_salts": reevaluated["duplicate_salts"],
        "duplicate_salt_warnings": reevaluated["duplicate_salt_warnings"],
    }


async def review_analysis(request: Request, analysis_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    require_user(request)
    owner = owner_id(request)
    verify_csrf(request, request.headers.get("X-CSRF-Token"))
    analysis = get_analysis_record(analysis_id, owner)
    if analysis is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    previous_analysis = deepcopy(analysis)
    status = str(payload.get("status") or "").strip()
    if status not in {"confirmed", "corrected", "rejected"}:
        raise HTTPException(status_code=400, detail="Invalid review status.")
    review_versions = list(analysis.get("review_versions") or [])[:20]
    review_versions.append({
        "version": len(review_versions) + 1,
        "recorded_at": utc_now_iso(),
        "status": str(analysis.get("review_status") or "needs_review"),
        "reviewed_at": analysis.get("reviewed_at"),
        "reviewed_by": analysis.get("reviewed_by"),
        "medications": deepcopy(analysis.get("medications") or []),
    })
    medications = payload.get("medications")
    base_medications = list(analysis.get("medications") or [])
    validated_edits: list[dict[str, Any]] | None = None
    restored_indices: set[int] = set()
    if medications is not None:
        base_medications, validated_edits, restored_indices = _resolve_review_medications_and_edits(
            analysis, medications
        )
    reevaluated = await asyncio.to_thread(
        reevaluate_medications, base_medications, validated_edits
    )
    analysis["medications"] = reevaluated["medications"]
    analysis["duplicate_salts"] = reevaluated["duplicate_salts"]
    analysis["duplicate_salt_warnings"] = reevaluated["duplicate_salt_warnings"]
    pipeline = dict(analysis.get("pipeline") or {})
    pipeline["human_review_required"] = True
    if restored_indices and isinstance(pipeline.get("consensus"), dict):
        consensus_meta = dict(pipeline["consensus"])
        suppressed = list(consensus_meta.get("suppressed_vlm_ungrounded") or [])
        restored_names = {
            str(suppressed[i].get("name") or "").strip()
            for i in restored_indices
            if i < len(suppressed) and isinstance(suppressed[i], Mapping)
        }
        remaining = [item for idx, item in enumerate(suppressed) if idx not in restored_indices]
        consensus_meta["suppressed_vlm_ungrounded"] = remaining
        consensus_meta["suppressed_vlm_ungrounded_count"] = len(remaining)
        consensus_meta["vlm_only_count"] = int(consensus_meta.get("vlm_only_count") or 0) + len(restored_indices)
        pipeline["consensus"] = consensus_meta
        if restored_names and isinstance(pipeline.get("warnings"), list):
            pipeline["warnings"] = [
                w
                for w in pipeline["warnings"]
                if not (
                    isinstance(w, str)
                    and w.startswith("Unverified Vision-only hint withheld from medication list:")
                    and any(f"'{name}'" in w for name in restored_names if name)
                )
            ]
    if reevaluated["duplicate_salts"]:
        pipeline["duplicate_salts"] = reevaluated["duplicate_salts"]
    else:
        pipeline.pop("duplicate_salts", None)
    if reevaluated["duplicate_salt_warnings"]:
        pipeline["duplicate_salt_warnings"] = reevaluated["duplicate_salt_warnings"]
    else:
        pipeline.pop("duplicate_salt_warnings", None)
    analysis["pipeline"] = pipeline
    analysis["review_status"] = status
    if status in {"confirmed", "corrected"}:
        analysis["prescription_state"] = "confirmed"
    analysis["reviewed_at"] = utc_now_iso()
    analysis["reviewed_by"] = owner
    analysis["review_versions"] = review_versions
    if not update_analysis_record(analysis_id, owner, analysis, expected_record=previous_analysis):
        raise HTTPException(status_code=409, detail="Analysis was updated by another reviewer. Reload and try again.")
    append_audit_event(
        str(uuid.uuid4()),
        owner,
        "analysis_reviewed",
        analysis_id,
        status=status,
        review_version=len(review_versions),
    )
    consensus_out = (analysis.get("pipeline") or {}).get("consensus") or {}
    return {
        "analysis_id": analysis_id,
        "review_status": status,
        "reviewed_at": analysis["reviewed_at"],
        "review_version": len(review_versions),
        "medications": analysis["medications"],
        "duplicate_salts": analysis["duplicate_salts"],
        "duplicate_salt_warnings": analysis["duplicate_salt_warnings"],
        "suppressed_vlm_ungrounded": list(consensus_out.get("suppressed_vlm_ungrounded") or []),
        "suppressed_vlm_ungrounded_count": int(consensus_out.get("suppressed_vlm_ungrounded_count") or 0),
    }


_SAFE_IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def _is_source_expired(source: dict[str, Any]) -> bool:
    expires_at = source["expires_at"]
    if isinstance(expires_at, str):
        expires_at = datetime.fromisoformat(expires_at)
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=timezone.utc)
    return expires_at <= datetime.now(timezone.utc)


def _has_accessible_source_image(analysis_id: str, owner: str) -> bool:
    source = get_prescription_file(analysis_id)
    if not source or _is_source_expired(source):
        return False
    if settings.authentication_enabled and source["owner_id"] != owner:
        return False
    path = (settings.prescription_storage_dir / source["storage_name"]).resolve()
    return path.parent == settings.prescription_storage_dir.resolve() and path.is_file()


def _resolve_source_page_count(analysis: Mapping[str, Any], analysis_id: str, owner: str) -> int:
    try:
        page_count = max(1, int(analysis.get("page_count") or 1))
    except (TypeError, ValueError):
        page_count = 1
    for line in analysis.get("ocr_lines") or []:
        if isinstance(line, Mapping):
            try:
                page_count = max(page_count, int(line.get("page_index") or 0) + 1)
            except (TypeError, ValueError):
                continue
    source = get_prescription_file(analysis_id)
    if source and not _is_source_expired(source) and (not settings.authentication_enabled or source["owner_id"] == owner):
        path = (settings.prescription_storage_dir / source["storage_name"]).resolve()
        if path.parent == settings.prescription_storage_dir.resolve() and path.is_file():
            if path.suffix.lower() == ".pdf" or str(source.get("content_type") or "").lower() == "application/pdf":
                try:
                    with fitz.open(path) as document:
                        if document.page_count > 0:
                            page_count = max(page_count, int(document.page_count))
                except Exception:
                    pass
    return page_count


def _resolve_authorized_source(request: Request, analysis_id: str) -> tuple[dict[str, Any], dict[str, Any], Path]:
    user = current_user(request)
    if user is None:
        if not settings.authentication_enabled:
            user = {"id": "local"}
        else:
            raise HTTPException(status_code=401, detail="Authentication required.")
    source = get_prescription_file(analysis_id)
    if not source or _is_source_expired(source):
        raise HTTPException(status_code=404, detail="Prescription source not found or expired.")
    allowed = (not settings.authentication_enabled) or source["owner_id"] == user["id"]
    if not allowed:
        raise HTTPException(status_code=403, detail="Prescription source access denied.")
    path = (settings.prescription_storage_dir / source["storage_name"]).resolve()
    if path.parent != settings.prescription_storage_dir.resolve() or not path.is_file():
        raise HTTPException(status_code=404, detail="Prescription source not found or expired.")
    return user, source, path


async def prescription_source(request: Request, analysis_id: str) -> FileResponse:
    user, source, path = _resolve_authorized_source(request, analysis_id)
    append_audit_event(str(uuid.uuid4()), user["id"], "prescription_source_viewed", analysis_id)
    return FileResponse(
        path,
        media_type=source["content_type"],
        filename=source["original_name"],
        headers={"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"},
    )


async def prescription_source_image(request: Request, analysis_id: str, page: int = 0) -> Response:
    if page < 0:
        raise HTTPException(status_code=400, detail="Page index must be a non-negative integer.")
    user, source, path = _resolve_authorized_source(request, analysis_id)
    suffix = path.suffix.lower()
    if suffix == ".pdf" or str(source.get("content_type") or "").lower() == "application/pdf":
        with fitz.open(path) as document:
            if document.page_count == 0:
                raise HTTPException(status_code=404, detail="Prescription source has no pages.")
            if page >= document.page_count:
                raise HTTPException(
                    status_code=404,
                    detail=f"Page {page} is out of range for {document.page_count}-page document.",
                )
            total_pages = int(document.page_count)
            pdf_page = document.load_page(page)
            pixmap = pdf_page.get_pixmap(matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE), alpha=False)
            png_bytes = pixmap.tobytes("png")
        append_audit_event(str(uuid.uuid4()), user["id"], "prescription_source_image_viewed", analysis_id, page=page)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "Cache-Control": "private, no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Page-Count": str(total_pages),
                "X-Page-Index": str(page),
            },
        )

    if page != 0:
        raise HTTPException(status_code=404, detail="Page index out of range for single-page image.")
    safe_media_type = _SAFE_IMAGE_MEDIA_TYPES.get(suffix)
    if not safe_media_type:
        raise HTTPException(status_code=415, detail="Unsupported prescription image format.")
    append_audit_event(str(uuid.uuid4()), user["id"], "prescription_source_image_viewed", analysis_id, page=0)
    return FileResponse(
        path,
        media_type=safe_media_type,
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
            "X-Page-Count": "1",
            "X-Page-Index": "0",
        },
    )


def export_audit_csv(events: list[dict[str, Any]]) -> str:
    import csv
    import io
    import json

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["id", "created_at", "event_type", "analysis_id", "metadata"])
    for event in events:
        writer.writerow([
            event.get("id", ""),
            event.get("created_at", ""),
            event.get("event_type", ""),
            event.get("analysis_id", "") or "",
            json.dumps(event.get("metadata", {})),
        ])
    return output.getvalue()
