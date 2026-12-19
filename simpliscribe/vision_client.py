"""Provider-agnostic OpenAI-compatible Document-VLM client with fail-open degradation."""

from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import fitz
import httpx
import numpy as np
from PIL import Image

from .config import settings
from .inference import normalize_llm_json
from .schemas import coerce_header_value

logger = logging.getLogger(__name__)

MAX_VISION_IMAGE_DIM = 1280
MAX_VISION_RESPONSE_BYTES = 262_144
VISION_JPEG_QUALITY = 85
MAX_VISION_MEDICATIONS = 20

VISION_SYSTEM_PROMPT = (
    "You are a clinical prescription transcription assistant. "
    "Read the prescription image and return ONLY valid JSON with no markdown or commentary. "
    "Use 'N/A' for any missing field instead of guessing."
)

VISION_USER_PROMPT = """
Extract structured prescription data from this image.
Return ONLY valid JSON matching this schema:
{
  "patient_name": "name of patient or N/A",
  "doctor_name": "name of doctor with title or N/A",
  "date": "prescription date or N/A",
  "medications": [
    {
      "name": "drug or brand name only",
      "type": "Tablet | Capsule | Syrup | Suspension | Injection | Cream | Ointment | Drops | Inhaler | Medication",
      "dosage": "strength or amount e.g. 500 mg, or N/A",
      "frequency": "dosing frequency e.g. twice daily after food, 1-0-1, OD, or N/A",
      "duration": "duration e.g. 5 days, or N/A",
      "raw_line": "exact prescription line as written"
    }
  ]
}
""".strip()


@dataclass(frozen=True)
class VisionExtractionResult:
    medications: list[dict[str, Any]] = field(default_factory=list)
    patient_name: str = "N/A"
    doctor_name: str = "N/A"
    date: str = "N/A"
    latency_ms: float = 0.0
    used: bool = False
    error_code: str | None = None
    warning: str | None = None
    skipped_unnamed_count: int = 0


def resolve_vision_endpoint_url(base_url: str) -> str:
    """Normalize an OpenAI-compatible base URL or completions URL to `/v1/chat/completions`."""
    cleaned = str(base_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower.endswith("/chat/completions"):
        return cleaned
    if lower.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


def _load_pil_rgb_pages(
    *,
    file_path: Path | None = None,
    image_bgr: np.ndarray | None = None,
    max_pages: int = 3,
) -> list[Image.Image]:
    if image_bgr is not None and image_bgr.size > 0:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB) if image_bgr.ndim == 3 else cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2RGB)
        return [Image.fromarray(rgb)]

    if file_path is None:
        raise ValueError("Either file_path or image_bgr must be provided.")

    if file_path.suffix.lower() == ".pdf":
        page_limit = max(1, int(max_pages))
        with fitz.open(file_path) as document:
            if document.page_count == 0:
                raise ValueError("PDF document contains no pages.")
            pages: list[Image.Image] = []
            for page_index in range(min(document.page_count, page_limit)):
                page = document.load_page(page_index)
                pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                pages.append(Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples))
            return pages

    with Image.open(file_path) as img:
        return [img.convert("RGB")]


def _encode_pil_image_to_data_uri(image: Image.Image, *, max_dim: int = MAX_VISION_IMAGE_DIM) -> str:
    width, height = image.size
    longest = max(width, height)
    if longest > max_dim and max_dim > 0:
        scale = float(max_dim) / float(longest)
        new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=VISION_JPEG_QUALITY, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def encode_document_for_vision(
    *,
    file_path: Path | None = None,
    image_bgr: np.ndarray | None = None,
    max_dim: int | None = None,
    max_pages: int | None = None,
) -> list[str]:
    """Encode an image or up to `max_pages` PDF pages as bounded-resolution JPEG data URIs."""
    resolved_max_dim = max(
        1,
        int(max_dim if max_dim is not None else getattr(settings, "vision_max_image_edge", MAX_VISION_IMAGE_DIM)),
    )
    page_limit = max(1, int(max_pages if max_pages is not None else getattr(settings, "vision_max_pages", 3)))
    pages = _load_pil_rgb_pages(file_path=file_path, image_bgr=image_bgr, max_pages=page_limit)
    return [_encode_pil_image_to_data_uri(page_image, max_dim=resolved_max_dim) for page_image in pages]


def build_vision_request_payload(data_uris: str | Sequence[str], model: str) -> dict[str, Any]:
    """Build a standard OpenAI-compatible `/v1/chat/completions` vision payload."""
    if isinstance(data_uris, str):
        uris = [data_uris] if data_uris.strip() else []
    else:
        uris = [str(uri) for uri in data_uris if str(uri).strip()]
    if not uris:
        raise ValueError("At least one image data URI is required.")

    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": VISION_USER_PROMPT}]
    for uri in uris:
        content_blocks.append({"type": "image_url", "image_url": {"url": uri}})

    payload: dict[str, Any] = {
        "temperature": 0.0,
        "seed": 0,
        "max_tokens": 1024,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {"role": "user", "content": content_blocks},
        ],
    }
    if str(model or "").strip():
        payload["model"] = str(model).strip()
    return payload


def _extract_message_content(data: Mapping[str, Any]) -> str:
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("Vision response missing choices.")
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("Vision response choice is invalid.")
    message = first.get("message")
    if not isinstance(message, Mapping):
        raise ValueError("Vision response missing message.")
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    raise ValueError("Vision response message content is invalid.")


def _sanitize_vision_medication(item: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "name": str(item.get("name") or "").strip(),
        "type": str(item.get("type") or "Medication").strip() or "Medication",
        "dosage": str(item.get("dosage") or "N/A").strip() or "N/A",
        "frequency": str(item.get("frequency") or "N/A").strip() or "N/A",
        "duration": str(item.get("duration") or "N/A").strip() or "N/A",
        "raw_line": str(item.get("raw_line") or item.get("raw_segment") or "").strip(),
    }


def parse_vision_chat_response(data: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize an OpenAI-compatible Vision chat completion response."""
    if not isinstance(data, Mapping):
        raise ValueError("Vision response payload must be a JSON object.")
    raw_content = _extract_message_content(data)
    parsed = normalize_llm_json(raw_content)
    if not isinstance(parsed, dict):
        raise ValueError("Vision JSON payload must be an object.")
    raw_medications = parsed.get("medications")
    if not isinstance(raw_medications, list):
        raise ValueError("Vision JSON payload missing medications list.")

    medications: list[dict[str, Any]] = []
    skipped_unnamed_count = 0
    for item in raw_medications[:MAX_VISION_MEDICATIONS]:
        if isinstance(item, Mapping):
            sanitized = _sanitize_vision_medication(item)
            if sanitized["name"].strip().upper() in {"", "N/A", "NA", "NONE", "UNKNOWN"}:
                skipped_unnamed_count += 1
                continue
            medications.append(sanitized)

    return {
        "patient_name": coerce_header_value(parsed.get("patient_name")),
        "doctor_name": coerce_header_value(parsed.get("doctor_name")),
        "date": coerce_header_value(parsed.get("date")),
        "medications": medications,
        "skipped_unnamed_count": skipped_unnamed_count,
    }


def extract_medications_with_vision(
    *,
    file_path: Path | None = None,
    image_bgr: np.ndarray | None = None,
    api_url: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
    max_pages: int | None = None,
) -> VisionExtractionResult:
    """Invoke an OpenAI-compatible Vision-LLM endpoint with strict fail-open degradation."""
    started = time.perf_counter()
    raw_url = str(api_url if api_url is not None else settings.vision_api_url).strip()
    endpoint = resolve_vision_endpoint_url(raw_url)
    if not endpoint:
        logger.warning("stage=vision_extract status=skipped error_code=VISION_NOT_CONFIGURED")
        return VisionExtractionResult(
            used=False,
            error_code="VISION_NOT_CONFIGURED",
            warning="Vision model endpoint is not configured; using PaddleOCR output only.",
        )

    try:
        data_uris = encode_document_for_vision(
            file_path=file_path,
            image_bgr=image_bgr,
            max_pages=max_pages,
        )
    except Exception:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.warning("stage=vision_extract status=error error_code=VISION_IMAGE_ENCODE_FAILED duration_ms=%s", elapsed_ms)
        return VisionExtractionResult(
            used=False,
            latency_ms=elapsed_ms,
            error_code="VISION_IMAGE_ENCODE_FAILED",
            warning="Vision model image preparation failed; using PaddleOCR output only.",
        )

    secret = str(api_key if api_key is not None else settings.vision_api_key).strip()
    resolved_model = str(model if model is not None else settings.vision_model).strip()
    timeout = float(timeout_seconds if timeout_seconds is not None else settings.vision_timeout_seconds)

    headers = {"Content-Type": "application/json"}
    if secret:
        headers["Authorization"] = f"Bearer {secret}"
    payload = build_vision_request_payload(data_uris, resolved_model)

    try:
        with httpx.Client(timeout=timeout) as client:
            response = client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            if len(response.content) > MAX_VISION_RESPONSE_BYTES:
                elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
                logger.warning("stage=vision_extract status=error error_code=VISION_RESPONSE_TOO_LARGE duration_ms=%s", elapsed_ms)
                return VisionExtractionResult(
                    used=False,
                    latency_ms=elapsed_ms,
                    error_code="VISION_RESPONSE_TOO_LARGE",
                    warning="Vision model response exceeded size limit; using PaddleOCR output only.",
                )
            data = response.json()
        parsed = parse_vision_chat_response(data)
    except httpx.TimeoutException:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.warning("stage=vision_extract status=error error_code=VISION_TIMEOUT duration_ms=%s", elapsed_ms)
        return VisionExtractionResult(
            used=False,
            latency_ms=elapsed_ms,
            error_code="VISION_TIMEOUT",
            warning="Vision model timed out; using PaddleOCR output only.",
        )
    except httpx.HTTPStatusError as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        code = f"VISION_HTTP_{exc.response.status_code}"
        logger.warning("stage=vision_extract status=error error_code=%s duration_ms=%s", code, elapsed_ms)
        return VisionExtractionResult(
            used=False,
            latency_ms=elapsed_ms,
            error_code=code,
            warning="Vision model endpoint returned an error; using PaddleOCR output only.",
        )
    except httpx.HTTPError:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.warning("stage=vision_extract status=error error_code=VISION_NETWORK_ERROR duration_ms=%s", elapsed_ms)
        return VisionExtractionResult(
            used=False,
            latency_ms=elapsed_ms,
            error_code="VISION_NETWORK_ERROR",
            warning="Vision model endpoint was unreachable; using PaddleOCR output only.",
        )
    except Exception:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        logger.warning("stage=vision_extract status=error error_code=VISION_INVALID_RESPONSE duration_ms=%s", elapsed_ms)
        return VisionExtractionResult(
            used=False,
            latency_ms=elapsed_ms,
            error_code="VISION_INVALID_RESPONSE",
            warning="Vision model returned invalid structured data; using PaddleOCR output only.",
        )

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    skipped_unnamed = int(parsed.get("skipped_unnamed_count") or 0)
    logger.info(
        "stage=vision_extract status=ok duration_ms=%s med_count=%d skipped_unnamed=%d",
        elapsed_ms,
        len(parsed["medications"]),
        skipped_unnamed,
    )
    return VisionExtractionResult(
        medications=parsed["medications"],
        patient_name=parsed["patient_name"],
        doctor_name=parsed["doctor_name"],
        date=parsed["date"],
        latency_ms=elapsed_ms,
        used=True,
        skipped_unnamed_count=skipped_unnamed,
    )
