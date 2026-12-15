import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
import fitz
import numpy as np
from PIL import Image

from .config import settings
from .image_preprocess import (
    UnusablePrescriptionError as UnusablePrescriptionError,
    map_polygon_to_normalized,
    preprocess_document_image,
)

OCR_ENGINE_NAME = "rapidocr-ppocrv6"
PDF_RENDER_SCALE = 2

_ocr_reader: Any | None = None
_ocr_reader_lock = Lock()
_ocr_inference_lock = Lock()
_ocr_state = "not_started"
_ocr_error_code: str | None = None
ocr_analysis_id: ContextVar[str] = ContextVar("ocr_analysis_id", default="")
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OCRLine:
    text: str
    confidence: float | None = None
    line_index: int = 0
    bbox: tuple[float, float, float, float] | None = None
    polygon: tuple[tuple[float, float], ...] = ()
    page_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": int(self.line_index),
            "text": self.text,
            "confidence": self.confidence,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "polygon": [list(pt) for pt in self.polygon] if self.polygon else [],
            "page_index": int(self.page_index),
        }


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float | None
    lines: tuple[OCRLine, ...]
    warnings: tuple[str, ...]
    image_width: int | None = None
    image_height: int | None = None
    image_quality: dict[str, Any] | None = None
    ocr_engine: str = OCR_ENGINE_NAME
    page_count: int = 1


def _as_confidence(value: Any) -> float | None:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return None
    return score if 0 <= score <= 1 else None


def _coerce_polygon_points(raw_poly: Any) -> list[tuple[float, float]]:
    if raw_poly is None:
        return []
    if hasattr(raw_poly, "tolist"):
        raw_poly = raw_poly.tolist()
    if not isinstance(raw_poly, (list, tuple)):
        return []
    if len(raw_poly) == 4 and all(isinstance(item, (int, float)) for item in raw_poly):
        return _polygon_from_box(raw_poly)
    points: list[tuple[float, float]] = []
    for item in raw_poly:
        if hasattr(item, "tolist"):
            item = item.tolist()
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            try:
                points.append((float(item[0]), float(item[1])))
            except (TypeError, ValueError):
                continue
    return points


def _polygon_from_box(raw_box: Any) -> list[tuple[float, float]]:
    if raw_box is None:
        return []
    if hasattr(raw_box, "tolist"):
        raw_box = raw_box.tolist()
    if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
        try:
            x1, y1, x2, y2 = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
            return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        except (TypeError, ValueError):
            return []
    return []


def _normalize_line_geometry(
    raw_points: Sequence[Sequence[float]],
    *,
    inverse_affine: Sequence[Sequence[float]] | None,
    image_width: int | None,
    image_height: int | None,
) -> tuple[tuple[float, float, float, float] | None, tuple[tuple[float, float], ...]]:
    if len(raw_points) < 3 or not image_width or not image_height or image_width <= 0 or image_height <= 0:
        return None, ()
    bbox, norm_poly = map_polygon_to_normalized(
        raw_points,
        inverse_affine,
        image_width,
        image_height,
    )
    return bbox, norm_poly


def _collect_rapidocr_lines(
    result: Any,
    *,
    inverse_affine: Sequence[Sequence[float]] | None = None,
    image_width: int | None = None,
    image_height: int | None = None,
    page_index: int = 0,
    start_index: int = 0,
) -> list[OCRLine]:
    """Convert RapidOCROutput (boxes, txts, scores) into normalized OCRLine entries."""
    if result is None:
        return []

    if isinstance(result, Mapping):
        txts = result.get("txts")
        scores = result.get("scores")
        boxes = result.get("boxes")
    else:
        txts = getattr(result, "txts", None)
        scores = getattr(result, "scores", None)
        boxes = getattr(result, "boxes", None)

    if txts is None or isinstance(txts, (str, bytes)) or not isinstance(txts, Sequence):
        return []

    score_values = list(scores) if scores is not None and not isinstance(scores, (str, bytes)) else []
    box_values = list(boxes) if boxes is not None and not isinstance(boxes, (str, bytes)) else []

    lines: list[OCRLine] = []
    next_index = start_index
    for index, value in enumerate(txts):
        text = str(value).strip()
        if not text:
            continue
        score = score_values[index] if index < len(score_values) else None
        raw_poly = _coerce_polygon_points(box_values[index]) if index < len(box_values) else []
        bbox, norm_poly = _normalize_line_geometry(
            raw_poly,
            inverse_affine=inverse_affine,
            image_width=image_width,
            image_height=image_height,
        )
        lines.append(
            OCRLine(
                text=text,
                confidence=_as_confidence(score),
                line_index=next_index,
                bbox=bbox,
                polygon=norm_poly,
                page_index=page_index,
            )
        )
        next_index += 1
    return lines


def _collect_rapidocr_text(result: Any) -> list[str]:
    return [line.text for line in _collect_rapidocr_lines(result)]


def _rapidocr_model_dir() -> Path:
    cache_dir = Path(getattr(settings, "ocr_cache_dir", Path("tmp/ocr-cache")))
    model_dir = cache_dir / "rapidocr"
    model_dir.mkdir(parents=True, exist_ok=True)
    return model_dir


def _build_rapidocr_params(rapidocr_module: Any, model_dir: Path) -> dict[str, Any]:
    preprocess_enabled = bool(getattr(settings, "ocr_preprocess_enabled", True))
    ocr_language = str(getattr(settings, "ocr_language", "en") or "en").strip().lower() or "en"
    params: dict[str, Any] = {
        "Global.model_root_dir": str(model_dir),
        "Global.use_cls": not preprocess_enabled,
        "Global.text_score": 0.0,
        "Global.log_level": "warning",
        "EngineConfig.onnxruntime.use_cuda": bool(getattr(settings, "ocr_use_gpu", False)),
    }
    ocr_version_enum = getattr(rapidocr_module, "OCRVersion", None)
    if ocr_version_enum is not None:
        params["Det.ocr_version"] = ocr_version_enum.PPOCRV6
        params["Rec.ocr_version"] = ocr_version_enum.PPOCRV6

    lang_det_enum = getattr(rapidocr_module, "LangDet", None)
    if lang_det_enum is not None:
        try:
            params["Det.lang_type"] = lang_det_enum(ocr_language)
        except ValueError:
            params["Det.lang_type"] = ocr_language
    else:
        params["Det.lang_type"] = ocr_language

    lang_rec_enum = getattr(rapidocr_module, "LangRec", None)
    if lang_rec_enum is not None:
        try:
            params["Rec.lang_type"] = lang_rec_enum(ocr_language)
        except ValueError:
            params["Rec.lang_type"] = ocr_language
    else:
        params["Rec.lang_type"] = ocr_language

    return params


def get_ocr_reader() -> Any:
    global _ocr_reader, _ocr_state, _ocr_error_code
    if _ocr_reader is not None:
        return _ocr_reader

    with _ocr_reader_lock:
        if _ocr_reader is not None:
            return _ocr_reader

        _ocr_state = "initializing"
        _ocr_error_code = None
        logger.info("ocr_state=initializing provider=rapidocr")
        started = time.monotonic()
        import_started = time.monotonic()

        try:
            model_dir = _rapidocr_model_dir()
            logger.info("ocr_cache_configured=true ocr_cache_writable=true model_dir=%s", model_dir)
            try:
                import rapidocr as rapidocr_module

                rapidocr_cls = getattr(rapidocr_module, "RapidOCR", None)
                if rapidocr_cls is None:
                    raise ImportError("RapidOCR class is unavailable")
            except ImportError as exc:
                raise RuntimeError(
                    "RapidOCR is not installed. Install `rapidocr` and `onnxruntime` before running OCR."
                ) from exc

            if analysis_id := ocr_analysis_id.get():
                logger.info(
                    "analysis_id=%s stage=ocr_import duration_ms=%d provider=rapidocr status=ok",
                    analysis_id,
                    round((time.monotonic() - import_started) * 1000),
                )

            construction_started = time.monotonic()
            params = _build_rapidocr_params(rapidocr_module, model_dir)
            try:
                reader = rapidocr_cls(params=params)
            except TypeError:
                reader = rapidocr_cls()

            if callable(getattr(reader, "_load_det_model", None)):
                reader._load_det_model()
            if params.get("Global.use_cls") and callable(getattr(reader, "_load_cls_model", None)):
                reader._load_cls_model()
            if callable(getattr(reader, "_load_rec_model", None)):
                reader._load_rec_model()

            _ocr_reader = reader
            _ocr_state = "ready"
            if analysis_id := ocr_analysis_id.get():
                logger.info(
                    "analysis_id=%s stage=ocr_reader_construction duration_ms=%d provider=rapidocr status=ok",
                    analysis_id,
                    round((time.monotonic() - construction_started) * 1000),
                )
                logger.info(
                    "analysis_id=%s stage=ocr_initialization duration_ms=%d provider=rapidocr status=ok",
                    analysis_id,
                    round((time.monotonic() - started) * 1000),
                )
            return _ocr_reader
        except Exception:
            _ocr_state = "failed"
            _ocr_error_code = "OCR_INIT_FAILED"
            logger.warning("stage=ocr_initialization provider=rapidocr status=error error_code=OCR_INIT_FAILED")
            raise


def get_ocr_state() -> dict[str, Any]:
    state = _ocr_state if _ocr_reader is not None or _ocr_state != "ready" else "not_started"
    return {"state": state, "ready": state == "ready", "error_code": _ocr_error_code if state != "not_started" else None}


def warm_ocr_reader() -> bool:
    started = time.monotonic()
    try:
        get_ocr_reader()
        logger.info("stage=ocr_warmup provider=rapidocr duration_ms=%d status=ready", round((time.monotonic() - started) * 1000))
        return True
    except Exception:
        logger.warning(
            "stage=ocr_warmup provider=rapidocr duration_ms=%d status=error error_code=OCR_INIT_FAILED",
            round((time.monotonic() - started) * 1000),
        )
        return False


def _validate_pdf_document(document: fitz.Document) -> None:
    if document.page_count == 0:
        raise ValueError("The uploaded PDF does not contain any pages.")
    if document.page_count > settings.max_pdf_pages:
        raise ValueError(f"PDF has more than the {settings.max_pdf_pages}-page limit.")
    if document.needs_pass:
        raise ValueError("Password-protected PDFs are not supported.")
    total_rendered_pixels = 0
    for page_index in range(document.page_count):
        rect = document.load_page(page_index).rect
        rendered_pixels = ceil(rect.width * PDF_RENDER_SCALE) * ceil(rect.height * PDF_RENDER_SCALE)
        total_rendered_pixels += rendered_pixels
        if rendered_pixels > settings.max_image_pixels or total_rendered_pixels > settings.max_image_pixels:
            raise ValueError("PDF page dimensions are too large to process safely.")


def extract_pdf_pages(file_path: Path) -> list[Path]:
    image_paths: list[Path] = []
    document = fitz.open(file_path)
    try:
        _validate_pdf_document(document)

        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(PDF_RENDER_SCALE, PDF_RENDER_SCALE), alpha=False)
            image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
            output_path = file_path.with_name(f"{file_path.stem}_page_{page_index + 1}.png")
            image_paths.append(output_path)
            image.save(output_path)
    except Exception:
        for image_path in image_paths:
            image_path.unlink(missing_ok=True)
        raise
    finally:
        document.close()

    return image_paths


def validate_document(file_path: Path) -> None:
    if file_path.suffix.lower() == ".pdf":
        try:
            with fitz.open(file_path) as document:
                _validate_pdf_document(document)
        except (fitz.FileDataError, fitz.EmptyFileError) as exc:
            raise ValueError("The uploaded file is not a valid PDF.") from exc
        return

    try:
        with Image.open(file_path) as image:
            width, height = image.size
            if width * height > settings.max_image_pixels:
                raise ValueError("Image dimensions are too large to process safely.")
            image.verify()
    except (OSError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ValueError("The uploaded file is not a valid supported image.") from exc


def _load_bgr_image(path: Path) -> np.ndarray | None:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is not None:
        return image_bgr
    try:
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            return cv2.cvtColor(np.array(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    except OSError:
        return None


def extract_ocr_result(file_path: Path) -> OCRResult:
    temp_images: list[Path] = []
    preprocess_enabled = bool(getattr(settings, "ocr_preprocess_enabled", False))

    try:
        input_paths = [file_path]
        if file_path.suffix.lower() == ".pdf":
            started = time.monotonic()
            input_paths = extract_pdf_pages(file_path)
            if analysis_id := ocr_analysis_id.get():
                logger.info("analysis_id=%s stage=pdf_conversion duration_ms=%d provider=fitz status=ok", analysis_id, round((time.monotonic() - started) * 1000))
            temp_images = list(input_paths)

        # Prepare pages and run the Pre-OCR quality gate BEFORE loading or invoking RapidOCR
        # so unusable/blank/blurred prescriptions fail fast in < 50 ms.
        prepared_pages: list[tuple[Path, Any, int | None, int | None]] = []
        first_width: int | None = None
        first_height: int | None = None
        first_quality: dict[str, Any] | None = None

        for page_idx, path in enumerate(input_paths):
            image_bgr = _load_bgr_image(path)
            orig_w = int(image_bgr.shape[1]) if image_bgr is not None else None
            orig_h = int(image_bgr.shape[0]) if image_bgr is not None else None
            if page_idx == 0:
                first_width, first_height = orig_w, orig_h

            if preprocess_enabled and image_bgr is not None:
                prep_started = time.monotonic()
                preprocessed = preprocess_document_image(image_bgr)
                if page_idx == 0:
                    first_quality = dict(preprocessed.image_quality)
                if analysis_id := ocr_analysis_id.get():
                    logger.info(
                        "analysis_id=%s stage=ocr_preprocess page=%d duration_ms=%d skew=%.2f ops=%s",
                        analysis_id,
                        page_idx,
                        round((time.monotonic() - prep_started) * 1000),
                        preprocessed.image_quality.get("skew_angle_deg", 0.0),
                        ",".join(preprocessed.image_quality.get("preprocessing_applied") or []) or "none",
                    )
                prep_path = file_path.with_name(f"{file_path.stem}_prep_{page_idx}_{uuid.uuid4().hex[:8]}.png")
                cv2.imwrite(str(prep_path), preprocessed.image_bgr)
                temp_images.append(prep_path)
                prepared_pages.append((prep_path, preprocessed.inverse_affine, orig_w, orig_h))
            else:
                prepared_pages.append((path, None, orig_w, orig_h))

        reader = get_ocr_reader()
        lines: list[OCRLine] = []
        engine_failed = False
        started = time.monotonic()
        inference_duration = 0.0
        lock_wait_duration = 0.0
        postprocessing_started = time.monotonic()
        for page_idx, (ocr_path, inv_affine, orig_w, orig_h) in enumerate(prepared_pages):
            results = None
            lock_wait_started = time.monotonic()
            with _ocr_inference_lock:
                lock_wait_duration += time.monotonic() - lock_wait_started
                inference_started = time.monotonic()
                try:
                    try:
                        results = reader(str(ocr_path), use_cls=not preprocess_enabled)
                    except TypeError:
                        results = reader(str(ocr_path))
                except Exception:
                    engine_failed = True
                    break
                finally:
                    inference_duration += time.monotonic() - inference_started
            if results is not None:
                postprocessing_started = time.monotonic()
                lines.extend(
                    _collect_rapidocr_lines(
                        results,
                        inverse_affine=inv_affine,
                        image_width=orig_w,
                        image_height=orig_h,
                        page_index=page_idx,
                        start_index=len(lines),
                    )
                )

        if analysis_id := ocr_analysis_id.get():
            logger.info("analysis_id=%s stage=ocr_lock_wait duration_ms=%d provider=local status=ok", analysis_id, round(lock_wait_duration * 1000))
            logger.info("analysis_id=%s stage=ocr_inference duration_ms=%d provider=rapidocr status=%s", analysis_id, round(inference_duration * 1000), "error" if engine_failed else "ok")
            logger.info("analysis_id=%s stage=ocr_postprocessing duration_ms=%d provider=local status=%s", analysis_id, round((time.monotonic() - postprocessing_started) * 1000), "error" if engine_failed else "ok")
            logger.info("analysis_id=%s stage=ocr_execution duration_ms=%d provider=rapidocr status=%s", analysis_id, round((time.monotonic() - started) * 1000), "error" if engine_failed else "ok")

        text = "\n".join(line.text for line in lines)
        scores = [line.confidence for line in lines if line.confidence is not None]
        confidence = sum(scores) / len(scores) if scores else None
        warnings: list[str] = []
        if engine_failed:
            warnings.append("OCR engine failed; the original prescription must be reviewed.")
        if not text.strip():
            warnings.append("No readable text was detected.")
        if confidence is None:
            warnings.append("OCR confidence was not provided by the installed engine.")
        elif confidence < settings.min_ocr_confidence:
            warnings.append("OCR confidence is low; every medication field requires manual review.")
        return OCRResult(
            text=text,
            confidence=confidence,
            lines=tuple(lines),
            warnings=tuple(warnings),
            image_width=first_width,
            image_height=first_height,
            image_quality=first_quality,
            ocr_engine=OCR_ENGINE_NAME,
            page_count=max(1, len(input_paths)),
        )
    finally:
        for path in temp_images:
            if path.exists():
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass


def extract_ocr_text(file_path: Path) -> str:
    return extract_ocr_result(file_path).text
