from __future__ import annotations

import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from simpliscribe import ocr
from simpliscribe.image_preprocess import (
    UnusablePrescriptionError,
    assess_image_quality,
    estimate_skew_angle,
    flatten_illumination_and_enhance,
    map_polygon_to_normalized,
    preprocess_document_image,
)


def _synthetic_prescription_bgr(width: int = 900, height: int = 600) -> np.ndarray:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=26)
    lines = [
        "SYNTHETIC CLINIC | OPD SLIP",
        "Dr. A. Sen, MBBS | Date: 14-12-2026",
        "Rx",
        "1. Tab Dolo 650 mg 1-0-1 x 5 days",
        "2. Tab Azithral 500 mg OD PC x 3 days",
        "3. Cap Omez 20 mg OD AC x 14 days",
    ]
    y = 60
    for line in lines:
        draw.text((70, y), line, fill=(18, 22, 26), font=font)
        y += 65
    return cv2.cvtColor(np.array(img, dtype=np.uint8), cv2.COLOR_RGB2BGR)


def test_quality_gate_rejects_blank_and_blurred_images_fast():
    blank = np.full((600, 800, 3), 255, dtype=np.uint8)
    started = time.perf_counter()
    with pytest.raises(UnusablePrescriptionError) as blank_exc:
        preprocess_document_image(blank)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert elapsed_ms < 200.0
    assert blank_exc.value.image_quality["passed"] is False
    assert blank_exc.value.image_quality["contrast_score"] < 24.0

    clean = _synthetic_prescription_bgr()
    blurred = cv2.GaussianBlur(clean, (41, 41), sigmaX=12.0)
    started_blur = time.perf_counter()
    with pytest.raises(UnusablePrescriptionError) as blur_exc:
        preprocess_document_image(blurred)
    blur_ms = (time.perf_counter() - started_blur) * 1000.0
    assert blur_ms < 200.0
    assert blur_exc.value.image_quality["passed"] is False
    assert blur_exc.value.image_quality["blur_score"] < 5.0


def test_quality_gate_passes_clean_prescription():
    clean = _synthetic_prescription_bgr()
    quality = assess_image_quality(clean)
    assert quality["passed"] is True
    assert quality["rejection_reason"] is None
    assert quality["blur_score"] > 20.0
    assert quality["contrast_score"] > 100.0


@pytest.mark.parametrize("applied_ccw_angle", [16.0, -14.0])
def test_deskew_accuracy_within_two_degrees(applied_ccw_angle: float):
    base = _synthetic_prescription_bgr(1000, 700)
    h, w = base.shape[:2]
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), applied_ccw_angle, 0.82)
    tilted = cv2.warpAffine(base, rot_m, (w, h), borderValue=(250, 248, 244))

    preprocessed = preprocess_document_image(tilted)
    assert "deskew" in preprocessed.image_quality["preprocessing_applied"]
    residual_correction = estimate_skew_angle(preprocessed.image_bgr)
    assert abs(residual_correction) < 2.0


def test_shadow_flattening_reduces_background_gradient_range():
    base = _synthetic_prescription_bgr(900, 600)
    h, w = base.shape[:2]
    x_grad = np.linspace(0.28, 1.0, w, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(0.45, 1.0, h, dtype=np.float32)[:, None, None]
    shadowed = np.clip(base.astype(np.float32) * (0.6 * x_grad + 0.4 * y_grad), 0, 255).astype(np.uint8)

    quality = assess_image_quality(shadowed)
    enhanced, ops = flatten_illumination_and_enhance(shadowed, quality)
    assert ops == ["shadow_flatten", "clahe"]

    orig_gray = cv2.cvtColor(shadowed, cv2.COLOR_BGR2GRAY)
    enh_gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    orig_bg_range = float(np.percentile(cv2.GaussianBlur(orig_gray, (51, 51), 0), 95) - np.percentile(cv2.GaussianBlur(orig_gray, (51, 51), 0), 5))
    enh_bg_range = float(np.percentile(cv2.GaussianBlur(enh_gray, (51, 51), 0), 95) - np.percentile(cv2.GaussianBlur(enh_gray, (51, 51), 0), 5))
    assert enh_bg_range < orig_bg_range * 0.4


def test_inverse_affine_maps_rotated_polygon_back_to_original_normalized():
    base = _synthetic_prescription_bgr(1000, 700)
    h, w = base.shape[:2]
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 15.0, 0.85)
    tilted = cv2.warpAffine(base, rot_m, (w, h), borderValue=(252, 252, 252))

    preprocessed = preprocess_document_image(tilted)
    inv_m = np.array(preprocessed.inverse_affine, dtype=np.float64)
    fwd_m = cv2.invertAffineTransform(inv_m)

    orig_poly = [(200.0, 150.0), (500.0, 150.0), (500.0, 210.0), (200.0, 210.0)]
    transformed_poly = []
    for ox, oy in orig_poly:
        px = fwd_m[0, 0] * ox + fwd_m[0, 1] * oy + fwd_m[0, 2]
        py = fwd_m[1, 0] * ox + fwd_m[1, 1] * oy + fwd_m[1, 2]
        transformed_poly.append((float(px), float(py)))

    bbox, norm_poly = map_polygon_to_normalized(
        transformed_poly,
        preprocessed.inverse_affine,
        preprocessed.original_width,
        preprocessed.original_height,
    )
    expected_bbox = (200.0 / w, 150.0 / h, 500.0 / w, 210.0 / h)
    for got, exp in zip(bbox, expected_bbox):
        assert abs(got - exp) < 0.005
    assert len(norm_poly) == 4


def test_get_ocr_reader_disables_rapidocr_cls_when_preprocess_enabled(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    class FakeRapidOCR:
        def __init__(self, params=None):
            captured.update(params or {})

    monkeypatch.setattr(ocr, "_ocr_reader", None)
    monkeypatch.setattr(
        "simpliscribe.ocr.settings",
        SimpleNamespace(ocr_cache_dir=tmp_path, ocr_preprocess_enabled=True, ocr_language="en", ocr_use_gpu=False),
    )
    monkeypatch.setitem(sys.modules, "rapidocr", SimpleNamespace(RapidOCR=FakeRapidOCR))

    ocr.get_ocr_reader()

    assert captured["Global.use_cls"] is False
    assert captured["EngineConfig.onnxruntime.use_cuda"] is False


def test_extract_ocr_result_rejects_unusable_image_without_loading_reader(monkeypatch, tmp_path):
    blank_path = tmp_path / "blank.png"
    Image.new("RGB", (600, 400), "white").save(blank_path)

    def fail_if_called():
        raise AssertionError("PaddleOCR reader should not be loaded for unusable images")

    monkeypatch.setattr("simpliscribe.ocr.get_ocr_reader", fail_if_called)
    monkeypatch.setattr("simpliscribe.ocr.settings", SimpleNamespace(ocr_preprocess_enabled=True, min_ocr_confidence=0.8))

    with pytest.raises(UnusablePrescriptionError):
        ocr.extract_ocr_result(blank_path)


def test_clean_skewed_scan_skips_clahe_caps_pixels_and_keeps_exact_inverse_affine():
    base = _synthetic_prescription_bgr(1200, 820)
    h, w = base.shape[:2]
    rot_m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 17.0, 0.82)
    tilted = cv2.warpAffine(base, rot_m, (w, h), borderValue=(245, 243, 239))

    preprocessed = preprocess_document_image(tilted)
    ops = preprocessed.image_quality["preprocessing_applied"]
    assert "deskew" in ops
    assert "shadow_flatten" not in ops
    assert "clahe" not in ops

    out_h, out_w = preprocessed.image_bgr.shape[:2]
    assert out_w * out_h <= w * h + 2500

    inv_m = np.array(preprocessed.inverse_affine, dtype=np.float64)
    fwd_m = cv2.invertAffineTransform(inv_m)
    orig_poly = [(220.0, 180.0), (620.0, 180.0), (620.0, 250.0), (220.0, 250.0)]
    transformed_poly = [
        (
            float(fwd_m[0, 0] * ox + fwd_m[0, 1] * oy + fwd_m[0, 2]),
            float(fwd_m[1, 0] * ox + fwd_m[1, 1] * oy + fwd_m[1, 2]),
        )
        for ox, oy in orig_poly
    ]
    bbox, _ = map_polygon_to_normalized(transformed_poly, preprocessed.inverse_affine, w, h)
    expected_bbox = (220.0 / w, 180.0 / h, 620.0 / w, 250.0 / h)
    for got, exp in zip(bbox, expected_bbox):
        assert abs(got - exp) < 0.005


def test_oversized_clean_scan_downscales_with_exact_coordinate_mapping():
    base = _synthetic_prescription_bgr(1200, 900)
    large = cv2.resize(base, (2400, 1800), interpolation=cv2.INTER_CUBIC)
    preprocessed = preprocess_document_image(large)
    ops = preprocessed.image_quality["preprocessing_applied"]
    assert "downscale" in ops
    out_h, out_w = preprocessed.image_bgr.shape[:2]
    assert max(out_w, out_h) <= 1440
    assert out_w * out_h <= 1_080_000 + 2500

    scale_x = float(out_w) / 2400.0
    scale_y = float(out_h) / 1800.0
    poly = [
        (240.0 * scale_x, 180.0 * scale_y),
        (1200.0 * scale_x, 180.0 * scale_y),
        (1200.0 * scale_x, 360.0 * scale_y),
        (240.0 * scale_x, 360.0 * scale_y),
    ]
    bbox, _ = map_polygon_to_normalized(poly, preprocessed.inverse_affine, 2400, 1800)
    assert bbox == pytest.approx((0.1, 0.1, 0.5, 0.2), abs=0.005)
