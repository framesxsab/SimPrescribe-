"""Deterministic Pre-OCR quality gate and OpenCV document preprocessor."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

MIN_BLUR_SCORE = 5.0
MIN_CONTRAST_SCORE = 24.0
MAX_BLANK_RATIO = 0.9985
MAX_SKEW_DEG = 25.0
MIN_DESKEW_DEG = 1.0
MAX_PREPROCESS_DIM = 1440
MAX_PREPROCESS_PIXELS = 1_080_000
ENHANCE_BG_RANGE_THRESHOLD = 35.0
ENHANCE_CONTRAST_THRESHOLD = 85.0
ENHANCE_MEDIAN_LUMA_THRESHOLD = 200.0


class UnusablePrescriptionError(ValueError):
    """Raised when an image fails the Pre-OCR quality gate before invoking OCR."""

    def __init__(self, reason: str, *, image_quality: dict[str, Any]) -> None:
        super().__init__(reason)
        self.reason = reason
        self.image_quality = dict(image_quality)


@dataclass(frozen=True)
class PreprocessedImage:
    image_bgr: np.ndarray
    original_width: int
    original_height: int
    inverse_affine: tuple[tuple[float, float, float], tuple[float, float, float]]
    image_quality: dict[str, Any]


def assess_image_quality(image_bgr: np.ndarray) -> dict[str, Any]:
    """Compute blur, foreground ink contrast, and blank ratio in < 50 ms."""
    if image_bgr is None or image_bgr.size == 0 or len(image_bgr.shape) < 2:
        return {
            "blur_score": 0.0,
            "contrast_score": 0.0,
            "blank_ratio": 1.0,
            "skew_angle_deg": 0.0,
            "preprocessing_applied": [],
            "passed": False,
            "rejection_reason": "Image could not be decoded.",
        }

    height, width = image_bgr.shape[:2]
    if min(height, width) < 32:
        return {
            "blur_score": 0.0,
            "contrast_score": 0.0,
            "blank_ratio": 1.0,
            "skew_angle_deg": 0.0,
            "preprocessing_applied": [],
            "passed": False,
            "rejection_reason": "Image dimensions are too small to read.",
        }

    max_side = max(height, width)
    sample = image_bgr
    if max_side > 1200:
        scale = 1200.0 / float(max_side)
        sample = cv2.resize(
            image_bgr,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY) if len(sample.shape) == 3 else sample
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)
    blur_score = round(float(cv2.Laplacian(denoised, cv2.CV_64F).var()), 2)

    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    ink_diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)
    contrast_score = round(float(np.percentile(ink_diff, 99.5)), 2)
    blank_ratio = round(float(np.mean(ink_diff < 12.0)), 4)

    rejection_reason: str | None = None
    if contrast_score < MIN_CONTRAST_SCORE or (blank_ratio > MAX_BLANK_RATIO and contrast_score < 35.0):
        rejection_reason = "Prescription image is blank, washed out, or lacks readable ink contrast."
    elif blur_score < MIN_BLUR_SCORE:
        rejection_reason = "Prescription image is too blurry to read reliably."

    return {
        "blur_score": blur_score,
        "contrast_score": contrast_score,
        "blank_ratio": blank_ratio,
        "skew_angle_deg": 0.0,
        "preprocessing_applied": [],
        "passed": rejection_reason is None,
        "rejection_reason": rejection_reason,
    }


def flatten_illumination_and_enhance(
    image_bgr: np.ndarray,
    quality: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Flatten uneven shadows/glare and normalize ink contrast with mild CLAHE."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if len(image_bgr.shape) == 3 else image_bgr.copy()
    height, width = gray.shape[:2]

    small_w = max(8, width // 4)
    small_h = max(8, height // 4)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    blurred_bg = cv2.GaussianBlur(closed, (15, 15), 0)
    bg = cv2.resize(blurred_bg, (width, height), interpolation=cv2.INTER_LINEAR)

    bg_range = float(bg.max() - bg.min())
    contrast_score = (quality or {}).get("contrast_score")
    if contrast_score is None:
        ink_bg = cv2.GaussianBlur(gray, (51, 51), 0)
        ink_diff = np.clip(ink_bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)
        contrast_score = float(np.percentile(ink_diff, 99.5))
    else:
        contrast_score = float(contrast_score)
    median_luma = float(np.median(gray))

    if (
        bg_range <= ENHANCE_BG_RANGE_THRESHOLD
        and contrast_score >= ENHANCE_CONTRAST_THRESHOLD
        and median_luma >= ENHANCE_MEDIAN_LUMA_THRESHOLD
    ):
        return image_bgr.copy(), []

    norm = np.clip((gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0)) * 255.0, 0.0, 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(norm)

    p1 = float(np.percentile(enhanced, 1.0))
    p98 = float(np.percentile(enhanced, 98.0))
    if p98 - p1 > 10.0 and (p98 < 250.0 or p1 > 20.0):
        stretched = np.clip((enhanced.astype(np.float32) - p1) * (255.0 / (p98 - p1)), 0.0, 255.0).astype(np.uint8)
        enhanced = stretched

    result_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
    return result_bgr, ["shadow_flatten", "clahe"]


def estimate_skew_angle(image_bgr: np.ndarray) -> float:
    """Estimate CCW deskew correction angle (degrees) in [-MAX_SKEW_DEG, MAX_SKEW_DEG]."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if len(image_bgr.shape) == 3 else image_bgr
    height, width = gray.shape[:2]
    if min(height, width) < 32:
        return 0.0

    scale = min(1.0, 360.0 / float(max(width, 1)))
    small_w = max(32, int(round(width * scale)))
    small_h = max(32, int(round(height * scale)))
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    binary = cv2.adaptiveThreshold(
        small,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        15,
    )
    margin_x = max(1, int(round(small_w * 0.04)))
    margin_y = max(1, int(round(small_h * 0.04)))
    binary[:margin_y, :] = 0
    binary[-margin_y:, :] = 0
    binary[:, :margin_x] = 0
    binary[:, -margin_x:] = 0

    if int(np.count_nonzero(binary)) < 25:
        return 0.0

    center = (small_w / 2.0, small_h / 2.0)

    def _score_angle(angle: float) -> float:
        rot_m = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(binary, rot_m, (small_w, small_h), flags=cv2.INTER_NEAREST, borderValue=0)
        row_sums = rotated.sum(axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    coarse_angles = np.arange(-MAX_SKEW_DEG, MAX_SKEW_DEG + 0.01, 1.0)
    best_angle = max((float(a) for a in coarse_angles), key=_score_angle)

    fine_low = max(-MAX_SKEW_DEG, best_angle - 1.5)
    fine_high = min(MAX_SKEW_DEG, best_angle + 1.5)
    fine_angles = np.arange(fine_low, fine_high + 0.01, 0.25)
    best_angle = max((float(a) for a in fine_angles), key=_score_angle)
    return float(max(-MAX_SKEW_DEG, min(MAX_SKEW_DEG, best_angle)))


def _border_fill_color(image_bgr: np.ndarray) -> tuple[int, int, int]:
    """Sample perimeter pixels so deskew padding blends cleanly with bright paper."""
    if image_bgr.ndim != 3 or image_bgr.shape[2] < 3:
        return (255, 255, 255)
    h, w = image_bgr.shape[:2]
    pad = max(1, min(2, h // 4, w // 4))
    strips = np.concatenate(
        [
            image_bgr[:pad, :, :3].reshape(-1, 3),
            image_bgr[-pad:, :, :3].reshape(-1, 3),
            image_bgr[:, :pad, :3].reshape(-1, 3),
            image_bgr[:, -pad:, :3].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(strips, axis=0)
    if float(np.mean(med)) >= 180.0:
        return (int(round(med[0])), int(round(med[1])), int(round(med[2])))
    return (255, 255, 255)


def _compute_cap_scale(
    width: int,
    height: int,
    *,
    max_dim: int = MAX_PREPROCESS_DIM,
    max_pixels: int = MAX_PREPROCESS_PIXELS,
) -> float:
    if width <= 0 or height <= 0:
        return 1.0
    dim_scale = float(max_dim) / float(max(width, height))
    pixel_scale = math.sqrt(float(max_pixels) / float(width * height))
    return min(1.0, dim_scale, pixel_scale)


def _expanded_rotation_affine(width: int, height: int, angle_deg: float) -> tuple[np.ndarray, int, int]:
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_v = abs(float(matrix[0, 0]))
    sin_v = abs(float(matrix[0, 1]))
    new_w = int(np.ceil((height * sin_v) + (width * cos_v)))
    new_h = int(np.ceil((height * cos_v) + (width * sin_v)))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return matrix, max(new_w, 1), max(new_h, 1)


def preprocess_document_image(
    image_bgr: np.ndarray,
    *,
    apply_enhancement: bool = True,
) -> PreprocessedImage:
    """Validate image readability, flatten shadows, and deskew with exact inverse affine."""
    quality = assess_image_quality(image_bgr)
    if not quality["passed"]:
        raise UnusablePrescriptionError(
            str(quality.get("rejection_reason") or "Unreadable prescription image."),
            image_quality=quality,
        )

    orig_height, orig_width = image_bgr.shape[:2]
    applied: list[str] = []

    if apply_enhancement:
        working, enhance_ops = flatten_illumination_and_enhance(image_bgr, quality)
        applied.extend(enhance_ops)
    else:
        working = image_bgr.copy()

    correction_angle = estimate_skew_angle(working)
    # Report measured image skew (-correction_angle) so a +15 deg clockwise tilt reads +15.0.
    quality["skew_angle_deg"] = round(-correction_angle, 2)

    if abs(correction_angle) >= MIN_DESKEW_DEG:
        forward_m, new_w, new_h = _expanded_rotation_affine(orig_width, orig_height, correction_angle)
        target_max_pixels = min(MAX_PREPROCESS_PIXELS, max(orig_width * orig_height, 640 * 480))
        target_max_dim = min(MAX_PREPROCESS_DIM, max(orig_width, orig_height, 960))
        cap_scale = _compute_cap_scale(new_w, new_h, max_dim=target_max_dim, max_pixels=target_max_pixels)
        if cap_scale < 0.999:
            out_w = max(1, int(round(new_w * cap_scale)))
            out_h = max(1, int(round(new_h * cap_scale)))
            forward_m[0, :] *= float(out_w) / float(new_w)
            forward_m[1, :] *= float(out_h) / float(new_h)
            warp_flag = cv2.INTER_AREA
        else:
            out_w, out_h = new_w, new_h
            warp_flag = cv2.INTER_CUBIC

        deskewed = cv2.warpAffine(
            working,
            forward_m,
            (out_w, out_h),
            flags=warp_flag,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_border_fill_color(working),
        )
        inv_m = cv2.invertAffineTransform(forward_m)
        inverse_affine: tuple[tuple[float, float, float], tuple[float, float, float]] = (
            (float(inv_m[0, 0]), float(inv_m[0, 1]), float(inv_m[0, 2])),
            (float(inv_m[1, 0]), float(inv_m[1, 1]), float(inv_m[1, 2])),
        )
        applied.append("deskew")
        if cap_scale < 0.999:
            applied.append("downscale")
    else:
        cap_scale = _compute_cap_scale(
            orig_width,
            orig_height,
            max_dim=MAX_PREPROCESS_DIM,
            max_pixels=MAX_PREPROCESS_PIXELS,
        )
        if cap_scale < 0.999:
            out_w = max(1, int(round(orig_width * cap_scale)))
            out_h = max(1, int(round(orig_height * cap_scale)))
            deskewed = cv2.resize(working, (out_w, out_h), interpolation=cv2.INTER_AREA)
            inverse_affine = (
                (float(orig_width) / float(out_w), 0.0, 0.0),
                (0.0, float(orig_height) / float(out_h), 0.0),
            )
            applied.append("downscale")
        else:
            deskewed = working
            inverse_affine = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))

    quality["preprocessing_applied"] = applied
    return PreprocessedImage(
        image_bgr=deskewed,
        original_width=int(orig_width),
        original_height=int(orig_height),
        inverse_affine=inverse_affine,
        image_quality=quality,
    )


def map_polygon_to_normalized(
    polygon: Sequence[Sequence[float]],
    inverse_affine: Sequence[Sequence[float]] | None,
    orig_width: int,
    orig_height: int,
) -> tuple[tuple[float, float, float, float], tuple[tuple[float, float], ...]]:
    """Map preprocessed pixel polygon coordinates back into original normalized [0, 1] space."""
    if orig_width <= 0 or orig_height <= 0 or not polygon:
        return (0.0, 0.0, 0.0, 0.0), ()

    m = inverse_affine or ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    a00, a01, a02 = float(m[0][0]), float(m[0][1]), float(m[0][2])
    a10, a11, a12 = float(m[1][0]), float(m[1][1]), float(m[1][2])

    norm_pts: list[tuple[float, float]] = []
    for pt in polygon:
        px = float(pt[0])
        py = float(pt[1])
        ox = (a00 * px) + (a01 * py) + a02
        oy = (a10 * px) + (a11 * py) + a12
        nx = round(min(1.0, max(0.0, ox / float(orig_width))), 4)
        ny = round(min(1.0, max(0.0, oy / float(orig_height))), 4)
        norm_pts.append((nx, ny))

    xs = [pt[0] for pt in norm_pts]
    ys = [pt[1] for pt in norm_pts]
    bbox = (
        round(min(xs), 4),
        round(min(ys), 4),
        round(max(xs), 4),
        round(max(ys), 4),
    )
    return bbox, tuple(norm_pts)
