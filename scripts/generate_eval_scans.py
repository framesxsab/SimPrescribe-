"""Deterministic synthetic prescription scan generator for M1 OCR stress-testing."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_OUTPUT_DIR = Path("tmp/eval_scans")
DEFAULT_HARD_OUTPUT_DIR = Path("tmp/eval_scans_hard")
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 820


@dataclass(frozen=True)
class ScanTemplate:
    case_id: str
    label: str
    tier: str
    clinic_header: str
    doctor_line: str
    rx_lines: tuple[str, ...]
    expected_medications: tuple[dict[str, Any], ...]
    expected_rejection: bool = False


SCAN_TEMPLATES: tuple[ScanTemplate, ...] = (
    # Group 1 (clean_printed_01, phone_photo_01, degraded_scan_01, unreadable_01)
    ScanTemplate(
        case_id="scan-clean-01",
        label="Clean printed acute fever slip",
        tier="clean_printed",
        clinic_header="SYNTHETIC CARE CLINIC | OPD SLIP #101",
        doctor_line="Dr. A. Sen, MBBS, MD | Date: 14-12-2026",
        rx_lines=(
            "Tab Dolo 650 mg 1-0-1 x 5 days",
            "Tab Azithral 500 mg OD PC x 3 days",
        ),
        expected_medications=(
            {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"},
            {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily after food", "duration": "3 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-phone-01",
        label="Phone photo outpatient antibiotic Rx",
        tier="phone_photo",
        clinic_header="METRO POLYCLINIC | REG: 000411",
        doctor_line="Dr. P. Rao, MBBS | Patient: Synthetic P1",
        rx_lines=(
            "Tab Augmentin 625 mg BD PC x 5 days",
            "Tab Pan 40 mg OD AC x 14 days",
        ),
        expected_medications=(
            {"name": "Augmentin", "type": "Tablet", "dosage": "625 mg", "frequency": "twice daily after food", "duration": "5 days"},
            {"name": "Pan", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily before food", "duration": "14 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-degraded-01",
        label="Degraded scan chronic diabetes and BP Rx",
        tier="degraded_scan",
        clinic_header="COMMUNITY HEALTH DESK | TOKEN 14",
        doctor_line="Dr. S. Kulkarni, MD | BP: 138/86 mmHg",
        rx_lines=(
            "Tab Telma 40 mg OD x 30 days",
            "Tab Glycomet 500 mg BD PC x 30 days",
        ),
        expected_medications=(
            {"name": "Telma", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily", "duration": "30 days"},
            {"name": "Glycomet", "type": "Tablet", "dosage": "500 mg", "frequency": "twice daily after food", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-unreadable-01",
        label="Unreadable washed-out motion blur page",
        tier="unreadable",
        clinic_header="...",
        doctor_line="",
        rx_lines=("Rx illegible smear",),
        expected_medications=(),
        expected_rejection=True,
    ),
    # Group 2
    ScanTemplate(
        case_id="scan-clean-02",
        label="Clean printed allergy and gastric slip",
        tier="clean_printed",
        clinic_header="CITY MEDICAL CENTER | OPD #204",
        doctor_line="Dr. M. Nair, MBBS, DNB | Date: 14-12-2026",
        rx_lines=(
            "Tab Allegra 120 mg HS x 5 days",
            "Cap Omez 20 mg OD AC x 14 days",
        ),
        expected_medications=(
            {"name": "Allegra", "type": "Tablet", "dosage": "120 mg", "frequency": "at bedtime", "duration": "5 days"},
            {"name": "Omez", "type": "Capsule", "dosage": "20 mg", "frequency": "once daily before food", "duration": "14 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-phone-02",
        label="Phone photo musculoskeletal pain Rx",
        tier="phone_photo",
        clinic_header="ORTHO CARE UNIT | VISIT #512",
        doctor_line="Dr. R. Menon, MS Ortho | Synthetic Case P2",
        rx_lines=(
            "Tab Zerodol-P BD PC x 5 days",
            "Tab Shelcal 500 mg OD x 30 days",
        ),
        expected_medications=(
            {"name": "Zerodol-P", "type": "Tablet", "dosage": "N/A", "frequency": "twice daily after food", "duration": "5 days"},
            {"name": "Shelcal", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-degraded-02",
        label="Degraded scan thyroid and statin Rx",
        tier="degraded_scan",
        clinic_header="ENDOCRINE CLINIC | SLIP #88",
        doctor_line="Dr. N. Bose, DM | Weight: 66 kg",
        rx_lines=(
            "Tab Thyronorm 50 mcg OD x 30 days",
            "Tab Rosuvas 10 mg HS x 30 days",
        ),
        expected_medications=(
            {"name": "Thyronorm", "type": "Tablet", "dosage": "50 mcg", "frequency": "once daily", "duration": "30 days"},
            {"name": "Rosuvas", "type": "Tablet", "dosage": "10 mg", "frequency": "at bedtime", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-unreadable-02",
        label="Unreadable near-blank faded thermal print",
        tier="unreadable",
        clinic_header="",
        doctor_line="",
        rx_lines=("",),
        expected_medications=(),
        expected_rejection=True,
    ),
    # Group 3
    ScanTemplate(
        case_id="scan-clean-03",
        label="Clean printed GI and analgesic Rx",
        tier="clean_printed",
        clinic_header="APEX GENERAL HOSPITAL | OPD #309",
        doctor_line="Dr. V. Joshi, MBBS, MD | Date: 14-12-2026",
        rx_lines=(
            "Tab Metrogyl 400 mg TID PC x 5 days",
            "Tab Paracetamol 500 mg SOS x 3 days",
        ),
        expected_medications=(
            {"name": "Metrogyl", "type": "Tablet", "dosage": "400 mg", "frequency": "three times daily after food", "duration": "5 days"},
            {"name": "Paracetamol", "type": "Tablet", "dosage": "500 mg", "frequency": "as needed", "duration": "3 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-phone-03",
        label="Phone photo cardiac preventive Rx",
        tier="phone_photo",
        clinic_header="HEART & VASCULAR CLINIC | REF #77",
        doctor_line="Dr. K. Das, DM Cardiology | Synthetic P3",
        rx_lines=(
            "Tab Ecosprin 75 mg OD PC x 30 days",
            "Tab Atorvastatin 10 mg HS x 30 days",
        ),
        expected_medications=(
            {"name": "Ecosprin", "type": "Tablet", "dosage": "75 mg", "frequency": "once daily after food", "duration": "30 days"},
            {"name": "Atorvastatin", "type": "Tablet", "dosage": "10 mg", "frequency": "at bedtime", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-degraded-03",
        label="Degraded scan respiratory Rx",
        tier="degraded_scan",
        clinic_header="CHEST CLINIC | OPD #19",
        doctor_line="Dr. T. Kapoor, MD | SpO2: 97%",
        rx_lines=(
            "Tab Taxim-O 200 mg BD x 5 days",
            "Tab Cetirizine 10 mg HS x 5 days",
        ),
        expected_medications=(
            {"name": "Taxim-O", "type": "Tablet", "dosage": "200 mg", "frequency": "twice daily", "duration": "5 days"},
            {"name": "Cetirizine", "type": "Tablet", "dosage": "10 mg", "frequency": "at bedtime", "duration": "5 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-unreadable-03",
        label="Unreadable heavy smear and noise artifacts",
        tier="unreadable",
        clinic_header="---",
        doctor_line="",
        rx_lines=("### ???",),
        expected_medications=(),
        expected_rejection=True,
    ),
)

HARD_SCAN_TEMPLATES: tuple[ScanTemplate, ...] = (
    ScanTemplate(
        case_id="scan-hard-skew-01",
        label="Heavy skew fever and antibiotic Rx",
        tier="heavy_skew",
        clinic_header="SYNTHETIC CARE CLINIC | OPD SLIP #401",
        doctor_line="Dr. A. Sen, MBBS, MD | Date: 14-12-2026",
        rx_lines=(
            "Tab Dolo 650 mg 1-0-1 x 5 days",
            "Tab Azithral 500 mg OD PC x 3 days",
        ),
        expected_medications=(
            {"name": "Dolo", "type": "Tablet", "dosage": "650 mg", "frequency": "twice daily", "duration": "5 days"},
            {"name": "Azithral", "type": "Tablet", "dosage": "500 mg", "frequency": "once daily after food", "duration": "3 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-skew-02",
        label="Heavy skew gastro and antibiotic Rx",
        tier="heavy_skew",
        clinic_header="METRO POLYCLINIC | REG: 000488",
        doctor_line="Dr. P. Rao, MBBS | Patient: Synthetic H2",
        rx_lines=(
            "Tab Augmentin 625 mg BD PC x 5 days",
            "Tab Pan 40 mg OD AC x 14 days",
        ),
        expected_medications=(
            {"name": "Augmentin", "type": "Tablet", "dosage": "625 mg", "frequency": "twice daily after food", "duration": "5 days"},
            {"name": "Pan", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily before food", "duration": "14 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-skew-03",
        label="Heavy skew chronic BP and diabetes Rx",
        tier="heavy_skew",
        clinic_header="COMMUNITY HEALTH DESK | TOKEN 49",
        doctor_line="Dr. S. Kulkarni, MD | BP: 134/84 mmHg",
        rx_lines=(
            "Tab Telma 40 mg OD x 30 days",
            "Tab Glycomet 500 mg BD PC x 30 days",
        ),
        expected_medications=(
            {"name": "Telma", "type": "Tablet", "dosage": "40 mg", "frequency": "once daily", "duration": "30 days"},
            {"name": "Glycomet", "type": "Tablet", "dosage": "500 mg", "frequency": "twice daily after food", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-shadow-01",
        label="Shadow glare faint print allergy Rx",
        tier="shadow_glare",
        clinic_header="CITY MEDICAL CENTER | OPD #512",
        doctor_line="Dr. M. Nair, MBBS, DNB | Date: 14-12-2026",
        rx_lines=(
            "Tab Allegra 120 mg HS x 5 days",
            "Cap Omez 20 mg OD AC x 14 days",
        ),
        expected_medications=(
            {"name": "Allegra", "type": "Tablet", "dosage": "120 mg", "frequency": "at bedtime", "duration": "5 days"},
            {"name": "Omez", "type": "Capsule", "dosage": "20 mg", "frequency": "once daily before food", "duration": "14 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-shadow-02",
        label="Shadow glare faint print thyroid and statin Rx",
        tier="shadow_glare",
        clinic_header="ENDOCRINE CLINIC | SLIP #92",
        doctor_line="Dr. N. Bose, DM | Weight: 64 kg",
        rx_lines=(
            "Tab Thyronorm 50 mcg OD x 30 days",
            "Tab Rosuvas 10 mg HS x 30 days",
        ),
        expected_medications=(
            {"name": "Thyronorm", "type": "Tablet", "dosage": "50 mcg", "frequency": "once daily", "duration": "30 days"},
            {"name": "Rosuvas", "type": "Tablet", "dosage": "10 mg", "frequency": "at bedtime", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-shadow-03",
        label="Shadow glare faint print cardiac Rx",
        tier="shadow_glare",
        clinic_header="HEART & VASCULAR CLINIC | REF #99",
        doctor_line="Dr. K. Das, DM Cardiology | Synthetic H3",
        rx_lines=(
            "Tab Ecosprin 75 mg OD PC x 30 days",
            "Tab Atorvastatin 10 mg HS x 30 days",
        ),
        expected_medications=(
            {"name": "Ecosprin", "type": "Tablet", "dosage": "75 mg", "frequency": "once daily after food", "duration": "30 days"},
            {"name": "Atorvastatin", "type": "Tablet", "dosage": "10 mg", "frequency": "at bedtime", "duration": "30 days"},
        ),
    ),
    ScanTemplate(
        case_id="scan-hard-blur-01",
        label="Unreadable severe Gaussian blur Rx",
        tier="unreadable_blur",
        clinic_header="CLINIC SLIP",
        doctor_line="Dr. X",
        rx_lines=("Tab Dolo 650 mg OD",),
        expected_medications=(),
        expected_rejection=True,
    ),
    ScanTemplate(
        case_id="scan-hard-blur-02",
        label="Unreadable near-blank overexposed Rx",
        tier="unreadable_blur",
        clinic_header="",
        doctor_line="",
        rx_lines=("",),
        expected_medications=(),
        expected_rejection=True,
    ),
    ScanTemplate(
        case_id="scan-hard-blur-03",
        label="Unreadable washed-out blur and glare",
        tier="unreadable_blur",
        clinic_header="...",
        doctor_line="",
        rx_lines=("Rx smeared",),
        expected_medications=(),
        expected_rejection=True,
    ),
)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in (
        "arial.ttf",
        "DejaVuSans.ttf",
        "LiberationSans-Regular.ttf",
        "C:/Windows/Fonts/arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def _render_base_canvas(template: ScanTemplate) -> np.ndarray:
    image = Image.new("RGB", (CANVAS_WIDTH, CANVAS_HEIGHT), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    header_font = _load_font(28)
    sub_font = _load_font(22)
    rx_label_font = _load_font(34)
    med_font = _load_font(30)

    if template.tier == "unreadable" and not template.clinic_header:
        return np.array(image, dtype=np.uint8)

    ink = (20, 24, 28) if template.tier != "unreadable" else (215, 215, 215)
    y = 65
    if template.clinic_header:
        draw.text((80, y), template.clinic_header, fill=ink, font=header_font)
        y += 48
    if template.doctor_line:
        draw.text((80, y), template.doctor_line, fill=ink, font=sub_font)
        y += 42
    if template.clinic_header or template.doctor_line:
        draw.line([(80, y), (CANVAS_WIDTH - 80, y)], fill=ink, width=2)
        y += 45

    draw.text((80, y), "Rx", fill=ink, font=rx_label_font)
    y += 65
    for idx, line in enumerate(template.rx_lines, start=1):
        if line:
            draw.text((100, y), f"{idx}. {line}", fill=ink, font=med_font)
            y += 64

    return np.array(image, dtype=np.uint8)


def _apply_phone_photo(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    angle = float(rng.uniform(-7.0, 7.0))
    if abs(angle) < 3.0:
        angle = 4.5 if angle >= 0 else -4.5

    center = (width / 2.0, height / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 0.96)
    rotated = cv2.warpAffine(image, rot_matrix, (width, height), borderValue=(238, 236, 232))

    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    jitter = rng.uniform(10.0, 32.0, size=(4, 2)).astype(np.float32)
    dst = np.float32(
        [
            [jitter[0, 0], jitter[0, 1]],
            [width - 1 - jitter[1, 0], jitter[1, 1]],
            [width - 1 - jitter[2, 0], height - 1 - jitter[2, 1]],
            [jitter[3, 0], height - 1 - jitter[3, 1]],
        ]
    )
    perspective = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(rotated, perspective, (width, height), borderValue=(235, 233, 229))

    x_grad = np.linspace(0.68, 1.0, width, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(0.84, 1.0, height, dtype=np.float32)[:, None, None]
    shaded = np.clip(warped.astype(np.float32) * (0.55 * x_grad + 0.45 * y_grad), 0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(shaded, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 45])
    if ok:
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is not None:
            return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return shaded


def _apply_degraded_scan(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (5, 5), sigmaX=1.2)
    faded = np.clip(blurred.astype(np.float32) * 0.58 + 102.0, 0, 255).astype(np.uint8)

    noise_mask = rng.random(faded.shape[:2])
    salt = noise_mask < 0.008
    pepper = (noise_mask >= 0.008) & (noise_mask < 0.016)
    faded[salt] = (248, 248, 248)
    faded[pepper] = (65, 65, 65)
    return faded


def _apply_unreadable(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    kernel_size = 31
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    smeared = cv2.filter2D(image, -1, kernel)
    washed = np.clip(smeared.astype(np.float32) * 0.25 + 188.0, 0, 255).astype(np.uint8)
    speckle = rng.normal(0.0, 8.0, size=washed.shape).astype(np.float32)
    return np.clip(washed.astype(np.float32) + speckle, 0, 255).astype(np.uint8)


def _apply_heavy_skew(image: np.ndarray, rng: np.random.Generator, index: int) -> np.ndarray:
    height, width = image.shape[:2]
    magnitude = float(rng.uniform(13.0, 19.0))
    angle = magnitude if index % 2 == 0 else -magnitude
    center = (width / 2.0, height / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 0.80)
    rotated = cv2.warpAffine(image, rot_matrix, (width, height), borderValue=(245, 243, 239))

    src = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    jitter = rng.uniform(12.0, 34.0, size=(4, 2)).astype(np.float32)
    dst = np.float32(
        [
            [jitter[0, 0], jitter[0, 1]],
            [width - 1 - jitter[1, 0], jitter[1, 1]],
            [width - 1 - jitter[2, 0], height - 1 - jitter[2, 1]],
            [jitter[3, 0], height - 1 - jitter[3, 1]],
        ]
    )
    perspective = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(rotated, perspective, (width, height), borderValue=(242, 240, 236))


def _apply_shadow_glare(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    height, width = image.shape[:2]
    # Reduce ink contrast first (faint print), then apply strong directional shadow gradient + JPEG quality=35.
    faint = np.clip(image.astype(np.float32) * 0.45 + 135.0, 0, 255)
    x_grad = np.linspace(0.28, 1.0, width, dtype=np.float32)[None, :, None]
    y_grad = np.linspace(0.45, 1.0, height, dtype=np.float32)[:, None, None]
    shadow = 0.62 * x_grad + 0.38 * y_grad
    shaded = np.clip(faint * shadow, 0, 255).astype(np.uint8)

    bgr = cv2.cvtColor(shaded, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 35])
    if ok:
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if decoded is not None:
            return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
    return shaded


def _apply_unreadable_blur(image: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (41, 41), sigmaX=12.0)
    washed = np.clip(blurred.astype(np.float32) * 0.22 + 198.0, 0, 255).astype(np.uint8)
    speckle = rng.normal(0.0, 2.0, size=washed.shape).astype(np.float32)
    return np.clip(washed.astype(np.float32) + speckle, 0, 255).astype(np.uint8)


def render_scan_image(template: ScanTemplate, seed: int, index: int) -> np.ndarray:
    rng = np.random.default_rng(seed + index * 101)
    canvas = _render_base_canvas(template)
    if template.tier == "clean_printed":
        return canvas
    if template.tier == "phone_photo":
        return _apply_phone_photo(canvas, rng)
    if template.tier == "degraded_scan":
        return _apply_degraded_scan(canvas, rng)
    if template.tier == "unreadable":
        return _apply_unreadable(canvas, rng)
    if template.tier == "heavy_skew":
        return _apply_heavy_skew(canvas, rng, index)
    if template.tier == "shadow_glare":
        return _apply_shadow_glare(canvas, rng)
    if template.tier == "unreadable_blur":
        return _apply_unreadable_blur(canvas, rng)
    raise ValueError(f"Unknown scan tier: {template.tier}")


def generate_eval_scans(output_dir: Path, seed: int = 42, *, tier: str = "standard") -> Path:
    """Render deterministic synthetic prescription scan images and return manifest path."""
    if tier == "standard":
        templates = SCAN_TEMPLATES
        dataset_name = "simpliscribe-eval-scans-v1"
    elif tier == "hard":
        templates = HARD_SCAN_TEMPLATES
        dataset_name = "simpliscribe-eval-scans-hard-v1"
    else:
        raise ValueError(f"Unsupported scan tier: {tier}")

    output_dir.mkdir(parents=True, exist_ok=True)
    cases: list[dict[str, Any]] = []
    for index, template in enumerate(templates):
        image_array = render_scan_image(template, seed=seed, index=index)
        filename = f"{template.case_id}.png"
        image_path = output_dir / filename
        Image.fromarray(image_array).save(image_path, format="PNG")
        case_entry: dict[str, Any] = {
            "id": template.case_id,
            "label": template.label,
            "tags": [template.tier],
            "file_path": filename,
            "expected_medications": list(template.expected_medications),
        }
        if template.expected_rejection:
            case_entry["expected_rejection"] = True
        cases.append(case_entry)

    manifest = {
        "schema_version": "1.0",
        "dataset": dataset_name,
        "seed": seed,
        "cases": cases,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic degraded-scan evaluation PNGs.")
    parser.add_argument("--output-dir", default="", help="Directory for rendered PNGs and manifest.json.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    parser.add_argument("--tier", choices=["standard", "hard"], default="standard", help="Benchmark scan tier to generate.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir) if args.output_dir else (
        DEFAULT_HARD_OUTPUT_DIR if args.tier == "hard" else DEFAULT_OUTPUT_DIR
    )
    manifest_path = generate_eval_scans(output_dir, seed=args.seed, tier=args.tier)
    count = len(HARD_SCAN_TEMPLATES) if args.tier == "hard" else len(SCAN_TEMPLATES)
    print(f"Generated {count} synthetic scan cases ({args.tier}) at {manifest_path}")


if __name__ == "__main__":
    main()
