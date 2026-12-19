"""Compare OCR-only vs. VLM consensus modes on a local non-PHI handwriting manifest."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from simpliscribe import benchmark  # noqa: E402
from simpliscribe.consensus import normalize_consensus_mode  # noqa: E402
from simpliscribe.image_preprocess import UnusablePrescriptionError  # noqa: E402
from simpliscribe.vision_client import extract_medications_with_vision  # noqa: E402

DEFAULT_MODES = ("ocr_only", "vlm_fallback", "dual_consensus")


def _build_vision_extractor(
    *,
    vision_api_base: str,
    vision_model: str,
    vision_api_key: str,
    timeout_seconds: float | None = None,
) -> Callable[..., Any]:
    """Bind endpoint/model credentials to `extract_medications_with_vision`."""

    def _extract(**kwargs: Any) -> Any:
        return extract_medications_with_vision(
            file_path=kwargs.get("file_path"),
            image_bgr=kwargs.get("image_bgr"),
            api_url=vision_api_base,
            api_key=vision_api_key,
            model=vision_model,
            timeout_seconds=timeout_seconds,
        )

    return _extract


@contextlib.contextmanager
def _track_quality_gate_rejections():
    """Observe `UnusablePrescriptionError` during benchmark runs without altering scoring."""
    rejected_sources: set[str] = set()
    orig_result = benchmark.extract_ocr_result
    orig_text = benchmark.extract_ocr_text

    def _wrap_result(path: Path, *args: Any, **kwargs: Any) -> Any:
        try:
            return orig_result(path, *args, **kwargs)
        except UnusablePrescriptionError:
            rejected_sources.add(str(Path(path).resolve()))
            raise

    def _wrap_text(path: Path, *args: Any, **kwargs: Any) -> str:
        try:
            return orig_text(path, *args, **kwargs)
        except UnusablePrescriptionError:
            rejected_sources.add(str(Path(path).resolve()))
            raise

    benchmark.extract_ocr_result = _wrap_result
    benchmark.extract_ocr_text = _wrap_text
    try:
        yield rejected_sources
    finally:
        benchmark.extract_ocr_result = orig_result
        benchmark.extract_ocr_text = orig_text


def _annotate_quality_gate_rejections(
    result: dict[str, Any],
    *,
    dataset_dir: Path,
    rejected_sources: set[str],
) -> None:
    cases = result.get("cases") or []
    gate_rejected_count = 0
    for case in cases:
        source_path = str(case.get("source_path") or "").strip()
        resolved = ""
        if source_path:
            candidate = Path(source_path)
            resolved = str(candidate.resolve() if candidate.is_absolute() else (dataset_dir / candidate).resolve())
        gate_rejected = bool(case.get("rejected")) or (bool(resolved) and resolved in rejected_sources)
        case["quality_gate_rejected"] = gate_rejected
        if gate_rejected:
            gate_rejected_count += 1
    metrics = result.setdefault("metrics", {})
    metrics["quality_gate_rejection_rate"] = (
        round(gate_rejected_count / len(cases), 4) if cases else 0.0
    )


def _summarize_mode(mode: str, result: dict[str, Any]) -> dict[str, Any]:
    metrics = result.get("metrics") or {}
    det = metrics.get("medication_detection") or {}
    latency = metrics.get("latency_ms") or {}
    return {
        "mode": mode,
        "case_count": int(result.get("case_count") or 0),
        "precision": det.get("precision"),
        "recall": det.get("recall"),
        "f1": det.get("f1"),
        "hallucination_rate": det.get("hallucination_rate"),
        "lasa_false_positive_rate": metrics.get("lasa_false_positive_rate"),
        "quality_gate_rejection_rate": metrics.get("quality_gate_rejection_rate"),
        "unreadable_rejection_rate": metrics.get("unreadable_rejection_rate"),
        "p50_ms": latency.get("p50_ms"),
        "p95_ms": latency.get("p95_ms"),
    }


def _case_drug_sets(case_result: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """Return `(matched_expected_map, hallucinated_actual_map)` keyed by normalized drug name."""
    expected_names: dict[str, str] = {}
    for fr in case_result.get("field_results") or []:
        if fr.get("field") != "name":
            continue
        exp_raw = str(fr.get("expected") or "").strip()
        exp_norm = benchmark.normalize_for_score(exp_raw)
        if exp_norm and exp_norm not in expected_names:
            expected_names[exp_norm] = exp_raw

    actual_names: dict[str, str] = {}
    for med in case_result.get("actual") or []:
        act_raw = str(med.get("name") or "").strip()
        act_norm = benchmark.normalize_for_score(act_raw)
        if act_norm and act_norm not in actual_names:
            actual_names[act_norm] = act_raw

    # Pair strictly by normalized drug name so row ordering/alignment cannot fabricate rescues or drops.
    matched = {norm: expected_names[norm] for norm in expected_names if norm in actual_names}
    hallucinated = {norm: actual_names[norm] for norm in actual_names if norm not in expected_names}
    return matched, hallucinated


def collect_vlm_disagreements(
    results_by_mode: dict[str, dict[str, Any]],
    *,
    baseline_mode: str = "ocr_only",
) -> list[dict[str, Any]]:
    """Build per-drug disagreement records comparing VLM modes against `ocr_only`."""
    baseline = results_by_mode.get(baseline_mode)
    if not baseline:
        return []
    baseline_cases = {str(c.get("id") or ""): c for c in baseline.get("cases") or []}

    disagreements: list[dict[str, Any]] = []
    for mode, result in results_by_mode.items():
        if mode == baseline_mode:
            continue
        for case in result.get("cases") or []:
            case_id = str(case.get("id") or "")
            base_case = baseline_cases.get(case_id)
            if base_case is None:
                continue
            base_matched, base_halluc = _case_drug_sets(base_case)
            vlm_matched, vlm_halluc = _case_drug_sets(case)

            for norm_name in sorted(set(vlm_matched) - set(base_matched)):
                disagreements.append({
                    "case_id": case_id,
                    "label": str(case.get("label") or case_id),
                    "mode": mode,
                    "outcome": "rescued",
                    "drug": vlm_matched[norm_name],
                    "ocr_only_detected": False,
                    "vlm_mode_detected": True,
                })
            for norm_name in sorted(set(vlm_halluc) - set(base_halluc)):
                disagreements.append({
                    "case_id": case_id,
                    "label": str(case.get("label") or case_id),
                    "mode": mode,
                    "outcome": "hallucinated",
                    "drug": vlm_halluc[norm_name],
                    "ocr_only_detected": False,
                    "vlm_mode_detected": True,
                })
            for norm_name in sorted(set(base_matched) - set(vlm_matched)):
                disagreements.append({
                    "case_id": case_id,
                    "label": str(case.get("label") or case_id),
                    "mode": mode,
                    "outcome": "dropped",
                    "drug": base_matched[norm_name],
                    "ocr_only_detected": True,
                    "vlm_mode_detected": False,
                })
    return disagreements


def evaluate_modes(
    *,
    dataset_dir: Path,
    manifest_path: Path | None = None,
    vision_api_base: str = "",
    vision_model: str = "",
    vision_api_key: str = "",
    modes: Sequence[str] = DEFAULT_MODES,
    limit: int | None = None,
    timeout_seconds: float | None = None,
    vision_extractor: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run all requested consensus modes on the manifest and return metrics + diff table."""
    resolved_manifest = manifest_path or (dataset_dir / "manifest.json")
    metadata, cases = benchmark.load_case_bundle(resolved_manifest, limit=limit)
    normalized_modes = [normalize_consensus_mode(m) for m in modes]

    bound_extractor = vision_extractor or _build_vision_extractor(
        vision_api_base=vision_api_base,
        vision_model=vision_model,
        vision_api_key=vision_api_key,
        timeout_seconds=timeout_seconds,
    )

    results_by_mode: dict[str, dict[str, Any]] = {}
    mode_summaries: list[dict[str, Any]] = []
    for mode in normalized_modes:
        extractor = None if mode == "ocr_only" else bound_extractor
        with _track_quality_gate_rejections() as rejected_sources:
            run_result = benchmark.run_benchmark(
                cases,
                base_dir=dataset_dir,
                metadata=metadata,
                consensus_mode=mode,
                provider_label=vision_model or "vision",
                vision_extractor=extractor,
            )
        _annotate_quality_gate_rejections(
            run_result,
            dataset_dir=dataset_dir,
            rejected_sources=rejected_sources,
        )
        results_by_mode[mode] = run_result
        mode_summaries.append(_summarize_mode(mode, run_result))

    disagreements = collect_vlm_disagreements(results_by_mode)
    return {
        "schema_version": "1.0",
        "dataset_dir": str(dataset_dir),
        "manifest": str(resolved_manifest),
        "vision_model": vision_model,
        "modes": normalized_modes,
        "summaries": mode_summaries,
        "disagreements": disagreements,
        "results_by_mode": results_by_mode,
    }


def _fmt(value: float | None, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_comparison_report(report: dict[str, Any]) -> str:
    """Render a terminal-friendly table of mode metrics and VLM disagreements."""
    lines = [
        "=== Real Handwriting VLM Evaluation ===",
        f"Manifest: {report.get('manifest')} | Vision model: {report.get('vision_model') or 'unconfigured'}",
        "",
        "| Mode | Cases | F1 | Halluc | LASA FP | QGate Rej | p50 ms | p95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.get("summaries") or []:
        lines.append(
            f"| {row['mode']} | {row['case_count']} | {_fmt(row['f1'])} | "
            f"{_fmt(row['hallucination_rate'])} | {_fmt(row['lasa_false_positive_rate'])} | "
            f"{_fmt(row['quality_gate_rejection_rate'])} | {_fmt(row['p50_ms'], 2)} | {_fmt(row['p95_ms'], 2)} |"
        )

    diffs = report.get("disagreements") or []
    lines.append("")
    if not diffs:
        lines.append("Disagreements vs ocr_only: none")
    else:
        lines.append("=== Disagreements vs ocr_only ===")
        lines.append("| Case ID | Mode | Outcome | Drug |")
        lines.append("| --- | --- | --- | --- |")
        for diff in diffs:
            lines.append(f"| {diff['case_id']} | {diff['mode']} | {diff['outcome']} | {diff['drug']} |")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark RapidOCR vs. VLM consensus on local handwriting scans.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("tmp/real_handwriting"))
    parser.add_argument("--manifest", type=Path, default=None, help="Defaults to <dataset-dir>/manifest.json")
    parser.add_argument(
        "--vision-api-base",
        default=os.environ.get("VISION_API_BASE") or os.environ.get("VISION_API_URL", ""),
    )
    parser.add_argument("--vision-model", default=os.environ.get("VISION_MODEL", ""))
    parser.add_argument("--vision-api-key", default=os.environ.get("VISION_API_KEY", ""))
    parser.add_argument("--modes", default=",".join(DEFAULT_MODES))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--timeout-seconds", type=float, default=None)
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    selected_modes = [m.strip() for m in str(args.modes).split(",") if m.strip()]
    report = evaluate_modes(
        dataset_dir=args.dataset_dir,
        manifest_path=args.manifest,
        vision_api_base=args.vision_api_base,
        vision_model=args.vision_model,
        vision_api_key=args.vision_api_key,
        modes=selected_modes or DEFAULT_MODES,
        limit=args.limit,
        timeout_seconds=args.timeout_seconds,
    )
    print(format_comparison_report(report))

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
