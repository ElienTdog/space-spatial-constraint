#!/usr/bin/env python3
"""End-to-end spatial constraints pipeline: Depth Anything -> YOLO -> geometry."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from depth_anything_runner import DEFAULT_DEPTH_ANYTHING_ROOT, run_depth_anything
from extract_spatial_constraints import extract_constraints, make_json_safe, save_json
from semantic_depth_vp_fitter import (
    build_anchor_slice_frame,
    read_json as read_semantic_json,
    run as run_semantic_depth_vp,
)
from semantic_layout_runner import DEFAULT_MODEL_DIR as DEFAULT_SEMANTIC_MODEL_DIR, run_layout_validation
from yolo_anchor_detector import (
    DEFAULT_CLIP_ROOT,
    DEFAULT_MODEL_PATH,
    DEFAULT_YOLO_WORLD_MODEL_PATH,
    SIGN_MODES,
    SIGN_STANDARD,
    ANCHOR_SELECTION_MODES,
    DEFAULT_MAX_CALIBRATION_ANCHORS,
    DEFAULT_SIGN_MIN_PIXEL_HEIGHT,
    detect_yolo_anchors,
)


STRUCTURE_FRAME_METHODS = ("auto", "semantic-depth-vp", "legacy", "none")
SEMANTIC_DEPTH_VP_METHODS = {"auto", "semantic-depth-vp"}


def failure_payload(
    space_type: str,
    failure_reason: str,
    error: str,
    artifacts: Optional[Dict[str, Any]] = None,
    depth_report: Optional[Dict[str, Any]] = None,
    yolo_report: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "success": False,
        "space_type": space_type,
        "failure_reasons": [failure_reason],
        "error": error,
        "artifacts": artifacts or {},
        "depth_report": depth_report,
        "yolo_report": yolo_report,
        "manual_review_needed": True,
    }


def add_warning(result: Dict[str, Any], warning: str) -> None:
    warnings = result.setdefault("warnings", [])
    if warning not in warnings:
        warnings.append(warning)


def clear_non_positive_dimensions(result: Dict[str, Any]) -> None:
    dimensions = result.get("dimensions")
    confidence = result.get("confidence")
    if not isinstance(dimensions, dict) or not isinstance(confidence, dict):
        return
    for name in ("width", "height", "visible_depth"):
        value = dimensions.get(name)
        if value is not None and float(value) <= 0.0:
            dimensions[name] = None
            confidence[name] = 0.0
            add_warning(result, f"{name}_unavailable_non_positive_estimate")


def reset_generated_dir(path: Path, output_root: Path) -> None:
    if not path.exists():
        return
    resolved_path = path.resolve()
    resolved_root = output_root.resolve()
    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise ValueError(f"refuse_to_remove_unexpected_path:{path}")
    shutil.rmtree(path)


def calibrated_metric_depth(depth_path: Path, calibration: Dict[str, Any]) -> np.ndarray:
    if "scale_factor" not in calibration or "offset" not in calibration:
        raise ValueError("calibration_scale_or_offset_missing")
    depth = np.load(depth_path).astype(np.float32, copy=False)
    return float(calibration["scale_factor"]) * depth + float(calibration["offset"])


def run_semantic_depth_vp_stage(
    result: Dict[str, Any],
    args: argparse.Namespace,
    image_path: Path,
    depth_path: Path,
    references_path: Path,
    output_dir: Path,
    results_dir: Path,
) -> Dict[str, Any]:
    semantic_layout_dir = output_dir / "semantic_layout"
    semantic_vp_dir = output_dir / "semantic_depth_vp"
    anchor_slice_overlay = results_dir / "semantic_depth_vp_projective_anchor_slice.png"
    result.setdefault("artifacts", {}).update({
        "semantic_layout_dir": str(semantic_layout_dir),
        "semantic_depth_vp_dir": str(semantic_vp_dir),
        "semantic_depth_vp_lines": str(semantic_vp_dir / "semantic_depth_vp_lines.json"),
        "semantic_depth_vp_report": str(semantic_vp_dir / "semantic_depth_vp_report.json"),
        "semantic_depth_vp_refinement_dir": str(semantic_vp_dir / "refinement"),
        "semantic_depth_vp_final_overview": str(semantic_vp_dir / "final_spatial_overview.png"),
        "semantic_depth_vp_final_overview_json": str(semantic_vp_dir / "final_spatial_overview.json"),
        "semantic_depth_vp_projective_anchor_slice": str(anchor_slice_overlay),
        "semantic_depth_vp_projective_anchor_slice_extended": str(anchor_slice_overlay.with_name(f"{anchor_slice_overlay.stem}.extended{anchor_slice_overlay.suffix}")),
    })

    semantic_frame: Dict[str, Any] = {
        "success": False,
        "method": "semantic_depth_vp_fitted",
        "semantic_long_side": int(args.semantic_long_side),
        "semantic_layout_run_dir": str(semantic_layout_dir),
        "run_dir": str(semantic_vp_dir),
        "eligible_for_dimensions": False,
        "used_for_dimensions": False,
    }

    calibration = result.get("calibration") or {}
    if "scale_factor" not in calibration:
        semantic_frame["failure_reasons"] = ["semantic_depth_vp_skipped_without_metric_calibration"]
        result["semantic_depth_vp_structure_frame"] = semantic_frame
        add_warning(result, "semantic_depth_vp_skipped_without_metric_calibration")
        return result

    try:
        reset_generated_dir(semantic_layout_dir, output_dir)
        reset_generated_dir(semantic_vp_dir, output_dir)
        model_dir = Path(args.semantic_model_dir)
        layout_report = run_layout_validation(
            image_path=image_path,
            model_dir=model_dir,
            output_dir=semantic_layout_dir,
            device="cpu",
            long_side=int(args.semantic_long_side),
        )
        vp_report = run_semantic_depth_vp(
            image_path=image_path,
            semantic_run_dir=semantic_layout_dir,
            depth_path=depth_path,
            person_references=references_path,
            output_dir=semantic_vp_dir,
            model_dir=model_dir,
            structure_refinement_loop=bool(args.structure_refinement_loop),
            refinement_max_iterations=int(args.refinement_max_iterations),
        )
        lines = read_semantic_json(semantic_vp_dir / "semantic_depth_vp_lines.json").get("lines", [])
        overview = read_semantic_json(semantic_vp_dir / "final_spatial_overview.json")
        metric_depth = calibrated_metric_depth(depth_path, calibration)
        slice_frame = None
        semantic_eligible = bool(
            vp_report.get("eligible_for_dimensions")
            and overview.get("status") == "accepted_for_dimensions"
            and not overview.get("best_available")
        )
        if semantic_eligible:
            slice_frame = build_anchor_slice_frame(
                image_path=image_path,
                lines=lines,
                references_path=references_path,
                metric_depth=metric_depth,
                camera=result["camera_model"],
                fallback_dimensions=result.get("dimensions"),
                overlay_path=anchor_slice_overlay,
                slice_anchor_name=args.slice_anchor_name,
            )
        else:
            if overview.get("best_available"):
                add_warning(result, "semantic_depth_vp_best_available_is_diagnostic_only")
            add_warning(result, "semantic_depth_vp_quality_gate_failed_fallback_to_legacy_or_depth_slice")

        semantic_frame.update({
            "success": bool(vp_report.get("success")),
            "semantic_layout": {
                "surface_validation_usable": layout_report.get("surface_validation_usable"),
                "runtime": layout_report.get("runtime"),
                "warnings": layout_report.get("warnings", []),
            },
            "vanishing_point": vp_report.get("vanishing_point"),
            "counts": vp_report.get("counts"),
            "quality_gate": vp_report.get("quality_gate"),
            "refinement": vp_report.get("refinement"),
            "eligible_for_dimensions": semantic_eligible,
            "warnings": vp_report.get("warnings", []),
            "lines": lines,
            "anchor_slice": slice_frame,
        })
        result["semantic_depth_vp_structure_frame"] = semantic_frame

        for warning in vp_report.get("warnings", []):
            add_warning(result, warning)

        if slice_frame and slice_frame.get("success"):
            semantic_frame["used_for_dimensions"] = True
            result["dimensions"] = slice_frame["dimensions"]
            result["spatial_frame"] = semantic_frame
            result["structure_lines_used"] = [line for line in lines if line.get("status") == "accepted"]
            result["structure_lines_rejected"] = [line for line in lines if line.get("status") != "accepted"]
            semantic_width_confidence = 0.50 if (vp_report.get("warnings") or slice_frame.get("warnings")) else 0.65
            result.setdefault("confidence", {})["width"] = semantic_width_confidence
            for warning in slice_frame.get("warnings", []):
                add_warning(result, warning)
        elif semantic_eligible:
            semantic_frame["failure_reasons"] = (slice_frame or {}).get("failure_reasons", ["semantic_depth_vp_projective_anchor_slice_failed"])
            add_warning(result, "semantic_depth_vp_projective_anchor_slice_failed_fallback_to_legacy_or_depth_slice")

    except Exception as exc:
        semantic_frame["failure_reasons"] = ["semantic_depth_vp_stage_failed"]
        semantic_frame["error"] = str(exc)
        result["semantic_depth_vp_structure_frame"] = semantic_frame
        add_warning(result, "semantic_depth_vp_stage_failed_fallback_to_legacy_or_depth_slice")

    clear_non_positive_dimensions(result)
    result["manual_review_needed"] = bool(result.get("warnings") or not result.get("success"))
    return result


def run_auto_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    depth_dir = output_dir / "depth"
    detections_dir = output_dir / "detections"
    references_dir = output_dir / "references"
    results_dir = output_dir / "results"
    structure_frame_method = "none" if not args.use_structure_frame else args.structure_frame_method

    depth_path = depth_dir / "depth_raw.npy"
    depth_vis_path = depth_dir / "depth_vis.png"
    raw_yolo_path = detections_dir / "yolo_raw_detections.json"
    yolo_vis_path = detections_dir / "yolo_detection_boxes.png"
    references_path = references_dir / "references_yolo.json"
    constraints_path = results_dir / "spatial_constraints.json"

    artifacts = {
        "depth_raw": str(depth_path),
        "depth_vis": str(depth_vis_path),
        "yolo_raw_detections": str(raw_yolo_path),
        "yolo_detection_boxes": str(yolo_vis_path),
        "references_yolo": str(references_path),
        "spatial_constraints": str(constraints_path),
    }
    for stage_dir in (depth_dir, detections_dir, references_dir, results_dir):
        stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        depth_report = run_depth_anything(
            image_path=image_path,
            output_depth=depth_path,
            output_vis=depth_vis_path,
            root=Path(args.depth_anything_root),
            encoder=args.depth_encoder,
            input_size=args.depth_input_size,
        )
    except Exception as exc:
        payload = failure_payload(args.space_type, "depth_anything_failed", str(exc), artifacts)
        save_json(constraints_path, payload)
        return payload

    try:
        yolo_report = detect_yolo_anchors(
            image_path=image_path,
            output_json=references_path,
            output_vis=yolo_vis_path,
            raw_json=raw_yolo_path,
            model_path=Path(args.yolo_model),
            confidence=args.yolo_confidence,
            min_pixel_height=args.yolo_min_pixel_height,
            max_per_class=args.max_per_class,
            image_size=args.yolo_imgsz,
            sign_mode=args.sign_mode,
            yolo_world_model_path=Path(args.yolo_world_model),
            sign_confidence=args.sign_confidence,
            sign_image_size=args.sign_imgsz,
            clip_root=Path(args.clip_root) if args.clip_root else None,
            sign_real_height=args.sign_real_height,
            clip_cache_root=Path(args.clip_cache_root) if args.clip_cache_root else None,
            anchor_selection=args.anchor_selection,
            max_calibration_anchors=args.max_calibration_anchors,
            sign_min_pixel_height=args.sign_min_pixel_height,
        )
    except RuntimeError as exc:
        reason = "yolo_import_failed" if "yolo_import_failed" in str(exc) else "yolo_failed"
        payload = failure_payload(args.space_type, reason, str(exc), artifacts, depth_report=depth_report)
        save_json(constraints_path, payload)
        return payload
    except FileNotFoundError as exc:
        reason = "yolo_model_not_found" if "yolo_model_not_found" in str(exc) else "file_not_found"
        payload = failure_payload(args.space_type, reason, str(exc), artifacts, depth_report=depth_report)
        save_json(constraints_path, payload)
        return payload
    except Exception as exc:
        payload = failure_payload(args.space_type, "yolo_failed", str(exc), artifacts, depth_report=depth_report)
        save_json(constraints_path, payload)
        return payload

    if yolo_report["kept_count"] < 2 and not args.measurement_hints:
        payload = failure_payload(
            args.space_type,
            "not_enough_yolo_references",
            f"YOLO kept {yolo_report['kept_count']} usable references; at least 2 are required.",
            artifacts,
            depth_report=depth_report,
            yolo_report=yolo_report,
        )
        save_json(constraints_path, payload)
        return payload

    constraints_args = argparse.Namespace(
        image=str(image_path),
        depth=str(depth_path),
        references=str(references_path),
        output=str(constraints_path),
        space_type=args.space_type,
        fov_degrees=args.fov_degrees,
        fx=args.fx,
        fy=args.fy,
        min_pixel_height=args.min_pixel_height,
        max_per_class=args.max_per_class,
        max_negative_depth_ratio=args.max_negative_depth_ratio,
        measurement_hints=args.measurement_hints,
        use_structure_frame=structure_frame_method in {"auto", "legacy"},
        structure_line_min_length_ratio=args.structure_line_min_length_ratio,
    )
    result = extract_constraints(constraints_args)
    result["structure_frame_method"] = structure_frame_method
    result["artifacts"] = {**result.get("artifacts", {}), **artifacts}
    result["depth_report"] = depth_report
    result["yolo_report"] = {
        "raw_detection_count": yolo_report["raw_detection_count"],
        "kept_count": yolo_report["kept_count"],
        "params": yolo_report["params"],
    }
    if not result.get("success"):
        result.setdefault("failure_reasons", []).append("calibration_failed")

    if structure_frame_method in SEMANTIC_DEPTH_VP_METHODS:
        result = run_semantic_depth_vp_stage(
            result=result,
            args=args,
            image_path=image_path,
            depth_path=depth_path,
            references_path=references_path,
            output_dir=output_dir,
            results_dir=results_dir,
        )

    clear_non_positive_dimensions(result)
    save_json(constraints_path, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run automatic spatial constraints extraction.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--space-type", default="unknown_indoor_space")
    parser.add_argument("--fx", type=float, default=None)
    parser.add_argument("--fy", type=float, default=None)
    parser.add_argument("--fov-degrees", type=float, default=65.0)
    parser.add_argument("--depth-anything-root", default=str(DEFAULT_DEPTH_ANYTHING_ROOT))
    parser.add_argument("--depth-encoder", default="vitb")
    parser.add_argument("--depth-input-size", type=int, default=518)
    parser.add_argument("--yolo-model", default=str(DEFAULT_MODEL_PATH))
    parser.add_argument("--yolo-confidence", type=float, default=0.20)
    parser.add_argument("--yolo-min-pixel-height", type=float, default=30.0)
    parser.add_argument("--yolo-imgsz", type=int, default=1280)
    parser.add_argument("--sign-mode", choices=sorted(SIGN_MODES), default="auto")
    parser.add_argument("--yolo-world-model", default=str(DEFAULT_YOLO_WORLD_MODEL_PATH))
    parser.add_argument("--sign-confidence", type=float, default=0.05)
    parser.add_argument("--sign-imgsz", type=int, default=1280)
    parser.add_argument("--clip-root", default=str(DEFAULT_CLIP_ROOT))
    parser.add_argument("--clip-cache-root", default=None)
    parser.add_argument("--sign-real-height", type=float, default=float(SIGN_STANDARD["real_height"]))
    parser.add_argument("--anchor-selection", choices=sorted(ANCHOR_SELECTION_MODES), default="curated")
    parser.add_argument("--max-calibration-anchors", type=int, default=DEFAULT_MAX_CALIBRATION_ANCHORS)
    parser.add_argument("--sign-min-pixel-height", type=float, default=DEFAULT_SIGN_MIN_PIXEL_HEIGHT)
    parser.add_argument("--min-pixel-height", type=float, default=10.0)
    parser.add_argument("--max-per-class", type=int, default=6)
    parser.add_argument("--max-negative-depth-ratio", type=float, default=0.25)
    parser.add_argument("--measurement-hints", default=None)
    parser.add_argument(
        "--no-structure-frame",
        dest="use_structure_frame",
        action="store_false",
        help="Disable all structure-frame attempts, including semantic-depth VP",
    )
    parser.set_defaults(use_structure_frame=True)
    parser.add_argument("--structure-frame-method", choices=STRUCTURE_FRAME_METHODS, default="auto")
    parser.add_argument("--structure-line-min-length-ratio", type=float, default=0.06)
    parser.add_argument("--semantic-model-dir", default=str(DEFAULT_SEMANTIC_MODEL_DIR))
    parser.add_argument("--semantic-long-side", type=int, default=1024)
    parser.add_argument("--structure-refinement-loop", action="store_true", help="Retry failed semantic structure roles with local evidence; disabled by default.")
    parser.add_argument("--refinement-max-iterations", type=int, default=3)
    parser.add_argument("--slice-anchor-name", default=None, help="Optional reference name, e.g. yolo_person_5, for the projective person-anchor slice.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = run_auto_pipeline(args)
    print(json.dumps(make_json_safe({
        "success": result.get("success", False),
        "output": str(Path(args.output_dir) / "results" / "spatial_constraints.json"),
        "failure_reasons": result.get("failure_reasons", []),
        "references_used": len(result.get("references_used", [])),
        "artifacts": result.get("artifacts", {}),
    }), ensure_ascii=False, indent=2))
    return 0 if result.get("success") else 2


if __name__ == "__main__":
    raise SystemExit(main())
