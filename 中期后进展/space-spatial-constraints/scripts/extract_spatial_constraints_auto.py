#!/usr/bin/env python3
"""End-to-end spatial constraints pipeline: Depth Anything -> YOLO -> geometry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from depth_anything_runner import DEFAULT_DEPTH_ANYTHING_ROOT, run_depth_anything
from extract_spatial_constraints import extract_constraints, make_json_safe, save_json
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


def run_auto_pipeline(args: argparse.Namespace) -> Dict[str, Any]:
    image_path = Path(args.image)
    output_dir = Path(args.output_dir)
    depth_dir = output_dir / "depth"
    detections_dir = output_dir / "detections"
    references_dir = output_dir / "references"
    results_dir = output_dir / "results"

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
        use_structure_frame=args.use_structure_frame,
        structure_line_min_length_ratio=args.structure_line_min_length_ratio,
    )
    result = extract_constraints(constraints_args)
    result["artifacts"] = {**result.get("artifacts", {}), **artifacts}
    result["depth_report"] = depth_report
    result["yolo_report"] = {
        "raw_detection_count": yolo_report["raw_detection_count"],
        "kept_count": yolo_report["kept_count"],
        "params": yolo_report["params"],
    }
    if not result.get("success"):
        result.setdefault("failure_reasons", []).append("calibration_failed")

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
        help="Disable the default OpenCV structure-line spatial frame attempt",
    )
    parser.set_defaults(use_structure_frame=True)
    parser.add_argument("--structure-line-min-length-ratio", type=float, default=0.06)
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
