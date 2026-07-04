#!/usr/bin/env python3
"""Extract spatial constraints from an image, relative depth map, and anchors."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from spatial_measurement_core import (
    CameraModel,
    deduplicate_dict_references,
    distance_from_reference_height,
    reference_depth_from_bbox,
    robust_depth_calibration,
    structure_slice_dimensions,
)
from spatial_frame import estimate_spatial_frame_dimensions
from measurement_hints import (
    apply_space_height_hints,
    calibration_source_counts,
    empty_measurement_hint_report,
    evaluate_segment_length_hints,
    prepare_measurement_hints,
)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(make_json_safe(payload), f, ensure_ascii=False, indent=2)


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_camera_model(
    width: int,
    height: int,
    fx: Optional[float],
    fy: Optional[float],
    fov_degrees: float,
) -> CameraModel:
    if fx is not None:
        return CameraModel(
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fy if fy is not None else fx),
            cx=width / 2,
            cy=height / 2,
            source="provided_fx_fy" if fy is not None else "provided_fx_assume_fy_equals_fx",
            fov_degrees=None,
        )
    return CameraModel.from_image(width, height, fov_degrees=fov_degrees)


def read_image_size(path: Path) -> tuple[int, int]:
    try:
        import cv2

        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is not None:
            height, width = image.shape[:2]
            return int(width), int(height)
    except Exception:
        pass

    from PIL import Image

    with Image.open(path) as image:
        return image.size


def normalize_references(raw: Any) -> List[Dict[str, Any]]:
    if isinstance(raw, dict):
        if "references" in raw:
            raw_refs = raw["references"]
        elif "kept" in raw:
            raw_refs = raw["kept"]
        else:
            raw_refs = [raw]
    elif isinstance(raw, list):
        raw_refs = raw
    else:
        raise ValueError("references JSON must be a list or object")

    refs: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw_refs):
        ref = dict(item)
        bbox = ref.get("bbox")
        if not bbox or len(bbox) != 4:
            ref["rejected_reason"] = "missing_bbox"
            refs.append(ref)
            continue

        ref.setdefault("class", ref.get("name_en") or ref.get("name") or f"reference_{idx}")
        ref.setdefault("confidence", ref.get("size_confidence", ref.get("quality_score", 1.0)))

        if "real_height" not in ref:
            standard = ref.get("standard_size") or {}
            if "height" in standard:
                ref["real_height"] = standard["height"]
            elif "height" in ref:
                ref["real_height"] = ref["height"]

        x1, y1, x2, y2 = [float(v) for v in bbox]
        ref.setdefault("pixel_height", float(y2 - y1))
        ref.setdefault("pixel_width", float(x2 - x1))
        refs.append(ref)

    return refs


def prepare_calibration_references(
    references: List[Dict[str, Any]],
    depth_map: np.ndarray,
    camera: CameraModel,
    min_pixel_height: float,
    max_per_class: int,
) -> Dict[str, Any]:
    pre_rejected = []
    candidates = []

    for ref in references:
        if ref.get("rejected_reason"):
            pre_rejected.append(ref)
            continue
        if "real_height" not in ref or ref.get("real_height", 0) <= 0:
            pre_rejected.append({**ref, "rejected_reason": "missing_real_height"})
            continue
        if ref.get("pixel_height", 0) < min_pixel_height:
            pre_rejected.append({**ref, "rejected_reason": "pixel_height_too_small"})
            continue
        candidates.append(ref)

    kept, dedup_rejected = deduplicate_dict_references(
        candidates,
        iou_threshold=0.3,
        max_per_class=max_per_class,
    )

    calibration_refs = []
    for ref in kept:
        relative_depth, coords = reference_depth_from_bbox(depth_map, ref["bbox"], sample="center", radius=3)
        distance = distance_from_reference_height(ref["pixel_height"], ref["real_height"], camera)
        calibration_refs.append({
            "name": ref.get("name") or ref.get("class"),
            "name_en": ref.get("class"),
            "source": ref.get("source") or ("yolo_anchor" if ref.get("detector") else "reference_json"),
            "bbox": ref["bbox"],
            "coords": coords,
            "pixel_height": float(ref["pixel_height"]),
            "pixel_width": float(ref.get("pixel_width", 0)),
            "real_height": float(ref["real_height"]),
            "relative_depth": float(relative_depth),
            "distance": float(distance),
            "weight": float(ref.get("confidence", 1.0)),
            "size_source": ref.get("size_source", "provided_or_inferred"),
            "detector": ref.get("detector"),
        })

    return {
        "calibration_refs": calibration_refs,
        "rejected": pre_rejected + dedup_rejected,
    }


def confidence_from_report(success: bool, calibration: Dict[str, Any], dimensions: Optional[Dict[str, Any]]) -> Dict[str, float]:
    if not success:
        return {"width": 0.0, "height": 0.0, "visible_depth": 0.0}

    negative_ratio = float(calibration.get("negative_depth_ratio", 1.0))
    ref_count = len(calibration.get("kept_references", []))
    base = max(0.1, min(0.8, 0.35 + 0.12 * ref_count - negative_ratio))
    height_conf = base if dimensions and dimensions.get("height") is not None else min(base, 0.2)
    return {
        "width": round(base, 3),
        "height": round(height_conf, 3),
        "visible_depth": round(base, 3),
    }


def extract_constraints(args: argparse.Namespace) -> Dict[str, Any]:
    image_path = Path(args.image)
    depth_path = Path(args.depth)
    references_path = Path(args.references)

    if not image_path.exists():
        raise FileNotFoundError(f"image not found: {image_path}")
    if not depth_path.exists():
        raise FileNotFoundError(f"depth map not found: {depth_path}")
    if not references_path.exists():
        raise FileNotFoundError(f"references not found: {references_path}")

    image_width, image_height = read_image_size(image_path)

    depth_map = np.load(depth_path)
    camera = build_camera_model(image_width, image_height, args.fx, args.fy, args.fov_degrees)
    references = normalize_references(load_json(references_path))
    prepared = prepare_calibration_references(
        references,
        depth_map,
        camera,
        args.min_pixel_height,
        args.max_per_class,
    )
    measurement_hints_path = getattr(args, "measurement_hints", None)
    if measurement_hints_path:
        hint_report = prepare_measurement_hints(
            load_json(Path(measurement_hints_path)),
            references,
            depth_map,
            camera,
        )
    else:
        hint_report = empty_measurement_hint_report()
    calibration_refs = prepared["calibration_refs"] + hint_report["calibration_refs"]

    warnings = []
    if camera.source.startswith("estimated_from_horizontal_fov"):
        warnings.append("camera_focal_length_estimated_from_assumed_fov")
    if depth_map.shape[:2] != (image_height, image_width):
        warnings.append("depth_map_size_differs_from_image_size")

    calibration = robust_depth_calibration(
        depth_map,
        calibration_refs,
        max_negative_ratio=args.max_negative_depth_ratio,
    )
    warnings.extend(calibration.get("quality_warnings", []))
    warnings.extend(hint_report.get("warnings", []))

    if "scale_factor" not in calibration:
        calibration.setdefault("sources", calibration_source_counts(calibration.get("kept_references", [])))
        measurement_rejected = hint_report["rejected"] + [
            ref
            for ref in calibration.get("rejected_references", [])
            if ref.get("source") == "measurement_hint"
        ]
        return {
            "success": False,
            "space_type": args.space_type,
            "camera_model": camera.to_dict(),
            "references_used": [],
            "references_rejected": prepared["rejected"] + calibration.get("rejected_references", []),
            "measurement_hints_used": [],
            "measurement_hints_rejected": measurement_rejected,
            "spatial_frame": None,
            "structure_lines_used": [],
            "structure_lines_rejected": [],
            "calibration": calibration,
            "dimensions": None,
            "confidence": {"width": 0.0, "height": 0.0, "visible_depth": 0.0},
            "warnings": warnings,
            "failure_reasons": calibration.get("failure_reasons", ["calibration_failed"]),
            "manual_review_needed": True,
            "artifacts": {},
        }

    dimensions = None
    contour_path = None
    failure_reasons = list(calibration.get("failure_reasons", []))
    segment_hints_used: List[Dict[str, Any]] = []
    segment_hints_rejected: List[Dict[str, Any]] = []
    spatial_frame = None
    structure_lines_used: List[Dict[str, Any]] = []
    structure_lines_rejected: List[Dict[str, Any]] = []

    if not failure_reasons:
        fallback_dimensions = None
        dims_failure_reasons: List[str] = []
        dims_report = structure_slice_dimensions(calibration["metric_depth"], camera)
        if dims_report.get("success"):
            contour = dims_report.pop("contour")
            contour_path = str(Path(args.output).with_suffix(".contour.csv"))
            np.savetxt(contour_path, contour, delimiter=",", header="X,Z", comments="")
            fallback_dimensions = {
                "width": dims_report.get("width"),
                "height": dims_report.get("height"),
                "visible_depth": dims_report.get("depth"),
                "method": dims_report.get("method"),
                "x_range": dims_report.get("x_range"),
                "y_range": dims_report.get("y_range"),
                "z_range": dims_report.get("z_range"),
                "slice_y": dims_report.get("slice_y"),
                "slice_height": dims_report.get("slice_height"),
            }
        else:
            dims_failure_reasons = dims_report.get("failure_reasons", ["dimension_estimation_failed"])

        use_structure_frame = bool(getattr(args, "use_structure_frame", True))
        if use_structure_frame:
            frame_report = estimate_spatial_frame_dimensions(
                str(image_path),
                calibration["metric_depth"],
                camera,
                calibration.get("kept_references", []),
                fallback_dimensions,
                min_length_ratio=float(getattr(args, "structure_line_min_length_ratio", 0.06)),
            )
            spatial_frame = frame_report.get("spatial_frame")
            structure_lines_used = frame_report.get("structure_lines_used", [])
            structure_lines_rejected = frame_report.get("structure_lines_rejected", [])
            warnings.extend(frame_report.get("warnings", []))
            if frame_report.get("success"):
                dimensions = frame_report.get("dimensions")
            elif fallback_dimensions is not None:
                dimensions = fallback_dimensions
            else:
                failure_reasons.extend(frame_report.get("failure_reasons", dims_failure_reasons))
        elif fallback_dimensions is not None:
            dimensions = fallback_dimensions
        else:
            failure_reasons.extend(dims_failure_reasons)

        if dimensions and dimensions.get("height") is None:
            warnings.append("height_not_reliably_observed")

        segment_hints_used, segment_hints_rejected, segment_warnings = evaluate_segment_length_hints(
            hint_report["segment_length_hints"],
            calibration.get("metric_depth"),
            camera,
        )
        warnings.extend(segment_warnings)

    dimensions, space_height_used, space_height_warnings = apply_space_height_hints(
        dimensions,
        hint_report["space_height_hints"],
    )
    warnings.extend(space_height_warnings)

    success = len(failure_reasons) == 0 and dimensions is not None
    calibration_public = {k: v for k, v in calibration.items() if k != "metric_depth"}
    calibration_public["sources"] = calibration_source_counts(calibration_public.get("kept_references", []))
    measurement_hints_used = [
        ref
        for ref in calibration_public.get("kept_references", [])
        if ref.get("source") == "measurement_hint"
    ] + space_height_used + segment_hints_used
    measurement_hints_rejected = hint_report["rejected"] + segment_hints_rejected + [
        ref
        for ref in calibration_public.get("rejected_references", [])
        if ref.get("source") == "measurement_hint"
    ]

    return {
        "success": success,
        "space_type": args.space_type,
        "camera_model": camera.to_dict(),
        "references_used": calibration_public.get("kept_references", []),
        "references_rejected": prepared["rejected"] + calibration_public.get("rejected_references", []),
        "measurement_hints_used": measurement_hints_used,
        "measurement_hints_rejected": measurement_hints_rejected,
        "spatial_frame": spatial_frame,
        "structure_lines_used": structure_lines_used,
        "structure_lines_rejected": structure_lines_rejected,
        "calibration": calibration_public,
        "dimensions": dimensions,
        "confidence": confidence_from_report(success, calibration_public, dimensions),
        "warnings": warnings,
        "failure_reasons": failure_reasons,
        "manual_review_needed": bool(warnings or not success),
        "artifacts": {
            "contour_csv": contour_path,
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract spatial constraints from image, depth map, and anchors.")
    parser.add_argument("--image", required=True, help="RGB image path")
    parser.add_argument("--depth", required=True, help="Relative depth .npy path")
    parser.add_argument("--references", required=True, help="Anchor/reference JSON path")
    parser.add_argument("--output", required=True, help="Output spatial constraints JSON path")
    parser.add_argument("--space-type", default="unknown_indoor_space", help="Optional scene/space type label")
    parser.add_argument("--fov-degrees", type=float, default=65.0, help="Horizontal FOV assumption when fx is unknown")
    parser.add_argument("--fx", type=float, default=None, help="Optional focal length in pixels")
    parser.add_argument("--fy", type=float, default=None, help="Optional vertical focal length in pixels")
    parser.add_argument("--min-pixel-height", type=float, default=10.0, help="Reject anchors smaller than this height")
    parser.add_argument("--max-per-class", type=int, default=6, help="Maximum anchors retained for each class after IoU dedupe")
    parser.add_argument("--max-negative-depth-ratio", type=float, default=0.25, help="Fail when calibrated non-positive depth ratio exceeds this")
    parser.add_argument("--measurement-hints", default=None, help="Optional measurement_hints.v1 JSON with real-world user measurements")
    parser.add_argument(
        "--no-structure-frame",
        dest="use_structure_frame",
        action="store_false",
        help="Disable the default OpenCV structure-line spatial frame attempt",
    )
    parser.set_defaults(use_structure_frame=True)
    parser.add_argument("--structure-line-min-length-ratio", type=float, default=0.06, help="Minimum structure-line length as image diagonal ratio")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = extract_constraints(args)
    save_json(Path(args.output), result)
    print(json.dumps(make_json_safe({
        "success": result["success"],
        "output": args.output,
        "failure_reasons": result.get("failure_reasons", []),
        "warnings": result.get("warnings", []),
    }), ensure_ascii=False, indent=2))
    return 0 if result["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
