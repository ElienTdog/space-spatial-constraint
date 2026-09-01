#!/usr/bin/env python3
"""Export an auditable vertical spatial slice from existing real artifacts."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

Point = Tuple[float, float]

REQUIRED_BOUNDARIES = (
    "left_ceiling_wall",
    "right_ceiling_wall",
    "left_floor_wall",
    "right_floor_wall",
)


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return data


def line_key(line: Mapping[str, Any]) -> str:
    return f"{line.get('side')}_{line.get('boundary_kind')}"


def point(value: Iterable[Any]) -> Point:
    values = list(value)
    if len(values) != 2:
        raise ValueError("point must have exactly two values")
    return float(values[0]), float(values[1])


def line_points(line: Mapping[str, Any]) -> Tuple[Point, Point]:
    endpoints = line.get("image_endpoints")
    if not isinstance(endpoints, list) or len(endpoints) != 2:
        raise ValueError(f"line {line.get('id')} has no image_endpoints")
    return point(endpoints[0]), point(endpoints[1])


def x_at_y(line: Mapping[str, Any], y: float) -> Optional[float]:
    (x1, y1), (x2, y2) = line_points(line)
    if abs(y2 - y1) < 1e-6:
        return None
    t = (y - y1) / (y2 - y1)
    return x1 + t * (x2 - x1)


def y_at_x(line: Mapping[str, Any], x: float) -> Optional[float]:
    (x1, y1), (x2, y2) = line_points(line)
    if abs(x2 - x1) < 1e-6:
        return None
    t = (x - x1) / (x2 - x1)
    return y1 + t * (y2 - y1)


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def anchor_from_constraints(constraints: Mapping[str, Any]) -> Dict[str, Any]:
    frame = constraints.get("spatial_frame") if isinstance(constraints.get("spatial_frame"), Mapping) else {}
    origin = frame.get("origin_anchor") if isinstance(frame.get("origin_anchor"), Mapping) else {}
    measurement_point = origin.get("measurement_point")
    if isinstance(measurement_point, list) and len(measurement_point) == 2:
        anchor_point = point(measurement_point)
    else:
        refs = constraints.get("references_used")
        if not isinstance(refs, list) or not refs:
            raise ValueError("cannot find a person anchor in constraints")
        bbox = refs[0].get("bbox") if isinstance(refs[0], Mapping) else None
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError("cannot find a person bbox in constraints")
        anchor_point = ((float(bbox[0]) + float(bbox[2])) / 2.0, float(bbox[3]))
    return {
        "name": origin.get("name") or "origin_anchor",
        "selection_reason": origin.get("selection_reason") or "person_bottom_center",
        "bottom_center_px": [round(anchor_point[0], 3), round(anchor_point[1], 3)],
        "bbox_px": origin.get("bbox"),
    }


def normalize_line(line: Mapping[str, Any]) -> Dict[str, Any]:
    p1, p2 = line_points(line)
    evidence = line.get("evidence") if isinstance(line.get("evidence"), Mapping) else {}
    return {
        "id": line.get("id"),
        "role": line_key(line),
        "status": line.get("status"),
        "image_endpoints": [[round(p1[0], 3), round(p1[1], 3)], [round(p2[0], 3), round(p2[1], 3)]],
        "rejection_reasons": line.get("rejection_reasons") or [],
        "evidence": {
            "semantic_depth_support_score": evidence.get("semantic_depth_support_score"),
            "boundary_contrast_score": evidence.get("boundary_contrast_score"),
            "same_surface_score": evidence.get("same_surface_score"),
            "inlier_count": evidence.get("inlier_count"),
            "vp_constrained": evidence.get("vp_constrained"),
        },
    }


def build_slice_geometry(lines_by_role: Mapping[str, Mapping[str, Any]], anchor: Mapping[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    warnings: List[str] = []
    anchor_x, anchor_y = point(anchor["bottom_center_px"])
    floor_left_line = lines_by_role.get("left_floor_wall")
    floor_right_line = lines_by_role.get("right_floor_wall")
    ceiling_left_line = lines_by_role.get("left_ceiling_wall")
    ceiling_right_line = lines_by_role.get("right_ceiling_wall")
    if not floor_left_line or not floor_right_line or not ceiling_left_line or not ceiling_right_line:
        missing = [role for role in REQUIRED_BOUNDARIES if role not in lines_by_role]
        raise ValueError(f"missing required boundary lines: {', '.join(missing)}")

    left_x = x_at_y(floor_left_line, anchor_y)
    right_x = x_at_y(floor_right_line, anchor_y)
    if left_x is None or right_x is None:
        raise ValueError("floor-wall boundaries cannot intersect the anchor horizontal slice")
    left_top_y = y_at_x(ceiling_left_line, left_x)
    right_top_y = y_at_x(ceiling_right_line, right_x)
    if left_top_y is None or right_top_y is None:
        raise ValueError("ceiling-wall boundaries cannot intersect vertical slice sides")

    projective_quad = {
        "floor_left": [round(left_x, 3), round(anchor_y, 3)],
        "floor_right": [round(right_x, 3), round(anchor_y, 3)],
        "ceiling_left": [round(left_x, 3), round(left_top_y, 3)],
        "ceiling_right": [round(right_x, 3), round(right_top_y, 3)],
    }
    if left_x >= right_x:
        warnings.append("vertical_slice_floor_intersections_crossed")
    if left_top_y >= anchor_y or right_top_y >= anchor_y:
        warnings.append("vertical_slice_ceiling_intersection_below_anchor")

    width_px = distance(tuple(projective_quad["floor_left"]), tuple(projective_quad["floor_right"]))
    left_height_px = distance(tuple(projective_quad["floor_left"]), tuple(projective_quad["ceiling_left"]))
    right_height_px = distance(tuple(projective_quad["floor_right"]), tuple(projective_quad["ceiling_right"]))
    rectification = fit_rectangular_slice(
        projective_quad,
        ceiling_left_line,
        ceiling_right_line,
        anchor_y,
    )
    return {
        "construction": "person_bottom_center_horizontal_floor_intersections_plus_vertical_ceiling_intersections",
        "anchor_floor_y_px": round(anchor_y, 3),
        "image_quad_projective": projective_quad,
        "image_quad": rectification["rectified_image_quad"],
        "rectification": rectification,
        "pixel_metrics": {
            "floor_width_px": round(width_px, 3),
            "left_height_px": round(left_height_px, 3),
            "right_height_px": round(right_height_px, 3),
            "height_difference_px": round(abs(left_height_px - right_height_px), 3),
        },
    }, warnings


def fit_rectangular_slice(
    projective_quad: Mapping[str, Iterable[Any]],
    ceiling_left_line: Mapping[str, Any],
    ceiling_right_line: Mapping[str, Any],
    anchor_y: float,
) -> Dict[str, Any]:
    """Fit a fronto-parallel rectangle from accepted ceiling evidence.

    The projective quadrilateral remains the raw geometric observation.  This
    correction is intentionally separated because a homography can always make
    four points rectangular, even when one of the structure lines is wrong.
    """
    left_height = anchor_y - point(projective_quad["ceiling_left"])[1]
    right_height = anchor_y - point(projective_quad["ceiling_right"])[1]
    candidates = []
    for role, line, height in (
        ("left_ceiling_wall", ceiling_left_line, left_height),
        ("right_ceiling_wall", ceiling_right_line, right_height),
    ):
        if line.get("status") == "accepted" and height > 0:
            candidates.append({"role": role, "height_px": round(height, 3)})

    if not candidates:
        return {
            "available": False,
            "status": "unavailable_no_accepted_ceiling_boundary",
            "reason": "no accepted ceiling-wall boundary can set a rectangular slice height",
            "accepted_height_candidates": [],
            "rectified_image_quad": None,
        }

    fitted_height = sum(item["height_px"] for item in candidates) / len(candidates)
    raw_difference = abs(left_height - right_height)
    relative_difference = raw_difference / max(fitted_height, 1.0)
    if len(candidates) == 2 and relative_difference <= 0.12:
        status = "accepted_two_sided_consensus"
        reason = "both accepted ceiling boundaries agree on the section height"
    elif len(candidates) == 1:
        status = "provisional_single_accepted_ceiling_boundary"
        reason = "one ceiling boundary was rejected, so the rectangle is a review aid rather than a verified measurement"
    else:
        status = "provisional_ceiling_height_disagreement"
        reason = "accepted ceiling boundaries disagree too much for a verified rectangular slice"

    floor_left = point(projective_quad["floor_left"])
    floor_right = point(projective_quad["floor_right"])
    ceiling_y = anchor_y - fitted_height
    return {
        "available": True,
        "status": status,
        "reason": reason,
        "accepted_height_candidates": candidates,
        "fitted_height_px": round(fitted_height, 3),
        "raw_projective_height_difference_px": round(raw_difference, 3),
        "raw_projective_height_difference_ratio": round(relative_difference, 5),
        "rectified_image_quad": {
            "floor_left": [round(floor_left[0], 3), round(anchor_y, 3)],
            "floor_right": [round(floor_right[0], 3), round(anchor_y, 3)],
            "ceiling_left": [round(floor_left[0], 3), round(ceiling_y, 3)],
            "ceiling_right": [round(floor_right[0], 3), round(ceiling_y, 3)],
        },
    }


def manual_target_metrics(auto_quad: Mapping[str, Any], manual_target_path: Optional[Path]) -> Optional[Dict[str, Any]]:
    if manual_target_path is None:
        return None
    target = load_json(manual_target_path)
    target_quad = target.get("image_quad")
    if not isinstance(target_quad, Mapping):
        raise ValueError("manual target must contain image_quad")
    errors = {}
    for key in ("floor_left", "floor_right", "ceiling_left", "ceiling_right"):
        if key not in auto_quad or key not in target_quad:
            raise ValueError(f"manual target missing corner: {key}")
        errors[key] = round(distance(point(auto_quad[key]), point(target_quad[key])), 3)
    return {
        "target_path": str(manual_target_path.resolve()),
        "corner_errors_px": errors,
        "mean_corner_error_px": round(sum(errors.values()) / len(errors), 3),
        "max_corner_error_px": round(max(errors.values()), 3),
    }


def assessment_from_evidence(
    constraints: Mapping[str, Any],
    vp_report: Mapping[str, Any],
    lines_by_role: Mapping[str, Mapping[str, Any]],
    geometry_warnings: List[str],
    manual_metrics: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    quality_gate = vp_report.get("quality_gate") if isinstance(vp_report.get("quality_gate"), Mapping) else {}
    rejected_roles = [
        role
        for role in REQUIRED_BOUNDARIES
        if (lines_by_role.get(role) or {}).get("status") != "accepted"
    ]
    warnings = list(constraints.get("warnings") or [])
    warnings.extend(vp_report.get("warnings") or [])
    warnings.extend(geometry_warnings)
    if rejected_roles:
        warnings.append("vertical_spatial_slice_has_rejected_boundary")
    if constraints.get("dimensions", {}).get("visible_depth") in (None, 0, 0.0):
        warnings.append("visible_depth_unavailable_do_not_claim_longitudinal_extent")
    if manual_metrics is None:
        warnings.append("manual_target_not_provided_no_accuracy_error_computed")

    usable_for_dimensions = bool(quality_gate.get("passed")) and not rejected_roles and not geometry_warnings
    status = "accepted_for_dimension_estimate" if usable_for_dimensions else "needs_manual_boundary_review"
    return {
        "status": status,
        "usable_for_dimensions": usable_for_dimensions,
        "semantic_depth_vp_quality_gate_passed": bool(quality_gate.get("passed")),
        "accepted_boundary_count": sum(1 for role in REQUIRED_BOUNDARIES if (lines_by_role.get(role) or {}).get("status") == "accepted"),
        "rejected_roles": rejected_roles,
        "warnings": sorted(set(warnings)),
        "decision": (
            "Do not use the current vertical slice as a precise width/height claim."
            if not usable_for_dimensions
            else "Vertical slice passed the configured evidence gates."
        ),
    }


def draw_dashed_polyline(draw: Any, points: List[Point], fill: Tuple[int, int, int], width: int = 3, dash_px: int = 12) -> None:
    for start, end in zip(points, points[1:]):
        length = distance(start, end)
        if length <= 0:
            continue
        dx = (end[0] - start[0]) / length
        dy = (end[1] - start[1]) / length
        for offset in range(0, int(length), dash_px * 2):
            end_offset = min(offset + dash_px, length)
            draw.line(
                [
                    (start[0] + dx * offset, start[1] + dy * offset),
                    (start[0] + dx * end_offset, start[1] + dy * end_offset),
                ],
                fill=fill,
                width=width,
            )


def draw_overlay(image_path: Path, output_path: Path, lines: List[Mapping[str, Any]], anchor: Mapping[str, Any], geometry: Mapping[str, Any], assessment: Mapping[str, Any]) -> None:
    from PIL import Image, ImageDraw

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    for line in lines:
        p1, p2 = line_points(line)
        color = (220, 30, 30) if line.get("status") == "accepted" else (255, 140, 0)
        draw.line([p1, p2], fill=color, width=4)
        draw.text((p1[0] + 4, p1[1] + 4), str(line.get("id")), fill=color)
    bbox = anchor.get("bbox_px") or anchor.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        draw.rectangle([float(v) for v in bbox], outline=(0, 190, 70), width=3)
    anchor_point = point(anchor["bottom_center_px"])
    draw.ellipse([anchor_point[0] - 5, anchor_point[1] - 5, anchor_point[0] + 5, anchor_point[1] + 5], fill=(0, 190, 70))

    raw_quad = geometry.get("image_quad_projective") if isinstance(geometry.get("image_quad_projective"), Mapping) else {}
    order = ["floor_left", "floor_right", "ceiling_right", "ceiling_left", "floor_left"]
    raw_poly = [point(raw_quad[key]) for key in order if key in raw_quad]
    if len(raw_poly) == 5:
        draw_dashed_polyline(draw, raw_poly, fill=(155, 100, 220), width=3)
        draw.text((raw_poly[3][0] + 5, raw_poly[3][1] - 18), "raw projective", fill=(155, 100, 220))

    quad = geometry.get("image_quad") if isinstance(geometry.get("image_quad"), Mapping) else {}
    poly = [point(quad[key]) for key in order if key in quad]
    if len(poly) == 5:
        color = (40, 120, 255) if assessment.get("usable_for_dimensions") else (80, 135, 255)
        draw.line(poly, fill=color, width=4)
        draw.text((poly[3][0] + 5, poly[3][1] - 35), "rectangular fit", fill=color)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def write_rectified_slice_image(image_path: Path, output_path: Path, geometry: Mapping[str, Any]) -> bool:
    """Warp the raw observed quad into the fitted rectangular section image."""
    rectification = geometry.get("rectification") if isinstance(geometry.get("rectification"), Mapping) else {}
    source_quad = geometry.get("image_quad_projective")
    target_quad = rectification.get("rectified_image_quad")
    if not rectification.get("available") or not isinstance(source_quad, Mapping) or not isinstance(target_quad, Mapping):
        return False

    import cv2
    import numpy as np

    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed to read image for rectification: {image_path}")
    order = ("floor_left", "floor_right", "ceiling_right", "ceiling_left")
    source = np.float32([point(source_quad[key]) for key in order])
    width = max(2, int(round(distance(point(target_quad["floor_left"]), point(target_quad["floor_right"])))))
    height = max(2, int(round(float(rectification["fitted_height_px"]))))
    destination = np.float32([[0, height - 1], [width - 1, height - 1], [width - 1, 0], [0, 0]])
    transform = cv2.getPerspectiveTransform(source, destination)
    rectified = cv2.warpPerspective(image, transform, (width, height))
    success, encoded = cv2.imencode(output_path.suffix or ".png", rectified)
    if not success:
        raise ValueError(f"failed to encode rectified slice: {output_path}")
    encoded.tofile(output_path)
    return True


def build_vertical_slice(
    image_path: Path,
    constraints_path: Path,
    vp_report_path: Path,
    lines_path: Path,
    manual_target_path: Optional[Path],
) -> Dict[str, Any]:
    constraints = load_json(constraints_path)
    vp_report = load_json(vp_report_path)
    line_data = load_json(lines_path)
    lines = line_data.get("lines")
    if not isinstance(lines, list):
        raise ValueError("semantic_depth_vp_lines.json must contain lines")
    lines_by_role = {line_key(line): line for line in lines if isinstance(line, Mapping)}
    anchor = anchor_from_constraints(constraints)
    geometry, geometry_warnings = build_slice_geometry(lines_by_role, anchor)
    manual_metrics = manual_target_metrics(geometry["image_quad"], manual_target_path)
    assessment = assessment_from_evidence(constraints, vp_report, lines_by_role, geometry_warnings, manual_metrics)
    return {
        "schema_version": "vertical_spatial_slice.v2",
        "source_image": str(image_path.resolve()),
        "source_constraints": str(constraints_path.resolve()),
        "source_semantic_depth_vp_report": str(vp_report_path.resolve()),
        "source_semantic_depth_vp_lines": str(lines_path.resolve()),
        "anchor": anchor,
        "boundaries": {role: normalize_line(lines_by_role[role]) for role in REQUIRED_BOUNDARIES if role in lines_by_role},
        "vertical_spatial_slice": geometry,
        "dimensions_from_constraints": constraints.get("dimensions"),
        "assessment": assessment,
        "manual_target_evaluation": manual_metrics,
    }


def write_report(result: Mapping[str, Any], path: Path) -> None:
    assessment = result["assessment"]
    slice_geometry = result["vertical_spatial_slice"]
    metrics = slice_geometry["pixel_metrics"]
    rectification = slice_geometry["rectification"]
    manual = result.get("manual_target_evaluation")
    target_text = "未提供人工 target，因此没有计算角点误差。" if manual is None else json.dumps(manual, ensure_ascii=False, indent=2)
    text = f"""# Vertical Spatial Slice Evidence Report

## 结论

- 状态：`{assessment['status']}`
- 可用于强尺寸估计：`{assessment['usable_for_dimensions']}`
- semantic-depth VP 质量门：`{assessment['semantic_depth_vp_quality_gate_passed']}`
- 接受边界数：`{assessment['accepted_boundary_count']} / 4`
- 被拒绝边界：`{assessment['rejected_roles']}`

## 像素切面

- floor width px: `{metrics['floor_width_px']}`
- left height px: `{metrics['left_height_px']}`
- right height px: `{metrics['right_height_px']}`
- height difference px: `{metrics['height_difference_px']}`

## 矩形校正

- 可生成校正矩形：`{rectification['available']}`
- 校正状态：`{rectification['status']}`
- 采用高度 px：`{rectification.get('fitted_height_px')}`
- 原始两侧高度差 px：`{rectification.get('raw_projective_height_difference_px')}`
- 说明：{rectification['reason']}

## 判断

{assessment['decision']}

## Warnings

{chr(10).join(f"- `{warning}`" for warning in assessment['warnings'])}

## 人工 target 评估

{target_text}
"""
    path.write_text(text, encoding="utf-8")


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--constraints", required=True, type=Path)
    parser.add_argument("--semantic-depth-vp-report", required=True, type=Path)
    parser.add_argument("--semantic-depth-vp-lines", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--manual-target", type=Path)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    try:
        for path in (args.image, args.constraints, args.semantic_depth_vp_report, args.semantic_depth_vp_lines):
            if not path.exists():
                raise FileNotFoundError(f"missing input: {path}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        result = build_vertical_slice(
            args.image,
            args.constraints,
            args.semantic_depth_vp_report,
            args.semantic_depth_vp_lines,
            args.manual_target,
        )
        json_path = args.output_dir / "vertical_spatial_slice.json"
        overlay_path = args.output_dir / "vertical_spatial_slice.overlay.png"
        rectified_path = args.output_dir / "vertical_spatial_slice.rectified.png"
        report_path = args.output_dir / "VERTICAL_SLICE_REPORT.md"
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        draw_overlay(args.image, overlay_path, list(result["boundaries"].values()), result["anchor"], result["vertical_spatial_slice"], result["assessment"])
        if not write_rectified_slice_image(args.image, rectified_path, result["vertical_spatial_slice"]):
            result["assessment"]["warnings"].append("rectified_slice_image_not_written_no_accepted_ceiling_boundary")
            result["assessment"]["warnings"] = sorted(set(result["assessment"]["warnings"]))
            json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_report(result, report_path)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote vertical spatial slice outputs to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
