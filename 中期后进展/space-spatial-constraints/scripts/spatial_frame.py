"""Conservative spatial reference-frame estimation from image lines and depth."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from spatial_measurement_core import CameraModel


def estimate_spatial_frame_dimensions(
    image_path: str,
    metric_depth: np.ndarray,
    camera: CameraModel,
    references_used: List[Dict[str, Any]],
    fallback_dimensions: Optional[Dict[str, Any]],
    min_length_ratio: float = 0.06,
) -> Dict[str, Any]:
    """Estimate dimensions from structure lines near a YOLO anchor.

    This V1 is intentionally conservative. It succeeds only when it can find
    plausible left and right structure-line boundaries around an anchor. Height
    may still fall back to the existing vertical-band estimate.
    """
    image = _read_image(image_path)
    line_report = detect_structure_lines(image, metric_depth, min_length_ratio=min_length_ratio)
    used_lines = line_report["structure_lines_used"]
    rejected_lines = line_report["structure_lines_rejected"]
    anchor = select_origin_anchor(references_used, metric_depth.shape)
    if anchor is None:
        return _failure(
            "anchor_not_suitable_for_spatial_frame",
            used_lines,
            rejected_lines,
            fallback_dimensions,
        )

    slice_y = int(anchor["measurement_point"][1])
    bbox_height = float(anchor.get("bbox_height") or metric_depth.shape[0] * 0.06)
    slice_height = int(max(metric_depth.shape[0] * 0.06, bbox_height * 0.25, 5))
    local_slice = _local_depth_slice(metric_depth, camera, slice_y, slice_height)
    if not local_slice["success"]:
        return _failure(
            "not_enough_valid_depth_in_anchor_slice",
            used_lines,
            rejected_lines,
            fallback_dimensions,
            spatial_frame={"origin_anchor": anchor, "slice_y": slice_y, "slice_height": slice_height},
        )

    boundaries = _select_left_right_boundaries(
        used_lines,
        anchor_x=float(anchor["measurement_point"][0]),
        slice_y=slice_y,
        slice_height=slice_height,
        image_width=metric_depth.shape[1],
    )
    if not boundaries["success"]:
        return _failure(
            "left_right_boundary_uncertain",
            used_lines,
            rejected_lines,
            fallback_dimensions,
            spatial_frame={
                "origin_anchor": anchor,
                "slice_y": slice_y,
                "slice_height": slice_height,
                "fallback_reasons": boundaries["fallback_reasons"],
            },
        )

    left_point = (int(round(boundaries["left"]["x_at_slice"])), slice_y)
    right_point = (int(round(boundaries["right"]["x_at_slice"])), slice_y)
    left_xyz = _pixel_to_camera_xyz(metric_depth, camera, left_point)
    right_xyz = _pixel_to_camera_xyz(metric_depth, camera, right_point)
    width = abs(right_xyz[0] - left_xyz[0])
    if not np.isfinite(width) or width <= 0.1:
        return _failure(
            "left_right_boundary_uncertain",
            used_lines,
            rejected_lines,
            fallback_dimensions,
            spatial_frame={"origin_anchor": anchor, "slice_y": slice_y, "slice_height": slice_height},
        )

    height_report = _estimate_height_from_horizontal_lines(
        used_lines,
        metric_depth,
        camera,
        x=int(round(anchor["measurement_point"][0])),
    )
    fallback_reasons: List[str] = []
    warnings: List[str] = []
    if height_report["success"]:
        height = height_report["height"]
        height_endpoints = height_report["height_endpoints"]
        height_source = "structure_lines"
    else:
        height = fallback_dimensions.get("height") if fallback_dimensions else None
        height_endpoints = None
        height_source = "central_vertical_band_fallback" if height is not None else None
        fallback_reasons.extend(height_report["fallback_reasons"])
        warnings.append("ceiling_floor_boundary_uncertain")

    dimensions = {
        "width": float(width),
        "height": height,
        "visible_depth": local_slice["visible_depth"],
        "method": "structure_frame_anchor_aligned",
        "x_range": [float(min(left_xyz[0], right_xyz[0])), float(max(left_xyz[0], right_xyz[0]))],
        "y_range": fallback_dimensions.get("y_range") if fallback_dimensions else None,
        "z_range": local_slice["z_range"],
        "slice_y": int(slice_y),
        "slice_height": int(slice_height),
        "width_source": "structure_lines",
        "height_source": height_source,
    }

    confidence = _spatial_frame_confidence(boundaries, height_report, local_slice)
    if confidence < 0.55:
        warnings.append("structure_frame_low_confidence")

    spatial_frame = {
        "success": True,
        "method": "structure_frame_anchor_aligned",
        "origin_anchor": anchor,
        "slice_y": int(slice_y),
        "slice_height": int(slice_height),
        "width_endpoints": {
            "left": _endpoint_payload(left_point, left_xyz, boundaries["left"]),
            "right": _endpoint_payload(right_point, right_xyz, boundaries["right"]),
        },
        "height_endpoints": height_endpoints,
        "visible_depth_axis": {
            "source": "anchor_local_depth_slice",
            "z_range": local_slice["z_range"],
            "visible_depth": local_slice["visible_depth"],
        },
        "confidence": confidence,
        "fallback_reasons": fallback_reasons,
    }
    return {
        "success": True,
        "dimensions": dimensions,
        "spatial_frame": spatial_frame,
        "structure_lines_used": used_lines,
        "structure_lines_rejected": rejected_lines,
        "warnings": warnings,
        "failure_reasons": [],
    }


def detect_structure_lines(
    image: np.ndarray,
    metric_depth: np.ndarray,
    min_length_ratio: float = 0.06,
) -> Dict[str, Any]:
    import cv2

    h, w = image.shape[:2]
    scale = min(1.0, 1280.0 / max(h, w))
    if scale < 1.0:
        work = cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    else:
        work = image

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    diag = float(np.hypot(h, w))
    min_length_px = max(20, int(diag * min_length_ratio * scale))
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(40, int(min(work.shape[:2]) * 0.04)),
        minLineLength=min_length_px,
        maxLineGap=max(8, int(min(work.shape[:2]) * 0.015)),
    )

    used: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    if raw_lines is None:
        return {"structure_lines_used": used, "structure_lines_rejected": rejected}

    min_original_length = max(20.0, diag * min_length_ratio)
    for idx, line in enumerate(raw_lines[:, 0, :].tolist()):
        x1, y1, x2, y2 = [float(v) / scale for v in line]
        candidate = _line_payload(idx, x1, y1, x2, y2)
        if candidate["length_px"] < min_original_length:
            rejected.append({**candidate, "rejected_reason": "line_too_short"})
            continue

        depth_stats = _sample_line_depth(metric_depth, candidate["p1"], candidate["p2"])
        candidate.update(depth_stats)
        if depth_stats["valid_ratio"] < 0.6:
            rejected.append({**candidate, "rejected_reason": "not_enough_valid_depth_on_line"})
            continue
        if depth_stats["p95_step_m"] > max(1.5, depth_stats["depth_median_m"] * 0.25):
            rejected.append({**candidate, "rejected_reason": "depth_jump_too_large"})
            continue

        candidate["quality_score"] = _line_quality(candidate)
        used.append(candidate)

    used.sort(key=lambda item: item["quality_score"], reverse=True)
    rejected.sort(key=lambda item: item.get("length_px", 0.0), reverse=True)
    return {
        "structure_lines_used": used[:80],
        "structure_lines_rejected": rejected[:120],
    }


def select_origin_anchor(
    references_used: List[Dict[str, Any]],
    depth_shape: Sequence[int],
) -> Optional[Dict[str, Any]]:
    candidates = []
    for ref in references_used:
        bbox = ref.get("bbox")
        coords = ref.get("coords")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [float(v) for v in bbox]
            point = ((x1 + x2) / 2.0, y2)
            bbox_height = max(0.0, y2 - y1)
            bbox_width = max(0.0, x2 - x1)
        elif coords and len(coords) == 2:
            point = (float(coords[0]), float(coords[1]))
            bbox_height = 0.0
            bbox_width = 0.0
        else:
            continue

        x = float(np.clip(point[0], 0, depth_shape[1] - 1))
        y = float(np.clip(point[1], 0, depth_shape[0] - 1))
        cls = ref.get("name_en") or ref.get("class") or ""
        is_person = cls == "person"
        score = (
            (10.0 if is_person else 0.0)
            + float(ref.get("weight", 1.0))
            + min(3.0, bbox_height / max(1.0, depth_shape[0] * 0.15))
        )
        candidates.append(
            {
                "name": ref.get("name") or cls or "anchor",
                "class": cls,
                "bbox": bbox,
                "bbox_height": bbox_height,
                "bbox_width": bbox_width,
                "measurement_point": [x, y],
                "selection_reason": "person_bottom_center" if is_person and bbox else "anchor_center",
                "score": float(score),
            }
        )

    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[0]


def _read_image(path: str) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image: {path}")
    return image


def _line_payload(idx: int, x1: float, y1: float, x2: float, y2: float) -> Dict[str, Any]:
    dx = x2 - x1
    dy = y2 - y1
    length = float(np.hypot(dx, dy))
    angle = float(np.degrees(np.arctan2(dy, dx)))
    abs_angle = abs(angle)
    if abs_angle > 90:
        abs_angle = 180 - abs_angle
    if abs_angle <= 15:
        orientation = "horizontal"
    elif abs_angle >= 75:
        orientation = "vertical"
    else:
        orientation = "perspective"
    return {
        "id": f"line_{idx + 1}",
        "p1": [float(x1), float(y1)],
        "p2": [float(x2), float(y2)],
        "angle_degrees": angle,
        "abs_angle_degrees": float(abs_angle),
        "orientation": orientation,
        "length_px": length,
    }


def _sample_line_depth(
    depth: np.ndarray,
    p1: Sequence[float],
    p2: Sequence[float],
) -> Dict[str, Any]:
    length = float(np.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1])))
    count = int(np.clip(length / 12.0, 16, 96))
    xs = np.linspace(float(p1[0]), float(p2[0]), count)
    ys = np.linspace(float(p1[1]), float(p2[1]), count)
    xi = np.clip(np.rint(xs).astype(int), 0, depth.shape[1] - 1)
    yi = np.clip(np.rint(ys).astype(int), 0, depth.shape[0] - 1)
    values = depth[yi, xi].astype(float)
    valid = np.isfinite(values) & (values > 0.1) & (values < 200)
    if not np.any(valid):
        return {
            "sample_count": count,
            "valid_ratio": 0.0,
            "depth_median_m": 0.0,
            "depth_span_m": 0.0,
            "p95_step_m": 999.0,
        }

    valid_values = values[valid]
    valid_steps = np.abs(np.diff(valid_values))
    return {
        "sample_count": count,
        "valid_ratio": float(np.mean(valid)),
        "depth_median_m": float(np.nanmedian(valid_values)),
        "depth_span_m": float(np.nanpercentile(valid_values, 95) - np.nanpercentile(valid_values, 5)),
        "p95_step_m": float(np.nanpercentile(valid_steps, 95)) if len(valid_steps) else 0.0,
    }


def _line_quality(line: Dict[str, Any]) -> float:
    depth_stability = 1.0 / (1.0 + float(line.get("p95_step_m", 0.0)))
    return float(
        min(3.0, line["length_px"] / 500.0)
        + float(line.get("valid_ratio", 0.0))
        + depth_stability
    )


def _select_left_right_boundaries(
    lines: List[Dict[str, Any]],
    anchor_x: float,
    slice_y: int,
    slice_height: int,
    image_width: int,
) -> Dict[str, Any]:
    left = []
    right = []
    max_distance = max(image_width * 0.08, 20.0)
    for line in lines:
        if line["orientation"] == "horizontal":
            continue
        x_at_slice = _x_at_y(line, slice_y)
        if x_at_slice is None:
            continue
        y_min = min(float(line["p1"][1]), float(line["p2"][1]))
        y_max = max(float(line["p1"][1]), float(line["p2"][1]))
        if y_max < slice_y - slice_height or y_min > slice_y + slice_height:
            continue
        if not (0 <= x_at_slice < image_width):
            continue
        item = {**line, "x_at_slice": float(x_at_slice), "distance_to_anchor_x": abs(x_at_slice - anchor_x)}
        if item["distance_to_anchor_x"] < max_distance:
            continue
        if x_at_slice < anchor_x:
            left.append(item)
        elif x_at_slice > anchor_x:
            right.append(item)

    left.sort(key=lambda item: (item["distance_to_anchor_x"], -item["quality_score"]))
    right.sort(key=lambda item: (item["distance_to_anchor_x"], -item["quality_score"]))
    if not left or not right:
        return {"success": False, "fallback_reasons": ["missing_left_or_right_structure_line"]}

    width_px = right[0]["x_at_slice"] - left[0]["x_at_slice"]
    if width_px < image_width * 0.12:
        return {"success": False, "fallback_reasons": ["structure_line_width_too_narrow"]}
    return {"success": True, "left": left[0], "right": right[0], "width_px": float(width_px)}


def _estimate_height_from_horizontal_lines(
    lines: List[Dict[str, Any]],
    metric_depth: np.ndarray,
    camera: CameraModel,
    x: int,
) -> Dict[str, Any]:
    horizontal = [line for line in lines if line["orientation"] == "horizontal"]
    if len(horizontal) < 2:
        return {"success": False, "fallback_reasons": ["not_enough_horizontal_structure_lines"]}

    top = [line for line in horizontal if max(line["p1"][1], line["p2"][1]) < camera.cy]
    bottom = [line for line in horizontal if min(line["p1"][1], line["p2"][1]) > camera.cy]
    if not top or not bottom:
        return {"success": False, "fallback_reasons": ["missing_ceiling_or_floor_line"]}

    top_line = sorted(top, key=lambda item: (-item["quality_score"], abs(_line_mid_y(item) - camera.cy)))[0]
    bottom_line = sorted(bottom, key=lambda item: (-item["quality_score"], abs(_line_mid_y(item) - camera.cy)))[0]
    top_y = int(round(_line_mid_y(top_line)))
    bottom_y = int(round(_line_mid_y(bottom_line)))
    x = int(np.clip(x, 0, metric_depth.shape[1] - 1))
    top_xyz = _pixel_to_camera_xyz(metric_depth, camera, (x, top_y))
    bottom_xyz = _pixel_to_camera_xyz(metric_depth, camera, (x, bottom_y))
    height = abs(bottom_xyz[1] - top_xyz[1])
    if not np.isfinite(height) or height <= 0.2:
        return {"success": False, "fallback_reasons": ["invalid_structure_line_height"]}
    return {
        "success": True,
        "height": float(height),
        "height_endpoints": {
            "top": _endpoint_payload((x, top_y), top_xyz, top_line),
            "bottom": _endpoint_payload((x, bottom_y), bottom_xyz, bottom_line),
        },
        "fallback_reasons": [],
    }


def _local_depth_slice(
    metric_depth: np.ndarray,
    camera: CameraModel,
    slice_y: int,
    slice_height: int,
) -> Dict[str, Any]:
    h, w = metric_depth.shape
    y0 = max(0, slice_y - slice_height // 2)
    y1 = min(h, slice_y + slice_height // 2 + 1)
    band = metric_depth[y0:y1, :]
    depth_slice = np.nanmedian(band, axis=0)
    u = np.arange(w)
    x_coords = (u - camera.cx) * depth_slice / camera.fx
    valid = np.isfinite(depth_slice) & (depth_slice > 0.1) & (depth_slice < 200)
    if np.count_nonzero(valid) < max(10, w * 0.2):
        return {"success": False}
    x_min, x_max = np.nanpercentile(x_coords[valid], [5, 95])
    z_min, z_max = np.nanpercentile(depth_slice[valid], [5, 95])
    return {
        "success": True,
        "x_range": [float(x_min), float(x_max)],
        "z_range": [float(z_min), float(z_max)],
        "visible_depth": float(z_max - z_min),
        "valid_slice_points": int(np.count_nonzero(valid)),
    }


def _x_at_y(line: Dict[str, Any], y: float) -> Optional[float]:
    x1, y1 = line["p1"]
    x2, y2 = line["p2"]
    if abs(y2 - y1) < 1e-6:
        return None
    t = (float(y) - float(y1)) / (float(y2) - float(y1))
    if t < -0.15 or t > 1.15:
        return None
    return float(x1 + t * (float(x2) - float(x1)))


def _line_mid_y(line: Dict[str, Any]) -> float:
    return float((float(line["p1"][1]) + float(line["p2"][1])) / 2.0)


def _pixel_to_camera_xyz(
    metric_depth: np.ndarray,
    camera: CameraModel,
    point: Tuple[int, int],
) -> Tuple[float, float, float]:
    x, y = point
    x = int(np.clip(x, 0, metric_depth.shape[1] - 1))
    y = int(np.clip(y, 0, metric_depth.shape[0] - 1))
    z = float(np.nanmedian(metric_depth[max(0, y - 1): y + 2, max(0, x - 1): x + 2]))
    return (
        float((x - camera.cx) * z / camera.fx),
        float((y - camera.cy) * z / camera.fy),
        z,
    )


def _endpoint_payload(
    point: Tuple[int, int],
    xyz: Tuple[float, float, float],
    line: Dict[str, Any],
) -> Dict[str, Any]:
    return {
        "pixel": [int(point[0]), int(point[1])],
        "xyz_m": [float(xyz[0]), float(xyz[1]), float(xyz[2])],
        "line_id": line.get("id"),
        "line_orientation": line.get("orientation"),
        "line_quality_score": line.get("quality_score"),
    }


def _spatial_frame_confidence(
    boundaries: Dict[str, Any],
    height_report: Dict[str, Any],
    local_slice: Dict[str, Any],
) -> float:
    line_quality = min(
        1.0,
        (boundaries["left"]["quality_score"] + boundaries["right"]["quality_score"]) / 8.0,
    )
    height_bonus = 0.15 if height_report.get("success") else 0.0
    slice_bonus = min(0.2, local_slice.get("valid_slice_points", 0) / 10000.0)
    return float(np.clip(0.35 + line_quality * 0.3 + height_bonus + slice_bonus, 0.0, 0.9))


def _failure(
    reason: str,
    used_lines: List[Dict[str, Any]],
    rejected_lines: List[Dict[str, Any]],
    fallback_dimensions: Optional[Dict[str, Any]],
    spatial_frame: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    warnings = ["structure_frame_fallback_to_depth_slice"]
    if reason in {
        "anchor_not_suitable_for_spatial_frame",
        "left_right_boundary_uncertain",
        "ceiling_floor_boundary_uncertain",
    }:
        warnings.append(reason)
    frame = {
        "success": False,
        "method": "structure_frame_anchor_aligned",
        "fallback_reasons": [reason],
    }
    if spatial_frame:
        frame.update(spatial_frame)
        frame["fallback_reasons"] = list(dict.fromkeys(frame.get("fallback_reasons", []) + [reason]))
    return {
        "success": False,
        "dimensions": fallback_dimensions,
        "spatial_frame": frame,
        "structure_lines_used": used_lines,
        "structure_lines_rejected": rejected_lines,
        "warnings": warnings,
        "failure_reasons": [reason],
    }
