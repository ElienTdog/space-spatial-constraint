"""User-supplied real-world measurement hints for spatial calibration."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from spatial_measurement_core import CameraModel, reference_depth_from_bbox


CALIBRATION_HINT_TYPES = {"point_distance", "object_height", "object_width"}
SUPPORTED_HINT_TYPES = CALIBRATION_HINT_TYPES | {"space_height", "segment_length"}


def empty_measurement_hint_report() -> Dict[str, Any]:
    return {
        "calibration_refs": [],
        "space_height_hints": [],
        "segment_length_hints": [],
        "rejected": [],
        "warnings": [],
    }


def normalize_measurements(raw: Any) -> List[Dict[str, Any]]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        measurements = raw.get("measurements", raw.get("measurement_hints", []))
    elif isinstance(raw, list):
        measurements = raw
    else:
        raise ValueError("measurement hints JSON must be a list or object")

    if not isinstance(measurements, list):
        raise ValueError("measurement hints must be a list")
    return [dict(item) for item in measurements if isinstance(item, dict)]


def prepare_measurement_hints(
    raw_hints: Any,
    references: List[Dict[str, Any]],
    depth_map: np.ndarray,
    camera: CameraModel,
) -> Dict[str, Any]:
    report = empty_measurement_hint_report()
    for idx, hint in enumerate(normalize_measurements(raw_hints)):
        hint_id = str(hint.get("id") or f"measurement_hint_{idx + 1}")
        hint_type = hint.get("type")
        value = _positive_float(hint.get("value_m"))
        if hint_type not in SUPPORTED_HINT_TYPES:
            report["rejected"].append(_reject(hint, hint_id, "unsupported_measurement_type"))
            continue
        if value is None:
            report["rejected"].append(_reject(hint, hint_id, "missing_or_invalid_value_m"))
            continue

        try:
            if hint_type == "point_distance":
                ref = _point_distance_ref(hint, hint_id, value, references, depth_map)
                ref["weight"] = _hint_weight(hint, value)
                report["calibration_refs"].append(ref)
            elif hint_type in {"object_height", "object_width"}:
                ref = _object_size_ref(hint, hint_id, hint_type, value, references, depth_map, camera)
                ref["weight"] = _hint_weight(hint, value)
                report["calibration_refs"].append(ref)
            elif hint_type == "space_height":
                report["space_height_hints"].append(_public_hint(hint, hint_id, status="accepted"))
            elif hint_type == "segment_length":
                segment = _segment_hint(hint, hint_id, value)
                report["segment_length_hints"].append(segment)
        except ValueError as exc:
            report["rejected"].append(_reject(hint, hint_id, str(exc)))

    return report


def apply_space_height_hints(
    dimensions: Optional[Dict[str, Any]],
    space_height_hints: List[Dict[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    if dimensions is None or not space_height_hints:
        return dimensions, [], []

    chosen = sorted(space_height_hints, key=lambda item: item.get("weight", 1.0), reverse=True)[0]
    value = float(chosen["value_m"])
    updated = dict(dimensions)
    previous = updated.get("height")
    warnings: List[str] = []

    if previous is None:
        warnings.append("space_height_overrode_uncertain_estimate")
    else:
        tolerance = _measurement_tolerance(chosen, value)
        if abs(float(previous) - value) > tolerance:
            warnings.append("measurement_hint_conflicts_with_yolo_calibration")
            warnings.append("space_height_overrode_uncertain_estimate")

    updated["height"] = value
    updated["height_source"] = f"measurement_hint:{chosen['id']}"
    if previous is not None:
        updated["height_before_measurement_hint"] = float(previous)

    used = [dict(chosen, status="applied", previous_height=previous)]
    return updated, used, warnings


def evaluate_segment_length_hints(
    segment_hints: List[Dict[str, Any]],
    metric_depth: Optional[np.ndarray],
    camera: CameraModel,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    used: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    warnings: List[str] = []
    if not segment_hints:
        return used, rejected, warnings
    if metric_depth is None:
        for hint in segment_hints:
            rejected.append(dict(hint, rejected_reason="requires_metric_depth"))
        return used, rejected, warnings

    for hint in segment_hints:
        p1 = hint["points"][0]
        p2 = hint["points"][1]
        distance = _metric_segment_distance(metric_depth, camera, p1, p2)
        measured = float(hint["value_m"])
        abs_error = abs(distance - measured)
        tolerance = _measurement_tolerance(hint, measured)
        status = "consistent" if abs_error <= tolerance else "conflict"
        if status == "conflict":
            warnings.append("measurement_hint_conflicts_with_yolo_calibration")
        used.append(
            dict(
                hint,
                status=status,
                predicted_length_m=float(distance),
                abs_error_m=float(abs_error),
                tolerance_m=float(tolerance),
            )
        )
    return used, rejected, warnings


def calibration_source_counts(calibration_refs: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for ref in calibration_refs:
        source = str(ref.get("source") or "unknown")
        counts[source] = counts.get(source, 0) + 1
    return counts


def _point_distance_ref(
    hint: Dict[str, Any],
    hint_id: str,
    value: float,
    references: List[Dict[str, Any]],
    depth_map: np.ndarray,
) -> Dict[str, Any]:
    target = hint.get("target") or {}
    bbox, coords = _resolve_target(target, references, require_bbox=False)
    if coords is None and bbox is None:
        raise ValueError("missing_target_point_or_bbox")
    if bbox is not None:
        relative_depth, coords = reference_depth_from_bbox(
            depth_map,
            bbox,
            sample=target.get("sample", "center"),
            radius=int(target.get("radius", 3)),
        )
    else:
        coords = _clip_point(coords, depth_map)
        relative_depth = _sample_depth_at_point(depth_map, coords, int(target.get("radius", 3)))

    return {
        "name": hint_id,
        "name_en": "measurement_hint",
        "source": "measurement_hint",
        "hint_id": hint_id,
        "hint_type": "point_distance",
        "bbox": bbox,
        "coords": coords,
        "relative_depth": float(relative_depth),
        "distance": value,
        "distance_source": hint.get("source", "user_measurement"),
        "uncertainty_m": _positive_float(hint.get("uncertainty_m")),
    }


def _object_size_ref(
    hint: Dict[str, Any],
    hint_id: str,
    hint_type: str,
    value: float,
    references: List[Dict[str, Any]],
    depth_map: np.ndarray,
    camera: CameraModel,
) -> Dict[str, Any]:
    target = hint.get("target") or {}
    bbox, _coords = _resolve_target(target, references, require_bbox=True)
    if bbox is None:
        raise ValueError("missing_target_bbox")
    x1, y1, x2, y2 = [float(v) for v in bbox]
    pixel_height = y2 - y1
    pixel_width = x2 - x1
    if hint_type == "object_height":
        if pixel_height <= 0:
            raise ValueError("invalid_bbox_height")
        distance = float((camera.fy * value) / pixel_height)
    else:
        if pixel_width <= 0:
            raise ValueError("invalid_bbox_width")
        distance = float((camera.fx * value) / pixel_width)

    relative_depth, coords = reference_depth_from_bbox(
        depth_map,
        bbox,
        sample=target.get("sample", "center"),
        radius=int(target.get("radius", 3)),
    )
    return {
        "name": hint_id,
        "name_en": "measurement_hint",
        "source": "measurement_hint",
        "hint_id": hint_id,
        "hint_type": hint_type,
        "bbox": bbox,
        "coords": coords,
        "pixel_height": float(pixel_height),
        "pixel_width": float(pixel_width),
        "real_height": value if hint_type == "object_height" else None,
        "real_width": value if hint_type == "object_width" else None,
        "relative_depth": float(relative_depth),
        "distance": distance,
        "distance_source": hint.get("source", "user_measurement"),
        "uncertainty_m": _positive_float(hint.get("uncertainty_m")),
    }


def _segment_hint(hint: Dict[str, Any], hint_id: str, value: float) -> Dict[str, Any]:
    points = hint.get("points") or (hint.get("target") or {}).get("points")
    if not isinstance(points, list) or len(points) != 2:
        raise ValueError("segment_length_requires_two_points")
    p1 = _as_point(points[0])
    p2 = _as_point(points[1])
    if p1 is None or p2 is None:
        raise ValueError("invalid_segment_points")
    return _public_hint(hint, hint_id, status="accepted", extra={"points": [p1, p2]})


def _resolve_target(
    target: Dict[str, Any],
    references: List[Dict[str, Any]],
    require_bbox: bool,
) -> Tuple[Optional[List[int]], Optional[Tuple[int, int]]]:
    if "bbox" in target:
        return _as_bbox(target.get("bbox")), None
    if "point" in target:
        point = _as_point(target.get("point"))
        return None, point
    if "pixel" in target:
        point = _as_point(target.get("pixel"))
        return None, point

    kind = target.get("kind")
    if kind == "bbox":
        return _as_bbox(target.get("bbox")), None
    if kind == "point":
        point = _as_point(target.get("point") or target.get("pixel"))
        return None, point
    if kind == "reference":
        ref = _find_reference(target, references)
        if ref is None:
            raise ValueError("target_reference_not_found")
        return _as_bbox(ref.get("bbox")), None

    if require_bbox:
        raise ValueError("missing_target_bbox")
    raise ValueError("missing_target_point_or_bbox")


def _find_reference(target: Dict[str, Any], references: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    key = target.get("name") or target.get("id") or target.get("class")
    if key is None:
        return None
    matches = [
        ref
        for ref in references
        if key in {ref.get("name"), ref.get("id"), ref.get("class"), ref.get("name_en")}
    ]
    return matches[0] if len(matches) == 1 else None


def _metric_segment_distance(
    metric_depth: np.ndarray,
    camera: CameraModel,
    p1: Tuple[int, int],
    p2: Tuple[int, int],
) -> float:
    p1 = _clip_point(p1, metric_depth)
    p2 = _clip_point(p2, metric_depth)
    z1 = _sample_depth_at_point(metric_depth, p1, radius=1)
    z2 = _sample_depth_at_point(metric_depth, p2, radius=1)
    xyz1 = _pixel_to_camera_xyz(p1, z1, camera)
    xyz2 = _pixel_to_camera_xyz(p2, z2, camera)
    return float(np.linalg.norm(np.array(xyz1) - np.array(xyz2)))


def _pixel_to_camera_xyz(point: Tuple[int, int], z: float, camera: CameraModel) -> Tuple[float, float, float]:
    x, y = point
    return (
        float((x - camera.cx) * z / camera.fx),
        float((y - camera.cy) * z / camera.fy),
        float(z),
    )


def _sample_depth_at_point(depth_map: np.ndarray, point: Tuple[int, int], radius: int = 3) -> float:
    x, y = _clip_point(point, depth_map)
    x0 = max(0, x - radius)
    x1 = min(depth_map.shape[1], x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(depth_map.shape[0], y + radius + 1)
    return float(np.nanmedian(depth_map[y0:y1, x0:x1]))


def _clip_point(point: Tuple[int, int], depth_map: np.ndarray) -> Tuple[int, int]:
    x, y = point
    return (
        int(np.clip(x, 0, depth_map.shape[1] - 1)),
        int(np.clip(y, 0, depth_map.shape[0] - 1)),
    )


def _as_bbox(value: Any) -> Optional[List[int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 4:
        return None
    bbox = [int(round(float(v))) for v in value]
    if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
        return None
    return bbox


def _as_point(value: Any) -> Optional[Tuple[int, int]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != 2:
        return None
    return int(round(float(value[0]))), int(round(float(value[1])))


def _positive_float(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result > 0 else None


def _hint_weight(hint: Dict[str, Any], value: float) -> float:
    confidence = float(hint.get("confidence", 0.8))
    uncertainty = _positive_float(hint.get("uncertainty_m"))
    if uncertainty is None:
        return float(np.clip(confidence, 0.2, 1.5))
    relative_uncertainty = max(uncertainty / value, 0.02)
    return float(np.clip(confidence * (0.1 / relative_uncertainty), 0.2, 3.0))


def _measurement_tolerance(hint: Dict[str, Any], value: float) -> float:
    uncertainty = _positive_float(hint.get("uncertainty_m"))
    if uncertainty is not None:
        return max(0.25, uncertainty * 3)
    return max(0.25, value * 0.2)


def _public_hint(
    hint: Dict[str, Any],
    hint_id: str,
    status: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "id": hint_id,
        "type": hint.get("type"),
        "value_m": _positive_float(hint.get("value_m")),
        "uncertainty_m": _positive_float(hint.get("uncertainty_m")),
        "source": hint.get("source", "user_measurement"),
        "weight": _hint_weight(hint, float(hint.get("value_m", 1.0))) if _positive_float(hint.get("value_m")) else 0.0,
        "status": status,
    }
    if extra:
        payload.update(extra)
    return payload


def _reject(hint: Dict[str, Any], hint_id: str, reason: str) -> Dict[str, Any]:
    return _public_hint(hint, hint_id, status="rejected", extra={"rejected_reason": reason})
