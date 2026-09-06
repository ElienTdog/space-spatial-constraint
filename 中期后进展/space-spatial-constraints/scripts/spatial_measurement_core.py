"""
Shared spatial measurement utilities.

The goal of this module is to keep camera assumptions, reference validation,
depth calibration, and structure-slice dimensions in one place so pipelines do
not silently drift into different geometry.
"""

from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class CameraModel:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    source: str
    fov_degrees: Optional[float] = None

    @classmethod
    def from_image(cls, width: int, height: int, fov_degrees: float = 65.0) -> "CameraModel":
        fov_rad = np.radians(fov_degrees)
        fx = width / (2 * np.tan(fov_rad / 2))
        return cls(
            width=width,
            height=height,
            fx=float(fx),
            fy=float(fx),
            cx=width / 2,
            cy=height / 2,
            source=f"estimated_from_horizontal_fov_{fov_degrees:g}deg",
            fov_degrees=fov_degrees,
        )

    def to_dict(self) -> Dict:
        return asdict(self)


def calculate_iou(box1: Sequence[int], box2: Sequence[int]) -> float:
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    x1 = max(x1_1, x1_2)
    y1 = max(y1_1, y1_2)
    x2 = min(x2_1, x2_2)
    y2 = min(y2_1, y2_2)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - inter
    return float(inter / union) if union > 0 else 0.0


def deduplicate_dict_references(
    references: List[Dict],
    iou_threshold: float = 0.3,
    max_per_class: int = 2,
) -> Tuple[List[Dict], List[Dict]]:
    """Deduplicate dict-style references and return (kept, rejected)."""
    kept: List[Dict] = []
    rejected: List[Dict] = []

    for ref in sorted(references, key=lambda r: r.get("confidence", 0.0), reverse=True):
        duplicate = None
        for existing in kept:
            if ref.get("class") == existing.get("class") and ref.get("bbox") and existing.get("bbox"):
                if calculate_iou(ref["bbox"], existing["bbox"]) > iou_threshold:
                    duplicate = existing
                    break

        if duplicate is not None:
            item = dict(ref)
            item["rejected_reason"] = "duplicate_iou"
            rejected.append(item)
            continue

        same_class_count = sum(1 for item in kept if item.get("class") == ref.get("class"))
        if same_class_count >= max_per_class:
            item = dict(ref)
            item["rejected_reason"] = "class_limit"
            rejected.append(item)
            continue

        kept.append(ref)

    return kept, rejected


def reference_depth_from_bbox(
    depth_map: np.ndarray,
    bbox: Sequence[int],
    sample: str = "center",
    radius: int = 3,
) -> Tuple[float, Tuple[int, int]]:
    x1, y1, x2, y2 = [int(v) for v in bbox]
    if sample == "bottom_center":
        x = int((x1 + x2) / 2)
        y = int(y2)
    else:
        x = int((x1 + x2) / 2)
        y = int((y1 + y2) / 2)

    x = int(np.clip(x, 0, depth_map.shape[1] - 1))
    y = int(np.clip(y, 0, depth_map.shape[0] - 1))

    x0 = max(0, x - radius)
    x3 = min(depth_map.shape[1], x + radius + 1)
    y0 = max(0, y - radius)
    y3 = min(depth_map.shape[0], y + radius + 1)
    region = depth_map[y0:y3, x0:x3]
    return float(np.median(region)), (x, y)


def distance_from_reference_height(pixel_height: float, real_height: float, camera: CameraModel) -> float:
    if pixel_height <= 0 or real_height <= 0:
        raise ValueError("pixel_height and real_height must be positive")
    # Image height is measured on the vertical image axis, so the matching
    # focal component is fy. This remains an approximation unless camera pose,
    # lens distortion, and the reference object's orientation are known.
    return float((camera.fy * real_height) / pixel_height)


def weighted_linear_fit(x: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    A = np.column_stack([x, np.ones(len(x))])
    sqrt_w = np.sqrt(np.clip(weights, 1e-6, None))
    Aw = A * sqrt_w[:, None]
    yw = y * sqrt_w
    k, b = np.linalg.lstsq(Aw, yw, rcond=None)[0]
    return float(k), float(b)


def robust_depth_calibration(
    depth_map: np.ndarray,
    calibration_refs: List[Dict],
    max_negative_ratio: float = 0.25,
) -> Dict:
    """
    Fit metric_depth = k * relative_depth + b without forcing k positive.
    Returns a report containing kept/rejected references and failure reasons.
    """
    rejected: List[Dict] = []
    usable: List[Dict] = []

    for ref in calibration_refs:
        if ref.get("distance", 0) <= 0:
            rejected.append({**ref, "rejected_reason": "non_positive_distance"})
            continue
        x, y = ref["coords"]
        if not (0 <= y < depth_map.shape[0] and 0 <= x < depth_map.shape[1]):
            rejected.append({**ref, "rejected_reason": "coords_out_of_bounds"})
            continue
        usable.append(ref)

    if len(usable) < 2:
        return {
            "success": False,
            "failure_reasons": ["not_enough_usable_references"],
            "kept_references": usable,
            "rejected_references": rejected,
        }

    def fit(refs: List[Dict]) -> Dict:
        rel = np.array([depth_map[r["coords"][1], r["coords"][0]] for r in refs], dtype=float)
        real = np.array([r["distance"] for r in refs], dtype=float)
        weights = np.array([r.get("weight", 1.0) for r in refs], dtype=float)
        k, b = weighted_linear_fit(rel, real, weights)
        pred = k * rel + b
        residuals = real - pred
        mae = float(np.mean(np.abs(residuals)))
        rmse = float(np.sqrt(np.mean(residuals**2)))
        return {
            "k": k,
            "b": b,
            "relative_depths": rel,
            "real_distances": real,
            "predicted": pred,
            "residuals": residuals,
            "mae": mae,
            "rmse": rmse,
        }

    kept = list(usable)
    fit_result = fit(kept)

    if len(kept) >= 3:
        abs_residuals = np.abs(fit_result["residuals"])
        real = fit_result["real_distances"]
        thresholds = np.maximum(3.0, real * 0.35)
        worst = int(np.argmax(abs_residuals / thresholds))
        if abs_residuals[worst] > thresholds[worst] and len(kept) > 2:
            removed = kept.pop(worst)
            rejected.append({**removed, "rejected_reason": "large_calibration_residual"})
            fit_result = fit(kept)

    metric_depth = fit_result["k"] * depth_map + fit_result["b"]
    finite = np.isfinite(metric_depth)
    negative_ratio = float(np.mean(metric_depth[finite] <= 0)) if np.any(finite) else 1.0

    failure_reasons: List[str] = []
    quality_warnings: List[str] = []
    if (
        not np.isfinite(fit_result["k"])
        or abs(float(fit_result["k"])) <= 1e-6
    ):
        failure_reasons.append("degenerate_depth_calibration_slope")
    if negative_ratio > max_negative_ratio:
        failure_reasons.append("too_many_non_positive_metric_depth_values")
    if len({r.get("name_en") or r.get("class") for r in kept}) < 2 and len(kept) >= 3:
        quality_warnings.append("low_reference_class_diversity")
    if len(kept) < 2:
        failure_reasons.append("not_enough_references_after_filtering")

    loo = []
    if len(kept) >= 3:
        for i, ref in enumerate(kept):
            subset = kept[:i] + kept[i + 1 :]
            subset_fit = fit(subset)
            x, y = ref["coords"]
            pred = subset_fit["k"] * depth_map[y, x] + subset_fit["b"]
            loo.append({
                "name": ref.get("name") or ref.get("class"),
                "actual_distance": ref["distance"],
                "predicted_distance": float(pred),
                "abs_error": float(abs(ref["distance"] - pred)),
            })

    return {
        "success": len(failure_reasons) == 0,
        "failure_reasons": failure_reasons,
        "quality_warnings": quality_warnings,
        "scale_factor": fit_result["k"],
        "offset": fit_result["b"],
        "mae": fit_result["mae"],
        "rmse": fit_result["rmse"],
        "negative_depth_ratio": negative_ratio,
        "metric_depth_min": float(np.nanmin(metric_depth)),
        "metric_depth_max": float(np.nanmax(metric_depth)),
        "metric_depth_median": float(np.nanmedian(metric_depth)),
        "kept_references": kept,
        "rejected_references": rejected,
        "relative_depths": fit_result["relative_depths"].tolist(),
        "real_distances": fit_result["real_distances"].tolist(),
        "residuals": fit_result["residuals"].tolist(),
        "leave_one_out": loo,
        "metric_depth": metric_depth,
    }


def structure_slice_dimensions(
    metric_depth: np.ndarray,
    camera: CameraModel,
    slice_y: Optional[int] = None,
    slice_height: Optional[int] = None,
) -> Dict:
    """
    Estimate dimensions from a horizontal structure slice plus a central
    vertical band. This is still a fallback, but it avoids whole-image extrema.
    """
    h, w = metric_depth.shape
    if slice_y is None:
        slice_y = int(h * 0.60)
    if slice_height is None:
        slice_height = max(5, int(h * 0.08))

    y0 = max(0, slice_y - slice_height // 2)
    y1 = min(h, slice_y + slice_height // 2 + 1)
    band = metric_depth[y0:y1, :]
    depth_slice = np.nanmedian(band, axis=0)
    u = np.arange(w)
    x_coords = (u - camera.cx) * depth_slice / camera.fx

    valid = np.isfinite(depth_slice) & (depth_slice > 0.1) & (depth_slice < 200)
    if np.count_nonzero(valid) < max(10, w * 0.2):
        return {
            "success": False,
            "failure_reasons": ["not_enough_valid_depth_in_structure_slice"],
            "slice_y": slice_y,
            "slice_height": slice_height,
        }

    x_valid = x_coords[valid]
    z_valid = depth_slice[valid]
    x_min, x_max = np.percentile(x_valid, [5, 95])
    z_min, z_max = np.percentile(z_valid, [5, 95])

    band_half_width = max(4, int(w * 0.05))
    x0 = max(0, int(camera.cx) - band_half_width)
    x1 = min(w, int(camera.cx) + band_half_width + 1)
    central = metric_depth[:, x0:x1]
    rows = np.arange(h)[:, None]
    y_coords = (rows - camera.cy) * central / camera.fy
    central_valid = np.isfinite(central) & (central > 0.1) & (central < 200)
    if np.count_nonzero(central_valid) >= max(10, h * 0.2):
        y_min, y_max = np.percentile(y_coords[central_valid], [5, 95])
        height = float(y_max - y_min)
        y_range = [float(y_min), float(y_max)]
    else:
        height = None
        y_range = None

    contour = np.column_stack([x_valid, z_valid])
    return {
        "success": True,
        "method": "structure_slice_depth_contour",
        "width": float(x_max - x_min),
        "height": height,
        "depth": float(z_max - z_min),
        "x_range": [float(x_min), float(x_max)],
        "y_range": y_range,
        "z_range": [float(z_min), float(z_max)],
        "slice_y": int(slice_y),
        "slice_height": int(slice_height),
        "valid_slice_points": int(np.count_nonzero(valid)),
        "contour": contour,
    }
