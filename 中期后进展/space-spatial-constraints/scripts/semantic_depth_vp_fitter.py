#!/usr/bin/env python3
"""Fit a small set of semantic, depth-supported spatial boundary rays.

This deliberately does not run RGB LSD/DeepLSD or reconstruct a point cloud.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_layout_runner import DEFAULT_MODEL_DIR, read_bgr_image, verify_saved_artifacts
from semantic_structure_line_trial import person_exclusion_mask


ROLE_PAIRS = {"ceiling_wall": "ceiling", "floor_wall": "floor"}
SIDES = ("left", "right")
NATIVE_DISTANCE_PX = 1.75
MIN_NATIVE_SPAN_PX = 10.0
MIN_INLIERS = 12
QUALITY_MIN_INLIERS = 50
QUALITY_MIN_NATIVE_SPAN_PX = 40.0
QUALITY_MIN_SUPPORT_SCORE = 1.0
LOW_SUPPORT_SCORE_WARNING = 5.0
PROJECTIVE_LINE_SAMPLE_COUNT = 80
PROJECTIVE_MIN_LINE_SAMPLES = 6
PROJECTIVE_WARN_RAY_LINE_RESIDUAL_M = 0.25
PROJECTIVE_WARN_LINE_EXTRAPOLATION_RATIO = 1.0
PROJECTIVE_EXTENDED_OVERLAY_MARGIN_PX = 120.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def class_ids(model_dir: Path) -> Dict[str, int]:
    config = read_json(model_dir / "config.json")
    labels = {str(value): int(key) for key, value in config["id2label"].items()}
    required = ("wall", "floor", "ceiling", "windowpane", "person", "seat", "chair", "signboard")
    missing = [name for name in required if name not in labels]
    if missing:
        raise ValueError(f"ade20k_labels_missing:{','.join(missing)}")
    return {name: labels[name] for name in required}


def soft_probabilities(logits: np.ndarray, ids: Mapping[str, int]) -> Dict[str, np.ndarray]:
    if logits.ndim != 4 or logits.shape[0] != 1:
        raise ValueError("invalid_semantic_logits_shape")
    values = logits[0].astype(np.float32, copy=False)
    shifted = values - values.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    denominator = exp.sum(axis=0)
    return {name: exp[index] / denominator for name, index in ids.items()}


def native_depth_curvature(depth: np.ndarray, native_shape: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, float]]:
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("depth_not_finite_2d_array")
    native_height, native_width = native_shape
    resized = cv2.resize(depth.astype(np.float32, copy=False), (native_width, native_height), interpolation=cv2.INTER_AREA)
    lower, upper = np.percentile(resized, [1, 99])
    if upper <= lower:
        raise ValueError("depth_has_no_dynamic_range")
    normalized = np.clip((resized - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)
    smoothed = cv2.GaussianBlur(normalized, (0, 0), 1.0).astype(np.float32)
    curvature = np.abs(cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3))
    return curvature, {name: float(np.percentile(curvature, percentile)) for name, percentile in (("p50", 50), ("p75", 75), ("p90", 90), ("p99", 99))}


def native_exclusion_mask(image_shape: Tuple[int, int], native_shape: Tuple[int, int], probabilities: Mapping[str, np.ndarray], person_references: Path) -> np.ndarray:
    image_mask = person_exclusion_mask(person_references, image_shape)
    native_height, native_width = native_shape
    boxes = cv2.resize(image_mask.astype(np.uint8), (native_width, native_height), interpolation=cv2.INTER_NEAREST).astype(bool)
    clutter = sum(probabilities[name] for name in ("person", "seat", "chair", "signboard")) >= 0.28
    return boxes | clutter


def pair_support(probabilities: Mapping[str, np.ndarray], role: str, excluded: np.ndarray, curvature: np.ndarray, curvature_p99: float) -> np.ndarray:
    surface = probabilities[ROLE_PAIRS[role]]
    lateral = probabilities["wall"] + probabilities["windowpane"]
    near_lateral = cv2.dilate(lateral, np.ones((3, 3), dtype=np.float32))
    near_surface = cv2.dilate(surface, np.ones((3, 3), dtype=np.float32))
    semantic = np.maximum(surface * near_lateral, lateral * near_surface)
    depth = np.clip(curvature / max(curvature_p99, 1e-8), 0.0, 1.0)
    support = semantic * (0.30 + 0.70 * depth)
    support[excluded] = 0.0
    return support.astype(np.float32)


def normalize_line(line: Sequence[float]) -> np.ndarray:
    result = np.asarray(line, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("non_finite_line")
    scale = math.hypot(result[0], result[1])
    if scale < 1e-8:
        raise ValueError("degenerate_line")
    result /= scale
    if result[0] < 0 or (result[0] == 0 and result[1] < 0):
        result *= -1.0
    return result


def line_from_points(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return normalize_line(np.cross(np.r_[first, 1.0], np.r_[second, 1.0]))


def line_distances(line: np.ndarray, points: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        distances = np.abs(points @ line[:2] + line[2])
    return np.where(np.isfinite(distances), distances, np.inf)


def line_span(points: np.ndarray, line: np.ndarray) -> float:
    direction = np.array([-line[1], line[0]])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = points @ direction
    if not np.isfinite(projected).all():
        return 0.0
    return float(np.percentile(projected, 95) - np.percentile(projected, 5))


def weighted_tls(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    center = np.average(points, axis=0, weights=weights)
    centered = points - center
    covariance = (centered * weights[:, None]).T @ centered / max(float(weights.sum()), 1e-8)
    _, _, vectors = np.linalg.svd(covariance)
    normal = vectors[-1]
    return normalize_line([normal[0], normal[1], -float(normal @ center)])


def fit_weighted_line(points: np.ndarray, weights: np.ndarray, seed: int) -> Optional[Dict[str, Any]]:
    if len(points) < MIN_INLIERS:
        return None
    rng = np.random.default_rng(seed)
    probabilities = weights / max(float(weights.sum()), 1e-8)
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for _ in range(1024):
        indexes = rng.choice(len(points), size=2, replace=False, p=probabilities)
        if np.linalg.norm(points[indexes[0]] - points[indexes[1]]) < 4.0:
            continue
        try:
            line = line_from_points(points[indexes[0]], points[indexes[1]])
        except ValueError:
            continue
        distances = line_distances(line, points)
        inliers = distances <= NATIVE_DISTANCE_PX
        if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], line) < MIN_NATIVE_SPAN_PX:
            continue
        score = float(weights[inliers].sum())
        if best is None or score > best[2]:
            best = (line, inliers, score)
    if best is None:
        return None
    refined = weighted_tls(points[best[1]], weights[best[1]])
    distances = line_distances(refined, points)
    inliers = distances <= NATIVE_DISTANCE_PX
    if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], refined) < MIN_NATIVE_SPAN_PX:
        return None
    return {"line": refined, "inliers": inliers, "score": float(weights[inliers].sum())}


def intersections(lines: Sequence[Mapping[str, Any]], shape: Tuple[int, int]) -> Dict[str, Any]:
    candidates: List[np.ndarray] = []
    for first, second in itertools.combinations(lines, 2):
        point = np.cross(first["line"], second["line"])
        if abs(point[2]) < 1e-7:
            continue
        point /= point[2]
        if np.linalg.norm(point[:2] - np.array([shape[1] / 2.0, shape[0] / 2.0])) <= math.hypot(*shape) * 3.0:
            candidates.append(point[:2])
    if not candidates:
        return {"accepted": False, "reason": "no_nonparallel_boundary_pairs", "point": None}
    best: Optional[Tuple[np.ndarray, List[int], float]] = None
    for point in candidates:
        distances = [float(abs(item["line"][0] * point[0] + item["line"][1] * point[1] + item["line"][2])) for item in lines]
        inliers = [index for index, distance in enumerate(distances) if distance <= NATIVE_DISTANCE_PX]
        residual = float(np.mean([distances[index] for index in inliers])) if inliers else float("inf")
        if best is None or len(inliers) > len(best[1]) or (len(inliers) == len(best[1]) and residual < best[2]):
            best = (point, inliers, residual)
    assert best is not None
    accepted = len(best[1]) >= 3 and len(best[1]) / len(lines) >= 0.5
    return {"accepted": accepted, "point": [round(float(best[0][0]), 6), round(float(best[0][1]), 6)], "inlier_indices": best[1], "mean_residual_native_px": round(best[2], 6), "reason": None if accepted else "insufficient_shared_vp_support"}


def refit_through_vp(points: np.ndarray, weights: np.ndarray, vp: np.ndarray, raw_line: np.ndarray) -> Optional[Dict[str, Any]]:
    direction = np.array([-raw_line[1], raw_line[0]])
    base_angle = math.atan2(direction[1], direction[0])
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for angle in np.linspace(base_angle - math.radians(15), base_angle + math.radians(15), 121):
        direction = np.array([math.cos(angle), math.sin(angle)])
        line = normalize_line([-direction[1], direction[0], direction[1] * vp[0] - direction[0] * vp[1]])
        distances = line_distances(line, points)
        inliers = distances <= NATIVE_DISTANCE_PX
        if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], line) < MIN_NATIVE_SPAN_PX:
            continue
        score = float(weights[inliers].sum())
        if best is None or score > best[2]:
            best = (line, inliers, score)
    if best is None:
        return None
    return {"line": best[0], "inliers": best[1], "score": best[2]}


def endpoints(points: np.ndarray, line: np.ndarray) -> List[List[float]]:
    direction = np.array([-line[1], line[0]])
    origin = -line[2] * line[:2]
    if not np.isfinite(origin).all() or not np.isfinite(direction).all():
        raise ValueError("line_endpoint_projection_not_finite")
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projection = points @ direction
    finite = np.isfinite(projection)
    if int(finite.sum()) < 2:
        raise ValueError("line_endpoint_projection_not_finite")
    projection = projection[finite]
    start, end = np.percentile(projection, [5, 95])
    return [[round(float(value), 6) for value in origin + direction * start], [round(float(value), 6) for value in origin + direction * end]]


def split_occlusion_segments(native_endpoints: Sequence[Sequence[float]], excluded: np.ndarray) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    first, second = (np.asarray(point, dtype=np.float64) for point in native_endpoints)
    samples = np.linspace(0.0, 1.0, 128)
    points = first[None, :] + (second - first)[None, :] * samples[:, None]
    xs = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, excluded.shape[1] - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, excluded.shape[0] - 1)
    hidden = excluded[ys, xs]
    observed: List[List[List[float]]] = []
    inferred: List[List[List[float]]] = []
    start = 0
    while start < len(hidden):
        value = bool(hidden[start])
        end = start + 1
        while end < len(hidden) and bool(hidden[end]) == value:
            end += 1
        if end - start >= 3:
            segment = [[round(float(value), 6) for value in points[start]], [round(float(value), 6) for value in points[end - 1]]]
            (inferred if value else observed).append(segment)
        start = end
    return observed, inferred


def fit_roles(probabilities: Mapping[str, np.ndarray], supports: Mapping[str, np.ndarray], excluded: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    height, width = excluded.shape
    raw: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for role, support in supports.items():
        threshold = max(float(np.percentile(support[support > 0], 78)) if np.any(support > 0) else 1.0, 1e-6)
        for side in SIDES:
            region = support >= threshold
            if side == "left":
                region[:, width // 2:] = False
            else:
                region[:, :width // 2] = False
            ys, xs = np.nonzero(region)
            points = np.c_[xs.astype(np.float64), ys.astype(np.float64)]
            weights = support[ys, xs].astype(np.float64)
            grouped[(role, side)] = (points, weights)
            fitted = fit_weighted_line(points, weights, seed=20260622 + len(raw))
            if fitted is None:
                continue
            raw.append({"role": role, "side": side, **fitted})
    vp = intersections(raw, (height, width))
    if vp["accepted"]:
        vp_point = np.asarray(vp["point"], dtype=np.float64)
        for item in raw:
            points, weights = grouped[(item["role"], item["side"])]
            refined = refit_through_vp(points, weights, vp_point, item["line"])
            if refined is not None:
                item.update(refined)
                item["vp_constrained"] = True
            else:
                item["vp_constrained"] = False
    for item in raw:
        points, weights = grouped[(item["role"], item["side"])]
        inlier_points = points[item["inliers"]]
        item["native_endpoints"] = endpoints(inlier_points, item["line"])
        lateral = probabilities["wall"] + probabilities["windowpane"]
        ys = np.clip(np.rint(inlier_points[:, 1]).astype(np.int32), 0, height - 1)
        xs = np.clip(np.rint(inlier_points[:, 0]).astype(np.int32), 0, width - 1)
        glass_ratio = float(np.mean(probabilities["windowpane"][ys, xs] / np.maximum(lateral[ys, xs], 1e-8)))
        item["boundary_material"] = "glass_partition" if glass_ratio >= 0.35 else "opaque_wall"
        item["glass_support_ratio"] = round(glass_ratio, 6)
        item["accepted"] = bool(len(inlier_points) >= MIN_INLIERS and line_span(inlier_points, item["line"]) >= MIN_NATIVE_SPAN_PX)
    return raw, vp


def map_endpoints(native_endpoints: Sequence[Sequence[float]], native_shape: Tuple[int, int], image_shape: Tuple[int, int]) -> List[List[float]]:
    native_height, native_width = native_shape
    image_height, image_width = image_shape
    return [[round(float(point[0] * image_width / native_width), 5), round(float(point[1] * image_height / native_height), 5)] for point in native_endpoints]


def public_lines(raw_lines: Iterable[Mapping[str, Any]], native_shape: Tuple[int, int], image_shape: Tuple[int, int], vp: Mapping[str, Any], excluded: np.ndarray) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    vp_point = np.asarray(vp["point"], dtype=np.float64) if vp.get("accepted") else None
    for item in raw_lines:
        line = item["line"]
        start, end = item["native_endpoints"]
        sample = np.linspace(0.0, 1.0, 128)
        xs = np.clip(np.rint(start[0] + (end[0] - start[0]) * sample).astype(np.int32), 0, excluded.shape[1] - 1)
        ys = np.clip(np.rint(start[1] + (end[1] - start[1]) * sample).astype(np.int32), 0, excluded.shape[0] - 1)
        hidden = excluded[ys, xs]
        observed_segments, inferred_segments = split_occlusion_segments(item["native_endpoints"], excluded)
        before = bool(np.any(~hidden[:32]))
        after = bool(np.any(~hidden[-32:]))
        occlusion_inferred = bool(inferred_segments and before and after)
        output.append({
            "id": f"{item['side']}_{item['role']}",
            "side": item["side"],
            "boundary_kind": item["role"],
            "boundary_material": item["boundary_material"],
            "status": "accepted" if item["accepted"] and vp.get("accepted") else "partial",
            "native_endpoints": item["native_endpoints"],
            "image_endpoints": map_endpoints(item["native_endpoints"], native_shape, image_shape),
            "occlusion_inferred": occlusion_inferred,
            "observed_segments": [map_endpoints(segment, native_shape, image_shape) for segment in observed_segments],
            "inferred_segments": [map_endpoints(segment, native_shape, image_shape) for segment in inferred_segments],
            "evidence": {"semantic_depth_support_score": round(float(item["score"]), 6), "inlier_count": int(item["inliers"].sum()), "glass_support_ratio": item["glass_support_ratio"], "vp_constrained": bool(item.get("vp_constrained", False)), "vp_point_native": [round(float(value), 6) for value in vp_point] if vp_point is not None else None},
        })
    return output


def quality_line_span_px(line: Mapping[str, Any]) -> float:
    evidence = line.get("evidence", {})
    if evidence.get("native_span_px") is not None:
        return float(evidence["native_span_px"])
    endpoints_value = line.get("image_endpoints")
    if isinstance(endpoints_value, list) and len(endpoints_value) == 2:
        first, second = (np.asarray(point, dtype=np.float64) for point in endpoints_value)
        return float(np.linalg.norm(second - first))
    return 0.0


def semantic_depth_vp_quality(lines: Sequence[Mapping[str, Any]], vp: Mapping[str, Any]) -> Dict[str, Any]:
    """Return the conservative eligibility gate for using fitted lines in dimensions."""
    warnings: List[str] = []
    rejected: List[Dict[str, Any]] = []
    accepted = [line for line in lines if line.get("status") == "accepted"]
    required = {(side, role) for side in SIDES for role in ROLE_PAIRS}
    present = {(line.get("side"), line.get("boundary_kind")) for line in accepted}
    if not vp.get("accepted"):
        rejected.append({"reason": "semantic_depth_vp_not_accepted", "vp": vp})
    missing = sorted(required - present)
    for side, role in missing:
        rejected.append({"reason": "required_boundary_missing", "side": side, "boundary_kind": role})

    for line in accepted:
        evidence = line.get("evidence", {})
        score = float(evidence.get("semantic_depth_support_score") or 0.0)
        inliers = int(evidence.get("inlier_count") or 0)
        span = quality_line_span_px(line)
        reasons = []
        if inliers < QUALITY_MIN_INLIERS:
            reasons.append("not_enough_line_inliers")
        if span < QUALITY_MIN_NATIVE_SPAN_PX:
            reasons.append("line_native_span_too_short")
        if score < QUALITY_MIN_SUPPORT_SCORE:
            reasons.append("line_support_score_too_low")
        if reasons:
            rejected.append({
                "id": line.get("id"),
                "side": line.get("side"),
                "boundary_kind": line.get("boundary_kind"),
                "reasons": reasons,
                "span_px": round(span, 6),
                "evidence": evidence,
            })
        elif score < LOW_SUPPORT_SCORE_WARNING:
            warnings.append(f"semantic_depth_vp_{line.get('id')}_low_support")

    return {
        "passed": bool(not rejected),
        "required_boundaries": sorted(f"{side}_{role}" for side, role in required),
        "accepted_count": len(accepted),
        "rejected": rejected,
        "warnings": warnings,
        "thresholds": {
            "min_inliers": QUALITY_MIN_INLIERS,
            "min_native_span_px": QUALITY_MIN_NATIVE_SPAN_PX,
            "min_support_score": QUALITY_MIN_SUPPORT_SCORE,
            "low_support_warning_score": LOW_SUPPORT_SCORE_WARNING,
        },
    }


def _load_references(references_path: Path) -> List[Dict[str, Any]]:
    value = read_json(references_path)
    if isinstance(value, dict):
        value = value.get("references", [])
    if not isinstance(value, list):
        raise ValueError("references_not_a_list_or_references_object")
    return [dict(item) for item in value if isinstance(item, dict)]


def _bbox_values(reference: Mapping[str, Any]) -> Optional[Tuple[float, float, float, float]]:
    bbox = reference.get("bbox")
    if not isinstance(bbox, list) or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(value) for value in bbox]
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _reference_name(reference: Mapping[str, Any], index: int) -> str:
    return str(reference.get("name") or reference.get("id") or reference.get("class") or f"reference_{index}")


def _class_name(reference: Mapping[str, Any]) -> str:
    return str(reference.get("class") or reference.get("name") or "").lower()


def _non_person_anchor_kind(class_name: str) -> str:
    if any(token in class_name for token in ("sign", "board", "indicator", "panel", "notice", "plaque")):
        return "hanging_or_wall_mounted_reference"
    return "non_person_reference"


def anchor_candidates(
    references_path: Path,
    metric_depth: Optional[np.ndarray] = None,
    image_shape: Optional[Tuple[int, int]] = None,
    preferred_anchor_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return ranked anchor candidates without assuming non-person objects touch the floor."""
    references = _load_references(references_path)
    if image_shape is None and metric_depth is not None:
        image_shape = metric_depth.shape[:2]
    height = float(image_shape[0]) if image_shape else None
    width = float(image_shape[1]) if image_shape else None
    output: List[Dict[str, Any]] = []

    for index, reference in enumerate(references):
        bbox = _bbox_values(reference)
        if bbox is None:
            continue
        x1, y1, x2, y2 = bbox
        class_name = _class_name(reference)
        is_person = "person" in class_name
        name = _reference_name(reference, index)
        confidence = float(reference.get("confidence", 1.0) or 0.0)
        anchor_pixel = [(x1 + x2) / 2.0, y2] if is_person else [(x1 + x2) / 2.0, (y1 + y2) / 2.0]
        depth_m = _sample_metric_depth(metric_depth, anchor_pixel) if metric_depth is not None else None
        depth_valid = bool(depth_m is not None and np.isfinite(depth_m) and depth_m > 0.1)

        edge_penalty = 0.0
        centrality_x = 0.5
        if width and height:
            margin = min(x1, y1, width - x2, height - y2)
            edge_penalty = float(np.clip(1.0 - margin / max(0.08 * min(width, height), 1.0), 0.0, 1.0))
            centrality_x = float(np.clip(1.0 - abs(((x1 + x2) / 2.0) / width - 0.5) * 2.0, 0.0, 1.0))

        if is_person:
            score = 0.45 * confidence + 0.30 * centrality_x + 0.15 * float(depth_valid) + 0.10 * (1.0 - edge_penalty)
            eligible = depth_valid
            reason = "person_bottom_center_ground_contact"
            warnings = [] if depth_valid else ["person_anchor_depth_invalid"]
        else:
            score = 0.10 * confidence + 0.05 * centrality_x
            eligible = False
            reason = _non_person_anchor_kind(class_name)
            warnings = ["non_person_anchor_without_ground_contact_not_used_for_slice"]

        if preferred_anchor_name and name == preferred_anchor_name:
            score += 10.0

        output.append({
            "name": name,
            "class": reference.get("class"),
            "bbox": reference.get("bbox"),
            "confidence": reference.get("confidence"),
            "anchor_type": "person" if is_person else "non_person",
            "anchor_ground_contact": bool(is_person),
            "anchor_pixel": [round(float(anchor_pixel[0]), 5), round(float(anchor_pixel[1]), 5)],
            "anchor_depth_m": round(float(depth_m), 6) if depth_m is not None else None,
            "eligible_for_slice": bool(eligible),
            "score": round(float(score), 6),
            "selection_reason": reason,
            "warnings": warnings,
        })

    return sorted(output, key=lambda item: item["score"], reverse=True)


def select_person_anchor(
    references_path: Path,
    metric_depth: Optional[np.ndarray] = None,
    image_shape: Optional[Tuple[int, int]] = None,
    preferred_anchor_name: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Select a person ground anchor. Non-person references are reported but not used."""
    candidates = anchor_candidates(references_path, metric_depth, image_shape, preferred_anchor_name)
    if preferred_anchor_name:
        explicit = next((item for item in candidates if item["name"] == preferred_anchor_name), None)
        if explicit is None:
            return {
                "success": False,
                "failure_reasons": ["slice_anchor_name_not_found"],
                "requested_anchor_name": preferred_anchor_name,
                "candidates": candidates,
            }
        if explicit.get("anchor_type") != "person":
            return {
                "success": False,
                "failure_reasons": ["non_person_anchor_without_ground_contact_not_used_for_slice"],
                "requested_anchor_name": preferred_anchor_name,
                "selected_candidate": explicit,
                "candidates": candidates,
            }
        if not explicit.get("eligible_for_slice"):
            return {
                "success": False,
                "failure_reasons": ["person_anchor_depth_invalid"],
                "requested_anchor_name": preferred_anchor_name,
                "selected_candidate": explicit,
                "candidates": candidates,
            }
        return {**explicit, "candidates": candidates, "explicitly_requested": True}

    for candidate in candidates:
        if candidate.get("anchor_type") == "person" and candidate.get("eligible_for_slice"):
            return {**candidate, "candidates": candidates, "explicitly_requested": False}
    return None


def _sample_metric_depth(metric_depth: np.ndarray, point: Sequence[float], radius: int = 5) -> Optional[float]:
    x = int(round(float(point[0])))
    y = int(round(float(point[1])))
    if x < 0 or y < 0 or x >= metric_depth.shape[1] or y >= metric_depth.shape[0]:
        return None
    x0 = max(0, x - radius)
    x1 = min(metric_depth.shape[1], x + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(metric_depth.shape[0], y + radius + 1)
    values = metric_depth[y0:y1, x0:x1]
    values = values[np.isfinite(values) & (values > 0.1) & (values < 200)]
    if values.size == 0:
        return None
    return float(np.median(values))


def _camera_value(camera: Any, key: str) -> float:
    if isinstance(camera, Mapping):
        return float(camera[key])
    return float(getattr(camera, key))


def _project_pixel(point: Sequence[float], depth_m: float, camera: Any) -> List[float]:
    x, y = float(point[0]), float(point[1])
    return [
        float((x - _camera_value(camera, "cx")) * depth_m / _camera_value(camera, "fx")),
        float((y - _camera_value(camera, "cy")) * depth_m / _camera_value(camera, "fy")),
        float(depth_m),
    ]


def _pixel_from_xyz(point: Sequence[float], camera: Any) -> List[float]:
    x, y, z = [float(value) for value in point]
    if not np.isfinite([x, y, z]).all() or z <= 1e-6:
        raise ValueError("invalid_camera_point_for_projection")
    return [
        float(_camera_value(camera, "fx") * x / z + _camera_value(camera, "cx")),
        float(_camera_value(camera, "fy") * y / z + _camera_value(camera, "cy")),
    ]


def _sample_image_segment(first: Sequence[float], second: Sequence[float], count: int) -> np.ndarray:
    start = np.asarray(first, dtype=np.float64)
    end = np.asarray(second, dtype=np.float64)
    t = np.linspace(0.0, 1.0, count)
    return start[None, :] + (end - start)[None, :] * t[:, None]


def _line_samples_3d(line: Mapping[str, Any], metric_depth: np.ndarray, camera: Any) -> np.ndarray:
    endpoints_value = line.get("image_endpoints")
    if not isinstance(endpoints_value, list) or len(endpoints_value) != 2:
        return np.empty((0, 3), dtype=np.float64)
    pixels = _sample_image_segment(endpoints_value[0], endpoints_value[1], PROJECTIVE_LINE_SAMPLE_COUNT)
    points = []
    for pixel in pixels:
        if pixel[0] < 0 or pixel[1] < 0 or pixel[0] >= metric_depth.shape[1] or pixel[1] >= metric_depth.shape[0]:
            continue
        depth_m = _sample_metric_depth(metric_depth, pixel, radius=3)
        if depth_m is None:
            continue
        xyz = _project_pixel(pixel, depth_m, camera)
        if np.isfinite(xyz).all():
            points.append(xyz)
    return np.asarray(points, dtype=np.float64)


def _fit_3d_line(points: np.ndarray) -> Dict[str, Any]:
    if points.shape[0] < PROJECTIVE_MIN_LINE_SAMPLES:
        raise ValueError("not_enough_3d_line_samples")
    origin = points.mean(axis=0)
    centered = points - origin
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    direction = vh[0]
    norm = float(np.linalg.norm(direction))
    if norm < 1e-9:
        raise ValueError("degenerate_3d_line_fit")
    direction = direction / norm
    projections = centered @ direction
    return {"origin": origin, "direction": direction, "projections": projections, "sample_count": int(points.shape[0])}


def _line_by_role(lines: Sequence[Mapping[str, Any]]) -> Dict[Tuple[str, str], Mapping[str, Any]]:
    return {
        (str(line.get("side")), str(line.get("boundary_kind"))): line
        for line in lines
        if line.get("status") == "accepted"
    }


def _image_line_from_public_line(line: Mapping[str, Any]) -> np.ndarray:
    endpoints_value = line.get("image_endpoints")
    if not isinstance(endpoints_value, list) or len(endpoints_value) != 2:
        raise ValueError("structure_line_missing_image_endpoints")
    return line_from_points(np.asarray(endpoints_value[0], dtype=np.float64), np.asarray(endpoints_value[1], dtype=np.float64))


def _intersect_image_lines(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    point = np.cross(first, second)
    if abs(float(point[2])) < 1e-8:
        raise ValueError("projective_slice_parallel_lines")
    point = point[:2] / point[2]
    if not np.isfinite(point).all():
        raise ValueError("projective_slice_intersection_not_finite")
    return point.astype(np.float64, copy=False)


def _image_line_distance(line: np.ndarray, point: Sequence[float]) -> float:
    pixel = np.asarray(point, dtype=np.float64)
    return float(abs(line[0] * pixel[0] + line[1] * pixel[1] + line[2]))


def _point_outside_image(point: Sequence[float], image_shape: Tuple[int, int]) -> bool:
    height, width = image_shape
    x, y = float(point[0]), float(point[1])
    return bool(x < 0.0 or y < 0.0 or x >= float(width) or y >= float(height))


def _endpoint_extrapolation_ratio(line: Mapping[str, Any], point: Sequence[float]) -> float:
    endpoints_value = line.get("image_endpoints")
    if not isinstance(endpoints_value, list) or len(endpoints_value) != 2:
        return float("inf")
    first = np.asarray(endpoints_value[0], dtype=np.float64)
    second = np.asarray(endpoints_value[1], dtype=np.float64)
    pixel = np.asarray(point, dtype=np.float64)
    direction = second - first
    span = float(np.linalg.norm(direction))
    if span < 1e-8:
        return float("inf")
    unit = direction / span
    value = float((pixel - first) @ unit)
    outside = max(-value, 0.0, value - span)
    return float(outside / max(span, 1e-8))


def projective_slice_corners(lines: Sequence[Mapping[str, Any]], anchor_pixel: Sequence[float], image_shape: Tuple[int, int]) -> Dict[str, Any]:
    """Construct the anchor slice from 2D projective intersections before metric estimation."""
    required = {
        "left_floor": ("left", "floor_wall"),
        "right_floor": ("right", "floor_wall"),
        "left_ceiling": ("left", "ceiling_wall"),
        "right_ceiling": ("right", "ceiling_wall"),
    }
    indexed = _line_by_role(lines)
    missing = [name for name, key in required.items() if key not in indexed]
    if missing:
        return {"success": False, "failure_reasons": ["semantic_depth_vp_required_boundary_missing"], "missing_boundaries": missing}

    anchor = np.asarray(anchor_pixel, dtype=np.float64)
    if anchor.shape != (2,) or not np.isfinite(anchor).all():
        return {"success": False, "failure_reasons": ["projective_slice_anchor_pixel_invalid"]}

    try:
        structure_lines = {name: _image_line_from_public_line(indexed[key]) for name, key in required.items()}
        bottom_edge = normalize_line([0.0, 1.0, -float(anchor[1])])
        left_floor = _intersect_image_lines(structure_lines["left_floor"], bottom_edge)
        right_floor = _intersect_image_lines(structure_lines["right_floor"], bottom_edge)
        left_vertical = normalize_line([1.0, 0.0, -float(left_floor[0])])
        right_vertical = normalize_line([1.0, 0.0, -float(right_floor[0])])
        left_ceiling = _intersect_image_lines(structure_lines["left_ceiling"], left_vertical)
        right_ceiling = _intersect_image_lines(structure_lines["right_ceiling"], right_vertical)
    except ValueError as exc:
        return {"success": False, "failure_reasons": [str(exc)]}

    corners = {
        "left_floor": left_floor,
        "right_floor": right_floor,
        "left_ceiling": left_ceiling,
        "right_ceiling": right_ceiling,
    }
    slice_boundaries = {
        "bottom_edge": bottom_edge,
        "left_vertical": left_vertical,
        "right_vertical": right_vertical,
    }
    corner_slice_lines = {
        "left_floor": bottom_edge,
        "right_floor": bottom_edge,
        "left_ceiling": left_vertical,
        "right_ceiling": right_vertical,
    }
    evidence: Dict[str, Any] = {}
    warnings: List[str] = []
    for corner_name, pixel in corners.items():
        source_line = indexed[required[corner_name]]
        outside = _point_outside_image(pixel, image_shape)
        if outside:
            warnings.append(f"semantic_depth_vp_{corner_name}_intersection_outside_image")
        evidence[corner_name] = {
            "pixel": [round(float(value), 5) for value in pixel],
            "structure_line_id": source_line.get("id"),
            "structure_line_distance_px": round(_image_line_distance(structure_lines[corner_name], pixel), 8),
            "slice_boundary_distance_px": round(_image_line_distance(corner_slice_lines[corner_name], pixel), 8),
            "structure_line_extrapolation_ratio": round(_endpoint_extrapolation_ratio(source_line, pixel), 6),
            "outside_image": outside,
        }

    if float(left_floor[0]) >= float(right_floor[0]):
        warnings.append("semantic_depth_vp_projective_floor_intersections_crossed")

    return {
        "success": True,
        "corners_pixel": {name: [round(float(value), 5) for value in pixel] for name, pixel in corners.items()},
        "projective_intersection_evidence": evidence,
        "slice_boundaries": {name: [round(float(value), 8) for value in line] for name, line in slice_boundaries.items()},
        "warnings": warnings,
        "required_boundaries": {name: indexed[key].get("id") for name, key in required.items()},
    }


def _camera_ray_from_pixel(point: Sequence[float], camera: Any) -> np.ndarray:
    x, y = float(point[0]), float(point[1])
    ray = np.asarray([
        (x - _camera_value(camera, "cx")) / _camera_value(camera, "fx"),
        (y - _camera_value(camera, "cy")) / _camera_value(camera, "fy"),
        1.0,
    ], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    if norm < 1e-9 or not np.isfinite(ray).all():
        raise ValueError("projective_slice_invalid_camera_ray")
    return ray / norm


def _closest_3d_line_point_to_camera_ray(line_3d: Mapping[str, Any], pixel: Sequence[float], camera: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    origin = np.asarray(line_3d["origin"], dtype=np.float64)
    direction = np.asarray(line_3d["direction"], dtype=np.float64)
    ray = _camera_ray_from_pixel(pixel, camera)
    matrix = np.column_stack([direction, -ray])
    solution, _, _, _ = np.linalg.lstsq(matrix, -origin, rcond=None)
    line_parameter = float(solution[0])
    ray_parameter = float(solution[1])
    line_point = origin + direction * line_parameter
    ray_point = ray * ray_parameter
    residual = float(np.linalg.norm(line_point - ray_point))
    if not np.isfinite(line_point).all() or not np.isfinite(ray_point).all() or not np.isfinite(residual):
        raise ValueError("projective_slice_ray_line_intersection_not_finite")
    if ray_parameter <= 0.0 or line_point[2] <= 1e-6:
        raise ValueError("projective_slice_corner_behind_camera")

    projections = np.asarray(line_3d["projections"], dtype=np.float64)
    min_t = float(np.min(projections))
    max_t = float(np.max(projections))
    span = max(max_t - min_t, 1e-8)
    extrapolation = max(min_t - line_parameter, 0.0, line_parameter - max_t)
    evidence = {
        "line_3d_sample_count": int(line_3d["sample_count"]),
        "line_parameter_m": round(line_parameter, 6),
        "observed_parameter_range_m": [round(min_t, 6), round(max_t, 6)],
        "line_extrapolation_m": round(float(extrapolation), 6),
        "line_extrapolation_ratio": round(float(extrapolation / span), 6),
        "ray_parameter_m": round(ray_parameter, 6),
        "ray_line_residual_m": round(residual, 6),
    }
    return line_point, evidence


def _segment_for_line_in_box(line: np.ndarray, min_x: float, min_y: float, max_x: float, max_y: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    candidates: List[np.ndarray] = []
    for x in (min_x, max_x):
        if abs(float(line[1])) > 1e-8:
            y = -(line[0] * x + line[2]) / line[1]
            if min_y - 1e-6 <= y <= max_y + 1e-6:
                candidates.append(np.asarray([x, y], dtype=np.float64))
    for y in (min_y, max_y):
        if abs(float(line[0])) > 1e-8:
            x = -(line[1] * y + line[2]) / line[0]
            if min_x - 1e-6 <= x <= max_x + 1e-6:
                candidates.append(np.asarray([x, y], dtype=np.float64))
    if len(candidates) < 2:
        return None
    best = (candidates[0], candidates[1], -1.0)
    for first, second in itertools.combinations(candidates, 2):
        distance = float(np.linalg.norm(first - second))
        if distance > best[2]:
            best = (first, second, distance)
    return best[0], best[1]


def _draw_extended_projective_overlay(
    image: np.ndarray,
    lines: Sequence[Mapping[str, Any]],
    corners_pixel: Mapping[str, Sequence[float]],
    anchor_pixel: Sequence[float],
    output_path: Path,
) -> Optional[Path]:
    height, width = image.shape[:2]
    points = [np.asarray(value, dtype=np.float64) for value in corners_pixel.values()]
    if not any(_point_outside_image(point, (height, width)) for point in points):
        return None
    xs = [0.0, float(width), *(float(point[0]) for point in points)]
    ys = [0.0, float(height), *(float(point[1]) for point in points)]
    min_x = math.floor(min(xs) - PROJECTIVE_EXTENDED_OVERLAY_MARGIN_PX)
    min_y = math.floor(min(ys) - PROJECTIVE_EXTENDED_OVERLAY_MARGIN_PX)
    max_x = math.ceil(max(xs) + PROJECTIVE_EXTENDED_OVERLAY_MARGIN_PX)
    max_y = math.ceil(max(ys) + PROJECTIVE_EXTENDED_OVERLAY_MARGIN_PX)
    canvas_width = int(max_x - min_x)
    canvas_height = int(max_y - min_y)
    if canvas_width <= 0 or canvas_height <= 0 or canvas_width > 16000 or canvas_height > 16000:
        return None

    canvas = np.full((canvas_height, canvas_width, 3), 245, dtype=np.uint8)
    offset = np.asarray([-min_x, -min_y], dtype=np.float64)
    x0, y0 = int(offset[0]), int(offset[1])
    canvas[y0:y0 + height, x0:x0 + width] = image
    cv2.rectangle(canvas, (x0, y0), (x0 + width, y0 + height), (210, 210, 210), 2, cv2.LINE_AA)

    for item in lines:
        if item.get("status") != "accepted":
            continue
        try:
            image_line = _image_line_from_public_line(item)
        except ValueError:
            continue
        segment = _segment_for_line_in_box(image_line, min_x, min_y, max_x, max_y)
        if segment is None:
            continue
        color = (0, 0, 255) if item.get("boundary_kind") == "ceiling_wall" else (255, 0, 0)
        first = np.rint(segment[0] + offset).astype(int)
        second = np.rint(segment[1] + offset).astype(int)
        cv2.line(canvas, tuple(first), tuple(second), color, 5, cv2.LINE_AA)

    polygon_order = ["left_floor", "right_floor", "right_ceiling", "left_ceiling"]
    polygon = np.asarray([corners_pixel[name] for name in polygon_order], dtype=np.float64) + offset[None, :]
    cv2.polylines(canvas, [np.rint(polygon).astype(np.int32)], isClosed=True, color=(255, 80, 0), thickness=9, lineType=cv2.LINE_AA)
    for point in polygon:
        cv2.circle(canvas, tuple(np.rint(point).astype(int)), 11, (255, 80, 0), -1, cv2.LINE_AA)
    anchor = np.asarray(anchor_pixel, dtype=np.float64) + offset
    cv2.circle(canvas, tuple(np.rint(anchor).astype(int)), 16, (0, 255, 0), -1, cv2.LINE_AA)

    extended_path = output_path.with_name(f"{output_path.stem}.extended{output_path.suffix}")
    save_image(extended_path, canvas)
    return extended_path


def _build_projective_anchor_slice_for_anchor(
    image_path: Path,
    lines: Sequence[Mapping[str, Any]],
    anchor: Mapping[str, Any],
    metric_depth: np.ndarray,
    camera: Any,
    fallback_dimensions: Optional[Mapping[str, Any]],
    overlay_path: Path,
) -> Dict[str, Any]:
    """Build a person-anchored projective slice from structure-line intersections."""
    warnings: List[str] = []
    anchor_depth = anchor.get("anchor_depth_m")
    if anchor_depth is None:
        return {"success": False, "failure_reasons": ["semantic_depth_vp_person_anchor_depth_missing"], "origin_anchor": anchor, "anchor_candidates": anchor.get("candidates", []), "warnings": warnings}

    required = {
        "left_floor": ("left", "floor_wall"),
        "right_floor": ("right", "floor_wall"),
        "left_ceiling": ("left", "ceiling_wall"),
        "right_ceiling": ("right", "ceiling_wall"),
    }
    indexed = _line_by_role(lines)
    missing = [name for name, key in required.items() if key not in indexed]
    if missing:
        return {"success": False, "failure_reasons": ["semantic_depth_vp_required_boundary_missing"], "missing_boundaries": missing, "origin_anchor": anchor, "anchor_candidates": anchor.get("candidates", []), "warnings": warnings}

    projective = projective_slice_corners(lines, anchor["anchor_pixel"], metric_depth.shape[:2])
    warnings.extend(projective.get("warnings", []))
    if not projective.get("success"):
        return {
            "success": False,
            "failure_reasons": projective.get("failure_reasons", ["projective_slice_construction_failed"]),
            "origin_anchor": anchor,
            "anchor_candidates": anchor.get("candidates", []),
            "warnings": warnings,
        }

    corners_xyz: Dict[str, List[float]] = {}
    corners_pixel: Dict[str, List[float]] = projective["corners_pixel"]
    line_evidence: Dict[str, Any] = {}
    try:
        for corner_name, key in required.items():
            source_line = indexed[key]
            samples = _line_samples_3d(source_line, metric_depth, camera)
            line_fit = _fit_3d_line(samples)
            xyz, evidence = _closest_3d_line_point_to_camera_ray(line_fit, corners_pixel[corner_name], camera)
            if evidence["ray_line_residual_m"] > PROJECTIVE_WARN_RAY_LINE_RESIDUAL_M:
                warnings.append(f"semantic_depth_vp_{corner_name}_ray_line_residual_high")
            if evidence["line_extrapolation_ratio"] > PROJECTIVE_WARN_LINE_EXTRAPOLATION_RATIO:
                warnings.append(f"semantic_depth_vp_{corner_name}_structure_line_extrapolated")
            corners_xyz[corner_name] = [round(float(value), 6) for value in xyz]
            line_evidence[corner_name] = {**evidence, "line_id": source_line.get("id")}
    except ValueError as exc:
        return {
            "success": False,
            "failure_reasons": [str(exc)],
            "origin_anchor": anchor,
            "anchor_candidates": anchor.get("candidates", []),
            "warnings": warnings,
        }

    left_floor = np.asarray(corners_xyz["left_floor"], dtype=np.float64)
    right_floor = np.asarray(corners_xyz["right_floor"], dtype=np.float64)
    left_ceiling = np.asarray(corners_xyz["left_ceiling"], dtype=np.float64)
    right_ceiling = np.asarray(corners_xyz["right_ceiling"], dtype=np.float64)
    width_m = float(np.linalg.norm(right_floor - left_floor))
    left_height = float(np.linalg.norm(left_ceiling - left_floor))
    right_height = float(np.linalg.norm(right_ceiling - right_floor))
    computed_height = float(np.mean([left_height, right_height]))
    if not np.isfinite(width_m) or width_m <= 0:
        return {"success": False, "failure_reasons": ["semantic_depth_vp_width_not_finite"], "origin_anchor": anchor, "anchor_candidates": anchor.get("candidates", []), "warnings": warnings}
    if not np.isfinite(computed_height) or computed_height <= 0:
        computed_height = None

    image = read_bgr_image(image_path)
    overlay = draw_lines(image, lines)
    polygon_order = ["left_floor", "right_floor", "right_ceiling", "left_ceiling"]
    polygon = np.asarray([corners_pixel[name] for name in polygon_order], dtype=np.float64)
    if np.isfinite(polygon).all():
        cv2.polylines(overlay, [np.rint(polygon).astype(np.int32)], isClosed=True, color=(255, 80, 0), thickness=9, lineType=cv2.LINE_AA)
        for point in polygon:
            cv2.circle(overlay, tuple(np.rint(point).astype(int)), 11, (255, 80, 0), -1, cv2.LINE_AA)
    cv2.circle(overlay, tuple(np.rint(anchor["anchor_pixel"]).astype(int)), 16, (0, 255, 0), -1, cv2.LINE_AA)
    save_image(overlay_path, overlay)
    extended_overlay_path = _draw_extended_projective_overlay(image, lines, corners_pixel, anchor["anchor_pixel"], overlay_path)

    fallback_dimensions = fallback_dimensions or {}
    height_value = computed_height if computed_height is not None else fallback_dimensions.get("height")
    dimensions = {
        "width": width_m,
        "height": height_value,
        "visible_depth": fallback_dimensions.get("visible_depth"),
        "method": "semantic_depth_vp_projective_anchor_slice",
        "width_source": "semantic_depth_vp_projective_floor_intersections",
        "height_source": "semantic_depth_vp_projective_floor_ceiling_intersections" if computed_height is not None else "fallback_or_measurement_hint",
        "visible_depth_source": "fallback_depth_slice_not_full_corridor_length",
        "fallback_dimension_method": fallback_dimensions.get("method"),
        "anchor_depth_m": round(float(anchor_depth), 6),
    }

    return {
        "success": True,
        "method": "semantic_depth_vp_projective_anchor_slice",
        "origin_anchor": anchor,
        "anchor_candidates": anchor.get("candidates", []),
        "slice_plane": {
            "type": "projective_anchor_slice",
            "bottom_edge_source": "image_horizontal_line_through_person_bottom_center",
            "vertical_boundary_source": "image_vertical_lines_through_projective_floor_intersections",
            "intersections_allow_outside_image": True,
            "anchor_depth_m": round(float(anchor_depth), 6),
        },
        "slice_corners_pixel": corners_pixel,
        "slice_corners_xyz_m": corners_xyz,
        "width_endpoints": {
            "left": {"pixel": corners_pixel["left_floor"], "xyz_m": corners_xyz["left_floor"], "line_id": line_evidence["left_floor"]["line_id"]},
            "right": {"pixel": corners_pixel["right_floor"], "xyz_m": corners_xyz["right_floor"], "line_id": line_evidence["right_floor"]["line_id"]},
        },
        "height_endpoints": {
            "left": {"floor": corners_xyz["left_floor"], "ceiling": corners_xyz["left_ceiling"], "height_m": round(left_height, 6)},
            "right": {"floor": corners_xyz["right_floor"], "ceiling": corners_xyz["right_ceiling"], "height_m": round(right_height, 6)},
        },
        "projective_intersection_evidence": projective["projective_intersection_evidence"],
        "slice_boundaries": projective["slice_boundaries"],
        "line_intersection_evidence": line_evidence,
        "dimensions": dimensions,
        "warnings": warnings,
        "overlay_path": str(overlay_path),
        "extended_overlay_path": str(extended_overlay_path) if extended_overlay_path is not None else None,
    }


def build_anchor_slice_frame(
    image_path: Path,
    lines: Sequence[Mapping[str, Any]],
    references_path: Path,
    metric_depth: np.ndarray,
    camera: Any,
    fallback_dimensions: Optional[Mapping[str, Any]],
    overlay_path: Path,
    slice_anchor_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a projective anchor slice, trying person anchors conservatively."""
    image_shape = metric_depth.shape[:2]
    candidates = anchor_candidates(references_path, metric_depth, image_shape, slice_anchor_name)
    if slice_anchor_name:
        explicit = next((item for item in candidates if item["name"] == slice_anchor_name), None)
        if explicit is None:
            return {"success": False, "failure_reasons": ["slice_anchor_name_not_found"], "requested_anchor_name": slice_anchor_name, "anchor_candidates": candidates, "warnings": []}
        if explicit.get("anchor_type") != "person":
            return {"success": False, "failure_reasons": ["non_person_anchor_without_ground_contact_not_used_for_slice"], "origin_anchor": explicit, "anchor_candidates": candidates, "warnings": explicit.get("warnings", [])}
        if not explicit.get("eligible_for_slice"):
            return {"success": False, "failure_reasons": ["person_anchor_depth_invalid"], "origin_anchor": explicit, "anchor_candidates": candidates, "warnings": explicit.get("warnings", [])}
        anchor = {**explicit, "candidates": candidates, "explicitly_requested": True}
        return _build_projective_anchor_slice_for_anchor(image_path, lines, anchor, metric_depth, camera, fallback_dimensions, overlay_path)

    attempts: List[Dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("anchor_type") != "person" or not candidate.get("eligible_for_slice"):
            continue
        anchor = {**candidate, "candidates": candidates, "explicitly_requested": False}
        result = _build_projective_anchor_slice_for_anchor(image_path, lines, anchor, metric_depth, camera, fallback_dimensions, overlay_path)
        attempts.append({
            "name": candidate.get("name"),
            "score": candidate.get("score"),
            "success": bool(result.get("success")),
            "failure_reasons": result.get("failure_reasons", []),
        })
        if result.get("success"):
            result["auto_anchor_attempts"] = attempts
            if len(attempts) > 1:
                result.setdefault("warnings", []).append("semantic_depth_vp_auto_anchor_selected_lower_scored_valid_candidate")
            return result

    return {
        "success": False,
        "failure_reasons": ["semantic_depth_vp_no_person_anchor_passed_projective_slice"],
        "anchor_candidates": candidates,
        "auto_anchor_attempts": attempts,
        "warnings": [],
    }


def draw_lines(image: np.ndarray, lines: Iterable[Mapping[str, Any]]) -> np.ndarray:
    canvas = image.copy()
    for item in lines:
        first, second = item["image_endpoints"]
        color = (0, 0, 255) if item["boundary_kind"] == "ceiling_wall" else (255, 0, 0)
        thickness = 5 if item["status"] == "accepted" else 2
        cv2.line(canvas, tuple(map(int, map(round, first))), tuple(map(int, map(round, second))), color, thickness, cv2.LINE_AA)
        for inferred_first, inferred_second in item["inferred_segments"]:
            start = np.asarray(inferred_first, dtype=np.float64)
            end = np.asarray(inferred_second, dtype=np.float64)
            length = float(np.linalg.norm(end - start))
            if length < 1e-6:
                continue
            direction = (end - start) / length
            for offset in np.arange(0.0, length, 18.0):
                segment_end = min(offset + 10.0, length)
                cv2.line(canvas, tuple(np.rint(start + direction * offset).astype(int)), tuple(np.rint(start + direction * segment_end).astype(int)), (0, 255, 255), thickness + 1, cv2.LINE_AA)
    return canvas


def manifest(run_dir: Path, inputs: Mapping[str, str]) -> Dict[str, Any]:
    artifacts = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            artifacts[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"schema_version": "semantic_depth_vp_fitter.manifest.v1", "created_at": utc_now(), "inputs": dict(inputs), "artifacts": artifacts}


def validate_manifest(run_dir: Path) -> Dict[str, Any]:
    value = read_json(run_dir / "artifact_manifest.json")
    for name, details in value["artifacts"].items():
        if sha256_file(run_dir / name) != details["sha256"]:
            raise ValueError(f"artifact_sha256_mismatch:{name}")
    return value


def derive(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, model_dir: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    semantic_replay = verify_saved_artifacts(semantic_run_dir, model_dir, replay=True)
    image = read_bgr_image(image_path)
    logits = np.load(semantic_run_dir / "semantic_layout.native_logits.npz")["logits"]
    ids = class_ids(model_dir)
    probabilities = soft_probabilities(logits, ids)
    curvature, curvature_stats = native_depth_curvature(np.load(depth_path).astype(np.float32, copy=False), probabilities["wall"].shape)
    excluded = native_exclusion_mask(image.shape[:2], probabilities["wall"].shape, probabilities, person_references)
    supports = {role: pair_support(probabilities, role, excluded, curvature, curvature_stats["p99"]) for role in ROLE_PAIRS}
    raw, vp = fit_roles(probabilities, supports, excluded)
    lines = public_lines(raw, probabilities["wall"].shape, image.shape[:2], vp, excluded)
    return image, supports, curvature, {"semantic_replay": semantic_replay, "curvature_statistics": curvature_stats, "excluded_ratio": round(float(excluded.mean()), 8), "vp": vp}, lines, {"native_shape": list(probabilities["wall"].shape)}


def run(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, output_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    image, supports, curvature, details, lines, geometry = derive(image_path, semantic_run_dir, depth_path, person_references, model_dir)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    try:
        for role, support in supports.items():
            np.save(staging / f"semantic_depth_support.{role}.npy", support)
            save_image(staging / f"semantic_depth_support.{role}.png", np.clip(support / max(float(support.max()), 1e-8) * 255, 0, 255).astype(np.uint8))
        np.save(staging / "depth_curvature.native.npy", curvature)
        save_image(staging / "depth_curvature.native.png", np.clip(curvature / max(details["curvature_statistics"]["p99"], 1e-8) * 255, 0, 255).astype(np.uint8))
        write_json(staging / "semantic_depth_vp_lines.json", {"lines": lines})
        save_image(staging / "semantic_depth_vp_lines.on_image.png", draw_lines(image, lines))
        accepted = [line for line in lines if line["status"] == "accepted"]
        quality_gate = semantic_depth_vp_quality(lines, details["vp"])
        warnings = list(quality_gate["warnings"])
        if not quality_gate["passed"]:
            warnings.append("semantic_depth_structure_frame_not_eligible_for_dimensions")
        report = {"success": bool(lines), "schema_version": "semantic_depth_vp_fitter.v1", "method": "semantic_depth_vp_fitted", "input": {"image_path": str(image_path.resolve()), "image_sha256": sha256_file(image_path)}, "semantic_replay": details["semantic_replay"], "native_shape": geometry["native_shape"], "depth": {"path": str(depth_path.resolve()), "sha256": sha256_file(depth_path), "curvature_statistics": {key: round(value, 8) for key, value in details["curvature_statistics"].items()}}, "person_exclusion": {"path": str(person_references.resolve()), "sha256": sha256_file(person_references), "native_ratio": details["excluded_ratio"]}, "vanishing_point": details["vp"], "counts": {"accepted": len(accepted), "partial": len(lines) - len(accepted)}, "quality_gate": quality_gate, "eligible_for_dimensions": bool(quality_gate["passed"]), "warnings": warnings, "limitations": ["no_rgb_lsd_or_deeplsd_used", "no_point_cloud_used"]}
        write_json(staging / "semantic_depth_vp_report.json", report)
        write_json(staging / "artifact_manifest.json", manifest(staging, {"image_sha256": sha256_file(image_path), "semantic_manifest_sha256": sha256_file(semantic_run_dir / "artifact_manifest.json"), "depth_sha256": sha256_file(depth_path), "person_references_sha256": sha256_file(person_references), "source_sha256": sha256_file(Path(__file__))}))
        os.replace(staging, output_dir)
        return report
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def verify(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, run_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    value = validate_manifest(run_dir)
    if value["inputs"]["depth_sha256"] != sha256_file(depth_path) or value["inputs"]["person_references_sha256"] != sha256_file(person_references):
        raise ValueError("replay_input_sha256_mismatch")
    _, supports, curvature, _, lines, _ = derive(image_path, semantic_run_dir, depth_path, person_references, model_dir)
    for role, support in supports.items():
        if not np.array_equal(np.load(run_dir / f"semantic_depth_support.{role}.npy"), support):
            raise ValueError(f"semantic_depth_support_replay_mismatch:{role}")
    if not np.array_equal(np.load(run_dir / "depth_curvature.native.npy"), curvature):
        raise ValueError("depth_curvature_replay_mismatch")
    if read_json(run_dir / "semantic_depth_vp_lines.json")["lines"] != lines:
        raise ValueError("semantic_depth_vp_lines_replay_mismatch")
    return {"success": True, "artifact_count": len(value["artifacts"]), "line_count": len(lines)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit semantic and depth supported corridor boundary rays without RGB line detection.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--person-references", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--verify-run")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    if bool(args.output_dir) == bool(args.verify_run):
        parser.error("provide exactly one of --output-dir or --verify-run")
    try:
        common = (Path(args.image), Path(args.semantic_run_dir), Path(args.depth), Path(args.person_references))
        report = run(*common, Path(args.output_dir), Path(args.model_dir)) if args.output_dir else verify(*common, Path(args.verify_run), Path(args.model_dir))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
