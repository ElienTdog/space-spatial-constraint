#!/usr/bin/env python3
"""Relative-depth plane fitting and evidence-linked spatial topology."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from acquisition_artifacts import make_envelope
from camera_geometry import intrinsic_matrix


LABELS = {
    "wall_or_glass": (0, 147),
    "floor": (3,),
    "ceiling": (5,),
}

CAMERA_TO_ACQUISITION = np.asarray(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def relative_range_from_depth(depth: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("relative_depth_not_finite_2d")
    lower, upper = np.percentile(depth, [2, 98])
    if upper <= lower:
        raise ValueError("relative_depth_has_no_dynamic_range")
    inverse = np.clip((depth - lower) / (upper - lower), 0.0, 1.0)
    relative_range = 1.0 / (0.1 + inverse)
    median = float(np.median(relative_range[np.isfinite(relative_range)]))
    relative_range /= max(median, 1e-8)
    return relative_range.astype(np.float32), {
        "source_depth_kind": "relative",
        "source_value_direction": "larger_is_nearer",
        "transform": "normalized_inverse_to_relative_range",
        "source_percentiles": [float(lower), float(upper)],
        "median_normalization": median,
        "unit": "relative",
    }


def depth_points(
    depth: np.ndarray,
    mask: np.ndarray,
    camera: Mapping[str, Any],
    transform: np.ndarray,
    maximum_points: int = 5000,
) -> Tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if len(xs) == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty((0, 2), dtype=np.float64)
    if len(xs) > maximum_points:
        indexes = np.linspace(0, len(xs) - 1, maximum_points).astype(int)
        xs = xs[indexes]
        ys = ys[indexes]
    intrinsics = camera["intrinsics"]
    z = depth[ys, xs].astype(np.float64)
    x = (xs.astype(np.float64) - float(intrinsics["cx"])) * z / float(intrinsics["fx"])
    y = (ys.astype(np.float64) - float(intrinsics["cy"])) * z / float(intrinsics["fy"])
    camera_points = np.column_stack([x, y, z, np.ones(len(z))])
    acquisition = np.einsum("ij,nj->ni", transform, camera_points)[:, :3]
    finite = np.isfinite(acquisition).all(axis=1)
    return (
        acquisition[finite],
        np.column_stack([xs, ys]).astype(np.float64)[finite],
    )


def fit_plane_ransac(
    points: np.ndarray,
    seed: int,
    maximum_iterations: int = 512,
) -> Optional[Dict[str, Any]]:
    if len(points) < 30:
        return None
    center = np.median(points, axis=0)
    spread = float(np.median(np.linalg.norm(points - center[None, :], axis=1)))
    threshold = max(spread * 0.02, 1e-4)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(maximum_iterations):
        indexes = rng.choice(len(points), size=3, replace=False)
        first, second, third = points[indexes]
        normal = np.cross(second - first, third - first)
        norm = float(np.linalg.norm(normal))
        if norm <= 1e-9:
            continue
        normal /= norm
        offset = -float(np.sum(normal * first))
        residuals = np.abs(np.sum(points * normal[None, :], axis=1) + offset)
        inliers = residuals <= threshold
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count == 0:
            continue
        score = (inlier_count, -float(np.mean(residuals[inliers])))
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None or int(np.count_nonzero(best[1])) < 30:
        return None
    inlier_points = points[best[1]]
    centroid = np.mean(inlier_points, axis=0)
    _, _, vh = np.linalg.svd(inlier_points - centroid[None, :], full_matrices=False)
    normal = vh[-1]
    normal /= max(float(np.linalg.norm(normal)), 1e-8)
    offset = -float(np.sum(normal * centroid))
    residuals = np.abs(
        np.sum(inlier_points * normal[None, :], axis=1) + offset
    )
    return {
        "normal": normal,
        "offset": offset,
        "inliers": best[1],
        "inlier_count": int(len(inlier_points)),
        "inlier_ratio": float(len(inlier_points) / len(points)),
        "mean_residual": float(np.mean(residuals)),
        "p95_residual": float(np.percentile(residuals, 95)),
        "threshold": threshold,
        "centroid": centroid,
    }


def _component_masks(mask: np.ndarray, minimum_pixels: int) -> List[np.ndarray]:
    count, labels, statistics, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8),
        connectivity=8,
    )
    components = []
    for index in range(1, count):
        area = int(statistics[index, cv2.CC_STAT_AREA])
        if area >= minimum_pixels:
            components.append(labels == index)
    return sorted(components, key=lambda value: -int(np.count_nonzero(value)))[:4]


def _region_constraint_mask(
    shape: Tuple[int, int],
    constraints: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    height, width = shape
    output = np.zeros(shape, dtype=bool)
    for item in constraints:
        region = item.get("region_normalized")
        if not isinstance(region, list) or len(region) != 4:
            continue
        x1 = int(np.floor(float(region[0]) * width))
        y1 = int(np.floor(float(region[1]) * height))
        x2 = int(np.ceil(float(region[2]) * width))
        y2 = int(np.ceil(float(region[3]) * height))
        output[
            max(0, y1):min(height, y2),
            max(0, x1):min(width, x2),
        ] = True
    return output


def _transform_for_view(
    image_id: str,
    multiview: Mapping[str, Any],
) -> Tuple[np.ndarray, str]:
    pose = (multiview.get("camera_poses") or {}).get(image_id)
    if pose is None:
        return CAMERA_TO_ACQUISITION.copy(), "camera_level_prior"
    matrix = np.asarray(pose, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return CAMERA_TO_ACQUISITION.copy(), "camera_level_prior"
    return matrix, "multiview_pose"


def align_relative_depth_to_sfm(
    image_id: str,
    relative_range: np.ndarray,
    multiview_runtime: Optional[Mapping[str, Any]],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    unavailable = {
        "status": "unavailable",
        "method": "none",
        "scale": None,
        "shift": None,
        "sample_count": 0,
        "failure_reasons": ["multiview_sparse_depth_unavailable"],
    }
    if not multiview_runtime:
        return relative_range, unavailable
    features = multiview_runtime.get("features") or {}
    tracks = multiview_runtime.get("tracks") or {}
    landmarks = multiview_runtime.get("landmarks") or {}
    poses = multiview_runtime.get("poses") or {}
    feature_set = features.get(image_id)
    pose = poses.get(image_id)
    if feature_set is None or pose is None:
        return relative_range, unavailable
    rotation, translation = pose
    observed = []
    targets = []
    for track_id, observations in tracks.items():
        if image_id not in observations or track_id not in landmarks:
            continue
        pixel = feature_set.points[observations[image_id]]
        x = int(np.clip(round(float(pixel[0])), 0, relative_range.shape[1] - 1))
        y = int(np.clip(round(float(pixel[1])), 0, relative_range.shape[0] - 1))
        camera_point = (
            np.asarray(rotation, dtype=np.float64)
            @ np.asarray(landmarks[track_id], dtype=np.float64)
            + np.asarray(translation, dtype=np.float64)
        )
        if camera_point[2] <= 0 or not np.isfinite(camera_point[2]):
            continue
        value = float(relative_range[y, x])
        if np.isfinite(value):
            observed.append(value)
            targets.append(float(camera_point[2]))
    if len(observed) < 6:
        unavailable["sample_count"] = len(observed)
        return relative_range, unavailable
    x_values = np.asarray(observed, dtype=np.float64)
    y_values = np.asarray(targets, dtype=np.float64)
    initial = np.linalg.lstsq(
        np.column_stack([x_values, np.ones(len(x_values))]),
        y_values,
        rcond=None,
    )[0]
    optimized = least_squares(
        lambda parameters: parameters[0] * x_values + parameters[1] - y_values,
        initial,
        loss="soft_l1",
    )
    scale, shift = [float(value) for value in optimized.x]
    aligned = scale * relative_range.astype(np.float64) + shift
    residuals = scale * x_values + shift - y_values
    positive_ratio = float(np.mean(aligned > 0))
    if not optimized.success or positive_ratio < 0.75:
        return relative_range, {
            **unavailable,
            "sample_count": len(observed),
            "failure_reasons": ["multiview_depth_alignment_invalid"],
        }
    return aligned.astype(np.float32), {
        "status": "passed",
        "method": "robust_scale_shift_to_sparse_sfm",
        "scale": scale,
        "shift": shift,
        "sample_count": len(observed),
        "rmse": float(np.sqrt(np.mean(residuals ** 2))),
        "mae": float(np.mean(np.abs(residuals))),
        "positive_depth_ratio": positive_ratio,
        "unit": "relative",
        "failure_reasons": [],
    }


def fit_view_planes(
    view: Mapping[str, Any],
    legacy: Mapping[str, Any],
    camera: Mapping[str, Any],
    multiview: Mapping[str, Any],
    multiview_runtime: Optional[Mapping[str, Any]] = None,
    surface_regions: Optional[
        Mapping[str, Sequence[Mapping[str, Any]]]
    ] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    labels_path = legacy.get("labels_path")
    depth_path = legacy.get("depth_path")
    if not labels_path or not depth_path:
        return [], {"failure_reasons": ["semantic_or_depth_artifact_missing"]}
    labels = np.load(Path(labels_path))
    raw_depth = np.load(Path(depth_path)).astype(np.float32, copy=False)
    if labels.shape != raw_depth.shape:
        return [], {"failure_reasons": ["semantic_depth_shape_mismatch"]}
    relative_range, transform_report = relative_range_from_depth(raw_depth)
    relative_range, alignment_report = align_relative_depth_to_sfm(
        str(view["image_id"]),
        relative_range,
        multiview_runtime,
    )
    transform, transform_source = _transform_for_view(str(view["image_id"]), multiview)
    minimum_pixels = max(100, int(labels.size * 0.005))
    output = []
    for role, class_ids in LABELS.items():
        role_mask = np.isin(labels, class_ids)
        role_constraints = list(
            (surface_regions or {}).get(role, [])
        )
        if role_constraints:
            role_mask &= _region_constraint_mask(
                labels.shape,
                role_constraints,
            )
        for component_index, component in enumerate(
            _component_masks(role_mask, minimum_pixels),
            1,
        ):
            points, pixels = depth_points(relative_range, component, camera, transform)
            fit = fit_plane_ransac(
                points,
                seed=20260902 + component_index + len(output) * 101,
            )
            if fit is None:
                continue
            confidence = min(
                0.8,
                0.25
                + 0.45 * fit["inlier_ratio"]
                + 0.1 * min(1.0, fit["inlier_count"] / 1000.0),
            )
            output.append(
                {
                    "plane_id": f"{view['image_id']}-{role}-{component_index:02d}",
                    "image_id": view["image_id"],
                    "semantic_role": role,
                    "source": "semantic_mask_relative_depth_ransac",
                    "coordinate_system": "acquisition_frame",
                    "unit": "relative",
                    "normal": [round(float(value), 8) for value in fit["normal"]],
                    "relative_offset": round(float(fit["offset"]), 8),
                    "centroid": [round(float(value), 8) for value in fit["centroid"]],
                    "supporting_depth_pixels": fit["inlier_count"],
                    "sample_count": len(points),
                    "inlier_ratio": round(fit["inlier_ratio"], 6),
                    "mean_residual": round(fit["mean_residual"], 8),
                    "p95_residual": round(fit["p95_residual"], 8),
                    "ransac_threshold": round(fit["threshold"], 8),
                    "image_support_bbox": _pixel_bbox(pixels[fit["inliers"]]),
                    "confidence": round(confidence, 6),
                    "status": "partial",
                    "warnings": [
                        "single_view_plane_scale_relative"
                        if multiview.get("status") != "passed"
                        else "multiview_plane_scale_relative",
                        *(
                            ["semantic_feedback_region_constrained"]
                            if role_constraints
                            else []
                        ),
                    ],
                    "semantic_feedback_region_ids": [
                        str(item["assessment_id"])
                        for item in role_constraints
                    ],
                }
            )
    return output, {
        "relative_depth_transform": transform_report,
        "multiview_depth_alignment": alignment_report,
        "coordinate_transform_source": transform_source,
    }


def _pixel_bbox(points: np.ndarray) -> Optional[List[float]]:
    if len(points) == 0:
        return None
    minimum = np.min(points, axis=0)
    maximum = np.max(points, axis=0)
    return [
        round(float(minimum[0]), 3),
        round(float(minimum[1]), 3),
        round(float(maximum[0]), 3),
        round(float(maximum[1]), 3),
    ]


def _parallel(first: Mapping[str, Any], second: Mapping[str, Any]) -> Tuple[bool, float]:
    cosine = abs(
        float(
            np.asarray(first["normal"], dtype=np.float64)
            @ np.asarray(second["normal"], dtype=np.float64)
        )
    )
    return cosine >= 0.9, cosine


def _orthogonal(first: Mapping[str, Any], second: Mapping[str, Any]) -> Tuple[bool, float]:
    cosine = abs(
        float(
            np.asarray(first["normal"], dtype=np.float64)
            @ np.asarray(second["normal"], dtype=np.float64)
        )
    )
    return cosine <= 0.3, cosine


def _aligned_offset(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> float:
    reference_normal = np.asarray(reference["normal"], dtype=np.float64)
    candidate_normal = np.asarray(candidate["normal"], dtype=np.float64)
    sign = 1.0 if float(reference_normal @ candidate_normal) >= 0.0 else -1.0
    return sign * float(candidate["relative_offset"])


def build_topology(planes: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    relations = []
    for first_index in range(len(planes)):
        for second_index in range(first_index + 1, len(planes)):
            first = planes[first_index]
            second = planes[second_index]
            same_view = first["image_id"] == second["image_id"]
            parallel, parallel_cosine = _parallel(first, second)
            orthogonal, orthogonal_cosine = _orthogonal(first, second)
            relation = None
            residual = None
            if parallel:
                relation = "parallel_to"
                residual = 1.0 - parallel_cosine
            elif orthogonal:
                relation = "orthogonal_to"
                residual = orthogonal_cosine
            if relation is None:
                continue
            confidence = min(float(first["confidence"]), float(second["confidence"]))
            relations.append(
                {
                    "relation_id": f"relation-{len(relations) + 1:04d}",
                    "type": relation,
                    "source_node_id": first["plane_id"],
                    "target_node_id": second["plane_id"],
                    "source_evidence_ids": [first["plane_id"], second["plane_id"]],
                    "residual": round(float(residual), 8),
                    "confidence": round(confidence, 6),
                    "status": "partial" if same_view else "passed",
                }
            )
    return relations


def merge_cross_view_planes(
    planes: Sequence[Mapping[str, Any]],
    multiview_status: str,
) -> List[Dict[str, Any]]:
    groups: List[List[Mapping[str, Any]]] = []
    for plane in planes:
        assigned = False
        if multiview_status == "passed":
            for group in groups:
                reference = group[0]
                if (
                    plane["image_id"] == reference["image_id"]
                    or plane["semantic_role"] != reference["semantic_role"]
                ):
                    continue
                parallel, _ = _parallel(plane, reference)
                scale = max(
                    abs(float(plane["relative_offset"])),
                    abs(float(reference["relative_offset"])),
                    1.0,
                )
                offset_ratio = abs(
                    float(plane["relative_offset"])
                    - float(reference["relative_offset"])
                ) / scale
                if parallel and offset_ratio <= 0.15:
                    group.append(plane)
                    assigned = True
                    break
        if not assigned:
            groups.append([plane])
    output = []
    for index, group in enumerate(groups, 1):
        weights = np.asarray(
            [max(float(item["confidence"]), 1e-3) for item in group],
            dtype=np.float64,
        )
        normals = np.asarray([item["normal"] for item in group], dtype=np.float64)
        reference = normals[0]
        signs = np.asarray(
            [
                1.0 if float(normal @ reference) >= 0.0 else -1.0
                for normal in normals
            ],
            dtype=np.float64,
        )
        normals = np.asarray(
            [
                sign * normal
                for sign, normal in zip(signs, normals)
            ],
            dtype=np.float64,
        )
        normal = np.average(normals, axis=0, weights=weights)
        normal /= max(float(np.linalg.norm(normal)), 1e-8)
        output.append(
            {
                "plane_group_id": f"plane-group-{index:03d}",
                "semantic_role": group[0]["semantic_role"],
                "member_plane_ids": [item["plane_id"] for item in group],
                "view_ids": sorted({str(item["image_id"]) for item in group}),
                "normal": [round(float(value), 8) for value in normal],
                "relative_offset": round(
                    float(
                        np.average(
                            [
                                sign * float(item["relative_offset"])
                                for sign, item in zip(signs, group)
                            ],
                            weights=weights,
                        )
                    ),
                    8,
                ),
                "centroid": [
                    round(float(value), 8)
                    for value in np.average(
                        [item["centroid"] for item in group],
                        axis=0,
                        weights=weights,
                    )
                ],
                "confidence": round(float(np.min(weights)), 6),
                "status": "passed"
                if len({item["image_id"] for item in group}) >= 2
                else "partial",
            }
        )
    return output


def relative_dimensions_from_planes(
    planes: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    floor = [item for item in planes if item["semantic_role"] == "floor"]
    ceiling = [item for item in planes if item["semantic_role"] == "ceiling"]
    walls = [item for item in planes if item["semantic_role"] == "wall_or_glass"]
    height = None
    height_sources: List[str] = []
    if floor and ceiling:
        pairs = []
        for floor_plane in floor:
            for ceiling_plane in ceiling:
                parallel, _ = _parallel(floor_plane, ceiling_plane)
                if parallel:
                    distance = abs(
                        float(floor_plane["relative_offset"])
                        - _aligned_offset(floor_plane, ceiling_plane)
                    )
                    if distance > 0:
                        pairs.append((distance, floor_plane, ceiling_plane))
        if pairs:
            height, floor_plane, ceiling_plane = min(pairs, key=lambda item: item[0])
            height_sources = [floor_plane["plane_id"], ceiling_plane["plane_id"]]

    width = None
    width_sources: List[str] = []
    if len(walls) >= 2:
        candidates = []
        for first_index in range(len(walls)):
            for second_index in range(first_index + 1, len(walls)):
                first, second = walls[first_index], walls[second_index]
                parallel, cosine = _parallel(first, second)
                if not parallel:
                    continue
                separation = abs(
                    float(first["relative_offset"])
                    - _aligned_offset(first, second)
                )
                if separation > 0:
                    candidates.append((separation, cosine, first, second))
        if candidates:
            width, _, first, second = max(candidates, key=lambda item: item[0])
            width_sources = [first["plane_id"], second["plane_id"]]

    centroids = np.asarray([item["centroid"] for item in planes], dtype=np.float64)
    visible_depth = None
    if len(centroids) >= 2:
        visible_depth = float(np.ptp(centroids[:, 1]))
        if visible_depth <= 1e-8:
            visible_depth = None
    return {
        "coordinate_system": "acquisition_frame",
        "unit": "relative",
        "width": round(width, 6) if width is not None else None,
        "height": round(height, 6) if height is not None else None,
        "visible_depth": round(visible_depth, 6) if visible_depth is not None else None,
        "source_evidence_ids": {
            "width": width_sources,
            "height": height_sources,
            "visible_depth": [item["plane_id"] for item in planes]
            if visible_depth is not None
            else [],
        },
        "warnings": [
            name
            for name, value in (
                ("relative_width_unavailable", width),
                ("relative_height_unavailable", height),
                ("relative_visible_depth_unavailable", visible_depth),
            )
            if value is None
        ],
    }


def build_plane_and_topology_evidence(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    cameras: Mapping[str, Mapping[str, Any]],
    multiview: Mapping[str, Any],
    request_id: str,
    producer: Mapping[str, Any],
    multiview_runtime: Optional[Mapping[str, Any]] = None,
    surface_regions_by_view: Optional[
        Mapping[
            str,
            Mapping[str, Sequence[Mapping[str, Any]]],
        ]
    ] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    planes: List[Dict[str, Any]] = []
    view_reports = []
    for view in views:
        image_id = str(view["image_id"])
        try:
            fitted, details = fit_view_planes(
                view,
                legacy_views.get(image_id, {}),
                cameras[image_id],
                multiview,
                multiview_runtime,
                (surface_regions_by_view or {}).get(image_id),
            )
            planes.extend(fitted)
            view_reports.append(
                {
                    "image_id": image_id,
                    "status": "partial" if fitted else "unavailable",
                    "plane_ids": [item["plane_id"] for item in fitted],
                    **details,
                }
            )
        except Exception as exc:
            view_reports.append(
                {
                    "image_id": image_id,
                    "status": "unavailable",
                    "plane_ids": [],
                    "failure_reasons": [f"plane_fit_failed:{exc}"],
                }
            )
    plane_status = "partial" if planes else "unavailable"
    plane_groups = merge_cross_view_planes(
        planes,
        str(multiview.get("status", "unavailable")),
    )
    dimension_planes = [
        {
            "plane_id": item["plane_group_id"],
            "image_id": ",".join(item["view_ids"]),
            "semantic_role": item["semantic_role"],
            "normal": item["normal"],
            "relative_offset": item["relative_offset"],
            "centroid": item["centroid"],
        }
        for item in plane_groups
    ]
    relative_dimensions = relative_dimensions_from_planes(dimension_planes)
    plane_payload = make_envelope(
        "plane_evidence.v1",
        request_id,
        views,
        plane_status,
        round(float(np.mean([item["confidence"] for item in planes])), 6)
        if planes
        else None,
        producer,
        {
            "coordinate_system": {
                "name": "acquisition_frame",
                "x_axis": "right",
                "y_axis": "longitudinal_forward",
                "z_axis": "gravity_up",
                "unit": "relative",
                "is_rhino_world": False,
            },
            "views": view_reports,
            "planes": planes,
            "plane_groups": plane_groups,
            "relative_dimensions": relative_dimensions,
            "multiview_scale_status": multiview.get("scale_status", "relative"),
        },
        warnings=["plane_thresholds_provisional"] if planes else [],
        failure_reasons=[] if planes else ["plane_evidence_unavailable"],
    )

    relations = build_topology(planes)
    topology_status = "partial" if relations else "unavailable"
    topology_payload = make_envelope(
        "spatial_topology.v1",
        request_id,
        views,
        topology_status,
        round(float(np.mean([item["confidence"] for item in relations])), 6)
        if relations
        else None,
        producer,
        {
            "coordinate_system": "acquisition_frame",
            "surface_nodes": [
                {
                    "node_id": item["plane_id"],
                    "semantic_role": item["semantic_role"],
                    "status": item["status"],
                }
                for item in planes
            ],
            "relations": relations,
            "closure": {
                "is_closed": False,
                "status": "partial" if planes else "unavailable",
                "reason": "partial_visible_plane_graph_not_forced_closed",
            },
        },
        warnings=["space_topology_not_forced_closed"] if planes else [],
        failure_reasons=[] if relations else ["topology_relations_unavailable"],
    )
    return plane_payload, topology_payload, relative_dimensions
