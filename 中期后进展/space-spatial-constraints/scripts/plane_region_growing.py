#!/usr/bin/env python3
"""Split semantic regions into piecewise planes using local normals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from plane_topology import (
    CAMERA_TO_ACQUISITION,
    LABELS,
    _region_constraint_mask,
    depth_points,
    fit_plane_ransac,
    relative_range_from_depth,
)


def local_normal_map(
    relative_range: np.ndarray,
    camera: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    height, width = relative_range.shape
    yy, xx = np.mgrid[0:height, 0:width]
    intrinsics = camera["intrinsics"]
    z = relative_range.astype(np.float64)
    x = (xx - float(intrinsics["cx"])) * z / float(intrinsics["fx"])
    y = (yy - float(intrinsics["cy"])) * z / float(intrinsics["fy"])
    points = np.stack([x, y, z], axis=-1)
    gradient_y = np.gradient(points, axis=0)
    gradient_x = np.gradient(points, axis=1)
    normals = np.cross(gradient_x, gradient_y)
    norms = np.linalg.norm(normals, axis=2)
    valid = np.isfinite(normals).all(axis=2) & (norms > 1e-8)
    normals[valid] /= norms[valid, None]
    normals[~valid] = 0.0
    sign = np.where(normals[..., 2] < 0.0, -1.0, 1.0)
    normals *= sign[..., None]
    return normals.astype(np.float32), valid


def normal_region_masks(
    semantic_mask: np.ndarray,
    normals: np.ndarray,
    valid_normals: np.ndarray,
    minimum_pixels: int,
    azimuth_bins: int = 12,
    elevation_bins: int = 6,
) -> List[np.ndarray]:
    azimuth = np.arctan2(normals[..., 1], normals[..., 0])
    elevation = np.arcsin(np.clip(normals[..., 2], -1.0, 1.0))
    azimuth_index = np.floor(
        (azimuth + math.pi) / (2.0 * math.pi) * azimuth_bins
    ).astype(np.int32)
    elevation_index = np.floor(
        (elevation + math.pi / 2.0) / math.pi * elevation_bins
    ).astype(np.int32)
    azimuth_index = np.clip(azimuth_index, 0, azimuth_bins - 1)
    elevation_index = np.clip(elevation_index, 0, elevation_bins - 1)
    bins = elevation_index * azimuth_bins + azimuth_index
    kernel = np.ones((5, 5), dtype=np.uint8)
    regions: List[np.ndarray] = []
    valid = semantic_mask.astype(bool) & valid_normals
    for bin_value in np.unique(bins[valid]):
        mask = (bins == bin_value) & valid
        mask = cv2.morphologyEx(
            mask.astype(np.uint8),
            cv2.MORPH_CLOSE,
            kernel,
        )
        count, components, statistics, _ = cv2.connectedComponentsWithStats(
            mask,
            connectivity=8,
        )
        for index in range(1, count):
            if int(statistics[index, cv2.CC_STAT_AREA]) >= minimum_pixels:
                regions.append(components == index)
    return sorted(
        regions,
        key=lambda item: -int(np.count_nonzero(item)),
    )


def _iterative_ransac(
    points: np.ndarray,
    pixels: np.ndarray,
    seed: int,
    minimum_points: int,
    maximum_planes: int,
) -> List[Tuple[Dict[str, Any], np.ndarray]]:
    remaining_points = points
    remaining_pixels = pixels
    output = []
    for index in range(maximum_planes):
        if len(remaining_points) < minimum_points:
            break
        fit = fit_plane_ransac(remaining_points, seed + index * 97)
        if fit is None or fit["inlier_count"] < minimum_points:
            break
        output.append((fit, remaining_pixels[fit["inliers"]]))
        keep = ~fit["inliers"]
        remaining_points = remaining_points[keep]
        remaining_pixels = remaining_pixels[keep]
    return output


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


def _aligned_offset(
    reference: Mapping[str, Any],
    candidate: Mapping[str, Any],
) -> float:
    reference_normal = np.asarray(reference["normal"], dtype=np.float64)
    candidate_normal = np.asarray(candidate["normal"], dtype=np.float64)
    sign = 1.0 if float(reference_normal @ candidate_normal) >= 0.0 else -1.0
    return sign * float(candidate["offset"])


def deduplicate_plane_candidates(
    planes: Sequence[Mapping[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    selected: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    limits = {"floor": 2, "ceiling": 2, "wall_or_glass": 4}
    ordered = sorted(
        [dict(item) for item in planes],
        key=lambda item: (
            -float(item.get("confidence") or 0.0),
            -int(item.get("inlier_count") or 0),
            str(item["plane_id"]),
        ),
    )
    for plane in ordered:
        role = str(plane["role"])
        normal = np.asarray(plane["normal"], dtype=np.float64)
        if role in {"floor", "ceiling"} and abs(float(normal[2])) < 0.75:
            rejected.append(
                {
                    "plane_id": plane["plane_id"],
                    "reason": "horizontal_surface_normal_inconsistent",
                }
            )
            continue
        duplicate_of = None
        for kept in selected:
            if kept["role"] != role:
                continue
            kept_normal = np.asarray(kept["normal"], dtype=np.float64)
            cosine = abs(float(normal @ kept_normal))
            aligned = _aligned_offset(kept, plane)
            scale = max(
                abs(float(kept["offset"])),
                abs(aligned),
                0.25,
            )
            if (
                cosine >= math.cos(math.radians(12.0))
                and abs(float(kept["offset"]) - aligned) <= 0.25 * scale
            ):
                duplicate_of = kept["plane_id"]
                break
        if duplicate_of is not None:
            rejected.append(
                {
                    "plane_id": plane["plane_id"],
                    "reason": "duplicate_plane_hypothesis",
                    "duplicate_of": duplicate_of,
                }
            )
            continue
        if sum(item["role"] == role for item in selected) >= limits.get(role, 3):
            rejected.append(
                {
                    "plane_id": plane["plane_id"],
                    "reason": "role_plane_limit_exceeded",
                }
            )
            continue
        selected.append(plane)
    selected.sort(key=lambda item: str(item["plane_id"]))
    return selected, rejected


def build_piecewise_plane_candidates(
    view: Mapping[str, Any],
    legacy: Mapping[str, Any],
    camera: Mapping[str, Any],
    maximum_planes_per_role: int = 6,
    surface_regions: Optional[
        Mapping[str, Sequence[Mapping[str, Any]]]
    ] = None,
    supporting_line_ids: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    labels_path = legacy.get("labels_path")
    depth_path = legacy.get("depth_path")
    if not labels_path or not depth_path:
        return [], {
            "status": "unavailable",
            "failure_reasons": ["semantic_or_depth_artifact_missing"],
        }
    labels = np.load(Path(labels_path))
    raw_depth = np.load(Path(depth_path)).astype(np.float32, copy=False)
    if labels.shape != raw_depth.shape:
        return [], {
            "status": "unavailable",
            "failure_reasons": ["semantic_depth_shape_mismatch"],
        }
    relative_range, depth_transform = relative_range_from_depth(raw_depth)
    normals, valid_normals = local_normal_map(relative_range, camera)
    minimum_region_pixels = max(80, int(labels.size * 0.0015))
    camera_id = str(camera["camera_hypothesis_id"])
    plane_nodes: List[Dict[str, Any]] = []
    region_count = 0
    for role, class_ids in LABELS.items():
        semantic_mask = np.isin(labels, class_ids)
        role_constraints = list(
            (surface_regions or {}).get(role, [])
        )
        if role_constraints:
            semantic_mask &= _region_constraint_mask(
                labels.shape,
                role_constraints,
            )
        regions = normal_region_masks(
            semantic_mask,
            normals,
            valid_normals,
            minimum_region_pixels,
        )
        if not regions and np.count_nonzero(semantic_mask) >= minimum_region_pixels:
            regions = [semantic_mask]
        role_planes = 0
        for region_index, region in enumerate(regions, 1):
            if role_planes >= maximum_planes_per_role:
                break
            points, pixels = depth_points(
                relative_range,
                region,
                camera,
                CAMERA_TO_ACQUISITION,
                maximum_points=8000,
            )
            minimum_points = max(50, int(len(points) * 0.08))
            fits = _iterative_ransac(
                points,
                pixels,
                seed=20260903 + region_index * 101 + len(plane_nodes),
                minimum_points=minimum_points,
                maximum_planes=max(1, maximum_planes_per_role - role_planes),
            )
            for local_index, (fit, inlier_pixels) in enumerate(fits, 1):
                role_planes += 1
                region_count += 1
                confidence = float(
                    np.clip(
                        0.2
                        + 0.45 * fit["inlier_ratio"]
                        + 0.15 * min(1.0, fit["inlier_count"] / 1000.0),
                        0.0,
                        0.8,
                    )
                )
                plane_id = f"{camera_id}-{role}-{role_planes:02d}"
                plane_nodes.append(
                    {
                        "plane_id": plane_id,
                        "role": role,
                        "normal": [
                            round(float(value), 8)
                            for value in fit["normal"]
                        ],
                        "offset": round(float(fit["offset"]), 8),
                        "unit": "relative",
                        "observation_status": "observed",
                        "support_image_ids": [str(view["image_id"])],
                        "support_region_ids": [
                            f"{view['image_id']}-{role}-region-{region_index:03d}"
                        ],
                        "support_line_ids": list(
                            supporting_line_ids or []
                        ),
                        "source_evidence_ids": [
                            f"semantic:{view['image_id']}:{role}",
                            f"depth:{view['image_id']}",
                            *[
                                str(item["assessment_id"])
                                for item in role_constraints
                            ],
                            *[
                                str(item)
                                for item in (supporting_line_ids or [])
                            ],
                        ],
                        "camera_hypothesis_id": camera_id,
                        "centroid": [
                            round(float(value), 8)
                            for value in fit["centroid"]
                        ],
                        "image_support_bbox": _pixel_bbox(inlier_pixels),
                        "sample_count": len(points),
                        "inlier_count": fit["inlier_count"],
                        "inlier_ratio": round(float(fit["inlier_ratio"]), 6),
                        "mean_residual": round(float(fit["mean_residual"]), 8),
                        "p95_residual": round(float(fit["p95_residual"]), 8),
                        "ransac_threshold": round(float(fit["threshold"]), 8),
                        "angular_uncertainty_degrees": round(
                            max(
                                1.0,
                                12.0 * (1.0 - float(fit["inlier_ratio"])),
                            ),
                            6,
                        ),
                        "offset_interval": [
                            round(
                                float(fit["offset"])
                                - 2.0 * float(fit["p95_residual"]),
                                8,
                            ),
                            round(
                                float(fit["offset"])
                                + 2.0 * float(fit["p95_residual"]),
                                8,
                            ),
                        ],
                        "confidence": round(confidence, 6),
                        "status": "partial",
                        "warnings": [
                            "single_view_relative_depth_plane",
                            "normal_region_thresholds_provisional",
                            *(
                                ["semantic_feedback_region_constrained"]
                                if role_constraints
                                else []
                            ),
                        ],
                    }
                )
    selected, rejected = deduplicate_plane_candidates(plane_nodes)
    return selected, {
        "status": "partial" if selected else "unavailable",
        "camera_hypothesis_id": camera_id,
        "region_count": region_count,
        "raw_plane_count": len(plane_nodes),
        "plane_count": len(selected),
        "rejected_planes": rejected,
        "depth_transform": depth_transform,
        "failure_reasons": [] if selected else ["piecewise_planes_unavailable"],
    }
