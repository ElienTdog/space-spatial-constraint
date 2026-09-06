#!/usr/bin/env python3
"""Low-cost reprojection scoring before sending layout hypotheses to Rhino."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from acquisition_artifacts import file_reference
from plane_topology import CAMERA_TO_ACQUISITION


def _project(
    points: np.ndarray,
    camera: Mapping[str, Any],
    acquisition_from_camera: Optional[Sequence[Sequence[float]]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    transform = (
        np.asarray(acquisition_from_camera, dtype=np.float64)
        if acquisition_from_camera is not None
        else CAMERA_TO_ACQUISITION
    )
    camera_from_acquisition = np.linalg.inv(transform)
    homogeneous = np.column_stack([points, np.ones(len(points))])
    camera_points = np.einsum(
        "ij,nj->ni",
        camera_from_acquisition,
        homogeneous,
    )[:, :3]
    valid = camera_points[:, 2] > 1e-6
    intrinsics = camera["intrinsics"]
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = (
        float(intrinsics["fx"])
        * camera_points[valid, 0]
        / camera_points[valid, 2]
        + float(intrinsics["cx"])
    )
    pixels[valid, 1] = (
        float(intrinsics["fy"])
        * camera_points[valid, 1]
        / camera_points[valid, 2]
        + float(intrinsics["cy"])
    )
    return pixels, valid


def _line_distance_score(
    projected: Sequence[Sequence[float]],
    observed_lines: Sequence[Mapping[str, Any]],
    diagonal: float,
) -> float:
    first = np.asarray(projected[0], dtype=np.float64)
    second = np.asarray(projected[1], dtype=np.float64)
    direction = second - first
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-8:
        return 0.0
    direction /= norm
    midpoint = (first + second) / 2.0
    best = 0.0
    for line in observed_lines:
        endpoints = np.asarray(line["endpoints_px"], dtype=np.float64)
        observed_direction = endpoints[1] - endpoints[0]
        observed_norm = float(np.linalg.norm(observed_direction))
        if observed_norm <= 1e-8:
            continue
        observed_direction /= observed_norm
        angle = abs(float(direction @ observed_direction))
        observed_midpoint = np.mean(endpoints, axis=0)
        distance = float(np.linalg.norm(midpoint - observed_midpoint))
        score = angle * math.exp(-distance / max(diagonal * 0.15, 1.0))
        best = max(best, score)
    return best


def score_layout_projection(
    hypothesis: Mapping[str, Any],
    plane_nodes: Sequence[Mapping[str, Any]],
    intersections: Sequence[Mapping[str, Any]],
    camera: Mapping[str, Any],
    line_evidence: Mapping[str, Any],
    vanishing_frame: Mapping[str, Any],
    floor_polygon: Mapping[str, Any],
    image_width: int,
    image_height: int,
    acquisition_from_camera: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    selected_planes = {
        item["plane_id"]: item
        for item in plane_nodes
        if item["plane_id"] in hypothesis.get("plane_node_ids", [])
    }
    selected_edges = [
        item
        for item in intersections
        if item["intersection_edge_id"]
        in hypothesis.get("intersection_edge_ids", [])
    ]
    observed_lines = [
        item
        for item in line_evidence.get("lines", [])
        if item.get("status") == "passed"
    ]
    diagonal = math.hypot(image_width, image_height)
    edge_scores = []
    positive_count = 0
    projections = []
    for edge in selected_edges:
        point = np.asarray(edge["line_3d"]["point"], dtype=np.float64)
        direction = np.asarray(edge["line_3d"]["direction"], dtype=np.float64)
        points = np.asarray([point - 2.0 * direction, point + 2.0 * direction])
        pixels, valid = _project(points, camera, acquisition_from_camera)
        positive_count += int(np.all(valid))
        if not np.all(valid) or not np.isfinite(pixels).all():
            continue
        score = _line_distance_score(pixels, observed_lines, diagonal)
        edge_scores.append(score)
        projections.append(
            {
                "intersection_edge_id": edge["intersection_edge_id"],
                "endpoints_px": [
                    [round(float(value), 4) for value in point_value]
                    for point_value in pixels
                ],
                "boundary_match_score": round(score, 6),
            }
        )
    projected_vertices = []
    polygon_vertices = floor_polygon.get("vertices", [])
    if polygon_vertices:
        polygon_points = np.asarray(
            [item["point"] for item in polygon_vertices],
            dtype=np.float64,
        )
        polygon_pixels, polygon_valid = _project(
            polygon_points,
            camera,
            acquisition_from_camera,
        )
        projected_vertices = [
            {
                "vertex_id": vertex["vertex_id"],
                "point_px": [
                    round(float(value), 4) for value in pixel
                ]
                if valid and np.isfinite(pixel).all()
                else None,
                "valid": bool(valid and np.isfinite(pixel).all()),
            }
            for vertex, pixel, valid in zip(
                polygon_vertices,
                polygon_pixels,
                polygon_valid,
            )
        ]
    semantic_support = float(
        np.mean(
            [
                float(item.get("confidence") or 0.0)
                for item in selected_planes.values()
            ]
        )
    ) if selected_planes else 0.0
    boundary_score = float(np.mean(edge_scores)) if edge_scores else 0.0
    vp_points = vanishing_frame.get("vanishing_points") or []
    vp_score = float(
        np.mean([float(item.get("confidence") or 0.0) for item in vp_points])
    ) if vp_points else 0.0
    positive_score = positive_count / max(len(selected_edges), 1)
    observed_ratio = float(hypothesis.get("observed_ratio") or 0.0)
    inferred_ratio = float(hypothesis.get("inferred_ratio") or 0.0)
    default_ratio = float(hypothesis.get("default_ratio") or 0.0)
    minimal_inference = max(0.0, 1.0 - inferred_ratio - default_ratio)
    score_components = {
        "semantic_plane_support": semantic_support,
        "structural_boundary_reprojection": boundary_score,
        "vanishing_direction_support": vp_score,
        "positive_depth_ratio": positive_score,
        "observed_evidence_ratio": observed_ratio,
        "minimal_inference": minimal_inference,
    }
    total = (
        0.25 * semantic_support
        + 0.25 * boundary_score
        + 0.15 * vp_score
        + 0.10 * positive_score
        + 0.15 * observed_ratio
        + 0.10 * minimal_inference
    )
    return {
        "projection_score": round(float(np.clip(total, 0.0, 1.0)), 6),
        "score_components": {
            key: round(float(value), 6)
            for key, value in score_components.items()
        },
        "projected_intersections": projections,
        "projected_floor_polygon": {
            "vertices": projected_vertices,
            "edges": list(floor_polygon.get("edges", [])),
            "closed": bool(floor_polygon.get("closed")),
            "open_boundary_ids": list(
                floor_polygon.get("open_boundary_ids", [])
            ),
        },
        "plane_support_regions": [
            {
                "plane_id": item["plane_id"],
                "role": item["role"],
                "image_support_bbox": item.get("image_support_bbox"),
            }
            for item in selected_planes.values()
            if item.get("image_support_bbox") is not None
        ],
    }


def render_projection_overlay(
    image_path: Path,
    score: Mapping[str, Any],
    output_path: Path,
    bundle_root: Path,
) -> Dict[str, Any]:
    image = cv2.imdecode(
        np.fromfile(str(image_path), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    if image is None:
        raise ValueError(f"failed_to_read_image:{image_path}")
    colors = {
        "floor": (220, 120, 40),
        "ceiling": (30, 190, 190),
        "wall_or_glass": (40, 180, 40),
    }
    for region in score.get("plane_support_regions", []):
        bbox = region.get("image_support_bbox")
        if not bbox:
            continue
        color = colors.get(str(region.get("role")), (180, 180, 180))
        first = (int(round(bbox[0])), int(round(bbox[1])))
        second = (int(round(bbox[2])), int(round(bbox[3])))
        cv2.rectangle(image, first, second, color, 2, cv2.LINE_AA)
    for item in score.get("projected_intersections", []):
        endpoints = np.asarray(item["endpoints_px"], dtype=np.float64)
        first = tuple(np.rint(endpoints[0]).astype(int))
        second = tuple(np.rint(endpoints[1]).astype(int))
        cv2.line(image, first, second, (255, 0, 255), 3, cv2.LINE_AA)
    polygon = score.get("projected_floor_polygon") or {}
    vertices = {
        item["vertex_id"]: item["point_px"]
        for item in polygon.get("vertices", [])
        if item.get("valid") and item.get("point_px") is not None
    }
    for edge in polygon.get("edges", []):
        first_value = vertices.get(edge.get("from"))
        second_value = vertices.get(edge.get("to"))
        if first_value is None or second_value is None:
            continue
        cv2.line(
            image,
            tuple(np.rint(first_value).astype(int)),
            tuple(np.rint(second_value).astype(int)),
            (255, 255, 0),
            4,
            cv2.LINE_AA,
        )
    for point in vertices.values():
        cv2.circle(
            image,
            tuple(np.rint(point).astype(int)),
            6,
            (0, 255, 255),
            -1,
            cv2.LINE_AA,
        )
    cv2.putText(
        image,
        f"V2 projection score: {score.get('projection_score', 0.0):.3f}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"V2 projection score: {score.get('projection_score', 0.0):.3f}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("projection_overlay_encode_failed")
    encoded.tofile(str(output_path))
    return file_reference(output_path, bundle_root)
