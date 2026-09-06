#!/usr/bin/env python3
"""Build conservative arbitrary-edge floor polygon hypotheses."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import numpy as np

from plane_arrangement import plane_intersection, three_plane_vertex


LATERAL_ROLES = {"wall_or_glass", "column", "opening", "unknown_structure"}


def floor_basis(floor: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    normal = np.asarray(floor["normal"], dtype=np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1e-8)
    origin = -float(floor["offset"]) * normal
    x_reference = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = x_reference - float(x_reference @ normal) * normal
    if float(np.linalg.norm(x_axis)) <= 1e-6:
        x_reference = np.asarray([0.0, 1.0, 0.0], dtype=np.float64)
        x_axis = x_reference - float(x_reference @ normal) * normal
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
    y_axis = np.cross(normal, x_axis)
    y_axis /= max(float(np.linalg.norm(y_axis)), 1e-8)
    return {
        "origin": origin,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "normal": normal,
    }


def project_to_floor(point: Sequence[float], basis: Mapping[str, np.ndarray]) -> np.ndarray:
    delta = np.asarray(point, dtype=np.float64) - basis["origin"]
    return np.asarray(
        [float(delta @ basis["x_axis"]), float(delta @ basis["y_axis"])],
        dtype=np.float64,
    )


def _geometry_type(
    lateral_planes: Sequence[Mapping[str, Any]],
    closed: bool,
) -> str:
    if not lateral_planes:
        return "open_partial"
    normals = [
        np.asarray(item["normal"], dtype=np.float64)
        for item in lateral_planes
    ]
    non_orthogonal = any(
        0.25 < abs(float(first @ second)) < 0.95
        for first_index, first in enumerate(normals)
        for second in normals[first_index + 1:]
    )
    if not closed:
        return "non_manhattan" if non_orthogonal else "open_partial"
    if len(lateral_planes) == 4 and not non_orthogonal:
        return "rectangular_box"
    return "polygonal_piecewise_planar"


def build_floor_polygon(
    floor: Mapping[str, Any],
    lateral_planes: Sequence[Mapping[str, Any]],
    candidate_id: str,
) -> Dict[str, Any]:
    basis = floor_basis(floor)
    vertices = []
    seen = set()
    cross_view = all(
        item.get("observation_status") == "cross_view"
        for item in [floor, *lateral_planes]
    )
    closed_candidate = cross_view and len(lateral_planes) >= 3

    def add_vertex(
        point: np.ndarray,
        source_planes: Sequence[Mapping[str, Any]],
        residual: float,
        source_kind: str,
    ) -> None:
        floor_point = project_to_floor(point, basis)
        key = tuple(np.rint(floor_point * 10000).astype(int))
        if key in seen:
            return
        seen.add(key)
        vertices.append(
            {
                "vertex_id": (
                    f"{candidate_id}-vertex-{len(vertices) + 1:03d}"
                ),
                "point": [round(float(value), 8) for value in point],
                "point_floor_2d": [
                    round(float(value), 8) for value in floor_point
                ],
                "status": "inferred",
                "source_kind": source_kind,
                "source_plane_ids": [
                    item["plane_id"] for item in source_planes
                ],
                "source_evidence_ids": [
                    evidence_id
                    for item in source_planes
                    for evidence_id in item.get("source_evidence_ids", [])
                ],
                "intersection_residual": round(float(residual), 10),
            }
        )

    if not closed_candidate:
        for lateral_plane in lateral_planes:
            result = plane_intersection(floor, lateral_plane)
            if result is None:
                continue
            point, direction, residual = result
            centroid = np.asarray(
                lateral_plane.get("centroid", point),
                dtype=np.float64,
            )
            support_point = (
                point + float((centroid - point) @ direction) * direction
            )
            add_vertex(
                support_point,
                [floor, lateral_plane],
                residual,
                "observed_region_projection_to_floor_intersection",
            )

    for first_index, first in enumerate(lateral_planes):
        for second in lateral_planes[first_index + 1:]:
            result = three_plane_vertex([floor, first, second])
            if result is None:
                continue
            point, residual = result
            add_vertex(
                point,
                [floor, first, second],
                residual,
                "three_plane_intersection",
            )
    if len(vertices) >= 2:
        center = np.mean(
            [item["point_floor_2d"] for item in vertices],
            axis=0,
        )
        vertices.sort(
            key=lambda item: math.atan2(
                float(item["point_floor_2d"][1]) - center[1],
                float(item["point_floor_2d"][0]) - center[0],
            )
        )
        for index, vertex in enumerate(vertices, 1):
            vertex["vertex_id"] = f"{candidate_id}-vertex-{index:03d}"

    closed = cross_view and len(lateral_planes) >= 3 and len(vertices) >= 3
    edges = []
    edge_limit = len(vertices) if closed else max(0, len(vertices) - 1)
    for index in range(edge_limit):
        next_index = (index + 1) % len(vertices)
        edges.append(
            {
                "edge_id": f"{candidate_id}-edge-{index + 1:03d}",
                "from": vertices[index]["vertex_id"],
                "to": vertices[next_index]["vertex_id"],
                "status": "inferred",
                "source_evidence_ids": sorted(
                    set(
                        vertices[index]["source_evidence_ids"]
                        + vertices[next_index]["source_evidence_ids"]
                    )
                ),
            }
        )
    open_boundary_count = 0 if closed else max(1, 2 if vertices else 1)
    open_boundaries = [
        {
            "open_boundary_id": f"{candidate_id}-open-{index + 1:02d}",
            "reason": "boundary_not_observed_or_not_cross_view_verified",
            "observation_status": "unavailable",
            "source_evidence_ids": [],
        }
        for index in range(open_boundary_count)
    ]
    geometry_type = _geometry_type(lateral_planes, closed)
    return {
        "floor_polygon_id": candidate_id,
        "geometry_type": "closed_polygon" if closed else "open_partial",
        "space_geometry_type": geometry_type,
        "floor_plane_id": floor["plane_id"],
        "lateral_plane_ids": [item["plane_id"] for item in lateral_planes],
        "vertices": vertices,
        "edges": edges,
        "closed": closed,
        "open_boundary_ids": [
            item["open_boundary_id"] for item in open_boundaries
        ],
        "open_boundaries": open_boundaries,
        "floor_basis": {
            key: [round(float(value), 8) for value in values]
            for key, values in basis.items()
        },
        "observation_status": "cross_view" if closed else "inferred",
        "confidence": round(
            min(
                [float(floor.get("confidence") or 0.0)]
                + [
                    float(item.get("confidence") or 0.0)
                    for item in lateral_planes
                ]
            )
            * (0.9 if closed else 0.65),
            6,
        ),
        "warnings": [] if closed else ["floor_polygon_kept_open"],
    }


def floor_polygon_candidates(
    plane_nodes: Sequence[Mapping[str, Any]],
    maximum_candidates: int = 3,
) -> list[Dict[str, Any]]:
    floors = sorted(
        [item for item in plane_nodes if item.get("role") == "floor"],
        key=lambda item: -float(item.get("confidence") or 0.0),
    )
    lateral = sorted(
        [item for item in plane_nodes if item.get("role") in LATERAL_ROLES],
        key=lambda item: -float(item.get("confidence") or 0.0),
    )
    if not floors:
        return []
    subsets = [lateral]
    if len(lateral) > 1:
        subsets.append(lateral[:-1])
        subsets.append(lateral[:1])
    output = []
    seen = set()
    for subset in subsets:
        signature = tuple(item["plane_id"] for item in subset)
        if signature in seen:
            continue
        seen.add(signature)
        output.append(
            build_floor_polygon(
                floors[0],
                subset,
                f"floor-polygon-{len(output) + 1:02d}",
            )
        )
        if len(output) >= maximum_candidates:
            break
    return output
