#!/usr/bin/env python3
"""Construct evidence-linked intersections between piecewise planes."""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np


def plane_intersection(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    first_normal = np.asarray(first["normal"], dtype=np.float64)
    second_normal = np.asarray(second["normal"], dtype=np.float64)
    direction = np.cross(first_normal, second_normal)
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-6:
        return None
    direction /= norm
    matrix = np.vstack([first_normal, second_normal, direction])
    target = np.asarray(
        [-float(first["offset"]), -float(second["offset"]), 0.0],
        dtype=np.float64,
    )
    try:
        point = np.linalg.solve(matrix, target)
    except np.linalg.LinAlgError:
        return None
    residual = max(
        abs(float(first_normal @ point + float(first["offset"]))),
        abs(float(second_normal @ point + float(second["offset"]))),
    )
    return point, direction, residual


def three_plane_vertex(
    planes: Sequence[Mapping[str, Any]],
) -> Optional[Tuple[np.ndarray, float]]:
    if len(planes) != 3:
        return None
    matrix = np.asarray([item["normal"] for item in planes], dtype=np.float64)
    target = -np.asarray([item["offset"] for item in planes], dtype=np.float64)
    if abs(float(np.linalg.det(matrix))) <= 1e-6:
        return None
    point = np.linalg.solve(matrix, target)
    residual = float(np.max(np.abs(matrix @ point - target)))
    return point, residual


def _roles(first: Mapping[str, Any], second: Mapping[str, Any]) -> set[str]:
    return {str(first["role"]), str(second["role"])}


def build_plane_arrangement(
    plane_nodes: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    intersections = []
    relations = []
    for first, second in itertools.combinations(plane_nodes, 2):
        role_pair = _roles(first, second)
        if (
            first["role"] == second["role"]
            and first["role"] in {"floor", "ceiling"}
        ):
            continue
        if role_pair == {"floor", "ceiling"}:
            continue
        first_normal = np.asarray(first["normal"], dtype=np.float64)
        second_normal = np.asarray(second["normal"], dtype=np.float64)
        cosine = abs(float(first_normal @ second_normal))
        if cosine >= 0.95:
            relation_type = "parallel_to"
        elif cosine <= 0.25:
            relation_type = "orthogonal_to"
        else:
            relation_type = "non_orthogonal_to"
        relations.append(
            {
                "relation_id": f"plane-relation-{len(relations) + 1:04d}",
                "type": relation_type,
                "plane_ids": [first["plane_id"], second["plane_id"]],
                "angle_degrees": round(
                    math.degrees(math.acos(np.clip(cosine, -1.0, 1.0))),
                    6,
                ),
                "source_evidence_ids": [
                    *first.get("source_evidence_ids", []),
                    *second.get("source_evidence_ids", []),
                ],
                "observation_status": "inferred",
            }
        )
        intersection = plane_intersection(first, second)
        if intersection is None:
            continue
        point, direction, residual = intersection
        is_floor_boundary = (
            "floor" in role_pair
            and bool(role_pair & {"wall_or_glass", "column", "opening"})
        )
        confidence = min(
            float(first.get("confidence") or 0.0),
            float(second.get("confidence") or 0.0),
        )
        intersections.append(
            {
                "intersection_edge_id": (
                    f"intersection--{first['plane_id']}--{second['plane_id']}"
                ),
                "plane_ids": [first["plane_id"], second["plane_id"]],
                "line_3d": {
                    "point": [round(float(value), 8) for value in point],
                    "direction": [
                        round(float(value), 8) for value in direction
                    ],
                },
                "visible_segments": [],
                "occluded_segments": [],
                "observation_status": "inferred",
                "source_evidence_ids": [
                    *first.get("source_evidence_ids", []),
                    *second.get("source_evidence_ids", []),
                ],
                "relation": (
                    "floor_boundary_candidate"
                    if is_floor_boundary
                    else "plane_intersection"
                ),
                "intersection_residual": round(residual, 10),
                "confidence": round(confidence * 0.8, 6),
            }
        )

    vertices = []
    for planes in itertools.combinations(plane_nodes, 3):
        result = three_plane_vertex(planes)
        if result is None:
            continue
        point, residual = result
        roles = {str(item["role"]) for item in planes}
        if "floor" not in roles or not roles & {"wall_or_glass", "column"}:
            continue
        vertices.append(
            {
                "arrangement_vertex_id": (
                    f"arrangement-vertex-{len(vertices) + 1:04d}"
                ),
                "plane_ids": [item["plane_id"] for item in planes],
                "point": [round(float(value), 8) for value in point],
                "residual": round(residual, 10),
                "observation_status": "inferred",
                "source_evidence_ids": [
                    evidence_id
                    for item in planes
                    for evidence_id in item.get("source_evidence_ids", [])
                ],
            }
        )
    return {
        "intersection_edges": intersections,
        "arrangement_vertices": vertices,
        "plane_relations": relations,
    }
