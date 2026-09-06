#!/usr/bin/env python3
"""Build local cross-sections from V2 plane arrangements."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Sequence

import numpy as np

from acquisition_artifacts import make_envelope, semantic_identity
from floor_polygon_hypotheses import LATERAL_ROLES, floor_basis
from layout_contracts import validate_layout_hypotheses
from plane_arrangement import three_plane_vertex


def _parallel_distance(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
) -> Any:
    first_normal = np.asarray(first["normal"], dtype=np.float64)
    second_normal = np.asarray(second["normal"], dtype=np.float64)
    dot = float(first_normal @ second_normal)
    if abs(dot) < 0.9:
        return None
    aligned_offset = (
        float(second["offset"])
        if dot >= 0.0
        else -float(second["offset"])
    )
    return abs(float(first["offset"]) - aligned_offset)


def build_cross_sections(
    plane_nodes: Sequence[Mapping[str, Any]],
    layout_hypothesis: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    selected_ids = set(layout_hypothesis.get("plane_node_ids", []))
    selected = [
        item for item in plane_nodes if item["plane_id"] in selected_ids
    ]
    floors = [item for item in selected if item.get("role") == "floor"]
    ceilings = [item for item in selected if item.get("role") == "ceiling"]
    lateral = [
        item for item in selected if item.get("role") in LATERAL_ROLES
    ]
    if not floors:
        return []
    floor = max(floors, key=lambda item: float(item.get("confidence") or 0.0))
    basis = floor_basis(floor)
    side_planes = [
        item
        for item in lateral
        if abs(
            float(
                np.asarray(item["normal"], dtype=np.float64)
                @ basis["x_axis"]
            )
        )
        >= 0.65
    ]
    coordinates = [
        float(
            (
                np.asarray(item.get("centroid", basis["origin"]), dtype=np.float64)
                - basis["origin"]
            )
            @ basis["y_axis"]
        )
        for item in selected
    ]
    if coordinates:
        minimum, maximum = min(coordinates), max(coordinates)
    else:
        minimum, maximum = -0.5, 0.5
    if maximum - minimum <= 1e-6:
        positions = [minimum]
    else:
        positions = [
            minimum + (maximum - minimum) * ratio
            for ratio in (0.2, 0.5, 0.8)
        ]
    height = None
    height_evidence = []
    if ceilings:
        ceiling = max(
            ceilings,
            key=lambda item: float(item.get("confidence") or 0.0),
        )
        height = _parallel_distance(floor, ceiling)
        if height is not None:
            height_evidence = [floor["plane_id"], ceiling["plane_id"]]
    output = []
    for index, position in enumerate(positions, 1):
        origin = basis["origin"] + basis["y_axis"] * position
        section_plane = {
            "normal": basis["y_axis"],
            "offset": -float(basis["y_axis"] @ origin),
        }
        floor_points = []
        evidence_ids = [floor["plane_id"]]
        for lateral_plane in side_planes:
            result = three_plane_vertex([floor, lateral_plane, section_plane])
            if result is None:
                continue
            point, residual = result
            lateral_coordinate = float(
                (point - basis["origin"]) @ basis["x_axis"]
            )
            floor_points.append(
                {
                    "plane_id": lateral_plane["plane_id"],
                    "point": [round(float(value), 8) for value in point],
                    "lateral_coordinate": round(lateral_coordinate, 8),
                    "residual": round(float(residual), 10),
                }
            )
            evidence_ids.append(lateral_plane["plane_id"])
        width = None
        if len(floor_points) >= 2:
            lateral_values = [
                float(item["lateral_coordinate"]) for item in floor_points
            ]
            width = max(lateral_values) - min(lateral_values)
        output.append(
            {
                "cross_section_id": (
                    f"{layout_hypothesis['hypothesis_id']}-section-{index:02d}"
                ),
                "layout_hypothesis_id": layout_hypothesis["hypothesis_id"],
                "origin": [round(float(value), 8) for value in origin],
                "normal": [
                    round(float(value), 8) for value in basis["y_axis"]
                ],
                "coordinate_system": "acquisition_frame",
                "unit": "relative",
                "observation_status": "inferred",
                "source_evidence_ids": sorted(
                    set([*evidence_ids, *height_evidence])
                ),
                "floor_intersections": floor_points,
                "local_width": round(float(width), 8)
                if width is not None
                else None,
                "local_height": round(float(height), 8)
                if height is not None
                else None,
                "warnings": [
                    name
                    for name, value in (
                        ("local_width_unavailable", width),
                        ("local_height_unavailable", height),
                    )
                    if value is None
                ],
            }
        )
    return output


def build_cross_section_evidence(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    plane_nodes: Sequence[Mapping[str, Any]],
    hypotheses: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    sections = [
        section
        for hypothesis in hypotheses
        for section in build_cross_sections(plane_nodes, hypothesis)
    ]
    status = "partial" if sections else "unavailable"
    return make_envelope(
        "cross_section_evidence.v2",
        request_id,
        images,
        status,
        min(
            [
                float(hypothesis.get("confidence") or 0.0)
                for hypothesis in hypotheses
            ],
            default=0.0,
        )
        if sections
        else None,
        producer,
        {
            "coordinate_system": "acquisition_frame",
            "unit": "relative",
            "cross_sections": sections,
        },
        warnings=["cross_sections_are_relative_and_inferred"]
        if sections
        else [],
        failure_reasons=[] if sections else ["cross_sections_unavailable"],
    )


def bind_cross_section_ids(
    layout_payload: Dict[str, Any],
    cross_section_payload: Mapping[str, Any],
) -> None:
    sections_by_layout: Dict[str, list[str]] = {}
    for section in cross_section_payload.get("cross_sections", []):
        sections_by_layout.setdefault(
            str(section["layout_hypothesis_id"]),
            [],
        ).append(str(section["cross_section_id"]))
    for hypothesis in layout_payload.get("hypotheses", []):
        hypothesis["cross_section_ids"] = sections_by_layout.get(
            str(hypothesis["hypothesis_id"]),
            [],
        )
    layout_payload["artifact_id"] = semantic_identity(layout_payload)
    validate_layout_hypotheses(layout_payload)
