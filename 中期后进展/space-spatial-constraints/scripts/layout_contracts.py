#!/usr/bin/env python3
"""Strict V2 contracts for piecewise-planar spatial layout hypotheses."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from acquisition_contracts import (
    ContractError,
    is_finite_number,
    require_confidence,
    require_status,
)


OBSERVATION_STATUSES = {
    "observed",
    "cross_view",
    "inferred",
    "bounded_default",
    "unavailable",
}

GEOMETRY_TYPES = {
    "rectangular_box",
    "corridor",
    "l_shaped",
    "polygonal_piecewise_planar",
    "open_partial",
    "non_manhattan",
    "unsupported_curved_geometry",
    "unavailable",
}


def _require_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name}_missing")
    return value


def _require_point(value: Any, size: int, name: str) -> None:
    if (
        not isinstance(value, list)
        or len(value) != size
        or not all(is_finite_number(item) for item in value)
    ):
        raise ContractError(f"{name}_must_be_finite_{size}d_point")


def _require_observation_status(value: Any, name: str) -> str:
    if value not in OBSERVATION_STATUSES:
        raise ContractError(f"{name}_invalid_observation_status")
    return str(value)


def validate_plane_node(plane: Mapping[str, Any]) -> None:
    _require_id(plane.get("plane_id"), "plane_id")
    if plane.get("role") not in {
        "floor",
        "ceiling",
        "wall_or_glass",
        "column",
        "beam",
        "opening",
        "unknown_structure",
    }:
        raise ContractError("plane_role_invalid")
    _require_point(plane.get("normal"), 3, "plane_normal")
    if not is_finite_number(plane.get("offset")):
        raise ContractError("plane_offset_not_finite")
    if plane.get("unit") not in {"relative", "meter"}:
        raise ContractError("plane_unit_invalid")
    observation = _require_observation_status(
        plane.get("observation_status"),
        "plane",
    )
    support_images = plane.get("support_image_ids")
    evidence_ids = plane.get("source_evidence_ids")
    if not isinstance(support_images, list) or not isinstance(evidence_ids, list):
        raise ContractError("plane_support_arrays_missing")
    if observation in {"observed", "cross_view"} and (
        not support_images or not evidence_ids
    ):
        raise ContractError("observed_plane_requires_image_and_evidence")
    if observation == "cross_view" and len(set(support_images)) < 2:
        raise ContractError("cross_view_plane_requires_two_images")
    require_confidence(plane.get("confidence"), "plane_confidence")


def validate_intersection_edge(edge: Mapping[str, Any]) -> None:
    _require_id(edge.get("intersection_edge_id"), "intersection_edge_id")
    plane_ids = edge.get("plane_ids")
    if not isinstance(plane_ids, list) or len(plane_ids) != 2:
        raise ContractError("intersection_edge_requires_two_planes")
    line = edge.get("line_3d")
    if not isinstance(line, Mapping):
        raise ContractError("intersection_line_missing")
    _require_point(line.get("point"), 3, "intersection_point")
    _require_point(line.get("direction"), 3, "intersection_direction")
    observation = _require_observation_status(
        edge.get("observation_status"),
        "intersection_edge",
    )
    evidence_ids = edge.get("source_evidence_ids")
    if not isinstance(evidence_ids, list):
        raise ContractError("intersection_edge_evidence_ids_missing")
    if observation in {"observed", "cross_view"} and not evidence_ids:
        raise ContractError("observed_intersection_requires_evidence")


def validate_floor_polygon(polygon: Mapping[str, Any]) -> None:
    _require_id(polygon.get("floor_polygon_id"), "floor_polygon_id")
    if polygon.get("geometry_type") not in {
        "open_partial",
        "closed_polygon",
        "unavailable",
    }:
        raise ContractError("floor_polygon_geometry_type_invalid")
    vertices = polygon.get("vertices")
    edges = polygon.get("edges")
    if not isinstance(vertices, list) or not isinstance(edges, list):
        raise ContractError("floor_polygon_vertices_or_edges_missing")
    vertex_ids = set()
    for vertex in vertices:
        vertex_id = _require_id(vertex.get("vertex_id"), "vertex_id")
        if vertex_id in vertex_ids:
            raise ContractError("duplicate_floor_polygon_vertex")
        vertex_ids.add(vertex_id)
        _require_point(vertex.get("point"), 3, "floor_polygon_vertex")
        _require_observation_status(vertex.get("status"), "floor_polygon_vertex")
        if not isinstance(vertex.get("source_evidence_ids"), list):
            raise ContractError("floor_polygon_vertex_evidence_missing")
    for edge in edges:
        if edge.get("from") not in vertex_ids or edge.get("to") not in vertex_ids:
            raise ContractError("floor_polygon_edge_vertex_missing")
        _require_observation_status(edge.get("status"), "floor_polygon_edge")
    closed = polygon.get("closed")
    if not isinstance(closed, bool):
        raise ContractError("floor_polygon_closed_must_be_boolean")
    defaults = any(
        item.get("status") == "bounded_default"
        for item in [*vertices, *edges]
    )
    if closed and defaults:
        raise ContractError("closed_polygon_cannot_depend_on_default")
    open_boundaries = polygon.get("open_boundary_ids")
    if not isinstance(open_boundaries, list):
        raise ContractError("floor_polygon_open_boundaries_missing")
    if not closed and not open_boundaries:
        raise ContractError("open_polygon_requires_open_boundary")


def validate_layout_hypotheses(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != "spatial_layout_hypotheses.v2":
        raise ContractError("layout_schema_invalid")
    require_status(payload.get("status"))
    if payload.get("geometry_type") not in GEOMETRY_TYPES:
        raise ContractError("layout_geometry_type_invalid")
    if payload.get("coordinate_system") != "acquisition_frame":
        raise ContractError("layout_coordinate_system_invalid")
    if payload.get("unit") not in {"relative", "meter"}:
        raise ContractError("layout_unit_invalid")
    plane_nodes = payload.get("plane_nodes")
    intersection_edges = payload.get("intersection_edges")
    floor_polygons = payload.get("floor_polygon_candidates")
    hypotheses = payload.get("hypotheses")
    if not all(
        isinstance(value, list)
        for value in (plane_nodes, intersection_edges, floor_polygons, hypotheses)
    ):
        raise ContractError("layout_arrays_missing")
    for plane in plane_nodes:
        validate_plane_node(plane)
    for edge in intersection_edges:
        validate_intersection_edge(edge)
    for polygon in floor_polygons:
        validate_floor_polygon(polygon)
    if len(hypotheses) > 3:
        raise ContractError("too_many_layout_hypotheses")
    ranks = [item.get("rank") for item in hypotheses]
    if ranks != list(range(1, len(hypotheses) + 1)):
        raise ContractError("layout_hypothesis_ranks_invalid")
    signatures = [item.get("geometry_signature") for item in hypotheses]
    if len(signatures) != len(set(signatures)):
        raise ContractError("duplicate_layout_hypothesis")
    for hypothesis in hypotheses:
        _require_id(hypothesis.get("hypothesis_id"), "layout_hypothesis_id")
        require_status(hypothesis.get("status"), "layout_hypothesis_status")
        require_confidence(
            hypothesis.get("confidence"),
            "layout_hypothesis_confidence",
        )
        ratios = [
            hypothesis.get("observed_ratio"),
            hypothesis.get("inferred_ratio"),
            hypothesis.get("default_ratio"),
        ]
        if not all(
            is_finite_number(value) and 0.0 <= float(value) <= 1.0
            for value in ratios
        ):
            raise ContractError("layout_observability_ratios_invalid")
        if abs(sum(float(value) for value in ratios) - 1.0) > 1e-5:
            raise ContractError("layout_observability_ratios_must_sum_to_one")


def validate_cross_sections(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != "cross_section_evidence.v2":
        raise ContractError("cross_section_schema_invalid")
    require_status(payload.get("status"))
    sections = payload.get("cross_sections")
    if not isinstance(sections, list):
        raise ContractError("cross_sections_missing")
    for section in sections:
        _require_id(section.get("cross_section_id"), "cross_section_id")
        _require_point(section.get("origin"), 3, "cross_section_origin")
        _require_point(section.get("normal"), 3, "cross_section_normal")
        _require_observation_status(
            section.get("observation_status"),
            "cross_section",
        )
        if not isinstance(section.get("source_evidence_ids"), list):
            raise ContractError("cross_section_evidence_ids_missing")
