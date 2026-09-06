#!/usr/bin/env python3
"""Joint camera, plane-subset, topology, and projection hypothesis search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from acquisition_artifacts import make_envelope
from camera_hypothesis_search import rank_camera_plane_hypotheses
from cheap_projection_scorer import (
    render_projection_overlay,
    score_layout_projection,
)
from floor_polygon_hypotheses import floor_polygon_candidates
from layout_contracts import validate_layout_hypotheses
from plane_arrangement import build_plane_arrangement
from plane_region_growing import build_piecewise_plane_candidates


def _signature(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _observability_ratios(
    plane_nodes: Sequence[Mapping[str, Any]],
    intersections: Sequence[Mapping[str, Any]],
    polygon: Mapping[str, Any],
) -> Tuple[float, float, float]:
    statuses = [
        *[str(item.get("observation_status")) for item in plane_nodes],
        *[str(item.get("observation_status")) for item in intersections],
        *[str(item.get("status")) for item in polygon.get("vertices", [])],
        *[str(item.get("status")) for item in polygon.get("edges", [])],
    ]
    counted = [
        item
        for item in statuses
        if item in {"observed", "cross_view", "inferred", "bounded_default"}
    ]
    if not counted:
        return 0.0, 0.0, 1.0
    observed = sum(item in {"observed", "cross_view"} for item in counted)
    inferred = sum(item == "inferred" for item in counted)
    defaults = sum(item == "bounded_default" for item in counted)
    total = observed + inferred + defaults
    return observed / total, inferred / total, defaults / total


def _frustum(
    image_id: str,
    camera: Mapping[str, Any],
) -> Dict[str, Any]:
    intrinsics = camera["intrinsics"]
    return {
        "visibility_frustum_id": f"{camera['camera_hypothesis_id']}-frustum",
        "image_id": image_id,
        "camera_hypothesis_id": camera["camera_hypothesis_id"],
        "projection": "perspective",
        "horizontal_fov_degrees": intrinsics.get("fov_degrees"),
        "near": 0.1,
        "far": 10.0,
        "unit": "relative",
        "observation_status": "inferred",
        "source_evidence_ids": [camera["camera_hypothesis_id"]],
    }


def _rename_polygon(
    polygon: Dict[str, Any],
    new_id: str,
) -> None:
    vertex_mapping = {
        str(item["vertex_id"]): (
            f"{new_id}-vertex-{index + 1:03d}"
        )
        for index, item in enumerate(polygon.get("vertices", []))
    }
    for item in polygon.get("vertices", []):
        item["vertex_id"] = vertex_mapping[str(item["vertex_id"])]
    for index, edge in enumerate(polygon.get("edges", []), 1):
        edge["edge_id"] = f"{new_id}-edge-{index:03d}"
        edge["from"] = vertex_mapping[str(edge["from"])]
        edge["to"] = vertex_mapping[str(edge["to"])]
    open_mapping = {}
    for index, item in enumerate(polygon.get("open_boundaries", []), 1):
        old_id = str(item["open_boundary_id"])
        new_open_id = f"{new_id}-open-{index:02d}"
        open_mapping[old_id] = new_open_id
        item["open_boundary_id"] = new_open_id
    polygon["open_boundary_ids"] = [
        open_mapping.get(str(item), str(item))
        for item in polygon.get("open_boundary_ids", [])
    ]
    polygon["floor_polygon_id"] = new_id


def build_layout_hypotheses(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    camera_evidence: Mapping[str, Any],
    line_evidence: Mapping[str, Any],
    frame_lookup: Mapping[str, Mapping[str, Any]],
    bundle_root: Path,
    request_id: str,
    producer: Mapping[str, Any],
    maximum_hypotheses: int = 3,
    preferred_camera_ids: Optional[Mapping[str, str]] = None,
    surface_regions_by_view: Optional[
        Mapping[
            str,
            Mapping[str, Sequence[Mapping[str, Any]]],
        ]
    ] = None,
    verified_line_ids_by_view: Optional[
        Mapping[str, Sequence[str]]
    ] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    candidates = []
    for view_record in camera_evidence.get("views", []):
        image_id = str(view_record["image_id"])
        view = next(
            item for item in views if str(item["image_id"]) == image_id
        )
        camera_candidates = view_record.get("camera_hypotheses", [])
        preferred_camera_id = (preferred_camera_ids or {}).get(image_id)
        if preferred_camera_id is not None:
            camera_candidates = [
                item
                for item in camera_candidates
                if str(item.get("camera_hypothesis_id"))
                == str(preferred_camera_id)
            ]
        planes_by_camera = {}
        reports_by_camera = {}
        for camera in camera_candidates:
            camera_id = str(camera["camera_hypothesis_id"])
            planes, report = build_piecewise_plane_candidates(
                view,
                legacy_views.get(image_id, {}),
                camera,
                surface_regions=(
                    surface_regions_by_view or {}
                ).get(image_id),
                supporting_line_ids=(
                    verified_line_ids_by_view or {}
                ).get(image_id),
            )
            planes_by_camera[camera_id] = planes
            reports_by_camera[camera_id] = report
        ranked_cameras = rank_camera_plane_hypotheses(
            camera_candidates,
            planes_by_camera,
            frame_lookup.get(image_id, {}),
        )
        for camera in ranked_cameras:
            camera_id = str(camera["camera_hypothesis_id"])
            planes = planes_by_camera[camera_id]
            if not planes:
                continue
            arrangement = build_plane_arrangement(planes)
            polygons = floor_polygon_candidates(planes, maximum_hypotheses)
            if not polygons:
                continue
            polygon = polygons[0]
            if (
                (camera.get("intrinsics") or {}).get("source")
                == "assumed_fov"
            ):
                polygon["space_geometry_type"] = "open_partial"
                polygon["warnings"] = sorted(
                    set(
                        polygon.get("warnings", [])
                        + ["geometry_type_limited_by_assumed_camera"]
                    )
                )
            selected_plane_ids = [
                item["plane_id"]
                for item in planes
                if item["plane_id"] == polygon["floor_plane_id"]
                or item["plane_id"] in polygon["lateral_plane_ids"]
                or item.get("role") == "ceiling"
            ]
            selected_planes = [
                item for item in planes if item["plane_id"] in selected_plane_ids
            ]
            selected_edges = [
                item
                for item in arrangement["intersection_edges"]
                if set(item["plane_ids"]).issubset(selected_plane_ids)
            ]
            observed, inferred, defaults = _observability_ratios(
                selected_planes,
                selected_edges,
                polygon,
            )
            provisional = {
                "hypothesis_id": "pending",
                "rank": 0,
                "camera_hypothesis_ids": [camera_id],
                "plane_node_ids": selected_plane_ids,
                "intersection_edge_ids": [
                    item["intersection_edge_id"] for item in selected_edges
                ],
                "floor_polygon_id": polygon["floor_polygon_id"],
                "cross_section_ids": [],
                "geometry_type": polygon["space_geometry_type"],
                "observed_ratio": observed,
                "inferred_ratio": inferred,
                "default_ratio": defaults,
                "confidence": 0.0,
                "status": "partial",
                "score_components": {},
                "difference_from_rank_1": [],
                "warnings": [
                    "single_view_layout_not_cross_view_verified"
                    if len(views) == 1
                    else "layout_thresholds_provisional"
                ],
            }
            projection = score_layout_projection(
                provisional,
                planes,
                arrangement["intersection_edges"],
                camera,
                line_evidence,
                frame_lookup.get(image_id, {}),
                polygon,
                int(view["normalized_width"]),
                int(view["normalized_height"]),
                view_record.get("T_acquisition_from_camera"),
            )
            plane_confidence = float(
                np.mean(
                    [
                        float(item.get("confidence") or 0.0)
                        for item in selected_planes
                    ]
                )
            ) if selected_planes else 0.0
            joint_score = (
                0.45 * float(camera["joint_score"])
                + 0.35 * float(projection["projection_score"])
                + 0.20 * plane_confidence
            )
            provisional["confidence"] = round(
                float(np.clip(joint_score, 0.0, 0.8)),
                6,
            )
            provisional["score_components"] = {
                "camera_plane_score": camera["joint_score"],
                "projection_score": projection["projection_score"],
                "plane_confidence": round(plane_confidence, 6),
                **projection["score_components"],
            }
            provisional["geometry_signature"] = _signature(
                {
                    "camera": camera_id,
                    "planes": selected_plane_ids,
                    "polygon": {
                        "closed": polygon["closed"],
                        "vertices": [
                            item["point"] for item in polygon["vertices"]
                        ],
                    },
                }
            )
            candidates.append(
                {
                    "hypothesis": provisional,
                    "camera": camera,
                    "planes": planes,
                    "arrangement": arrangement,
                    "polygon": polygon,
                    "projection": projection,
                    "view": view,
                    "camera_report": reports_by_camera[camera_id],
                }
            )
    candidates.sort(
        key=lambda item: (
            -float(item["hypothesis"]["confidence"]),
            item["hypothesis"]["geometry_signature"],
        )
    )
    selected = candidates[:maximum_hypotheses]
    all_planes = []
    all_edges = []
    all_polygons = []
    all_open_boundaries = []
    all_frustums = []
    seen_planes = set()
    seen_edges = set()
    reference = selected[0]["hypothesis"] if selected else None
    for rank, item in enumerate(selected, 1):
        hypothesis = item["hypothesis"]
        hypothesis["rank"] = rank
        hypothesis["hypothesis_id"] = f"layout-{rank:02d}"
        _rename_polygon(item["polygon"], f"floor-polygon-{rank:02d}")
        hypothesis["floor_polygon_id"] = item["polygon"]["floor_polygon_id"]
        if reference is not None and rank > 1:
            differences = []
            if (
                hypothesis["camera_hypothesis_ids"]
                != reference["camera_hypothesis_ids"]
            ):
                differences.append("camera_hypothesis")
            if hypothesis["plane_node_ids"] != reference["plane_node_ids"]:
                differences.append("plane_subset")
            if hypothesis["geometry_type"] != reference["geometry_type"]:
                differences.append("geometry_type")
            hypothesis["difference_from_rank_1"] = differences or [
                "joint_geometry_parameters"
            ]
        for plane in item["planes"]:
            if plane["plane_id"] not in seen_planes:
                seen_planes.add(plane["plane_id"])
                all_planes.append(plane)
        for edge in item["arrangement"]["intersection_edges"]:
            if edge["intersection_edge_id"] not in seen_edges:
                seen_edges.add(edge["intersection_edge_id"])
                all_edges.append(edge)
        all_polygons.append(item["polygon"])
        all_open_boundaries.extend(item["polygon"]["open_boundaries"])
        all_frustums.append(
            _frustum(str(item["view"]["image_id"]), item["camera"])
        )
        overlay_path = (
            bundle_root
            / "artifacts"
            / "v2"
            / f"layout_{rank:02d}_projection.png"
        )
        hypothesis["projection_overlay"] = render_projection_overlay(
            Path(item["view"]["normalized_path"]),
            item["projection"],
            overlay_path,
            bundle_root,
        )

    geometry_types = {
        item["hypothesis"]["geometry_type"] for item in selected
    }
    geometry_type = (
        next(iter(geometry_types))
        if len(geometry_types) == 1
        else "polygonal_piecewise_planar"
        if geometry_types
        else "unavailable"
    )
    hypotheses = [item["hypothesis"] for item in selected]
    status = "partial" if hypotheses else "unavailable"
    quality_gates = {
        "G10_camera_plane_joint_consistency": {
            "status": "partial" if hypotheses else "unavailable",
            "reason": "single_view_candidates_are_not_calibrated"
            if len(views) == 1
            else "thresholds_provisional",
        },
        "G11_plane_arrangement": {
            "status": "partial" if all_edges else "unavailable",
            "intersection_edge_count": len(all_edges),
        },
        "G12_polygon_and_closure": {
            "status": "partial" if all_polygons else "unavailable",
            "forced_closed_count": 0,
            "open_boundary_count": len(all_open_boundaries),
        },
        "G13_layout_seed": {
            "status": "partial" if hypotheses else "unavailable",
            "topology_distinct": len(
                {item["geometry_signature"] for item in hypotheses}
            )
            == len(hypotheses),
        },
    }
    payload = make_envelope(
        "spatial_layout_hypotheses.v2",
        request_id,
        views,
        status,
        max(
            [float(item["confidence"]) for item in hypotheses],
            default=None,
        ),
        producer,
        {
            "geometry_type": geometry_type,
            "coordinate_system": "acquisition_frame",
            "unit": "relative",
            "plane_nodes": all_planes,
            "intersection_edges": all_edges,
            "floor_polygon_candidates": all_polygons,
            "open_boundaries": all_open_boundaries,
            "visibility_frustums": all_frustums,
            "hypotheses": hypotheses,
            "quality_gates": quality_gates,
        },
        warnings=[
            "v2_layout_is_relative",
            "v2_layout_thresholds_provisional",
            *(
                ["real_multiview_accuracy_unvalidated"]
                if len(views) > 1
                else ["single_view_layout_is_partial"]
            ),
        ]
        if hypotheses
        else [],
        failure_reasons=[] if hypotheses else ["v2_layout_unavailable"],
    )
    validate_layout_hypotheses(payload)
    return payload, {
        "selected_candidates": selected,
        "plane_nodes": all_planes,
        "intersection_edges": all_edges,
        "floor_polygons": all_polygons,
        "hypotheses": hypotheses,
    }
