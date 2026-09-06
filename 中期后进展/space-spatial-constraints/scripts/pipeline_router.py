#!/usr/bin/env python3
"""Build an observability report and select the safest P0-P4 pipeline."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from acquisition_artifacts import make_envelope
from acquisition_contracts import ContractError, require_status


PIPELINES = {
    "P0": {
        "name": "single_view_weak_prior",
        "metric_output_allowed": False,
        "seed_policy": "relative_shape_with_bounded_scale",
    },
    "P1": {
        "name": "single_view_reliable_camera",
        "metric_output_allowed": False,
        "seed_policy": "relative_shape_with_bounded_scale",
    },
    "P2": {
        "name": "single_view_metric_anchor",
        "metric_output_allowed": True,
        "seed_policy": "metric_anchor",
    },
    "P3": {
        "name": "multiview_relative",
        "metric_output_allowed": False,
        "seed_policy": "multiview_relative_with_bounded_scale",
    },
    "P4": {
        "name": "multiview_metric",
        "metric_output_allowed": True,
        "seed_policy": "multiview_metric",
    },
}

RELIABLE_CAMERA_SOURCES = {
    "calibration_profile",
    "exif_35mm_equivalent",
    "exif_focal_plane_resolution",
    "orthogonal_vp_fit",
}
STRONG_SCALE_LEVELS = {"L1", "L2"}


def _selected_cameras(camera: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    selected = []
    for view in camera.get("views", []):
        selected_id = view.get("selected_camera_hypothesis_id")
        candidate = next(
            (
                item
                for item in view.get("camera_hypotheses", [])
                if item.get("camera_hypothesis_id") == selected_id
            ),
            None,
        )
        if candidate is not None:
            selected.append(candidate)
    return selected


def _layout_camera_ids(layout: Optional[Mapping[str, Any]]) -> list[str]:
    if not layout:
        return []
    output = []
    for hypothesis in layout.get("hypotheses", []):
        for camera_id in hypothesis.get("camera_hypothesis_ids", []):
            value = str(camera_id)
            if value not in output:
                output.append(value)
    return output


def _scale_observability(
    scale: Mapping[str, Any],
    scale_level: str,
) -> Dict[str, Any]:
    reports = list(scale.get("calibration_reports") or [])
    successful = [item for item in reports if item.get("success") is True]
    nondegenerate = [
        item
        for item in successful
        if isinstance(item.get("scale_factor"), (int, float))
        and math.isfinite(float(item["scale_factor"]))
        and abs(float(item["scale_factor"])) > 1e-6
        and item.get("degenerate_zero_slope") is not True
    ]
    direct_measurements = [
        item
        for item in scale.get("anchors", [])
        if item.get("status") == "applied"
        and item.get("source") == "user_measurement"
    ]
    metric_usable = (
        scale_level in STRONG_SCALE_LEVELS
        and bool(direct_measurements or nondegenerate)
    )
    return {
        "status": scale.get("status", "unavailable"),
        "strongest_scale_level": scale_level,
        "metric_scale_eligible": bool(scale.get("metric_scale_eligible")),
        "metric_scale_usable": metric_usable,
        "direct_measurement_count": len(direct_measurements),
        "successful_calibration_count": len(successful),
        "nondegenerate_calibration_count": len(nondegenerate),
        "degenerate_calibration_count": sum(
            item.get("degenerate_zero_slope") is True for item in reports
        ),
    }


def build_observability_report(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    camera: Mapping[str, Any],
    semantic: Mapping[str, Any],
    depth: Mapping[str, Any],
    lines: Mapping[str, Any],
    vanishing: Mapping[str, Any],
    scale: Mapping[str, Any],
    scale_level: str,
    multiview: Mapping[str, Any],
    planes: Mapping[str, Any],
    topology: Mapping[str, Any],
    relative_dimensions: Mapping[str, Any],
    layout: Optional[Mapping[str, Any]] = None,
    model_verification: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    selected_cameras = _selected_cameras(camera)
    camera_sources = [
        str((item.get("intrinsics") or {}).get("source") or "unavailable")
        for item in selected_cameras
    ]
    reliable_camera_count = sum(
        source in RELIABLE_CAMERA_SOURCES for source in camera_sources
    )
    passed_lines = [
        item for item in lines.get("lines", []) if item.get("status") == "passed"
    ]
    boundary_roles = sorted(
        {
            f"{item.get('side')}:{item.get('role')}"
            if item.get("side")
            else str(item.get("role"))
            for item in passed_lines
        }
    )
    required_boundaries = {
        "left:floor_wall",
        "right:floor_wall",
        "left:ceiling_wall",
        "right:ceiling_wall",
    }
    vp_count = sum(
        item.get("status") == "passed"
        for frame in vanishing.get("frames", [])
        for item in frame.get("vanishing_points", [])
    )
    complete_frame_count = sum(
        frame.get("status") == "passed"
        and frame.get("manhattan_consistent") is True
        for frame in vanishing.get("frames", [])
    )
    accepted_pairs = [
        item
        for item in multiview.get("pairwise_geometry", [])
        if item.get("status") == "passed"
    ]
    registered_ids = sorted((multiview.get("camera_poses") or {}).keys())
    plane_roles = sorted(
        {
            str(item.get("semantic_role") or item.get("role"))
            for item in planes.get("planes", [])
        }
    )
    scale_report = _scale_observability(scale, scale_level)
    available_relative_dimensions = sorted(
        name
        for name in ("width", "height", "visible_depth")
        if relative_dimensions.get(name) is not None
    )
    missing = []
    if reliable_camera_count != len(images):
        missing.append("reliable_camera_intrinsics")
    if not scale_report["metric_scale_usable"]:
        missing.append("absolute_scale")
    if not required_boundaries.issubset(boundary_roles):
        missing.append("complete_lateral_boundary_set")
    if relative_dimensions.get("width") is None:
        missing.append("relative_width")
    if len(images) == 1:
        missing.append("cross_view_parallax")
    elif multiview.get("status") != "passed":
        missing.append("accepted_multiview_geometry")
    missing.append("full_room_depth_endpoint")
    missing.extend(
        str(item)
        for item in (model_verification or {}).get(
            "model_missing_observations",
            [],
        )
    )

    geometry_available = any(
        payload.get("status") in {"passed", "partial"}
        for payload in (semantic, depth, lines, planes)
    )
    status = (
        "passed"
        if scale_report["metric_scale_usable"]
        and reliable_camera_count == len(images)
        and geometry_available
        else "partial"
        if geometry_available
        else "unavailable"
    )
    confidences = [
        float(payload["confidence"])
        for payload in (camera, semantic, depth, lines, vanishing, planes)
        if isinstance(payload.get("confidence"), (int, float))
    ]
    confidence = min(confidences) if confidences else None
    return make_envelope(
        "observability_report.v1",
        request_id,
        images,
        status,
        confidence,
        producer,
        {
            "view_count": len(images),
            "camera": {
                "status": camera.get("status", "unavailable"),
                "selected_intrinsics_sources": camera_sources,
                "reliable_intrinsics_count": reliable_camera_count,
                "assumed_only": bool(camera_sources)
                and all(source == "assumed_fov" for source in camera_sources),
            },
            "semantic_surfaces": {
                "status": semantic.get("status", "unavailable"),
            },
            "depth": {
                "status": depth.get("status", "unavailable"),
                "relative_depth_available": depth.get("status")
                in {"passed", "partial"},
                "uncertainty_available": any(
                    view.get("uncertainty_status") == "passed"
                    for view in depth.get("views", [])
                ),
            },
            "structural_geometry": {
                "line_status": lines.get("status", "unavailable"),
                "accepted_line_count": len(passed_lines),
                "accepted_boundary_roles": boundary_roles,
                "complete_required_boundary_set": required_boundaries.issubset(
                    boundary_roles
                ),
                "vanishing_point_count": vp_count,
                "complete_manhattan_frame_count": complete_frame_count,
            },
            "scale": scale_report,
            "multiview": {
                "status": multiview.get("status", "unavailable"),
                "accepted_pair_count": len(accepted_pairs),
                "registered_view_count": len(registered_ids),
                "registered_image_ids": registered_ids,
                "scale_status": multiview.get("scale_status", "relative"),
            },
            "layout": {
                "plane_status": planes.get("status", "unavailable"),
                "topology_status": topology.get("status", "unavailable"),
                "plane_roles": plane_roles,
                "relative_dimensions_available": available_relative_dimensions,
                "closure_status": (topology.get("closure") or {}).get(
                    "status",
                    "unavailable",
                ),
                "ranked_layout_count": len((layout or {}).get("hypotheses", [])),
            },
            "room_depth_observability": {
                "full_room_depth_observed": False,
                "visible_depth_available": relative_dimensions.get(
                    "visible_depth"
                )
                is not None,
                "reason": "full_room_depth_endpoint_not_observed",
            },
            "missing_observations": sorted(set(missing)),
            "model_assessment": {
                "verification_artifact_id": (
                    (model_verification or {}).get("artifact_id")
                ),
                "status": (
                    (model_verification or {}).get(
                        "status",
                        "unavailable",
                    )
                ),
                "verified_anchor_assessment_count": len(
                    (model_verification or {}).get(
                        "verified_anchor_assessments",
                        [],
                    )
                ),
                "verified_structural_line_hint_count": len(
                    (model_verification or {}).get(
                        "verified_structural_line_hints",
                        [],
                    )
                ),
            },
        },
        warnings=(
            ["observability_incomplete"]
            if status != "passed"
            else []
        ),
        failure_reasons=(
            ["spatial_evidence_unavailable"]
            if status == "unavailable"
            else []
        ),
    )


def _pipeline_eligibility(
    pipeline_id: str,
    report: Mapping[str, Any],
) -> Tuple[bool, list[str]]:
    view_count = int(report.get("view_count") or 0)
    camera_reliable = int(
        (report.get("camera") or {}).get("reliable_intrinsics_count") or 0
    ) >= max(view_count, 1)
    scale_usable = bool(
        (report.get("scale") or {}).get("metric_scale_usable")
    )
    multiview_passed = (
        (report.get("multiview") or {}).get("status") == "passed"
    )
    if pipeline_id == "P4":
        missing = [
            name
            for name, condition in (
                ("accepted_multiview_geometry", multiview_passed),
                ("absolute_scale", scale_usable),
            )
            if not condition
        ]
        return view_count >= 2 and not missing, missing
    if pipeline_id == "P3":
        missing = (
            [] if multiview_passed else ["accepted_multiview_geometry"]
        )
        return view_count >= 2 and not missing, missing
    if pipeline_id == "P2":
        missing = [] if scale_usable else ["absolute_scale"]
        return not multiview_passed and not missing, missing
    if pipeline_id == "P1":
        missing = [] if camera_reliable else ["reliable_camera_intrinsics"]
        return not multiview_passed and not missing, missing
    return True, []


def build_pipeline_route(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    observability: Mapping[str, Any],
    camera: Mapping[str, Any],
    layout: Optional[Mapping[str, Any]] = None,
    model_verification: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    evaluations = []
    for pipeline_id in ("P4", "P3", "P2", "P1", "P0"):
        eligible, missing = _pipeline_eligibility(pipeline_id, observability)
        evaluations.append(
            {
                "pipeline_id": pipeline_id,
                "name": PIPELINES[pipeline_id]["name"],
                "eligible": eligible,
                "missing_requirements": missing,
            }
        )
    selected_id = next(
        item["pipeline_id"] for item in evaluations if item["eligible"]
    )
    selected = PIPELINES[selected_id]
    camera_ids = [
        str(item["camera_hypothesis_id"])
        for item in (model_verification or {}).get(
            "accepted_camera_assessments",
            [],
        )
        if item.get("camera_hypothesis_id")
    ]
    if not camera_ids:
        camera_ids = _layout_camera_ids(layout)
    if not camera_ids:
        camera_ids = [
            str(view["selected_camera_hypothesis_id"])
            for view in camera.get("views", [])
            if view.get("selected_camera_hypothesis_id")
        ]
    missing = list(observability.get("missing_observations") or [])
    recommended_inputs = []
    if "absolute_scale" in missing:
        recommended_inputs.append(
            "one_user_measurement_or_fiducial"
        )
    if "cross_view_parallax" in missing:
        recommended_inputs.append(
            "one_additional_laterally_translated_view"
        )
    if "full_room_depth_endpoint" in missing:
        recommended_inputs.append(
            "view_showing_room_depth_endpoint"
        )
    confidence = {
        "P0": 0.20,
        "P1": 0.45,
        "P2": 0.70,
        "P3": 0.65,
        "P4": 0.85,
    }[selected_id]
    payload = make_envelope(
        "spatial_pipeline_route.v1",
        request_id,
        images,
        "passed",
        confidence,
        producer,
        {
            "observability_report_id": observability["artifact_id"],
            "selected_pipeline": {
                "pipeline_id": selected_id,
                **selected,
                "camera_hypothesis_ids": camera_ids,
                "recommended_search_radius_ratio": (
                    0.10
                    if selected_id in {"P2", "P4"}
                    else 0.30
                ),
            },
            "pipeline_evaluations": evaluations,
            "recommended_additional_inputs": recommended_inputs,
            "llm_policy": {
                "may_propose_scene_roles": True,
                "may_propose_bounded_hypotheses": True,
                "may_request_missing_observations": True,
                "may_override_hard_gates": False,
                "may_claim_unobserved_metric_dimensions": False,
                "inferred_source_label": "vlm_prior",
            },
            "model_assessment": {
                "verification_artifact_id": (
                    (model_verification or {}).get("artifact_id")
                ),
                "pipeline_recommendation": (
                    (model_verification or {}).get(
                        "pipeline_recommendation"
                    )
                ),
                "hard_gates_preserved": True,
            },
        },
    )
    validate_pipeline_route(payload)
    return payload


def validate_observability_report(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != "observability_report.v1":
        raise ContractError("observability_report_schema_invalid")
    require_status(payload.get("status"))
    view_count = payload.get("view_count")
    if (
        not isinstance(view_count, int)
        or isinstance(view_count, bool)
        or not 1 <= view_count <= 5
    ):
        raise ContractError("observability_view_count_invalid")
    scale = payload.get("scale")
    if not isinstance(scale, Mapping):
        raise ContractError("observability_scale_missing")
    if scale.get("strongest_scale_level") not in {
        "L1",
        "L2",
        "L3",
        "L4",
        "L5",
        "unavailable",
    }:
        raise ContractError("observability_scale_level_invalid")
    missing = payload.get("missing_observations")
    if not isinstance(missing, list) or not all(
        isinstance(item, str) for item in missing
    ):
        raise ContractError("observability_missing_observations_invalid")


def validate_pipeline_route(payload: Mapping[str, Any]) -> None:
    if payload.get("schema_version") != "spatial_pipeline_route.v1":
        raise ContractError("pipeline_route_schema_invalid")
    require_status(payload.get("status"))
    selected = payload.get("selected_pipeline")
    if not isinstance(selected, Mapping):
        raise ContractError("selected_pipeline_missing")
    selected_id = selected.get("pipeline_id")
    if selected_id not in PIPELINES:
        raise ContractError("selected_pipeline_invalid")
    evaluations = payload.get("pipeline_evaluations")
    if not isinstance(evaluations, list):
        raise ContractError("pipeline_evaluations_missing")
    matching = [
        item
        for item in evaluations
        if item.get("pipeline_id") == selected_id
    ]
    if len(matching) != 1 or matching[0].get("eligible") is not True:
        raise ContractError("selected_pipeline_not_eligible")
