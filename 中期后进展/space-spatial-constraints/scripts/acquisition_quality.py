#!/usr/bin/env python3
"""Aggregate acquisition evidence without allowing scores to bypass hard gates."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from acquisition_artifacts import make_envelope
from acquisition_contracts import ESTIMATE_CLASS


CAPABILITY_TO_RECORD = {
    "camera": "camera",
    "semantic_surfaces": "semantic_surfaces",
    "depth": "depth",
    "structural_lines": "lines",
    "vanishing_frame": "vanishing_frame",
    "planes": "planes",
    "scale_anchors": "scale_anchors",
    "topology": "topology",
    "reconstruction_seeds": "seeds",
}


def _capability(
    payload: Mapping[str, Any],
    reasons: Sequence[str] = (),
) -> Dict[str, Any]:
    return {
        "status": payload.get("status", "unavailable"),
        "confidence": payload.get("confidence"),
        "reasons": list(reasons)
        or list(payload.get("failure_reasons") or payload.get("warnings") or []),
        "artifact_id": payload.get("artifact_id"),
    }


def _overall_status(
    capture_status: str,
    requested: Sequence[str],
    capabilities: Mapping[str, Mapping[str, Any]],
) -> str:
    if capture_status == "unavailable":
        return "unavailable"
    statuses = [
        capabilities[name]["status"]
        for name in requested
        if name in capabilities
    ]
    if not statuses:
        return "partial"
    if all(status == "passed" for status in statuses):
        return "passed"
    return "partial"


def build_quality_report(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    requested_capabilities: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    scale_level: str,
    multiview: Mapping[str, Any],
    layout_v2: Optional[Mapping[str, Any]] = None,
    cross_sections_v2: Optional[Mapping[str, Any]] = None,
    observability: Optional[Mapping[str, Any]] = None,
    pipeline_route: Optional[Mapping[str, Any]] = None,
    model_verification: Optional[Mapping[str, Any]] = None,
    semantic_feedback: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    capabilities = {
        name: _capability(records[key])
        for name, key in CAPABILITY_TO_RECORD.items()
        if key in records
    }
    seeds = records.get("seeds", {})
    seed_values = seeds.get("seeds") or []
    metric_passed = (
        seeds.get("model_class") == "DimensionedModel"
        and seeds.get("status") == "passed"
    )
    metric_values_available = any(
        any(
            value is not None
            for value in (hypothesis.get("values") or {}).values()
        )
        for hypothesis in seeds.get("metric_hypotheses", [])
    )
    metric_status = (
        "passed"
        if metric_passed and seed_values
        else "partial"
        if seed_values and metric_values_available
        else "unavailable"
    )
    capabilities["metric_dimensions"] = {
        "status": metric_status,
        "confidence": (
            max((float(item.get("seed_confidence") or 0.0) for item in seed_values), default=0.0)
            if metric_status != "unavailable"
            else None
        ),
        "reasons": (
            []
            if metric_status == "passed"
            else ["absolute_scale_weak_prior_only"]
            if metric_status == "partial"
            else ["absolute_scale_not_observed"]
        ),
        "artifact_id": seeds.get("artifact_id"),
    }
    capabilities["multiview_geometry"] = {
        "status": multiview.get("status", "unavailable"),
        "confidence": _multiview_confidence(multiview),
        "reasons": list(multiview.get("failure_reasons", [])),
        "artifact_id": records.get("camera", {}).get("artifact_id"),
    }
    if layout_v2 is not None:
        capabilities["piecewise_layout_v2"] = _capability(layout_v2)
    if cross_sections_v2 is not None:
        capabilities["cross_sections_v2"] = _capability(cross_sections_v2)
    if observability is not None:
        capabilities["observability"] = _capability(observability)
    if pipeline_route is not None:
        capabilities["pipeline_route"] = _capability(pipeline_route)
    if model_verification is not None:
        capabilities["model_spatial_assessment"] = _capability(
            model_verification
        )
    if semantic_feedback is not None:
        capabilities["semantic_feedback_recomputation"] = _capability(
            semantic_feedback
        )

    capture_status = str(records.get("capture", {}).get("status", "unavailable"))
    overall = _overall_status(capture_status, requested_capabilities, capabilities)
    if capture_status == "unavailable":
        action = "do_not_model"
    elif seeds.get("status") == "unavailable":
        action = (
            "request_additional_view"
            if multiview.get("status") == "unavailable" and len(images) > 1
            else "request_measurement"
        )
    elif overall == "passed" and metric_status == "passed":
        action = "use_as_strong_prior"
    else:
        action = "use_as_soft_prior"

    gates = {
        "G0_process_and_contract": {
            "status": "passed",
            "reasons": [],
        },
        "G1_input_and_artifact_integrity": {
            "status": capture_status,
            "reasons": list(records.get("capture", {}).get("failure_reasons", [])),
        },
        "G2_image_and_camera_metadata": {
            "status": capabilities.get("camera", {}).get("status", "unavailable"),
            "reasons": capabilities.get("camera", {}).get("reasons", []),
        },
        "G3_semantic_surfaces": {
            "status": capabilities.get("semantic_surfaces", {}).get("status", "unavailable"),
            "reasons": capabilities.get("semantic_surfaces", {}).get("reasons", []),
        },
        "G4_depth_evidence": {
            "status": capabilities.get("depth", {}).get("status", "unavailable"),
            "reasons": capabilities.get("depth", {}).get("reasons", []),
        },
        "G5_structural_lines_and_junctions": {
            "status": capabilities.get("structural_lines", {}).get("status", "unavailable"),
            "reasons": capabilities.get("structural_lines", {}).get("reasons", []),
        },
        "G6_vanishing_frame_and_camera": {
            "status": capabilities.get("vanishing_frame", {}).get("status", "unavailable"),
            "reasons": capabilities.get("vanishing_frame", {}).get("reasons", []),
        },
        "G7_planes_and_topology": {
            "status": _combined_status(
                capabilities.get("planes", {}).get("status", "unavailable"),
                capabilities.get("topology", {}).get("status", "unavailable"),
            ),
            "reasons": sorted(
                set(
                    capabilities.get("planes", {}).get("reasons", [])
                    + capabilities.get("topology", {}).get("reasons", [])
                )
            ),
        },
        "G8_scale_and_dimensions": {
            "status": metric_status,
            "reasons": capabilities["metric_dimensions"]["reasons"],
        },
        "G9_reconstruction_seed": {
            "status": capabilities.get("reconstruction_seeds", {}).get("status", "unavailable"),
            "reasons": capabilities.get("reconstruction_seeds", {}).get("reasons", []),
        },
    }
    if layout_v2 is not None:
        gates.update(dict(layout_v2.get("quality_gates") or {}))
    if model_verification is not None:
        gates["G14_model_assessment_binding"] = {
            "status": model_verification.get("status", "unavailable"),
            "reasons": list(
                model_verification.get("failure_reasons")
                or model_verification.get("warnings")
                or []
            ),
        }
    if semantic_feedback is not None:
        gates["G15_semantic_feedback_recomputation"] = {
            "status": semantic_feedback.get("status", "unavailable"),
            "reasons": list(
                semantic_feedback.get("failure_reasons")
                or semantic_feedback.get("warnings")
                or []
            ),
            "changed_artifacts": list(
                semantic_feedback.get("changed_artifacts") or []
            ),
        }
    warnings = sorted(
        {
            warning
            for payload in [
                *records.values(),
                *(
                    [model_verification]
                    if model_verification is not None
                    else []
                ),
                *(
                    [semantic_feedback]
                    if semantic_feedback is not None
                    else []
                ),
            ]
            for warning in payload.get("warnings", [])
        }
    )
    return make_envelope(
        "spatial_acquisition_quality_report.v1",
        request_id,
        images,
        overall,
        _overall_confidence(capabilities, requested_capabilities),
        producer,
        {
            "overall_status": overall,
            "estimate_class": ESTIMATE_CLASS,
            "capabilities": capabilities,
            "gates": gates,
            "dimension_eligibility": {
                "eligible_for_dimensions": metric_passed and bool(seed_values),
                "scale_level": scale_level,
                "multi_view_consistent": multiview.get("status") == "passed",
                "manual_review_needed": overall != "passed",
            },
            "recommended_downstream_action": action,
            "recommended_search_radius_ratio": (
                0.10 if action == "use_as_strong_prior" else 0.30
                if action == "use_as_soft_prior"
                else None
            ),
            "threshold_calibration_status": "provisional",
            "observability_report_id": (
                observability.get("artifact_id")
                if observability is not None
                else None
            ),
            "pipeline_route_id": (
                pipeline_route.get("artifact_id")
                if pipeline_route is not None
                else None
            ),
            "selected_pipeline": (
                (pipeline_route.get("selected_pipeline") or {}).get(
                    "pipeline_id"
                )
                if pipeline_route is not None
                else None
            ),
            "model_assessment_verification_id": (
                model_verification.get("artifact_id")
                if model_verification is not None
                else None
            ),
            "semantic_feedback_recomputation_id": (
                semantic_feedback.get("artifact_id")
                if semantic_feedback is not None
                else None
            ),
            "downstream_gate": {
                "name": "G10_rhino_binding",
                "status": "unavailable",
                "reason": "downstream_validation_required",
            },
        },
        warnings=warnings,
        failure_reasons=(
            ["input_integrity_failed"] if overall == "unavailable" else []
        ),
    )


def _combined_status(first: str, second: str) -> str:
    if first == "passed" and second == "passed":
        return "passed"
    if first == "unavailable" and second == "unavailable":
        return "unavailable"
    return "partial"


def _multiview_confidence(multiview: Mapping[str, Any]) -> Any:
    passed = [
        item
        for item in multiview.get("pairwise_geometry", [])
        if item.get("status") == "passed"
    ]
    if not passed:
        return None
    return round(
        min(
            0.9,
            sum(float(item.get("inlier_ratio") or 0.0) for item in passed)
            / len(passed),
        ),
        6,
    )


def _overall_confidence(
    capabilities: Mapping[str, Mapping[str, Any]],
    requested: Sequence[str],
) -> Any:
    values = [
        float(capabilities[name]["confidence"])
        for name in requested
        if name in capabilities
        and capabilities[name].get("confidence") is not None
        and capabilities[name].get("status") != "unavailable"
    ]
    return round(min(values), 6) if values else None
