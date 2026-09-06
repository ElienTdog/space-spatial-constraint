#!/usr/bin/env python3
"""Contracts and deterministic verification for model spatial assessments."""

from __future__ import annotations

import copy
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import numpy as np

from acquisition_artifacts import (
    file_reference,
    make_envelope,
    semantic_identity,
    utc_now,
    validate_bundle,
    write_json,
)
from acquisition_contracts import (
    EXTENSION_FILES,
    MANIFEST_SCHEMA_VERSION,
    RECORD_FILES,
    ContractError,
    require_confidence,
    require_status,
    validate_common_envelope,
)


ASSESSMENT_SCHEMA_VERSION = "model_spatial_assessment.v1"
INSPECTION_SCHEMA_VERSION = "model_spatial_inspection.v1"
VERIFICATION_SCHEMA_VERSION = "model_assessment_verification.v1"
PIPELINES = {"P0", "P1", "P2", "P3", "P4"}
ANCHOR_DECISIONS = {"accepted", "rejected", "uncertain", "proposed"}
SURFACE_DECISIONS = {"accepted", "rejected", "uncertain"}
STRUCTURAL_LINE_ROLES = {
    "floor_wall",
    "ceiling_wall",
    "vertical_boundary",
    "beam_edge",
    "opening_edge",
    "unknown",
}
SURFACE_ROLES = {
    "floor",
    "ceiling",
    "wall_or_glass",
    "glass",
    "column",
    "opening",
    "main_beam",
    "unknown",
}
SIDES = {"left", "right", "center", "unknown"}
ANCHOR_CLASS_POLICIES = {
    "person": {"height": (0.8, 2.4)},
    "door": {"height": (1.6, 3.5), "width": (0.5, 3.0)},
    "handrail": {"height": (0.6, 1.4)},
    "railing": {"height": (0.6, 1.6)},
    "chair": {"height": (0.35, 1.5), "width": (0.25, 1.5)},
    "bench": {"height": (0.3, 1.5), "width": (0.5, 5.0)},
    "tile": {"width": (0.05, 2.0), "length": (0.05, 2.0)},
    "panel": {"width": (0.1, 4.0), "length": (0.1, 4.0)},
}


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _artifact_ids(records: Mapping[str, Mapping[str, Any]]) -> Dict[str, str]:
    return {
        key: str(payload["artifact_id"])
        for key, payload in records.items()
        if isinstance(payload.get("artifact_id"), str)
    }


def _normalized_segment(line: Mapping[str, Any]) -> list[list[float]]:
    width = max(float(line.get("image_width") or 1.0), 1.0)
    height = max(float(line.get("image_height") or 1.0), 1.0)
    return [
        [
            round(float(point[0]) / width, 8),
            round(float(point[1]) / height, 8),
        ]
        for point in line.get("endpoints_px", [])
    ]


def build_model_spatial_inspection(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    space_type: str,
    requested_capabilities: Sequence[str],
    records: Mapping[str, Mapping[str, Any]],
    observability: Mapping[str, Any],
    route: Mapping[str, Any],
    layout: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    capture_by_id = {
        str(item["image_id"]): item
        for item in records["capture"].get("images", [])
    }
    semantic_by_id = {
        str(item["image_id"]): item
        for item in records["semantic_surfaces"].get("views", [])
    }
    depth_by_id = {
        str(item["image_id"]): item
        for item in records["depth"].get("views", [])
    }
    overlay_by_id = {
        str(item["image_id"]): item
        for item in (
            (records["lines"].get("artifacts") or {}).get(
                "structural_edges",
                [],
            )
        )
    }
    image_assets = []
    for image in images:
        image_id = str(image["image_id"])
        capture = capture_by_id.get(image_id, {})
        semantic = semantic_by_id.get(image_id, {})
        depth = depth_by_id.get(image_id, {})
        image_assets.append(
            {
                "image_id": image_id,
                "normalized_image": capture.get("normalized"),
                "original_image": capture.get("original"),
                "semantic_masks": semantic.get(
                    "combined_structural_mask",
                    {},
                ),
                "depth_visualization": depth.get(
                    "depth_visualization_artifact"
                ),
                "structural_line_overlay": overlay_by_id.get(image_id),
            }
        )

    camera_candidates = []
    for view in records["camera"].get("views", []):
        for item in view.get("camera_hypotheses", []):
            intrinsics = item.get("intrinsics") or {}
            camera_candidates.append(
                {
                    "image_id": view.get("image_id"),
                    "camera_hypothesis_id": item.get(
                        "camera_hypothesis_id"
                    ),
                    "intrinsics_source": intrinsics.get("source"),
                    "fov_degrees": intrinsics.get("fov_degrees"),
                    "confidence": intrinsics.get("confidence"),
                    "status": item.get("status"),
                }
            )

    surfaces = []
    for view in records["semantic_surfaces"].get("views", []):
        for item in view.get("surfaces", []):
            surfaces.append(
                {
                    "image_id": view.get("image_id"),
                    "surface_role": item.get("surface_class"),
                    "pixel_count": item.get("pixel_count"),
                    "coverage_ratio": item.get("coverage_ratio"),
                    "confidence": item.get("confidence_mean"),
                    "status": item.get("status"),
                }
            )

    lines = [
        {
            "line_id": item.get("line_id"),
            "image_id": item.get("image_id"),
            "role": item.get("role"),
            "side": item.get("side") or "unknown",
            "segment_normalized": _normalized_segment(item),
            "source": item.get("source"),
            "semantic_support": item.get("semantic_band_support"),
            "depth_support": item.get("depth_support"),
            "confidence": item.get("confidence"),
            "status": item.get("status"),
        }
        for item in records["lines"].get("lines", [])
    ]
    anchors = [
        {
            "anchor_id": item.get("anchor_id"),
            "image_id": item.get("image_id"),
            "object_class": item.get("object_class"),
            "source": item.get("source"),
            "scale_level": item.get("scale_level"),
            "bbox_px": (item.get("image_geometry") or {}).get("bbox_px"),
            "assumed_dimension": item.get("assumed_dimension"),
            "confidence": item.get("confidence"),
            "status": item.get("status"),
        }
        for item in records["scale_anchors"].get("anchors", [])
    ]
    return make_envelope(
        INSPECTION_SCHEMA_VERSION,
        request_id,
        images,
        "partial",
        observability.get("confidence"),
        producer,
        {
            "phase": "inspect",
            "space_type": space_type,
            "requested_capabilities": list(requested_capabilities),
            "assessment_schema_version": ASSESSMENT_SCHEMA_VERSION,
            "evidence_artifact_ids": _artifact_ids(records),
            "preliminary_observability_report_id": observability[
                "artifact_id"
            ],
            "preliminary_pipeline_route_id": route["artifact_id"],
            "preliminary_pipeline": (
                route.get("selected_pipeline") or {}
            ).get("pipeline_id"),
            "image_assets": image_assets,
            "anchor_candidates": anchors,
            "surface_candidates": surfaces,
            "structural_line_candidates": lines,
            "camera_candidates": camera_candidates,
            "layout_hypothesis_ids": [
                str(item.get("hypothesis_id"))
                for item in (layout or {}).get("hypotheses", [])
                if item.get("hypothesis_id")
            ],
            "missing_observations": list(
                observability.get("missing_observations") or []
            ),
            "model_policy": {
                "may_assess_anchor_suitability": True,
                "may_propose_bounded_anchor_priors": True,
                "may_assign_semantic_surface_roles": True,
                "may_rank_existing_camera_hypotheses": True,
                "may_propose_structural_line_hints": True,
                "may_override_hard_gates": False,
                "may_claim_unobserved_metric_dimensions": False,
                "all_inferred_dimensions_use_source": "vlm_prior",
            },
        },
        warnings=["model_assessment_required_before_solve"],
    )


def validate_model_spatial_inspection(payload: Mapping[str, Any]) -> None:
    validate_common_envelope(payload, INSPECTION_SCHEMA_VERSION)
    if payload.get("phase") != "inspect":
        raise ContractError("model_spatial_inspection_phase_invalid")
    if payload.get("assessment_schema_version") != ASSESSMENT_SCHEMA_VERSION:
        raise ContractError("model_spatial_inspection_assessment_schema_invalid")
    for name in (
        "evidence_artifact_ids",
        "image_assets",
        "anchor_candidates",
        "surface_candidates",
        "structural_line_candidates",
        "camera_candidates",
        "missing_observations",
        "model_policy",
        "requested_capabilities",
    ):
        if name not in payload:
            raise ContractError(f"model_spatial_inspection_{name}_missing")


def _validate_normalized_box(value: Any, name: str) -> list[float]:
    if (
        not isinstance(value, list)
        or len(value) != 4
        or any(_finite(item) is None for item in value)
    ):
        raise ContractError(f"{name}_must_be_four_finite_numbers")
    box = [float(item) for item in value]
    if not all(0.0 <= item <= 1.0 for item in box):
        raise ContractError(f"{name}_outside_normalized_image")
    if box[0] >= box[2] or box[1] >= box[3]:
        raise ContractError(f"{name}_degenerate")
    return box


def _validate_normalized_segment(
    value: Any,
    name: str,
) -> list[list[float]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ContractError(f"{name}_must_have_two_points")
    output = []
    for point in value:
        if (
            not isinstance(point, list)
            or len(point) != 2
            or any(_finite(item) is None for item in point)
        ):
            raise ContractError(f"{name}_point_invalid")
        normalized = [float(item) for item in point]
        if not all(0.0 <= item <= 1.0 for item in normalized):
            raise ContractError(f"{name}_outside_normalized_image")
        output.append(normalized)
    if np.linalg.norm(np.asarray(output[1]) - np.asarray(output[0])) <= 1e-4:
        raise ContractError(f"{name}_degenerate")
    return output


def _validate_string_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item for item in value
    ):
        raise ContractError(f"{name}_must_be_string_array")
    return list(value)


def _validate_dimension_prior(value: Any, name: str) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ContractError(f"{name}_must_be_object_or_null")
    kind = value.get("kind")
    if kind not in {"height", "width", "length"}:
        raise ContractError(f"{name}.kind_invalid")
    minimum = _finite(value.get("minimum"))
    maximum = _finite(value.get("maximum"))
    if (
        minimum is None
        or maximum is None
        or not 0.01 <= minimum <= maximum <= 10.0
        or maximum / minimum > 5.0
    ):
        raise ContractError(f"{name}_interval_invalid")
    if value.get("unit") != "meter" or value.get("source") != "vlm_prior":
        raise ContractError(f"{name}_must_be_meter_vlm_prior")
    return {
        "kind": str(kind),
        "minimum": minimum,
        "maximum": maximum,
        "unit": "meter",
        "source": "vlm_prior",
    }


def normalize_model_spatial_assessment(
    raw: Mapping[str, Any],
    inspection_manifest: Mapping[str, Any],
    inspection: Mapping[str, Any],
) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ContractError("model_spatial_assessment_must_be_object")
    payload = copy.deepcopy(dict(raw))
    required_fields = {
        "schema_version",
        "request_id",
        "input_images",
        "input_set_digest",
        "status",
        "confidence",
        "producer",
        "inspection_manifest_id",
        "inspection_artifact_id",
        "evidence_bindings",
        "scene_assessment",
        "anchor_assessments",
        "surface_role_assessments",
        "structural_line_hints",
        "camera_assessments",
        "missing_observations",
        "recommended_pipeline",
        "warnings",
        "failure_reasons",
    }
    allowed_fields = required_fields | {"artifact_id"}
    missing_fields = sorted(required_fields - set(payload))
    if missing_fields:
        raise ContractError(
            "model_spatial_assessment_missing_fields:"
            + ",".join(missing_fields)
        )
    unknown_fields = sorted(set(payload) - allowed_fields)
    if unknown_fields:
        raise ContractError(
            "model_spatial_assessment_unknown_fields:"
            + ",".join(unknown_fields)
        )
    if payload.get("schema_version") != ASSESSMENT_SCHEMA_VERSION:
        raise ContractError("model_spatial_assessment_schema_invalid")
    if payload.get("inspection_manifest_id") != inspection_manifest.get(
        "manifest_id"
    ):
        raise ContractError("assessment_inspection_manifest_id_mismatch")
    if payload.get("request_id") != inspection_manifest.get("request_id"):
        raise ContractError("assessment_request_id_mismatch")
    if payload.get("input_images") != inspection_manifest.get("input_images"):
        raise ContractError("assessment_input_images_mismatch")
    if payload.get("input_set_digest") != inspection_manifest.get(
        "input_set_digest"
    ):
        raise ContractError("assessment_input_set_digest_mismatch")
    if payload.get("inspection_artifact_id") != inspection.get("artifact_id"):
        raise ContractError("assessment_inspection_artifact_id_mismatch")
    bindings = payload.get("evidence_bindings")
    if not isinstance(bindings, Mapping) or not bindings:
        raise ContractError("assessment_evidence_bindings_missing")
    expected_bindings = inspection.get("evidence_artifact_ids") or {}
    for name, artifact_id in bindings.items():
        if not isinstance(artifact_id, str) or not artifact_id.startswith(
            "sha256:"
        ):
            raise ContractError(
                f"assessment_evidence_binding_invalid:{name}"
            )
        if expected_bindings.get(name) != artifact_id:
            raise ContractError(
                f"assessment_evidence_binding_mismatch:{name}"
            )

    status = require_status(payload.get("status"))
    confidence = require_confidence(
        payload.get("confidence"),
        "assessment.confidence",
    )
    if status == "passed" and confidence is None:
        raise ContractError("passed_assessment_requires_confidence")
    producer = payload.get("producer")
    if (
        not isinstance(producer, Mapping)
        or not isinstance(producer.get("engine"), str)
        or not isinstance(producer.get("engine_version"), str)
    ):
        raise ContractError("assessment_producer_invalid")
    scene = payload.get("scene_assessment")
    if (
        not isinstance(scene, Mapping)
        or not isinstance(scene.get("scene_type"), str)
        or not isinstance(scene.get("layout_type"), str)
    ):
        raise ContractError("assessment_scene_assessment_invalid")
    require_confidence(
        scene.get("confidence"),
        "assessment.scene_assessment.confidence",
    )
    _validate_string_list(
        scene.get("reasons"),
        "assessment.scene_assessment.reasons",
    )

    image_ids = {
        str(item["image_id"])
        for item in inspection_manifest["input_images"]
    }
    for name in (
        "anchor_assessments",
        "surface_role_assessments",
        "structural_line_hints",
        "camera_assessments",
    ):
        if not isinstance(payload.get(name), list):
            raise ContractError(f"assessment_{name}_must_be_array")

    anchor_ids = set()
    for index, item in enumerate(payload["anchor_assessments"]):
        if not isinstance(item, Mapping):
            raise ContractError(f"anchor_assessments[{index}]_invalid")
        assessment_id = item.get("assessment_id")
        if not isinstance(assessment_id, str) or not assessment_id:
            raise ContractError(f"anchor_assessments[{index}].assessment_id_invalid")
        if assessment_id in anchor_ids:
            raise ContractError("duplicate_anchor_assessment_id")
        anchor_ids.add(assessment_id)
        if item.get("image_id") not in image_ids:
            raise ContractError(f"anchor_assessments[{index}].image_id_invalid")
        if item.get("decision") not in ANCHOR_DECISIONS:
            raise ContractError(f"anchor_assessments[{index}].decision_invalid")
        existing_id = item.get("evidence_anchor_id")
        if existing_id is not None and not isinstance(existing_id, str):
            raise ContractError(
                f"anchor_assessments[{index}].evidence_anchor_id_invalid"
            )
        if item.get("decision") != "proposed" and not existing_id:
            raise ContractError(
                f"anchor_assessments[{index}]_existing_anchor_required"
            )
        if item.get("decision") == "proposed":
            _validate_normalized_box(
                item.get("bbox_normalized"),
                f"anchor_assessments[{index}].bbox_normalized",
            )
        if not isinstance(item.get("object_class"), str):
            raise ContractError(
                f"anchor_assessments[{index}].object_class_invalid"
            )
        require_confidence(
            item.get("confidence"),
            f"anchor_assessments[{index}].confidence",
        )
        _validate_dimension_prior(
            item.get("dimension_prior"),
            f"anchor_assessments[{index}].dimension_prior",
        )
        _validate_string_list(
            item.get("reasons"),
            f"anchor_assessments[{index}].reasons",
        )

    for index, item in enumerate(payload["surface_role_assessments"]):
        if not isinstance(item, Mapping):
            raise ContractError(f"surface_role_assessments[{index}]_invalid")
        if item.get("image_id") not in image_ids:
            raise ContractError(
                f"surface_role_assessments[{index}].image_id_invalid"
            )
        if item.get("surface_role") not in SURFACE_ROLES:
            raise ContractError(
                f"surface_role_assessments[{index}].surface_role_invalid"
            )
        if item.get("decision") not in SURFACE_DECISIONS:
            raise ContractError(
                f"surface_role_assessments[{index}].decision_invalid"
            )
        region = item.get("region_normalized")
        if region is not None:
            _validate_normalized_box(
                region,
                f"surface_role_assessments[{index}].region_normalized",
            )
        require_confidence(
            item.get("confidence"),
            f"surface_role_assessments[{index}].confidence",
        )
        _validate_string_list(
            item.get("reasons"),
            f"surface_role_assessments[{index}].reasons",
        )

    hint_ids = set()
    for index, item in enumerate(payload["structural_line_hints"]):
        if not isinstance(item, Mapping):
            raise ContractError(f"structural_line_hints[{index}]_invalid")
        hint_id = item.get("hint_id")
        if not isinstance(hint_id, str) or not hint_id:
            raise ContractError(f"structural_line_hints[{index}].hint_id_invalid")
        if hint_id in hint_ids:
            raise ContractError("duplicate_structural_line_hint_id")
        hint_ids.add(hint_id)
        if item.get("image_id") not in image_ids:
            raise ContractError(
                f"structural_line_hints[{index}].image_id_invalid"
            )
        if item.get("role") not in STRUCTURAL_LINE_ROLES:
            raise ContractError(f"structural_line_hints[{index}].role_invalid")
        if item.get("side") not in SIDES:
            raise ContractError(f"structural_line_hints[{index}].side_invalid")
        source_line_id = item.get("source_line_id")
        if source_line_id is not None and not isinstance(source_line_id, str):
            raise ContractError(
                f"structural_line_hints[{index}].source_line_id_invalid"
            )
        _validate_normalized_segment(
            item.get("segment_normalized"),
            f"structural_line_hints[{index}].segment_normalized",
        )
        require_confidence(
            item.get("confidence"),
            f"structural_line_hints[{index}].confidence",
        )
        _validate_string_list(
            item.get("reasons"),
            f"structural_line_hints[{index}].reasons",
        )

    for index, item in enumerate(payload["camera_assessments"]):
        if not isinstance(item, Mapping):
            raise ContractError(f"camera_assessments[{index}]_invalid")
        if item.get("image_id") not in image_ids:
            raise ContractError(f"camera_assessments[{index}].image_id_invalid")
        if not isinstance(item.get("preferred_camera_hypothesis_id"), str):
            raise ContractError(
                f"camera_assessments[{index}].camera_hypothesis_id_invalid"
            )
        require_confidence(
            item.get("confidence"),
            f"camera_assessments[{index}].confidence",
        )
        _validate_string_list(
            item.get("reasons"),
            f"camera_assessments[{index}].reasons",
        )

    recommended = payload.get("recommended_pipeline")
    if (
        not isinstance(recommended, Mapping)
        or recommended.get("pipeline_id") not in PIPELINES
    ):
        raise ContractError("assessment_recommended_pipeline_invalid")
    _validate_string_list(
        recommended.get("reasons"),
        "assessment.recommended_pipeline.reasons",
    )
    _validate_string_list(
        payload.get("missing_observations"),
        "assessment.missing_observations",
    )
    _validate_string_list(payload.get("warnings"), "assessment.warnings")
    _validate_string_list(
        payload.get("failure_reasons"),
        "assessment.failure_reasons",
    )

    expected_id = semantic_identity(payload)
    supplied_id = payload.get("artifact_id")
    if supplied_id not in (None, "") and supplied_id != expected_id:
        raise ContractError("assessment_artifact_id_mismatch")
    payload["artifact_id"] = expected_id
    validate_common_envelope(payload, ASSESSMENT_SCHEMA_VERSION)
    return payload


def _segment_distance(
    first: Sequence[Sequence[float]],
    second: Sequence[Sequence[float]],
) -> float:
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    direct = max(
        float(np.linalg.norm(first_array[0] - second_array[0])),
        float(np.linalg.norm(first_array[1] - second_array[1])),
    )
    reverse = max(
        float(np.linalg.norm(first_array[0] - second_array[1])),
        float(np.linalg.norm(first_array[1] - second_array[0])),
    )
    return min(direct, reverse)


def _verify_anchor_assessments(
    assessment: Mapping[str, Any],
    scale: Mapping[str, Any],
    camera: Mapping[str, Any],
) -> Tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    existing = {
        str(item.get("anchor_id")): item
        for item in scale.get("anchors", [])
    }
    accepted = []
    rejected = []
    image_dimensions = {
        str(view["image_id"]): (
            int((view.get("camera_hypotheses") or [{}])[0].get("image_width") or 0),
            int((view.get("camera_hypotheses") or [{}])[0].get("image_height") or 0),
        )
        for view in camera.get("views", [])
    }
    for item in assessment.get("anchor_assessments", []):
        decision = str(item["decision"])
        evidence_id = item.get("evidence_anchor_id")
        if decision == "proposed":
            prior = item.get("dimension_prior")
            if not isinstance(prior, Mapping):
                rejected.append(
                    {
                        "assessment_id": item["assessment_id"],
                        "reason": "proposed_anchor_requires_bounded_dimension_prior",
                    }
                )
                continue
            bbox = [float(value) for value in item["bbox_normalized"]]
            box_width = bbox[2] - bbox[0]
            box_height = bbox[3] - bbox[1]
            image_width, image_height = image_dimensions.get(
                str(item["image_id"]),
                (0, 0),
            )
            pixel_width = box_width * image_width
            pixel_height = box_height * image_height
            if (
                box_width < 0.01
                or box_height < 0.01
                or (
                    image_width > 0
                    and image_height > 0
                    and min(pixel_width, pixel_height) < 8.0
                )
            ):
                rejected.append(
                    {
                        "assessment_id": item["assessment_id"],
                        "reason": "proposed_anchor_image_support_too_small",
                    }
                )
                continue
            object_class = str(item["object_class"]).lower()
            matched_policy = next(
                (
                    (name, policy)
                    for name, policy in ANCHOR_CLASS_POLICIES.items()
                    if name in object_class
                ),
                None,
            )
            kind = str(prior["kind"])
            minimum = float(prior["minimum"])
            maximum = float(prior["maximum"])
            if matched_policy is not None:
                policy_name, policy = matched_policy
                bounds = policy.get(kind)
                if (
                    bounds is None
                    or minimum < bounds[0]
                    or maximum > bounds[1]
                ):
                    rejected.append(
                        {
                            "assessment_id": item["assessment_id"],
                            "reason": "dimension_prior_conflicts_with_object_class_policy",
                            "matched_class_policy": policy_name,
                        }
                    )
                    continue
                class_policy = policy_name
                confidence_cap = float(item.get("confidence") or 0.0)
            else:
                class_policy = "generic_nonmetric_prior"
                confidence_cap = min(
                    float(item.get("confidence") or 0.0),
                    0.25,
                )
            accepted.append(
                {
                    "assessment_id": item["assessment_id"],
                    "image_id": item["image_id"],
                    "evidence_anchor_id": None,
                    "object_class": item["object_class"],
                    "decision": "candidate_prior",
                    "bbox_normalized": item["bbox_normalized"],
                    "dimension_prior": dict(prior),
                    "confidence": confidence_cap,
                    "verification": "bounded_image_and_interval_policy",
                    "interval_validation": {
                        "status": "passed",
                        "matched_class_policy": class_policy,
                        "image_width": image_width or None,
                        "image_height": image_height or None,
                        "bbox_width_px": round(pixel_width, 3)
                        if image_width
                        else None,
                        "bbox_height_px": round(pixel_height, 3)
                        if image_height
                        else None,
                        "touches_image_boundary": any(
                            value <= 0.001 or value >= 0.999
                            for value in bbox
                        ),
                        "metric_scale_eligible": False,
                    },
                    "usable_as_metric_measurement": False,
                }
            )
            continue
        anchor = existing.get(str(evidence_id))
        if anchor is None:
            rejected.append(
                {
                    "assessment_id": item["assessment_id"],
                    "reason": "evidence_anchor_not_found",
                }
            )
            continue
        if str(anchor.get("image_id")) != str(item.get("image_id")):
            rejected.append(
                {
                    "assessment_id": item["assessment_id"],
                    "reason": "anchor_image_binding_mismatch",
                }
            )
            continue
        if (
            anchor.get("source") == "user_measurement"
            and decision != "accepted"
        ):
            rejected.append(
                {
                    "assessment_id": item["assessment_id"],
                    "reason": "model_cannot_reject_user_measurement",
                }
            )
            continue
        accepted.append(
            {
                "assessment_id": item["assessment_id"],
                "image_id": item["image_id"],
                "evidence_anchor_id": evidence_id,
                "object_class": item["object_class"],
                "algorithmic_object_class": anchor.get("object_class"),
                "object_class_reclassified": bool(
                    anchor.get("object_class")
                    and anchor.get("object_class") != item["object_class"]
                ),
                "decision": decision,
                "dimension_prior": item.get("dimension_prior"),
                "confidence": item.get("confidence"),
                "verification": "bound_to_existing_detector_evidence",
                "usable_as_metric_measurement": (
                    anchor.get("source") == "user_measurement"
                ),
            }
        )
    return accepted, rejected


def _verify_line_hints(
    assessment: Mapping[str, Any],
    lines: Mapping[str, Any],
) -> Tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    candidates = {
        str(item.get("line_id")): item
        for item in lines.get("lines", [])
    }
    accepted = []
    rejected = []
    for hint in assessment.get("structural_line_hints", []):
        source_id = hint.get("source_line_id")
        candidate = candidates.get(str(source_id)) if source_id else None
        if candidate is None:
            eligible = [
                item
                for item in candidates.values()
                if item.get("image_id") == hint.get("image_id")
            ]
            ranked = sorted(
                (
                    (
                        _segment_distance(
                            hint["segment_normalized"],
                            _normalized_segment(item),
                        ),
                        item,
                    )
                    for item in eligible
                ),
                key=lambda value: value[0],
            )
            if ranked and ranked[0][0] <= 0.05:
                candidate = ranked[0][1]
                source_id = candidate.get("line_id")
        if candidate is None:
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "reason": "no_nearby_algorithmic_line",
                }
            )
            continue
        distance = _segment_distance(
            hint["segment_normalized"],
            _normalized_segment(candidate),
        )
        if distance > 0.08:
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "reason": "hint_too_far_from_bound_line",
                    "source_line_id": source_id,
                    "normalized_endpoint_error": round(distance, 8),
                }
            )
            continue
        candidate_role = str(candidate.get("role") or "unknown")
        hint_role = str(hint["role"])
        if (
            candidate_role
            not in {"unknown", "unclassified_directional", hint_role}
            and hint_role != "unknown"
        ):
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "reason": "line_role_conflicts_with_algorithmic_evidence",
                    "source_line_id": source_id,
                    "algorithmic_role": candidate_role,
                }
            )
            continue
        accepted.append(
            {
                "hint_id": hint["hint_id"],
                "image_id": hint["image_id"],
                "source_line_id": source_id,
                "role": hint_role,
                "side": hint["side"],
                "confidence": min(
                    float(hint.get("confidence") or 0.0),
                    float(candidate.get("confidence") or 0.0),
                ),
                "normalized_endpoint_error": round(distance, 8),
                "segment_normalized": copy.deepcopy(
                    hint["segment_normalized"]
                ),
                "reasons": list(hint.get("reasons") or []),
                "verification": (
                    "matched_passed_algorithmic_line"
                    if candidate.get("status") == "passed"
                    else "matched_partial_algorithmic_line"
                ),
                "usable_as_observed_boundary": candidate.get("status")
                == "passed",
            }
        )
    return accepted, rejected


def _verify_camera_assessments(
    assessment: Mapping[str, Any],
    camera: Mapping[str, Any],
) -> Tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    reliable_sources = {
        "calibration_profile",
        "exif_35mm_equivalent",
        "exif_focal_plane_resolution",
        "orthogonal_vp_fit",
    }
    by_view = {
        str(view["image_id"]): {
            str(item["camera_hypothesis_id"]): item
            for item in view.get("camera_hypotheses", [])
        }
        for view in camera.get("views", [])
    }
    accepted = []
    rejected = []
    seen_views = set()
    deterministic_by_view = {
        str(view["image_id"]): str(
            view.get("selected_camera_hypothesis_id") or ""
        )
        for view in camera.get("views", [])
    }
    for item in assessment.get("camera_assessments", []):
        image_id = str(item["image_id"])
        if image_id in seen_views:
            rejected.append(
                {
                    "image_id": image_id,
                    "reason": "duplicate_camera_assessment_for_view",
                }
            )
            continue
        seen_views.add(image_id)
        candidate_id = str(item["preferred_camera_hypothesis_id"])
        candidate = by_view.get(image_id, {}).get(candidate_id)
        if candidate is None:
            rejected.append(
                {
                    "image_id": image_id,
                    "camera_hypothesis_id": candidate_id,
                    "reason": "camera_hypothesis_not_found",
                }
            )
            continue
        deterministic_id = deterministic_by_view.get(image_id)
        deterministic = by_view.get(image_id, {}).get(deterministic_id or "")
        deterministic_source = (
            (deterministic or {}).get("intrinsics") or {}
        ).get("source")
        candidate_source = (
            candidate.get("intrinsics") or {}
        ).get("source")
        if (
            deterministic_id != candidate_id
            and deterministic_source in reliable_sources
            and candidate_source not in reliable_sources
        ):
            rejected.append(
                {
                    "image_id": image_id,
                    "camera_hypothesis_id": candidate_id,
                    "reason": "model_cannot_replace_reliable_camera_with_weak_candidate",
                }
            )
            continue
        accepted.append(
            {
                "image_id": image_id,
                "camera_hypothesis_id": candidate_id,
                "confidence": min(
                    float(item.get("confidence") or 0.0),
                    float(
                        (candidate.get("intrinsics") or {}).get(
                            "confidence"
                        )
                        or 0.0
                    ),
                ),
                "intrinsics_source": (
                    candidate.get("intrinsics") or {}
                ).get("source"),
                "verification": "existing_camera_hypothesis",
            }
        )
    accepted_view_ids = {
        str(item["image_id"])
        for item in accepted
    }
    for view in camera.get("views", []):
        image_id = str(view["image_id"])
        if image_id in accepted_view_ids:
            continue
        candidate_id = str(view.get("selected_camera_hypothesis_id") or "")
        candidate = by_view.get(image_id, {}).get(candidate_id)
        if candidate is None:
            continue
        accepted.append(
            {
                "image_id": image_id,
                "camera_hypothesis_id": candidate_id,
                "confidence": float(
                    (candidate.get("intrinsics") or {}).get("confidence")
                    or 0.0
                ),
                "intrinsics_source": (
                    candidate.get("intrinsics") or {}
                ).get("source"),
                "verification": "deterministic_default_camera_hypothesis",
            }
        )
    return accepted, rejected


def _verify_surface_assessments(
    assessment: Mapping[str, Any],
    semantic: Mapping[str, Any],
) -> Tuple[list[Dict[str, Any]], list[Dict[str, Any]]]:
    available = {
        (str(view.get("image_id")), str(item.get("surface_class"))): item
        for view in semantic.get("views", [])
        for item in view.get("surfaces", [])
        if item.get("status") in {"passed", "partial"}
        and int(item.get("pixel_count") or 0) > 0
    }
    accepted = []
    rejected = []
    for item in assessment.get("surface_role_assessments", []):
        key = (str(item["image_id"]), str(item["surface_role"]))
        if item["decision"] == "accepted" and key not in available:
            rejected.append(
                {
                    "image_id": item["image_id"],
                    "surface_role": item["surface_role"],
                    "reason": "surface_role_lacks_algorithmic_support",
                }
            )
            continue
        accepted.append(
            {
                **dict(item),
                "verification": (
                    "semantic_surface_supported"
                    if key in available
                    else "model_rejection_or_uncertainty_only"
                ),
                "usable_as_observed_surface": (
                    key in available and item["decision"] == "accepted"
                ),
            }
        )
    return accepted, rejected


def apply_assessment_to_scale(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    scale: Mapping[str, Any],
    verified_anchor_assessments: Sequence[Mapping[str, Any]],
) -> Tuple[Dict[str, Any], bool]:
    decisions = {
        str(item["evidence_anchor_id"]): item
        for item in verified_anchor_assessments
        if item.get("evidence_anchor_id")
    }
    kept = []
    rejected = list(scale.get("rejected_anchors") or [])
    changed_weak_anchor_set = False
    for anchor in scale.get("anchors", []):
        anchor_id = str(anchor.get("anchor_id"))
        decision = decisions.get(anchor_id)
        if decision is None or anchor.get("source") == "user_measurement":
            kept.append(copy.deepcopy(anchor))
            continue
        if decision["decision"] in {"rejected", "uncertain"}:
            rejected.append(
                {
                    **copy.deepcopy(anchor),
                    "status": "rejected",
                    "rejection_reasons": [
                        f"model_assessment_{decision['decision']}"
                    ],
                    "model_assessment_id": decision["assessment_id"],
                }
            )
            changed_weak_anchor_set = True
            continue
        updated = copy.deepcopy(anchor)
        updated["model_assessment"] = {
            "assessment_id": decision["assessment_id"],
            "decision": "accepted",
            "confidence": decision.get("confidence"),
            "dimension_prior": decision.get("dimension_prior"),
            "source": "vlm_prior",
        }
        updated["confidence"] = min(
            float(updated.get("confidence") or 0.0),
            float(decision.get("confidence") or 0.0),
        )
        if (
            decision.get("dimension_prior") is not None
            or decision.get("object_class_reclassified") is True
        ):
            changed_weak_anchor_set = True
        kept.append(updated)

    proposed = [
        {
            "anchor_id": item["assessment_id"],
            "image_id": item["image_id"],
            "object_class": item["object_class"],
            "source": "vlm_prior",
            "scale_level": "L5",
            "bbox_normalized": item["bbox_normalized"],
            "dimension_prior": item.get("dimension_prior"),
            "confidence": item.get("confidence"),
            "status": "candidate",
            "metric_scale_eligible": False,
        }
        for item in verified_anchor_assessments
        if item.get("decision") == "candidate_prior"
    ]
    levels = [
        str(item.get("scale_level"))
        for item in kept
        if item.get("status") == "applied"
    ]
    strongest = next(
        (
            level
            for level in ("L1", "L2", "L3", "L4", "L5")
            if level in levels
        ),
        "unavailable",
    )
    reports = copy.deepcopy(list(scale.get("calibration_reports") or []))
    if changed_weak_anchor_set:
        for report in reports:
            report["success"] = False
            report["invalidated_by_model_assessment"] = True
        legacy_dimensions_usable = False
    else:
        legacy_dimensions_usable = True
    status = (
        "passed"
        if strongest in {"L1", "L2"}
        else "partial"
        if kept or proposed
        else "unavailable"
    )
    confidence_values = [
        float(item.get("confidence") or 0.0)
        for item in kept
        if item.get("status") == "applied"
    ]
    warnings = list(scale.get("warnings") or [])
    if changed_weak_anchor_set:
        warnings.append("legacy_scale_invalidated_by_model_assessment")
    if proposed:
        warnings.append("vlm_anchor_priors_are_not_measurements")
    return (
        make_envelope(
            "scale_anchor_evidence.v1",
            request_id,
            images,
            status,
            max(confidence_values) if confidence_values else None,
            producer,
            {
                "strongest_scale_level": strongest,
                "metric_scale_eligible": strongest in {"L1", "L2"},
                "anchors": kept,
                "proposed_anchors": proposed,
                "rejected_anchors": rejected,
                "calibration_reports": reports,
                "source_scale_artifact_id": scale.get("artifact_id"),
            },
            warnings=warnings,
            failure_reasons=(
                ["scale_anchor_unavailable"]
                if status == "unavailable"
                else []
            ),
        ),
        legacy_dimensions_usable,
    )


def verify_model_spatial_assessment(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    inspection_manifest_id: str,
    assessment: Mapping[str, Any],
    camera: Mapping[str, Any],
    semantic: Mapping[str, Any],
    lines: Mapping[str, Any],
    scale: Mapping[str, Any],
    deterministic_route: Mapping[str, Any],
) -> Dict[str, Any]:
    anchors, rejected_anchors = _verify_anchor_assessments(
        assessment,
        scale,
        camera,
    )
    line_hints, rejected_lines = _verify_line_hints(assessment, lines)
    cameras, rejected_cameras = _verify_camera_assessments(
        assessment,
        camera,
    )
    surfaces, rejected_surfaces = _verify_surface_assessments(
        assessment,
        semantic,
    )
    rejected = [
        *rejected_anchors,
        *rejected_lines,
        *rejected_cameras,
        *rejected_surfaces,
    ]
    recommended_id = str(
        (assessment.get("recommended_pipeline") or {}).get("pipeline_id")
    )
    evaluations = {
        str(item.get("pipeline_id")): bool(item.get("eligible"))
        for item in deterministic_route.get("pipeline_evaluations", [])
    }
    selected_id = str(
        (deterministic_route.get("selected_pipeline") or {}).get(
            "pipeline_id"
        )
    )
    recommendation = {
        "recommended_pipeline": recommended_id,
        "deterministic_pipeline": selected_id,
        "eligible": evaluations.get(recommended_id, False),
        "applied": recommended_id == selected_id,
        "disposition": (
            "matched_deterministic_route"
            if recommended_id == selected_id
            else "advisory_only_higher_pipeline_ineligible"
            if not evaluations.get(recommended_id, False)
            else "advisory_only_deterministic_priority_preserved"
        ),
    }
    total = (
        len(assessment.get("anchor_assessments", []))
        + len(assessment.get("structural_line_hints", []))
        + len(assessment.get("camera_assessments", []))
        + len(assessment.get("surface_role_assessments", []))
    )
    accepted_count = (
        len(anchors)
        + len(line_hints)
        + len(surfaces)
        + sum(
            item.get("verification")
            != "deterministic_default_camera_hypothesis"
            for item in cameras
        )
    )
    confidence = (
        round(accepted_count / total, 6)
        if total
        else float(assessment.get("confidence") or 0.0)
    )
    status = (
        "passed"
        if not rejected and assessment.get("status") == "passed"
        else "partial"
    )
    return make_envelope(
        VERIFICATION_SCHEMA_VERSION,
        request_id,
        images,
        status,
        confidence,
        producer,
        {
            "inspection_manifest_id": inspection_manifest_id,
            "assessment_artifact_id": assessment["artifact_id"],
            "verified_anchor_assessments": anchors,
            "verified_surface_role_assessments": surfaces,
            "verified_structural_line_hints": line_hints,
            "accepted_camera_assessments": cameras,
            "rejected_suggestions": rejected,
            "pipeline_recommendation": recommendation,
            "model_missing_observations": list(
                assessment.get("missing_observations") or []
            ),
            "hard_gate_policy": {
                "model_overrides_allowed": False,
                "vlm_prior_is_metric_measurement": False,
                "unmatched_line_hints_are_geometry": False,
            },
        },
        warnings=[
            *(
                ["some_model_suggestions_rejected"]
                if rejected
                else []
            ),
            *(
                ["source_model_assessment_partial"]
                if assessment.get("status") != "passed"
                else []
            ),
        ],
    )


def validate_model_spatial_assessment(payload: Mapping[str, Any]) -> None:
    validate_common_envelope(payload, ASSESSMENT_SCHEMA_VERSION)
    if not isinstance(payload.get("inspection_manifest_id"), str):
        raise ContractError("assessment_inspection_manifest_id_missing")
    if not isinstance(payload.get("inspection_artifact_id"), str):
        raise ContractError("assessment_inspection_artifact_id_missing")
    if not isinstance(payload.get("evidence_bindings"), Mapping):
        raise ContractError("assessment_evidence_bindings_missing")
    if not isinstance(payload.get("anchor_assessments"), list):
        raise ContractError("assessment_anchor_assessments_missing")
    if not isinstance(payload.get("structural_line_hints"), list):
        raise ContractError("assessment_structural_line_hints_missing")


def validate_model_assessment_verification(
    payload: Mapping[str, Any],
) -> None:
    validate_common_envelope(payload, VERIFICATION_SCHEMA_VERSION)
    for name in (
        "inspection_manifest_id",
        "assessment_artifact_id",
        "verified_anchor_assessments",
        "verified_surface_role_assessments",
        "verified_structural_line_hints",
        "accepted_camera_assessments",
        "rejected_suggestions",
        "pipeline_recommendation",
        "model_missing_observations",
        "hard_gate_policy",
    ):
        if name not in payload:
            raise ContractError(f"assessment_verification_{name}_missing")


def selected_camera_hypotheses(
    camera: Mapping[str, Any],
    verification: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    preferred = {
        str(item["image_id"]): str(item["camera_hypothesis_id"])
        for item in verification.get("accepted_camera_assessments", [])
    }
    selected = {}
    for view in camera.get("views", []):
        image_id = str(view["image_id"])
        candidate_id = preferred.get(
            image_id,
            str(view.get("selected_camera_hypothesis_id")),
        )
        candidate = next(
            (
                item
                for item in view.get("camera_hypotheses", [])
                if item.get("camera_hypothesis_id") == candidate_id
            ),
            None,
        )
        if candidate is not None:
            selected[image_id] = candidate
    return selected


def publish_solved_bundle(
    inspection_root: Path,
    output_dir: Path,
    record_overrides: Mapping[str, Mapping[str, Any]],
    extension_overrides: Mapping[str, Mapping[str, Any]],
    status: str,
    warnings: Iterable[str],
    failure_reasons: Iterable[str],
    artifact_overrides_root: Optional[Path] = None,
) -> Dict[str, Any]:
    source_root = inspection_root.resolve()
    source_manifest = validate_bundle(source_root)
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_dir.name}.staging-",
            dir=str(output_dir.parent),
        )
    )
    try:
        shutil.copytree(source_root, staging, dirs_exist_ok=True)
        (staging / "spatial_acquisition_manifest.json").unlink()
        if artifact_overrides_root is not None:
            artifact_root = artifact_overrides_root / "artifacts"
            if artifact_root.is_dir():
                for path in sorted(artifact_root.rglob("*")):
                    if not path.is_file() or path.is_symlink():
                        continue
                    relative = path.relative_to(artifact_overrides_root)
                    destination = staging / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, destination)
        for key, payload in record_overrides.items():
            write_json(staging / RECORD_FILES[key], payload)
        for key, payload in extension_overrides.items():
            write_json(staging / EXTENSION_FILES[key], payload)

        records = {
            key: file_reference(staging / filename, staging)
            for key, filename in RECORD_FILES.items()
        }
        extension_keys = set(source_manifest.get("extensions", {}))
        extension_keys.update(extension_overrides)
        extensions = {
            key: file_reference(staging / EXTENSION_FILES[key], staging)
            for key in sorted(extension_keys)
        }
        excluded = {
            "spatial_acquisition_manifest.json",
            *RECORD_FILES.values(),
            *EXTENSION_FILES.values(),
        }
        files = [
            file_reference(path, staging)
            for path in sorted(staging.rglob("*"))
            if path.is_file()
            and path.relative_to(staging).as_posix() not in excluded
        ]
        manifest = {
            **source_manifest,
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "manifest_id": "",
            "created_at": utc_now(),
            "status": require_status(status),
            "records": records,
            "extensions": extensions,
            "files": files,
            "warnings": sorted(set(warnings)),
            "failure_reasons": sorted(set(failure_reasons)),
        }
        manifest["manifest_id"] = semantic_identity(manifest)
        write_json(staging / "spatial_acquisition_manifest.json", manifest)
        validate_bundle(staging)
        os.replace(staging, output_dir)
        staging = None
        return manifest
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
