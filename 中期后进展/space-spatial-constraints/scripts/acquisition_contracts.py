#!/usr/bin/env python3
"""Strict contracts and shared policy for spatial acquisition v1."""

from __future__ import annotations

import math
import re
import uuid
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


REQUEST_SCHEMA_VERSION = "spatial_acquisition_request.v1"
MANIFEST_SCHEMA_VERSION = "spatial_acquisition_manifest.v1"
ENGINE_VERSION = "1.3.0"
ESTIMATE_CLASS = "view-conditioned estimate"
STATUSES = ("passed", "partial", "unavailable")

CAPABILITIES = (
    "camera",
    "semantic_surfaces",
    "depth",
    "structural_lines",
    "vanishing_frame",
    "planes",
    "scale_anchors",
    "topology",
    "reconstruction_seeds",
)

RECORD_FILES = {
    "capture": "capture_manifest.json",
    "camera": "camera_evidence.json",
    "semantic_surfaces": "semantic_surfaces.json",
    "depth": "depth_evidence.json",
    "lines": "line_junction_evidence.json",
    "vanishing_frame": "vanishing_frame.json",
    "planes": "plane_evidence.json",
    "scale_anchors": "scale_anchor_evidence.json",
    "topology": "spatial_topology.json",
    "seeds": "reconstruction_seeds.json",
    "quality": "quality_report.json",
}

RECORD_SCHEMAS = {
    "capture": "capture_manifest.v1",
    "camera": "camera_evidence.v1",
    "semantic_surfaces": "semantic_surfaces.v1",
    "depth": "depth_evidence.v1",
    "lines": "line_junction_evidence.v1",
    "vanishing_frame": "vanishing_frame.v1",
    "planes": "plane_evidence.v1",
    "scale_anchors": "scale_anchor_evidence.v1",
    "topology": "spatial_topology.v1",
    "seeds": "reconstruction_seed.v1",
    "quality": "spatial_acquisition_quality_report.v1",
}

EXTENSION_FILES = {
    "spatial_layout_hypotheses_v2": "spatial_layout_hypotheses.v2.json",
    "cross_section_evidence_v2": "cross_section_evidence.v2.json",
    "observability_report_v1": "observability_report.v1.json",
    "pipeline_route_v1": "pipeline_route.v1.json",
    "model_spatial_inspection_v1": "model_spatial_inspection.v1.json",
    "model_spatial_assessment_v1": "model_spatial_assessment.v1.json",
    "model_assessment_verification_v1": (
        "model_assessment_verification.v1.json"
    ),
    "semantic_feedback_recomputation_v1": (
        "semantic_feedback_recomputation.v1.json"
    ),
}

EXTENSION_SCHEMAS = {
    "spatial_layout_hypotheses_v2": "spatial_layout_hypotheses.v2",
    "cross_section_evidence_v2": "cross_section_evidence.v2",
    "observability_report_v1": "observability_report.v1",
    "pipeline_route_v1": "spatial_pipeline_route.v1",
    "model_spatial_inspection_v1": "model_spatial_inspection.v1",
    "model_spatial_assessment_v1": "model_spatial_assessment.v1",
    "model_assessment_verification_v1": (
        "model_assessment_verification.v1"
    ),
    "semantic_feedback_recomputation_v1": (
        "semantic_feedback_recomputation.v1"
    ),
}

DEFAULT_ENGINE_CONFIG: Dict[str, Any] = {
    "assumed_fov_degrees": 65.0,
    "feature_long_side": 1600,
    "sift_max_features": 8000,
    "feature_ratio_test": 0.75,
    "minimum_pair_inliers": 40,
    "minimum_pair_inlier_ratio": 0.30,
    "ransac_diagonal_ratio": 0.0015,
    "minimum_cheirality_ratio": 0.70,
    "minimum_parallax_degrees": 1.0,
    "vp_max_diagonal_error_ratio": 0.01,
    "maximum_seeds": 3,
    "run_legacy_extraction": True,
    "line_detector_mode": "auto",
    "structure_refinement_loop": True,
    "enable_v2_layout": True,
    "camera_fov_candidates": [45.0, 55.0, 65.0, 75.0, 85.0],
    "maximum_layout_hypotheses": 3,
}

PATH_CONFIG_KEYS = {
    "depth_anything_root",
    "semantic_model_dir",
    "yolo_model",
    "yolo_world_model",
    "clip_root",
    "deeplsd_root",
    "deeplsd_weights_dir",
    "cache_dir",
}

RHINO_PARAMETER_BOUNDS = {
    "width": (4.0, 30.0),
    "height": (2.4, 12.0),
    "depth": (18.0, 100.0),
    "near_y": (0.2, 2.0),
    "beam_drop": (0.1, 2.0),
    "beam_depth": (0.1, 2.0),
    "beam_count": (1.0, 12.0),
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when a request or published artifact violates the v1 contract."""


def is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def require_sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ContractError(f"{name}_must_be_lowercase_sha256")
    return value


def require_status(value: Any, name: str = "status") -> str:
    if value not in STATUSES:
        raise ContractError(f"{name}_must_be_passed_partial_or_unavailable")
    return str(value)


def require_confidence(
    value: Any,
    name: str = "confidence",
) -> Optional[float]:
    if value is None:
        return None
    if not is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
        raise ContractError(f"{name}_must_be_null_or_between_0_and_1")
    return float(value)


def require_relative_path(value: Any, name: str = "path") -> str:
    if not isinstance(value, str) or not value:
        raise ContractError(f"{name}_must_be_non_empty_string")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or "\\" in value:
        raise ContractError(f"{name}_must_be_safe_relative_posix_path")
    return value


def _unknown_keys(
    value: Mapping[str, Any],
    allowed: Iterable[str],
    name: str,
) -> None:
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ContractError(f"{name}_has_unknown_fields:{','.join(unknown)}")


def _normalize_file_input(
    value: Any,
    name: str,
) -> Optional[Dict[str, str]]:
    if value is None:
        return None
    if isinstance(value, str):
        path = Path(value)
        if not path.is_absolute():
            raise ContractError(f"{name}_path_must_be_absolute")
        return {"path": str(path), "sha256": ""}
    if not isinstance(value, Mapping):
        raise ContractError(f"{name}_must_be_path_object_or_null")
    _unknown_keys(value, {"path", "sha256"}, name)
    path_value = value.get("path")
    if not isinstance(path_value, str) or not Path(path_value).is_absolute():
        raise ContractError(f"{name}_path_must_be_absolute")
    sha = value.get("sha256", "")
    if sha:
        require_sha256(sha, f"{name}.sha256")
    return {"path": path_value, "sha256": str(sha)}


def validate_request(raw: Any) -> Dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ContractError("request_must_be_object")
    _unknown_keys(
        raw,
        {
            "schema_version",
            "request_id",
            "images",
            "space_type",
            "measurement_hints_file",
            "camera_calibration_file",
            "requested_capabilities",
            "engine_config",
        },
        "request",
    )
    if raw.get("schema_version") != REQUEST_SCHEMA_VERSION:
        raise ContractError("unsupported_request_schema_version")
    request_id = raw.get("request_id")
    if not isinstance(request_id, str):
        raise ContractError("request_id_must_be_uuid")
    try:
        uuid.UUID(request_id)
    except ValueError as exc:
        raise ContractError("request_id_must_be_uuid") from exc

    images = raw.get("images")
    if not isinstance(images, list) or not 1 <= len(images) <= 5:
        raise ContractError("images_count_must_be_between_1_and_5")
    normalized_images: List[Dict[str, str]] = []
    seen_ids = set()
    for index, item in enumerate(images, 1):
        if not isinstance(item, Mapping):
            raise ContractError(f"images[{index - 1}]_must_be_object")
        _unknown_keys(
            item,
            {"image_id", "path", "sha256"},
            f"images[{index - 1}]",
        )
        image_id = str(item.get("image_id") or f"view-{index:02d}")
        if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", image_id):
            raise ContractError(f"images[{index - 1}].image_id_invalid")
        if image_id in seen_ids:
            raise ContractError("duplicate_image_id")
        seen_ids.add(image_id)
        path_value = item.get("path")
        if not isinstance(path_value, str) or not Path(path_value).is_absolute():
            raise ContractError(f"images[{index - 1}].path_must_be_absolute")
        normalized_images.append(
            {
                "image_id": image_id,
                "path": path_value,
                "sha256": require_sha256(
                    item.get("sha256"),
                    f"images[{index - 1}].sha256",
                ),
            }
        )

    requested = raw.get("requested_capabilities", list(CAPABILITIES))
    if not isinstance(requested, list) or not requested:
        raise ContractError("requested_capabilities_must_be_non_empty_array")
    requested_values = [str(item) for item in requested]
    unknown_capabilities = sorted(set(requested_values) - set(CAPABILITIES))
    if unknown_capabilities:
        raise ContractError(
            f"unsupported_capabilities:{','.join(unknown_capabilities)}"
        )
    if len(set(requested_values)) != len(requested_values):
        raise ContractError("duplicate_requested_capability")

    supplied_config = raw.get("engine_config") or {}
    if not isinstance(supplied_config, Mapping):
        raise ContractError("engine_config_must_be_object")
    _unknown_keys(
        supplied_config,
        set(DEFAULT_ENGINE_CONFIG) | PATH_CONFIG_KEYS,
        "engine_config",
    )
    config = {**DEFAULT_ENGINE_CONFIG, **dict(supplied_config)}
    _validate_engine_config(config)

    space_type = raw.get("space_type", "unknown_indoor_space")
    if not isinstance(space_type, str) or not space_type.strip():
        raise ContractError("space_type_must_be_non_empty_string")

    return {
        "schema_version": REQUEST_SCHEMA_VERSION,
        "request_id": request_id,
        "images": normalized_images,
        "space_type": space_type.strip(),
        "measurement_hints_file": _normalize_file_input(
            raw.get("measurement_hints_file"),
            "measurement_hints_file",
        ),
        "camera_calibration_file": _normalize_file_input(
            raw.get("camera_calibration_file"),
            "camera_calibration_file",
        ),
        "requested_capabilities": requested_values,
        "engine_config": config,
    }


def _validate_engine_config(config: Mapping[str, Any]) -> None:
    numeric_ranges = {
        "assumed_fov_degrees": (20.0, 140.0),
        "feature_long_side": (320, 4096),
        "sift_max_features": (500, 20000),
        "feature_ratio_test": (0.4, 0.95),
        "minimum_pair_inliers": (8, 10000),
        "minimum_pair_inlier_ratio": (0.05, 1.0),
        "ransac_diagonal_ratio": (0.0001, 0.02),
        "minimum_cheirality_ratio": (0.1, 1.0),
        "minimum_parallax_degrees": (0.05, 30.0),
        "vp_max_diagonal_error_ratio": (0.0001, 0.1),
        "maximum_seeds": (1, 3),
    }
    for key, (minimum, maximum) in numeric_ranges.items():
        value = config.get(key)
        if not is_finite_number(value) or not minimum <= float(value) <= maximum:
            raise ContractError(f"engine_config.{key}_out_of_range")
    for key in (
        "run_legacy_extraction",
        "structure_refinement_loop",
        "enable_v2_layout",
    ):
        if not isinstance(config.get(key), bool):
            raise ContractError(f"engine_config.{key}_must_be_boolean")
    fov_candidates = config.get("camera_fov_candidates")
    if (
        not isinstance(fov_candidates, list)
        or not 1 <= len(fov_candidates) <= 8
        or len(set(fov_candidates)) != len(fov_candidates)
        or not all(
            is_finite_number(value) and 20.0 <= float(value) <= 140.0
            for value in fov_candidates
        )
    ):
        raise ContractError("engine_config.camera_fov_candidates_invalid")
    maximum_layouts = config.get("maximum_layout_hypotheses")
    if (
        not isinstance(maximum_layouts, int)
        or isinstance(maximum_layouts, bool)
        or not 1 <= maximum_layouts <= 3
    ):
        raise ContractError(
            "engine_config.maximum_layout_hypotheses_out_of_range"
        )
    if config.get("line_detector_mode") not in {
        "auto",
        "semantic",
        "lsd",
        "deeplsd",
    }:
        raise ContractError("engine_config.line_detector_mode_invalid")
    for key in PATH_CONFIG_KEYS:
        value = config.get(key)
        if value is not None and not isinstance(value, str):
            raise ContractError(f"engine_config.{key}_must_be_string")


def validate_common_envelope(
    payload: Mapping[str, Any],
    expected_schema: Optional[str] = None,
) -> None:
    if not isinstance(payload, Mapping):
        raise ContractError("artifact_must_be_object")
    schema = payload.get("schema_version")
    if not isinstance(schema, str) or (
        expected_schema is not None and schema != expected_schema
    ):
        raise ContractError("artifact_schema_version_invalid")
    artifact_id = payload.get("artifact_id")
    if not isinstance(artifact_id, str) or not artifact_id.startswith("sha256:"):
        raise ContractError("artifact_id_invalid")
    require_sha256(artifact_id[7:], "artifact_id")
    if not isinstance(payload.get("request_id"), str):
        raise ContractError("artifact_request_id_missing")
    status = require_status(payload.get("status"))
    require_confidence(payload.get("confidence"))
    warnings = payload.get("warnings")
    failures = payload.get("failure_reasons")
    if not isinstance(warnings, list) or not all(
        isinstance(item, str) for item in warnings
    ):
        raise ContractError("artifact_warnings_must_be_string_array")
    if not isinstance(failures, list) or not all(
        isinstance(item, str) for item in failures
    ):
        raise ContractError("artifact_failure_reasons_must_be_string_array")
    if status == "passed" and failures:
        raise ContractError("passed_artifact_cannot_have_failure_reasons")
    if status == "unavailable" and not failures:
        raise ContractError("unavailable_artifact_requires_failure_reason")
    producer = payload.get("producer")
    if (
        not isinstance(producer, Mapping)
        or not producer.get("engine")
        or not producer.get("engine_version")
    ):
        raise ContractError("artifact_producer_invalid")
    bindings = payload.get("input_images")
    if not isinstance(bindings, list) or not bindings:
        raise ContractError("artifact_input_images_missing")
    for index, binding in enumerate(bindings):
        if not isinstance(binding, Mapping) or not isinstance(
            binding.get("image_id"),
            str,
        ):
            raise ContractError(f"artifact_input_images[{index}]_invalid")
        require_sha256(
            binding.get("sha256"),
            f"artifact_input_images[{index}].sha256",
        )


def validate_parameter(name: str, value: Mapping[str, Any]) -> None:
    required = {"value", "unit", "minimum", "maximum", "confidence"}
    if not required.issubset(value):
        raise ContractError(f"seed_parameter_{name}_missing_fields")
    number = value.get("value")
    minimum = value.get("minimum")
    maximum = value.get("maximum")
    if not all(is_finite_number(item) for item in (number, minimum, maximum)):
        raise ContractError(f"seed_parameter_{name}_must_be_finite")
    if float(minimum) > float(number) or float(number) > float(maximum):
        raise ContractError(f"seed_parameter_{name}_outside_interval")
    require_confidence(
        value.get("confidence"),
        f"seed_parameter_{name}.confidence",
    )
    if name in RHINO_PARAMETER_BOUNDS:
        hard_minimum, hard_maximum = RHINO_PARAMETER_BOUNDS[name]
        if float(minimum) < hard_minimum or float(maximum) > hard_maximum:
            raise ContractError(f"seed_parameter_{name}_outside_rhino_policy")
    if not value.get("source") and not value.get("source_evidence_ids"):
        raise ContractError(f"seed_parameter_{name}_source_missing")


def aggregate_status(statuses: Sequence[str]) -> str:
    values = [require_status(value) for value in statuses]
    if not values or "unavailable" in values:
        return "unavailable"
    if "partial" in values:
        return "partial"
    return "passed"
