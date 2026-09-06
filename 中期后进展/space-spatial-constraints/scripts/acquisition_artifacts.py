#!/usr/bin/env python3
"""Content-addressed artifact bundle helpers."""

from __future__ import annotations

import copy
import hashlib
import json
import mimetypes
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

from acquisition_contracts import (
    ENGINE_VERSION,
    ESTIMATE_CLASS,
    EXTENSION_FILES,
    EXTENSION_SCHEMAS,
    MANIFEST_SCHEMA_VERSION,
    RECORD_FILES,
    RECORD_SCHEMAS,
    ContractError,
    is_finite_number,
    require_relative_path,
    validate_parameter,
    validate_common_envelope,
)


IDENTITY_EXCLUDED_FIELDS = {"artifact_id", "manifest_id", "request_id", "created_at"}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        indent=2,
        sort_keys=True,
    )
    path.write_text(data + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ContractError(f"json_root_must_be_object:{path.name}")
    return value


def semantic_identity(value: Mapping[str, Any]) -> str:
    payload = {
        key: copy.deepcopy(item)
        for key, item in value.items()
        if key not in IDENTITY_EXCLUDED_FIELDS
    }
    return f"sha256:{sha256_bytes(canonical_json_bytes(payload))}"


def input_bindings(images: Iterable[Mapping[str, Any]]) -> list[Dict[str, str]]:
    return [
        {"image_id": str(image["image_id"]), "sha256": str(image["sha256"])}
        for image in images
    ]


def input_set_digest(images: Iterable[Mapping[str, Any]]) -> str:
    return sha256_bytes(canonical_json_bytes(input_bindings(images)))


def request_digest(request: Mapping[str, Any], model_lock: Mapping[str, Any]) -> str:
    portable_config = {
        key: value
        for key, value in request["engine_config"].items()
        if not key.endswith("_root")
        and key
        not in {
            "semantic_model_dir",
            "yolo_model",
            "yolo_world_model",
            "deeplsd_weights_dir",
            "cache_dir",
        }
    }
    hints = request.get("measurement_hints_file")
    calibration = request.get("camera_calibration_file")
    value = {
        "schema_version": request["schema_version"],
        "images": input_bindings(request["images"]),
        "space_type": request["space_type"],
        "requested_capabilities": request["requested_capabilities"],
        "engine_config": portable_config,
        "measurement_hints_sha256": (hints or {}).get("sha256") or None,
        "camera_calibration_sha256": (calibration or {}).get("sha256") or None,
        "model_lock": model_lock,
    }
    return sha256_bytes(canonical_json_bytes(value))


def make_envelope(
    schema_version: str,
    request_id: str,
    images: Iterable[Mapping[str, Any]],
    status: str,
    confidence: Optional[float],
    producer: Mapping[str, Any],
    body: Mapping[str, Any],
    warnings: Optional[Iterable[str]] = None,
    failure_reasons: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema_version": schema_version,
        "artifact_id": "",
        "request_id": request_id,
        "input_images": input_bindings(images),
        "input_set_digest": input_set_digest(images),
        "status": status,
        "confidence": confidence,
        "producer": dict(producer),
        **dict(body),
        "warnings": sorted(set(warnings or [])),
        "failure_reasons": sorted(set(failure_reasons or [])),
    }
    payload["artifact_id"] = semantic_identity(payload)
    validate_common_envelope(payload, expected_schema=schema_version)
    return payload


def file_reference(path: Path, bundle_root: Path) -> Dict[str, Any]:
    resolved_root = bundle_root.resolve()
    resolved = path.resolve()
    if resolved_root != resolved and resolved_root not in resolved.parents:
        raise ContractError(f"artifact_outside_bundle:{path}")
    relative = resolved.relative_to(resolved_root).as_posix()
    require_relative_path(relative)
    if path.is_symlink():
        raise ContractError(f"artifact_symlink_forbidden:{relative}")
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return {
        "path": relative,
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
        "media_type": media_type,
    }


def unavailable_envelope(
    record_key: str,
    request_id: str,
    images: Iterable[Mapping[str, Any]],
    producer: Mapping[str, Any],
    reason: str,
    body: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    return make_envelope(
        RECORD_SCHEMAS[record_key],
        request_id,
        images,
        "unavailable",
        None,
        producer,
        body or {},
        failure_reasons=[reason],
    )


class BundleBuilder:
    """Build a complete bundle in staging and publish it atomically."""

    def __init__(
        self,
        output_dir: Path,
        request: Mapping[str, Any],
        producer: Mapping[str, Any],
        engine_lock: Mapping[str, Any],
    ) -> None:
        self.output_dir = output_dir
        self.request = request
        self.producer = dict(producer)
        self.engine_lock = dict(engine_lock)
        self.staging: Optional[Path] = None
        self.records: Dict[str, Dict[str, Any]] = {}
        self.extensions: Dict[str, Dict[str, Any]] = {}

    def __enter__(self) -> "BundleBuilder":
        if self.output_dir.exists():
            raise FileExistsError(f"output_dir_already_exists:{self.output_dir}")
        self.output_dir.parent.mkdir(parents=True, exist_ok=True)
        self.staging = Path(
            tempfile.mkdtemp(
                prefix=f".{self.output_dir.name}.staging-",
                dir=str(self.output_dir.parent),
            )
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        if exc_type is not None and self.staging is not None:
            shutil.rmtree(self.staging, ignore_errors=True)

    @property
    def root(self) -> Path:
        if self.staging is None:
            raise RuntimeError("bundle_builder_not_entered")
        return self.staging

    def add_record(self, record_key: str, payload: Mapping[str, Any]) -> None:
        if record_key not in RECORD_FILES:
            raise ContractError(f"unknown_record_key:{record_key}")
        if record_key in self.records:
            raise ContractError(f"duplicate_record_key:{record_key}")
        validate_common_envelope(payload, RECORD_SCHEMAS[record_key])
        path = self.root / RECORD_FILES[record_key]
        write_json(path, payload)
        self.records[record_key] = file_reference(path, self.root)

    def add_unavailable_records(self) -> None:
        for key in RECORD_FILES:
            if key in self.records:
                continue
            self.add_record(
                key,
                unavailable_envelope(
                    key,
                    self.request["request_id"],
                    self.request["images"],
                    self.producer,
                    "capability_not_produced",
                ),
            )

    def add_extension(
        self,
        extension_key: str,
        payload: Mapping[str, Any],
    ) -> None:
        if extension_key not in EXTENSION_FILES:
            raise ContractError(f"unknown_extension_key:{extension_key}")
        if extension_key in self.extensions:
            raise ContractError(f"duplicate_extension_key:{extension_key}")
        validate_common_envelope(
            payload,
            EXTENSION_SCHEMAS[extension_key],
        )
        path = self.root / EXTENSION_FILES[extension_key]
        write_json(path, payload)
        self.extensions[extension_key] = file_reference(path, self.root)

    def publish(
        self,
        status: str,
        warnings: Iterable[str],
        failure_reasons: Iterable[str],
    ) -> Dict[str, Any]:
        self.add_unavailable_records()
        files = []
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.root).as_posix()
            if relative == "spatial_acquisition_manifest.json":
                continue
            if relative in RECORD_FILES.values() or relative in EXTENSION_FILES.values():
                continue
            files.append(file_reference(path, self.root))

        manifest: Dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "manifest_id": "",
            "request_id": self.request["request_id"],
            "created_at": utc_now(),
            "status": status,
            "estimate_class": ESTIMATE_CLASS,
            "input_images": input_bindings(self.request["images"]),
            "input_set_digest": input_set_digest(self.request["images"]),
            "request_digest": request_digest(self.request, self.engine_lock),
            "engine_lock": self.engine_lock,
            "records": self.records,
            "extensions": self.extensions,
            "files": files,
            "warnings": sorted(set(warnings)),
            "failure_reasons": sorted(set(failure_reasons)),
        }
        manifest["manifest_id"] = semantic_identity(manifest)
        write_json(self.root / "spatial_acquisition_manifest.json", manifest)
        validate_bundle(self.root)
        os.replace(self.root, self.output_dir)
        self.staging = None
        return manifest


def validate_bundle(bundle_root: Path) -> Dict[str, Any]:
    root = bundle_root.resolve()
    manifest_path = root / "spatial_acquisition_manifest.json"
    if not manifest_path.is_file():
        raise ContractError("spatial_acquisition_manifest_missing")
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ContractError("unsupported_manifest_schema")
    if semantic_identity(manifest) != manifest.get("manifest_id"):
        raise ContractError("manifest_id_mismatch")

    expected_records = set(RECORD_FILES)
    records = manifest.get("records")
    if not isinstance(records, Mapping) or set(records) != expected_records:
        raise ContractError("manifest_record_set_invalid")
    seen_paths = set()
    for key, reference in records.items():
        _validate_file_reference(root, reference, seen_paths)
        payload = read_json(root / reference["path"])
        validate_common_envelope(payload, RECORD_SCHEMAS[key])
        if payload.get("request_id") != manifest.get("request_id"):
            raise ContractError(f"record_request_id_mismatch:{key}")
        if semantic_identity(payload) != payload.get("artifact_id"):
            raise ContractError(f"record_artifact_id_mismatch:{key}")
        if payload.get("input_images") != manifest.get("input_images"):
            raise ContractError(f"record_input_binding_mismatch:{key}")
        _validate_domain_record(key, payload)

    extensions = manifest.get("extensions", {})
    if not isinstance(extensions, Mapping):
        raise ContractError("manifest_extensions_must_be_object")
    if not set(extensions).issubset(EXTENSION_FILES):
        raise ContractError("manifest_extension_set_invalid")
    for key, reference in extensions.items():
        _validate_file_reference(root, reference, seen_paths)
        payload = read_json(root / reference["path"])
        validate_common_envelope(payload, EXTENSION_SCHEMAS[key])
        if payload.get("request_id") != manifest.get("request_id"):
            raise ContractError(f"extension_request_id_mismatch:{key}")
        if semantic_identity(payload) != payload.get("artifact_id"):
            raise ContractError(f"extension_artifact_id_mismatch:{key}")
        if payload.get("input_images") != manifest.get("input_images"):
            raise ContractError(f"extension_input_binding_mismatch:{key}")
        if key == "spatial_layout_hypotheses_v2":
            from layout_contracts import validate_layout_hypotheses

            validate_layout_hypotheses(payload)
        elif key == "cross_section_evidence_v2":
            from layout_contracts import validate_cross_sections

            validate_cross_sections(payload)
        elif key == "observability_report_v1":
            from pipeline_router import validate_observability_report

            validate_observability_report(payload)
        elif key == "pipeline_route_v1":
            from pipeline_router import validate_pipeline_route

            validate_pipeline_route(payload)
        elif key == "model_spatial_inspection_v1":
            from model_spatial_assessment import (
                validate_model_spatial_inspection,
            )

            validate_model_spatial_inspection(payload)
        elif key == "model_spatial_assessment_v1":
            from model_spatial_assessment import (
                validate_model_spatial_assessment,
            )

            validate_model_spatial_assessment(payload)
        elif key == "model_assessment_verification_v1":
            from model_spatial_assessment import (
                validate_model_assessment_verification,
            )

            validate_model_assessment_verification(payload)
        elif key == "semantic_feedback_recomputation_v1":
            from semantic_feedback_solver import (
                validate_semantic_feedback_recomputation,
            )

            validate_semantic_feedback_recomputation(payload)

    files = manifest.get("files")
    if not isinstance(files, list):
        raise ContractError("manifest_files_must_be_array")
    for reference in files:
        _validate_file_reference(root, reference, seen_paths)
    return manifest


def _validate_file_reference(
    root: Path,
    reference: Mapping[str, Any],
    seen_paths: set,
) -> None:
    relative = require_relative_path(reference.get("path"))
    if relative in seen_paths:
        raise ContractError(f"duplicate_manifest_path:{relative}")
    seen_paths.add(relative)
    path = root / relative
    if path.is_symlink():
        raise ContractError(f"artifact_symlink_forbidden:{relative}")
    if not path.is_file():
        raise ContractError(f"artifact_missing:{relative}")
    if path.stat().st_size != reference.get("bytes"):
        raise ContractError(f"artifact_byte_length_mismatch:{relative}")
    if sha256_file(path) != reference.get("sha256"):
        raise ContractError(f"artifact_sha256_mismatch:{relative}")


def _validate_domain_record(key: str, payload: Mapping[str, Any]) -> None:
    if key == "camera":
        for view in payload.get("views", []):
            width = view.get("camera_hypotheses", [{}])[0].get("image_width")
            height = view.get("camera_hypotheses", [{}])[0].get("image_height")
            if (
                not isinstance(width, int)
                or not isinstance(height, int)
                or width <= 0
                or height <= 0
            ):
                raise ContractError("camera_image_dimensions_invalid")
            for hypothesis in view.get("camera_hypotheses", []):
                intrinsics = hypothesis.get("intrinsics") or {}
                if not all(
                    is_finite_number(intrinsics.get(name))
                    for name in ("fx", "fy", "cx", "cy")
                ):
                    raise ContractError("camera_intrinsics_not_finite")
                if (
                    intrinsics.get("source") == "assumed_fov"
                    and hypothesis.get("status") == "passed"
                ):
                    raise ContractError("assumed_fov_cannot_be_passed")
    elif key == "depth":
        for view in payload.get("views", []):
            if view.get("depth_kind") == "relative" and view.get("unit") == "meter":
                raise ContractError("relative_depth_cannot_use_meter")
    elif key == "lines":
        for line in payload.get("lines", []):
            width = line.get("image_width")
            height = line.get("image_height")
            endpoints = line.get("endpoints_px")
            if not isinstance(endpoints, list) or len(endpoints) != 2:
                raise ContractError("line_endpoints_invalid")
            for point in endpoints:
                if (
                    not isinstance(point, list)
                    or len(point) != 2
                    or not all(is_finite_number(item) for item in point)
                    or not 0.0 <= float(point[0]) <= float(width)
                    or not 0.0 <= float(point[1]) <= float(height)
                ):
                    raise ContractError("line_endpoint_out_of_bounds")
            if (
                line.get("source") in {"rgb_lsd", "rgb_deeplsd"}
                and line.get("status") == "passed"
                and not line.get("supporting_semantic_classes")
                and not line.get("direction_cluster_id")
                and not line.get("supporting_plane_ids")
            ):
                raise ContractError("rgb_line_missing_structural_support")
    elif key == "vanishing_frame":
        for frame in payload.get("frames", []):
            if (
                len(frame.get("vanishing_points", [])) < 2
                and frame.get("manhattan_consistent")
            ):
                raise ContractError("single_vp_cannot_be_manhattan_frame")
    elif key == "seeds":
        seeds = payload.get("seeds", [])
        if len(seeds) > 3:
            raise ContractError("too_many_reconstruction_seeds")
        ranks = [seed.get("rank") for seed in seeds]
        if ranks != list(range(1, len(seeds) + 1)):
            raise ContractError("seed_ranks_invalid")
        digests = [seed.get("parameter_digest") for seed in seeds]
        if len(set(digests)) != len(digests):
            raise ContractError("duplicate_seed_parameter_digest")
        for seed in seeds:
            for name, parameter in (seed.get("parameters") or {}).items():
                validate_parameter(name, parameter)
        if (
            payload.get("model_class") == "DimensionedModel"
            and payload.get("status") != "passed"
        ):
            raise ContractError("dimensioned_model_requires_passed_seed_evidence")
        if (
            payload.get("model_class") == "DimensionedModel"
            and payload.get("selected_pipeline") not in {"P2", "P4"}
        ):
            raise ContractError(
                "dimensioned_model_requires_metric_pipeline"
            )
        if payload.get("model_class") == "DimensionedModel":
            for seed in seeds:
                parameters = seed.get("parameters") or {}
                for name in ("width", "height", "depth"):
                    parameter = parameters.get(name) or {}
                    if (
                        parameter.get("source") == "bounded_default"
                        or not parameter.get("source_evidence_ids")
                        or float(parameter.get("confidence") or 0.0) <= 0.0
                    ):
                        raise ContractError(
                            "dimensioned_model_requires_complete_metric_dimensions"
                        )
