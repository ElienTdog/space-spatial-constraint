#!/usr/bin/env python3
"""Stable spatial-acquire CLI producing an immutable v1 evidence bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from acquisition_artifacts import (
    BundleBuilder,
    canonical_json_bytes,
    read_json,
    semantic_identity,
    sha256_file,
    unavailable_envelope,
    validate_bundle,
)
from acquisition_contracts import (
    CAPABILITIES,
    ENGINE_VERSION,
    PATH_CONFIG_KEYS,
    ContractError,
    validate_request,
)
from acquisition_evidence import (
    build_depth_evidence,
    build_scale_anchor_evidence,
    build_semantic_evidence,
    describe_legacy_view,
)
from acquisition_quality import build_quality_report
from camera_geometry import build_camera_evidence, load_calibration_profile
from capture_evidence import capture_images
from cross_section_builder import (
    bind_cross_section_ids,
    build_cross_section_evidence,
)
from depth_anything_runner import DEFAULT_DEPTH_ANYTHING_ROOT
from extract_spatial_constraints_auto import run_auto_pipeline
from line_junction_evidence import build_line_and_vp_evidence
from layout_hypothesis_search import build_layout_hypotheses
from multiview_geometry import analyze_multiview
from model_spatial_assessment import (
    apply_assessment_to_scale,
    build_model_spatial_inspection,
    normalize_model_spatial_assessment,
    publish_solved_bundle,
    selected_camera_hypotheses,
    verify_model_spatial_assessment,
)
from pipeline_router import (
    build_observability_report,
    build_pipeline_route,
)
from plane_topology import build_plane_and_topology_evidence
from reconstruction_seeds import build_reconstruction_seed_evidence
from semantic_feedback_solver import recompute_semantic_feedback
from semantic_layout_runner import DEFAULT_MODEL_DIR as DEFAULT_SEMANTIC_MODEL_DIR
from yolo_anchor_detector import (
    DEFAULT_CLIP_ROOT,
    DEFAULT_MODEL_PATH,
    DEFAULT_YOLO_WORLD_MODEL_PATH,
)


def _git_value(arguments: Sequence[str]) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=str(Path(__file__).resolve().parent),
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _source_tree_digest() -> str:
    root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.glob("*.py")):
        if path.name.startswith("test_"):
            continue
        digest.update(path.name.encode("utf-8"))
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def _model_entry(path: Path, name: str) -> Dict[str, Any]:
    if path.is_file():
        return {
            "model_id": name,
            "status": "available",
            "sha256": sha256_file(path),
        }
    if path.is_dir() and (path / "model_manifest.json").is_file():
        return {
            "model_id": name,
            "status": "available",
            "manifest_sha256": sha256_file(path / "model_manifest.json"),
        }
    return {"model_id": name, "status": "unavailable"}


def resolve_runtime_paths(config: Mapping[str, Any]) -> Dict[str, Path]:
    return {
        "depth_anything_root": Path(
            config.get("depth_anything_root")
            or os.environ.get("SPATIAL_DEPTH_ANYTHING_ROOT")
            or DEFAULT_DEPTH_ANYTHING_ROOT
        ),
        "semantic_model_dir": Path(
            config.get("semantic_model_dir")
            or os.environ.get("SPATIAL_SEMANTIC_MODEL_DIR")
            or DEFAULT_SEMANTIC_MODEL_DIR
        ),
        "yolo_model": Path(
            config.get("yolo_model")
            or os.environ.get("SPATIAL_YOLO_MODEL")
            or DEFAULT_MODEL_PATH
        ),
        "yolo_world_model": Path(
            config.get("yolo_world_model")
            or os.environ.get("SPATIAL_YOLO_WORLD_MODEL")
            or DEFAULT_YOLO_WORLD_MODEL_PATH
        ),
        "clip_root": Path(
            config.get("clip_root")
            or os.environ.get("SPATIAL_CLIP_ROOT")
            or DEFAULT_CLIP_ROOT
        ),
        "deeplsd_root": Path(
            config.get("deeplsd_root")
            or os.environ.get("SPATIAL_DEEPLSD_ROOT")
            or Path(__file__).resolve().parents[2] / "DeepLSD"
        ),
        "deeplsd_weights_dir": Path(
            config.get("deeplsd_weights_dir")
            or os.environ.get("SPATIAL_DEEPLSD_WEIGHTS")
            or Path(__file__).resolve().parents[2] / "models" / "deeplsd-selection"
        ),
    }


def engine_metadata(
    config: Mapping[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Path]]:
    paths = resolve_runtime_paths(config)
    commit = _git_value(["rev-parse", "HEAD"]) or "unavailable"
    dirty = bool(_git_value(["status", "--porcelain", "--", "."]))
    producer = {
        "engine": "space-spatial-constraints",
        "engine_version": ENGINE_VERSION,
        "engine_commit": commit,
        "source_tree_digest": _source_tree_digest(),
        "source_dirty": dirty,
        "model_id": None,
        "model_revision": None,
    }
    depth_checkpoint = (
        paths["depth_anything_root"]
        / "checkpoints"
        / "depth_anything_v2_vitb.pth"
    )
    model_lock = {
        "engine_version": ENGINE_VERSION,
        "engine_commit": commit,
        "contract_version": "spatial_acquisition_manifest.v1",
        "source_tree_digest": producer["source_tree_digest"],
        "models": {
            "depth_anything_v2_vitb": _model_entry(
                depth_checkpoint,
                "depth-anything-v2-vitb",
            ),
            "segformer_b1_ade20k": _model_entry(
                paths["semantic_model_dir"],
                "nvidia/segformer-b1-finetuned-ade-512-512",
            ),
            "yolo11s": _model_entry(paths["yolo_model"], "yolo11s"),
            "deeplsd": _model_entry(
                paths["deeplsd_weights_dir"],
                "deeplsd-selection",
            ),
        },
    }
    model_lock["model_manifest_sha256"] = hashlib.sha256(
        canonical_json_bytes(model_lock["models"])
    ).hexdigest()
    return producer, model_lock, paths


def _ensure_optional_file_hash(file_spec: Optional[Dict[str, str]], name: str) -> None:
    if file_spec is None:
        return
    path = Path(file_spec["path"])
    if not path.is_file():
        raise ContractError(f"{name}_not_found:{path}")
    actual = sha256_file(path)
    if file_spec.get("sha256") and file_spec["sha256"] != actual:
        raise ContractError(f"{name}_sha256_mismatch")
    file_spec["sha256"] = actual


def legacy_args(
    image_path: Path,
    output_dir: Path,
    request: Mapping[str, Any],
    paths: Mapping[str, Path],
) -> SimpleNamespace:
    config = request["engine_config"]
    hints = request.get("measurement_hints_file")
    return SimpleNamespace(
        image=str(image_path),
        output_dir=str(output_dir),
        space_type=request["space_type"],
        fx=None,
        fy=None,
        fov_degrees=float(config["assumed_fov_degrees"]),
        depth_anything_root=str(paths["depth_anything_root"]),
        depth_encoder="vitb",
        depth_input_size=518,
        yolo_model=str(paths["yolo_model"]),
        yolo_confidence=0.20,
        yolo_min_pixel_height=30.0,
        yolo_imgsz=1280,
        sign_mode="off",
        yolo_world_model=str(paths["yolo_world_model"]),
        sign_confidence=0.05,
        sign_imgsz=1280,
        clip_root=str(paths["clip_root"]),
        clip_cache_root=None,
        sign_real_height=0.6,
        anchor_selection="curated",
        max_calibration_anchors=5,
        sign_min_pixel_height=120.0,
        min_pixel_height=10.0,
        max_per_class=6,
        max_negative_depth_ratio=0.25,
        measurement_hints=(hints or {}).get("path"),
        use_structure_frame=True,
        structure_frame_method="auto",
        structure_line_min_length_ratio=0.06,
        semantic_model_dir=str(paths["semantic_model_dir"]),
        semantic_long_side=1024,
        structure_refinement_loop=bool(config["structure_refinement_loop"]),
        refinement_max_iterations=3,
        slice_anchor_name=None,
    )


def run_legacy_views(
    views: Sequence[Mapping[str, Any]],
    bundle_root: Path,
    request: Mapping[str, Any],
    paths: Mapping[str, Path],
    model_lock: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    output: Dict[str, Dict[str, Any]] = {}
    completed_by_hash: Dict[str, Path] = {}
    cache_root = (
        Path(request["engine_config"]["cache_dir"])
        if request["engine_config"].get("cache_dir")
        else None
    )
    for view in views:
        image_id = str(view["image_id"])
        legacy_dir = bundle_root / "legacy" / "views" / image_id
        if not request["engine_config"]["run_legacy_extraction"]:
            output[image_id] = describe_legacy_view(legacy_dir)
            output[image_id]["failure_reasons"] = ["legacy_extraction_disabled"]
            continue
        duplicate = completed_by_hash.get(str(view["sha256"]))
        if duplicate is not None:
            shutil.copytree(duplicate, legacy_dir)
            output[image_id] = describe_legacy_view(legacy_dir)
            output[image_id]["cache"] = {
                "hit": True,
                "source": "same_request_duplicate_image",
            }
            continue
        cache_entry = None
        if cache_root is not None:
            cache_key = hashlib.sha256(
                canonical_json_bytes(
                    {
                        "image_sha256": view["sha256"],
                        "engine_config": {
                            key: value
                            for key, value in request["engine_config"].items()
                            if key not in PATH_CONFIG_KEYS
                        },
                        "model_manifest_sha256": model_lock["model_manifest_sha256"],
                        "source_tree_digest": model_lock["source_tree_digest"],
                    }
                )
            ).hexdigest()
            cache_entry = cache_root / cache_key
            if _valid_legacy_cache(cache_entry):
                shutil.copytree(cache_entry / "legacy", legacy_dir)
                output[image_id] = describe_legacy_view(legacy_dir)
                output[image_id]["cache"] = {
                    "hit": True,
                    "source": "content_addressed_legacy_cache",
                    "cache_key": cache_key,
                }
                completed_by_hash[str(view["sha256"])] = legacy_dir
                continue
        try:
            result = run_auto_pipeline(
                legacy_args(
                    Path(view["normalized_path"]),
                    legacy_dir,
                    request,
                    paths,
                )
            )
            _sanitize_legacy_tree(
                legacy_dir,
                bundle_root,
                view,
                paths,
            )
            completed_by_hash[str(view["sha256"])] = legacy_dir
            output[image_id] = describe_legacy_view(legacy_dir)
            output[image_id]["result"] = result
            output[image_id]["cache"] = {"hit": False}
            # A completed extractor run may legitimately have a partial or
            # unavailable business result. Cache it when its evidence tree is
            # complete enough to replay; `success` is not the process status.
            if cache_entry is not None and _legacy_output_cacheable(legacy_dir):
                _publish_legacy_cache(legacy_dir, cache_entry)
        except Exception as exc:
            output[image_id] = describe_legacy_view(legacy_dir)
            output[image_id]["failure_reasons"] = [
                f"legacy_extraction_failed:{type(exc).__name__}:{exc}"
            ]
    return output


def _sanitize_legacy_tree(
    legacy_dir: Path,
    bundle_root: Path,
    view: Mapping[str, Any],
    runtime_paths: Mapping[str, Path],
) -> None:
    mappings = {
        str(Path(view["normalized_path"]).resolve()): (
            Path(view["normalized_path"]).resolve().relative_to(bundle_root.resolve()).as_posix()
        ),
        str(Path(view["source_path"]).resolve()): str(
            view["original"]["path"]
        ),
    }
    for name, path in runtime_paths.items():
        mappings[str(path.resolve())] = f"external-model://{name}"

    def sanitize(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items()}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        if not isinstance(value, str):
            return value
        if value in mappings:
            return mappings[value]
        candidate = Path(value)
        if not candidate.is_absolute():
            return value
        resolved = candidate.resolve(strict=False)
        resolved_root = bundle_root.resolve()
        if resolved_root == resolved or resolved_root in resolved.parents:
            return resolved.relative_to(resolved_root).as_posix()
        return f"external-path://{candidate.name}"

    from acquisition_artifacts import write_json

    manifests = []
    for path in sorted(legacy_dir.rglob("*.json")):
        if path.name == "artifact_manifest.json":
            manifests.append(path)
            continue
        write_json(path, sanitize(read_json(path)))
    for path in sorted(legacy_dir.rglob("*.log")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for source, replacement in mappings.items():
            text = text.replace(source, replacement)
        text = re.sub(
            r"(?P<prefix>(?:image|model_dir|input_path)=)/\S+",
            r"\g<prefix>external-path://redacted",
            text,
        )
        path.write_text(text, encoding="utf-8")
    for manifest_path in manifests:
        manifest = sanitize(read_json(manifest_path))
        artifact_root = manifest_path.parent
        if isinstance(manifest.get("artifacts"), dict):
            manifest["artifacts"] = {
                path.relative_to(artifact_root).as_posix(): {
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
                for path in sorted(artifact_root.rglob("*"))
                if path.is_file() and path != manifest_path
            }
        write_json(manifest_path, manifest)


def _cache_files(root: Path) -> Dict[str, Dict[str, Any]]:
    return {
        path.relative_to(root).as_posix(): {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "cache_manifest.json"
    }


def _legacy_output_cacheable(legacy_dir: Path) -> bool:
    required = (
        legacy_dir / "results" / "spatial_constraints.json",
        legacy_dir / "depth" / "depth_raw.npy",
        legacy_dir / "semantic_layout" / "semantic_layout.labels.npy",
    )
    return all(path.is_file() and not path.is_symlink() for path in required)


def _valid_legacy_cache(cache_entry: Path) -> bool:
    manifest_path = cache_entry / "cache_manifest.json"
    if not manifest_path.is_file() or (cache_entry / "legacy").is_symlink():
        return False
    try:
        manifest = read_json(manifest_path)
        for relative, expected in manifest.get("files", {}).items():
            path = cache_entry / relative
            if (
                not path.is_file()
                or path.is_symlink()
                or path.stat().st_size != expected.get("bytes")
                or sha256_file(path) != expected.get("sha256")
            ):
                return False
        return bool(manifest.get("files"))
    except Exception:
        return False


def _publish_legacy_cache(source: Path, cache_entry: Path) -> None:
    if cache_entry.exists():
        return
    cache_entry.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{cache_entry.name}.staging-",
            dir=str(cache_entry.parent),
        )
    )
    try:
        shutil.copytree(source, staging / "legacy")
        manifest = {
            "schema_version": "spatial_acquisition_legacy_cache.v1",
            "files": _cache_files(staging),
        }
        from acquisition_artifacts import write_json

        write_json(staging / "cache_manifest.json", manifest)
        if not cache_entry.exists():
            os.replace(staging, cache_entry)
            staging = None
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)


def _requested_or_unavailable(
    capability: str,
    record_key: str,
    payload: Mapping[str, Any],
    request: Mapping[str, Any],
    producer: Mapping[str, Any],
) -> Dict[str, Any]:
    if capability in request["requested_capabilities"]:
        return dict(payload)
    return unavailable_envelope(
        record_key,
        request["request_id"],
        request["images"],
        producer,
        "capability_not_requested",
    )


def _capture_failure_bundle(
    output_dir: Path,
    request: Mapping[str, Any],
    producer: Mapping[str, Any],
    engine_lock: Mapping[str, Any],
    reason: str,
) -> Dict[str, Any]:
    with BundleBuilder(output_dir, request, producer, engine_lock) as builder:
        capture = unavailable_envelope(
            "capture",
            request["request_id"],
            request["images"],
            producer,
            reason,
            {"images": []},
        )
        builder.add_record("capture", capture)
        records: Dict[str, Dict[str, Any]] = {"capture": capture}
        for key in (
            "camera",
            "semantic_surfaces",
            "depth",
            "lines",
            "vanishing_frame",
            "planes",
            "scale_anchors",
            "topology",
            "seeds",
        ):
            payload = unavailable_envelope(
                key,
                request["request_id"],
                request["images"],
                producer,
                "input_integrity_failed",
            )
            builder.add_record(key, payload)
            records[key] = payload
        quality = build_quality_report(
            request["images"],
            request["request_id"],
            producer,
            request["requested_capabilities"],
            records,
            "unavailable",
            {"status": "unavailable", "failure_reasons": ["input_integrity_failed"]},
        )
        builder.add_record("quality", quality)
        return builder.publish(
            "unavailable",
            [],
            ["input_integrity_failed", reason],
        )


def run_acquisition(
    request_path: Path,
    output_dir: Path,
    include_model_inspection: bool = False,
) -> Dict[str, Any]:
    request = validate_request(read_json(request_path))
    _ensure_optional_file_hash(
        request.get("measurement_hints_file"),
        "measurement_hints_file",
    )
    _ensure_optional_file_hash(
        request.get("camera_calibration_file"),
        "camera_calibration_file",
    )
    producer, engine_lock, paths = engine_metadata(request["engine_config"])
    try:
        with BundleBuilder(output_dir, request, producer, engine_lock) as builder:
            capture, views = capture_images(
                request["images"],
                builder.root,
                request["request_id"],
                producer,
            )
            builder.add_record("capture", capture)

            legacy_views = run_legacy_views(
                views,
                builder.root,
                request,
                paths,
                engine_lock,
            )
            semantic = build_semantic_evidence(
                views,
                legacy_views,
                builder.root,
                request["request_id"],
                producer,
            )
            depth = build_depth_evidence(
                views,
                legacy_views,
                builder.root,
                request["request_id"],
                producer,
            )
            scale, scale_level, legacy_dimensions = build_scale_anchor_evidence(
                views,
                legacy_views,
                request["request_id"],
                producer,
            )
            lines, vanishing, frame_lookup = build_line_and_vp_evidence(
                views,
                legacy_views,
                builder.root,
                request["request_id"],
                producer,
                float(request["engine_config"]["vp_max_diagonal_error_ratio"]),
                str(request["engine_config"]["line_detector_mode"]),
                paths["deeplsd_root"],
                paths["deeplsd_weights_dir"],
            )
            calibration_profile = load_calibration_profile(
                request.get("camera_calibration_file")
            )
            _, primary_cameras = build_camera_evidence(
                views,
                request["request_id"],
                producer,
                float(request["engine_config"]["assumed_fov_degrees"]),
                calibration_profile,
                frame_lookup,
                bounded_fov_candidates=request["engine_config"][
                    "camera_fov_candidates"
                ],
            )
            multiview, multiview_runtime = analyze_multiview(
                views,
                primary_cameras,
                request["engine_config"],
            )
            camera, primary_cameras = build_camera_evidence(
                views,
                request["request_id"],
                producer,
                float(request["engine_config"]["assumed_fov_degrees"]),
                calibration_profile,
                frame_lookup,
                multiview,
                request["engine_config"]["camera_fov_candidates"],
            )
            planes, topology, relative_dimensions = (
                build_plane_and_topology_evidence(
                    views,
                    legacy_views,
                    primary_cameras,
                    multiview,
                    request["request_id"],
                    producer,
                    multiview_runtime,
                )
            )
            wall_count = sum(
                item.get("semantic_role") == "wall_or_glass"
                for item in planes.get("planes", [])
            )
            observed_components = [
                role
                for role in ("floor", "ceiling")
                if any(
                    item.get("semantic_role") == role
                    for item in planes.get("planes", [])
                )
            ]
            if wall_count:
                observed_components.append("wall_or_glass")
            if relative_dimensions.get("width") is not None:
                observed_components.extend(
                    ["left_wall_glass", "right_wall_glass"]
                )
            layout_v2 = None
            cross_sections_v2 = None
            if request["engine_config"]["enable_v2_layout"]:
                layout_v2, layout_runtime = build_layout_hypotheses(
                    views,
                    legacy_views,
                    camera,
                    lines,
                    frame_lookup,
                    builder.root,
                    request["request_id"],
                    producer,
                    int(
                        request["engine_config"][
                            "maximum_layout_hypotheses"
                        ]
                    ),
                )
                cross_sections_v2 = build_cross_section_evidence(
                    views,
                    request["request_id"],
                    producer,
                    layout_runtime["plane_nodes"],
                    layout_runtime["hypotheses"],
                )
                bind_cross_section_ids(layout_v2, cross_sections_v2)
            observability = build_observability_report(
                views,
                request["request_id"],
                producer,
                camera,
                semantic,
                depth,
                lines,
                vanishing,
                scale,
                scale_level,
                multiview,
                planes,
                topology,
                relative_dimensions,
                layout_v2,
            )
            route = build_pipeline_route(
                views,
                request["request_id"],
                producer,
                observability,
                camera,
                layout_v2,
            )
            seeds = build_reconstruction_seed_evidence(
                views,
                request["request_id"],
                producer,
                primary_cameras,
                relative_dimensions,
                legacy_dimensions,
                scale_level,
                scale.get("confidence"),
                int(request["engine_config"]["maximum_seeds"]),
                observed_components,
                route=route,
                layout_hypotheses=layout_v2,
                cross_sections=cross_sections_v2,
                scale_evidence=scale,
            )

            payloads = {
                "capture": capture,
                "camera": _requested_or_unavailable(
                    "camera", "camera", camera, request, producer
                ),
                "semantic_surfaces": _requested_or_unavailable(
                    "semantic_surfaces",
                    "semantic_surfaces",
                    semantic,
                    request,
                    producer,
                ),
                "depth": _requested_or_unavailable(
                    "depth", "depth", depth, request, producer
                ),
                "lines": _requested_or_unavailable(
                    "structural_lines", "lines", lines, request, producer
                ),
                "vanishing_frame": _requested_or_unavailable(
                    "vanishing_frame",
                    "vanishing_frame",
                    vanishing,
                    request,
                    producer,
                ),
                "planes": _requested_or_unavailable(
                    "planes", "planes", planes, request, producer
                ),
                "scale_anchors": _requested_or_unavailable(
                    "scale_anchors",
                    "scale_anchors",
                    scale,
                    request,
                    producer,
                ),
                "topology": _requested_or_unavailable(
                    "topology", "topology", topology, request, producer
                ),
                "seeds": _requested_or_unavailable(
                    "reconstruction_seeds", "seeds", seeds, request, producer
                ),
            }
            for key, payload in payloads.items():
                if key != "capture":
                    builder.add_record(key, payload)
            quality = build_quality_report(
                views,
                request["request_id"],
                producer,
                request["requested_capabilities"],
                payloads,
                scale_level,
                multiview,
                layout_v2,
                cross_sections_v2,
                observability,
                route,
            )
            builder.add_record("quality", quality)
            builder.add_extension(
                "observability_report_v1",
                observability,
            )
            builder.add_extension(
                "pipeline_route_v1",
                route,
            )
            if include_model_inspection:
                inspection = build_model_spatial_inspection(
                    views,
                    request["request_id"],
                    producer,
                    request["space_type"],
                    request["requested_capabilities"],
                    payloads,
                    observability,
                    route,
                    layout_v2,
                )
                builder.add_extension(
                    "model_spatial_inspection_v1",
                    inspection,
                )
            if layout_v2 is not None and cross_sections_v2 is not None:
                builder.add_extension(
                    "spatial_layout_hypotheses_v2",
                    layout_v2,
                )
                builder.add_extension(
                    "cross_section_evidence_v2",
                    cross_sections_v2,
                )
            manifest = builder.publish(
                str(quality["overall_status"]),
                quality.get("warnings", []),
                quality.get("failure_reasons", []),
            )
            del multiview_runtime
            return manifest
    except ContractError as exc:
        reason = str(exc)
        input_failures = (
            "input_image_",
            "unsupported_image_format",
        )
        if output_dir.exists() or not reason.startswith(input_failures):
            raise
        return _capture_failure_bundle(
            output_dir,
            request,
            producer,
            engine_lock,
            reason,
        )


def _read_bundle_payloads(
    bundle_root: Path,
    manifest: Mapping[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    records = {
        key: read_json(bundle_root / reference["path"])
        for key, reference in manifest["records"].items()
    }
    extensions = {
        key: read_json(bundle_root / reference["path"])
        for key, reference in manifest.get("extensions", {}).items()
    }
    return records, extensions


def _solver_producer(
    source_producer: Mapping[str, Any],
) -> Dict[str, Any]:
    return {
        **dict(source_producer),
        "engine": "space-spatial-constraints",
        "engine_version": ENGINE_VERSION,
        "engine_commit": _git_value(["rev-parse", "HEAD"]) or "unavailable",
        "source_tree_digest": _source_tree_digest(),
        "source_dirty": bool(
            _git_value(["status", "--porcelain", "--", "."])
        ),
    }


def _legacy_dimensions_from_seed(
    seeds: Mapping[str, Any],
) -> Optional[Dict[str, Any]]:
    hypotheses = list(seeds.get("metric_hypotheses") or [])
    if not hypotheses:
        return None
    first = hypotheses[0]
    values = dict(first.get("raw_values") or first.get("values") or {})
    if first.get("visible_depth") is not None:
        values["visible_depth"] = first["visible_depth"]
    return values or None


def _observed_components(
    planes: Mapping[str, Any],
    relative_dimensions: Mapping[str, Any],
) -> list[str]:
    output = [
        role
        for role in ("floor", "ceiling")
        if any(
            item.get("semantic_role") == role
            for item in planes.get("planes", [])
        )
    ]
    if any(
        item.get("semantic_role") == "wall_or_glass"
        for item in planes.get("planes", [])
    ):
        output.append("wall_or_glass")
    if relative_dimensions.get("width") is not None:
        output.extend(["left_wall_glass", "right_wall_glass"])
    return output


def run_solve(
    inspection_bundle: Path,
    assessment_path: Path,
    output_dir: Path,
) -> Dict[str, Any]:
    inspection_bundle = inspection_bundle.resolve()
    manifest = validate_bundle(inspection_bundle)
    records, extensions = _read_bundle_payloads(
        inspection_bundle,
        manifest,
    )
    inspection = extensions.get("model_spatial_inspection_v1")
    if inspection is None:
        raise ContractError("inspection_bundle_missing_model_inspection")
    assessment = normalize_model_spatial_assessment(
        read_json(assessment_path),
        manifest,
        inspection,
    )
    images = list(manifest["input_images"])
    request_id = str(manifest["request_id"])
    producer = _solver_producer(records["camera"]["producer"])
    source_route = extensions["pipeline_route_v1"]

    initial_verification = verify_model_spatial_assessment(
        images,
        request_id,
        producer,
        str(manifest["manifest_id"]),
        assessment,
        records["camera"],
        records["semantic_surfaces"],
        records["lines"],
        records["scale_anchors"],
        source_route,
    )
    revised_scale, legacy_dimensions_usable = apply_assessment_to_scale(
        images,
        request_id,
        producer,
        records["scale_anchors"],
        initial_verification["verified_anchor_assessments"],
    )
    scale_level = str(
        revised_scale.get("strongest_scale_level") or "unavailable"
    )
    with tempfile.TemporaryDirectory(
        prefix=".semantic-feedback-",
    ) as temporary:
        feedback = recompute_semantic_feedback(
            inspection_bundle,
            Path(temporary),
            manifest,
            records,
            extensions,
            initial_verification,
            producer,
        )
        revised_camera = feedback["camera"]
        revised_lines = feedback["lines"]
        revised_vanishing = feedback["vanishing_frame"]
        revised_planes = feedback["planes"]
        revised_topology = feedback["topology"]
        relative_dimensions = feedback["relative_dimensions"]
        layout = feedback["layout"]
        cross_sections = feedback["cross_sections"]
        multiview = revised_camera.get("multiview") or {
            "status": "unavailable",
            "failure_reasons": ["multiview_not_evaluated"],
        }
        preliminary_observability = build_observability_report(
            images,
            request_id,
            producer,
            revised_camera,
            records["semantic_surfaces"],
            records["depth"],
            revised_lines,
            revised_vanishing,
            revised_scale,
            scale_level,
            multiview,
            revised_planes,
            revised_topology,
            relative_dimensions,
            layout,
            initial_verification,
        )
        preliminary_route = build_pipeline_route(
            images,
            request_id,
            producer,
            preliminary_observability,
            revised_camera,
            layout,
        )
        verification = verify_model_spatial_assessment(
            images,
            request_id,
            producer,
            str(manifest["manifest_id"]),
            assessment,
            revised_camera,
            records["semantic_surfaces"],
            revised_lines,
            records["scale_anchors"],
            preliminary_route,
        )
        revised_scale, legacy_dimensions_usable = (
            apply_assessment_to_scale(
                images,
                request_id,
                producer,
                records["scale_anchors"],
                verification["verified_anchor_assessments"],
            )
        )
        scale_level = str(
            revised_scale.get("strongest_scale_level") or "unavailable"
        )
        feedback_report = dict(feedback["report"])
        feedback_report["assessment_verification_artifact_id"] = (
            verification["artifact_id"]
        )
        feedback_report["artifact_id"] = semantic_identity(
            feedback_report
        )
        observability = build_observability_report(
            images,
            request_id,
            producer,
            revised_camera,
            records["semantic_surfaces"],
            records["depth"],
            revised_lines,
            revised_vanishing,
            revised_scale,
            scale_level,
            multiview,
            revised_planes,
            revised_topology,
            relative_dimensions,
            layout,
            verification,
        )
        route = build_pipeline_route(
            images,
            request_id,
            producer,
            observability,
            revised_camera,
            layout,
            verification,
        )
        primary_cameras = selected_camera_hypotheses(
            revised_camera,
            verification,
        )
        legacy_dimensions = (
            _legacy_dimensions_from_seed(records["seeds"])
            if legacy_dimensions_usable
            else None
        )
        seeds = build_reconstruction_seed_evidence(
            images,
            request_id,
            producer,
            primary_cameras,
            relative_dimensions,
            legacy_dimensions,
            scale_level,
            revised_scale.get("confidence"),
            min(
                3,
                max(1, len(records["seeds"].get("seeds") or [1])),
            ),
            _observed_components(
                revised_planes,
                relative_dimensions,
            ),
            route=route,
            layout_hypotheses=layout,
            cross_sections=cross_sections,
            scale_evidence=revised_scale,
        )
        solved_records = {
            **records,
            "camera": revised_camera,
            "lines": revised_lines,
            "vanishing_frame": revised_vanishing,
            "planes": revised_planes,
            "topology": revised_topology,
            "scale_anchors": revised_scale,
            "seeds": seeds,
        }
        quality = build_quality_report(
            images,
            request_id,
            producer,
            list(
                inspection.get("requested_capabilities")
                or CAPABILITIES
            ),
            solved_records,
            scale_level,
            multiview,
            layout,
            cross_sections,
            observability,
            route,
            verification,
            feedback_report,
        )
        solved_records["quality"] = quality
        record_overrides = {
            key: solved_records[key]
            for key in (
                "camera",
                "lines",
                "vanishing_frame",
                "planes",
                "topology",
                "scale_anchors",
                "seeds",
                "quality",
            )
        }
        extension_overrides = {
            "model_spatial_assessment_v1": assessment,
            "model_assessment_verification_v1": verification,
            "semantic_feedback_recomputation_v1": feedback_report,
            "observability_report_v1": observability,
            "pipeline_route_v1": route,
        }
        if layout is not None:
            extension_overrides["spatial_layout_hypotheses_v2"] = layout
        if cross_sections is not None:
            extension_overrides["cross_section_evidence_v2"] = (
                cross_sections
            )
        return publish_solved_bundle(
            inspection_bundle,
            output_dir,
            record_overrides,
            extension_overrides,
            str(quality["overall_status"]),
            quality.get("warnings", []),
            quality.get("failure_reasons", []),
            artifact_overrides_root=feedback["artifact_root"],
        )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="spatial-acquire")
    subparsers = parser.add_subparsers(dest="command", required=True)
    analyze = subparsers.add_parser(
        "analyze",
        help="Produce a spatial_acquisition_manifest.v1 bundle.",
    )
    analyze.add_argument("--request", required=True)
    analyze.add_argument("--output-dir", required=True)
    inspect = subparsers.add_parser(
        "inspect",
        help="Produce preliminary evidence for multimodal model assessment.",
    )
    inspect.add_argument("--request", required=True)
    inspect.add_argument("--output-dir", required=True)
    solve = subparsers.add_parser(
        "solve",
        help="Verify a model assessment and produce a solved evidence bundle.",
    )
    solve.add_argument("--inspection-bundle", required=True)
    solve.add_argument("--assessment", required=True)
    solve.add_argument("--output-dir", required=True)
    validate = subparsers.add_parser(
        "validate",
        help="Validate an existing acquisition bundle.",
    )
    validate.add_argument("--bundle", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.command == "validate":
            manifest = validate_bundle(Path(args.bundle))
        elif args.command == "solve":
            manifest = run_solve(
                Path(args.inspection_bundle),
                Path(args.assessment),
                Path(args.output_dir),
            )
        else:
            manifest = run_acquisition(
                Path(args.request),
                Path(args.output_dir),
                include_model_inspection=args.command == "inspect",
            )
        print(
            json.dumps(
                {
                    "success": True,
                    "manifest": (
                        str(Path(args.bundle) / "spatial_acquisition_manifest.json")
                        if args.command == "validate"
                        else str(
                            Path(args.output_dir)
                            / "spatial_acquisition_manifest.json"
                        )
                    ),
                    "status": manifest["status"],
                    "manifest_id": manifest["manifest_id"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except ContractError as exc:
        print(
            json.dumps(
                {
                    "success": False,
                    "failure_reasons": ["request_or_contract_invalid"],
                    "error": str(exc),
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 2
    except Exception as exc:
        print(
            json.dumps(
                {
                    "success": False,
                    "failure_reasons": ["runtime_failure"],
                    "error": f"{type(exc).__name__}:{exc}",
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
