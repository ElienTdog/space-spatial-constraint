#!/usr/bin/env python3
"""Adapters from existing extractors into acquisition v1 evidence records."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from acquisition_artifacts import file_reference, make_envelope


def _read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return value if isinstance(value, dict) else {}


def _copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", mask.astype(np.uint8) * 255)
    if not ok:
        raise ValueError(f"failed_to_encode_mask:{path}")
    encoded.tofile(str(path))


def _legacy_paths(legacy_dir: Path) -> Dict[str, Optional[Path]]:
    candidates = {
        "constraints_path": legacy_dir / "results" / "spatial_constraints.json",
        "depth_path": legacy_dir / "depth" / "depth_raw.npy",
        "depth_vis_path": legacy_dir / "depth" / "depth_vis.png",
        "references_path": legacy_dir / "references" / "references_yolo.json",
        "labels_path": legacy_dir / "semantic_layout" / "semantic_layout.labels.npy",
        "semantic_path": legacy_dir / "semantic_layout" / "semantic_layout.json",
        "semantic_manifest_path": legacy_dir / "semantic_layout" / "artifact_manifest.json",
        "lines_path": legacy_dir / "semantic_depth_vp" / "semantic_depth_vp_lines.json",
        "vp_report_path": legacy_dir / "semantic_depth_vp" / "semantic_depth_vp_report.json",
        "vp_manifest_path": legacy_dir / "semantic_depth_vp" / "artifact_manifest.json",
    }
    return {
        key: value if value.is_file() else None
        for key, value in candidates.items()
    }


def describe_legacy_view(legacy_dir: Path) -> Dict[str, Any]:
    paths = _legacy_paths(legacy_dir)
    constraints = (
        _read_json(paths["constraints_path"])
        if paths["constraints_path"] is not None
        else {}
    )
    return {
        **paths,
        "constraints": constraints,
        "success": bool(constraints.get("success")),
    }


def build_semantic_evidence(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    bundle_root: Path,
    request_id: str,
    producer: Mapping[str, Any],
) -> Dict[str, Any]:
    view_records = []
    warnings: List[str] = []
    usable_count = 0
    confidences = []
    for view in views:
        image_id = str(view["image_id"])
        legacy = legacy_views.get(image_id, {})
        semantic_path = legacy.get("semantic_path")
        labels_path = legacy.get("labels_path")
        if not semantic_path or not labels_path:
            view_records.append(
                {
                    "image_id": image_id,
                    "status": "unavailable",
                    "surfaces": [],
                    "failure_reasons": ["semantic_surface_artifact_missing"],
                }
            )
            continue
        report = _read_json(Path(semantic_path))
        labels = np.load(Path(labels_path))
        stats = report.get("surface_statistics") or {}
        output_dir = bundle_root / "artifacts" / "views" / image_id
        masks = {}
        class_map = {
            "floor": 3,
            "wall_or_glass": 0,
            "ceiling": 5,
            "glass": 147,
            "column": 42,
            "opening": 14,
        }
        for role, label_id in class_map.items():
            path = output_dir / f"{role}_mask.png"
            _save_mask(path, labels == label_id)
            masks[role] = file_reference(path, bundle_root)
        valid_path = output_dir / "valid_mask.png"
        _save_mask(valid_path, np.ones(labels.shape, dtype=bool))
        exclusion = np.zeros(labels.shape, dtype=bool)
        exclusion |= np.isin(
            labels,
            [12, 15, 19, 23, 31, 36, 43, 69, 82, 96],
        )
        references_path = legacy.get("references_path")
        if references_path:
            references = _read_json(Path(references_path)).get("references", [])
            for reference in references:
                if str(reference.get("class", "")).lower() not in {
                    "person",
                    "chair",
                    "bench",
                    "couch",
                    "sign",
                }:
                    continue
                bbox = reference.get("bbox")
                if not isinstance(bbox, list) or len(bbox) != 4:
                    continue
                x1, y1, x2, y2 = [
                    int(round(float(value))) for value in bbox
                ]
                exclusion[
                    max(0, y1):min(labels.shape[0], y2 + 1),
                    max(0, x1):min(labels.shape[1], x2 + 1),
                ] = True
        exclusion_path = output_dir / "exclusion_mask.png"
        _save_mask(exclusion_path, exclusion)
        surfaces = []
        for role, source_name in (
            ("floor", "floor"),
            ("wall_or_glass", "wall"),
            ("ceiling", "ceiling"),
            ("glass", "glass"),
            ("column", "column"),
            ("opening", "door"),
        ):
            source_stats = stats.get(source_name) or {}
            pixel_count = int(
                source_stats.get("pixel_count")
                if source_stats.get("pixel_count") is not None
                else np.count_nonzero(labels == class_map[role])
            )
            confidence = source_stats.get("confidence_mean")
            surfaces.append(
                {
                    "surface_class": role,
                    "stable_class_id": role,
                    "model_class_id": class_map[role],
                    "mask_artifact": masks[role],
                    "pixel_count": pixel_count,
                    "coverage_ratio": float(source_stats.get("coverage_ratio") or 0.0),
                    "connected_components": int(source_stats.get("connected_components") or 0),
                    "confidence_mean": confidence,
                    "confidence_p10": source_stats.get("confidence_p10"),
                    "status": "passed" if pixel_count > 0 else "unavailable",
                }
            )
            if confidence is not None:
                confidences.append(float(confidence))
        surfaces.append(
            {
                "surface_class": "main_beam",
                "stable_class_id": "main_beam",
                "model_class_id": None,
                "mask_artifact": None,
                "pixel_count": 0,
                "coverage_ratio": 0.0,
                "connected_components": 0,
                "confidence_mean": None,
                "confidence_p10": None,
                "status": "unavailable",
                "failure_reasons": ["dedicated_main_beam_evidence_unavailable"],
            }
        )
        required_present = all(
            int((stats.get(name) or {}).get("pixel_count") or 0) > 0
            for name in ("floor", "wall", "ceiling")
        )
        if required_present:
            usable_count += 1
        glass_missing = int((stats.get("glass") or {}).get("pixel_count") or 0) == 0
        if glass_missing:
            warnings.append(f"{image_id}:glass_evidence_unavailable")
        view_records.append(
            {
                "image_id": image_id,
                "status": "partial" if required_present else "unavailable",
                "model": {
                    "id": (report.get("model") or {}).get("id"),
                    "revision": (report.get("runtime") or {}).get("model_revision"),
                },
                "image_width": int(view["normalized_width"]),
                "image_height": int(view["normalized_height"]),
                "surfaces": surfaces,
                "combined_structural_mask": {
                    "floor": masks["floor"],
                    "wall_or_glass": masks["wall_or_glass"],
                    "ceiling": masks["ceiling"],
                },
                "valid_mask": file_reference(valid_path, bundle_root),
                "exclusion_mask": file_reference(exclusion_path, bundle_root),
                "failure_reasons": [] if required_present else ["required_surface_missing"],
            }
        )
    status = "partial" if usable_count else "unavailable"
    return make_envelope(
        "semantic_surfaces.v1",
        request_id,
        views,
        status,
        round(float(np.mean(confidences)), 6) if confidences else None,
        producer,
        {
            "class_policy": {
                "structural": [
                    "floor",
                    "wall_or_glass",
                    "ceiling",
                    "column",
                    "opening",
                    "main_beam",
                ],
                "occlusion": ["person", "seat", "sign", "light", "temporary_object"],
                "left_right_assignment": "deferred_to_plane_geometry",
            },
            "views": view_records,
        },
        warnings=warnings,
        failure_reasons=[] if usable_count else ["semantic_surfaces_unavailable"],
    )


def build_depth_evidence(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    bundle_root: Path,
    request_id: str,
    producer: Mapping[str, Any],
) -> Dict[str, Any]:
    records = []
    valid_count = 0
    for view in views:
        image_id = str(view["image_id"])
        legacy = legacy_views.get(image_id, {})
        depth_path = legacy.get("depth_path")
        if not depth_path:
            records.append(
                {
                    "image_id": image_id,
                    "status": "unavailable",
                    "failure_reasons": ["relative_depth_artifact_missing"],
                }
            )
            continue
        depth = np.load(Path(depth_path)).astype(np.float32, copy=False)
        expected = (int(view["normalized_height"]), int(view["normalized_width"]))
        finite = np.isfinite(depth)
        usable = (
            depth.ndim == 2
            and depth.shape == expected
            and bool(np.all(finite))
            and float(np.std(depth)) > 1e-6
        )
        if usable:
            valid_count += 1
        output_dir = bundle_root / "artifacts" / "views" / image_id
        published_depth = output_dir / "depth.npy"
        _copy_file(Path(depth_path), published_depth)
        vis_ref = None
        if legacy.get("depth_vis_path"):
            published_vis = output_dir / "depth_visualization.png"
            _copy_file(Path(legacy["depth_vis_path"]), published_vis)
            vis_ref = file_reference(published_vis, bundle_root)
        constraints = legacy.get("constraints") or {}
        calibration = constraints.get("calibration") or {}
        records.append(
            {
                "image_id": image_id,
                "status": "passed" if usable else "unavailable",
                "depth_kind": "relative",
                "value_direction": "larger_is_nearer",
                "unit": "relative",
                "image_width": expected[1],
                "image_height": expected[0],
                "depth_artifact": file_reference(published_depth, bundle_root),
                "depth_visualization_artifact": vis_ref,
                "valid_mask_artifact": None,
                "uncertainty_artifact": None,
                "uncertainty_status": "unavailable",
                "alignment": {
                    "scale": calibration.get("scale_factor"),
                    "shift": calibration.get("offset"),
                    "method": "detected_object_prior_affine"
                    if calibration.get("scale_factor") is not None
                    else "none",
                    "status": "partial"
                    if calibration.get("scale_factor") is not None
                    else "unavailable",
                    "does_not_change_depth_kind": True,
                    "mae": calibration.get("mae"),
                    "rmse": calibration.get("rmse"),
                    "leave_one_out": calibration.get("leave_one_out", []),
                },
                "statistics": {
                    "minimum": float(np.nanmin(depth)),
                    "maximum": float(np.nanmax(depth)),
                    "mean": float(np.nanmean(depth)),
                    "standard_deviation": float(np.nanstd(depth)),
                    "non_finite_ratio": float(np.mean(~finite)),
                },
                "failure_reasons": [] if usable else ["relative_depth_invalid"],
            }
        )
    status = "passed" if valid_count == len(views) else "partial" if valid_count else "unavailable"
    return make_envelope(
        "depth_evidence.v1",
        request_id,
        views,
        status,
        0.68 if valid_count else None,
        producer,
        {"views": records},
        warnings=(
            ["metric_scale_weak_prior_only", "depth_uncertainty_unavailable"]
            if valid_count
            else []
        ),
        failure_reasons=[] if valid_count else ["relative_depth_unavailable"],
    )


def build_scale_anchor_evidence(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
) -> Tuple[Dict[str, Any], str, Optional[Dict[str, Any]]]:
    anchors = []
    rejected = []
    strongest_level = "unavailable"
    representative_dimensions = None
    calibration_reports = []
    calibration_degenerate = False
    for view in views:
        image_id = str(view["image_id"])
        constraints = legacy_views.get(image_id, {}).get("constraints") or {}
        calibration = constraints.get("calibration") or {}
        if calibration:
            scale_factor = calibration.get("scale_factor")
            degenerate = (
                scale_factor is not None
                and abs(float(scale_factor)) <= 1e-6
            )
            calibration_degenerate = calibration_degenerate or degenerate
            calibration_reports.append(
                {
                    "image_id": image_id,
                    "success": bool(calibration.get("success")),
                    "scale_factor": scale_factor,
                    "offset": calibration.get("offset"),
                    "mae": calibration.get("mae"),
                    "rmse": calibration.get("rmse"),
                    "negative_depth_ratio": calibration.get("negative_depth_ratio"),
                    "leave_one_out": calibration.get("leave_one_out", []),
                    "degenerate_zero_slope": degenerate,
                }
            )
        if representative_dimensions is None and constraints.get("dimensions"):
            representative_dimensions = constraints["dimensions"]
        for index, item in enumerate(constraints.get("references_used", []), 1):
            source = item.get("source") or "detected_object_prior"
            level = "L1" if source == "measurement_hint" else "L5"
            if level == "L1":
                strongest_level = "L1"
            elif strongest_level == "unavailable":
                strongest_level = "L5"
            anchors.append(
                {
                    "anchor_id": f"{image_id}-anchor-{index:03d}",
                    "image_id": image_id,
                    "object_class": (
                        item.get("class")
                        or item.get("name_en")
                        or item.get("detected_class")
                    ),
                    "source_reference_name": item.get("name"),
                    "detector": item.get("detector"),
                    "source": "user_measurement"
                    if level == "L1"
                    else "detected_object_prior",
                    "scale_level": level,
                    "image_geometry": {
                        "bbox_px": item.get("bbox"),
                        "sample_point_px": item.get("coords"),
                    },
                    "assumed_dimension": {
                        "value": item.get("real_height"),
                        "unit": "meter",
                        "kind": "height",
                    },
                    "estimated_distance": {
                        "value": item.get("distance"),
                        "unit": "meter",
                    },
                    "uncertainty": {
                        "value": item.get("uncertainty_m"),
                        "unit": "meter",
                        "source": "provided"
                        if item.get("uncertainty_m") is not None
                        else "class_prior_unavailable",
                    },
                    "confidence": min(
                        0.95 if level == "L1" else 0.45,
                        float(item.get("weight") or 0.0),
                    ),
                    "status": "applied",
                    "rejection_reasons": [],
                }
            )
        for index, item in enumerate(constraints.get("references_rejected", []), 1):
            rejected.append(
                {
                    "anchor_id": f"{image_id}-rejected-{index:03d}",
                    "image_id": image_id,
                    "source": "detected_object_prior",
                    "status": "rejected",
                    "rejection_reasons": [
                        str(item.get("rejected_reason") or "legacy_anchor_rejected")
                    ],
                }
            )
    status = (
        "passed"
        if strongest_level == "L1"
        else "partial"
        if anchors
        else "unavailable"
    )
    anchor_classes = {
        str(item.get("source"))
        for item in anchors
        if item.get("status") == "applied"
    }
    confidence = max(
        (float(item["confidence"]) for item in anchors),
        default=0.0,
    )
    if calibration_degenerate:
        confidence = min(confidence, 0.15)
    if len(anchor_classes) < 2:
        confidence = min(confidence, 0.25)
    warnings = []
    if status == "partial":
        warnings.append("detected_object_dimensions_are_weak_priors")
    if calibration_degenerate:
        warnings.append("weak_scale_alignment_degenerate_zero_slope")
    if len(anchor_classes) < 2 and anchors:
        warnings.append("scale_anchor_source_diversity_low")
    payload = make_envelope(
        "scale_anchor_evidence.v1",
        request_id,
        views,
        status,
        confidence if anchors else None,
        producer,
        {
            "strongest_scale_level": strongest_level,
            "metric_scale_eligible": strongest_level in {"L1", "L2"},
            "anchors": anchors,
            "rejected_anchors": rejected,
            "calibration_reports": calibration_reports,
        },
        warnings=warnings,
        failure_reasons=[] if anchors else ["scale_anchor_unavailable"],
    )
    return payload, strongest_level, representative_dimensions
