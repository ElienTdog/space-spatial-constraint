#!/usr/bin/env python3
"""Deterministic geometry recomputation from verified semantic feedback."""

from __future__ import annotations

import copy
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from acquisition_artifacts import (
    file_reference,
    make_envelope,
    semantic_identity,
)
from acquisition_contracts import ContractError, require_relative_path
from cross_section_builder import (
    bind_cross_section_ids,
    build_cross_section_evidence,
)
from layout_hypothesis_search import build_layout_hypotheses
from line_junction_evidence import (
    _horizon_line,
    detect_junctions,
    draw_line_overlay,
    estimate_vanishing_points,
)
from plane_topology import build_plane_and_topology_evidence


FEEDBACK_SCHEMA_VERSION = "semantic_feedback_recomputation.v1"
CONTACT_ROLES = {
    "floor_wall": ("floor", "wall_or_glass", "glass"),
    "ceiling_wall": ("ceiling", "wall_or_glass", "glass"),
}


def _artifact_path(
    bundle_root: Path,
    reference: Optional[Mapping[str, Any]],
) -> Optional[Path]:
    if not isinstance(reference, Mapping):
        return None
    relative = reference.get("path")
    if not isinstance(relative, str):
        return None
    path = bundle_root / require_relative_path(relative)
    return path if path.is_file() and not path.is_symlink() else None


def restore_runtime_evidence(
    bundle_root: Path,
    manifest: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
) -> Tuple[list[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Restore the runtime-only view/path adapters from a validated bundle."""

    hashes = {
        str(item["image_id"]): str(item["sha256"])
        for item in manifest.get("input_images", [])
    }
    depth_by_view = {
        str(item["image_id"]): item
        for item in records["depth"].get("views", [])
    }
    views: list[Dict[str, Any]] = []
    legacy_views: Dict[str, Dict[str, Any]] = {}
    for capture in records["capture"].get("images", []):
        image_id = str(capture["image_id"])
        normalized_path = _artifact_path(
            bundle_root,
            capture.get("normalized"),
        )
        source_path = _artifact_path(
            bundle_root,
            capture.get("original"),
        )
        if normalized_path is None or source_path is None:
            raise ContractError(
                f"feedback_capture_artifact_missing:{image_id}"
            )
        views.append(
            {
                **copy.deepcopy(capture),
                "source_path": source_path,
                "normalized_path": normalized_path,
                "sha256": hashes[image_id],
            }
        )
        labels_path = (
            bundle_root
            / "legacy"
            / "views"
            / image_id
            / "semantic_layout"
            / "semantic_layout.labels.npy"
        )
        depth_path = _artifact_path(
            bundle_root,
            depth_by_view.get(image_id, {}).get("depth_artifact"),
        )
        legacy_views[image_id] = {
            "labels_path": (
                labels_path
                if labels_path.is_file() and not labels_path.is_symlink()
                else None
            ),
            "depth_path": depth_path,
        }
    return views, legacy_views


def surface_region_constraints(
    verification: Mapping[str, Any],
) -> Dict[str, Dict[str, list[Dict[str, Any]]]]:
    constraints: Dict[str, Dict[str, list[Dict[str, Any]]]] = {}
    for item in verification.get(
        "verified_surface_role_assessments",
        [],
    ):
        if (
            item.get("decision") != "accepted"
            or item.get("usable_as_observed_surface") is not True
            or not isinstance(item.get("region_normalized"), list)
        ):
            continue
        image_id = str(item["image_id"])
        role = str(item["surface_role"])
        constraints.setdefault(image_id, {}).setdefault(role, []).append(
            {
                "assessment_id": str(
                    item.get("assessment_id")
                    or f"{image_id}:{role}"
                ),
                "region_normalized": [
                    float(value)
                    for value in item["region_normalized"]
                ],
                "confidence": float(item.get("confidence") or 0.0),
            }
        )
    return constraints


def _load_surface_masks(
    bundle_root: Path,
    semantic: Mapping[str, Any],
) -> Dict[str, Dict[str, np.ndarray]]:
    output: Dict[str, Dict[str, np.ndarray]] = {}
    for view in semantic.get("views", []):
        image_id = str(view["image_id"])
        masks: Dict[str, np.ndarray] = {}
        for surface in view.get("surfaces", []):
            path = _artifact_path(
                bundle_root,
                surface.get("mask_artifact"),
            )
            if path is None:
                continue
            value = cv2.imdecode(
                np.fromfile(str(path), dtype=np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            if value is not None:
                masks[str(surface["surface_class"])] = value > 0
        output[image_id] = masks
    return output


def _contact_band(
    masks: Mapping[str, np.ndarray],
    role: str,
    radius: int,
) -> Optional[np.ndarray]:
    roles = CONTACT_ROLES.get(role)
    if roles is None:
        return None
    first = masks.get(roles[0])
    second_values = [
        masks[name]
        for name in roles[1:]
        if name in masks
    ]
    if first is None or not second_values:
        return None
    second = np.logical_or.reduce(second_values)
    kernel = np.ones((radius * 2 + 1, radius * 2 + 1), dtype=np.uint8)
    return (
        first
        & cv2.dilate(second.astype(np.uint8), kernel).astype(bool)
    ) | (
        second
        & cv2.dilate(first.astype(np.uint8), kernel).astype(bool)
    )


def _segment_pixels(
    segment_normalized: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> np.ndarray:
    return np.asarray(
        [
            [
                float(point[0]) * width,
                float(point[1]) * height,
            ]
            for point in segment_normalized
        ],
        dtype=np.float64,
    )


def _line_candidate_mask(
    shape: Tuple[int, int],
    segment: np.ndarray,
    radius: float,
) -> np.ndarray:
    height, width = shape
    yy, xx = np.mgrid[0:height, 0:width]
    points = np.stack([xx, yy], axis=-1).astype(np.float64)
    direction = segment[1] - segment[0]
    length_squared = max(float(direction @ direction), 1e-8)
    relative = points - segment[0]
    projection = np.einsum("ijk,k->ij", relative, direction) / length_squared
    closest = segment[0] + projection[..., None] * direction
    distance = np.linalg.norm(points - closest, axis=2)
    return (
        (distance <= radius)
        & (projection >= -0.15)
        & (projection <= 1.15)
    )


def _angle_degrees(first: np.ndarray, second: np.ndarray) -> float:
    cosine = abs(
        float(first @ second)
        / max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1e-8)
    )
    return math.degrees(math.acos(float(np.clip(cosine, -1.0, 1.0))))


def _fit_local_line(
    points: np.ndarray,
    expected_direction: np.ndarray,
    threshold: float,
    seed: int,
) -> Optional[Dict[str, Any]]:
    if len(points) < 12:
        return None
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(384):
        first_index, second_index = rng.choice(
            len(points),
            size=2,
            replace=False,
        )
        direction = points[second_index] - points[first_index]
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-8:
            continue
        direction /= norm
        angle = _angle_degrees(direction, expected_direction)
        if angle > 18.0:
            continue
        normal = np.asarray([-direction[1], direction[0]])
        delta = points - points[first_index][None, :]
        residuals = np.abs(
            delta[:, 0] * normal[0] + delta[:, 1] * normal[1]
        )
        inliers = residuals <= threshold
        count = int(np.count_nonzero(inliers))
        if count < 12:
            continue
        mean = float(np.mean(residuals[inliers]))
        score = (count, -mean, -angle)
        if best is None or score > best[0]:
            best = (score, inliers)
    if best is None:
        return None
    inlier_points = points[best[1]]
    center = np.mean(inlier_points, axis=0)
    _, _, vh = np.linalg.svd(
        inlier_points - center[None, :],
        full_matrices=False,
    )
    direction = vh[0]
    if float(direction @ expected_direction) < 0.0:
        direction *= -1.0
    centered = inlier_points - center[None, :]
    projections = (
        centered[:, 0] * direction[0]
        + centered[:, 1] * direction[1]
    )
    lower, upper = np.percentile(projections, [2, 98])
    endpoints = np.stack(
        [
            center + direction * lower,
            center + direction * upper,
        ]
    )
    normal = np.asarray([-direction[1], direction[0]])
    residuals = np.abs(
        centered[:, 0] * normal[0]
        + centered[:, 1] * normal[1]
    )
    return {
        "endpoints": endpoints,
        "direction": direction,
        "inlier_count": len(inlier_points),
        "candidate_count": len(points),
        "mean_residual_px": float(np.mean(residuals)),
        "p95_residual_px": float(np.percentile(residuals, 95)),
    }


def _sample_mask_support(
    endpoints: np.ndarray,
    mask: np.ndarray,
    count: int = 96,
) -> float:
    values = np.linspace(0.0, 1.0, count)
    points = (
        endpoints[0][None, :]
        + (endpoints[1] - endpoints[0])[None, :] * values[:, None]
    )
    xs = np.clip(
        np.rint(points[:, 0]).astype(np.int32),
        0,
        mask.shape[1] - 1,
    )
    ys = np.clip(
        np.rint(points[:, 1]).astype(np.int32),
        0,
        mask.shape[0] - 1,
    )
    return float(np.mean(mask[ys, xs]))


def refine_structural_line(
    image: np.ndarray,
    masks: Mapping[str, np.ndarray],
    source_line: Mapping[str, Any],
    hint: Mapping[str, Any],
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    height, width = image.shape[:2]
    diagonal = math.hypot(width, height)
    segment = _segment_pixels(
        hint["segment_normalized"],
        width,
        height,
    )
    direction = segment[1] - segment[0]
    segment_length = float(np.linalg.norm(direction))
    if segment_length < diagonal * 0.025:
        return None, {
            "hint_id": hint["hint_id"],
            "source_line_id": hint.get("source_line_id"),
            "status": "rejected",
            "reason": "feedback_segment_too_short",
        }
    direction /= segment_length
    radius = max(4, int(round(diagonal * 0.012)))
    contact = _contact_band(
        masks,
        str(hint["role"]),
        max(2, int(round(diagonal * 0.003))),
    )
    if contact is None:
        return None, {
            "hint_id": hint["hint_id"],
            "source_line_id": hint.get("source_line_id"),
            "status": "rejected",
            "reason": "semantic_contact_masks_unavailable",
        }
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = float(np.median(gray))
    edges = cv2.Canny(
        gray,
        int(max(0.0, 0.66 * median)),
        int(min(255.0, max(40.0, 1.33 * median))),
    ) > 0
    edge_neighborhood = cv2.dilate(
        edges.astype(np.uint8),
        np.ones((5, 5), dtype=np.uint8),
    ).astype(bool)
    local = _line_candidate_mask(
        (height, width),
        segment,
        float(radius),
    )
    candidates = contact & edge_neighborhood & local
    ys, xs = np.nonzero(candidates)
    points = np.column_stack([xs, ys]).astype(np.float64)
    minimum_points = max(12, int(round(segment_length * 0.04)))
    if len(points) < minimum_points:
        return None, {
            "hint_id": hint["hint_id"],
            "source_line_id": hint.get("source_line_id"),
            "status": "rejected",
            "reason": "insufficient_rgb_semantic_contact_support",
            "candidate_point_count": len(points),
            "minimum_point_count": minimum_points,
        }
    seed = int(
        hashlib.sha256(str(hint["hint_id"]).encode("utf-8")).hexdigest()[:8],
        16,
    )
    fit = _fit_local_line(
        points,
        direction,
        max(1.5, diagonal * 0.0015),
        seed,
    )
    if fit is None:
        return None, {
            "hint_id": hint["hint_id"],
            "source_line_id": hint.get("source_line_id"),
            "status": "rejected",
            "reason": "local_line_ransac_failed",
        }
    endpoints = np.asarray(fit["endpoints"], dtype=np.float64)
    endpoints[:, 0] = np.clip(endpoints[:, 0], 0.0, width)
    endpoints[:, 1] = np.clip(endpoints[:, 1], 0.0, height)
    fitted_length = float(np.linalg.norm(endpoints[1] - endpoints[0]))
    angle = _angle_degrees(fit["direction"], direction)
    contact_support = _sample_mask_support(endpoints, contact)
    edge_support = _sample_mask_support(endpoints, edge_neighborhood)
    span_ratio = fitted_length / max(segment_length, 1.0)
    if (
        fitted_length < diagonal * 0.025
        or angle > 12.0
        or contact_support < 0.35
        or edge_support < 0.25
        or span_ratio < 0.35
    ):
        return None, {
            "hint_id": hint["hint_id"],
            "source_line_id": hint.get("source_line_id"),
            "status": "rejected",
            "reason": "local_refit_quality_gate_failed",
            "angle_delta_degrees": round(angle, 6),
            "semantic_contact_support": round(contact_support, 6),
            "rgb_edge_support": round(edge_support, 6),
            "span_ratio": round(span_ratio, 6),
        }
    confidence = min(
        float(hint.get("confidence") or 0.0),
        max(
            0.0,
            min(
                0.9,
                0.25
                + 0.35 * contact_support
                + 0.25 * edge_support
                + 0.15 * min(1.0, span_ratio),
            ),
        ),
    )
    refined = {
        **copy.deepcopy(source_line),
        "endpoints_px": [
            [round(float(value), 6) for value in point]
            for point in endpoints
        ],
        "role": hint["role"],
        "side": hint["side"],
        "source": "semantic_feedback_local_refit",
        "supporting_semantic_classes": list(
            CONTACT_ROLES[str(hint["role"])]
        ),
        "observed_segments": [
            [
                [round(float(value), 6) for value in point]
                for point in endpoints
            ]
        ],
        "inferred_segments": [],
        "inlier_count": int(fit["inlier_count"]),
        "fit_residual_px": round(
            float(fit["mean_residual_px"]),
            6,
        ),
        "confidence": round(confidence, 6),
        "status": "passed",
        "rejection_reasons": [],
        "semantic_band_support": round(contact_support, 6),
        "feedback_refinement": {
            "hint_id": hint["hint_id"],
            "source_line_id": source_line["line_id"],
            "algorithm": "bounded_rgb_semantic_contact_ransac",
            "candidate_point_count": int(fit["candidate_count"]),
            "inlier_count": int(fit["inlier_count"]),
            "p95_residual_px": round(
                float(fit["p95_residual_px"]),
                6,
            ),
            "angle_delta_degrees": round(angle, 6),
            "semantic_contact_support": round(contact_support, 6),
            "rgb_edge_support": round(edge_support, 6),
            "span_ratio": round(span_ratio, 6),
        },
    }
    return refined, {
        "hint_id": hint["hint_id"],
        "source_line_id": source_line["line_id"],
        "status": "passed",
        "algorithm": "bounded_rgb_semantic_contact_ransac",
        "original_endpoints_px": copy.deepcopy(
            source_line["endpoints_px"]
        ),
        "refined_endpoints_px": copy.deepcopy(refined["endpoints_px"]),
        **copy.deepcopy(refined["feedback_refinement"]),
    }


def recompute_lines_and_vanishing_frame(
    bundle_root: Path,
    output_root: Path,
    views: Sequence[Mapping[str, Any]],
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    semantic: Mapping[str, Any],
    source_lines: Mapping[str, Any],
    source_vanishing: Mapping[str, Any],
    verified_hints: Sequence[Mapping[str, Any]],
    max_vp_error_ratio: float = 0.01,
) -> Tuple[
    Dict[str, Any],
    Dict[str, Any],
    Dict[str, Dict[str, Any]],
    list[Dict[str, Any]],
    list[Dict[str, Any]],
]:
    if not verified_hints:
        frames = {
            str(item["image_id"]): copy.deepcopy(item)
            for item in source_vanishing.get("frames", [])
        }
        return (
            dict(source_lines),
            dict(source_vanishing),
            frames,
            [],
            [],
        )
    view_by_id = {
        str(item["image_id"]): item
        for item in views
    }
    masks_by_id = _load_surface_masks(bundle_root, semantic)
    revised = [
        copy.deepcopy(item)
        for item in source_lines.get("lines", [])
    ]
    line_index = {
        str(item["line_id"]): index
        for index, item in enumerate(revised)
    }
    applied = []
    rejected = []
    used_sources = set()
    for hint in verified_hints:
        source_id = str(hint.get("source_line_id") or "")
        if source_id in used_sources:
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "source_line_id": source_id,
                    "status": "rejected",
                    "reason": "duplicate_feedback_for_source_line",
                }
            )
            continue
        used_sources.add(source_id)
        index = line_index.get(source_id)
        view = view_by_id.get(str(hint["image_id"]))
        if index is None or view is None:
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "source_line_id": source_id,
                    "status": "rejected",
                    "reason": "feedback_source_line_or_view_missing",
                }
            )
            continue
        image = cv2.imdecode(
            np.fromfile(str(view["normalized_path"]), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            rejected.append(
                {
                    "hint_id": hint["hint_id"],
                    "source_line_id": source_id,
                    "status": "rejected",
                    "reason": "feedback_image_decode_failed",
                }
            )
            continue
        refined, report = refine_structural_line(
            image,
            masks_by_id.get(str(hint["image_id"]), {}),
            revised[index],
            hint,
        )
        if refined is None:
            rejected.append(report)
        else:
            revised[index] = refined
            applied.append(report)
    if not applied:
        frames = {
            str(item["image_id"]): copy.deepcopy(item)
            for item in source_vanishing.get("frames", [])
        }
        return (
            dict(source_lines),
            dict(source_vanishing),
            frames,
            applied,
            rejected,
        )

    all_junctions = []
    line_views = []
    frame_views = []
    frame_lookup: Dict[str, Dict[str, Any]] = {}
    overlays = []
    for view in views:
        image_id = str(view["image_id"])
        width = int(view["normalized_width"])
        height = int(view["normalized_height"])
        view_lines = [
            item
            for item in revised
            if str(item.get("image_id")) == image_id
        ]
        junctions = detect_junctions(view_lines, width, height)
        vps = estimate_vanishing_points(
            view_lines,
            width,
            height,
            max_vp_error_ratio,
        )
        all_junctions.extend(junctions)
        accepted_count = sum(
            item.get("status") == "passed"
            for item in view_lines
        )
        line_views.append(
            {
                "image_id": image_id,
                "status": (
                    "passed"
                    if accepted_count >= 4
                    else "partial"
                    if accepted_count
                    else "unavailable"
                ),
                "accepted_line_count": accepted_count,
                "line_count": len(view_lines),
                "junction_count": len(junctions),
            }
        )
        frame = {
            "image_id": image_id,
            "vanishing_frame_id": f"{image_id}-vp-frame-01",
            "method": "semantic_feedback_line_consensus",
            "vanishing_points": vps,
            "horizon_line": _horizon_line(vps),
            "manhattan_consistent": len(vps) >= 3,
            "status": (
                "passed"
                if len(vps) >= 3
                else "partial"
                if vps
                else "unavailable"
            ),
            "failure_reasons": (
                [] if vps else ["no_stable_vanishing_point_cluster"]
            ),
        }
        frame_views.append(frame)
        frame_lookup[image_id] = frame
        overlay = (
            output_root
            / "artifacts"
            / "views"
            / image_id
            / "structural_edges.semantic_feedback.png"
        )
        draw_line_overlay(
            Path(view["normalized_path"]),
            view_lines,
            vps,
            overlay,
        )
        overlays.append(
            {
                "image_id": image_id,
                **file_reference(overlay, output_root),
            }
        )
    line_statuses = [item["status"] for item in line_views]
    line_status = (
        "passed"
        if line_statuses and all(item == "passed" for item in line_statuses)
        else "partial"
        if any(item in {"passed", "partial"} for item in line_statuses)
        else "unavailable"
    )
    line_payload = make_envelope(
        "line_junction_evidence.v1",
        request_id,
        images,
        line_status,
        round(
            float(
                np.mean(
                    [
                        float(item.get("confidence") or 0.0)
                        for item in revised
                    ]
                )
            ),
            6,
        )
        if revised
        else None,
        producer,
        {
            "coordinate_system": "image_pixels_top_left",
            "views": line_views,
            "lines": revised,
            "junctions": all_junctions,
            "artifacts": {"structural_edges": overlays},
            "source_line_artifact_id": source_lines.get("artifact_id"),
            "semantic_feedback_applied": True,
        },
        warnings=[
            "rgb_lines_require_structural_support",
            *(
                ["some_semantic_line_feedback_rejected"]
                if rejected
                else []
            ),
        ],
        failure_reasons=[] if revised else ["no_structural_lines"],
    )
    vp_confidences = [
        point["confidence"]
        for frame in frame_views
        for point in frame["vanishing_points"]
    ]
    frame_statuses = [item["status"] for item in frame_views]
    frame_status = (
        "passed"
        if frame_statuses and all(item == "passed" for item in frame_statuses)
        else "partial"
        if any(item in {"passed", "partial"} for item in frame_statuses)
        else "unavailable"
    )
    frame_payload = make_envelope(
        "vanishing_frame.v1",
        request_id,
        images,
        frame_status,
        round(float(np.mean(vp_confidences)), 6)
        if vp_confidences
        else None,
        producer,
        {
            "frames": frame_views,
            "source_vanishing_frame_artifact_id": source_vanishing.get(
                "artifact_id"
            ),
            "semantic_feedback_applied": True,
        },
        warnings=(
            []
            if frame_status == "passed"
            else ["complete_manhattan_frame_unavailable"]
        ),
        failure_reasons=(
            []
            if frame_status != "unavailable"
            else ["vanishing_frame_unavailable"]
        ),
    )
    return (
        line_payload,
        frame_payload,
        frame_lookup,
        applied,
        rejected,
    )


def apply_camera_assessment(
    images: Sequence[Mapping[str, Any]],
    request_id: str,
    producer: Mapping[str, Any],
    camera: Mapping[str, Any],
    verification: Mapping[str, Any],
) -> Tuple[Dict[str, Any], list[Dict[str, Any]], bool]:
    explicit = {
        str(item["image_id"]): item
        for item in verification.get("accepted_camera_assessments", [])
        if item.get("verification") == "existing_camera_hypothesis"
    }
    if not explicit:
        return dict(camera), [], False
    views = copy.deepcopy(list(camera.get("views", [])))
    applied = []
    for view in views:
        image_id = str(view["image_id"])
        selection = explicit.get(image_id)
        if selection is None:
            continue
        candidate_id = str(selection["camera_hypothesis_id"])
        if not any(
            str(item.get("camera_hypothesis_id")) == candidate_id
            for item in view.get("camera_hypotheses", [])
        ):
            continue
        previous = view.get("selected_camera_hypothesis_id")
        view["selected_camera_hypothesis_id"] = candidate_id
        view["selection_source"] = "verified_model_assessment"
        applied.append(
            {
                "image_id": image_id,
                "previous_camera_hypothesis_id": previous,
                "selected_camera_hypothesis_id": candidate_id,
                "changed": previous != candidate_id,
            }
        )
    payload = make_envelope(
        "camera_evidence.v1",
        request_id,
        images,
        str(camera.get("status") or "partial"),
        camera.get("confidence"),
        producer,
        {
            **{
                key: copy.deepcopy(value)
                for key, value in camera.items()
                if key
                not in {
                    "schema_version",
                    "artifact_id",
                    "request_id",
                    "input_images",
                    "input_set_digest",
                    "status",
                    "confidence",
                    "producer",
                    "warnings",
                    "failure_reasons",
                    "views",
                }
            },
            "views": views,
            "source_camera_artifact_id": camera.get("artifact_id"),
            "semantic_feedback_applied": True,
        },
        warnings=camera.get("warnings", []),
        failure_reasons=camera.get("failure_reasons", []),
    )
    return payload, applied, bool(applied)


def validate_semantic_feedback_recomputation(
    payload: Mapping[str, Any],
) -> None:
    if payload.get("schema_version") != FEEDBACK_SCHEMA_VERSION:
        raise ContractError("semantic_feedback_schema_invalid")
    for name in (
        "assessment_verification_artifact_id",
        "source_artifact_ids",
        "output_artifact_ids",
        "line_refinements",
        "rejected_line_refinements",
        "surface_region_constraints",
        "camera_selections",
        "stages",
        "hard_gate_policy",
    ):
        if name not in payload:
            raise ContractError(f"semantic_feedback_{name}_missing")
    if not isinstance(payload.get("stages"), list):
        raise ContractError("semantic_feedback_stages_invalid")


def recompute_semantic_feedback(
    inspection_root: Path,
    work_root: Path,
    manifest: Mapping[str, Any],
    records: Mapping[str, Mapping[str, Any]],
    extensions: Mapping[str, Mapping[str, Any]],
    verification: Mapping[str, Any],
    producer: Mapping[str, Any],
) -> Dict[str, Any]:
    images = list(manifest["input_images"])
    request_id = str(manifest["request_id"])
    views, legacy_views = restore_runtime_evidence(
        inspection_root,
        manifest,
        records,
    )
    constraints = surface_region_constraints(verification)
    revised_camera, camera_selections, camera_applied = (
        apply_camera_assessment(
            images,
            request_id,
            producer,
            records["camera"],
            verification,
        )
    )
    (
        revised_lines,
        revised_vanishing,
        frame_lookup,
        line_refinements,
        rejected_line_refinements,
    ) = recompute_lines_and_vanishing_frame(
        inspection_root,
        work_root,
        views,
        images,
        request_id,
        producer,
        records["semantic_surfaces"],
        records["lines"],
        records["vanishing_frame"],
        verification.get("verified_structural_line_hints", []),
    )
    line_applied = bool(line_refinements)
    surface_applied = bool(constraints)
    should_recompute_geometry = (
        line_applied or surface_applied or camera_applied
    )
    stages = [
        {
            "stage": "line_junction_vanishing",
            "status": (
                "passed"
                if line_applied
                else "partial"
                if rejected_line_refinements
                else "unavailable"
            ),
            "applied_count": len(line_refinements),
            "rejected_count": len(rejected_line_refinements),
        }
    ]
    selected_cameras = {
        str(view["image_id"]): next(
            (
                item
                for item in view.get("camera_hypotheses", [])
                if item.get("camera_hypothesis_id")
                == view.get("selected_camera_hypothesis_id")
            ),
            None,
        )
        for view in revised_camera.get("views", [])
    }
    selected_cameras = {
        key: value
        for key, value in selected_cameras.items()
        if value is not None
    }
    revised_planes = dict(records["planes"])
    revised_topology = dict(records["topology"])
    relative_dimensions = dict(
        records["seeds"].get("relative_geometry") or {}
    )
    revised_layout = extensions.get("spatial_layout_hypotheses_v2")
    revised_cross_sections = extensions.get("cross_section_evidence_v2")
    geometry_recomputed = False
    layout_recomputed = False
    if (
        should_recompute_geometry
        and selected_cameras
        and all(
            legacy_views.get(str(view["image_id"]), {}).get("labels_path")
            and legacy_views.get(str(view["image_id"]), {}).get("depth_path")
            for view in views
        )
    ):
        candidate_planes, candidate_topology, candidate_dimensions = (
            build_plane_and_topology_evidence(
                views,
                legacy_views,
                selected_cameras,
                records["camera"].get("multiview")
                or {
                    "status": "unavailable",
                    "failure_reasons": ["multiview_not_evaluated"],
                },
                request_id,
                producer,
                surface_regions_by_view=constraints,
            )
        )
        if candidate_planes.get("status") in {"passed", "partial"}:
            revised_planes = candidate_planes
            revised_topology = candidate_topology
            relative_dimensions = candidate_dimensions
            geometry_recomputed = True
        stages.append(
            {
                "stage": "plane_topology_dimensions",
                "status": "passed" if geometry_recomputed else "unavailable",
                "reason": (
                    None
                    if geometry_recomputed
                    else "recomputed_plane_evidence_unavailable"
                ),
            }
        )
        if "spatial_layout_hypotheses_v2" in extensions:
            preferred = {
                image_id: str(camera["camera_hypothesis_id"])
                for image_id, camera in selected_cameras.items()
            }
            line_ids_by_view: Dict[str, list[str]] = {}
            for item in line_refinements:
                source = str(item["source_line_id"])
                line = next(
                    (
                        value
                        for value in revised_lines.get("lines", [])
                        if str(value.get("line_id")) == source
                    ),
                    None,
                )
                if line is not None:
                    line_ids_by_view.setdefault(
                        str(line["image_id"]),
                        [],
                    ).append(source)
            candidate_layout, layout_runtime = build_layout_hypotheses(
                views,
                legacy_views,
                revised_camera,
                revised_lines,
                frame_lookup,
                work_root,
                request_id,
                producer,
                maximum_hypotheses=max(
                    1,
                    min(
                        3,
                        len(
                            (
                                extensions.get(
                                    "spatial_layout_hypotheses_v2"
                                )
                                or {}
                            ).get("hypotheses", [])
                        )
                        or 3,
                    ),
                ),
                preferred_camera_ids=preferred,
                surface_regions_by_view=constraints,
                verified_line_ids_by_view=line_ids_by_view,
            )
            if candidate_layout.get("status") in {"passed", "partial"}:
                candidate_cross_sections = build_cross_section_evidence(
                    views,
                    request_id,
                    producer,
                    layout_runtime["plane_nodes"],
                    layout_runtime["hypotheses"],
                )
                bind_cross_section_ids(
                    candidate_layout,
                    candidate_cross_sections,
                )
                revised_layout = candidate_layout
                revised_cross_sections = candidate_cross_sections
                layout_recomputed = True
            stages.append(
                {
                    "stage": "layout_cross_sections",
                    "status": (
                        "passed" if layout_recomputed else "unavailable"
                    ),
                    "reason": (
                        None
                        if layout_recomputed
                        else "recomputed_layout_evidence_unavailable"
                    ),
                }
            )
    elif should_recompute_geometry:
        stages.append(
            {
                "stage": "plane_topology_dimensions",
                "status": "unavailable",
                "reason": "semantic_or_depth_runtime_artifact_missing",
            }
        )

    source_artifact_ids = {
        key: str(payload.get("artifact_id"))
        for key, payload in {
            "camera": records["camera"],
            "lines": records["lines"],
            "vanishing_frame": records["vanishing_frame"],
            "planes": records["planes"],
            "topology": records["topology"],
            "layout": extensions.get("spatial_layout_hypotheses_v2") or {},
            "cross_sections": extensions.get("cross_section_evidence_v2") or {},
        }.items()
        if payload.get("artifact_id")
    }
    output_artifact_ids = {
        key: str(payload.get("artifact_id"))
        for key, payload in {
            "camera": revised_camera,
            "lines": revised_lines,
            "vanishing_frame": revised_vanishing,
            "planes": revised_planes,
            "topology": revised_topology,
            "layout": revised_layout or {},
            "cross_sections": revised_cross_sections or {},
        }.items()
        if payload.get("artifact_id")
    }
    changed = sorted(
        key
        for key, value in output_artifact_ids.items()
        if source_artifact_ids.get(key) != value
    )
    feedback_present = bool(
        verification.get("verified_structural_line_hints")
        or constraints
        or camera_applied
    )
    geometry_complete = (
        not should_recompute_geometry
        or (
            geometry_recomputed
            and (
                "spatial_layout_hypotheses_v2" not in extensions
                or layout_recomputed
            )
        )
    )
    status = (
        "passed"
        if changed
        and geometry_complete
        and not rejected_line_refinements
        else "partial"
        if feedback_present
        else "unavailable"
    )
    report = make_envelope(
        FEEDBACK_SCHEMA_VERSION,
        request_id,
        images,
        status,
        verification.get("confidence"),
        producer,
        {
            "assessment_verification_artifact_id": verification.get(
                "artifact_id"
            ),
            "source_artifact_ids": source_artifact_ids,
            "output_artifact_ids": output_artifact_ids,
            "changed_artifacts": changed,
            "line_refinements": line_refinements,
            "rejected_line_refinements": rejected_line_refinements,
            "surface_region_constraints": [
                {
                    "image_id": image_id,
                    "surface_role": role,
                    **item,
                }
                for image_id, roles in constraints.items()
                for role, items in roles.items()
                for item in items
            ],
            "camera_selections": camera_selections,
            "stages": stages,
            "hard_gate_policy": {
                "model_segments_are_search_windows_not_geometry": True,
                "line_promotion_requires_rgb_semantic_support": True,
                "surface_roles_require_existing_semantic_support": True,
                "camera_must_be_existing_hypothesis": True,
                "metric_scale_unchanged_by_semantic_feedback": True,
            },
        },
        warnings=[
            *(
                ["some_semantic_line_feedback_rejected"]
                if rejected_line_refinements
                else []
            ),
            *(
                ["no_semantic_feedback_artifact_changed"]
                if feedback_present and not changed
                else []
            ),
        ],
        failure_reasons=(
            ["no_verified_semantic_feedback"]
            if not feedback_present
            else []
        ),
    )
    validate_semantic_feedback_recomputation(report)
    return {
        "camera": revised_camera,
        "lines": revised_lines,
        "vanishing_frame": revised_vanishing,
        "planes": revised_planes,
        "topology": revised_topology,
        "relative_dimensions": relative_dimensions,
        "layout": revised_layout,
        "cross_sections": revised_cross_sections,
        "report": report,
        "artifact_root": work_root,
        "geometry_recomputed": geometry_recomputed,
        "layout_recomputed": layout_recomputed,
    }
