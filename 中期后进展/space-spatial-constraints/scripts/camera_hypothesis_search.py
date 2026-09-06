#!/usr/bin/env python3
"""Joint scoring for camera and piecewise-plane hypotheses."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Sequence

import numpy as np


def camera_candidates(
    camera_evidence: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    return {
        str(candidate["camera_hypothesis_id"]): dict(candidate)
        for view in camera_evidence.get("views", [])
        for candidate in view.get("camera_hypotheses", [])
    }


def _vp_score(frame: Mapping[str, Any]) -> float:
    points = frame.get("vanishing_points") or []
    if not points:
        return 0.0
    values = []
    for point in points:
        confidence = float(point.get("confidence") or 0.0)
        residual = float(point.get("normalized_residual") or 1.0)
        values.append(confidence * math.exp(-residual / 0.01))
    return float(np.mean(values))


def _vertical_score(frame: Mapping[str, Any]) -> float:
    axes = {
        str(item.get("axis"))
        for item in frame.get("vanishing_points", [])
        if item.get("status") == "passed"
    }
    if "vertical" in axes:
        return 1.0
    if axes:
        return 0.35
    return 0.0


def _plane_scores(planes: Sequence[Mapping[str, Any]]) -> Dict[str, float]:
    if not planes:
        return {
            "normal_consistency": 0.0,
            "boundary_support": 0.0,
            "depth_residual": 0.0,
        }
    floors = [item for item in planes if item.get("semantic_role") == "floor"]
    ceilings = [item for item in planes if item.get("semantic_role") == "ceiling"]
    vertical_alignment = [
        abs(float(np.asarray(item["normal"], dtype=np.float64)[2]))
        for item in [*floors, *ceilings]
    ]
    parallelism = []
    for floor in floors:
        for ceiling in ceilings:
            parallelism.append(
                abs(
                    float(
                        np.asarray(floor["normal"], dtype=np.float64)
                        @ np.asarray(ceiling["normal"], dtype=np.float64)
                    )
                )
            )
    normal_consistency = (
        0.6 * (
            float(np.mean(vertical_alignment))
            if vertical_alignment
            else 0.0
        )
        + 0.4 * max(parallelism, default=0.0)
    )
    boundary_support = float(
        np.mean([float(item.get("confidence") or 0.0) for item in planes])
    )
    residual_scores = [
        math.exp(
            -float(item.get("mean_residual") or 1.0)
            / max(float(item.get("ransac_threshold") or 1e-4), 1e-4)
        )
        for item in planes
    ]
    return {
        "normal_consistency": float(np.clip(normal_consistency, 0.0, 1.0)),
        "boundary_support": float(np.clip(boundary_support, 0.0, 1.0)),
        "depth_residual": float(np.mean(residual_scores)),
    }


def score_camera_plane_hypothesis(
    camera: Mapping[str, Any],
    planes: Sequence[Mapping[str, Any]],
    vanishing_frame: Mapping[str, Any],
) -> Dict[str, Any]:
    plane = _plane_scores(planes)
    components = {
        "vp_consistency": _vp_score(vanishing_frame),
        "vertical_line_consistency": _vertical_score(vanishing_frame),
        "floor_ceiling_normal_consistency": plane["normal_consistency"],
        "structural_boundary_support": plane["boundary_support"],
        "depth_plane_residual": plane["depth_residual"],
        "camera_prior": float(
            (camera.get("intrinsics") or {}).get("confidence") or 0.0
        ),
    }
    score = (
        0.25 * components["vp_consistency"]
        + 0.20 * components["vertical_line_consistency"]
        + 0.20 * components["floor_ceiling_normal_consistency"]
        + 0.15 * components["structural_boundary_support"]
        + 0.10 * components["depth_plane_residual"]
        + 0.10 * components["camera_prior"]
    )
    fov = (camera.get("intrinsics") or {}).get("fov_degrees")
    interval = (
        [max(20.0, float(fov) - 5.0), min(140.0, float(fov) + 5.0)]
        if fov is not None
        else None
    )
    return {
        **dict(camera),
        "joint_score": round(float(np.clip(score, 0.0, 1.0)), 6),
        "score_components": {
            key: round(float(value), 6)
            for key, value in components.items()
        },
        "fov_interval_degrees": interval,
        "plane_count": len(planes),
        "status": "partial"
        if (camera.get("intrinsics") or {}).get("source") == "assumed_fov"
        else camera.get("status", "partial"),
    }


def rank_camera_plane_hypotheses(
    candidates: Sequence[Mapping[str, Any]],
    planes_by_camera: Mapping[str, Sequence[Mapping[str, Any]]],
    vanishing_frame: Mapping[str, Any],
) -> list[Dict[str, Any]]:
    ranked = [
        score_camera_plane_hypothesis(
            candidate,
            planes_by_camera.get(
                str(candidate["camera_hypothesis_id"]),
                [],
            ),
            vanishing_frame,
        )
        for candidate in candidates
    ]
    ranked.sort(
        key=lambda item: (
            -float(item["joint_score"]),
            str(item["camera_hypothesis_id"]),
        )
    )
    for rank, item in enumerate(ranked, 1):
        item["joint_rank"] = rank
    return ranked
