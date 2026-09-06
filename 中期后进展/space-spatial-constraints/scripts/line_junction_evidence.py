#!/usr/bin/env python3
"""Semantic-constrained line, junction, and vanishing-frame evidence."""

from __future__ import annotations

import itertools
import math
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from acquisition_artifacts import file_reference, make_envelope


STRUCTURAL_LABELS = {
    "wall": 0,
    "floor": 3,
    "ceiling": 5,
    "windowpane": 147,
}
ROLE_SURFACES = {
    "floor_wall": ("floor", "wall_or_glass"),
    "ceiling_wall": ("ceiling", "wall_or_glass"),
}


def _line_length(endpoints: Sequence[Sequence[float]]) -> float:
    first, second = (np.asarray(value, dtype=np.float64) for value in endpoints)
    return float(np.linalg.norm(second - first))


def _homogeneous_line(endpoints: Sequence[Sequence[float]]) -> np.ndarray:
    first = np.asarray([*endpoints[0], 1.0], dtype=np.float64)
    second = np.asarray([*endpoints[1], 1.0], dtype=np.float64)
    line = np.cross(first, second)
    norm = float(np.linalg.norm(line[:2]))
    if norm <= 1e-9:
        raise ValueError("degenerate_line")
    return line / norm


def _boundary_bands(labels: np.ndarray, radius: int) -> Dict[str, np.ndarray]:
    kernel_size = max(3, radius * 2 + 1)
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    wall = (
        (labels == STRUCTURAL_LABELS["wall"])
        | (labels == STRUCTURAL_LABELS["windowpane"])
    ).astype(np.uint8)
    floor = (labels == STRUCTURAL_LABELS["floor"]).astype(np.uint8)
    ceiling = (labels == STRUCTURAL_LABELS["ceiling"]).astype(np.uint8)
    return {
        "floor_wall": (
            (floor.astype(bool) & cv2.dilate(wall, kernel).astype(bool))
            | (wall.astype(bool) & cv2.dilate(floor, kernel).astype(bool))
        ),
        "ceiling_wall": (
            (ceiling.astype(bool) & cv2.dilate(wall, kernel).astype(bool))
            | (wall.astype(bool) & cv2.dilate(ceiling, kernel).astype(bool))
        ),
    }


def _sample_support(
    endpoints: Sequence[Sequence[float]],
    bands: Mapping[str, np.ndarray],
    count: int = 96,
) -> Tuple[Optional[str], float, Dict[str, float]]:
    first, second = (np.asarray(value, dtype=np.float64) for value in endpoints)
    sample = np.linspace(0.0, 1.0, count)
    points = first[None, :] + (second - first)[None, :] * sample[:, None]
    height, width = next(iter(bands.values())).shape
    xs = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, width - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, height - 1)
    scores = {name: float(np.mean(mask[ys, xs])) for name, mask in bands.items()}
    if not scores:
        return None, 0.0, {}
    role = max(scores, key=scores.get)
    return role, scores[role], scores


def detect_lsd_candidates(
    image_path: Path,
    labels_path: Optional[Path],
    image_id: str,
    min_length_ratio: float = 0.06,
    minimum_semantic_support: float = 0.30,
) -> List[Dict[str, Any]]:
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image:{image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(gray)[0]
    raw = (
        np.asarray(detected, dtype=np.float64).reshape((-1, 4))
        if detected is not None
        else np.empty((0, 4), dtype=np.float64)
    )
    diagonal = float(math.hypot(image.shape[1], image.shape[0]))
    bands = None
    if labels_path is not None and labels_path.is_file():
        labels = np.load(labels_path)
        if labels.shape == image.shape[:2]:
            bands = _boundary_bands(labels, max(2, int(round(diagonal * 0.003))))

    records = []
    for index, line in enumerate(raw):
        endpoints = [
            [
                float(np.clip(line[0], 0.0, image.shape[1])),
                float(np.clip(line[1], 0.0, image.shape[0])),
            ],
            [
                float(np.clip(line[2], 0.0, image.shape[1])),
                float(np.clip(line[3], 0.0, image.shape[0])),
            ],
        ]
        length = _line_length(endpoints)
        if length < min_length_ratio * diagonal:
            continue
        role, support, supports = (
            _sample_support(endpoints, bands)
            if bands is not None
            else (None, 0.0, {})
        )
        accepted = role is not None and support >= minimum_semantic_support
        reasons = [] if accepted else ["outside_semantic_boundary_band"]
        records.append(
            {
                "line_id": f"{image_id}-lsd-{index:04d}",
                "image_id": image_id,
                "endpoints_px": endpoints,
                "image_width": int(image.shape[1]),
                "image_height": int(image.shape[0]),
                "role": role or "unclassified_directional",
                "structural_class": "surface_contact" if accepted else "unknown",
                "source": "rgb_lsd",
                "supporting_semantic_classes": list(ROLE_SURFACES.get(role, ())),
                "depth_support": None,
                "occlusion_inferred": False,
                "observed_segments": [endpoints],
                "inferred_segments": [],
                "inlier_count": None,
                "fit_residual_px": None,
                "confidence": round(min(0.75, 0.25 + 0.6 * support), 6),
                "status": "passed" if accepted else "partial",
                "rejection_reasons": reasons,
                "semantic_band_support": round(support, 6),
                "semantic_band_supports": {
                    key: round(value, 6) for key, value in supports.items()
                },
            }
        )
    return records


def detect_deeplsd_candidates(
    image_path: Path,
    labels_path: Optional[Path],
    depth_path: Optional[Path],
    image_id: str,
    deeplsd_root: Optional[Path],
    weights_dir: Optional[Path],
    max_long_side: int = 1600,
    min_length_ratio: float = 0.06,
    minimum_semantic_support: float = 0.30,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    if (
        deeplsd_root is None
        or weights_dir is None
        or not deeplsd_root.is_dir()
        or not weights_dir.is_dir()
    ):
        return [], ["deeplsd_runtime_or_weights_unavailable"]
    root_value = str(deeplsd_root)
    if root_value not in sys.path:
        sys.path.insert(0, root_value)
    try:
        from deeplsd_selection import (
            CHECKPOINTS,
            lines_to_original,
            run_deeplsd_forward,
            validate_model_manifest,
        )

        validate_model_manifest(weights_dir)
        image = cv2.imdecode(
            np.fromfile(str(image_path), dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise ValueError(f"failed_to_read_image:{image_path}")
        labels = (
            np.load(labels_path)
            if labels_path is not None and labels_path.is_file()
            else None
        )
        bands = (
            _boundary_bands(
                labels,
                max(2, int(round(math.hypot(image.shape[1], image.shape[0]) * 0.003))),
            )
            if labels is not None and labels.shape == image.shape[:2]
            else None
        )
        depth = (
            np.load(depth_path)
            if depth_path is not None and depth_path.is_file()
            else None
        )
        diagonal = math.hypot(image.shape[1], image.shape[0])
        output: List[Dict[str, Any]] = []
        warnings: List[str] = []
        for checkpoint_name, filename in CHECKPOINTS.items():
            raw, runtime = run_deeplsd_forward(
                image,
                weights_dir / filename,
                max_long_side=max_long_side,
                device="cpu",
            )
            original = lines_to_original(
                raw["lines_scaled"],
                image.shape[:2],
                tuple(runtime["scaled_shape"]),
            )
            for index, values in enumerate(original):
                endpoints = [
                    [
                        float(np.clip(values[0], 0.0, image.shape[1])),
                        float(np.clip(values[1], 0.0, image.shape[0])),
                    ],
                    [
                        float(np.clip(values[2], 0.0, image.shape[1])),
                        float(np.clip(values[3], 0.0, image.shape[0])),
                    ],
                ]
                length = _line_length(endpoints)
                if length < min_length_ratio * diagonal:
                    continue
                role, support, supports = (
                    _sample_support(endpoints, bands)
                    if bands is not None
                    else (None, 0.0, {})
                )
                depth_support = _depth_support(endpoints, depth)
                accepted = (
                    role is not None
                    and support >= minimum_semantic_support
                    and depth_support >= 0.85
                )
                reasons = []
                if role is None or support < minimum_semantic_support:
                    reasons.append("outside_semantic_boundary_band")
                if depth_support < 0.85:
                    reasons.append("depth_invalid_support")
                output.append(
                    {
                        "line_id": f"{image_id}-deeplsd-{checkpoint_name}-{index:04d}",
                        "image_id": image_id,
                        "endpoints_px": endpoints,
                        "image_width": int(image.shape[1]),
                        "image_height": int(image.shape[0]),
                        "role": role or "unclassified_directional",
                        "structural_class": (
                            "surface_contact" if accepted else "unknown"
                        ),
                        "source": "rgb_deeplsd",
                        "model_id": f"deeplsd-{checkpoint_name}",
                        "supporting_semantic_classes": list(
                            ROLE_SURFACES.get(role, ())
                        ),
                        "depth_support": round(depth_support, 6),
                        "occlusion_inferred": False,
                        "observed_segments": [endpoints],
                        "inferred_segments": [],
                        "inlier_count": None,
                        "fit_residual_px": None,
                        "confidence": round(
                            min(0.80, 0.2 + 0.55 * support + 0.1 * depth_support),
                            6,
                        ),
                        "status": "passed" if accepted else "partial",
                        "rejection_reasons": reasons,
                        "semantic_band_support": round(support, 6),
                        "semantic_band_supports": {
                            key: round(value, 6)
                            for key, value in supports.items()
                        },
                    }
                )
        return output, warnings
    except Exception as exc:
        return [], [f"deeplsd_failed:{type(exc).__name__}:{exc}"]


def _depth_support(
    endpoints: Sequence[Sequence[float]],
    depth: Optional[np.ndarray],
) -> float:
    if depth is None or depth.ndim != 2:
        return 0.0
    first, second = (np.asarray(value, dtype=np.float64) for value in endpoints)
    sample = np.linspace(0.0, 1.0, 96)
    points = first[None, :] + (second - first)[None, :] * sample[:, None]
    xs = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, depth.shape[1] - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, depth.shape[0] - 1)
    return float(np.mean(np.isfinite(depth[ys, xs])))


def legacy_semantic_lines(
    lines_path: Optional[Path],
    image_id: str,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    if lines_path is None or not lines_path.is_file():
        return []
    import json

    value = json.loads(lines_path.read_text(encoding="utf-8"))
    output = []
    for index, item in enumerate(value.get("lines", [])):
        endpoints = item.get("image_endpoints")
        if not isinstance(endpoints, list) or len(endpoints) != 2:
            continue
        evidence = item.get("evidence") or {}
        status = "passed" if item.get("status") == "accepted" else "partial"
        output.append(
            {
                "line_id": f"{image_id}-semantic-{item.get('id', index)}",
                "legacy_line_id": item.get("id"),
                "image_id": image_id,
                "endpoints_px": endpoints,
                "image_width": width,
                "image_height": height,
                "role": item.get("boundary_kind", "unknown"),
                "structural_class": (
                    "plane_intersection"
                    if item.get("boundary_kind")
                    in {"floor_wall", "ceiling_wall"}
                    else "surface_contact"
                ),
                "side": item.get("side"),
                "source": "semantic_depth_fused",
                "supporting_semantic_classes": list(
                    ROLE_SURFACES.get(item.get("boundary_kind"), ())
                ),
                "depth_support": evidence.get("semantic_depth_support_score"),
                "occlusion_inferred": bool(item.get("occlusion_inferred")),
                "observed_segments": item.get("observed_segments", []),
                "inferred_segments": item.get("inferred_segments", []),
                "inlier_count": evidence.get("inlier_count"),
                "fit_residual_px": evidence.get("fit_residual_px"),
                "confidence": _legacy_line_confidence(item),
                "status": status,
                "rejection_reasons": item.get("rejection_reasons", []),
                "evidence": evidence,
            }
        )
    return output


def _legacy_line_confidence(item: Mapping[str, Any]) -> float:
    evidence = item.get("evidence") or {}
    contrast = float(evidence.get("boundary_contrast_score") or 0.0)
    same_surface = float(evidence.get("same_surface_score") or 1.0)
    inliers = float(evidence.get("inlier_count") or 0.0)
    value = 0.2 + 0.45 * contrast + 0.15 * (1.0 - same_surface)
    value += min(0.15, inliers / 1000.0)
    if item.get("status") != "accepted":
        value = min(value, 0.49)
    return round(float(np.clip(value, 0.0, 0.9)), 6)


def _point_line_residual(line: np.ndarray, point: np.ndarray) -> float:
    return float(abs(line @ np.asarray([point[0], point[1], 1.0])))


def estimate_vanishing_points(
    lines: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
    max_diagonal_error_ratio: float,
    maximum_points: int = 3,
) -> List[Dict[str, Any]]:
    candidates = []
    homogeneous = []
    eligible = []
    for item in lines:
        if item.get("status") != "passed":
            continue
        try:
            homogeneous.append(_homogeneous_line(item["endpoints_px"]))
            eligible.append(item)
        except (KeyError, ValueError):
            continue
    for first_index, second_index in itertools.combinations(range(len(homogeneous)), 2):
        point_h = np.cross(homogeneous[first_index], homogeneous[second_index])
        if abs(float(point_h[2])) <= 1e-9:
            continue
        point = point_h[:2] / point_h[2]
        if np.isfinite(point).all():
            candidates.append(point)

    remaining = set(range(len(homogeneous)))
    output = []
    threshold = max(1.5, math.hypot(width, height) * max_diagonal_error_ratio)
    for rank in range(1, maximum_points + 1):
        best = None
        for point in candidates:
            residuals = {
                index: _point_line_residual(homogeneous[index], point)
                for index in remaining
            }
            inliers = [index for index, residual in residuals.items() if residual <= threshold]
            if len(inliers) < 3:
                continue
            mean_residual = float(np.mean([residuals[index] for index in inliers]))
            score = (len(inliers), -mean_residual)
            if best is None or score > best[0]:
                best = (score, point, inliers, mean_residual)
        if best is None:
            break
        _, point, inliers, mean_residual = best
        output.append(
            {
                "vanishing_point_id": f"vp-{rank:02d}",
                "axis": "unclassified",
                "point_px": [round(float(point[0]), 6), round(float(point[1]), 6)],
                "image_width": width,
                "image_height": height,
                "inlier_line_ids": [eligible[index]["line_id"] for index in inliers],
                "mean_residual_px": round(mean_residual, 6),
                "normalized_residual": round(
                    mean_residual / max(math.hypot(width, height), 1.0),
                    8,
                ),
                "confidence": round(
                    min(0.9, 0.35 + 0.08 * len(inliers)),
                    6,
                ),
                "status": "passed",
            }
        )
        remaining.difference_update(inliers)
    _assign_axis_labels(output, width, height)
    return output


def _assign_axis_labels(
    vanishing_points: List[Dict[str, Any]],
    width: int,
    height: int,
) -> None:
    if not vanishing_points:
        return
    center = np.asarray([width / 2.0, height / 2.0], dtype=np.float64)
    vectors = [
        np.asarray(item["point_px"], dtype=np.float64) - center
        for item in vanishing_points
    ]
    if len(vectors) >= 3:
        vertical_index = max(
            range(len(vectors)),
            key=lambda index: abs(float(vectors[index][1]))
            / max(abs(float(vectors[index][0])), 1.0),
        )
        vanishing_points[vertical_index]["axis"] = "vertical"
        remaining = [index for index in range(len(vectors)) if index != vertical_index]
        remaining.sort(key=lambda index: float(np.linalg.norm(vectors[index])))
        vanishing_points[remaining[0]]["axis"] = "longitudinal"
        vanishing_points[remaining[1]]["axis"] = "lateral"
    else:
        nearest = min(
            range(len(vectors)),
            key=lambda index: float(np.linalg.norm(vectors[index])),
        )
        vanishing_points[nearest]["axis"] = "longitudinal"
        for index in range(len(vectors)):
            if index != nearest:
                vanishing_points[index]["axis"] = "secondary"


def detect_junctions(
    lines: Sequence[Mapping[str, Any]],
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    accepted = [item for item in lines if item.get("status") == "passed"]
    junctions = []
    diagonal = math.hypot(width, height)
    endpoint_tolerance = max(4.0, diagonal * 0.015)
    for first, second in itertools.combinations(accepted, 2):
        try:
            first_line = _homogeneous_line(first["endpoints_px"])
            second_line = _homogeneous_line(second["endpoints_px"])
        except (KeyError, ValueError):
            continue
        direction_first = np.asarray(first["endpoints_px"][1]) - np.asarray(first["endpoints_px"][0])
        direction_second = np.asarray(second["endpoints_px"][1]) - np.asarray(second["endpoints_px"][0])
        cosine = abs(
            float(direction_first @ direction_second)
            / max(float(np.linalg.norm(direction_first) * np.linalg.norm(direction_second)), 1e-8)
        )
        if cosine > math.cos(math.radians(15.0)):
            continue
        point_h = np.cross(first_line, second_line)
        if abs(float(point_h[2])) <= 1e-9:
            continue
        point = point_h[:2] / point_h[2]
        if not (-endpoint_tolerance <= point[0] <= width + endpoint_tolerance):
            continue
        if not (-endpoint_tolerance <= point[1] <= height + endpoint_tolerance):
            continue
        first_near = min(
            np.linalg.norm(point - np.asarray(endpoint))
            for endpoint in first["endpoints_px"]
        ) <= endpoint_tolerance
        second_near = min(
            np.linalg.norm(point - np.asarray(endpoint))
            for endpoint in second["endpoints_px"]
        ) <= endpoint_tolerance
        kind = "L" if first_near and second_near else "T" if first_near or second_near else "X"
        junctions.append(
            {
                "junction_id": f"{first['image_id']}-junction-{len(junctions) + 1:04d}",
                "image_id": first["image_id"],
                "type": kind,
                "point_px": [round(float(point[0]), 6), round(float(point[1]), 6)],
                "image_width": width,
                "image_height": height,
                "incident_line_ids": [first["line_id"], second["line_id"]],
                "confidence": round(0.5 + 0.25 * (1.0 - cosine), 6),
            }
        )
    return junctions


def draw_line_overlay(
    image_path: Path,
    lines: Sequence[Mapping[str, Any]],
    vanishing_points: Sequence[Mapping[str, Any]],
    output_path: Path,
) -> None:
    image = cv2.imdecode(np.fromfile(str(image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image:{image_path}")
    for item in lines:
        endpoints = item["endpoints_px"]
        color = (0, 0, 220) if item["status"] == "passed" else (0, 160, 255)
        cv2.line(
            image,
            tuple(np.rint(endpoints[0]).astype(int)),
            tuple(np.rint(endpoints[1]).astype(int)),
            color,
            2,
            cv2.LINE_AA,
        )
    for item in vanishing_points:
        x, y = item["point_px"]
        if -2000 <= x <= image.shape[1] + 2000 and -2000 <= y <= image.shape[0] + 2000:
            cv2.circle(image, (int(round(x)), int(round(y))), 8, (255, 0, 255), -1)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("line_overlay_encode_failed")
    encoded.tofile(str(output_path))


def build_line_and_vp_evidence(
    views: Sequence[Mapping[str, Any]],
    legacy_views: Mapping[str, Mapping[str, Any]],
    bundle_root: Path,
    request_id: str,
    producer: Mapping[str, Any],
    max_vp_error_ratio: float,
    detector_mode: str = "auto",
    deeplsd_root: Optional[Path] = None,
    deeplsd_weights_dir: Optional[Path] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Dict[str, Any]]]:
    line_views = []
    frame_views = []
    frame_lookup: Dict[str, Dict[str, Any]] = {}
    all_lines: List[Dict[str, Any]] = []
    all_junctions: List[Dict[str, Any]] = []
    overlays = []
    detector_warnings: List[str] = []

    for view in views:
        image_id = str(view["image_id"])
        legacy = legacy_views.get(image_id, {})
        lines_path = legacy.get("lines_path")
        labels_path = legacy.get("labels_path")
        width = int(view["normalized_width"])
        height = int(view["normalized_height"])
        semantic = legacy_semantic_lines(
            Path(lines_path) if lines_path else None,
            image_id,
            width,
            height,
        )
        lsd = (
            detect_lsd_candidates(
                Path(view["normalized_path"]),
                Path(labels_path) if labels_path else None,
                image_id,
            )
            if detector_mode in {"auto", "lsd"}
            else []
        )
        deeplsd, deep_warnings = (
            detect_deeplsd_candidates(
                Path(view["normalized_path"]),
                Path(labels_path) if labels_path else None,
                Path(legacy["depth_path"]) if legacy.get("depth_path") else None,
                image_id,
                deeplsd_root,
                deeplsd_weights_dir,
            )
            if detector_mode in {"auto", "deeplsd"}
            else ([], [])
        )
        detector_warnings.extend(f"{image_id}:{item}" for item in deep_warnings)
        lines = semantic + lsd + deeplsd
        vps = estimate_vanishing_points(
            lines,
            width,
            height,
            max_vp_error_ratio,
        )
        junctions = detect_junctions(lines, width, height)
        accepted = sum(item["status"] == "passed" for item in lines)
        line_status = "passed" if accepted >= 4 else "partial" if accepted else "unavailable"
        frame_status = (
            "passed"
            if len(vps) >= 3
            else "partial"
            if vps
            else "unavailable"
        )
        frame = {
            "image_id": image_id,
            "vanishing_frame_id": f"{image_id}-vp-frame-01",
            "method": "semantic_constrained_line_consensus",
            "vanishing_points": vps,
            "horizon_line": _horizon_line(vps),
            "manhattan_consistent": len(vps) >= 3,
            "status": frame_status,
            "failure_reasons": [] if vps else ["no_stable_vanishing_point_cluster"],
        }
        frame_lookup[image_id] = frame
        frame_views.append(frame)
        line_views.append(
            {
                "image_id": image_id,
                "status": line_status,
                "accepted_line_count": accepted,
                "line_count": len(lines),
                "junction_count": len(junctions),
            }
        )
        all_lines.extend(lines)
        all_junctions.extend(junctions)
        overlay = bundle_root / "artifacts" / "views" / image_id / "structural_edges.png"
        draw_line_overlay(Path(view["normalized_path"]), lines, vps, overlay)
        overlays.append({"image_id": image_id, **file_reference(overlay, bundle_root)})

    line_statuses = [item["status"] for item in line_views]
    line_status = (
        "passed"
        if line_statuses and all(item == "passed" for item in line_statuses)
        else "partial"
        if any(item in {"passed", "partial"} for item in line_statuses)
        else "unavailable"
    )
    line_failures = [] if line_status != "unavailable" else ["no_structural_lines"]
    line_payload = make_envelope(
        "line_junction_evidence.v1",
        request_id,
        views,
        line_status,
        round(float(np.mean([item["confidence"] for item in all_lines])), 6)
        if all_lines
        else None,
        producer,
        {
            "coordinate_system": "image_pixels_top_left",
            "views": line_views,
            "lines": all_lines,
            "junctions": all_junctions,
            "artifacts": {"structural_edges": overlays},
        },
        warnings=["rgb_lines_require_structural_support", *detector_warnings],
        failure_reasons=line_failures,
    )

    frame_statuses = [item["status"] for item in frame_views]
    frame_status = (
        "passed"
        if frame_statuses and all(item == "passed" for item in frame_statuses)
        else "partial"
        if any(item in {"passed", "partial"} for item in frame_statuses)
        else "unavailable"
    )
    frame_failures = [] if frame_status != "unavailable" else ["vanishing_frame_unavailable"]
    vp_confidences = [
        point["confidence"]
        for frame in frame_views
        for point in frame["vanishing_points"]
    ]
    frame_payload = make_envelope(
        "vanishing_frame.v1",
        request_id,
        views,
        frame_status,
        round(float(np.mean(vp_confidences)), 6) if vp_confidences else None,
        producer,
        {"frames": frame_views},
        warnings=[] if frame_status == "passed" else ["complete_manhattan_frame_unavailable"],
        failure_reasons=frame_failures,
    )
    return line_payload, frame_payload, frame_lookup


def _horizon_line(vps: Sequence[Mapping[str, Any]]) -> Optional[List[float]]:
    horizontal = [
        item
        for item in vps
        if item.get("axis") in {"longitudinal", "lateral", "secondary"}
    ]
    if len(horizontal) < 2:
        return None
    first = np.asarray([*horizontal[0]["point_px"], 1.0], dtype=np.float64)
    second = np.asarray([*horizontal[1]["point_px"], 1.0], dtype=np.float64)
    line = np.cross(first, second)
    norm = float(np.linalg.norm(line[:2]))
    if norm <= 1e-9:
        return None
    return [round(float(value), 10) for value in line / norm]
