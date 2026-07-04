#!/usr/bin/env python3
"""Auditable semantic-boundary-constrained OpenCV LSD validation for V2-lite."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_layout_runner import DEFAULT_MODEL_DIR, read_bgr_image, sha256_file, verify_saved_artifacts


STRUCTURAL_LABELS = {"wall": 0, "floor": 3, "ceiling": 5}
BOUNDARY_NAMES = ("ceiling_wall", "floor_wall")
DEFAULT_BAND_RADIUS_PX = 96
DEFAULT_MIN_BAND_SUPPORT = 0.45
DEFAULT_MIN_DEPTH_VALID_RATIO = 0.80
DEFAULT_MIN_LINE_LENGTH_RATIO = 0.05
DEFAULT_SAMPLE_COUNT = 96


class V2LiteValidationError(RuntimeError):
    """Failure with evidence suitable for the failure-only output contract."""

    def __init__(self, message: str, diagnostics: Optional[Mapping[str, Any]] = None) -> None:
        super().__init__(message)
        self.diagnostics = dict(diagnostics or {})


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def line_length(line: Sequence[float]) -> float:
    return float(math.hypot(float(line[2]) - float(line[0]), float(line[3]) - float(line[1])))


def sample_line(line: Sequence[float], sample_count: int = DEFAULT_SAMPLE_COUNT) -> Tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = (float(value) for value in line)
    return np.linspace(x1, x2, sample_count), np.linspace(y1, y2, sample_count)


def build_semantic_boundary_bands(labels: np.ndarray, radius_px: int = DEFAULT_BAND_RADIUS_PX) -> Dict[str, np.ndarray]:
    """Create a conservative full-resolution tolerance band for each surface pair."""
    if labels.ndim != 2:
        raise ValueError("semantic_labels_not_2d")
    if radius_px <= 0:
        raise ValueError("invalid_boundary_band_radius")

    def distance_to(label: int) -> np.ndarray:
        return cv2.distanceTransform((labels != label).astype(np.uint8), cv2.DIST_L2, 5)

    wall_distance = distance_to(STRUCTURAL_LABELS["wall"])
    ceiling_distance = distance_to(STRUCTURAL_LABELS["ceiling"])
    floor_distance = distance_to(STRUCTURAL_LABELS["floor"])
    return {
        "ceiling_wall": (ceiling_distance <= radius_px) & (wall_distance <= radius_px),
        "floor_wall": (floor_distance <= radius_px) & (wall_distance <= radius_px),
    }


def line_boundary_support(line: Sequence[float], bands: Mapping[str, np.ndarray], sample_count: int = DEFAULT_SAMPLE_COUNT) -> Tuple[str, float, Dict[str, float]]:
    xs, ys = sample_line(line, sample_count)
    supports: Dict[str, float] = {}
    for name, band in bands.items():
        xi = np.clip(np.rint(xs).astype(np.int32), 0, band.shape[1] - 1)
        yi = np.clip(np.rint(ys).astype(np.int32), 0, band.shape[0] - 1)
        supports[name] = float(np.mean(band[yi, xi]))
    boundary = max(supports, key=supports.get)
    return boundary, supports[boundary], supports


def line_depth_neighborhood_valid_ratio(line: Sequence[float], depth: np.ndarray, sample_count: int = DEFAULT_SAMPLE_COUNT, radius_px: int = 3) -> float:
    """Check that depth evidence exists around a line without requiring continuity across it."""
    x1, y1, x2, y2 = (float(value) for value in line)
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return 0.0
    normal_x, normal_y = -dy / length, dx / length
    xs, ys = sample_line(line, sample_count)
    values: List[np.ndarray] = []
    for offset in (-radius_px, 0, radius_px):
        xi = np.clip(np.rint(xs + normal_x * offset).astype(np.int32), 0, depth.shape[1] - 1)
        yi = np.clip(np.rint(ys + normal_y * offset).astype(np.int32), 0, depth.shape[0] - 1)
        values.append(depth[yi, xi])
    samples = np.concatenate(values).astype(np.float64, copy=False)
    return float(np.mean(np.isfinite(samples) & (samples > 0.1) & (samples < 200.0)))


def _homogeneous_lines(lines: np.ndarray) -> np.ndarray:
    points_1 = np.c_[lines[:, 0], lines[:, 1], np.ones(len(lines))]
    points_2 = np.c_[lines[:, 2], lines[:, 3], np.ones(len(lines))]
    return np.cross(points_1, points_2)


def fit_main_vanishing_point(lines: np.ndarray, distance_px: float, image_shape: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """Deterministic RANSAC over accepted semantic-boundary LSD candidates."""
    if len(lines) < 3:
        return {
            "method": "deterministic_ransac_from_opencv_lsd_lines",
            "main_vp": None,
            "inlier_indices": [],
            "inlier_ratio": 0.0,
            "candidates_tested": 0,
        }
    homogeneous = _homogeneous_lines(lines.astype(np.float64))
    pairs = [(left, right) for left in range(len(lines)) for right in range(left + 1, len(lines))]
    if len(pairs) > 4000:
        rng = np.random.default_rng(20260621)
        pairs = [pairs[index] for index in sorted(rng.choice(len(pairs), size=4000, replace=False))]
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    tested = 0
    for left, right in pairs:
        point = np.cross(homogeneous[left], homogeneous[right])
        if abs(point[2]) < 1e-7:
            continue
        point /= point[2]
        if image_shape is not None:
            height, width = image_shape
            center = np.array([width / 2.0, height / 2.0])
            if float(np.linalg.norm(point[:2] - center)) > math.hypot(width, height):
                continue
        distances = np.abs(homogeneous @ point) / np.maximum(np.linalg.norm(homogeneous[:, :2], axis=1), 1e-8)
        inliers = np.flatnonzero(distances <= distance_px)
        residual = float(np.mean(distances[inliers])) if len(inliers) else float("inf")
        tested += 1
        if best is None or len(inliers) > len(best[1]) or (len(inliers) == len(best[1]) and residual < best[2]):
            best = (point, inliers, residual)
    if best is None or len(best[1]) < 3:
        return {
            "method": "deterministic_ransac_from_opencv_lsd_lines",
            "main_vp": None,
            "inlier_indices": [],
            "inlier_ratio": 0.0,
            "candidates_tested": tested,
        }
    return {
        "method": "deterministic_ransac_from_opencv_lsd_lines",
        "main_vp": [round(float(best[0][0]), 6), round(float(best[0][1]), 6)],
        "inlier_indices": [int(index) for index in best[1]],
        "inlier_ratio": round(float(len(best[1]) / len(lines)), 8),
        "mean_inlier_distance_px": round(float(best[2]), 8),
        "candidates_tested": tested,
    }


def detect_lsd_lines(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    detected = detector.detect(gray)[0]
    if detected is None:
        return np.empty((0, 4), dtype=np.float32)
    return np.asarray(detected, dtype=np.float32).reshape(-1, 4)


def _line_record(index: int, line: np.ndarray, bands: Mapping[str, np.ndarray], depth: np.ndarray, min_length_px: float, min_band_support: float, min_depth_valid_ratio: float) -> Dict[str, Any]:
    boundary, support, supports = line_boundary_support(line, bands)
    depth_valid_ratio = line_depth_neighborhood_valid_ratio(line, depth)
    length = line_length(line)
    reasons: List[str] = []
    if length < min_length_px:
        reasons.append("line_too_short")
    if support < min_band_support:
        reasons.append("outside_semantic_boundary_band")
    if depth_valid_ratio < min_depth_valid_ratio:
        reasons.append("depth_neighborhood_invalid")
    return {
        "raw_index": int(index),
        "endpoints": [[round(float(line[0]), 5), round(float(line[1]), 5)], [round(float(line[2]), 5), round(float(line[3]), 5)]],
        "length_px": round(length, 5),
        "semantic_boundary": boundary,
        "semantic_band_support": round(support, 8),
        "semantic_band_supports": {name: round(value, 8) for name, value in supports.items()},
        "depth_neighborhood_valid_ratio": round(depth_valid_ratio, 8),
        "rejection_reasons": reasons,
    }


def _same_physical_line(first: Sequence[float], second: Sequence[float], angle_degrees: float = 3.0, collinear_distance_px: float = 16.0, minimum_overlap_ratio: float = 0.65) -> bool:
    """Identify duplicated LSD fragments of the same visible image edge."""
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    first_direction = first_array[2:] - first_array[:2]
    first_length = float(np.linalg.norm(first_direction))
    second_length = line_length(second_array)
    if first_length < 1e-6 or second_length < 1e-6:
        return False
    first_direction /= first_length
    second_direction = (second_array[2:] - second_array[:2]) / second_length
    if abs(float(np.dot(first_direction, second_direction))) < math.cos(math.radians(angle_degrees)):
        return False
    normal = np.array([-first_direction[1], first_direction[0]])
    second_points = (second_array[:2], second_array[2:])
    if max(abs(float(np.dot(point - first_array[:2], normal))) for point in second_points) > collinear_distance_px:
        return False
    second_projection = [float(np.dot(point - first_array[:2], first_direction)) for point in second_points]
    first_interval = (0.0, first_length)
    second_interval = (min(second_projection), max(second_projection))
    overlap = max(0.0, min(first_interval[1], second_interval[1]) - max(first_interval[0], second_interval[0]))
    return overlap / min(first_length, second_length) >= minimum_overlap_ratio


def deduplicate_lsd_records(records: Sequence[Dict[str, Any]], raw_lines: np.ndarray) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Keep one longest representative per overlapping physical edge before VP fitting."""
    representatives: List[Dict[str, Any]] = []
    duplicates: List[Dict[str, Any]] = []
    for record in sorted(records, key=lambda item: item["length_px"], reverse=True):
        line = raw_lines[record["raw_index"]]
        duplicate_of = next(
            (
                representative
                for representative in representatives
                if record["semantic_boundary"] == representative["semantic_boundary"]
                and _same_physical_line(line, raw_lines[representative["raw_index"]])
            ),
            None,
        )
        if duplicate_of is None:
            representatives.append(record)
            continue
        record["rejection_reasons"].append("duplicate_collinear_lsd_segment")
        record["duplicate_of_raw_index"] = duplicate_of["raw_index"]
        duplicates.append(record)
    representatives.sort(key=lambda item: item["raw_index"])
    duplicates.sort(key=lambda item: item["raw_index"])
    return representatives, duplicates


def evaluate_lsd_lines(raw_lines: np.ndarray, bands: Mapping[str, np.ndarray], depth: np.ndarray, min_line_length_ratio: float = DEFAULT_MIN_LINE_LENGTH_RATIO, min_band_support: float = DEFAULT_MIN_BAND_SUPPORT, min_depth_valid_ratio: float = DEFAULT_MIN_DEPTH_VALID_RATIO) -> Dict[str, Any]:
    if raw_lines.ndim != 2 or raw_lines.shape[1] != 4:
        raise ValueError("invalid_raw_lsd_lines_shape")
    diagonal = float(math.hypot(depth.shape[0], depth.shape[1]))
    min_length_px = diagonal * min_line_length_ratio
    records = [
        _line_record(index, line, bands, depth, min_length_px, min_band_support, min_depth_valid_ratio)
        for index, line in enumerate(raw_lines)
    ]
    pre_vp_records = [record for record in records if not record["rejection_reasons"]]
    vp_representatives, duplicate_records = deduplicate_lsd_records(pre_vp_records, raw_lines)
    pre_vp_lines = np.asarray(
        [raw_lines[record["raw_index"]] for record in vp_representatives], dtype=np.float32
    ).reshape(-1, 4) if vp_representatives else np.empty((0, 4), dtype=np.float32)
    vp = fit_main_vanishing_point(pre_vp_lines, distance_px=max(4.0, diagonal * 0.001), image_shape=depth.shape)
    inlier_indices = set(vp["inlier_indices"])
    for pre_vp_index, record in enumerate(vp_representatives):
        record["main_vp_inlier"] = pre_vp_index in inlier_indices
        if vp["main_vp"] is None:
            record["rejection_reasons"].append("no_stable_vanishing_point_cluster")
        elif pre_vp_index not in inlier_indices:
            record["rejection_reasons"].append("not_main_vanishing_point_inlier")
    accepted = [record for record in records if not record["rejection_reasons"]]
    rejected = [record for record in records if record["rejection_reasons"]]
    accepted_boundaries = {record["semantic_boundary"] for record in accepted}
    return {
        "records": records,
        "accepted": accepted,
        "rejected": rejected,
        "vp_representatives": vp_representatives,
        "duplicate_records": duplicate_records,
        "vanishing_point": vp,
        "thresholds": {
            "minimum_length_px": round(min_length_px, 6),
            "minimum_band_support": min_band_support,
            "minimum_depth_neighborhood_valid_ratio": min_depth_valid_ratio,
        },
        "accepted_boundaries": sorted(accepted_boundaries),
    }


def draw_boundary_bands(image: np.ndarray, bands: Mapping[str, np.ndarray]) -> np.ndarray:
    layer = image.copy()
    layer[bands["ceiling_wall"]] = (0, 220, 220)
    layer[bands["floor_wall"]] = (255, 180, 0)
    return cv2.addWeighted(image, 0.62, layer, 0.38, 0.0)


def _draw_records(image: np.ndarray, records: Iterable[Mapping[str, Any]], color: Tuple[int, int, int], thickness: int) -> np.ndarray:
    canvas = image.copy()
    for record in records:
        p1, p2 = record["endpoints"]
        cv2.line(canvas, tuple(map(int, map(round, p1))), tuple(map(int, map(round, p2))), color, thickness, cv2.LINE_AA)
    return canvas


def draw_vanishing_point(image: np.ndarray, accepted: Iterable[Mapping[str, Any]], vp: Mapping[str, Any]) -> np.ndarray:
    canvas = _draw_records(image, accepted, (0, 0, 255), 5)
    point = vp.get("main_vp")
    if point is not None:
        x, y = map(int, map(round, point))
        if -2000 <= x <= image.shape[1] + 2000 and -2000 <= y <= image.shape[0] + 2000:
            cv2.circle(canvas, (x, y), 16, (255, 0, 255), -1, cv2.LINE_AA)
            cv2.putText(canvas, "VP", (x + 20, y - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 255), 2, cv2.LINE_AA)
    return canvas


def make_artifact_manifest(run_dir: Path, inputs: Mapping[str, str]) -> Dict[str, Any]:
    artifacts: Dict[str, Dict[str, Any]] = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            artifacts[str(path.relative_to(run_dir))] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {
        "schema_version": "spatial_boundary_v2_lite.artifact_manifest.v1",
        "created_at": utc_now(),
        "inputs": dict(inputs),
        "artifacts": artifacts,
    }


def validate_artifact_manifest(run_dir: Path) -> Dict[str, Any]:
    manifest_path = run_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("v2_lite_artifact_manifest_not_found")
    manifest = read_json(manifest_path)
    for relative_path, details in manifest.get("artifacts", {}).items():
        path = run_dir / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"artifact_not_found:{relative_path}")
        if sha256_file(path) != details.get("sha256"):
            raise ValueError(f"artifact_sha256_mismatch:{relative_path}")
    return manifest


def _validate_inputs(image_path: Path, semantic_run_dir: Path, depth_path: Path, model_dir: Path, replay_semantic: bool) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    if not image_path.is_file():
        raise FileNotFoundError(f"image_not_found:{image_path}")
    if not depth_path.is_file():
        raise FileNotFoundError(f"depth_not_found:{depth_path}")
    semantic_verification = verify_saved_artifacts(semantic_run_dir, model_dir, replay=replay_semantic)
    semantic_result = read_json(semantic_run_dir / "semantic_layout.json")
    if Path(semantic_result["input"]["path"]).resolve() != image_path.resolve():
        raise ValueError("semantic_image_path_mismatch")
    if semantic_result["input"]["sha256"] != sha256_file(image_path):
        raise ValueError("semantic_image_sha256_mismatch")
    image = read_bgr_image(image_path)
    labels = np.load(semantic_run_dir / "semantic_layout.labels.npy").astype(np.uint8, copy=False)
    depth = np.load(depth_path).astype(np.float32, copy=False)
    if labels.shape != image.shape[:2]:
        raise ValueError("semantic_labels_shape_mismatch")
    if depth.shape != image.shape[:2]:
        raise ValueError("depth_shape_mismatch")
    if not all(np.any(labels == label_id) for label_id in STRUCTURAL_LABELS.values()):
        raise ValueError("semantic_required_surface_missing")
    if float(np.mean(np.isfinite(depth) & (depth > 0.1) & (depth < 200.0))) < 0.20:
        raise ValueError("depth_not_enough_valid_values")
    return image, labels, depth, semantic_verification


def _raw_line_json(raw_lines: np.ndarray) -> Dict[str, Any]:
    return {
        "line_source": "cv2.createLineSegmentDetector",
        "opencv_version": cv2.__version__,
        "line_count": int(len(raw_lines)),
        "lines": [
            {
                "raw_index": int(index),
                "endpoints": [[round(float(line[0]), 5), round(float(line[1]), 5)], [round(float(line[2]), 5), round(float(line[3]), 5)]],
            }
            for index, line in enumerate(raw_lines)
        ],
    }


def _report_payload(image_path: Path, semantic_run_dir: Path, depth_path: Path, output_dir: Path, semantic_verification: Mapping[str, Any], evaluation: Mapping[str, Any], band_radius_px: int) -> Dict[str, Any]:
    accepted = evaluation["accepted"]
    accepted_by_boundary = {name: sum(record["semantic_boundary"] == name for record in accepted) for name in BOUNDARY_NAMES}
    has_required_boundaries = all(accepted_by_boundary[name] >= 1 for name in BOUNDARY_NAMES)
    has_stable_vp = evaluation["vanishing_point"]["main_vp"] is not None
    success = bool(has_required_boundaries and has_stable_vp)
    return {
        "success": success,
        "schema_version": "spatial_boundary_v2_lite.v1",
        "input": {
            "image_path": str(image_path.resolve()),
            "image_sha256": sha256_file(image_path),
            "semantic_run_dir": str(semantic_run_dir.resolve()),
            "semantic_labels_sha256": sha256_file(semantic_run_dir / "semantic_layout.labels.npy"),
            "depth_path": str(depth_path.resolve()),
            "depth_sha256": sha256_file(depth_path),
        },
        "semantic_verification": dict(semantic_verification),
        "line_source": {"name": "cv2.createLineSegmentDetector", "opencv_version": cv2.__version__, "real_execution": True},
        "configuration": {
            "boundary_band_radius_px": band_radius_px,
            "minimum_line_length_ratio": DEFAULT_MIN_LINE_LENGTH_RATIO,
            "minimum_band_support": DEFAULT_MIN_BAND_SUPPORT,
            "minimum_depth_neighborhood_valid_ratio": DEFAULT_MIN_DEPTH_VALID_RATIO,
            "line_sample_count": DEFAULT_SAMPLE_COUNT,
        },
        "counts": {
            "raw_lsd_lines": len(evaluation["records"]),
            "accepted_lines": len(accepted),
            "rejected_lines": len(evaluation["rejected"]),
            "vp_representative_lines": len(evaluation["vp_representatives"]),
            "duplicate_collinear_lines": len(evaluation["duplicate_records"]),
            "accepted_by_boundary": accepted_by_boundary,
        },
        "vanishing_point": evaluation["vanishing_point"],
        "automatic_acceptance": {
            "has_ceiling_wall_line": accepted_by_boundary["ceiling_wall"] >= 1,
            "has_floor_wall_line": accepted_by_boundary["floor_wall"] >= 1,
            "has_stable_vanishing_point": has_stable_vp,
            "passed": success,
        },
        "manual_acceptance_required": [
            "accepted red lines visibly follow ceiling-wall or floor-wall intersections",
            "accepted red lines do not represent signs, lights, people, or seats",
        ],
        "next_stage": "manual_red_line_review" if success else "no_usable_v2_lite_frame",
        "output_dir": str(output_dir.resolve()),
    }


def run_v2_lite_validation(image_path: Path, semantic_run_dir: Path, depth_path: Path, output_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR, band_radius_px: int = DEFAULT_BAND_RADIUS_PX, replay_semantic: bool = True) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    try:
        started_at = utc_now()
        image, labels, depth, semantic_verification = _validate_inputs(
            image_path, semantic_run_dir, depth_path, model_dir, replay_semantic
        )
        bands = build_semantic_boundary_bands(labels, band_radius_px)
        raw_lines = detect_lsd_lines(image)
        if len(raw_lines) == 0:
            raise RuntimeError("opencv_lsd_detected_no_lines")
        evaluation = evaluate_lsd_lines(raw_lines, bands, depth)
        report = _report_payload(
            image_path, semantic_run_dir, depth_path, output_dir, semantic_verification, evaluation, band_radius_px
        )
        if not report["success"]:
            raise V2LiteValidationError(
                "no_usable_v2_lite_frame",
                {
                    "raw_lsd_lines": len(evaluation["records"]),
                    "accepted_lines_before_boundary_acceptance": len(evaluation["accepted"]),
                    "vp_representative_lines": len(evaluation["vp_representatives"]),
                    "duplicate_collinear_lines": len(evaluation["duplicate_records"]),
                    "accepted_by_boundary": report["counts"]["accepted_by_boundary"],
                    "vanishing_point": evaluation["vanishing_point"],
                    "automatic_acceptance": report["automatic_acceptance"],
                },
            )

        np.save(staging_dir / "v2_lite.raw_lsd_lines.npy", raw_lines)
        write_json(staging_dir / "v2_lite.raw_lsd_lines.json", _raw_line_json(raw_lines))
        write_json(staging_dir / "v2_lite.candidate_lines.json", {"candidates": evaluation["records"]})
        write_json(staging_dir / "v2_lite.accepted_lines.json", {"accepted_lines": evaluation["accepted"]})
        write_json(staging_dir / "v2_lite.rejected_lines.json", {"rejected_lines": evaluation["rejected"]})
        write_json(staging_dir / "v2_lite.vanishing_point.json", evaluation["vanishing_point"])
        save_image(staging_dir / "v2_lite.semantic_boundary_bands.png", draw_boundary_bands(image, bands))
        save_image(staging_dir / "v2_lite.raw_lsd_candidates.png", _draw_records(image, evaluation["records"], (0, 210, 255), 1))
        accepted_overlay = _draw_records(draw_boundary_bands(image, bands), evaluation["accepted"], (0, 0, 255), 5)
        save_image(staging_dir / "v2_lite.accepted_structure_lines.png", accepted_overlay)
        save_image(staging_dir / "v2_lite.vanishing_point.png", draw_vanishing_point(draw_boundary_bands(image, bands), evaluation["accepted"], evaluation["vanishing_point"]))
        execution = {
            "schema_version": "spatial_boundary_v2_lite.execution.v1",
            "started_at": started_at,
            "finished_at": utc_now(),
            "image_sha256": sha256_file(image_path),
            "semantic_replay": semantic_verification,
            "opencv_version": cv2.__version__,
            "raw_lsd_line_count": int(len(raw_lines)),
            "accepted_line_count": len(evaluation["accepted"]),
            "source_file_sha256": sha256_file(Path(__file__)),
        }
        write_json(staging_dir / "v2_lite.execution.json", execution)
        (staging_dir / "v2_lite.execution.log").write_text(
            "\n".join([
                f"{started_at} start v2-lite validation",
                "line_source=cv2.createLineSegmentDetector",
                f"{utc_now()} semantic replay passed={semantic_verification['replay_performed']}",
                f"{utc_now()} lsd raw_lines={len(raw_lines)} accepted_lines={len(evaluation['accepted'])}",
            ]) + "\n",
            encoding="utf-8",
        )
        write_json(staging_dir / "v2_lite_report.json", report)
        inputs = {
            "image_sha256": sha256_file(image_path),
            "semantic_artifact_manifest_sha256": sha256_file(semantic_run_dir / "artifact_manifest.json"),
            "semantic_labels_sha256": sha256_file(semantic_run_dir / "semantic_layout.labels.npy"),
            "depth_sha256": sha256_file(depth_path),
            "source_file_sha256": sha256_file(Path(__file__)),
        }
        write_json(staging_dir / "artifact_manifest.json", make_artifact_manifest(staging_dir, inputs))
        os.replace(staging_dir, output_dir)
        return report
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def write_failure(output_dir: Path, error: Exception) -> None:
    if output_dir.exists():
        return
    output_dir.mkdir(parents=True, exist_ok=False)
    payload: Dict[str, Any] = {
        "success": False,
        "failure_reasons": ["v2_lite_validation_failed"],
        "error": str(error),
        "line_source": "cv2.createLineSegmentDetector",
        "success_artifacts_written": False,
    }
    if isinstance(error, V2LiteValidationError):
        payload["diagnostics"] = error.diagnostics
    write_json(output_dir / "v2_lite.failure.json", payload)


def verify_v2_lite_validation(run_dir: Path, semantic_run_dir: Path, depth_path: Path, model_dir: Path = DEFAULT_MODEL_DIR, replay_semantic: bool = True) -> Dict[str, Any]:
    manifest = validate_artifact_manifest(run_dir)
    report = read_json(run_dir / "v2_lite_report.json")
    if not report.get("success"):
        raise ValueError("v2_lite_report_not_successful")
    image_path = Path(report["input"]["image_path"])
    if sha256_file(image_path) != manifest["inputs"].get("image_sha256"):
        raise ValueError("input_image_sha256_mismatch")
    if sha256_file(depth_path) != manifest["inputs"].get("depth_sha256"):
        raise ValueError("depth_sha256_mismatch")
    if sha256_file(semantic_run_dir / "semantic_layout.labels.npy") != manifest["inputs"].get("semantic_labels_sha256"):
        raise ValueError("semantic_labels_sha256_mismatch")
    image, labels, depth, semantic_verification = _validate_inputs(
        image_path, semantic_run_dir, depth_path, model_dir, replay_semantic
    )
    raw_saved = np.load(run_dir / "v2_lite.raw_lsd_lines.npy")
    raw_replayed = detect_lsd_lines(image)
    if not np.array_equal(raw_saved, raw_replayed):
        raise ValueError("opencv_lsd_replay_raw_lines_mismatch")
    bands = build_semantic_boundary_bands(labels, int(report["configuration"]["boundary_band_radius_px"]))
    replayed = evaluate_lsd_lines(raw_replayed, bands, depth)
    saved_candidates = read_json(run_dir / "v2_lite.candidate_lines.json")["candidates"]
    saved_accepted = read_json(run_dir / "v2_lite.accepted_lines.json")["accepted_lines"]
    saved_rejected = read_json(run_dir / "v2_lite.rejected_lines.json")["rejected_lines"]
    saved_vp = read_json(run_dir / "v2_lite.vanishing_point.json")
    if saved_candidates != replayed["records"]:
        raise ValueError("opencv_lsd_replay_candidates_mismatch")
    if saved_accepted != replayed["accepted"] or saved_rejected != replayed["rejected"]:
        raise ValueError("opencv_lsd_replay_selection_mismatch")
    if saved_vp != replayed["vanishing_point"]:
        raise ValueError("opencv_lsd_replay_vp_mismatch")
    return {
        "success": True,
        "run_dir": str(run_dir.resolve()),
        "artifact_count": len(manifest.get("artifacts", {})),
        "semantic_replay_performed": semantic_verification["replay_performed"],
        "opencv_lsd_replay_performed": True,
    }
