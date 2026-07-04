#!/usr/bin/env python3
"""Fit a small set of semantic, depth-supported spatial boundary rays.

This deliberately does not run RGB LSD/DeepLSD or reconstruct a point cloud.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_layout_runner import DEFAULT_MODEL_DIR, read_bgr_image, verify_saved_artifacts
from semantic_structure_line_trial import person_exclusion_mask


ROLE_PAIRS = {"ceiling_wall": "ceiling", "floor_wall": "floor"}
SIDES = ("left", "right")
NATIVE_DISTANCE_PX = 1.75
MIN_NATIVE_SPAN_PX = 10.0
MIN_INLIERS = 12


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def class_ids(model_dir: Path) -> Dict[str, int]:
    config = read_json(model_dir / "config.json")
    labels = {str(value): int(key) for key, value in config["id2label"].items()}
    required = ("wall", "floor", "ceiling", "windowpane", "person", "seat", "chair", "signboard")
    missing = [name for name in required if name not in labels]
    if missing:
        raise ValueError(f"ade20k_labels_missing:{','.join(missing)}")
    return {name: labels[name] for name in required}


def soft_probabilities(logits: np.ndarray, ids: Mapping[str, int]) -> Dict[str, np.ndarray]:
    if logits.ndim != 4 or logits.shape[0] != 1:
        raise ValueError("invalid_semantic_logits_shape")
    values = logits[0].astype(np.float32, copy=False)
    shifted = values - values.max(axis=0, keepdims=True)
    exp = np.exp(shifted)
    denominator = exp.sum(axis=0)
    return {name: exp[index] / denominator for name, index in ids.items()}


def native_depth_curvature(depth: np.ndarray, native_shape: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, float]]:
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("depth_not_finite_2d_array")
    native_height, native_width = native_shape
    resized = cv2.resize(depth.astype(np.float32, copy=False), (native_width, native_height), interpolation=cv2.INTER_AREA)
    lower, upper = np.percentile(resized, [1, 99])
    if upper <= lower:
        raise ValueError("depth_has_no_dynamic_range")
    normalized = np.clip((resized - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)
    smoothed = cv2.GaussianBlur(normalized, (0, 0), 1.0).astype(np.float32)
    curvature = np.abs(cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3))
    return curvature, {name: float(np.percentile(curvature, percentile)) for name, percentile in (("p50", 50), ("p75", 75), ("p90", 90), ("p99", 99))}


def native_exclusion_mask(image_shape: Tuple[int, int], native_shape: Tuple[int, int], probabilities: Mapping[str, np.ndarray], person_references: Path) -> np.ndarray:
    image_mask = person_exclusion_mask(person_references, image_shape)
    native_height, native_width = native_shape
    boxes = cv2.resize(image_mask.astype(np.uint8), (native_width, native_height), interpolation=cv2.INTER_NEAREST).astype(bool)
    clutter = sum(probabilities[name] for name in ("person", "seat", "chair", "signboard")) >= 0.28
    return boxes | clutter


def pair_support(probabilities: Mapping[str, np.ndarray], role: str, excluded: np.ndarray, curvature: np.ndarray, curvature_p99: float) -> np.ndarray:
    surface = probabilities[ROLE_PAIRS[role]]
    lateral = probabilities["wall"] + probabilities["windowpane"]
    near_lateral = cv2.dilate(lateral, np.ones((3, 3), dtype=np.float32))
    near_surface = cv2.dilate(surface, np.ones((3, 3), dtype=np.float32))
    semantic = np.maximum(surface * near_lateral, lateral * near_surface)
    depth = np.clip(curvature / max(curvature_p99, 1e-8), 0.0, 1.0)
    support = semantic * (0.30 + 0.70 * depth)
    support[excluded] = 0.0
    return support.astype(np.float32)


def normalize_line(line: Sequence[float]) -> np.ndarray:
    result = np.asarray(line, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("non_finite_line")
    scale = math.hypot(result[0], result[1])
    if scale < 1e-8:
        raise ValueError("degenerate_line")
    result /= scale
    if result[0] < 0 or (result[0] == 0 and result[1] < 0):
        result *= -1.0
    return result


def line_from_points(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return normalize_line(np.cross(np.r_[first, 1.0], np.r_[second, 1.0]))


def line_distances(line: np.ndarray, points: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        distances = np.abs(points @ line[:2] + line[2])
    return np.where(np.isfinite(distances), distances, np.inf)


def line_span(points: np.ndarray, line: np.ndarray) -> float:
    direction = np.array([-line[1], line[0]])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        projected = points @ direction
    if not np.isfinite(projected).all():
        return 0.0
    return float(np.percentile(projected, 95) - np.percentile(projected, 5))


def weighted_tls(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    center = np.average(points, axis=0, weights=weights)
    centered = points - center
    covariance = (centered * weights[:, None]).T @ centered / max(float(weights.sum()), 1e-8)
    _, _, vectors = np.linalg.svd(covariance)
    normal = vectors[-1]
    return normalize_line([normal[0], normal[1], -float(normal @ center)])


def fit_weighted_line(points: np.ndarray, weights: np.ndarray, seed: int) -> Optional[Dict[str, Any]]:
    if len(points) < MIN_INLIERS:
        return None
    rng = np.random.default_rng(seed)
    probabilities = weights / max(float(weights.sum()), 1e-8)
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for _ in range(1024):
        indexes = rng.choice(len(points), size=2, replace=False, p=probabilities)
        if np.linalg.norm(points[indexes[0]] - points[indexes[1]]) < 4.0:
            continue
        try:
            line = line_from_points(points[indexes[0]], points[indexes[1]])
        except ValueError:
            continue
        distances = line_distances(line, points)
        inliers = distances <= NATIVE_DISTANCE_PX
        if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], line) < MIN_NATIVE_SPAN_PX:
            continue
        score = float(weights[inliers].sum())
        if best is None or score > best[2]:
            best = (line, inliers, score)
    if best is None:
        return None
    refined = weighted_tls(points[best[1]], weights[best[1]])
    distances = line_distances(refined, points)
    inliers = distances <= NATIVE_DISTANCE_PX
    if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], refined) < MIN_NATIVE_SPAN_PX:
        return None
    return {"line": refined, "inliers": inliers, "score": float(weights[inliers].sum())}


def intersections(lines: Sequence[Mapping[str, Any]], shape: Tuple[int, int]) -> Dict[str, Any]:
    candidates: List[np.ndarray] = []
    for first, second in itertools.combinations(lines, 2):
        point = np.cross(first["line"], second["line"])
        if abs(point[2]) < 1e-7:
            continue
        point /= point[2]
        if np.linalg.norm(point[:2] - np.array([shape[1] / 2.0, shape[0] / 2.0])) <= math.hypot(*shape) * 3.0:
            candidates.append(point[:2])
    if not candidates:
        return {"accepted": False, "reason": "no_nonparallel_boundary_pairs", "point": None}
    best: Optional[Tuple[np.ndarray, List[int], float]] = None
    for point in candidates:
        distances = [float(abs(item["line"][0] * point[0] + item["line"][1] * point[1] + item["line"][2])) for item in lines]
        inliers = [index for index, distance in enumerate(distances) if distance <= NATIVE_DISTANCE_PX]
        residual = float(np.mean([distances[index] for index in inliers])) if inliers else float("inf")
        if best is None or len(inliers) > len(best[1]) or (len(inliers) == len(best[1]) and residual < best[2]):
            best = (point, inliers, residual)
    assert best is not None
    accepted = len(best[1]) >= 3 and len(best[1]) / len(lines) >= 0.5
    return {"accepted": accepted, "point": [round(float(best[0][0]), 6), round(float(best[0][1]), 6)], "inlier_indices": best[1], "mean_residual_native_px": round(best[2], 6), "reason": None if accepted else "insufficient_shared_vp_support"}


def refit_through_vp(points: np.ndarray, weights: np.ndarray, vp: np.ndarray, raw_line: np.ndarray) -> Optional[Dict[str, Any]]:
    direction = np.array([-raw_line[1], raw_line[0]])
    base_angle = math.atan2(direction[1], direction[0])
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    for angle in np.linspace(base_angle - math.radians(15), base_angle + math.radians(15), 121):
        direction = np.array([math.cos(angle), math.sin(angle)])
        line = normalize_line([-direction[1], direction[0], direction[1] * vp[0] - direction[0] * vp[1]])
        distances = line_distances(line, points)
        inliers = distances <= NATIVE_DISTANCE_PX
        if int(inliers.sum()) < MIN_INLIERS or line_span(points[inliers], line) < MIN_NATIVE_SPAN_PX:
            continue
        score = float(weights[inliers].sum())
        if best is None or score > best[2]:
            best = (line, inliers, score)
    if best is None:
        return None
    return {"line": best[0], "inliers": best[1], "score": best[2]}


def endpoints(points: np.ndarray, line: np.ndarray) -> List[List[float]]:
    direction = np.array([-line[1], line[0]])
    origin = -line[2] * line[:2]
    projection = (points - origin) @ direction
    start, end = np.percentile(projection, [5, 95])
    return [[round(float(value), 6) for value in origin + direction * start], [round(float(value), 6) for value in origin + direction * end]]


def split_occlusion_segments(native_endpoints: Sequence[Sequence[float]], excluded: np.ndarray) -> Tuple[List[List[List[float]]], List[List[List[float]]]]:
    first, second = (np.asarray(point, dtype=np.float64) for point in native_endpoints)
    samples = np.linspace(0.0, 1.0, 128)
    points = first[None, :] + (second - first)[None, :] * samples[:, None]
    xs = np.clip(np.rint(points[:, 0]).astype(np.int32), 0, excluded.shape[1] - 1)
    ys = np.clip(np.rint(points[:, 1]).astype(np.int32), 0, excluded.shape[0] - 1)
    hidden = excluded[ys, xs]
    observed: List[List[List[float]]] = []
    inferred: List[List[List[float]]] = []
    start = 0
    while start < len(hidden):
        value = bool(hidden[start])
        end = start + 1
        while end < len(hidden) and bool(hidden[end]) == value:
            end += 1
        if end - start >= 3:
            segment = [[round(float(value), 6) for value in points[start]], [round(float(value), 6) for value in points[end - 1]]]
            (inferred if value else observed).append(segment)
        start = end
    return observed, inferred


def fit_roles(probabilities: Mapping[str, np.ndarray], supports: Mapping[str, np.ndarray], excluded: np.ndarray) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    height, width = excluded.shape
    raw: List[Dict[str, Any]] = []
    grouped: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray]] = {}
    for role, support in supports.items():
        threshold = max(float(np.percentile(support[support > 0], 78)) if np.any(support > 0) else 1.0, 1e-6)
        for side in SIDES:
            region = support >= threshold
            if side == "left":
                region[:, width // 2:] = False
            else:
                region[:, :width // 2] = False
            ys, xs = np.nonzero(region)
            points = np.c_[xs.astype(np.float64), ys.astype(np.float64)]
            weights = support[ys, xs].astype(np.float64)
            grouped[(role, side)] = (points, weights)
            fitted = fit_weighted_line(points, weights, seed=20260622 + len(raw))
            if fitted is None:
                continue
            raw.append({"role": role, "side": side, **fitted})
    vp = intersections(raw, (height, width))
    if vp["accepted"]:
        vp_point = np.asarray(vp["point"], dtype=np.float64)
        for item in raw:
            points, weights = grouped[(item["role"], item["side"])]
            refined = refit_through_vp(points, weights, vp_point, item["line"])
            if refined is not None:
                item.update(refined)
                item["vp_constrained"] = True
            else:
                item["vp_constrained"] = False
    for item in raw:
        points, weights = grouped[(item["role"], item["side"])]
        inlier_points = points[item["inliers"]]
        item["native_endpoints"] = endpoints(inlier_points, item["line"])
        lateral = probabilities["wall"] + probabilities["windowpane"]
        ys = np.clip(np.rint(inlier_points[:, 1]).astype(np.int32), 0, height - 1)
        xs = np.clip(np.rint(inlier_points[:, 0]).astype(np.int32), 0, width - 1)
        glass_ratio = float(np.mean(probabilities["windowpane"][ys, xs] / np.maximum(lateral[ys, xs], 1e-8)))
        item["boundary_material"] = "glass_partition" if glass_ratio >= 0.35 else "opaque_wall"
        item["glass_support_ratio"] = round(glass_ratio, 6)
        item["accepted"] = bool(len(inlier_points) >= MIN_INLIERS and line_span(inlier_points, item["line"]) >= MIN_NATIVE_SPAN_PX)
    return raw, vp


def map_endpoints(native_endpoints: Sequence[Sequence[float]], native_shape: Tuple[int, int], image_shape: Tuple[int, int]) -> List[List[float]]:
    native_height, native_width = native_shape
    image_height, image_width = image_shape
    return [[round(float(point[0] * image_width / native_width), 5), round(float(point[1] * image_height / native_height), 5)] for point in native_endpoints]


def public_lines(raw_lines: Iterable[Mapping[str, Any]], native_shape: Tuple[int, int], image_shape: Tuple[int, int], vp: Mapping[str, Any], excluded: np.ndarray) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    vp_point = np.asarray(vp["point"], dtype=np.float64) if vp.get("accepted") else None
    for item in raw_lines:
        line = item["line"]
        start, end = item["native_endpoints"]
        sample = np.linspace(0.0, 1.0, 128)
        xs = np.clip(np.rint(start[0] + (end[0] - start[0]) * sample).astype(np.int32), 0, excluded.shape[1] - 1)
        ys = np.clip(np.rint(start[1] + (end[1] - start[1]) * sample).astype(np.int32), 0, excluded.shape[0] - 1)
        hidden = excluded[ys, xs]
        observed_segments, inferred_segments = split_occlusion_segments(item["native_endpoints"], excluded)
        before = bool(np.any(~hidden[:32]))
        after = bool(np.any(~hidden[-32:]))
        occlusion_inferred = bool(inferred_segments and before and after)
        output.append({
            "id": f"{item['side']}_{item['role']}",
            "side": item["side"],
            "boundary_kind": item["role"],
            "boundary_material": item["boundary_material"],
            "status": "accepted" if item["accepted"] and vp.get("accepted") else "partial",
            "native_endpoints": item["native_endpoints"],
            "image_endpoints": map_endpoints(item["native_endpoints"], native_shape, image_shape),
            "occlusion_inferred": occlusion_inferred,
            "observed_segments": [map_endpoints(segment, native_shape, image_shape) for segment in observed_segments],
            "inferred_segments": [map_endpoints(segment, native_shape, image_shape) for segment in inferred_segments],
            "evidence": {"semantic_depth_support_score": round(float(item["score"]), 6), "inlier_count": int(item["inliers"].sum()), "glass_support_ratio": item["glass_support_ratio"], "vp_constrained": bool(item.get("vp_constrained", False)), "vp_point_native": [round(float(value), 6) for value in vp_point] if vp_point is not None else None},
        })
    return output


def draw_lines(image: np.ndarray, lines: Iterable[Mapping[str, Any]]) -> np.ndarray:
    canvas = image.copy()
    for item in lines:
        first, second = item["image_endpoints"]
        color = (0, 0, 255) if item["boundary_kind"] == "ceiling_wall" else (255, 0, 0)
        thickness = 5 if item["status"] == "accepted" else 2
        cv2.line(canvas, tuple(map(int, map(round, first))), tuple(map(int, map(round, second))), color, thickness, cv2.LINE_AA)
        for inferred_first, inferred_second in item["inferred_segments"]:
            start = np.asarray(inferred_first, dtype=np.float64)
            end = np.asarray(inferred_second, dtype=np.float64)
            length = float(np.linalg.norm(end - start))
            if length < 1e-6:
                continue
            direction = (end - start) / length
            for offset in np.arange(0.0, length, 18.0):
                segment_end = min(offset + 10.0, length)
                cv2.line(canvas, tuple(np.rint(start + direction * offset).astype(int)), tuple(np.rint(start + direction * segment_end).astype(int)), (0, 255, 255), thickness + 1, cv2.LINE_AA)
    return canvas


def manifest(run_dir: Path, inputs: Mapping[str, str]) -> Dict[str, Any]:
    artifacts = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            artifacts[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"schema_version": "semantic_depth_vp_fitter.manifest.v1", "created_at": utc_now(), "inputs": dict(inputs), "artifacts": artifacts}


def validate_manifest(run_dir: Path) -> Dict[str, Any]:
    value = read_json(run_dir / "artifact_manifest.json")
    for name, details in value["artifacts"].items():
        if sha256_file(run_dir / name) != details["sha256"]:
            raise ValueError(f"artifact_sha256_mismatch:{name}")
    return value


def derive(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, model_dir: Path) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray, Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
    semantic_replay = verify_saved_artifacts(semantic_run_dir, model_dir, replay=True)
    image = read_bgr_image(image_path)
    logits = np.load(semantic_run_dir / "semantic_layout.native_logits.npz")["logits"]
    ids = class_ids(model_dir)
    probabilities = soft_probabilities(logits, ids)
    curvature, curvature_stats = native_depth_curvature(np.load(depth_path).astype(np.float32, copy=False), probabilities["wall"].shape)
    excluded = native_exclusion_mask(image.shape[:2], probabilities["wall"].shape, probabilities, person_references)
    supports = {role: pair_support(probabilities, role, excluded, curvature, curvature_stats["p99"]) for role in ROLE_PAIRS}
    raw, vp = fit_roles(probabilities, supports, excluded)
    lines = public_lines(raw, probabilities["wall"].shape, image.shape[:2], vp, excluded)
    return image, supports, curvature, {"semantic_replay": semantic_replay, "curvature_statistics": curvature_stats, "excluded_ratio": round(float(excluded.mean()), 8), "vp": vp}, lines, {"native_shape": list(probabilities["wall"].shape)}


def run(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, output_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    image, supports, curvature, details, lines, geometry = derive(image_path, semantic_run_dir, depth_path, person_references, model_dir)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    try:
        for role, support in supports.items():
            np.save(staging / f"semantic_depth_support.{role}.npy", support)
            save_image(staging / f"semantic_depth_support.{role}.png", np.clip(support / max(float(support.max()), 1e-8) * 255, 0, 255).astype(np.uint8))
        np.save(staging / "depth_curvature.native.npy", curvature)
        save_image(staging / "depth_curvature.native.png", np.clip(curvature / max(details["curvature_statistics"]["p99"], 1e-8) * 255, 0, 255).astype(np.uint8))
        write_json(staging / "semantic_depth_vp_lines.json", {"lines": lines})
        save_image(staging / "semantic_depth_vp_lines.on_image.png", draw_lines(image, lines))
        accepted = [line for line in lines if line["status"] == "accepted"]
        strict_eligible = bool(details["vp"]["accepted"] and all(any(line["side"] == side and line["boundary_kind"] == role and line["status"] == "accepted" for line in lines) for side in SIDES for role in ROLE_PAIRS))
        report = {"success": bool(lines), "schema_version": "semantic_depth_vp_fitter.v1", "method": "semantic_depth_vp_fitted", "input": {"image_path": str(image_path.resolve()), "image_sha256": sha256_file(image_path)}, "semantic_replay": details["semantic_replay"], "native_shape": geometry["native_shape"], "depth": {"path": str(depth_path.resolve()), "sha256": sha256_file(depth_path), "curvature_statistics": {key: round(value, 8) for key, value in details["curvature_statistics"].items()}}, "person_exclusion": {"path": str(person_references.resolve()), "sha256": sha256_file(person_references), "native_ratio": details["excluded_ratio"]}, "vanishing_point": details["vp"], "counts": {"accepted": len(accepted), "partial": len(lines) - len(accepted)}, "eligible_for_dimensions": strict_eligible, "warnings": [] if strict_eligible else ["semantic_depth_structure_frame_not_eligible_for_dimensions"], "limitations": ["no_rgb_lsd_or_deeplsd_used", "no_point_cloud_used"]}
        write_json(staging / "semantic_depth_vp_report.json", report)
        write_json(staging / "artifact_manifest.json", manifest(staging, {"image_sha256": sha256_file(image_path), "semantic_manifest_sha256": sha256_file(semantic_run_dir / "artifact_manifest.json"), "depth_sha256": sha256_file(depth_path), "person_references_sha256": sha256_file(person_references), "source_sha256": sha256_file(Path(__file__))}))
        os.replace(staging, output_dir)
        return report
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def verify(image_path: Path, semantic_run_dir: Path, depth_path: Path, person_references: Path, run_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR) -> Dict[str, Any]:
    value = validate_manifest(run_dir)
    if value["inputs"]["depth_sha256"] != sha256_file(depth_path) or value["inputs"]["person_references_sha256"] != sha256_file(person_references):
        raise ValueError("replay_input_sha256_mismatch")
    _, supports, curvature, _, lines, _ = derive(image_path, semantic_run_dir, depth_path, person_references, model_dir)
    for role, support in supports.items():
        if not np.array_equal(np.load(run_dir / f"semantic_depth_support.{role}.npy"), support):
            raise ValueError(f"semantic_depth_support_replay_mismatch:{role}")
    if not np.array_equal(np.load(run_dir / "depth_curvature.native.npy"), curvature):
        raise ValueError("depth_curvature_replay_mismatch")
    if read_json(run_dir / "semantic_depth_vp_lines.json")["lines"] != lines:
        raise ValueError("semantic_depth_vp_lines_replay_mismatch")
    return {"success": True, "artifact_count": len(value["artifacts"]), "line_count": len(lines)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit semantic and depth supported corridor boundary rays without RGB line detection.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--person-references", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--verify-run")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    if bool(args.output_dir) == bool(args.verify_run):
        parser.error("provide exactly one of --output-dir or --verify-run")
    try:
        common = (Path(args.image), Path(args.semantic_run_dir), Path(args.depth), Path(args.person_references))
        report = run(*common, Path(args.output_dir), Path(args.model_dir)) if args.output_dir else verify(*common, Path(args.verify_run), Path(args.model_dir))
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
