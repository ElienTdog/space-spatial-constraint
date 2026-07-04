#!/usr/bin/env python3
"""Shared, auditable helpers for the DeepLSD checkpoint selection trial."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np


CHECKPOINTS = {
    "wireframe": "deeplsd_wireframe.tar",
    "megadepth": "deeplsd_md.tar",
}
STRUCTURAL_LABELS = {"wall": 0, "floor": 3, "ceiling": 5}
MODEL_CONFIG = {
    "tiny": False,
    "sharpen": True,
    "line_neighborhood": 5,
    "multiscale": True,
    "scale_factors": [1.0, 1.5],
    "detect_lines": True,
    "line_detection_params": {
        "grad_nfa": True,
        "merge": False,
        "optimize": False,
        "use_vps": False,
        "optimize_vps": False,
        "filtering": "strict",
        "grad_thresh": 3,
    },
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image:{path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def validate_model_manifest(weights_dir: Path) -> Dict[str, Any]:
    manifest_path = weights_dir / "model_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"model_manifest_not_found:{manifest_path}")
    manifest = read_json(manifest_path)
    files = manifest.get("files", {})
    for name, filename in CHECKPOINTS.items():
        entry = files.get(name)
        if not isinstance(entry, dict) or entry.get("filename") != filename:
            raise ValueError(f"model_manifest_missing_checkpoint:{name}")
        path = weights_dir / filename
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint_not_found:{path}")
        if sha256_file(path) != entry.get("sha256"):
            raise ValueError(f"checkpoint_sha256_mismatch:{name}")
    return manifest


def validate_segformer_labels(image_path: Path, segformer_run_dir: Path) -> np.ndarray:
    result_path = segformer_run_dir / "semantic_layout.json"
    manifest_path = segformer_run_dir / "artifact_manifest.json"
    labels_path = segformer_run_dir / "semantic_layout.labels.npy"
    if not result_path.is_file() or not manifest_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError("segformer_evidence_missing")
    result = read_json(result_path)
    manifest = read_json(manifest_path)
    if manifest.get("input_sha256") != sha256_file(image_path):
        raise ValueError("segformer_input_sha256_mismatch")
    if Path(result["input"]["path"]).resolve() != image_path.resolve():
        raise ValueError("segformer_input_path_mismatch")
    entry = manifest.get("artifacts", {}).get(labels_path.name)
    if not isinstance(entry, dict) or entry.get("sha256") != sha256_file(labels_path):
        raise ValueError("segformer_labels_sha256_mismatch")
    labels = np.load(labels_path)
    if labels.ndim != 2:
        raise ValueError("segformer_labels_not_2d")
    return labels.astype(np.uint8, copy=False)


def boundary_bands(labels: np.ndarray, radius_px: int) -> Dict[str, np.ndarray]:
    """Return full-resolution tolerance bands around semantic surface pairs."""
    if labels.ndim != 2 or radius_px <= 0:
        raise ValueError("invalid_boundary_band_input")

    def distance_to(label: int) -> np.ndarray:
        return cv2.distanceTransform((labels != label).astype(np.uint8), cv2.DIST_L2, 5)

    wall = distance_to(STRUCTURAL_LABELS["wall"])
    ceiling = distance_to(STRUCTURAL_LABELS["ceiling"])
    floor = distance_to(STRUCTURAL_LABELS["floor"])
    return {
        "ceiling_wall": (ceiling <= radius_px) & (wall <= radius_px),
        "floor_wall": (floor <= radius_px) & (wall <= radius_px),
    }


def scaled_bands(bands: Mapping[str, np.ndarray], shape: Tuple[int, int]) -> Dict[str, np.ndarray]:
    height, width = shape
    return {
        name: cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
        for name, mask in bands.items()
    }


def sample_line(line: Sequence[float], sample_count: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    x1, y1, x2, y2 = (float(value) for value in line)
    return np.linspace(x1, x2, sample_count), np.linspace(y1, y2, sample_count)


def line_length(line: Sequence[float]) -> float:
    return float(math.hypot(float(line[2]) - float(line[0]), float(line[3]) - float(line[1])))


def line_band_support(line: Sequence[float], bands: Mapping[str, np.ndarray], sample_count: int = 64) -> Tuple[str, float, Dict[str, float]]:
    x, y = sample_line(line, sample_count)
    supports: Dict[str, float] = {}
    for name, band in bands.items():
        xi = np.clip(np.rint(x).astype(np.int32), 0, band.shape[1] - 1)
        yi = np.clip(np.rint(y).astype(np.int32), 0, band.shape[0] - 1)
        supports[name] = float(np.mean(band[yi, xi]))
    best_name = max(supports, key=supports.get)
    return best_name, supports[best_name], supports


def line_depth_valid_ratio(line: Sequence[float], depth: np.ndarray, sample_count: int = 64) -> float:
    x, y = sample_line(line, sample_count)
    xi = np.clip(np.rint(x).astype(np.int32), 0, depth.shape[1] - 1)
    yi = np.clip(np.rint(y).astype(np.int32), 0, depth.shape[0] - 1)
    values = depth[yi, xi]
    return float(np.mean(np.isfinite(values) & (values > 0)))


def _homogeneous_lines(lines: np.ndarray) -> np.ndarray:
    points_1 = np.c_[lines[:, 0], lines[:, 1], np.ones(len(lines))]
    points_2 = np.c_[lines[:, 2], lines[:, 3], np.ones(len(lines))]
    return np.cross(points_1, points_2)


def fit_main_vanishing_point(lines: np.ndarray, distance_px: float = 8.0) -> Dict[str, Any]:
    """Deterministic RANSAC on DeepLSD output lines; not DeepLSD Ceres refinement."""
    if len(lines) < 2:
        return {"method": "posthoc_ransac_from_deeplsd_lines", "main_vp": None, "inlier_indices": [], "inlier_ratio": 0.0, "candidates_tested": 0}
    homogeneous = _homogeneous_lines(lines.astype(np.float64))
    pairs = [(left, right) for left in range(len(lines)) for right in range(left + 1, len(lines))]
    if len(pairs) > 4000:
        rng = np.random.default_rng(20260620)
        pairs = [pairs[index] for index in sorted(rng.choice(len(pairs), size=4000, replace=False))]
    best: Optional[Tuple[np.ndarray, np.ndarray, float]] = None
    candidates = 0
    for left, right in pairs:
        point = np.cross(homogeneous[left], homogeneous[right])
        if abs(point[2]) < 1e-7:
            continue
        point /= point[2]
        distances = np.abs(homogeneous @ point) / np.maximum(np.linalg.norm(homogeneous[:, :2], axis=1), 1e-8)
        inliers = np.flatnonzero(distances <= distance_px)
        residual = float(np.mean(distances[inliers])) if len(inliers) else float("inf")
        candidates += 1
        if best is None or len(inliers) > len(best[1]) or (len(inliers) == len(best[1]) and residual < best[2]):
            best = (point, inliers, residual)
    if best is None or len(best[1]) < 3:
        return {"method": "posthoc_ransac_from_deeplsd_lines", "main_vp": None, "inlier_indices": [], "inlier_ratio": 0.0, "candidates_tested": candidates}
    return {
        "method": "posthoc_ransac_from_deeplsd_lines",
        "main_vp": [round(float(best[0][0]), 6), round(float(best[0][1]), 6)],
        "inlier_indices": [int(index) for index in best[1]],
        "inlier_ratio": round(float(len(best[1]) / len(lines)), 8),
        "mean_inlier_distance_px": round(float(best[2]), 8),
        "candidates_tested": candidates,
    }


def load_deeplsd_model(weight_path: Path, device: str = "cpu") -> Tuple[Any, Dict[str, Any]]:
    try:
        import torch
        import deeplsd
        from deeplsd.models.deeplsd import DeepLSD
    except ImportError as exc:
        raise RuntimeError(f"deeplsd_dependency_missing:{exc}") from exc
    checkpoint = torch.load(weight_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model") if isinstance(checkpoint, dict) else None
    if not isinstance(state, dict):
        raise ValueError("deeplsd_checkpoint_missing_model_state")
    model = DeepLSD(MODEL_CONFIG)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "deeplsd_source": str(Path(deeplsd.__file__).resolve()),
        "device": device,
        "model_config": MODEL_CONFIG,
        "official_ceres_refinement": {"enabled": False, "reason": "not_installed_for_this_lightweight_trial"},
    }


def run_deeplsd_forward(image: np.ndarray, weight_path: Path, max_long_side: int, device: str = "cpu") -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    if max_long_side <= 0:
        raise ValueError("invalid_max_long_side")
    original_height, original_width = image.shape[:2]
    scale = min(1.0, float(max_long_side) / max(original_height, original_width))
    scaled_width = max(1, int(round(original_width * scale)))
    scaled_height = max(1, int(round(original_height * scale)))
    resized = cv2.resize(image, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    model, runtime = load_deeplsd_model(weight_path, device=device)
    import torch
    tensor = torch.from_numpy(gray.astype(np.float32) / 255.0)[None, None].to(device)
    started = time.monotonic()
    with torch.no_grad():
        output = model({"image": tensor})
    lines = output["lines"][0].detach().cpu().numpy() if hasattr(output["lines"][0], "detach") else np.asarray(output["lines"][0])
    lines = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    raw = {
        "df": output["df"].detach().cpu().numpy().astype(np.float32),
        "line_level": output["line_level"].detach().cpu().numpy().astype(np.float32),
        "lines_scaled": lines,
    }
    runtime.update({
        "forward_seconds": round(time.monotonic() - started, 6),
        "input_shape": [original_height, original_width],
        "scaled_shape": [scaled_height, scaled_width],
        "resize_scale_x": round(float(scaled_width / original_width), 10),
        "resize_scale_y": round(float(scaled_height / original_height), 10),
        "raw_line_count": int(len(lines)),
    })
    return raw, runtime


def lines_to_original(lines_scaled: np.ndarray, original_shape: Tuple[int, int], scaled_shape: Tuple[int, int]) -> np.ndarray:
    original_height, original_width = original_shape
    scaled_height, scaled_width = scaled_shape
    lines = lines_scaled.astype(np.float32, copy=True)
    lines[:, [0, 2]] *= original_width / scaled_width
    lines[:, [1, 3]] *= original_height / scaled_height
    return lines


def line_record(index: int, scaled_line: np.ndarray, original_line: np.ndarray, bands_scaled: Mapping[str, np.ndarray], depth: np.ndarray, min_length_px: float, minimum_band_support: float, min_depth_valid: float) -> Dict[str, Any]:
    boundary, support, all_supports = line_band_support(scaled_line, bands_scaled)
    depth_ratio = line_depth_valid_ratio(original_line, depth)
    length = line_length(original_line)
    reasons: List[str] = []
    if length < min_length_px:
        reasons.append("line_too_short")
    if support < minimum_band_support:
        reasons.append("outside_semantic_boundary_band")
    if depth_ratio < min_depth_valid:
        reasons.append("depth_invalid_support")
    return {
        "index": index,
        "endpoints_scaled": [[round(float(scaled_line[0]), 5), round(float(scaled_line[1]), 5)], [round(float(scaled_line[2]), 5), round(float(scaled_line[3]), 5)]],
        "endpoints_original": [[round(float(original_line[0]), 5), round(float(original_line[1]), 5)], [round(float(original_line[2]), 5), round(float(original_line[3]), 5)]],
        "length_px": round(length, 5),
        "semantic_boundary": boundary,
        "semantic_band_support": round(support, 8),
        "semantic_band_supports": {name: round(value, 8) for name, value in all_supports.items()},
        "depth_valid_ratio": round(depth_ratio, 8),
        "rejection_reasons": reasons,
    }


def draw_bands(image: np.ndarray, bands: Mapping[str, np.ndarray]) -> np.ndarray:
    canvas = image.copy()
    canvas[bands["ceiling_wall"]] = (0, 230, 230)
    canvas[bands["floor_wall"]] = (230, 180, 0)
    return cv2.addWeighted(image, 0.63, canvas, 0.37, 0)


def draw_lines(image: np.ndarray, records: Iterable[Mapping[str, Any]], color: Tuple[int, int, int], label_vp: Optional[Sequence[float]] = None) -> np.ndarray:
    canvas = image.copy()
    for record in records:
        p1, p2 = record["endpoints_original"]
        cv2.line(canvas, tuple(map(int, map(round, p1))), tuple(map(int, map(round, p2))), color, 5, cv2.LINE_AA)
    if label_vp is not None:
        point = tuple(map(int, map(round, label_vp)))
        if -2000 <= point[0] <= image.shape[1] + 2000 and -2000 <= point[1] <= image.shape[0] + 2000:
            cv2.circle(canvas, point, 15, (255, 0, 255), -1, cv2.LINE_AA)
    return canvas


def artifact_manifest(run_dir: Path, inputs: Mapping[str, str]) -> Dict[str, Any]:
    files: Dict[str, Dict[str, Any]] = {}
    for path in sorted(run_dir.rglob("*")):
        if path.is_file() and path.name != "artifact_manifest.json":
            files[str(path.relative_to(run_dir))] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"schema_version": "deeplsd.selection_artifacts.v1", "created_at": utc_now(), "inputs": dict(inputs), "artifacts": files}


def validate_artifact_manifest(run_dir: Path) -> Dict[str, Any]:
    manifest = read_json(run_dir / "artifact_manifest.json")
    for relative, details in manifest.get("artifacts", {}).items():
        artifact = run_dir / relative
        if not artifact.is_file():
            raise FileNotFoundError(f"artifact_missing:{relative}")
        if sha256_file(artifact) != details.get("sha256"):
            raise ValueError(f"artifact_sha256_mismatch:{relative}")
    return manifest


def score_checkpoint(records: Sequence[Mapping[str, Any]], accepted: Sequence[Mapping[str, Any]], vp: Mapping[str, Any]) -> Dict[str, Any]:
    total_length = sum(float(item["length_px"]) for item in records) or 1.0
    accepted_length = sum(float(item["length_px"]) for item in accepted)
    weighted_support = sum(float(item["length_px"]) * float(item["semantic_band_support"]) for item in accepted) / (accepted_length or 1.0)
    clutter = sum("outside_semantic_boundary_band" in item["rejection_reasons"] for item in records) / max(1, len(records))
    coverage = accepted_length / total_length
    vp_ratio = float(vp.get("inlier_ratio", 0.0))
    composite = 0.45 * coverage + 0.35 * vp_ratio + 0.20 * (1.0 - clutter)
    return {
        "accepted_line_count": len(accepted),
        "raw_line_count": len(records),
        "accepted_length_ratio": round(coverage, 8),
        "accepted_weighted_semantic_band_support": round(weighted_support, 8),
        "main_vp_inlier_ratio": round(vp_ratio, 8),
        "non_structural_rejection_ratio": round(clutter, 8),
        "composite_score": round(composite, 8),
    }


def _run_checkpoint(name: str, image: np.ndarray, image_path: Path, depth: np.ndarray, bands: Mapping[str, np.ndarray], weights_dir: Path, run_dir: Path, max_long_side: int, boundary_band_px: int, min_length_px: float, minimum_band_support: float, min_depth_valid: float, device: str) -> Dict[str, Any]:
    run_dir.mkdir(parents=True, exist_ok=False)
    log_lines = [f"started_at={utc_now()}", f"checkpoint={name}", "line_source=official_deeplsd", "ceres_refinement=disabled"]
    raw, runtime = run_deeplsd_forward(image, weights_dir / CHECKPOINTS[name], max_long_side=max_long_side, device=device)
    scaled_shape = tuple(runtime["scaled_shape"])
    original_lines = lines_to_original(raw["lines_scaled"], image.shape[:2], scaled_shape)
    bands_scaled = scaled_bands(bands, scaled_shape)
    records = [line_record(index, scaled, original, bands_scaled, depth, min_length_px, minimum_band_support, min_depth_valid) for index, (scaled, original) in enumerate(zip(raw["lines_scaled"], original_lines))]
    eligible = [record for record in records if not record["rejection_reasons"]]
    eligible_scaled = np.asarray([raw["lines_scaled"][record["index"]] for record in eligible], dtype=np.float32).reshape(-1, 4) if eligible else np.empty((0, 4), dtype=np.float32)
    vp = fit_main_vanishing_point(eligible_scaled)
    inlier_indices = set(vp["inlier_indices"])
    for eligible_index, record in enumerate(eligible):
        record["vp_main_inlier"] = eligible_index in inlier_indices
        if vp["main_vp"] is None:
            record["rejection_reasons"].append("no_stable_vp_cluster")
        elif eligible_index not in inlier_indices:
            record["rejection_reasons"].append("vp_not_in_main_cluster")
    accepted = [record for record in records if not record["rejection_reasons"]]
    rejected = [record for record in records if record["rejection_reasons"]]
    raw_lines = [{"index": record["index"], "endpoints_scaled": record["endpoints_scaled"], "endpoints_original": record["endpoints_original"]} for record in records]
    np.savez_compressed(run_dir / "raw_deeplsd_output.npz", **raw)
    write_json(run_dir / "raw_lines.json", {"line_source": "official_deeplsd", "lines": raw_lines})
    write_json(run_dir / "candidates.json", {"candidates": records})
    write_json(run_dir / "accepted_lines.json", {"accepted_lines": accepted})
    write_json(run_dir / "rejected_lines.json", {"rejected_lines": rejected})
    write_json(run_dir / "vanishing_point.json", vp)
    save_image(run_dir / "semantic_boundary_bands.png", draw_bands(image, bands))
    save_image(run_dir / "candidate_lines.png", draw_lines(draw_bands(image, bands), records, (0, 150, 255)))
    save_image(run_dir / "accepted_structure_lines.png", draw_lines(draw_bands(image, bands), accepted, (0, 0, 255), vp.get("main_vp")))
    score = score_checkpoint(records, accepted, vp)
    execution = {
        "success": True,
        "checkpoint": name,
        "input": {"path": str(image_path.resolve()), "sha256": sha256_file(image_path), "shape": [int(image.shape[0]), int(image.shape[1])]},
        "runtime": runtime,
        "filters": {"boundary_band_px": boundary_band_px, "minimum_length_px": min_length_px, "minimum_band_support": minimum_band_support, "minimum_depth_valid_ratio": min_depth_valid},
        "score": score,
        "posthoc_vp_note": "VP is deterministic RANSAC over actual DeepLSD lines because Ceres-backed DeepLSD refinement is intentionally not installed.",
    }
    write_json(run_dir / "execution.json", execution)
    log_lines.extend([f"raw_line_count={len(records)}", f"accepted_line_count={len(accepted)}", f"finished_at={utc_now()}"])
    (run_dir / "execution.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    write_json(run_dir / "artifact_manifest.json", artifact_manifest(run_dir, {"image_sha256": sha256_file(image_path), "checkpoint_sha256": sha256_file(weights_dir / CHECKPOINTS[name])}))
    return {"name": name, "score": score, "accepted": accepted, "vp": vp}


def run_selection_trial(image_path: Path, segformer_run_dir: Path, depth_path: Path, weights_dir: Path, output_dir: Path, max_long_side: int = 1600, boundary_band_px: int = 96, device: str = "cpu", min_length_px: float = 36.0, minimum_band_support: float = 0.35, min_depth_valid: float = 0.85) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    image = read_image(image_path)
    labels = validate_segformer_labels(image_path, segformer_run_dir)
    if labels.shape != image.shape[:2]:
        raise ValueError("segformer_labels_image_shape_mismatch")
    depth = np.load(depth_path)
    if depth.shape != image.shape[:2]:
        raise ValueError("depth_image_shape_mismatch")
    validate_model_manifest(weights_dir)
    bands = boundary_bands(labels, boundary_band_px)
    with tempfile.TemporaryDirectory(prefix="deeplsd-selection-", dir=str(output_dir.parent)) as temporary:
        staged = Path(temporary) / output_dir.name
        staged.mkdir()
        results = {name: _run_checkpoint(name, image, image_path, depth, bands, weights_dir, staged / name, max_long_side, boundary_band_px, min_length_px, minimum_band_support, min_depth_valid, device) for name in CHECKPOINTS}
        wireframe_score = results["wireframe"]["score"]["composite_score"]
        megadepth_score = results["megadepth"]["score"]["composite_score"]
        if not results["wireframe"]["accepted"] and not results["megadepth"]["accepted"]:
            winner = "no_provisional_winner"
            reason = "no_checkpoint_produced_a_semantic_and_vp_supported_structure_line"
        elif abs(wireframe_score - megadepth_score) < 0.03:
            winner = "no_provisional_winner"
            reason = "automatic_scores_too_close_for_honest_single_image_selection"
        else:
            winner = "wireframe" if wireframe_score > megadepth_score else "megadepth"
            reason = "higher_composite_score_on_this_airport_image_only"
        comparison = {
            "schema_version": "deeplsd.selection_report.v1",
            "success": True,
            "image": {"path": str(image_path.resolve()), "sha256": sha256_file(image_path)},
            "segformer_labels_sha256": sha256_file(segformer_run_dir / "semantic_layout.labels.npy"),
            "depth_sha256": sha256_file(depth_path),
            "winner": winner,
            "winner_reason": reason,
            "scores": {name: result["score"] for name, result in results.items()},
            "scope_note": "A provisional result on one airport image. At least five additional scenes are required before setting a production default.",
            "vp_note": "The trial does not claim official Ceres VP optimization; it evaluates a deterministic RANSAC VP fit over actual DeepLSD output lines.",
        }
        write_json(staged / "selection_report.json", comparison)
        left = cv2.resize(cv2.imread(str(staged / "wireframe" / "accepted_structure_lines.png")), (960, 720), interpolation=cv2.INTER_AREA)
        right = cv2.resize(cv2.imread(str(staged / "megadepth" / "accepted_structure_lines.png")), (960, 720), interpolation=cv2.INTER_AREA)
        comparison_image = np.hstack([left, right])
        cv2.putText(comparison_image, "wireframe", (24, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(comparison_image, "megadepth", (984, 52), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3, cv2.LINE_AA)
        save_image(staged / "comparison.png", comparison_image)
        write_json(staged / "artifact_manifest.json", artifact_manifest(staged, {"image_sha256": sha256_file(image_path), "segformer_labels_sha256": sha256_file(segformer_run_dir / "semantic_layout.labels.npy"), "depth_sha256": sha256_file(depth_path), "weights_manifest_sha256": sha256_file(weights_dir / "model_manifest.json")}))
        shutil.move(str(staged), str(output_dir))
    return comparison


def verify_selection_trial(run_dir: Path, weights_dir: Path, replay: bool = True) -> Dict[str, Any]:
    root_manifest = validate_artifact_manifest(run_dir)
    validate_model_manifest(weights_dir)
    report = read_json(run_dir / "selection_report.json")
    image_path = Path(report["image"]["path"])
    if sha256_file(image_path) != report["image"]["sha256"]:
        raise ValueError("selection_input_sha256_mismatch")
    replay_details: Dict[str, Any] = {"replay_performed": False}
    for name in CHECKPOINTS:
        child = run_dir / name
        manifest = validate_artifact_manifest(child)
        checkpoint_hash = manifest["inputs"].get("checkpoint_sha256")
        if checkpoint_hash != sha256_file(weights_dir / CHECKPOINTS[name]):
            raise ValueError(f"checkpoint_hash_mismatch:{name}")
        raw = np.load(child / "raw_deeplsd_output.npz")
        records = read_json(child / "candidates.json")["candidates"]
        raw_lines = read_json(child / "raw_lines.json")["lines"]
        if len(records) != len(raw["lines_scaled"]) or len(raw_lines) != len(raw["lines_scaled"]):
            raise ValueError(f"raw_line_artifact_count_mismatch:{name}")
        if replay:
            image = read_image(image_path)
            fresh, _ = run_deeplsd_forward(image, weights_dir / CHECKPOINTS[name], max_long_side=1600, device="cpu")
            for key in ("df", "line_level", "lines_scaled"):
                if not np.array_equal(raw[key], fresh[key]):
                    raise ValueError(f"replay_{key}_mismatch:{name}")
    if replay:
        replay_details = {"replay_performed": True, "checkpoint_count": len(CHECKPOINTS)}
    return {"success": True, "run_dir": str(run_dir), "root_artifact_count": len(root_manifest.get("artifacts", {})), **replay_details}
