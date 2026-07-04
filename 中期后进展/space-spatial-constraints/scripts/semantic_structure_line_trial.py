#!/usr/bin/env python3
"""Extract auditable semantic wall-ceiling and wall-floor line hypotheses."""

from __future__ import annotations

import argparse
import hashlib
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


SURFACE_PAIRS = {
    "ceiling_wall": (5, 0),
    "floor_wall": (3, 0),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def pair_interface_mask(labels: np.ndarray, first: int, second: int) -> np.ndarray:
    """Mark native-resolution pixels adjacent to a specified semantic pair."""
    if labels.ndim != 2:
        raise ValueError("semantic_labels_not_2d")
    output = np.zeros_like(labels, dtype=np.uint8)
    horizontal = ((labels[:, :-1] == first) & (labels[:, 1:] == second)) | ((labels[:, :-1] == second) & (labels[:, 1:] == first))
    vertical = ((labels[:-1, :] == first) & (labels[1:, :] == second)) | ((labels[:-1, :] == second) & (labels[1:, :] == first))
    output[:, :-1] |= horizontal
    output[:, 1:] |= horizontal
    output[:-1, :] |= vertical
    output[1:, :] |= vertical
    return cv2.dilate(output, np.ones((3, 3), dtype=np.uint8))


def line_length(line: Sequence[float]) -> float:
    return float(math.hypot(float(line[2]) - float(line[0]), float(line[3]) - float(line[1])))


def same_line(first: Sequence[float], second: Sequence[float], angle_degrees: float = 5.0, distance_px: float = 4.0) -> bool:
    first_array = np.asarray(first, dtype=np.float64)
    second_array = np.asarray(second, dtype=np.float64)
    first_direction = first_array[2:] - first_array[:2]
    second_direction = second_array[2:] - second_array[:2]
    first_length = float(np.linalg.norm(first_direction))
    second_length = float(np.linalg.norm(second_direction))
    if first_length < 1e-6 or second_length < 1e-6:
        return False
    first_direction /= first_length
    second_direction /= second_length
    if abs(float(np.dot(first_direction, second_direction))) < math.cos(math.radians(angle_degrees)):
        return False
    normal = np.array([-first_direction[1], first_direction[0]])
    return max(abs(float(np.dot(point - first_array[:2], normal))) for point in (second_array[:2], second_array[2:])) <= distance_px


def semantic_hough_lines(interface: np.ndarray, minimum_length_native: int = 12) -> np.ndarray:
    lines = cv2.HoughLinesP(interface, 1, np.pi / 180.0, threshold=12, minLineLength=8, maxLineGap=6)
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    raw = np.asarray(lines, dtype=np.float32).reshape(-1, 4)
    selected: List[np.ndarray] = []
    for line in sorted(raw, key=line_length, reverse=True):
        if line_length(line) < minimum_length_native:
            continue
        if not any(same_line(line, existing) for existing in selected):
            selected.append(line)
    return np.asarray(selected, dtype=np.float32).reshape(-1, 4) if selected else np.empty((0, 4), dtype=np.float32)


def map_to_image(line: Sequence[float], native_shape: Tuple[int, int], image_shape: Tuple[int, int]) -> List[List[float]]:
    native_height, native_width = native_shape
    image_height, image_width = image_shape
    return [
        [round(float(line[0] * image_width / native_width), 5), round(float(line[1] * image_height / native_height), 5)],
        [round(float(line[2] * image_width / native_width), 5), round(float(line[3] * image_height / native_height), 5)],
    ]


def extract_semantic_lines(labels_native: np.ndarray, image_shape: Tuple[int, int]) -> Tuple[Dict[str, np.ndarray], List[Dict[str, Any]]]:
    masks: Dict[str, np.ndarray] = {}
    candidates: List[Dict[str, Any]] = []
    for boundary, (first, second) in SURFACE_PAIRS.items():
        interface = pair_interface_mask(labels_native, first, second)
        masks[boundary] = interface
        for index, line in enumerate(semantic_hough_lines(interface)):
            candidates.append({
                "id": f"{boundary}_{index}",
                "boundary": boundary,
                "source": "segformer_native_interface_hough",
                "native_endpoints": [[round(float(line[0]), 5), round(float(line[1]), 5)], [round(float(line[2]), 5), round(float(line[3]), 5)]],
                "image_endpoints": map_to_image(line, labels_native.shape, image_shape),
                "native_length_px": round(line_length(line), 5),
                "evidence": {
                    "semantic_only": True,
                    "rgb_line_refinement": "not_attempted_in_this_trial",
                    "depth_filtering": "not_attempted_in_this_trial",
                },
            })
    return masks, candidates


def depth_curvature_response(depth: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    if depth.ndim != 2 or not np.isfinite(depth).all():
        raise ValueError("depth_not_finite_2d_array")
    lower, upper = np.percentile(depth, [1, 99])
    if upper <= lower:
        raise ValueError("depth_has_no_dynamic_range")
    normalized = np.clip((depth - lower) / (upper - lower), 0.0, 1.0).astype(np.float32)
    smoothed = cv2.GaussianBlur(normalized, (0, 0), 3.0).astype(np.float32)
    response = np.abs(cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3))
    return response, {"p50": float(np.percentile(response, 50)), "p75": float(np.percentile(response, 75)), "p90": float(np.percentile(response, 90)), "p95": float(np.percentile(response, 95)), "p99": float(np.percentile(response, 99))}


def person_exclusion_mask(references_path: Path, image_shape: Tuple[int, int], padding_px: int = 24) -> np.ndarray:
    references = read_json(references_path)
    if isinstance(references, dict):
        references = references.get("references", [])
    if not isinstance(references, list):
        raise ValueError("person_references_not_a_list_or_references_object")
    mask = np.zeros(image_shape, dtype=bool)
    for reference in references:
        bbox = reference.get("bbox") if isinstance(reference, dict) else None
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        left, top, right, bottom = (int(round(float(value))) for value in bbox)
        left = max(0, left - padding_px)
        top = max(0, top - padding_px)
        right = min(image_shape[1], right + padding_px)
        bottom = min(image_shape[0], bottom + padding_px)
        mask[top:bottom, left:right] = True
    return mask


def score_depth_near_line(candidate: Mapping[str, Any], response: np.ndarray, response_p75: float, excluded_mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    (x1, y1), (x2, y2) = candidate["image_endpoints"]
    direction_x, direction_y = x2 - x1, y2 - y1
    length = math.hypot(direction_x, direction_y)
    if length < 1e-6:
        return {"supported": False, "reason": "zero_length_semantic_line"}
    normal_x, normal_y = -direction_y / length, direction_x / length
    samples = np.linspace(0.05, 0.95, 128)
    best: Tuple[float, int, float] = (-1.0, 0, 0.0)
    for offset in range(-48, 49, 4):
        xs = np.clip(np.rint(x1 + direction_x * samples + normal_x * offset).astype(np.int32), 0, response.shape[1] - 1)
        ys = np.clip(np.rint(y1 + direction_y * samples + normal_y * offset).astype(np.int32), 0, response.shape[0] - 1)
        values = response[ys, xs]
        if excluded_mask is not None:
            values = values[~excluded_mask[ys, xs]]
        if values.size < 16:
            continue
        median = float(np.median(values))
        if median > best[0]:
            best = (median, offset, float(np.percentile(values, 75)))
    return {
        "method": "depth_laplacian_crease_near_semantic_line",
        "median_response": round(best[0], 8),
        "p75_response": round(best[2], 8),
        "best_normal_offset_px": best[1],
        "minimum_supported_response": round(float(response_p75 * 2.0), 8),
        "supported": bool(best[0] >= response_p75 * 2.0 and abs(best[1]) < 48),
        "global_response_p75": round(float(response_p75), 8),
    }


def draw_lines(image: np.ndarray, candidates: Iterable[Mapping[str, Any]], depth_supported_only: bool = False) -> np.ndarray:
    canvas = image.copy()
    for candidate in candidates:
        if depth_supported_only and not candidate.get("evidence", {}).get("depth_crease", {}).get("supported", False):
            continue
        left, right = candidate["image_endpoints"]
        color = (0, 0, 255) if candidate["boundary"] == "ceiling_wall" else (255, 0, 0)
        cv2.line(canvas, tuple(map(int, map(round, left))), tuple(map(int, map(round, right))), color, 6, cv2.LINE_AA)
    return canvas


def make_manifest(run_dir: Path, inputs: Mapping[str, str]) -> Dict[str, Any]:
    artifacts: Dict[str, Dict[str, Any]] = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            artifacts[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {"schema_version": "semantic_structure_line_trial.manifest.v1", "created_at": utc_now(), "inputs": dict(inputs), "artifacts": artifacts}


def validate_manifest(run_dir: Path) -> Dict[str, Any]:
    manifest = read_json(run_dir / "artifact_manifest.json")
    for filename, details in manifest["artifacts"].items():
        if sha256_file(run_dir / filename) != details["sha256"]:
            raise ValueError(f"artifact_sha256_mismatch:{filename}")
    return manifest


def run_trial(image_path: Path, semantic_run_dir: Path, output_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR, depth_path: Optional[Path] = None, person_references_path: Optional[Path] = None) -> Dict[str, Any]:
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    semantic_replay = verify_saved_artifacts(semantic_run_dir, model_dir, replay=True)
    semantic_result = read_json(semantic_run_dir / "semantic_layout.json")
    if Path(semantic_result["input"]["path"]).resolve() != image_path.resolve():
        raise ValueError("semantic_input_image_mismatch")
    image = read_bgr_image(image_path)
    labels_native = np.load(semantic_run_dir / "semantic_layout.labels_native.npy")
    masks, candidates = extract_semantic_lines(labels_native, image.shape[:2])
    depth_response = None
    depth_statistics = None
    excluded_mask = None
    if person_references_path is not None:
        excluded_mask = person_exclusion_mask(person_references_path, image.shape[:2])
    if depth_path is not None:
        depth = np.load(depth_path).astype(np.float32, copy=False)
        if depth.shape != image.shape[:2]:
            raise ValueError("depth_shape_mismatch")
        depth_response, depth_statistics = depth_curvature_response(depth)
        for candidate in candidates:
            candidate["evidence"]["depth_crease"] = score_depth_near_line(candidate, depth_response, depth_statistics["p75"], excluded_mask)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    try:
        for boundary, mask in masks.items():
            np.save(staging / f"semantic_interface.{boundary}.native.npy", mask)
            save_image(staging / f"semantic_interface.{boundary}.native.png", mask * 255)
        write_json(staging / "semantic_structure_lines.json", {"candidates": candidates})
        if depth_response is not None:
            np.save(staging / "depth_curvature_response.npy", depth_response)
            display = np.clip(depth_response / max(depth_statistics["p99"], 1e-8) * 255.0, 0, 255).astype(np.uint8)
            save_image(staging / "depth_curvature_response.png", display)
        if excluded_mask is not None:
            save_image(staging / "person_exclusion_mask.png", excluded_mask.astype(np.uint8) * 255)
        save_image(staging / "semantic_structure_lines.on_image.png", draw_lines(image, candidates))
        if depth_response is not None:
            save_image(staging / "semantic_structure_lines.depth_supported.on_image.png", draw_lines(image, candidates, depth_supported_only=True))
        report = {
            "success": bool(candidates),
            "schema_version": "semantic_structure_line_trial.v1",
            "input": {"image_path": str(image_path.resolve()), "image_sha256": sha256_file(image_path)},
            "semantic_replay": semantic_replay,
            "method": "segformer_native_interface_hough",
            "limitations": ["semantic_line_is_a_candidate_not_a_rgb_refined_line"],
            "counts": {"ceiling_wall": sum(item["boundary"] == "ceiling_wall" for item in candidates), "floor_wall": sum(item["boundary"] == "floor_wall" for item in candidates)},
        }
        if depth_statistics is None:
            report["limitations"].append("depth_filtering_not_applied")
        else:
            report["depth_crease"] = {"path": str(depth_path.resolve()), "sha256": sha256_file(depth_path), "statistics": {name: round(value, 8) for name, value in depth_statistics.items()}, "person_exclusion": {"applied": excluded_mask is not None, "references_path": str(person_references_path.resolve()) if person_references_path else None}, "supported_candidates": [item["id"] for item in candidates if item["evidence"]["depth_crease"]["supported"]]}
        write_json(staging / "semantic_structure_line_report.json", report)
        write_json(staging / "artifact_manifest.json", make_manifest(staging, {
            "image_sha256": sha256_file(image_path),
            "semantic_manifest_sha256": sha256_file(semantic_run_dir / "artifact_manifest.json"),
            "source_sha256": sha256_file(Path(__file__)),
            **({"depth_sha256": sha256_file(depth_path)} if depth_path is not None else {}),
            **({"person_references_sha256": sha256_file(person_references_path)} if person_references_path is not None else {}),
        }))
        os.replace(staging, output_dir)
        return report
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def verify_trial(image_path: Path, semantic_run_dir: Path, run_dir: Path, model_dir: Path = DEFAULT_MODEL_DIR, depth_path: Optional[Path] = None, person_references_path: Optional[Path] = None) -> Dict[str, Any]:
    manifest = validate_manifest(run_dir)
    semantic_replay = verify_saved_artifacts(semantic_run_dir, model_dir, replay=True)
    image = read_bgr_image(image_path)
    labels_native = np.load(semantic_run_dir / "semantic_layout.labels_native.npy")
    _, replayed = extract_semantic_lines(labels_native, image.shape[:2])
    excluded_mask = person_exclusion_mask(person_references_path, image.shape[:2]) if person_references_path is not None else None
    if depth_path is not None:
        if sha256_file(depth_path) != manifest["inputs"].get("depth_sha256"):
            raise ValueError("depth_sha256_mismatch")
        if person_references_path is not None and sha256_file(person_references_path) != manifest["inputs"].get("person_references_sha256"):
            raise ValueError("person_references_sha256_mismatch")
        response, statistics = depth_curvature_response(np.load(depth_path).astype(np.float32, copy=False))
        for candidate in replayed:
            candidate["evidence"]["depth_crease"] = score_depth_near_line(candidate, response, statistics["p75"], excluded_mask)
    saved = read_json(run_dir / "semantic_structure_lines.json")["candidates"]
    if saved != replayed:
        raise ValueError("semantic_structure_line_replay_mismatch")
    return {"success": True, "artifact_count": len(manifest["artifacts"]), "semantic_replay": semantic_replay, "candidate_count": len(saved)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract replayable SegFormer semantic structure-line candidates.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--verify-run")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--depth")
    parser.add_argument("--person-references")
    args = parser.parse_args()
    if bool(args.output_dir) == bool(args.verify_run):
        parser.error("provide exactly one of --output-dir or --verify-run")
    try:
        if args.output_dir:
            payload = run_trial(Path(args.image), Path(args.semantic_run_dir), Path(args.output_dir), Path(args.model_dir), Path(args.depth) if args.depth else None, Path(args.person_references) if args.person_references else None)
        else:
            payload = verify_trial(Path(args.image), Path(args.semantic_run_dir), Path(args.verify_run), Path(args.model_dir), Path(args.depth) if args.depth else None, Path(args.person_references) if args.person_references else None)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
