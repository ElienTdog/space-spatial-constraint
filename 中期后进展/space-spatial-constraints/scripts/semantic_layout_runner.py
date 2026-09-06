#!/usr/bin/env python3
"""Run a locally pinned SegFormer checkpoint and preserve verifiable raw outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import cv2
import numpy as np


MODEL_ID = "nvidia/segformer-b1-finetuned-ade-512-512"
STRUCTURAL_LABELS = {
    "wall": 0,
    "floor": 3,
    "ceiling": 5,
    "glass": 147,
}
DEFAULT_MODEL_DIR = Path(
    os.environ.get(
        "SPATIAL_SEMANTIC_MODEL_DIR",
        Path(__file__).resolve().parents[2] / "models" / "segformer-b1-ade20k",
    )
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def configure_huggingface_cache(model_dir: Path) -> Path:
    cache_dir = model_dir.parent / ".hf_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_dir))
    # The local Xet client has exited early during checkpoint transfer on this host.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    return cache_dir


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image:{path}")
    encoded.tofile(str(path))


def read_bgr_image(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image:{path}")
    return image


def validate_model_manifest(model_dir: Path) -> Dict[str, Any]:
    manifest_path = model_dir / "model_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"model_manifest_not_found:{manifest_path}")
    manifest = read_json(manifest_path)
    if manifest.get("model_id") != MODEL_ID:
        raise ValueError(f"unexpected_model_id:{manifest.get('model_id')}")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("model_manifest_missing_files")
    for relative_path, expected_hash in files.items():
        file_path = model_dir / relative_path
        if not file_path.is_file():
            raise FileNotFoundError(f"model_file_not_found:{file_path}")
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise ValueError(f"model_file_hash_mismatch:{relative_path}")
    return manifest


def load_segformer(model_dir: Path) -> Tuple[Any, Any, Dict[str, str]]:
    configure_huggingface_cache(model_dir)
    try:
        import torch
        import transformers
        from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
    except ImportError as exc:
        raise RuntimeError(f"segformer_dependency_missing:{exc}") from exc

    manifest = validate_model_manifest(model_dir)
    processor = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = SegformerForSemanticSegmentation.from_pretrained(str(model_dir), local_files_only=True)
    model.to("cpu").eval()
    runtime = {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "device": "cpu",
        "model_revision": str(manifest.get("revision")),
    }
    return processor, model, runtime


def resolve_inference_size(image_width: int, image_height: int, long_side: int) -> Tuple[int, int]:
    """Return a 32-aligned SegFormer input size without changing aspect ratio materially."""
    if image_width <= 0 or image_height <= 0:
        raise ValueError("invalid_image_size")
    if long_side < 32 or long_side % 32 != 0:
        raise ValueError("long_side_must_be_a_multiple_of_32")
    scale = long_side / max(image_width, image_height)
    target_width = max(32, int(round(image_width * scale / 32.0)) * 32)
    target_height = max(32, int(round(image_height * scale / 32.0)) * 32)
    if image_width >= image_height:
        target_width = long_side
    else:
        target_height = long_side
    return target_width, target_height


def run_model_forward(image_path: Path, model_dir: Path, inference_size: Tuple[int, int]) -> Tuple[np.ndarray, Dict[str, Any]]:
    if not image_path.is_file():
        raise FileNotFoundError(f"image_not_found:{image_path}")
    processor, model, runtime = load_segformer(model_dir)
    try:
        import torch
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(f"segformer_dependency_missing:{exc}") from exc

    started = time.monotonic()
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    input_width, input_height = inference_size
    inputs = processor(
        images=image,
        return_tensors="pt",
        size={"height": input_height, "width": input_width},
    )
    with torch.no_grad():
        outputs = model(**inputs)
    logits = outputs.logits.detach().cpu().numpy().astype(np.float32, copy=False)
    if logits.ndim != 4 or logits.shape[0] != 1 or logits.shape[1] != 150:
        raise ValueError(f"unexpected_logits_shape:{list(logits.shape)}")
    if not np.isfinite(logits).all():
        raise ValueError("logits_contain_non_finite_values")
    runtime.update({
        "forward_seconds": round(time.monotonic() - started, 6),
        "input_size": {"width": int(input_width), "height": int(input_height)},
        "native_logits_shape": list(logits.shape),
    })
    return logits, runtime


def labels_from_logits(logits: np.ndarray, target_height: int, target_width: int) -> Tuple[np.ndarray, np.ndarray]:
    if logits.ndim != 4 or logits.shape[0] != 1:
        raise ValueError(f"invalid_logits_shape:{list(logits.shape)}")
    labels_native = np.argmax(logits[0], axis=0).astype(np.uint8)
    labels = cv2.resize(labels_native, (target_width, target_height), interpolation=cv2.INTER_NEAREST)
    return labels_native, labels.astype(np.uint8, copy=False)


def max_confidence(logits: np.ndarray) -> np.ndarray:
    logits_2d = logits[0] - np.max(logits[0], axis=0, keepdims=True)
    exp_logits = np.exp(logits_2d)
    probabilities = exp_logits / np.sum(exp_logits, axis=0, keepdims=True)
    return np.max(probabilities, axis=0)


def connected_component_count(mask: np.ndarray) -> int:
    if not np.any(mask):
        return 0
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] > 0)) if count > 1 else 0


def structural_statistics(labels: np.ndarray, confidence_native: np.ndarray, native_shape: Tuple[int, int]) -> Dict[str, Any]:
    native_height, native_width = native_shape
    resized_confidence = cv2.resize(confidence_native, (labels.shape[1], labels.shape[0]), interpolation=cv2.INTER_NEAREST)
    output: Dict[str, Any] = {}
    for label_name, label_id in STRUCTURAL_LABELS.items():
        mask = labels == label_id
        confidences = resized_confidence[mask]
        output[label_name] = {
            "label_id": label_id,
            "pixel_count": int(np.count_nonzero(mask)),
            "coverage_ratio": round(float(np.mean(mask)), 8),
            "connected_components": connected_component_count(mask),
            "confidence_mean": round(float(np.mean(confidences)), 8) if confidences.size else None,
            "confidence_p10": round(float(np.percentile(confidences, 10)), 8) if confidences.size else None,
        }
    output["native_logits_size"] = {"height": native_height, "width": native_width}
    return output


def colorize_labels(labels: np.ndarray) -> np.ndarray:
    indices = np.arange(150, dtype=np.uint16)
    palette = np.stack(((indices * 47 + 37) % 256, (indices * 83 + 71) % 256, (indices * 131 + 19) % 256), axis=1).astype(np.uint8)
    palette[STRUCTURAL_LABELS["wall"]] = (0, 75, 255)
    palette[STRUCTURAL_LABELS["floor"]] = (255, 115, 0)
    palette[STRUCTURAL_LABELS["ceiling"]] = (255, 255, 0)
    palette[STRUCTURAL_LABELS["glass"]] = (0, 220, 220)
    return palette[labels]


def structural_mask_image(labels: np.ndarray) -> np.ndarray:
    image = np.zeros((labels.shape[0], labels.shape[1], 3), dtype=np.uint8)
    image[labels == STRUCTURAL_LABELS["wall"]] = (0, 75, 255)
    image[labels == STRUCTURAL_LABELS["floor"]] = (255, 115, 0)
    image[labels == STRUCTURAL_LABELS["ceiling"]] = (255, 255, 0)
    image[labels == STRUCTURAL_LABELS["glass"]] = (0, 220, 220)
    return image


def make_artifact_manifest(run_dir: Path, model_dir: Path, input_hash: str) -> Dict[str, Any]:
    artifacts = {}
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.name != "artifact_manifest.json":
            artifacts[path.name] = {"sha256": sha256_file(path), "bytes": path.stat().st_size}
    return {
        "schema_version": "semantic_layout.artifact_manifest.v1",
        "created_at": utc_now(),
        "input_sha256": input_hash,
        "model_manifest_sha256": sha256_file(model_dir / "model_manifest.json"),
        "artifacts": artifacts,
    }


def verify_saved_artifacts(run_dir: Path, model_dir: Path, replay: bool) -> Dict[str, Any]:
    manifest_path = run_dir / "artifact_manifest.json"
    result_path = run_dir / "semantic_layout.json"
    if not manifest_path.is_file() or not result_path.is_file():
        raise FileNotFoundError("run_manifest_or_result_not_found")
    manifest = read_json(manifest_path)
    result = read_json(result_path)
    image_path = Path(result["input"]["path"])
    if sha256_file(image_path) != manifest.get("input_sha256"):
        raise ValueError("input_sha256_mismatch")
    validate_model_manifest(model_dir)
    if sha256_file(model_dir / "model_manifest.json") != manifest.get("model_manifest_sha256"):
        raise ValueError("model_manifest_sha256_mismatch")
    for filename, details in manifest.get("artifacts", {}).items():
        artifact_path = run_dir / filename
        if not artifact_path.is_file():
            raise FileNotFoundError(f"artifact_not_found:{filename}")
        if sha256_file(artifact_path) != details.get("sha256"):
            raise ValueError(f"artifact_sha256_mismatch:{filename}")

    logits = np.load(run_dir / "semantic_layout.native_logits.npz")["logits"]
    labels_native = np.load(run_dir / "semantic_layout.labels_native.npy")
    labels = np.load(run_dir / "semantic_layout.labels.npy")
    expected_native, expected_labels = labels_from_logits(logits, labels.shape[0], labels.shape[1])
    if not np.array_equal(labels_native, expected_native):
        raise ValueError("labels_native_not_derived_from_logits")
    if not np.array_equal(labels, expected_labels):
        raise ValueError("labels_not_derived_from_logits")

    replay_details: Dict[str, Any] = {"replay_performed": False}
    if replay:
        input_size = result.get("runtime", {}).get("input_size", {})
        replay_logits, runtime = run_model_forward(
            image_path,
            model_dir,
            (int(input_size["width"]), int(input_size["height"])),
        )
        if not np.array_equal(logits, replay_logits):
            raise ValueError("replay_logits_mismatch")
        replay_details = {
            "replay_performed": True,
            "replay_native_logits_shape": list(replay_logits.shape),
            "replay_forward_seconds": runtime["forward_seconds"],
        }
    return {
        "success": True,
        "input_sha256": manifest["input_sha256"],
        "artifact_count": len(manifest.get("artifacts", {})),
        **replay_details,
    }


def run_layout_validation(image_path: Path, model_dir: Path, output_dir: Path, device: str = "cpu", long_side: int = 1024) -> Dict[str, Any]:
    if device != "cpu":
        raise ValueError("only_cpu_device_is_supported_for_this_validation")
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    if not image_path.is_file():
        raise FileNotFoundError(f"image_not_found:{image_path}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    log_lines = []
    try:
        log_lines.append(f"{utc_now()} start semantic layout validation")
        log_lines.append(f"image={image_path}")
        log_lines.append(f"model_dir={model_dir}")
        input_hash = sha256_file(image_path)
        image = read_bgr_image(image_path)
        inference_size = resolve_inference_size(image.shape[1], image.shape[0], long_side)
        logits, runtime = run_model_forward(image_path, model_dir, inference_size)
        labels_native, labels = labels_from_logits(logits, image.shape[0], image.shape[1])
        confidence_native = max_confidence(logits)
        stats = structural_statistics(labels, confidence_native, labels_native.shape)
        warnings = [f"missing_{name}_surface" for name in ("wall", "floor", "ceiling") if stats[name]["pixel_count"] == 0]

        np.savez_compressed(staging_dir / "semantic_layout.native_logits.npz", logits=logits)
        np.save(staging_dir / "semantic_layout.labels_native.npy", labels_native)
        np.save(staging_dir / "semantic_layout.labels.npy", labels)
        overlay = cv2.addWeighted(image, 0.55, colorize_labels(labels), 0.45, 0.0)
        save_image(staging_dir / "semantic_layout.overlay.png", overlay)
        save_image(staging_dir / "semantic_layout.structural_masks.png", structural_mask_image(labels))
        execution = {
            "schema_version": "semantic_layout.execution.v1",
            "started_at": utc_now(),
            "input_sha256": input_hash,
            "input_path": str(image_path.resolve()),
            "model_dir": str(model_dir.resolve()),
            "model_manifest_sha256": sha256_file(model_dir / "model_manifest.json"),
            "runtime": runtime,
            "forward_pass_count": 1,
            "offline": True,
        }
        write_json(staging_dir / "model_execution.json", execution)
        log_lines.append(f"{utc_now()} initial forward completed seconds={runtime['forward_seconds']}")
        (staging_dir / "model_execution.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")

        pre_result = {
            "success": True,
            "schema_version": "semantic_layout.v1",
            "input": {"path": str(image_path.resolve()), "sha256": input_hash, "width": int(image.shape[1]), "height": int(image.shape[0])},
            "model": {"id": MODEL_ID, "directory": str(model_dir.resolve()), "manifest": "model_manifest.json"},
            "runtime": runtime,
            "structural_labels": STRUCTURAL_LABELS,
            "surface_statistics": stats,
            "surface_validation_usable": not warnings,
            "warnings": warnings,
            "verification": {"internal_replay_passed": True, "forward_pass_count": 2},
        }
        write_json(staging_dir / "semantic_layout.json", pre_result)
        provisional_manifest = make_artifact_manifest(staging_dir, model_dir, input_hash)
        write_json(staging_dir / "artifact_manifest.json", provisional_manifest)
        replay_report = verify_saved_artifacts(staging_dir, model_dir, replay=True)
        execution["forward_pass_count"] = 2
        execution["internal_replay"] = replay_report
        write_json(staging_dir / "model_execution.json", execution)
        log_lines.append(f"{utc_now()} independent replay completed seconds={replay_report['replay_forward_seconds']}")
        (staging_dir / "model_execution.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
        final_manifest = make_artifact_manifest(staging_dir, model_dir, input_hash)
        write_json(staging_dir / "artifact_manifest.json", final_manifest)
        os.replace(staging_dir, output_dir)
        return {**pre_result, "output_dir": str(output_dir.resolve()), "artifact_count": len(final_manifest["artifacts"])}
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def write_failure(output_dir: Path, error: Exception) -> None:
    if output_dir.exists():
        return
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "semantic_layout.failure.json", {
        "success": False,
        "failure_reasons": ["semantic_layout_validation_failed"],
        "error": str(error),
        "model_id": MODEL_ID,
        "offline": True,
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a verified local SegFormer-B1 semantic-layout validation.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--device", default="cpu", choices=["cpu"])
    parser.add_argument("--long-side", type=int, default=1024, help="32-aligned SegFormer input long side; aspect ratio is preserved.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    try:
        report = run_layout_validation(Path(args.image), Path(args.model_dir), output_dir, args.device, args.long_side)
        print(json.dumps({"success": True, "output_dir": report["output_dir"], "surface_validation_usable": report["surface_validation_usable"], "warnings": report["warnings"]}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        write_failure(output_dir, exc)
        print(json.dumps({"success": False, "failure_reasons": ["semantic_layout_validation_failed"], "error": str(exc), "failure_output": str(output_dir / "semantic_layout.failure.json")}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
