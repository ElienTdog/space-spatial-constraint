#!/usr/bin/env python3
"""Run local Depth Anything V2 and save raw relative depth."""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict

import numpy as np


DEFAULT_DEPTH_ANYTHING_ROOT = Path(
    os.environ.get(
        "SPATIAL_DEPTH_ANYTHING_ROOT",
        Path(__file__).resolve().parents[2] / "Depth-Anything-V2-main",
    )
)


def make_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): make_json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [make_json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [make_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return make_json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


def patch_inspect_for_torch_import() -> None:
    import inspect

    original_getsource = inspect.getsource

    def safe_getsource(obj: Any) -> str:
        try:
            return original_getsource(obj)
        except OSError:
            return ""

    inspect.getsource = safe_getsource


def ensure_torchvision_transforms() -> None:
    try:
        import torchvision.transforms  # noqa: F401
        return
    except Exception:
        pass

    if "torchvision.transforms" in sys.modules:
        return

    class Compose:
        def __init__(self, transforms: list[Any]):
            self.transforms = transforms

        def __call__(self, sample: Any) -> Any:
            for transform in self.transforms:
                sample = transform(sample)
            return sample

    torchvision_module = types.ModuleType("torchvision")
    transforms_module = types.ModuleType("torchvision.transforms")
    transforms_module.Compose = Compose
    torchvision_module.transforms = transforms_module
    sys.modules["torchvision"] = torchvision_module
    sys.modules["torchvision.transforms"] = transforms_module


def read_image(path: Path) -> np.ndarray:
    import cv2

    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"failed_to_read_image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"failed_to_encode_image: {path}")
    encoded.tofile(str(path))


def load_model(root: Path, encoder: str) -> Any:
    patch_inspect_for_torch_import()
    import torch

    ensure_torchvision_transforms()
    sys.path.insert(0, str(root))
    from depth_anything_v2.dpt import DepthAnythingV2

    model_configs = {
        "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
        "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
        "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        "vitg": {"encoder": "vitg", "features": 384, "out_channels": [1536, 1536, 1536, 1536]},
    }
    if encoder not in model_configs:
        raise ValueError(f"unsupported_encoder: {encoder}")

    checkpoint = root / "checkpoints" / f"depth_anything_v2_{encoder}.pth"
    if not checkpoint.exists():
        raise FileNotFoundError(f"depth_anything_checkpoint_not_found: {checkpoint}")

    model = DepthAnythingV2(**model_configs[encoder])
    model.load_state_dict(torch.load(str(checkpoint), map_location="cpu"))
    return model.to("cpu").eval()


def depth_visualization(depth: np.ndarray) -> np.ndarray:
    import cv2

    min_value = float(np.nanmin(depth))
    max_value = float(np.nanmax(depth))
    if max_value <= min_value:
        normalized = np.zeros_like(depth, dtype=np.uint8)
    else:
        normalized = ((depth - min_value) / (max_value - min_value) * 255).astype(np.uint8)
    return cv2.applyColorMap(normalized, cv2.COLORMAP_TURBO)


def run_depth_anything(
    image_path: Path,
    output_depth: Path,
    output_vis: Path,
    root: Path = DEFAULT_DEPTH_ANYTHING_ROOT,
    encoder: str = "vitb",
    input_size: int = 518,
) -> Dict[str, Any]:
    if not image_path.exists():
        raise FileNotFoundError(f"image_not_found: {image_path}")
    if not root.exists():
        raise FileNotFoundError(f"depth_anything_root_not_found: {root}")

    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    patch_inspect_for_torch_import()
    import torch

    image = read_image(image_path)
    model = load_model(root, encoder)

    with torch.no_grad():
        tensor, (height, width) = model.image2tensor(image, input_size)
        tensor = tensor.to("cpu")
        depth_tensor = model.forward(tensor)
        depth_tensor = torch.nn.functional.interpolate(
            depth_tensor[:, None],
            (height, width),
            mode="bilinear",
            align_corners=True,
        )[0, 0]
        depth = depth_tensor.cpu().numpy()

    expected_shape = image.shape[:2]
    if depth.shape != expected_shape:
        raise ValueError(f"depth_shape_mismatch: expected={expected_shape}, actual={depth.shape}")

    depth_std = float(np.nanstd(depth))
    if not np.all(np.isfinite(depth)):
        raise ValueError("depth_contains_non_finite_values")
    if depth_std <= 1e-6:
        raise ValueError("depth_is_constant_or_near_constant")

    output_depth.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_depth, depth)
    save_image(output_vis, depth_visualization(depth))

    return {
        "success": True,
        "image": str(image_path),
        "output_depth": str(output_depth),
        "output_vis": str(output_vis),
        "depth_shape": list(depth.shape),
        "depth_min": float(np.nanmin(depth)),
        "depth_max": float(np.nanmax(depth)),
        "depth_mean": float(np.nanmean(depth)),
        "depth_std": depth_std,
        "encoder": encoder,
        "input_size": input_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run local Depth Anything V2 on one image.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-depth", required=True)
    parser.add_argument("--output-vis", required=True)
    parser.add_argument("--root", default=str(DEFAULT_DEPTH_ANYTHING_ROOT))
    parser.add_argument("--encoder", default="vitb")
    parser.add_argument("--input-size", type=int, default=518)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        report = run_depth_anything(
            Path(args.image),
            Path(args.output_depth),
            Path(args.output_vis),
            Path(args.root),
            args.encoder,
            args.input_size,
        )
        print(json.dumps(make_json_safe(report), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({
            "success": False,
            "failure_reasons": ["depth_anything_failed"],
            "error": str(exc),
        }, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
