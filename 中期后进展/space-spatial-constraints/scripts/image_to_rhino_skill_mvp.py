#!/usr/bin/env python3
"""Run the photo-to-Rhino MVP chain with real intermediate artifacts."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


def default_cache_root(image_path: Path, output_dir: Path) -> Path:
    image_sibling_cache = image_path.parent / ".hf_cache"
    if image_sibling_cache.exists():
        return image_sibling_cache
    return output_dir / ".hf_cache"


def build_extract_command(args: argparse.Namespace, auto_dir: Path) -> List[str]:
    command = [
        sys.executable,
        "scripts/extract_spatial_constraints_auto.py",
        "--image",
        str(args.image),
        "--output-dir",
        str(auto_dir),
        "--space-type",
        args.space_type,
        "--structure-frame-method",
        args.structure_frame_method,
        "--semantic-long-side",
        str(args.semantic_long_side),
        "--sign-mode",
        args.sign_mode,
        "--yolo-min-pixel-height",
        str(args.yolo_min_pixel_height),
        "--anchor-selection",
        args.anchor_selection,
        "--max-calibration-anchors",
        str(args.max_calibration_anchors),
    ]
    if args.slice_anchor_name:
        command.extend(["--slice-anchor-name", args.slice_anchor_name])
    if args.structure_refinement_loop:
        command.extend(["--structure-refinement-loop", "--refinement-max-iterations", str(args.refinement_max_iterations)])
    return command


def build_convert_command(args: argparse.Namespace, auto_dir: Path, rhino_dir: Path) -> List[str]:
    return [
        sys.executable,
        "scripts/spatial_constraints_to_rhino_spec.py",
        "--image",
        str(args.image),
        "--constraints",
        str(auto_dir / "results" / "spatial_constraints.json"),
        "--output-dir",
        str(rhino_dir),
    ]


def build_env(args: argparse.Namespace, output_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    cache_root = args.cache_root or default_cache_root(args.image, output_dir)
    env["PYTHONPATH"] = "scripts"
    env["XDG_CONFIG_HOME"] = str(output_dir / ".config")
    env["MPLCONFIGDIR"] = str(output_dir / ".matplotlib")
    env["HF_HOME"] = str(cache_root)
    env["TRANSFORMERS_CACHE"] = str(cache_root)
    return env


def run_step(command: List[str], env: Dict[str, str], label: str) -> None:
    print(f"[{label}] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=env, check=True)


def parse_args(argv: List[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path, help="Input photo path")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for the whole MVP chain")
    parser.add_argument("--space-type", default="interior")
    parser.add_argument("--structure-frame-method", default="auto", choices=["auto", "semantic-depth-vp", "legacy", "none"])
    parser.add_argument("--semantic-long-side", type=int, default=1024)
    parser.add_argument("--structure-refinement-loop", action="store_true", help="Enable the per-image semantic structure refinement loop.")
    parser.add_argument("--refinement-max-iterations", type=int, default=3)
    parser.add_argument("--sign-mode", default="off", choices=["auto", "off", "required"])
    parser.add_argument("--yolo-min-pixel-height", type=int, default=10)
    parser.add_argument("--anchor-selection", default="broad", choices=["broad", "curated"])
    parser.add_argument("--max-calibration-anchors", type=int, default=5)
    parser.add_argument("--slice-anchor-name")
    parser.add_argument("--cache-root", type=Path, help="Optional HuggingFace/transformers cache root")
    return parser.parse_args(argv)


def main(argv: List[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    output_dir = args.output_dir
    auto_dir = output_dir / "auto_run"
    rhino_dir = output_dir / "rhino_mvp"

    try:
        if not args.image.exists():
            raise FileNotFoundError(f"image not found: {args.image}")
        output_dir.mkdir(parents=True, exist_ok=True)
        env = build_env(args, output_dir)
        run_step(build_extract_command(args, auto_dir), env, "extract")
        run_step(build_convert_command(args, auto_dir, rhino_dir), env, "rhino")
    except subprocess.CalledProcessError as exc:
        print(f"ERROR: {exc.cmd} failed with exit code {exc.returncode}", file=sys.stderr)
        return exc.returncode or 1
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Wrote end-to-end Rhino skill MVP outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
