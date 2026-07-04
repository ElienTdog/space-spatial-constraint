#!/usr/bin/env python3
"""Run a real, independently auditable V2-lite spatial-boundary validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_layout_runner import DEFAULT_MODEL_DIR
from spatial_boundary_v2_lite import run_v2_lite_validation, write_failure


def main() -> int:
    parser = argparse.ArgumentParser(description="Run V2-lite semantic-boundary constrained OpenCV LSD validation.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--semantic-band-radius-px", type=int, default=96)
    parser.add_argument("--no-semantic-replay", dest="replay_semantic", action="store_false")
    parser.set_defaults(replay_semantic=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    try:
        report = run_v2_lite_validation(
            image_path=Path(args.image),
            semantic_run_dir=Path(args.semantic_run_dir),
            depth_path=Path(args.depth),
            output_dir=output_dir,
            model_dir=Path(args.model_dir),
            band_radius_px=args.semantic_band_radius_px,
            replay_semantic=args.replay_semantic,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        write_failure(output_dir, exc)
        print(json.dumps({"success": False, "failure_reasons": ["v2_lite_validation_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
