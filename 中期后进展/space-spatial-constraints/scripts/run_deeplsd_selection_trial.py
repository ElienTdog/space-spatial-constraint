#!/usr/bin/env python3
"""Run the auditable DeepLSD wireframe-vs-MegaDepth selection trial."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deeplsd_selection import run_selection_trial


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the real DeepLSD checkpoint selection trial.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--segformer-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-long-side", type=int, default=1600)
    parser.add_argument("--boundary-band-px", type=int, default=96)
    parser.add_argument("--device", default="cpu", choices=["cpu"])
    args = parser.parse_args()
    try:
        report = run_selection_trial(
            Path(args.image), Path(args.segformer_run_dir), Path(args.depth), Path(args.weights_dir), Path(args.output_dir),
            max_long_side=args.max_long_side, boundary_band_px=args.boundary_band_px, device=args.device,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "failure_reasons": ["deeplsd_selection_trial_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
