#!/usr/bin/env python3
"""Replay and verify an auditable V2-lite spatial-boundary validation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_layout_runner import DEFAULT_MODEL_DIR
from spatial_boundary_v2_lite import verify_v2_lite_validation


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay V2-lite OpenCV LSD and SegFormer evidence.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--no-semantic-replay", dest="replay_semantic", action="store_false")
    parser.set_defaults(replay_semantic=True)
    args = parser.parse_args()
    try:
        report = verify_v2_lite_validation(
            Path(args.run_dir), Path(args.semantic_run_dir), Path(args.depth), Path(args.model_dir), args.replay_semantic
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "failure_reasons": ["v2_lite_verification_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
