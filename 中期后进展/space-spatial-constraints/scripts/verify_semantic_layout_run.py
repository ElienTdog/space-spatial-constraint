#!/usr/bin/env python3
"""Independently verify a SegFormer semantic-layout run from raw artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from semantic_layout_runner import DEFAULT_MODEL_DIR, verify_saved_artifacts


def main() -> int:
    parser = argparse.ArgumentParser(description="Replay and verify an offline semantic-layout run.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--no-replay", dest="replay", action="store_false", help="Check hashes and logits only; do not run a second forward pass.")
    parser.set_defaults(replay=True)
    args = parser.parse_args()
    try:
        report = verify_saved_artifacts(Path(args.run_dir), Path(args.model_dir), replay=args.replay)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "failure_reasons": ["semantic_layout_verification_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
