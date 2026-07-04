#!/usr/bin/env python3
"""Replay and verify an auditable DeepLSD selection run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from deeplsd_selection import verify_selection_trial


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify DeepLSD selection artifacts and optionally replay both forwards.")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--weights-dir", required=True)
    parser.add_argument("--no-replay", dest="replay", action="store_false")
    parser.set_defaults(replay=True)
    args = parser.parse_args()
    try:
        print(json.dumps(verify_selection_trial(Path(args.run_dir), Path(args.weights_dir), replay=args.replay), ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "failure_reasons": ["deeplsd_selection_verification_failed"], "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
