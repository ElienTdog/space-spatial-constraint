#!/usr/bin/env python3
"""Independent CLI validator for spatial acquisition bundles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from acquisition_artifacts import validate_bundle


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate an acquisition bundle.")
    parser.add_argument("--bundle", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        manifest = validate_bundle(Path(args.bundle))
        print(
            json.dumps(
                {
                    "success": True,
                    "status": manifest["status"],
                    "manifest_id": manifest["manifest_id"],
                    "record_count": len(manifest["records"]),
                    "file_count": len(manifest["files"]),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {
                    "success": False,
                    "failure_reasons": ["bundle_validation_failed"],
                    "error": f"{type(exc).__name__}:{exc}",
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
