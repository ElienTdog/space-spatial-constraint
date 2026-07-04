#!/usr/bin/env python3
"""Download the two official DeepLSD selection checkpoints with a hash manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import urlopen


MODELS = {
    "wireframe": {
        "url": "https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_wireframe.tar",
        "filename": "deeplsd_wireframe.tar",
        "description": "Official DeepLSD indoor wireframe checkpoint.",
    },
    "megadepth": {
        "url": "https://cvg-data.inf.ethz.ch/DeepLSD/deeplsd_md.tar",
        "filename": "deeplsd_md.tar",
        "description": "Official DeepLSD MegaDepth/general-scene checkpoint.",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    with urlopen(url, timeout=90) as response, destination.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download official DeepLSD selection checkpoints.")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    with tempfile.TemporaryDirectory(prefix="deeplsd-download-", dir=str(output_dir.parent)) as temporary:
        temporary_dir = Path(temporary)
        for name, metadata in MODELS.items():
            final_path = output_dir / metadata["filename"]
            if not final_path.is_file():
                staged = temporary_dir / metadata["filename"]
                download(metadata["url"], staged)
                if staged.stat().st_size == 0:
                    raise RuntimeError(f"empty_download:{name}")
                staged.replace(final_path)
            files[name] = {
                "filename": metadata["filename"],
                "source_url": metadata["url"],
                "description": metadata["description"],
                "bytes": final_path.stat().st_size,
                "sha256": sha256_file(final_path),
            }
    manifest = {
        "schema_version": "deeplsd.selection_models.v1",
        "downloaded_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "license_note": "DeepLSD official repository license and model terms apply; use is limited to research/evaluation in this project.",
        "files": files,
    }
    (output_dir / "model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
