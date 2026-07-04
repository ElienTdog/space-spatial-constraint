#!/usr/bin/env python3
"""Explicitly download and fingerprint the approved local SegFormer-B1 checkpoint."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

from semantic_layout_runner import DEFAULT_MODEL_DIR, MODEL_ID, sha256_file, utc_now, write_json


REQUIRED_MODEL_FILES = ("config.json", "preprocessor_config.json", "pytorch_model.bin")


def fetch_model_revision() -> str:
    response = subprocess.run(
        ["curl", "--fail", "--location", "--silent", "--show-error", "--max-time", "60", f"https://huggingface.co/api/models/{MODEL_ID}"],
        check=True,
        capture_output=True,
        text=True,
    )
    revision = json.loads(response.stdout).get("sha")
    if not isinstance(revision, str) or not revision:
        raise RuntimeError("model_api_missing_revision")
    return revision


def download_file(model_dir: Path, revision: str, filename: str) -> None:
    destination = model_dir / filename
    temporary = destination.with_suffix(destination.suffix + ".partial")
    url = f"https://huggingface.co/{MODEL_ID}/resolve/{revision}/{filename}"
    subprocess.run(
        [
            "curl", "--fail", "--location", "--retry", "5", "--retry-all-errors",
            "--continue-at", "-", "--output", str(temporary), url,
        ],
        check=True,
    )
    if not temporary.is_file() or temporary.stat().st_size == 0:
        raise RuntimeError(f"downloaded_model_file_empty:{filename}")
    temporary.replace(destination)


def download_model(model_dir: Path, replace_incomplete: bool = False) -> Dict[str, Any]:
    if model_dir.exists():
        if replace_incomplete and not (model_dir / "model_manifest.json").exists():
            shutil.rmtree(model_dir)
        else:
            raise FileExistsError(f"model_dir_already_exists:{model_dir}")
    model_dir.mkdir(parents=True, exist_ok=False)
    revision = fetch_model_revision()
    try:
        for filename in REQUIRED_MODEL_FILES:
            download_file(model_dir, revision, filename)
        missing = [filename for filename in REQUIRED_MODEL_FILES if not (model_dir / filename).is_file()]
        if missing:
            raise RuntimeError(f"downloaded_model_missing_required_files:{','.join(missing)}")
        files = {
            str(path.relative_to(model_dir)): sha256_file(path)
            for path in sorted(model_dir.rglob("*"))
            if path.is_file() and path.name != "model_manifest.json" and ".cache" not in path.parts
        }
        if not files:
            raise RuntimeError("downloaded_model_has_no_files")
        manifest = {
            "schema_version": "semantic_layout.model_manifest.v1",
            "model_id": MODEL_ID,
            "revision": revision,
            "downloaded_at": utc_now(),
            "license_note": "NVlabs SegFormer is restricted to non-commercial research/evaluation use.",
            "source": "https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512",
            "files": files,
        }
        write_json(model_dir / "model_manifest.json", manifest)
        return manifest
    except Exception:
        shutil.rmtree(model_dir, ignore_errors=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the approved SegFormer-B1 model and create a SHA-256 manifest.")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--replace-incomplete", action="store_true", help="Remove only an incomplete model directory created by a failed prior download.")
    args = parser.parse_args()
    try:
        manifest = download_model(Path(args.model_dir), replace_incomplete=args.replace_incomplete)
        print(json.dumps({"success": True, "model_id": manifest["model_id"], "revision": manifest["revision"], "file_count": len(manifest["files"]), "model_dir": args.model_dir}, ensure_ascii=False, indent=2))
        return 0
    except Exception as exc:
        print(json.dumps({"success": False, "error": str(exc)}, ensure_ascii=False, indent=2))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
