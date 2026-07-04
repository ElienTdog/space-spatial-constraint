#!/usr/bin/env python3
"""Render real V2-lite evidence when strict automatic acceptance fails."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

from semantic_layout_runner import DEFAULT_MODEL_DIR, sha256_file
from spatial_boundary_v2_lite import (
    _draw_records,
    _validate_inputs,
    build_semantic_boundary_bands,
    detect_lsd_lines,
    draw_boundary_bands,
    draw_vanishing_point,
    evaluate_lsd_lines,
    make_artifact_manifest,
    save_image,
    utc_now,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render failure-only V2-lite diagnostic evidence.")
    parser.add_argument("--image", required=True)
    parser.add_argument("--semantic-run-dir", required=True)
    parser.add_argument("--depth", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"output_dir_already_exists:{output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=str(output_dir.parent)))
    try:
        image_path = Path(args.image)
        semantic_dir = Path(args.semantic_run_dir)
        depth_path = Path(args.depth)
        image, labels, depth, semantic_verification = _validate_inputs(
            image_path, semantic_dir, depth_path, Path(args.model_dir), replay_semantic=True
        )
        bands = build_semantic_boundary_bands(labels)
        raw_lines = detect_lsd_lines(image)
        evaluation = evaluate_lsd_lines(raw_lines, bands, depth)
        pre_vp = evaluation["vp_representatives"]

        np.save(staging / "diagnostic.raw_lsd_lines.npy", raw_lines)
        save_image(staging / "diagnostic.semantic_boundary_bands.png", draw_boundary_bands(image, bands))
        save_image(staging / "diagnostic.pre_vp_candidates.png", _draw_records(draw_boundary_bands(image, bands), pre_vp, (0, 220, 255), 3))
        save_image(staging / "diagnostic.stable_vp_ceiling_lines.png", draw_vanishing_point(draw_boundary_bands(image, bands), evaluation["accepted"], evaluation["vanishing_point"]))
        payload = {
            "success": False,
            "kind": "v2_lite_failure_diagnostic",
            "not_a_successful_spatial_frame": True,
            "reason": "floor_wall_has_no_accepted_line",
            "created_at": utc_now(),
            "input_sha256": sha256_file(image_path),
            "semantic_replay": semantic_verification,
            "raw_lsd_lines": len(raw_lines),
            "pre_vp_candidates": len(pre_vp),
            "duplicate_collinear_lsd_segments": len(evaluation["duplicate_records"]),
            "stable_vp_lines": evaluation["accepted"],
            "rejected_after_vp": [record for record in evaluation["rejected"] if "not_main_vanishing_point_inlier" in record["rejection_reasons"]],
            "vanishing_point": evaluation["vanishing_point"],
        }
        write_json(staging / "diagnostic.json", payload)
        write_json(staging / "artifact_manifest.json", make_artifact_manifest(staging, {
            "image_sha256": sha256_file(image_path),
            "semantic_labels_sha256": sha256_file(semantic_dir / "semantic_layout.labels.npy"),
            "depth_sha256": sha256_file(depth_path),
        }))
        os.replace(staging, output_dir)
        print(str(output_dir.resolve()))
        return 0
    except Exception:
        import shutil
        shutil.rmtree(staging, ignore_errors=True)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
