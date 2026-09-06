#!/usr/bin/env python3
"""Create a bundle-bound model_spatial_assessment.v1 scaffold."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from acquisition_artifacts import (
    read_json,
    semantic_identity,
    validate_bundle,
    write_json,
)
from acquisition_contracts import ContractError


def build_example(bundle_root: Path) -> Dict[str, Any]:
    manifest = validate_bundle(bundle_root)
    reference = manifest.get("extensions", {}).get(
        "model_spatial_inspection_v1"
    )
    if reference is None:
        raise ContractError("inspection_bundle_missing_model_inspection")
    inspection = read_json(bundle_root / reference["path"])
    camera_candidates = list(inspection.get("camera_candidates") or [])
    camera_assessments = []
    if camera_candidates:
        first = camera_candidates[0]
        camera_assessments.append(
            {
                "image_id": first["image_id"],
                "preferred_camera_hypothesis_id": first[
                    "camera_hypothesis_id"
                ],
                "confidence": 0.35,
                "reasons": [
                    "example_only_rank_existing_candidate_after_visual_review"
                ],
            }
        )
    payload: Dict[str, Any] = {
        "schema_version": "model_spatial_assessment.v1",
        "artifact_id": "",
        "request_id": manifest["request_id"],
        "input_images": manifest["input_images"],
        "input_set_digest": manifest["input_set_digest"],
        "status": "partial",
        "confidence": 0.35,
        "producer": {
            "engine": "multimodal-foundation-model",
            "engine_version": "example",
            "model_id": "replace-with-actual-model-id",
            "model_revision": None,
        },
        "inspection_manifest_id": manifest["manifest_id"],
        "inspection_artifact_id": inspection["artifact_id"],
        "evidence_bindings": dict(
            inspection.get("evidence_artifact_ids") or {}
        ),
        "scene_assessment": {
            "scene_type": inspection.get(
                "space_type",
                "unknown_indoor_space",
            ),
            "layout_type": "open_partial",
            "confidence": 0.35,
            "reasons": [
                "example_scaffold_requires_multimodal_review"
            ],
        },
        "anchor_assessments": [],
        "surface_role_assessments": [],
        "structural_line_hints": [],
        "camera_assessments": camera_assessments,
        "missing_observations": list(
            inspection.get("missing_observations") or []
        ),
        "recommended_pipeline": {
            "pipeline_id": inspection.get(
                "preliminary_pipeline",
                "P0",
            ),
            "reasons": [
                "example_preserves_preliminary_deterministic_route"
            ],
        },
        "warnings": [
            "example_scaffold_not_a_completed_visual_assessment"
        ],
        "failure_reasons": [],
    }
    payload["artifact_id"] = semantic_identity(payload)
    return payload


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a bundle-bound model assessment example.",
    )
    parser.add_argument("--inspection-bundle", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    payload = build_example(Path(args.inspection_bundle))
    write_json(Path(args.output), payload)
    print(Path(args.output))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
