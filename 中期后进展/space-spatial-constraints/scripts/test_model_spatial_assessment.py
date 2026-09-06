import json
import tempfile
import unittest
import uuid
from pathlib import Path

from PIL import Image, ImageDraw

from acquisition_artifacts import (
    read_json,
    semantic_identity,
    sha256_file,
    validate_bundle,
)
from acquisition_contracts import ContractError
from create_model_assessment_example import build_example
from model_spatial_assessment import (
    apply_assessment_to_scale,
    normalize_model_spatial_assessment,
    verify_model_spatial_assessment,
)
from spatial_acquire import run_acquisition, run_solve


class ModelSpatialAssessmentTests(unittest.TestCase):
    def make_image(self, path):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.line((0, 239, 160, 100), fill="black", width=4)
        draw.line((319, 239, 160, 100), fill="black", width=4)
        draw.line((0, 20, 160, 100), fill="black", width=4)
        draw.line((319, 20, 160, 100), fill="black", width=4)
        image.save(path)

    def make_inspection(self, root):
        image = root / "image.png"
        self.make_image(image)
        request = {
            "schema_version": "spatial_acquisition_request.v1",
            "request_id": str(uuid.uuid4()),
            "images": [
                {
                    "image_id": "view-01",
                    "path": str(image.resolve()),
                    "sha256": sha256_file(image),
                }
            ],
            "space_type": "test_room",
            "engine_config": {"run_legacy_extraction": False},
        }
        request_path = root / "request.json"
        request_path.write_text(json.dumps(request), encoding="utf-8")
        output = root / "inspection"
        run_acquisition(request_path, output, include_model_inspection=True)
        return output

    def test_inspect_and_solve_produce_bound_verified_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inspection_root = self.make_inspection(root)
            source_manifest = validate_bundle(inspection_root)
            self.assertIn(
                "model_spatial_inspection_v1",
                source_manifest["extensions"],
            )
            assessment = build_example(inspection_root)
            self.assertEqual(
                assessment["artifact_id"],
                semantic_identity(assessment),
            )
            assessment_path = root / "assessment.json"
            assessment_path.write_text(
                json.dumps(assessment),
                encoding="utf-8",
            )
            solved_root = root / "solved"
            solved_manifest = run_solve(
                inspection_root,
                assessment_path,
                solved_root,
            )
            replay_manifest = run_solve(
                inspection_root,
                assessment_path,
                root / "solved-replay",
            )
            self.assertNotEqual(
                source_manifest["manifest_id"],
                solved_manifest["manifest_id"],
            )
            self.assertEqual(
                solved_manifest["manifest_id"],
                replay_manifest["manifest_id"],
            )
            self.assertEqual(
                validate_bundle(solved_root)["manifest_id"],
                solved_manifest["manifest_id"],
            )
            self.assertEqual(
                set(solved_manifest["extensions"]),
                {
                    "cross_section_evidence_v2",
                    "model_assessment_verification_v1",
                    "model_spatial_assessment_v1",
                    "model_spatial_inspection_v1",
                    "observability_report_v1",
                    "pipeline_route_v1",
                    "semantic_feedback_recomputation_v1",
                    "spatial_layout_hypotheses_v2",
                },
            )
            route = read_json(solved_root / "pipeline_route.v1.json")
            verification = read_json(
                solved_root / "model_assessment_verification.v1.json"
            )
            self.assertEqual(
                route["selected_pipeline"]["pipeline_id"],
                "P0",
            )
            self.assertEqual(
                route["model_assessment"]["verification_artifact_id"],
                verification["artifact_id"],
            )
            self.assertFalse(
                verification["hard_gate_policy"][
                    "model_overrides_allowed"
                ]
            )
            feedback = read_json(
                solved_root
                / "semantic_feedback_recomputation.v1.json"
            )
            self.assertEqual(
                feedback["status"],
                "partial",
            )
            self.assertEqual(
                feedback["failure_reasons"],
                [],
            )
            quality = read_json(solved_root / "quality_report.json")
            self.assertEqual(
                quality["gates"][
                    "G15_semantic_feedback_recomputation"
                ]["status"],
                "partial",
            )

    def test_rejected_weak_anchor_invalidates_legacy_scale(self):
        images = [{"image_id": "view-01", "sha256": "1" * 64}]
        producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.2.0",
        }
        scale = {
            "artifact_id": "sha256:" + "2" * 64,
            "anchors": [
                {
                    "anchor_id": "view-01-anchor-001",
                    "image_id": "view-01",
                    "object_class": "person",
                    "source": "detected_object_prior",
                    "scale_level": "L5",
                    "confidence": 0.4,
                    "status": "applied",
                }
            ],
            "rejected_anchors": [],
            "calibration_reports": [
                {
                    "success": True,
                    "scale_factor": 1.2,
                }
            ],
            "warnings": [],
        }
        revised, legacy_usable = apply_assessment_to_scale(
            images,
            "request",
            producer,
            scale,
            [
                {
                    "assessment_id": "anchor-review-01",
                    "evidence_anchor_id": "view-01-anchor-001",
                    "decision": "rejected",
                }
            ],
        )
        self.assertFalse(legacy_usable)
        self.assertEqual(revised["anchors"], [])
        self.assertEqual(revised["status"], "unavailable")
        self.assertTrue(
            revised["calibration_reports"][0][
                "invalidated_by_model_assessment"
            ]
        )

    def test_assessment_cannot_bind_to_a_different_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inspection_root = self.make_inspection(root)
            manifest = validate_bundle(inspection_root)
            inspection_ref = manifest["extensions"][
                "model_spatial_inspection_v1"
            ]
            inspection = read_json(
                inspection_root / inspection_ref["path"]
            )
            assessment = build_example(inspection_root)
            assessment["inspection_manifest_id"] = "sha256:" + "0" * 64
            assessment["artifact_id"] = ""
            with self.assertRaisesRegex(
                ContractError,
                "assessment_inspection_manifest_id_mismatch",
            ):
                normalize_model_spatial_assessment(
                    assessment,
                    manifest,
                    inspection,
                )

    def test_model_cannot_reject_user_measurement(self):
        images = [{"image_id": "view-01", "sha256": "1" * 64}]
        producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.2.0",
        }
        verification = verify_model_spatial_assessment(
            images,
            "request",
            producer,
            "sha256:" + "2" * 64,
            {
                "artifact_id": "sha256:" + "3" * 64,
                "status": "passed",
                "confidence": 0.9,
                "anchor_assessments": [
                    {
                        "assessment_id": "reject-measurement",
                        "image_id": "view-01",
                        "evidence_anchor_id": "measured-height",
                        "object_class": "space_height",
                        "decision": "rejected",
                        "dimension_prior": None,
                        "confidence": 0.9,
                    }
                ],
                "surface_role_assessments": [],
                "structural_line_hints": [],
                "camera_assessments": [],
                "recommended_pipeline": {"pipeline_id": "P2"},
                "missing_observations": [],
            },
            {
                "views": [
                    {
                        "image_id": "view-01",
                        "selected_camera_hypothesis_id": "camera-01",
                        "camera_hypotheses": [
                            {
                                "camera_hypothesis_id": "camera-01",
                                "intrinsics": {
                                    "source": "assumed_fov",
                                    "confidence": 0.3,
                                },
                            }
                        ],
                    }
                ]
            },
            {"views": []},
            {"lines": []},
            {
                "anchors": [
                    {
                        "anchor_id": "measured-height",
                        "image_id": "view-01",
                        "source": "user_measurement",
                        "status": "applied",
                    }
                ]
            },
            {
                "selected_pipeline": {"pipeline_id": "P2"},
                "pipeline_evaluations": [
                    {"pipeline_id": "P2", "eligible": True}
                ],
            },
        )
        self.assertEqual(
            verification["rejected_suggestions"][0]["reason"],
            "model_cannot_reject_user_measurement",
        )
        self.assertEqual(
            verification["verified_anchor_assessments"],
            [],
        )

    def test_unmatched_model_line_is_rejected_not_promoted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inspection_root = self.make_inspection(root)
            assessment = build_example(inspection_root)
            assessment["structural_line_hints"] = [
                {
                    "hint_id": "line-hint-01",
                    "image_id": "view-01",
                    "source_line_id": None,
                    "role": "floor_wall",
                    "side": "left",
                    "segment_normalized": [
                        [0.05, 0.05],
                        [0.10, 0.05],
                    ],
                    "confidence": 0.90,
                    "reasons": ["visual_boundary_candidate"],
                }
            ]
            assessment["artifact_id"] = ""
            assessment_path = root / "assessment.json"
            assessment_path.write_text(
                json.dumps(assessment),
                encoding="utf-8",
            )
            solved_root = root / "solved"
            run_solve(inspection_root, assessment_path, solved_root)
            verification = read_json(
                solved_root / "model_assessment_verification.v1.json"
            )
            self.assertEqual(
                verification["verified_structural_line_hints"],
                [],
            )
            self.assertEqual(
                verification["rejected_suggestions"][0]["reason"],
                "no_nearby_algorithmic_line",
            )

    def test_proposed_anchor_interval_is_checked_but_stays_nonmetric(self):
        images = [{"image_id": "view-01", "sha256": "1" * 64}]
        producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.3.0",
        }
        assessment = {
            "artifact_id": "sha256:" + "3" * 64,
            "status": "passed",
            "confidence": 0.8,
            "anchor_assessments": [
                {
                    "assessment_id": "handrail-01",
                    "image_id": "view-01",
                    "evidence_anchor_id": None,
                    "object_class": "moving_walkway_handrail",
                    "decision": "proposed",
                    "bbox_normalized": [0.1, 0.4, 0.8, 0.7],
                    "dimension_prior": {
                        "kind": "height",
                        "minimum": 0.85,
                        "maximum": 1.1,
                        "unit": "meter",
                        "source": "vlm_prior",
                    },
                    "confidence": 0.7,
                }
            ],
            "surface_role_assessments": [],
            "structural_line_hints": [],
            "camera_assessments": [],
            "recommended_pipeline": {"pipeline_id": "P0"},
            "missing_observations": [],
        }
        verification = verify_model_spatial_assessment(
            images,
            "request",
            producer,
            "sha256:" + "2" * 64,
            assessment,
            {
                "views": [
                    {
                        "image_id": "view-01",
                        "selected_camera_hypothesis_id": "camera-01",
                        "camera_hypotheses": [
                            {
                                "camera_hypothesis_id": "camera-01",
                                "image_width": 1000,
                                "image_height": 800,
                                "intrinsics": {
                                    "source": "assumed_fov",
                                    "confidence": 0.3,
                                },
                            }
                        ],
                    }
                ]
            },
            {"views": []},
            {"lines": []},
            {"anchors": []},
            {
                "selected_pipeline": {"pipeline_id": "P0"},
                "pipeline_evaluations": [
                    {"pipeline_id": "P0", "eligible": True}
                ],
            },
        )
        anchor = verification["verified_anchor_assessments"][0]
        self.assertEqual(anchor["decision"], "candidate_prior")
        self.assertEqual(
            anchor["verification"],
            "bounded_image_and_interval_policy",
        )
        self.assertFalse(anchor["usable_as_metric_measurement"])
        self.assertEqual(
            anchor["interval_validation"]["matched_class_policy"],
            "handrail",
        )

    def test_proposed_anchor_interval_conflicting_with_class_is_rejected(self):
        images = [{"image_id": "view-01", "sha256": "1" * 64}]
        producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.3.0",
        }
        verification = verify_model_spatial_assessment(
            images,
            "request",
            producer,
            "sha256:" + "2" * 64,
            {
                "artifact_id": "sha256:" + "3" * 64,
                "status": "passed",
                "confidence": 0.8,
                "anchor_assessments": [
                    {
                        "assessment_id": "door-width-invalid",
                        "image_id": "view-01",
                        "evidence_anchor_id": None,
                        "object_class": "door",
                        "decision": "proposed",
                        "bbox_normalized": [0.1, 0.1, 0.4, 0.9],
                        "dimension_prior": {
                            "kind": "width",
                            "minimum": 4.0,
                            "maximum": 5.0,
                            "unit": "meter",
                            "source": "vlm_prior",
                        },
                        "confidence": 0.7,
                    }
                ],
                "surface_role_assessments": [],
                "structural_line_hints": [],
                "camera_assessments": [],
                "recommended_pipeline": {"pipeline_id": "P0"},
                "missing_observations": [],
            },
            {
                "views": [
                    {
                        "image_id": "view-01",
                        "selected_camera_hypothesis_id": "camera-01",
                        "camera_hypotheses": [
                            {
                                "camera_hypothesis_id": "camera-01",
                                "image_width": 1000,
                                "image_height": 800,
                                "intrinsics": {
                                    "source": "assumed_fov",
                                    "confidence": 0.3,
                                },
                            }
                        ],
                    }
                ]
            },
            {"views": []},
            {"lines": []},
            {"anchors": []},
            {
                "selected_pipeline": {"pipeline_id": "P0"},
                "pipeline_evaluations": [
                    {"pipeline_id": "P0", "eligible": True}
                ],
            },
        )
        self.assertEqual(
            verification["verified_anchor_assessments"],
            [],
        )
        self.assertEqual(
            verification["rejected_suggestions"][0]["reason"],
            "dimension_prior_conflicts_with_object_class_policy",
        )


if __name__ == "__main__":
    unittest.main()
