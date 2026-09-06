import unittest

import cv2
import numpy as np

from semantic_feedback_solver import (
    apply_camera_assessment,
    refine_structural_line,
    surface_region_constraints,
)


class SemanticFeedbackSolverTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.line(
            self.image,
            (16, 120),
            (304, 120),
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        floor = np.zeros((240, 320), dtype=bool)
        floor[120:, :] = True
        wall = np.zeros((240, 320), dtype=bool)
        wall[:120, :] = True
        self.masks = {
            "floor": floor,
            "wall_or_glass": wall,
        }
        self.source_line = {
            "line_id": "view-01-line-01",
            "image_id": "view-01",
            "endpoints_px": [[16.0, 130.0], [304.0, 130.0]],
            "image_width": 320,
            "image_height": 240,
            "role": "floor_wall",
            "side": "left",
            "source": "rgb_lsd",
            "status": "partial",
            "confidence": 0.5,
            "rejection_reasons": ["outside_semantic_boundary_band"],
        }
        self.hint = {
            "hint_id": "hint-01",
            "image_id": "view-01",
            "source_line_id": "view-01-line-01",
            "role": "floor_wall",
            "side": "left",
            "segment_normalized": [
                [0.05, 0.5],
                [0.95, 0.5],
            ],
            "confidence": 0.85,
        }

    def test_line_hint_is_search_window_not_output_geometry(self):
        refined, report = refine_structural_line(
            self.image,
            self.masks,
            self.source_line,
            self.hint,
        )
        self.assertIsNotNone(refined)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(
            refined["source"],
            "semantic_feedback_local_refit",
        )
        y_values = [
            point[1]
            for point in refined["endpoints_px"]
        ]
        self.assertTrue(all(abs(value - 120.0) < 5.0 for value in y_values))
        self.assertNotEqual(
            refined["endpoints_px"],
            [
                [16.0, 120.0],
                [304.0, 120.0],
            ],
        )
        self.assertGreaterEqual(
            refined["feedback_refinement"]["rgb_edge_support"],
            0.25,
        )

    def test_line_hint_without_semantic_contact_is_rejected(self):
        refined, report = refine_structural_line(
            self.image,
            {"floor": self.masks["floor"]},
            self.source_line,
            self.hint,
        )
        self.assertIsNone(refined)
        self.assertEqual(
            report["reason"],
            "semantic_contact_masks_unavailable",
        )

    def test_surface_constraints_only_use_verified_acceptance(self):
        constraints = surface_region_constraints(
            {
                "verified_surface_role_assessments": [
                    {
                        "assessment_id": "surface-01",
                        "image_id": "view-01",
                        "surface_role": "floor",
                        "decision": "accepted",
                        "usable_as_observed_surface": True,
                        "region_normalized": [0.0, 0.5, 1.0, 1.0],
                        "confidence": 0.9,
                    },
                    {
                        "assessment_id": "surface-02",
                        "image_id": "view-01",
                        "surface_role": "ceiling",
                        "decision": "uncertain",
                        "usable_as_observed_surface": False,
                        "region_normalized": [0.0, 0.0, 1.0, 0.5],
                        "confidence": 0.4,
                    },
                ]
            }
        )
        self.assertEqual(set(constraints["view-01"]), {"floor"})
        self.assertEqual(
            constraints["view-01"]["floor"][0]["assessment_id"],
            "surface-01",
        )

    def test_camera_selection_only_uses_existing_verified_candidate(self):
        images = [{"image_id": "view-01", "sha256": "1" * 64}]
        producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.3.0",
        }
        camera = {
            "schema_version": "camera_evidence.v1",
            "artifact_id": "sha256:" + "2" * 64,
            "request_id": "request",
            "input_images": images,
            "input_set_digest": "3" * 64,
            "status": "partial",
            "confidence": 0.3,
            "producer": producer,
            "views": [
                {
                    "image_id": "view-01",
                    "selected_camera_hypothesis_id": "camera-65",
                    "camera_hypotheses": [
                        {"camera_hypothesis_id": "camera-65"},
                        {"camera_hypothesis_id": "camera-75"},
                    ],
                }
            ],
            "warnings": [],
            "failure_reasons": [],
        }
        verification = {
            "artifact_id": "sha256:" + "4" * 64,
            "accepted_camera_assessments": [
                {
                    "image_id": "view-01",
                    "camera_hypothesis_id": "camera-75",
                    "verification": "existing_camera_hypothesis",
                }
            ],
        }
        revised, selections, applied = apply_camera_assessment(
            images,
            "request",
            producer,
            camera,
            verification,
        )
        self.assertTrue(applied)
        self.assertTrue(selections[0]["changed"])
        self.assertEqual(
            revised["views"][0]["selected_camera_hypothesis_id"],
            "camera-75",
        )
        self.assertEqual(
            revised["source_camera_artifact_id"],
            camera["artifact_id"],
        )


if __name__ == "__main__":
    unittest.main()
