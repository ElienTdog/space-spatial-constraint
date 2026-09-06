import unittest

from camera_geometry import build_camera_evidence
from camera_hypothesis_search import rank_camera_plane_hypotheses


class CameraHypothesisSearchTests(unittest.TestCase):
    def setUp(self):
        self.views = [
            {
                "image_id": "view-01",
                "sha256": "1" * 64,
                "normalized_width": 1000,
                "normalized_height": 800,
                "exif": {},
            }
        ]
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }

    def test_no_exif_produces_bounded_fov_candidates(self):
        payload, primary = build_camera_evidence(
            self.views,
            "request",
            self.producer,
            65.0,
            bounded_fov_candidates=[45.0, 55.0, 65.0, 75.0, 85.0],
        )
        candidates = payload["views"][0]["camera_hypotheses"]
        self.assertEqual(
            [item["intrinsics"]["fov_degrees"] for item in candidates],
            [65.0, 55.0, 75.0, 45.0, 85.0],
        )
        self.assertEqual(
            primary["view-01"]["camera_hypothesis_id"],
            "view-01-camera-assumed-fov",
        )
        self.assertTrue(all(item["status"] == "partial" for item in candidates))

    def test_joint_ranking_is_deterministic(self):
        payload, _ = build_camera_evidence(
            self.views,
            "request",
            self.producer,
            65.0,
            bounded_fov_candidates=[55.0, 65.0, 75.0],
        )
        candidates = payload["views"][0]["camera_hypotheses"]
        planes_by_camera = {
            item["camera_hypothesis_id"]: [
                {
                    "semantic_role": "floor",
                    "normal": [0.0, 0.0, 1.0],
                    "confidence": 0.8,
                    "mean_residual": 0.001,
                    "ransac_threshold": 0.01,
                },
                {
                    "semantic_role": "ceiling",
                    "normal": [0.0, 0.0, -1.0],
                    "confidence": 0.7,
                    "mean_residual": 0.001,
                    "ransac_threshold": 0.01,
                },
            ]
            for item in candidates
        }
        frame = {
            "vanishing_points": [
                {
                    "confidence": 0.7,
                    "normalized_residual": 0.002,
                    "axis": "longitudinal",
                    "status": "passed",
                }
            ]
        }
        first = rank_camera_plane_hypotheses(
            candidates,
            planes_by_camera,
            frame,
        )
        second = rank_camera_plane_hypotheses(
            candidates,
            planes_by_camera,
            frame,
        )
        self.assertEqual(
            [item["camera_hypothesis_id"] for item in first],
            [item["camera_hypothesis_id"] for item in second],
        )
        self.assertEqual(
            [item["joint_rank"] for item in first],
            [1, 2, 3],
        )

    def test_wall_only_plane_set_does_not_produce_nan(self):
        payload, _ = build_camera_evidence(
            self.views,
            "request",
            self.producer,
            65.0,
            bounded_fov_candidates=[65.0],
        )
        candidates = payload["views"][0]["camera_hypotheses"]
        planes = {
            candidates[0]["camera_hypothesis_id"]: [
                {
                    "semantic_role": "wall_or_glass",
                    "normal": [1.0, 0.0, 0.0],
                    "confidence": 0.6,
                    "mean_residual": 0.01,
                    "ransac_threshold": 0.02,
                }
            ]
        }
        ranked = rank_camera_plane_hypotheses(candidates, planes, {})
        self.assertGreaterEqual(ranked[0]["joint_score"], 0.0)
        self.assertLessEqual(ranked[0]["joint_score"], 1.0)


if __name__ == "__main__":
    unittest.main()
