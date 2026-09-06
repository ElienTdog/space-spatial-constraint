import unittest

from reconstruction_seeds import build_reconstruction_seed_evidence


class ReconstructionSeedTests(unittest.TestCase):
    def setUp(self):
        self.images = [{"image_id": "view-01", "sha256": "1" * 64}]
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }
        self.cameras = {
            "view-01": {"camera_hypothesis_id": "view-01-camera-assumed-fov"}
        }

    def build(
        self,
        scale_level="L5",
        dimensions=None,
        route=None,
        scale_evidence=None,
    ):
        return build_reconstruction_seed_evidence(
            self.images,
            "request",
            self.producer,
            self.cameras,
            {"unit": "relative", "width": None, "height": 1.0, "visible_depth": None},
            dimensions
            or {"width": 6.0, "height": 4.0, "visible_depth": 20.0},
            scale_level,
            0.2 if scale_level == "L5" else 0.85,
            3,
            ["floor", "ceiling"],
            route=route,
            scale_evidence=scale_evidence,
        )

    def test_weak_scale_is_estimate_only_with_three_unique_seeds(self):
        payload = self.build()
        self.assertEqual(payload["model_class"], "EstimateOnly")
        self.assertEqual(payload["status"], "partial")
        self.assertEqual(len(payload["seeds"]), 3)
        self.assertEqual(
            len({item["parameter_digest"] for item in payload["seeds"]}),
            3,
        )
        self.assertTrue(
            all(item["seed_confidence"] <= 0.2 for item in payload["seeds"])
        )

    def test_non_positive_depth_uses_explicit_bounded_default(self):
        payload = self.build(
            dimensions={"width": 6.0, "height": 4.0, "visible_depth": 0.0}
        )
        depth = payload["seeds"][0]["parameters"]["depth"]
        self.assertEqual(depth["source"], "bounded_default")
        self.assertEqual(depth["confidence"], 0.0)

    def test_strong_scale_can_produce_dimensioned_model(self):
        payload = self.build(
            scale_level="L1",
            dimensions={"width": 6.0, "height": 4.0, "depth": 20.0},
        )
        self.assertEqual(payload["model_class"], "DimensionedModel")
        self.assertEqual(payload["status"], "passed")
        self.assertEqual(payload["recommended_search_radius_ratio"], 0.10)

    def test_visible_depth_is_not_promoted_to_full_room_depth(self):
        payload = self.build(scale_level="L1")
        self.assertEqual(payload["model_class"], "EstimateOnly")
        self.assertEqual(
            payload["seeds"][0]["parameters"]["depth"]["source"],
            "bounded_default",
        )
        self.assertIn(
            "visible_depth_not_used_as_full_room_depth",
            payload["metric_hypotheses"][0]["warnings"],
        )

    def test_degenerate_scale_and_out_of_policy_values_are_not_clipped(self):
        payload = self.build(
            dimensions={
                "width": 34.4,
                "height": 11.16,
                "visible_depth": 3.4,
            },
            scale_evidence={
                "anchors": [],
                "calibration_reports": [
                    {
                        "success": False,
                        "scale_factor": 0.0,
                        "degenerate_zero_slope": True,
                    }
                ],
            },
        )
        metric = payload["metric_hypotheses"][0]
        self.assertIsNone(metric["values"]["width"])
        self.assertIsNone(metric["values"]["height"])
        self.assertEqual(metric["rejected_values"]["width"], 34.4)
        self.assertEqual(
            payload["seeds"][0]["parameters"]["width"]["source"],
            "bounded_default",
        )
        self.assertEqual(payload["seeds"][0]["parameters"]["width"]["value"], 10.0)

    def test_route_ranked_camera_is_used_by_seed(self):
        route = {
            "artifact_id": "sha256:" + "2" * 64,
            "selected_pipeline": {
                "pipeline_id": "P0",
                "camera_hypothesis_ids": ["view-01-camera-fov-45"],
                "recommended_search_radius_ratio": 0.30,
            },
        }
        payload = self.build(route=route)
        self.assertEqual(
            payload["seeds"][0]["camera_hypothesis_id"],
            "view-01-camera-fov-45",
        )
        self.assertEqual(payload["selected_pipeline"], "P0")


if __name__ == "__main__":
    unittest.main()
