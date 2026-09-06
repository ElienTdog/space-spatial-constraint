import unittest

import cv2
import numpy as np

from multiview_geometry import (
    FeatureSet,
    _register_view_pnp,
    analyze_pair,
    bundle_adjust_two_view,
    connected_view_groups,
)


class MultiviewGeometryTests(unittest.TestCase):
    def setUp(self):
        self.camera = {
            "intrinsics": {
                "fx": 500.0,
                "fy": 500.0,
                "cx": 320.0,
                "cy": 240.0,
            }
        }
        self.config = {
            "feature_ratio_test": 0.75,
            "minimum_pair_inliers": 20,
            "minimum_pair_inlier_ratio": 0.30,
            "ransac_diagonal_ratio": 0.0015,
            "minimum_cheirality_ratio": 0.60,
            "minimum_parallax_degrees": 0.5,
        }

    def synthetic_features(self):
        rng = np.random.default_rng(42)
        points = np.column_stack(
            [
                rng.uniform(-2.0, 2.0, 80),
                rng.uniform(-1.5, 1.5, 80),
                rng.uniform(4.0, 10.0, 80),
            ]
        )
        rotation, _ = cv2.Rodrigues(np.asarray([0.01, 0.04, -0.01]))
        translation = np.asarray([0.7, 0.02, 0.01])

        def project(values, r, t):
            camera_points = (r @ values.T).T + t[None, :]
            return np.column_stack(
                [
                    500.0 * camera_points[:, 0] / camera_points[:, 2] + 320.0,
                    500.0 * camera_points[:, 1] / camera_points[:, 2] + 240.0,
                ]
            )

        first_points = project(points, np.eye(3), np.zeros(3))
        second_points = project(points, rotation, translation)
        descriptors = np.eye(80, dtype=np.float32)
        return (
            FeatureSet("view-01", first_points, descriptors, "sift", 1.0, 1.0),
            FeatureSet("view-02", second_points, descriptors.copy(), "sift", 1.0, 1.0),
        )

    def test_recovers_non_degenerate_two_view_geometry(self):
        first, second = self.synthetic_features()
        public, runtime = analyze_pair(
            first,
            second,
            self.camera,
            self.camera,
            (640, 480),
            (640, 480),
            self.config,
        )
        self.assertEqual(public["status"], "passed")
        self.assertGreaterEqual(public["inlier_count"], 70)
        self.assertGreater(public["median_parallax_degrees"], 0.5)
        self.assertIsNotNone(runtime["rotation"])

    def test_duplicate_images_are_not_treated_as_3d(self):
        first, second = self.synthetic_features()
        public, _ = analyze_pair(
            first,
            second,
            self.camera,
            self.camera,
            (640, 480),
            (640, 480),
            self.config,
            duplicate_content=True,
        )
        self.assertEqual(public["status"], "unavailable")
        self.assertIn("duplicate_image_content", public["failure_reasons"])

    def test_disconnected_views_remain_separate_groups(self):
        groups = connected_view_groups(
            ["a", "b", "c"],
            [{"image_ids": ["a", "b"], "status": "passed"}],
        )
        self.assertEqual(groups, [["a", "b"], ["c"]])

    def test_two_view_bundle_adjustment_reduces_reprojection_error(self):
        first, second = self.synthetic_features()
        normalized_first = np.column_stack(
            [
                (first.points[:, 0] - 320.0) / 500.0,
                (first.points[:, 1] - 240.0) / 500.0,
            ]
        )
        normalized_second = np.column_stack(
            [
                (second.points[:, 0] - 320.0) / 500.0,
                (second.points[:, 1] - 240.0) / 500.0,
            ]
        )
        rotation, _ = cv2.Rodrigues(np.asarray([0.01, 0.04, -0.01]))
        translation = np.asarray([0.7, 0.02, 0.01])
        points, valid = __import__("multiview_geometry")._triangulate(
            normalized_first,
            normalized_second,
            rotation,
            translation,
        )
        result = bundle_adjust_two_view(
            points[valid],
            normalized_first[valid],
            normalized_second[valid],
            rotation,
            translation / np.linalg.norm(translation),
        )
        self.assertIn(result["status"], {"passed", "partial"})
        self.assertLessEqual(result["rmse_after"], result["rmse_before"] + 1e-8)

    def test_registers_third_view_from_2d_3d_tracks(self):
        rng = np.random.default_rng(9)
        landmarks = {
            index: np.asarray(
                [
                    rng.uniform(-2.0, 2.0),
                    rng.uniform(-1.0, 1.0),
                    rng.uniform(4.0, 8.0),
                ]
            )
            for index in range(30)
        }
        rotation, _ = cv2.Rodrigues(np.asarray([0.02, -0.03, 0.01]))
        translation = np.asarray([0.4, -0.05, 0.1])
        camera_points = np.asarray(
            [rotation @ landmarks[index] + translation for index in range(30)]
        )
        pixels = np.column_stack(
            [
                500.0 * camera_points[:, 0] / camera_points[:, 2] + 320.0,
                500.0 * camera_points[:, 1] / camera_points[:, 2] + 240.0,
            ]
        )
        features = {
            "view-03": FeatureSet(
                "view-03",
                pixels,
                np.empty((30, 0)),
                "sift",
                1.0,
                1.0,
            )
        }
        tracks = {
            index: {"view-01": index, "view-03": index}
            for index in range(30)
        }
        result = _register_view_pnp(
            "view-03",
            tracks,
            landmarks,
            features,
            self.camera,
            2.0,
        )
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result[2], 25)
        self.assertLess(result[3], 0.1)


if __name__ == "__main__":
    unittest.main()
