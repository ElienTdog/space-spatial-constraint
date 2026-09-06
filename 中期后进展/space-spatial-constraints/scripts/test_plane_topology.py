import tempfile
import unittest
from pathlib import Path

import numpy as np

from plane_topology import (
    align_relative_depth_to_sfm,
    build_plane_and_topology_evidence,
    fit_plane_ransac,
    merge_cross_view_planes,
    relative_dimensions_from_planes,
    relative_range_from_depth,
)
from multiview_geometry import FeatureSet


class PlaneTopologyTests(unittest.TestCase):
    def test_ransac_recovers_plane_with_outliers(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(-2, 2, 300)
        y = rng.uniform(-2, 2, 300)
        z = 1.5 + rng.normal(0, 0.002, 300)
        points = np.column_stack([x, y, z])
        points[:20] = rng.uniform(-3, 3, (20, 3))
        result = fit_plane_ransac(points, seed=7)
        self.assertIsNotNone(result)
        self.assertGreater(result["inlier_ratio"], 0.85)
        self.assertGreater(abs(result["normal"][2]), 0.95)

    def test_ransac_rejects_non_finite_or_zero_support_scores(self):
        points = np.asarray(
            [[float(index), 0.0, 0.0] for index in range(40)],
            dtype=np.float64,
        )
        self.assertIsNone(fit_plane_ransac(points, seed=3))

    def test_relative_depth_never_becomes_meter(self):
        depth = np.linspace(0.1, 2.0, 100, dtype=np.float32).reshape((10, 10))
        relative, report = relative_range_from_depth(depth)
        self.assertEqual(report["unit"], "relative")
        self.assertEqual(report["source_depth_kind"], "relative")
        self.assertAlmostEqual(float(np.median(relative)), 1.0, places=5)

    def test_partial_single_view_plane_graph_is_not_forced_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels = np.zeros((100, 120), dtype=np.uint8)
            labels[50:, :] = 3
            labels[:20, :] = 5
            depth = np.tile(np.linspace(2.0, 0.2, 120, dtype=np.float32), (100, 1))
            labels_path = root / "labels.npy"
            depth_path = root / "depth.npy"
            np.save(labels_path, labels)
            np.save(depth_path, depth)
            view = {
                "image_id": "view-01",
                "sha256": "1" * 64,
                "normalized_width": 120,
                "normalized_height": 100,
            }
            camera = {
                "intrinsics": {
                    "fx": 100.0,
                    "fy": 100.0,
                    "cx": 60.0,
                    "cy": 50.0,
                }
            }
            producer = {
                "engine": "space-spatial-constraints",
                "engine_version": "1.0.0",
            }
            planes, topology, dimensions = build_plane_and_topology_evidence(
                [view],
                {
                    "view-01": {
                        "labels_path": labels_path,
                        "depth_path": depth_path,
                    }
                },
                {"view-01": camera},
                {"status": "unavailable", "camera_poses": {}, "scale_status": "relative"},
                "request",
                producer,
            )
            self.assertEqual(planes["status"], "partial")
            self.assertFalse(topology["closure"]["is_closed"])
            self.assertEqual(dimensions["unit"], "relative")

    def test_width_requires_two_parallel_wall_planes(self):
        plane = {
            "plane_id": "wall-a",
            "semantic_role": "wall_or_glass",
            "normal": [1.0, 0.0, 0.0],
            "relative_offset": 1.0,
            "centroid": [0.0, 1.0, 0.0],
        }
        one = relative_dimensions_from_planes([plane])
        self.assertIsNone(one["width"])
        second = dict(
            plane,
            plane_id="wall-b",
            relative_offset=-2.0,
            centroid=[1.0, 2.0, 0.0],
        )
        two = relative_dimensions_from_planes([plane, second])
        self.assertEqual(two["width"], 3.0)

    def test_plane_distance_is_invariant_to_normal_sign(self):
        floor = {
            "plane_id": "floor",
            "image_id": "view-01",
            "semantic_role": "floor",
            "normal": [0.0, 0.0, 1.0],
            "relative_offset": 0.2,
            "centroid": [0.0, 0.0, -0.2],
        }
        ceiling = {
            "plane_id": "ceiling",
            "image_id": "view-01",
            "semantic_role": "ceiling",
            "normal": [0.0, 0.0, -1.0],
            "relative_offset": -0.8,
            "centroid": [0.0, 0.0, -0.8],
        }
        result = relative_dimensions_from_planes([floor, ceiling])
        self.assertEqual(result["height"], 0.6)

    def test_aligns_relative_depth_to_sparse_sfm_without_claiming_meter(self):
        relative = np.tile(np.linspace(1.0, 3.0, 20), (20, 1)).astype(np.float32)
        points = np.asarray([[x, 10.0] for x in range(2, 18)], dtype=np.float64)
        features = FeatureSet(
            "view-01",
            points,
            np.empty((len(points), 0)),
            "sift",
            1.0,
            1.0,
        )
        tracks = {
            index: {"view-01": index, "view-02": index}
            for index in range(len(points))
        }
        targets = relative[10, 2:18] * 2.5 + 0.7
        landmarks = {
            index: np.asarray([0.0, 0.0, float(target)])
            for index, target in enumerate(targets)
        }
        aligned, report = align_relative_depth_to_sfm(
            "view-01",
            relative,
            {
                "features": {"view-01": features},
                "tracks": tracks,
                "landmarks": landmarks,
                "poses": {"view-01": (np.eye(3), np.zeros(3))},
            },
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["unit"], "relative")
        self.assertAlmostEqual(report["scale"], 2.5, places=4)
        self.assertAlmostEqual(report["shift"], 0.7, places=4)
        self.assertTrue(np.all(aligned > 0))

    def test_cross_view_duplicate_planes_form_one_group(self):
        first = {
            "plane_id": "view-01-wall",
            "image_id": "view-01",
            "semantic_role": "wall_or_glass",
            "normal": [1.0, 0.0, 0.0],
            "relative_offset": 2.0,
            "centroid": [2.0, 1.0, 0.0],
            "confidence": 0.7,
        }
        second = {
            **first,
            "plane_id": "view-02-wall",
            "image_id": "view-02",
            "relative_offset": 2.05,
        }
        groups = merge_cross_view_planes([first, second], "passed")
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["status"], "passed")
        self.assertEqual(len(groups[0]["view_ids"]), 2)


if __name__ == "__main__":
    unittest.main()
