import tempfile
import unittest
from pathlib import Path

import numpy as np

from plane_region_growing import (
    build_piecewise_plane_candidates,
    normal_region_masks,
)


class PlaneRegionGrowingTests(unittest.TestCase):
    def camera(self):
        return {
            "camera_hypothesis_id": "camera-01",
            "intrinsics": {
                "fx": 100.0,
                "fy": 100.0,
                "cx": 50.0,
                "cy": 40.0,
            },
        }

    def test_normal_bins_split_one_semantic_component(self):
        mask = np.ones((80, 100), dtype=bool)
        normals = np.zeros((80, 100, 3), dtype=np.float32)
        normals[:, :50] = [0.0, 0.0, 1.0]
        normals[:, 50:] = [1.0, 0.0, 0.0]
        regions = normal_region_masks(
            mask,
            normals,
            np.ones((80, 100), dtype=bool),
            minimum_pixels=100,
        )
        self.assertGreaterEqual(len(regions), 2)

    def test_piecewise_plane_candidates_are_camera_bound(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            labels = np.zeros((80, 100), dtype=np.uint8)
            depth = np.ones((80, 100), dtype=np.float32)
            depth[:, 50:] = np.tile(
                np.linspace(1.0, 3.0, 50, dtype=np.float32),
                (80, 1),
            )
            labels_path = root / "labels.npy"
            depth_path = root / "depth.npy"
            np.save(labels_path, labels)
            np.save(depth_path, depth)
            planes, report = build_piecewise_plane_candidates(
                {
                    "image_id": "view-01",
                    "normalized_width": 100,
                    "normalized_height": 80,
                },
                {
                    "labels_path": labels_path,
                    "depth_path": depth_path,
                },
                self.camera(),
            )
            self.assertEqual(report["status"], "partial")
            self.assertTrue(planes)
            self.assertTrue(
                all(
                    item["camera_hypothesis_id"] == "camera-01"
                    for item in planes
                )
            )
            self.assertTrue(
                all(item["observation_status"] == "observed" for item in planes)
            )


if __name__ == "__main__":
    unittest.main()
