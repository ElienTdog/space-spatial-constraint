#!/usr/bin/env python3
"""Tests for semantic-depth fitting primitives."""

import unittest

import numpy as np

from semantic_depth_vp_fitter import fit_weighted_line, intersections, line_from_points, native_depth_curvature


class SemanticDepthVpFitterTests(unittest.TestCase):
    def test_weighted_ransac_recovers_line(self) -> None:
        x = np.linspace(0, 50, 80)
        points = np.c_[x, 0.5 * x + 4.0]
        points = np.vstack((points, [[5.0, 45.0], [40.0, 3.0]]))
        result = fit_weighted_line(points, np.ones(len(points)), seed=42)
        self.assertIsNotNone(result)
        self.assertGreater(int(result["inliers"].sum()), 70)

    def test_intersections_accept_shared_vp(self) -> None:
        vp = np.array([30.0, 20.0])
        lines = []
        for point in ([0.0, 0.0], [60.0, 0.0], [0.0, 50.0]):
            lines.append({"line": line_from_points(vp, np.asarray(point, dtype=np.float64))})
        result = intersections(lines, (80, 80))
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["point"][0], 30.0, places=4)

    def test_native_depth_curvature_preserves_shape(self) -> None:
        depth = np.ones((100, 120), dtype=np.float32)
        depth[:, 60:] = 2.0
        response, _ = native_depth_curvature(depth, (25, 30))
        self.assertEqual(response.shape, (25, 30))


if __name__ == "__main__":
    unittest.main()
