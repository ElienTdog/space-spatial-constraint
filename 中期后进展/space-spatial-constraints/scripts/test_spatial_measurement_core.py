import unittest

import numpy as np

from spatial_measurement_core import (
    CameraModel,
    distance_from_reference_height,
    robust_depth_calibration,
)


class SpatialMeasurementCoreTests(unittest.TestCase):
    def test_vertical_reference_uses_fy(self):
        camera = CameraModel(
            width=1000,
            height=800,
            fx=1000.0,
            fy=600.0,
            cx=500.0,
            cy=400.0,
            source="test",
        )
        self.assertAlmostEqual(
            distance_from_reference_height(120.0, 1.8, camera),
            9.0,
        )

    def test_zero_slope_depth_calibration_is_rejected(self):
        depth = np.zeros((20, 20), dtype=np.float32)
        references = [
            {
                "name": "first",
                "coords": [5, 5],
                "distance": 3.0,
                "weight": 1.0,
            },
            {
                "name": "second",
                "coords": [15, 15],
                "distance": 3.0,
                "weight": 1.0,
            },
        ]
        report = robust_depth_calibration(depth, references)
        self.assertFalse(report["success"])
        self.assertIn(
            "degenerate_depth_calibration_slope",
            report["failure_reasons"],
        )


if __name__ == "__main__":
    unittest.main()
