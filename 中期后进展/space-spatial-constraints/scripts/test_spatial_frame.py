#!/usr/bin/env python3
"""Focused tests for conservative spatial-frame estimation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from spatial_frame import (
    detect_structure_lines,
    estimate_spatial_frame_dimensions,
    select_origin_anchor,
)
from spatial_measurement_core import CameraModel


class SpatialFrameTests(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = CameraModel(
            width=200,
            height=160,
            fx=120.0,
            fy=120.0,
            cx=100.0,
            cy=80.0,
            source="test_camera",
        )
        self.depth = np.ones((160, 200), dtype=float) * 5.0

    def test_detects_horizontal_and_vertical_lines(self) -> None:
        import cv2

        image = np.zeros((160, 200, 3), dtype=np.uint8)
        cv2.line(image, (20, 30), (180, 30), (255, 255, 255), 3)
        cv2.line(image, (40, 20), (40, 150), (255, 255, 255), 3)

        report = detect_structure_lines(image, self.depth, min_length_ratio=0.08)
        orientations = {line["orientation"] for line in report["structure_lines_used"]}

        self.assertIn("horizontal", orientations)
        self.assertIn("vertical", orientations)

    def test_rejects_large_depth_jump_line(self) -> None:
        import cv2

        image = np.zeros((160, 200, 3), dtype=np.uint8)
        cv2.line(image, (20, 80), (180, 80), (255, 255, 255), 3)
        depth = self.depth.copy()
        depth[:, 100:] = 50.0

        report = detect_structure_lines(image, depth, min_length_ratio=0.08)
        rejected_reasons = {line.get("rejected_reason") for line in report["structure_lines_rejected"]}

        self.assertIn("depth_jump_too_large", rejected_reasons)

    def test_person_anchor_uses_bottom_center(self) -> None:
        anchor = select_origin_anchor(
            [
                {
                    "name": "yolo_person_1",
                    "name_en": "person",
                    "bbox": [70, 40, 110, 140],
                    "weight": 0.8,
                }
            ],
            self.depth.shape,
        )

        self.assertEqual(anchor["measurement_point"], [90.0, 140.0])
        self.assertEqual(anchor["selection_reason"], "person_bottom_center")

    def test_spatial_frame_falls_back_without_boundary_lines(self) -> None:
        import cv2

        tmp = Path(tempfile.mkdtemp(prefix="spatial_frame_test_"))
        image_path = tmp / "blank.png"
        image = np.zeros((160, 200, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".png", image)
        self.assertTrue(ok)
        encoded.tofile(str(image_path))

        report = estimate_spatial_frame_dimensions(
            str(image_path),
            self.depth,
            self.camera,
            [{"name": "yolo_person_1", "name_en": "person", "bbox": [70, 40, 110, 140]}],
            {"width": 4.0, "height": 3.0, "visible_depth": 6.0, "method": "structure_slice_depth_contour"},
            min_length_ratio=0.08,
        )

        self.assertFalse(report["success"])
        self.assertIn("structure_frame_fallback_to_depth_slice", report["warnings"])
        self.assertEqual(report["dimensions"]["method"], "structure_slice_depth_contour")


if __name__ == "__main__":
    unittest.main()
