#!/usr/bin/env python3
"""Focused tests for measurement hint handling."""

from __future__ import annotations

import unittest

import numpy as np

from measurement_hints import (
    apply_space_height_hints,
    evaluate_segment_length_hints,
    prepare_measurement_hints,
)
from spatial_measurement_core import CameraModel


class MeasurementHintTests(unittest.TestCase):
    def setUp(self) -> None:
        self.camera = CameraModel(
            width=10,
            height=10,
            fx=10.0,
            fy=10.0,
            cx=5.0,
            cy=5.0,
            source="test_camera",
        )
        self.depth = np.tile(np.arange(10, dtype=float), (10, 1)) + 1.0
        self.references = [
            {
                "name": "known_box",
                "class": "person",
                "bbox": [2, 2, 4, 6],
            }
        ]

    def test_point_distance_hint_becomes_calibration_reference(self) -> None:
        report = prepare_measurement_hints(
            {
                "version": "measurement_hints.v1",
                "measurements": [
                    {
                        "id": "laser_point",
                        "type": "point_distance",
                        "value_m": 7.5,
                        "target": {"kind": "point", "point": [5, 5]},
                    }
                ],
            },
            self.references,
            self.depth,
            self.camera,
        )

        self.assertEqual(len(report["calibration_refs"]), 1)
        ref = report["calibration_refs"][0]
        self.assertEqual(ref["source"], "measurement_hint")
        self.assertEqual(ref["hint_type"], "point_distance")
        self.assertEqual(ref["coords"], (5, 5))
        self.assertEqual(ref["distance"], 7.5)
        self.assertEqual(report["rejected"], [])

    def test_object_height_hint_uses_target_bbox(self) -> None:
        report = prepare_measurement_hints(
            {
                "measurements": [
                    {
                        "id": "measured_person_height",
                        "type": "object_height",
                        "value_m": 1.8,
                        "target": {"kind": "reference", "name": "known_box"},
                    }
                ],
            },
            self.references,
            self.depth,
            self.camera,
        )

        ref = report["calibration_refs"][0]
        self.assertEqual(ref["bbox"], [2, 2, 4, 6])
        self.assertAlmostEqual(ref["distance"], 4.5)
        self.assertEqual(ref["real_height"], 1.8)

    def test_invalid_hint_is_rejected(self) -> None:
        report = prepare_measurement_hints(
            {"measurements": [{"id": "bad", "type": "point_distance", "value_m": -1}]},
            self.references,
            self.depth,
            self.camera,
        )

        self.assertEqual(report["calibration_refs"], [])
        self.assertEqual(report["rejected"][0]["rejected_reason"], "missing_or_invalid_value_m")

    def test_space_height_hint_overrides_missing_height(self) -> None:
        dims, used, warnings = apply_space_height_hints(
            {"height": None, "width": 4.0, "visible_depth": 8.0},
            [
                {
                    "id": "ceiling_height",
                    "type": "space_height",
                    "value_m": 2.8,
                    "uncertainty_m": 0.05,
                    "weight": 2.0,
                    "status": "accepted",
                }
            ],
        )

        self.assertEqual(dims["height"], 2.8)
        self.assertEqual(dims["height_source"], "measurement_hint:ceiling_height")
        self.assertEqual(used[0]["status"], "applied")
        self.assertIn("space_height_overrode_uncertain_estimate", warnings)

    def test_segment_length_hint_checks_metric_depth(self) -> None:
        hints = [
            {
                "id": "floor_mark",
                "type": "segment_length",
                "value_m": 1.0,
                "uncertainty_m": 0.05,
                "points": [(4, 5), (6, 5)],
                "status": "accepted",
            }
        ]
        metric_depth = np.ones((10, 10), dtype=float) * 5.0

        used, rejected, warnings = evaluate_segment_length_hints(hints, metric_depth, self.camera)

        self.assertEqual(rejected, [])
        self.assertEqual(warnings, [])
        self.assertEqual(used[0]["status"], "consistent")
        self.assertAlmostEqual(used[0]["predicted_length_m"], 1.0)


if __name__ == "__main__":
    unittest.main()
