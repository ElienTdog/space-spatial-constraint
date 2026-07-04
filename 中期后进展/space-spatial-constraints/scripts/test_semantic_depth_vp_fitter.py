#!/usr/bin/env python3
"""Tests for semantic-depth fitting primitives."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_depth_vp_fitter import (
    anchor_candidates,
    build_anchor_slice_frame,
    fit_weighted_line,
    intersections,
    line_distances,
    line_from_points,
    native_depth_curvature,
    projective_slice_corners,
    save_image,
    select_person_anchor,
    semantic_depth_vp_quality,
)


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

    def test_quality_gate_accepts_four_roles_but_warns_low_support(self) -> None:
        lines = []
        for side in ("left", "right"):
            for role in ("ceiling_wall", "floor_wall"):
                score = 1.5 if (side, role) == ("left", "floor_wall") else 12.0
                lines.append({
                    "id": f"{side}_{role}",
                    "side": side,
                    "boundary_kind": role,
                    "status": "accepted",
                    "evidence": {
                        "semantic_depth_support_score": score,
                        "inlier_count": 80,
                        "native_span_px": 70.0,
                    },
                })
        result = semantic_depth_vp_quality(lines, {"accepted": True})
        self.assertTrue(result["passed"])
        self.assertIn("semantic_depth_vp_left_floor_wall_low_support", result["warnings"])

    def test_select_person_anchor_accepts_detector_reference_object(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "references.json"
            path.write_text(json.dumps({"references": [{"name": "person_a", "class": "person", "bbox": [10, 10, 30, 70], "confidence": 0.9}]}), encoding="utf-8")
            anchor = select_person_anchor(path, np.full((100, 100), 5.0, dtype=np.float32), (100, 100))
            self.assertIsNotNone(anchor)
            self.assertEqual(anchor["anchor_pixel"], [20.0, 70.0])
            self.assertEqual(anchor["selection_reason"], "person_bottom_center_ground_contact")

    def test_explicit_person_anchor_name_is_honored(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "references.json"
            path.write_text(json.dumps({"references": [
                {"name": "yolo_person_1", "class": "person", "bbox": [10, 10, 30, 80], "confidence": 0.95},
                {"name": "yolo_person_5", "class": "person", "bbox": [60, 10, 80, 70], "confidence": 0.80},
            ]}), encoding="utf-8")
            anchor = select_person_anchor(path, np.full((100, 100), 5.0, dtype=np.float32), (100, 100), "yolo_person_5")
            self.assertIsNotNone(anchor)
            self.assertEqual(anchor["name"], "yolo_person_5")
            self.assertTrue(anchor["explicitly_requested"])

    def test_non_person_anchor_is_reported_but_not_eligible(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "references.json"
            path.write_text(json.dumps({"references": [{"name": "gate_sign", "class": "sign", "bbox": [20, 20, 60, 40], "confidence": 0.9}]}), encoding="utf-8")
            candidates = anchor_candidates(path, np.full((100, 100), 5.0, dtype=np.float32), (100, 100), "gate_sign")
            self.assertEqual(candidates[0]["anchor_type"], "non_person")
            self.assertFalse(candidates[0]["eligible_for_slice"])
            self.assertIn("non_person_anchor_without_ground_contact_not_used_for_slice", candidates[0]["warnings"])

    def test_projective_slice_corners_lie_on_structure_lines(self) -> None:
        lines = [
            {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[80.0, 230.0], [100.0, 250.0]]},
            {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[300.0, 250.0], [320.0, 230.0]]},
            {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[100.0, 100.0], [130.0, 130.0]]},
            {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[300.0, 100.0], [270.0, 130.0]]},
        ]
        result = projective_slice_corners(lines, [200.0, 250.0], (400, 400))
        self.assertTrue(result["success"])
        self.assertEqual(result["corners_pixel"]["left_floor"], [100.0, 250.0])
        self.assertEqual(result["corners_pixel"]["right_floor"], [300.0, 250.0])
        self.assertEqual(result["corners_pixel"]["left_ceiling"], [100.0, 100.0])
        self.assertEqual(result["corners_pixel"]["right_ceiling"], [300.0, 100.0])
        indexed = {line["id"]: line for line in lines}
        for corner_name, evidence in result["projective_intersection_evidence"].items():
            structure_line = line_from_points(
                np.asarray(indexed[evidence["structure_line_id"]]["image_endpoints"][0], dtype=np.float64),
                np.asarray(indexed[evidence["structure_line_id"]]["image_endpoints"][1], dtype=np.float64),
            )
            pixel = np.asarray(result["corners_pixel"][corner_name], dtype=np.float64)[None, :]
            self.assertLess(float(line_distances(structure_line, pixel)[0]), 1e-6)
            self.assertFalse(evidence["outside_image"])

    def test_projective_slice_allows_outside_image_intersections(self) -> None:
        lines = [
            {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[80.0, 200.0], [120.0, 180.0]]},
            {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[300.0, 250.0], [320.0, 230.0]]},
            {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[0.0, 100.0], [40.0, 120.0]]},
            {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[300.0, 100.0], [270.0, 130.0]]},
        ]
        result = projective_slice_corners(lines, [200.0, 250.0], (400, 400))
        self.assertTrue(result["success"])
        self.assertLess(result["corners_pixel"]["left_floor"][0], 0.0)
        self.assertTrue(result["projective_intersection_evidence"]["left_floor"]["outside_image"])

    def test_projective_slice_frame_uses_structure_line_intersections(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "image.png"
            save_image(image_path, np.zeros((400, 400, 3), dtype=np.uint8))
            references_path = root / "references.json"
            references_path.write_text(json.dumps({"references": [{"name": "person_a", "class": "person", "bbox": [190, 200, 210, 250], "confidence": 0.9}]}), encoding="utf-8")
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[80.0, 230.0], [100.0, 250.0]], "inferred_segments": []},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[300.0, 250.0], [320.0, 230.0]], "inferred_segments": []},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[100.0, 100.0], [130.0, 130.0]], "inferred_segments": []},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[300.0, 100.0], [270.0, 130.0]], "inferred_segments": []},
            ]
            metric_depth = np.full((400, 400), 4.0, dtype=np.float32)
            result = build_anchor_slice_frame(
                image_path=image_path,
                lines=lines,
                references_path=references_path,
                metric_depth=metric_depth,
                camera={"fx": 200.0, "fy": 200.0, "cx": 200.0, "cy": 200.0},
                fallback_dimensions={"height": 3.0, "visible_depth": 8.0},
                overlay_path=root / "slice.png",
            )
            self.assertTrue(result["success"])
            self.assertEqual(result["dimensions"]["method"], "semantic_depth_vp_projective_anchor_slice")
            self.assertNotIn("slice_y", result["dimensions"])
            self.assertEqual(result["slice_plane"]["type"], "projective_anchor_slice")
            self.assertEqual(set(result["slice_corners_pixel"]), {"left_floor", "right_floor", "left_ceiling", "right_ceiling"})
            self.assertNotIn("floor_y_correction_m", result)
            self.assertNotIn("raw_slice_intersections_pixel", result)
            self.assertEqual(result["slice_corners_pixel"]["left_floor"], [100.0, 250.0])
            self.assertEqual(result["slice_corners_pixel"]["right_floor"], [300.0, 250.0])
            self.assertGreater(result["dimensions"]["width"], 0)
            self.assertIn("projective_intersection_evidence", result)
            self.assertTrue((root / "slice.png").exists())


if __name__ == "__main__":
    unittest.main()
