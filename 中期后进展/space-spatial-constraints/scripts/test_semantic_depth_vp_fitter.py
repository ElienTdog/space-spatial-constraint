#!/usr/bin/env python3
"""Tests for semantic-depth fitting primitives."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_depth_vp_fitter import (
    attach_side_boundary_visibility,
    anchor_candidates,
    build_anchor_slice_frame,
    fit_weighted_line,
    fit_evidence_weighted_aligned_slice_rectangle,
    final_spatial_overview_geometry,
    intersections,
    line_distances,
    line_from_points,
    native_depth_curvature,
    projective_slice_corners,
    run_structure_refinement_loop,
    save_image,
    select_person_anchor,
    semantic_boundary_evidence,
    semantic_interface_contact_points,
    semantic_depth_vp_quality,
)


class SemanticDepthVpFitterTests(unittest.TestCase):
    def refinement_fixture(self, semantic_boundary: bool = True):
        height, width = 40, 60
        vp = np.array([30.0, 15.0])

        def item(side, role, endpoint, accepted=True, contrast=0.9):
            line = line_from_points(vp, np.asarray(endpoint, dtype=np.float64))
            points = np.linspace(vp, np.asarray(endpoint, dtype=np.float64), 28)
            return {
                "role": role,
                "side": side,
                "line": line,
                "inliers": np.ones(len(points), dtype=bool),
                "score": 20.0,
                "native_endpoints": [vp.tolist(), list(endpoint)],
                "accepted": accepted,
                "rejection_reasons": [] if accepted else ["insufficient_semantic_boundary_contrast"],
                "semantic_boundary_evidence": {"boundary_contrast_score": contrast, "same_surface_score": 0.1},
            }

        raw = [
            item("left", "floor_wall", [10.0, 30.0]),
            item("right", "floor_wall", [50.0, 30.0]),
            item("right", "ceiling_wall", [50.0, 10.0]),
            item("left", "ceiling_wall", [10.0, 3.0], accepted=False, contrast=0.1),
        ]
        probabilities = {name: np.zeros((height, width), dtype=np.float32) for name in ("floor", "ceiling", "wall", "windowpane")}
        for y in range(height):
            for x in range(width):
                if semantic_boundary and y <= 0.25 * x + 7.5:
                    probabilities["ceiling"][y, x] = 1.0
                elif semantic_boundary:
                    probabilities["wall"][y, x] = 1.0
                else:
                    probabilities["ceiling"][y, x] = 1.0
        points = np.array([[x, 0.25 * x + 7.5] for x in np.linspace(8.0, 28.0, 28)], dtype=np.float64)
        context = {"search": {("ceiling_wall", "left"): {"points": points, "weights": np.ones(len(points), dtype=np.float64)}}}
        return raw, probabilities, context, (height, width)

    def refinement_references(self, root: Path) -> Path:
        path = root / "references.json"
        path.write_text(json.dumps({"references": [{"class": "person", "confidence": 0.9, "bbox": [28, 18, 32, 30]}]}), encoding="utf-8")
        return path

    def test_refinement_recovers_semantic_rectangle_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw, probabilities, context, shape = self.refinement_fixture(semantic_boundary=True)
            refined, _, audit = run_structure_refinement_loop(
                raw, intersections(raw[:3], shape), context, probabilities,
                self.refinement_references(Path(temporary)), shape, shape,
            )
        target = next(item for item in refined if item["side"] == "left" and item["role"] == "ceiling_wall")
        self.assertTrue(target["accepted"])
        self.assertEqual(audit["iterations"][0]["stop_reason"], "refinement_candidate_accepted")
        self.assertLessEqual(target["rectangle_height_difference_ratio"], 0.12)

    def test_refinement_rejects_rectangular_candidate_without_semantic_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw, probabilities, context, shape = self.refinement_fixture(semantic_boundary=False)
            refined, _, audit = run_structure_refinement_loop(
                raw, intersections(raw[:3], shape), context, probabilities,
                self.refinement_references(Path(temporary)), shape, shape,
            )
        target = next(item for item in refined if item["side"] == "left" and item["role"] == "ceiling_wall")
        self.assertFalse(target["accepted"])
        self.assertEqual(audit["stop_reason"], "refinement_best_available_baseline_retained")
        self.assertIn("insufficient_semantic_boundary_contrast", audit["iterations"][0]["candidates"][0]["hard_rejection_reasons"])

    def test_refinement_skips_when_baseline_is_already_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            raw, probabilities, context, shape = self.refinement_fixture(semantic_boundary=True)
            raw[-1]["accepted"] = True
            raw[-1]["rejection_reasons"] = []
            raw[-1]["line"] = line_from_points(np.array([30.0, 15.0]), np.array([10.0, 10.0]))
            raw[-1]["native_endpoints"] = [[30.0, 15.0], [10.0, 10.0]]
            _, _, audit = run_structure_refinement_loop(
                raw, intersections(raw, shape), context, probabilities,
                self.refinement_references(Path(temporary)), shape, shape,
            )
        self.assertEqual(audit["stop_reason"], "all_structure_boundaries_accepted")
        self.assertEqual(audit["iterations"], [])

    def test_final_overview_shows_all_structure_lines_and_rejected_rectangular_slice(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            references = self.refinement_references(Path(temporary))
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[10.0, 30.0], [30.0, 15.0]]},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[50.0, 30.0], [30.0, 15.0]]},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[10.0, 10.0], [30.0, 15.0]]},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[50.0, 10.0], [30.0, 15.0]]},
            ]
            overview = final_spatial_overview_geometry(
                lines,
                references,
                (40, 60),
                {"passed": False, "rejected": [{"reason": "refinement_rectangle_height_disagreement"}]},
                {"enabled": True, "stop_reason": "test", "final_rectangle_height_difference_ratio": 0.2},
            )
        self.assertEqual(overview["status"], "rejected_needs_manual_review")
        self.assertEqual(len(overview["structure_line_ids"]), 4)
        self.assertIsNotNone(overview["projective_slice"])
        rect = overview["rectangular_display_slice"]["image_quad"]
        self.assertEqual(rect["ceiling_left"][1], rect["ceiling_right"][1])

    def test_final_overview_marks_refinement_output_as_best_available(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            references = self.refinement_references(Path(temporary))
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[10.0, 30.0], [30.0, 15.0]]},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[50.0, 30.0], [30.0, 15.0]]},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[10.0, 8.0], [30.0, 15.0]]},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[50.0, 10.0], [30.0, 15.0]]},
            ]
            overview = final_spatial_overview_geometry(
                lines, references, (40, 60), {"passed": True, "rejected": []},
                {"output_policy": "best_available", "enabled": True, "stop_reason": "test", "final_rectangle_height_difference_ratio": 0.2},
            )
        self.assertEqual(overview["status"], "best_available_estimate")
        self.assertTrue(overview["rectangular_display_slice"]["display_only"])

    def test_best_available_overview_draws_slice_from_real_partial_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            references = self.refinement_references(Path(temporary))
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[10.0, 30.0], [30.0, 15.0]]},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "partial", "image_endpoints": [[50.0, 30.0], [30.0, 15.0]], "rejection_reasons": ["insufficient_semantic_boundary_contrast"]},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[10.0, 10.0], [30.0, 15.0]]},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[50.0, 10.0], [30.0, 15.0]]},
            ]
            overview = final_spatial_overview_geometry(
                lines, references, (40, 60), {"passed": False, "rejected": []},
                {"output_policy": "best_available", "enabled": True, "stop_reason": "test", "final_rectangle_height_difference_ratio": None},
            )
        self.assertIsNotNone(overview["projective_slice"])
        self.assertEqual(overview["projective_slice"]["evidence_policy"], "best_available_includes_partial_structure_boundary")
        self.assertEqual(overview["projective_slice"]["partial_boundary_ids"], ["right_floor_wall"])

    def test_best_available_overview_repairs_crossed_partial_floor_with_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            references = Path(temporary) / "references.json"
            references.write_text(json.dumps({"references": [{"class": "person", "confidence": 0.9, "bbox": [48, 70, 52, 90]}]}), encoding="utf-8")
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[10.0, 70.0], [30.0, 60.0]]},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "partial", "image_endpoints": [[80.0, 60.0], [100.0, 55.0]]},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[10.0, 30.0], [30.0, 40.0]]},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[90.0, 30.0], [70.0, 40.0]]},
            ]
            overview = final_spatial_overview_geometry(
                lines, references, (100, 100), {"passed": False, "rejected": []},
                {"output_policy": "best_available", "enabled": True, "stop_reason": "test", "final_rectangle_height_difference_ratio": None},
            )
        self.assertEqual(overview["projective_slice"]["evidence_policy"], "best_available_aligned_view_symmetry_floor_completion")
        self.assertEqual(overview["projective_slice"]["symmetry_inferred_boundary_id"], "right_floor_wall")
        self.assertTrue(overview["rectangular_display_slice"]["display_only"])

    def test_best_available_overview_tries_lower_ranked_person_when_top_anchor_fails_geometry(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            references = Path(temporary) / "references.json"
            references.write_text(json.dumps({"references": [
                {"name": "person_bad", "class": "person", "confidence": 0.99, "bbox": [48, 80, 52, 95]},
                {"name": "person_good", "class": "person", "confidence": 0.50, "bbox": [48, 65, 52, 75]},
            ]}), encoding="utf-8")
            lines = [
                {"id": "left_floor_wall", "side": "left", "boundary_kind": "floor_wall", "status": "accepted", "image_endpoints": [[10.0, 80.0], [30.0, 70.0]]},
                {"id": "right_floor_wall", "side": "right", "boundary_kind": "floor_wall", "status": "partial", "image_endpoints": [[80.0, 60.0], [100.0, 55.0]]},
                {"id": "left_ceiling_wall", "side": "left", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[10.0, 30.0], [30.0, 40.0]]},
                {"id": "right_ceiling_wall", "side": "right", "boundary_kind": "ceiling_wall", "status": "accepted", "image_endpoints": [[90.0, 30.0], [70.0, 40.0]]},
            ]
            overview = final_spatial_overview_geometry(
                lines, references, (100, 100), {"passed": False, "rejected": []},
                {"output_policy": "best_available", "enabled": True, "stop_reason": "test", "final_rectangle_height_difference_ratio": None},
            )
        self.assertEqual(overview["anchor"]["name"], "person_good")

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
                        "boundary_contrast_score": 0.80,
                        "same_surface_score": 0.10,
                    },
                })
        result = semantic_depth_vp_quality(lines, {"accepted": True})
        self.assertTrue(result["passed"])
        self.assertIn("semantic_depth_vp_left_floor_wall_low_support", result["warnings"])

    def test_semantic_boundary_evidence_accepts_floor_wall_interface(self) -> None:
        probabilities = {
            "floor": np.zeros((40, 60), dtype=np.float32),
            "ceiling": np.zeros((40, 60), dtype=np.float32),
            "wall": np.zeros((40, 60), dtype=np.float32),
            "windowpane": np.zeros((40, 60), dtype=np.float32),
        }
        probabilities["wall"][:20, :] = 1.0
        probabilities["floor"][20:, :] = 1.0
        endpoints = [[5.0, 20.0], [55.0, 20.0]]
        evidence = semantic_boundary_evidence(probabilities, "floor_wall", line_from_points(np.asarray(endpoints[0]), np.asarray(endpoints[1])), endpoints)
        self.assertGreaterEqual(evidence["boundary_contrast_score"], 0.80)
        self.assertLess(evidence["same_surface_score"], 0.20)

    def test_semantic_boundary_evidence_rejects_ceiling_internal_line(self) -> None:
        probabilities = {
            "floor": np.zeros((40, 60), dtype=np.float32),
            "ceiling": np.ones((40, 60), dtype=np.float32),
            "wall": np.zeros((40, 60), dtype=np.float32),
            "windowpane": np.zeros((40, 60), dtype=np.float32),
        }
        endpoints = [[5.0, 12.0], [55.0, 12.0]]
        evidence = semantic_boundary_evidence(probabilities, "ceiling_wall", line_from_points(np.asarray(endpoints[0]), np.asarray(endpoints[1])), endpoints)
        self.assertLess(evidence["boundary_contrast_score"], 0.10)
        self.assertGreater(evidence["same_surface_score"], 0.90)

    def test_semantic_interface_contact_removes_short_outlier_fragment_before_fit(self) -> None:
        labels = np.zeros((50, 80), dtype=np.uint8)
        labels[:25, :] = 5  # ceiling
        labels[25:, :] = 3  # floor
        labels[3:12, 62:70] = 5
        labels[12:21, 62:70] = 0  # short, unrelated ceiling-wall fragment
        ids = {"wall": 0, "windowpane": 8, "ceiling": 5, "floor": 3}
        support = np.ones(labels.shape, dtype=np.float32)
        points, _, audit = semantic_interface_contact_points(
            labels, ids, support, np.zeros(labels.shape, dtype=bool), "ceiling_wall", "right"
        )
        self.assertEqual(audit["source"], "semantic_surface_contact")
        self.assertGreater(audit["pre_fit_rejected_point_count"], 0)
        self.assertLess(float(np.median(points[:, 1])), 27.0)

    def test_floor_boundary_requires_observation_in_its_outer_side_band(self) -> None:
        candidate = {"role": "floor_wall", "side": "left", "inliers": np.ones(12, dtype=bool), "accepted": True, "rejection_reasons": []}
        points = np.c_[np.linspace(42.0, 48.0, 12), np.linspace(20.0, 24.0, 12)]
        attach_side_boundary_visibility(candidate, points, native_width=100)
        self.assertFalse(candidate["side_boundary_visibility"]["passed"])
        self.assertFalse(candidate["accepted"])
        self.assertIn("boundary_not_observed_in_expected_side_region", candidate["rejection_reasons"])

    def test_evidence_weighted_rectangle_prefers_strong_ceiling_evidence(self) -> None:
        lines = [
            {"side": "left", "boundary_kind": "floor_wall", "status": "partial", "image_endpoints": [[0.0, 90.0], [20.0, 100.0]], "evidence": {"boundary_contrast_score": 0.05, "inlier_count": 12}},
            {"side": "right", "boundary_kind": "floor_wall", "status": "partial", "image_endpoints": [[180.0, 100.0], [200.0, 90.0]], "evidence": {"boundary_contrast_score": 0.05, "inlier_count": 12}},
            {"side": "left", "boundary_kind": "ceiling_wall", "status": "partial", "image_endpoints": [[0.0, 30.0], [20.0, 40.0]], "evidence": {"boundary_contrast_score": 0.95, "inlier_count": 100}},
            {"side": "right", "boundary_kind": "ceiling_wall", "status": "partial", "image_endpoints": [[180.0, 40.0], [200.0, 30.0]], "evidence": {"boundary_contrast_score": 0.95, "inlier_count": 100}},
        ]
        result = fit_evidence_weighted_aligned_slice_rectangle(lines, [100.0, 100.0])
        self.assertIsNotNone(result)
        assert result is not None
        self.assertEqual(result["method"], "evidence_weighted_aligned_rectangle_fit")
        self.assertGreater(result["fit_evidence"]["line_weights"]["left_ceiling"], result["fit_evidence"]["line_weights"]["left_floor"])

    def test_quality_gate_rejects_wall_internal_line(self) -> None:
        lines = []
        for side in ("left", "right"):
            for role in ("ceiling_wall", "floor_wall"):
                lines.append({
                    "id": f"{side}_{role}",
                    "side": side,
                    "boundary_kind": role,
                    "status": "accepted",
                    "evidence": {
                        "semantic_depth_support_score": 12.0,
                        "inlier_count": 80,
                        "native_span_px": 70.0,
                        "boundary_contrast_score": 0.80,
                        "same_surface_score": 0.10,
                    },
                })
        lines[0]["evidence"]["boundary_contrast_score"] = 0.02
        lines[0]["evidence"]["same_surface_score"] = 0.95
        result = semantic_depth_vp_quality(lines, {"accepted": True})
        self.assertFalse(result["passed"])
        self.assertIn("insufficient_semantic_boundary_contrast", result["rejected"][0]["reasons"])
        self.assertIn("same_semantic_surface_on_both_sides", result["rejected"][0]["reasons"])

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
