#!/usr/bin/env python3
"""Focused deterministic tests for V2-lite semantic-boundary line evaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from spatial_boundary_v2_lite import (
    V2LiteValidationError,
    make_artifact_manifest,
    build_semantic_boundary_bands,
    deduplicate_lsd_records,
    evaluate_lsd_lines,
    fit_main_vanishing_point,
    line_boundary_support,
    line_depth_neighborhood_valid_ratio,
    validate_artifact_manifest,
)


class SpatialBoundaryV2LiteTests(unittest.TestCase):
    def _perspective_labels(self) -> np.ndarray:
        labels = np.zeros((200, 200), dtype=np.uint8)
        cv2.fillConvexPoly(labels, np.array([[0, 0], [199, 0], [100, 100]], dtype=np.int32), 5)
        cv2.fillConvexPoly(labels, np.array([[0, 199], [199, 199], [100, 100]], dtype=np.int32), 3)
        return labels

    def test_boundary_bands_cover_both_semantic_interfaces(self) -> None:
        bands = build_semantic_boundary_bands(self._perspective_labels(), radius_px=4)
        self.assertTrue(bands["ceiling_wall"][50, 50])
        self.assertTrue(bands["floor_wall"][150, 50])
        self.assertFalse(bands["ceiling_wall"][180, 100])

    def test_support_assigns_correct_surface_boundary(self) -> None:
        bands = build_semantic_boundary_bands(self._perspective_labels(), radius_px=4)
        boundary, support, supports = line_boundary_support([0, 0, 100, 100], bands)
        self.assertEqual(boundary, "ceiling_wall")
        self.assertGreater(support, 0.9)
        self.assertLess(supports["floor_wall"], 0.2)

    def test_depth_neighborhood_does_not_require_depth_continuity(self) -> None:
        depth = np.ones((200, 200), dtype=np.float32) * 5.0
        depth[:, 100:] = 12.0
        ratio = line_depth_neighborhood_valid_ratio([0, 0, 199, 199], depth)
        self.assertEqual(ratio, 1.0)
        depth[:, :] = np.nan
        self.assertEqual(line_depth_neighborhood_valid_ratio([0, 0, 199, 199], depth), 0.0)

    def test_ransac_finds_shared_vanishing_point(self) -> None:
        lines = np.array([
            [0, 0, 100, 100],
            [199, 0, 100, 100],
            [0, 199, 100, 100],
            [199, 199, 100, 100],
            [0, 20, 0, 180],
        ], dtype=np.float32)
        vp = fit_main_vanishing_point(lines, distance_px=2.0)
        self.assertEqual(vp["main_vp"], [100.0, 100.0])
        self.assertEqual(len(vp["inlier_indices"]), 4)

    def test_ransac_rejects_far_intersection_of_nearly_parallel_lines(self) -> None:
        lines = np.array([
            [0, 50, 200, 50],
            [0, 52, 200, 52.01],
            [0, 54, 200, 54.02],
        ], dtype=np.float32)
        vp = fit_main_vanishing_point(lines, distance_px=2.0, image_shape=(200, 200))
        self.assertIsNone(vp["main_vp"])

    def test_evaluation_requires_both_boundary_types_and_vp(self) -> None:
        labels = self._perspective_labels()
        bands = build_semantic_boundary_bands(labels, radius_px=4)
        depth = np.ones((200, 200), dtype=np.float32) * 5.0
        lines = np.array([
            [0, 0, 100, 100],
            [199, 0, 100, 100],
            [0, 199, 100, 100],
            [199, 199, 100, 100],
            [20, 20, 30, 30],
        ], dtype=np.float32)
        report = evaluate_lsd_lines(lines, bands, depth, min_line_length_ratio=0.2)
        self.assertIsNotNone(report["vanishing_point"]["main_vp"])
        self.assertEqual(len(report["accepted"]), 4)
        self.assertEqual(report["accepted_boundaries"], ["ceiling_wall", "floor_wall"])
        self.assertIn("line_too_short", report["rejected"][0]["rejection_reasons"])

    def test_deduplication_excludes_overlapping_lsd_fragments_from_vp_votes(self) -> None:
        records = [
            {"raw_index": 0, "length_px": 100.0, "semantic_boundary": "ceiling_wall", "rejection_reasons": []},
            {"raw_index": 1, "length_px": 96.0, "semantic_boundary": "ceiling_wall", "rejection_reasons": []},
            {"raw_index": 2, "length_px": 100.0, "semantic_boundary": "floor_wall", "rejection_reasons": []},
        ]
        raw_lines = np.array([
            [0, 0, 100, 100],
            [2, 2, 98, 98],
            [0, 199, 100, 100],
        ], dtype=np.float32)
        representatives, duplicates = deduplicate_lsd_records(records, raw_lines)
        self.assertEqual([record["raw_index"] for record in representatives], [0, 2])
        self.assertEqual(duplicates[0]["duplicate_of_raw_index"], 0)

    def test_artifact_manifest_rejects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            artifact = run_dir / "artifact.bin"
            artifact.write_bytes(b"verified")
            from spatial_boundary_v2_lite import write_json
            write_json(run_dir / "artifact_manifest.json", make_artifact_manifest(run_dir, {"fixture": "true"}))
            validate_artifact_manifest(run_dir)
            artifact.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "artifact_sha256_mismatch"):
                validate_artifact_manifest(run_dir)

    def test_failure_error_keeps_diagnostics(self) -> None:
        error = V2LiteValidationError("no_usable_v2_lite_frame", {"floor_wall": 0})
        self.assertEqual(error.diagnostics, {"floor_wall": 0})


if __name__ == "__main__":
    unittest.main()
