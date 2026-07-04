#!/usr/bin/env python3
"""Deterministic geometry and evidence tests for the DeepLSD selection runner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from deeplsd_selection import (
    artifact_manifest,
    boundary_bands,
    fit_main_vanishing_point,
    line_band_support,
    validate_artifact_manifest,
)


class DeepLSDSelectionTest(unittest.TestCase):
    def test_boundary_bands_include_surface_intersection(self) -> None:
        labels = np.zeros((40, 40), dtype=np.uint8)
        labels[:12, :] = 5
        labels[30:, :] = 3
        bands = boundary_bands(labels, radius_px=2)
        self.assertTrue(bands["ceiling_wall"][12, 20])
        self.assertTrue(bands["floor_wall"][29, 20])
        self.assertFalse(bands["ceiling_wall"][35, 20])

    def test_line_band_support_prefers_matching_boundary(self) -> None:
        labels = np.zeros((40, 40), dtype=np.uint8)
        labels[:12, :] = 5
        labels[30:, :] = 3
        name, support, supports = line_band_support([2, 12, 37, 12], boundary_bands(labels, radius_px=2))
        self.assertEqual(name, "ceiling_wall")
        self.assertGreater(support, 0.95)
        self.assertLess(supports["floor_wall"], 0.1)

    def test_vp_ransac_finds_shared_intersection(self) -> None:
        lines = np.array([
            [0, 0, 100, 100],
            [0, 200, 100, 100],
            [200, 0, 100, 100],
            [200, 200, 100, 100],
            [0, 20, 0, 180],
        ], dtype=np.float32)
        vp = fit_main_vanishing_point(lines, distance_px=2.0)
        self.assertIsNotNone(vp["main_vp"])
        self.assertGreaterEqual(len(vp["inlier_indices"]), 4)
        self.assertAlmostEqual(vp["main_vp"][0], 100.0, places=3)
        self.assertAlmostEqual(vp["main_vp"][1], 100.0, places=3)

    def test_manifest_detects_hash_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            artifact = run_dir / "raw.bin"
            artifact.write_bytes(b"verified")
            from deeplsd_selection import write_json
            write_json(run_dir / "artifact_manifest.json", artifact_manifest(run_dir, {"fixture": "true"}))
            validate_artifact_manifest(run_dir)
            artifact.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "artifact_sha256_mismatch"):
                validate_artifact_manifest(run_dir)


if __name__ == "__main__":
    unittest.main()
