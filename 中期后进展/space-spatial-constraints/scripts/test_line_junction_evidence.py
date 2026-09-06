import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from line_junction_evidence import (
    detect_junctions,
    detect_lsd_candidates,
    estimate_vanishing_points,
)


class LineJunctionEvidenceTests(unittest.TestCase):
    def line(self, index, start, end):
        return {
            "line_id": f"line-{index}",
            "image_id": "view-01",
            "endpoints_px": [list(start), list(end)],
            "image_width": 200,
            "image_height": 120,
            "status": "passed",
            "confidence": 0.8,
            "source": "semantic_depth_fused",
        }

    def test_estimates_multiple_vanishing_direction_clusters(self):
        lines = [
            self.line(1, (0, 0), (100, 60)),
            self.line(2, (0, 20), (100, 60)),
            self.line(3, (0, 40), (100, 60)),
            self.line(4, (200, 0), (100, 60)),
            self.line(5, (200, 20), (100, 60)),
            self.line(6, (200, 40), (100, 60)),
        ]
        points = estimate_vanishing_points(lines, 200, 120, 0.01)
        self.assertGreaterEqual(len(points), 1)
        self.assertGreaterEqual(len(points[0]["inlier_line_ids"]), 3)

    def test_junction_binds_incident_lines(self):
        lines = [
            self.line(1, (10, 60), (100, 60)),
            self.line(2, (100, 10), (100, 60)),
        ]
        junctions = detect_junctions(lines, 200, 120)
        self.assertEqual(len(junctions), 1)
        self.assertEqual(set(junctions[0]["incident_line_ids"]), {"line-1", "line-2"})
        self.assertEqual(junctions[0]["type"], "L")

    def test_lsd_texture_line_is_not_passed_without_structural_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "image.png"
            image = np.zeros((120, 200, 3), dtype=np.uint8)
            cv2.line(image, (10, 60), (190, 60), (255, 255, 255), 3)
            cv2.imencode(".png", image)[1].tofile(str(path))
            lines = detect_lsd_candidates(path, None, "view-01")
            self.assertTrue(lines)
            self.assertTrue(all(item["status"] == "partial" for item in lines))
            self.assertTrue(
                all("outside_semantic_boundary_band" in item["rejection_reasons"] for item in lines)
            )


if __name__ == "__main__":
    unittest.main()
