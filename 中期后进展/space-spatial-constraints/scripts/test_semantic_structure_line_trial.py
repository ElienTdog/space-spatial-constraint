#!/usr/bin/env python3
"""Focused tests for native semantic-pair interfaces."""

import unittest

import numpy as np

from semantic_structure_line_trial import depth_curvature_response, extract_semantic_lines, pair_interface_mask, person_exclusion_mask, score_depth_near_line


class SemanticStructureLineTrialTests(unittest.TestCase):
    def test_pair_interface_marks_only_adjacent_surface_pair(self) -> None:
        labels = np.array([[5, 5, 0], [5, 3, 0]], dtype=np.uint8)
        interface = pair_interface_mask(labels, 5, 0)
        self.assertGreater(int(np.count_nonzero(interface)), 0)
        floor_wall = pair_interface_mask(labels, 3, 0)
        self.assertGreater(int(np.count_nonzero(floor_wall)), 0)

    def test_extracts_long_wall_ceiling_candidate(self) -> None:
        labels = np.zeros((40, 40), dtype=np.uint8)
        labels[:20, :] = 5
        _, candidates = extract_semantic_lines(labels, (400, 400))
        self.assertTrue(any(item["boundary"] == "ceiling_wall" for item in candidates))

    def test_depth_crease_scores_semantic_line(self) -> None:
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[:, 50:] = 1.0
        response, statistics = depth_curvature_response(depth)
        candidate = {"image_endpoints": [[50.0, 10.0], [50.0, 90.0]]}
        evidence = score_depth_near_line(candidate, response, statistics["p75"])
        self.assertTrue(evidence["supported"])

    def test_person_exclusion_mask_expands_box(self) -> None:
        import json
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "people.json"
            path.write_text(json.dumps({"references": [{"bbox": [10, 10, 20, 20]}]}), encoding="utf-8")
            mask = person_exclusion_mask(path, (40, 40), padding_px=2)
            self.assertTrue(mask[8, 8])
            self.assertFalse(mask[7, 7])


if __name__ == "__main__":
    unittest.main()
