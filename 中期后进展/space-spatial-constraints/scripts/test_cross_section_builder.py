import unittest

from cross_section_builder import build_cross_sections


def plane(plane_id, role, normal, offset, centroid):
    return {
        "plane_id": plane_id,
        "role": role,
        "normal": normal,
        "offset": offset,
        "centroid": centroid,
        "confidence": 0.8,
    }


class CrossSectionBuilderTests(unittest.TestCase):
    def hypothesis(self, planes):
        return {
            "hypothesis_id": "layout-01",
            "plane_node_ids": [item["plane_id"] for item in planes],
            "confidence": 0.5,
        }

    def test_one_side_plane_keeps_width_unavailable(self):
        planes = [
            plane("floor", "floor", [0.0, 0.0, 1.0], 0.0, [0.0, 0.0, 0.0]),
            plane("ceiling", "ceiling", [0.0, 0.0, -1.0], -3.0, [0.0, 0.0, 3.0]),
            plane("wall-left", "wall_or_glass", [1.0, 0.0, 0.0], 2.0, [-2.0, 1.0, 1.0]),
        ]
        sections = build_cross_sections(planes, self.hypothesis(planes))
        self.assertTrue(sections)
        self.assertTrue(all(item["local_width"] is None for item in sections))
        self.assertTrue(
            all("local_width_unavailable" in item["warnings"] for item in sections)
        )

    def test_two_side_planes_produce_local_width(self):
        planes = [
            plane("floor", "floor", [0.0, 0.0, 1.0], 0.0, [0.0, 0.0, 0.0]),
            plane("wall-left", "wall_or_glass", [1.0, 0.0, 0.0], 2.0, [-2.0, 1.0, 1.0]),
            plane("wall-right", "wall_or_glass", [-1.0, 0.0, 0.0], 3.0, [3.0, 1.0, 1.0]),
        ]
        sections = build_cross_sections(planes, self.hypothesis(planes))
        self.assertTrue(sections)
        self.assertTrue(all(item["local_width"] == 5.0 for item in sections))


if __name__ == "__main__":
    unittest.main()
