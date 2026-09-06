import unittest

from plane_arrangement import build_plane_arrangement, three_plane_vertex


def plane(plane_id, role, normal, offset, observation="observed"):
    return {
        "plane_id": plane_id,
        "role": role,
        "normal": normal,
        "offset": offset,
        "unit": "relative",
        "observation_status": observation,
        "support_image_ids": ["view-01"],
        "source_evidence_ids": [f"evidence:{plane_id}"],
        "confidence": 0.8,
    }


class PlaneArrangementTests(unittest.TestCase):
    def test_plane_intersections_and_three_plane_vertex(self):
        floor = plane("floor", "floor", [0.0, 0.0, 1.0], 0.0)
        wall_x = plane("wall-x", "wall_or_glass", [1.0, 0.0, 0.0], -2.0)
        wall_y = plane("wall-y", "wall_or_glass", [0.0, 1.0, 0.0], -3.0)
        arrangement = build_plane_arrangement([floor, wall_x, wall_y])
        self.assertEqual(len(arrangement["intersection_edges"]), 3)
        self.assertEqual(len(arrangement["arrangement_vertices"]), 1)
        vertex = three_plane_vertex([floor, wall_x, wall_y])
        self.assertIsNotNone(vertex)
        self.assertEqual(
            [round(float(value), 6) for value in vertex[0]],
            [2.0, 3.0, 0.0],
        )

    def test_parallel_planes_do_not_create_intersection(self):
        first = plane("wall-a", "wall_or_glass", [1.0, 0.0, 0.0], -1.0)
        second = plane("wall-b", "wall_or_glass", [-1.0, 0.0, 0.0], -2.0)
        arrangement = build_plane_arrangement([first, second])
        self.assertEqual(arrangement["intersection_edges"], [])
        self.assertEqual(
            arrangement["plane_relations"][0]["type"],
            "parallel_to",
        )


if __name__ == "__main__":
    unittest.main()
