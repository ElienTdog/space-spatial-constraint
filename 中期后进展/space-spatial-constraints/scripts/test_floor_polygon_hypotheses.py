import unittest

from floor_polygon_hypotheses import build_floor_polygon


def plane(plane_id, role, normal, offset, observation="observed"):
    images = ["view-01", "view-02"] if observation == "cross_view" else ["view-01"]
    return {
        "plane_id": plane_id,
        "role": role,
        "normal": normal,
        "offset": offset,
        "observation_status": observation,
        "support_image_ids": images,
        "source_evidence_ids": [f"evidence:{plane_id}"],
        "confidence": 0.8,
    }


class FloorPolygonHypothesisTests(unittest.TestCase):
    def test_single_view_polygon_is_kept_open(self):
        floor = plane("floor", "floor", [0.0, 0.0, 1.0], 0.0)
        walls = [
            plane("wall-x", "wall_or_glass", [1.0, 0.0, 0.0], -2.0),
            plane("wall-y", "wall_or_glass", [0.0, 1.0, 0.0], -3.0),
            plane("wall-diagonal", "wall_or_glass", [0.7, 0.7, 0.0], -5.0),
        ]
        polygon = build_floor_polygon(floor, walls, "polygon-01")
        self.assertFalse(polygon["closed"])
        self.assertTrue(polygon["open_boundary_ids"])
        self.assertIn(
            polygon["space_geometry_type"],
            {"open_partial", "non_manhattan"},
        )

    def test_cross_view_triangle_may_close_without_defaults(self):
        floor = plane(
            "floor",
            "floor",
            [0.0, 0.0, 1.0],
            0.0,
            "cross_view",
        )
        walls = [
            plane(
                "wall-x",
                "wall_or_glass",
                [1.0, 0.0, 0.0],
                -2.0,
                "cross_view",
            ),
            plane(
                "wall-y",
                "wall_or_glass",
                [0.0, 1.0, 0.0],
                -3.0,
                "cross_view",
            ),
            plane(
                "wall-diagonal",
                "wall_or_glass",
                [0.7, 0.7, 0.0],
                -5.0,
                "cross_view",
            ),
        ]
        polygon = build_floor_polygon(floor, walls, "polygon-01")
        self.assertTrue(polygon["closed"])
        self.assertEqual(polygon["open_boundary_ids"], [])
        self.assertGreaterEqual(len(polygon["vertices"]), 3)
        self.assertEqual(len(polygon["edges"]), len(polygon["vertices"]))
        self.assertTrue(
            all(item["status"] != "bounded_default" for item in polygon["edges"])
        )


if __name__ == "__main__":
    unittest.main()
