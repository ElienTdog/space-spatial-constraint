import unittest

from layout_hypothesis_search import (
    _observability_ratios,
    _rename_polygon,
    _signature,
)


class LayoutHypothesisSearchTests(unittest.TestCase):
    def test_geometry_signature_changes_with_camera_or_topology(self):
        first = _signature(
            {"camera": "camera-45", "planes": ["floor", "wall-a"]}
        )
        second = _signature(
            {"camera": "camera-65", "planes": ["floor", "wall-a"]}
        )
        third = _signature(
            {"camera": "camera-45", "planes": ["floor", "wall-b"]}
        )
        self.assertEqual(len({first, second, third}), 3)

    def test_observability_ratios_are_explicit_and_normalized(self):
        observed, inferred, defaults = _observability_ratios(
            [{"observation_status": "observed"}],
            [{"observation_status": "inferred"}],
            {
                "vertices": [{"status": "bounded_default"}],
                "edges": [],
            },
        )
        self.assertAlmostEqual(observed + inferred + defaults, 1.0)
        self.assertAlmostEqual(observed, 1.0 / 3.0)
        self.assertAlmostEqual(inferred, 1.0 / 3.0)
        self.assertAlmostEqual(defaults, 1.0 / 3.0)

    def test_polygon_rename_updates_internal_references(self):
        polygon = {
            "floor_polygon_id": "old",
            "vertices": [
                {"vertex_id": "old-v1"},
                {"vertex_id": "old-v2"},
            ],
            "edges": [
                {
                    "edge_id": "old-e1",
                    "from": "old-v1",
                    "to": "old-v2",
                }
            ],
            "open_boundaries": [
                {"open_boundary_id": "old-open"}
            ],
            "open_boundary_ids": ["old-open"],
        }
        _rename_polygon(polygon, "floor-polygon-02")
        self.assertEqual(
            polygon["edges"][0]["from"],
            "floor-polygon-02-vertex-001",
        )
        self.assertEqual(
            polygon["open_boundary_ids"],
            ["floor-polygon-02-open-01"],
        )


if __name__ == "__main__":
    unittest.main()
