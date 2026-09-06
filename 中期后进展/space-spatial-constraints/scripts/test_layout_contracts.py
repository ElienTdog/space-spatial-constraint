import unittest

from acquisition_artifacts import make_envelope
from acquisition_contracts import ContractError
from layout_contracts import (
    validate_floor_polygon,
    validate_layout_hypotheses,
)


class LayoutContractTests(unittest.TestCase):
    def setUp(self):
        self.images = [{"image_id": "view-01", "sha256": "1" * 64}]
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }

    def plane(self):
        return {
            "plane_id": "floor-01",
            "role": "floor",
            "normal": [0.0, 0.0, 1.0],
            "offset": 0.0,
            "unit": "relative",
            "observation_status": "observed",
            "support_image_ids": ["view-01"],
            "support_region_ids": ["region-01"],
            "support_line_ids": [],
            "source_evidence_ids": ["semantic:view-01:floor"],
            "confidence": 0.7,
        }

    def polygon(self):
        return {
            "floor_polygon_id": "polygon-01",
            "geometry_type": "open_partial",
            "vertices": [],
            "edges": [],
            "closed": False,
            "open_boundary_ids": ["open-01"],
        }

    def test_accepts_open_partial_layout(self):
        payload = make_envelope(
            "spatial_layout_hypotheses.v2",
            "request",
            self.images,
            "partial",
            0.5,
            self.producer,
            {
                "geometry_type": "open_partial",
                "coordinate_system": "acquisition_frame",
                "unit": "relative",
                "plane_nodes": [self.plane()],
                "intersection_edges": [],
                "floor_polygon_candidates": [self.polygon()],
                "open_boundaries": [],
                "visibility_frustums": [],
                "hypotheses": [
                    {
                        "hypothesis_id": "layout-01",
                        "rank": 1,
                        "geometry_signature": "signature",
                        "observed_ratio": 1.0,
                        "inferred_ratio": 0.0,
                        "default_ratio": 0.0,
                        "confidence": 0.5,
                        "status": "partial",
                    }
                ],
                "quality_gates": {},
            },
        )
        validate_layout_hypotheses(payload)

    def test_closed_polygon_cannot_use_bounded_default(self):
        polygon = {
            "floor_polygon_id": "polygon-01",
            "geometry_type": "closed_polygon",
            "vertices": [
                {
                    "vertex_id": "v1",
                    "point": [0.0, 0.0, 0.0],
                    "status": "bounded_default",
                    "source_evidence_ids": [],
                },
                {
                    "vertex_id": "v2",
                    "point": [1.0, 0.0, 0.0],
                    "status": "observed",
                    "source_evidence_ids": ["edge-1"],
                },
            ],
            "edges": [
                {
                    "from": "v1",
                    "to": "v2",
                    "status": "observed",
                }
            ],
            "closed": True,
            "open_boundary_ids": [],
        }
        with self.assertRaisesRegex(
            ContractError,
            "closed_polygon_cannot_depend_on_default",
        ):
            validate_floor_polygon(polygon)

    def test_cross_view_plane_requires_two_images(self):
        plane = self.plane()
        plane["observation_status"] = "cross_view"
        payload = make_envelope(
            "spatial_layout_hypotheses.v2",
            "request",
            self.images,
            "partial",
            0.5,
            self.producer,
            {
                "geometry_type": "open_partial",
                "coordinate_system": "acquisition_frame",
                "unit": "relative",
                "plane_nodes": [plane],
                "intersection_edges": [],
                "floor_polygon_candidates": [self.polygon()],
                "open_boundaries": [],
                "visibility_frustums": [],
                "hypotheses": [],
                "quality_gates": {},
            },
        )
        with self.assertRaisesRegex(
            ContractError,
            "cross_view_plane_requires_two_images",
        ):
            validate_layout_hypotheses(payload)


if __name__ == "__main__":
    unittest.main()
