import unittest

from pipeline_router import (
    build_observability_report,
    build_pipeline_route,
    validate_pipeline_route,
)


class PipelineRouterTests(unittest.TestCase):
    def setUp(self):
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.1.0",
        }

    def inputs(
        self,
        view_count=1,
        camera_source="assumed_fov",
        scale_level="L5",
        multiview_status="unavailable",
    ):
        images = [
            {
                "image_id": f"view-{index + 1:02d}",
                "sha256": f"{index + 1:064x}",
            }
            for index in range(view_count)
        ]
        camera_views = []
        for image in images:
            camera_id = f"{image['image_id']}-camera"
            camera_views.append(
                {
                    "image_id": image["image_id"],
                    "selected_camera_hypothesis_id": camera_id,
                    "camera_hypotheses": [
                        {
                            "camera_hypothesis_id": camera_id,
                            "intrinsics": {
                                "source": camera_source,
                            },
                        }
                    ],
                }
            )
        strong = scale_level in {"L1", "L2"}
        scale = {
            "status": "passed" if strong else "partial",
            "metric_scale_eligible": strong,
            "confidence": 0.8 if strong else 0.2,
            "anchors": (
                [
                    {
                        "status": "applied",
                        "source": "user_measurement",
                    }
                ]
                if strong
                else []
            ),
            "calibration_reports": [],
        }
        multiview = {
            "status": multiview_status,
            "scale_status": "relative",
            "pairwise_geometry": (
                [{"status": "passed"}]
                if multiview_status == "passed"
                else []
            ),
            "camera_poses": (
                {image["image_id"]: [] for image in images}
                if multiview_status == "passed"
                else {}
            ),
            "failure_reasons": (
                [] if multiview_status == "passed" else ["single_view_only"]
            ),
        }
        evidence = {
            "camera": {
                "status": (
                    "partial"
                    if camera_source == "assumed_fov"
                    else "passed"
                ),
                "confidence": 0.3,
                "views": camera_views,
            },
            "semantic": {"status": "partial", "confidence": 0.7},
            "depth": {
                "status": "passed",
                "confidence": 0.7,
                "views": [{"uncertainty_status": "unavailable"}],
            },
            "lines": {
                "status": "passed",
                "confidence": 0.6,
                "lines": [
                    {
                        "status": "passed",
                        "side": side,
                        "role": role,
                    }
                    for side in ("left", "right")
                    for role in ("floor_wall", "ceiling_wall")
                ],
            },
            "vanishing": {
                "status": "partial",
                "confidence": 0.6,
                "frames": [
                    {
                        "status": "partial",
                        "manhattan_consistent": False,
                        "vanishing_points": [{"status": "passed"}],
                    }
                ],
            },
            "scale": scale,
            "multiview": multiview,
            "planes": {
                "status": "partial",
                "confidence": 0.5,
                "planes": [
                    {"semantic_role": "floor"},
                    {"semantic_role": "ceiling"},
                    {"semantic_role": "wall_or_glass"},
                ],
            },
            "topology": {
                "status": "partial",
                "closure": {"status": "partial"},
            },
            "relative_dimensions": {
                "width": None,
                "height": 1.0,
                "visible_depth": 2.0,
            },
        }
        return images, evidence, scale_level

    def route(self, **kwargs):
        images, evidence, scale_level = self.inputs(**kwargs)
        observability = build_observability_report(
            images,
            "request",
            self.producer,
            evidence["camera"],
            evidence["semantic"],
            evidence["depth"],
            evidence["lines"],
            evidence["vanishing"],
            evidence["scale"],
            scale_level,
            evidence["multiview"],
            evidence["planes"],
            evidence["topology"],
            evidence["relative_dimensions"],
        )
        return build_pipeline_route(
            images,
            "request",
            self.producer,
            observability,
            evidence["camera"],
        )

    def test_routes_default_single_view_to_p0(self):
        route = self.route()
        self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P0")
        self.assertFalse(
            route["selected_pipeline"]["metric_output_allowed"]
        )

    def test_routes_reliable_camera_single_view_to_p1(self):
        route = self.route(camera_source="exif_35mm_equivalent")
        self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P1")

    def test_routes_single_view_with_metric_anchor_to_p2(self):
        route = self.route(scale_level="L1")
        self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P2")

    def test_routes_relative_multiview_to_p3(self):
        route = self.route(
            view_count=3,
            multiview_status="passed",
        )
        self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P3")

    def test_routes_metric_multiview_to_p4(self):
        route = self.route(
            view_count=3,
            scale_level="L1",
            multiview_status="passed",
        )
        self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P4")

    def test_layout_ranked_camera_is_forwarded_to_seed_policy(self):
        images, evidence, scale_level = self.inputs()
        observability = build_observability_report(
            images,
            "request",
            self.producer,
            evidence["camera"],
            evidence["semantic"],
            evidence["depth"],
            evidence["lines"],
            evidence["vanishing"],
            evidence["scale"],
            scale_level,
            evidence["multiview"],
            evidence["planes"],
            evidence["topology"],
            evidence["relative_dimensions"],
        )
        route = build_pipeline_route(
            images,
            "request",
            self.producer,
            observability,
            evidence["camera"],
            {
                "hypotheses": [
                    {
                        "camera_hypothesis_ids": [
                            "view-01-camera-fov-45"
                        ]
                    }
                ]
            },
        )
        self.assertEqual(
            route["selected_pipeline"]["camera_hypothesis_ids"],
            ["view-01-camera-fov-45"],
        )
        validate_pipeline_route(route)


if __name__ == "__main__":
    unittest.main()
