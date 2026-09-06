import json
import tempfile
import unittest
import uuid
from pathlib import Path

from acquisition_artifacts import (
    BundleBuilder,
    _validate_domain_record,
    make_envelope,
    semantic_identity,
    validate_bundle,
)
from acquisition_contracts import (
    EXTENSION_FILES,
    RECORD_FILES,
    RECORD_SCHEMAS,
    ContractError,
)


class AcquisitionArtifactTests(unittest.TestCase):
    def setUp(self):
        self.request_id = str(uuid.uuid4())
        self.images = [{"image_id": "view-01", "sha256": "1" * 64}]
        self.request = {
            "schema_version": "spatial_acquisition_request.v1",
            "request_id": self.request_id,
            "images": self.images,
            "space_type": "test",
            "requested_capabilities": ["camera"],
            "engine_config": {},
        }
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }
        self.lock = {
            "engine_version": "1.0.0",
            "engine_commit": "test",
            "contract_version": "spatial_acquisition_manifest.v1",
            "model_manifest_sha256": "2" * 64,
        }

    def envelope(self, key, status="unavailable"):
        return make_envelope(
            RECORD_SCHEMAS[key],
            self.request_id,
            self.images,
            status,
            None,
            self.producer,
            {},
            failure_reasons=["not_produced"] if status == "unavailable" else [],
        )

    def test_artifact_identity_ignores_request_and_creation_metadata(self):
        first = self.envelope("camera")
        second = dict(first, request_id=str(uuid.uuid4()), created_at="later")
        self.assertEqual(semantic_identity(first), semantic_identity(second))

    def test_manifest_round_trip_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bundle"
            with BundleBuilder(output, self.request, self.producer, self.lock) as builder:
                for key in RECORD_FILES:
                    builder.add_record(key, self.envelope(key))
                manifest = builder.publish("partial", [], [])
            self.assertEqual(len(manifest["records"]), len(RECORD_FILES))
            validate_bundle(output)
            camera = output / RECORD_FILES["camera"]
            value = json.loads(camera.read_text(encoding="utf-8"))
            value["warnings"].append("tampered")
            camera.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(
                ContractError,
                "artifact_(byte_length|sha256)_mismatch",
            ):
                validate_bundle(output)

    def test_builder_cleans_staging_after_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bundle"
            with self.assertRaisesRegex(RuntimeError, "stop"):
                with BundleBuilder(output, self.request, self.producer, self.lock):
                    raise RuntimeError("stop")
            self.assertFalse(output.exists())
            self.assertEqual(list(Path(temporary).glob(".bundle.staging-*")), [])

    def test_v2_extension_is_hash_bound_without_changing_v1_records(self):
        layout = make_envelope(
            "spatial_layout_hypotheses.v2",
            self.request_id,
            self.images,
            "unavailable",
            None,
            self.producer,
            {
                "geometry_type": "unavailable",
                "coordinate_system": "acquisition_frame",
                "unit": "relative",
                "plane_nodes": [],
                "intersection_edges": [],
                "floor_polygon_candidates": [],
                "open_boundaries": [],
                "visibility_frustums": [],
                "hypotheses": [],
                "quality_gates": {},
            },
            failure_reasons=["layout_unavailable"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "bundle"
            with BundleBuilder(output, self.request, self.producer, self.lock) as builder:
                for key in RECORD_FILES:
                    builder.add_record(key, self.envelope(key))
                builder.add_extension("spatial_layout_hypotheses_v2", layout)
                manifest = builder.publish("partial", [], [])
            self.assertEqual(set(manifest["records"]), set(RECORD_FILES))
            self.assertEqual(
                manifest["extensions"]["spatial_layout_hypotheses_v2"]["path"],
                EXTENSION_FILES["spatial_layout_hypotheses_v2"],
            )
            validate_bundle(output)

    def test_rejects_relative_depth_labeled_as_meter(self):
        with self.assertRaisesRegex(ContractError, "relative_depth_cannot_use_meter"):
            _validate_domain_record(
                "depth",
                {"views": [{"depth_kind": "relative", "unit": "meter"}]},
            )

    def test_rejects_unconstrained_rgb_line_and_out_of_bounds_endpoint(self):
        base = {
            "line_id": "line-1",
            "image_id": "view-01",
            "endpoints_px": [[0.0, 0.0], [100.0, 50.0]],
            "image_width": 100,
            "image_height": 50,
            "source": "rgb_lsd",
            "status": "passed",
            "supporting_semantic_classes": [],
        }
        with self.assertRaisesRegex(ContractError, "rgb_line_missing_structural_support"):
            _validate_domain_record("lines", {"lines": [base]})
        with self.assertRaisesRegex(ContractError, "line_endpoint_out_of_bounds"):
            _validate_domain_record(
                "lines",
                {
                    "lines": [
                        {
                            **base,
                            "endpoints_px": [[-1.0, 0.0], [100.0, 50.0]],
                            "supporting_semantic_classes": ["wall"],
                        }
                    ]
                },
            )

    def test_rejects_single_vp_full_manhattan_claim(self):
        with self.assertRaisesRegex(ContractError, "single_vp_cannot_be_manhattan"):
            _validate_domain_record(
                "vanishing_frame",
                {
                    "frames": [
                        {
                            "vanishing_points": [{"point_px": [1.0, 2.0]}],
                            "manhattan_consistent": True,
                        }
                    ]
                },
            )

    def test_dimensioned_model_requires_metric_pipeline_and_dimensions(self):
        def parameter(value, minimum, maximum):
            return {
                "value": value,
                "unit": "meter",
                "minimum": minimum,
                "maximum": maximum,
                "confidence": 0.8,
                "source": "user_measurement",
                "source_evidence_ids": ["measurement-01"],
            }

        payload = {
            "model_class": "DimensionedModel",
            "status": "passed",
            "selected_pipeline": "P0",
            "seeds": [
                {
                    "rank": 1,
                    "parameter_digest": "digest",
                    "parameters": {
                        "width": parameter(8.0, 6.0, 10.0),
                        "height": parameter(4.0, 3.0, 5.0),
                        "depth": parameter(24.0, 20.0, 30.0),
                    },
                }
            ],
        }
        with self.assertRaisesRegex(
            ContractError,
            "dimensioned_model_requires_metric_pipeline",
        ):
            _validate_domain_record("seeds", payload)

        payload["selected_pipeline"] = "P2"
        payload["seeds"][0]["parameters"]["depth"] = {
            **parameter(24.0, 18.0, 30.0),
            "source": "bounded_default",
            "source_evidence_ids": [],
            "confidence": 0.0,
        }
        with self.assertRaisesRegex(
            ContractError,
            "dimensioned_model_requires_complete_metric_dimensions",
        ):
            _validate_domain_record("seeds", payload)


if __name__ == "__main__":
    unittest.main()
