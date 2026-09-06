import unittest

from acquisition_artifacts import make_envelope
from acquisition_contracts import RECORD_SCHEMAS
from acquisition_quality import build_quality_report


class AcquisitionQualityTests(unittest.TestCase):
    def setUp(self):
        self.images = [{"image_id": "view-01", "sha256": "1" * 64}]
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }

    def artifact(self, key, status):
        return make_envelope(
            RECORD_SCHEMAS[key],
            "request",
            self.images,
            status,
            0.7 if status != "unavailable" else None,
            self.producer,
            {"seeds": [{"seed_confidence": 0.4}]} if key == "seeds" else {},
            failure_reasons=["missing"] if status == "unavailable" else [],
        )

    def test_partial_input_cannot_be_promoted_to_passed(self):
        records = {
            "capture": self.artifact("capture", "passed"),
            "camera": self.artifact("camera", "partial"),
            "seeds": self.artifact("seeds", "partial"),
        }
        report = build_quality_report(
            self.images,
            "request",
            self.producer,
            ["camera", "reconstruction_seeds"],
            records,
            "L5",
            {"status": "unavailable", "failure_reasons": ["single_view_only"]},
        )
        self.assertEqual(report["overall_status"], "partial")
        self.assertFalse(report["dimension_eligibility"]["eligible_for_dimensions"])
        self.assertEqual(report["recommended_downstream_action"], "use_as_soft_prior")

    def test_capture_integrity_failure_forces_do_not_model(self):
        records = {
            "capture": self.artifact("capture", "unavailable"),
            "camera": self.artifact("camera", "partial"),
            "seeds": self.artifact("seeds", "partial"),
        }
        report = build_quality_report(
            self.images,
            "request",
            self.producer,
            ["camera", "reconstruction_seeds"],
            records,
            "L5",
            {"status": "unavailable", "failure_reasons": []},
        )
        self.assertEqual(report["overall_status"], "unavailable")
        self.assertEqual(report["recommended_downstream_action"], "do_not_model")


if __name__ == "__main__":
    unittest.main()
