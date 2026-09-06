import tempfile
import unittest
from pathlib import Path

from PIL import Image

from acquisition_artifacts import sha256_file
from acquisition_contracts import ContractError
from capture_evidence import capture_images


class CaptureEvidenceTests(unittest.TestCase):
    def producer(self):
        return {"engine": "space-spatial-constraints", "engine_version": "1.0.0"}

    def test_normalizes_orientation_without_overwriting_original(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "source.jpg"
            image = Image.new("RGB", (40, 20), "white")
            exif = Image.Exif()
            exif[274] = 6
            image.save(image_path, exif=exif)
            original_hash = sha256_file(image_path)
            bundle = root / "bundle"
            bundle.mkdir()
            payload, views = capture_images(
                [{"image_id": "view-01", "path": str(image_path), "sha256": original_hash}],
                bundle,
                "request",
                self.producer(),
            )
            self.assertEqual(payload["status"], "passed")
            self.assertEqual(views[0]["normalized_width"], 20)
            self.assertEqual(views[0]["normalized_height"], 40)
            self.assertEqual(sha256_file(image_path), original_hash)
            self.assertIn("exif_orientation_transpose", payload["images"][0]["normalization_operations"])
            self.assertIn("blur_status", payload["images"][0]["capture_quality"])
            self.assertIn("exposure_status", payload["images"][0]["capture_quality"])

    def test_detects_duplicate_content_but_keeps_both_views(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.png"
            second = root / "second.png"
            Image.new("RGB", (20, 20), "black").save(first)
            second.write_bytes(first.read_bytes())
            digest = sha256_file(first)
            bundle = root / "bundle"
            bundle.mkdir()
            payload, _ = capture_images(
                [
                    {"image_id": "view-01", "path": str(first), "sha256": digest},
                    {"image_id": "view-02", "path": str(second), "sha256": digest},
                ],
                bundle,
                "request",
                self.producer(),
            )
            self.assertEqual(payload["images"][1]["duplicate_of"], "view-01")
            self.assertTrue(payload["warnings"])

    def test_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "source.png"
            Image.new("RGB", (20, 20), "black").save(image_path)
            bundle = root / "bundle"
            bundle.mkdir()
            with self.assertRaisesRegex(ContractError, "sha256_mismatch"):
                capture_images(
                    [{"image_id": "view-01", "path": str(image_path), "sha256": "0" * 64}],
                    bundle,
                    "request",
                    self.producer(),
                )


if __name__ == "__main__":
    unittest.main()
