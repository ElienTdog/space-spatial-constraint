import unittest

from camera_geometry import (
    assumed_fov_intrinsics,
    build_camera_evidence,
    estimate_focal_from_orthogonal_vps,
    exif_intrinsics,
)


class CameraGeometryTests(unittest.TestCase):
    def setUp(self):
        self.views = [
            {
                "image_id": "view-01",
                "sha256": "1" * 64,
                "normalized_width": 1000,
                "normalized_height": 800,
                "exif": {},
            }
        ]
        self.producer = {
            "engine": "space-spatial-constraints",
            "engine_version": "1.0.0",
        }

    def test_assumed_fov_never_passes_camera_gate(self):
        payload, primary = build_camera_evidence(
            self.views,
            "request",
            self.producer,
            65.0,
        )
        self.assertEqual(payload["status"], "partial")
        self.assertEqual(primary["view-01"]["intrinsics"]["source"], "assumed_fov")
        self.assertEqual(primary["view-01"]["status"], "partial")

    def test_exif_35mm_intrinsics_are_preferred(self):
        self.views[0]["exif"] = {"FocalLengthIn35mmFilm": 36.0}
        payload, primary = build_camera_evidence(
            self.views,
            "request",
            self.producer,
            65.0,
        )
        self.assertEqual(primary["view-01"]["intrinsics"]["source"], "exif_35mm_equivalent")
        self.assertAlmostEqual(primary["view-01"]["intrinsics"]["fx"], 1000.0)
        self.assertEqual(payload["status"], "partial")

    def test_two_orthogonal_vps_recover_focal(self):
        width, height = 1000, 800
        center_x, center_y = width / 2, height / 2
        focal = 600.0
        first = [center_x + focal, center_y]
        second = [center_x - focal, center_y]
        result = estimate_focal_from_orthogonal_vps([first, second], width, height)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["fx"], focal, places=5)

    def test_invalid_exif_does_not_create_intrinsics(self):
        self.assertIsNone(exif_intrinsics({"FocalLength": 4.0}, 1000, 800))
        value = assumed_fov_intrinsics(1000, 800, 65.0)
        self.assertGreater(value["fx"], 0)


if __name__ == "__main__":
    unittest.main()
