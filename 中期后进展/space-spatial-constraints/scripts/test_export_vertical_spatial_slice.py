import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "export_vertical_spatial_slice.py"
CASE = ROOT / "test_cases" / "rhino_skill_e2e_wrapper" / "auto_run"
IMAGE = ROOT / "test_cases" / "web_airport_20260705" / "input.png"
CONSTRAINTS = CASE / "results" / "spatial_constraints.json"
VP_REPORT = CASE / "semantic_depth_vp" / "semantic_depth_vp_report.json"
VP_LINES = CASE / "semantic_depth_vp" / "semantic_depth_vp_lines.json"


class ExportVerticalSpatialSliceTest(unittest.TestCase):
    def run_export(self, output_dir, *extra):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--image",
                str(IMAGE),
                "--constraints",
                str(CONSTRAINTS),
                "--semantic-depth-vp-report",
                str(VP_REPORT),
                "--semantic-depth-vp-lines",
                str(VP_LINES),
                "--output-dir",
                str(output_dir),
                *extra,
            ],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_exports_slice_json_overlay_and_report_from_real_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = self.run_export(Path(tmp))
            self.assertEqual(result.returncode, 0, result.stderr)
            slice_path = Path(tmp) / "vertical_spatial_slice.json"
            self.assertTrue(slice_path.exists())
            self.assertTrue((Path(tmp) / "vertical_spatial_slice.overlay.png").exists())
            self.assertTrue((Path(tmp) / "vertical_spatial_slice.rectified.png").exists())
            self.assertTrue((Path(tmp) / "VERTICAL_SLICE_REPORT.md").exists())
            data = json.loads(slice_path.read_text(encoding="utf-8"))
            self.assertEqual(data["schema_version"], "vertical_spatial_slice.v2")
            self.assertEqual(data["assessment"]["status"], "needs_manual_boundary_review")
            self.assertFalse(data["assessment"]["usable_for_dimensions"])
            self.assertIn("left_ceiling_wall", data["assessment"]["rejected_roles"])
            self.assertIn("floor_left", data["vertical_spatial_slice"]["image_quad"])
            self.assertGreater(data["vertical_spatial_slice"]["pixel_metrics"]["floor_width_px"], 0)
            geometry = data["vertical_spatial_slice"]
            self.assertEqual(
                geometry["image_quad"]["ceiling_left"][1],
                geometry["image_quad"]["ceiling_right"][1],
            )
            self.assertEqual(
                geometry["rectification"]["status"],
                "provisional_single_accepted_ceiling_boundary",
            )
            self.assertNotEqual(
                geometry["image_quad_projective"]["ceiling_left"][1],
                geometry["image_quad_projective"]["ceiling_right"][1],
            )

    def test_manual_target_metrics_are_computed_when_target_is_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = self.run_export(Path(tmp) / "first")
            self.assertEqual(first.returncode, 0, first.stderr)
            data = json.loads(((Path(tmp) / "first") / "vertical_spatial_slice.json").read_text(encoding="utf-8"))
            target = Path(tmp) / "manual_target.json"
            target.write_text(json.dumps({"image_quad": data["vertical_spatial_slice"]["image_quad"]}), encoding="utf-8")
            second = self.run_export(Path(tmp) / "second", "--manual-target", str(target))
            self.assertEqual(second.returncode, 0, second.stderr)
            with_target = json.loads(((Path(tmp) / "second") / "vertical_spatial_slice.json").read_text(encoding="utf-8"))
            self.assertEqual(with_target["manual_target_evaluation"]["mean_corner_error_px"], 0.0)

    def test_missing_input_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--image",
                    "/tmp/does-not-exist-slice.png",
                    "--constraints",
                    str(CONSTRAINTS),
                    "--semantic-depth-vp-report",
                    str(VP_REPORT),
                    "--semantic-depth-vp-lines",
                    str(VP_LINES),
                    "--output-dir",
                    tmp,
                ],
                cwd=str(ROOT),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("missing input", result.stderr)


if __name__ == "__main__":
    unittest.main()
