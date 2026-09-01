import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "spatial_constraints_to_rhino_spec.py"
IMAGE = ROOT / "test_cases" / "web_airport_20260705" / "input.png"
CONSTRAINTS = (
    ROOT
    / "test_cases"
    / "web_airport_20260705"
    / "auto_boundary_contrast_strict_run"
    / "results"
    / "spatial_constraints.json"
)


class SpatialConstraintsToRhinoSpecTest(unittest.TestCase):
    def run_converter(self, output_dir):
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--image",
                str(IMAGE),
                "--constraints",
                str(CONSTRAINTS),
                "--output-dir",
                str(output_dir),
            ],
            cwd=str(ROOT),
            text=True,
            capture_output=True,
            check=False,
        )

    def test_generates_outputs_from_real_project_image_and_constraints(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.run_converter(Path(temp_dir))
            self.assertEqual(result.returncode, 0, result.stderr)

            spec_path = Path(temp_dir) / "spatial_model_spec.json"
            rhino_path = Path(temp_dir) / "create_rhino_model.py"
            report_path = Path(temp_dir) / "EVIDENCE_REPORT.md"
            self.assertTrue(spec_path.exists())
            self.assertTrue(rhino_path.exists())
            self.assertTrue(report_path.exists())

            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            self.assertEqual(spec["source_image"], str(IMAGE.resolve()))
            self.assertEqual(spec["source_constraints"], str(CONSTRAINTS.resolve()))
            self.assertEqual(spec["image_size_px"], {"width": 1024, "height": 859})
            self.assertEqual(spec["space_type"], "airport_concourse")
            self.assertEqual(spec["schema_version"], "rhino_modeling_skill_mvp.v1")

    def test_spec_contains_expected_model_elements_and_depth_warning(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.run_converter(Path(temp_dir))
            self.assertEqual(result.returncode, 0, result.stderr)
            spec = json.loads((Path(temp_dir) / "spatial_model_spec.json").read_text(encoding="utf-8"))
            element_types = {element["type"] for element in spec["model_elements"]}
            self.assertIn("floor_plate", element_types)
            self.assertIn("main_axis", element_types)
            self.assertIn("height_marker", element_types)
            self.assertIn("anchor_markers", element_types)
            self.assertIn("evidence_text", element_types)
            self.assertIn("visible_depth_unavailable_no_floor_depth_claimed", spec["warnings"])

            report = (Path(temp_dir) / "EVIDENCE_REPORT.md").read_text(encoding="utf-8")
            self.assertIn("visible_depth=0.0", report)
            self.assertIn("不会伪造地面矩形深度", report)

    def test_rhino_script_contains_layers_floor_axis_and_anchor_logic(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            result = self.run_converter(Path(temp_dir))
            self.assertEqual(result.returncode, 0, result.stderr)
            rhino_script = (Path(temp_dir) / "create_rhino_model.py").read_text(encoding="utf-8")
            self.assertIn("rhinoscriptsyntax", rhino_script)
            self.assertIn("AddLayer", rhino_script)
            self.assertIn("10_floor_plate", rhino_script)
            self.assertIn("20_main_axis", rhino_script)
            self.assertIn("40_anchors", rhino_script)
            self.assertIn("visible_depth unavailable", rhino_script)

    def test_missing_image_or_constraints_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_image = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--image",
                    "/tmp/does-not-exist.png",
                    "--constraints",
                    str(CONSTRAINTS),
                    "--output-dir",
                    str(Path(temp_dir) / "missing_image"),
                ],
                cwd=str(ROOT),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(missing_image.returncode, 0)
            self.assertIn("image not found", missing_image.stderr)

            missing_constraints = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--image",
                    str(IMAGE),
                    "--constraints",
                    "/tmp/does-not-exist.json",
                    "--output-dir",
                    str(Path(temp_dir) / "missing_constraints"),
                ],
                cwd=str(ROOT),
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertNotEqual(missing_constraints.returncode, 0)
            self.assertIn("constraints not found", missing_constraints.stderr)


if __name__ == "__main__":
    unittest.main()
