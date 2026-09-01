import argparse
import io
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import image_to_rhino_skill_mvp as e2e


class ImageToRhinoSkillMvpTest(unittest.TestCase):
    def make_args(self):
        return argparse.Namespace(
            image=Path("test_cases/web_airport_20260705/input.png"),
            output_dir=Path("test_cases/rhino_skill_e2e_wrapper"),
            space_type="airport_concourse",
            structure_frame_method="auto",
            semantic_long_side=1024,
            structure_refinement_loop=False,
            refinement_max_iterations=3,
            sign_mode="off",
            yolo_min_pixel_height=10,
            anchor_selection="broad",
            max_calibration_anchors=5,
            slice_anchor_name=None,
            cache_root=None,
        )

    def test_builds_extract_and_convert_commands(self):
        args = self.make_args()
        auto_dir = args.output_dir / "auto_run"
        rhino_dir = args.output_dir / "rhino_mvp"

        extract = e2e.build_extract_command(args, auto_dir)
        self.assertIn("scripts/extract_spatial_constraints_auto.py", extract)
        self.assertIn("--image", extract)
        self.assertIn("test_cases/web_airport_20260705/input.png", extract)
        self.assertIn("--structure-frame-method", extract)
        self.assertIn("auto", extract)

        convert = e2e.build_convert_command(args, auto_dir, rhino_dir)
        self.assertIn("scripts/spatial_constraints_to_rhino_spec.py", convert)
        self.assertIn(str(auto_dir / "results" / "spatial_constraints.json"), convert)
        self.assertIn(str(rhino_dir), convert)

    def test_adds_refinement_flags_only_when_enabled(self):
        args = self.make_args()
        args.structure_refinement_loop = True
        args.refinement_max_iterations = 2
        extract = e2e.build_extract_command(args, args.output_dir / "auto_run")
        self.assertIn("--structure-refinement-loop", extract)
        self.assertIn("--refinement-max-iterations", extract)
        self.assertIn("2", extract)

    def test_env_prefers_existing_image_sibling_cache(self):
        args = self.make_args()
        with patch.object(Path, "exists", return_value=True):
            env = e2e.build_env(args, args.output_dir)
        self.assertEqual(env["PYTHONPATH"], "scripts")
        self.assertEqual(env["HF_HOME"], "test_cases/web_airport_20260705/.hf_cache")
        self.assertEqual(env["TRANSFORMERS_CACHE"], "test_cases/web_airport_20260705/.hf_cache")

    def test_missing_image_exits_nonzero(self):
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            result = e2e.main([
                "--image",
                "/tmp/does-not-exist-e2e.png",
                "--output-dir",
                "/tmp/rhino-skill-e2e-missing",
            ])
        self.assertNotEqual(result, 0)
        self.assertIn("image not found", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
