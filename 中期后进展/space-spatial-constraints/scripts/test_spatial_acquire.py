import json
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

from PIL import Image, ImageDraw

from acquisition_artifacts import read_json, sha256_file, validate_bundle
from spatial_acquire import _legacy_output_cacheable, run_acquisition


class SpatialAcquireTests(unittest.TestCase):
    def make_request(self, root, image_paths):
        request = {
            "schema_version": "spatial_acquisition_request.v1",
            "request_id": str(uuid.uuid4()),
            "images": [
                {
                    "image_id": f"view-{index + 1:02d}",
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
                for index, path in enumerate(image_paths)
            ],
            "space_type": "test_room",
            "engine_config": {"run_legacy_extraction": False},
        }
        path = root / "request.json"
        path.write_text(json.dumps(request), encoding="utf-8")
        return path

    def make_image(self, path):
        image = Image.new("RGB", (320, 240), "white")
        draw = ImageDraw.Draw(image)
        draw.line((0, 239, 160, 100), fill="black", width=4)
        draw.line((319, 239, 160, 100), fill="black", width=4)
        draw.line((0, 20, 160, 100), fill="black", width=4)
        draw.line((319, 20, 160, 100), fill="black", width=4)
        image.save(path)

    def test_single_view_writes_complete_partial_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            self.make_image(image)
            request = self.make_request(root, [image])
            output = root / "bundle"
            manifest = run_acquisition(request, output)
            self.assertEqual(manifest["status"], "partial")
            self.assertEqual(len(manifest["records"]), 11)
            self.assertEqual(
                set(manifest["extensions"]),
                {
                    "spatial_layout_hypotheses_v2",
                    "cross_section_evidence_v2",
                    "observability_report_v1",
                    "pipeline_route_v1",
                },
            )
            self.assertEqual(validate_bundle(output)["manifest_id"], manifest["manifest_id"])
            quality = read_json(output / "quality_report.json")
            self.assertEqual(quality["capabilities"]["multiview_geometry"]["status"], "unavailable")
            seeds = read_json(output / "reconstruction_seeds.json")
            self.assertEqual(seeds["model_class"], "EstimateOnly")
            self.assertTrue(
                all(
                    parameter["source"] == "bounded_default"
                    for parameter in seeds["seeds"][0]["parameters"].values()
                )
            )
            layout = read_json(
                output / "spatial_layout_hypotheses.v2.json"
            )
            self.assertEqual(layout["status"], "unavailable")
            self.assertEqual(layout["hypotheses"], [])
            observability = read_json(output / "observability_report.v1.json")
            route = read_json(output / "pipeline_route.v1.json")
            self.assertEqual(observability["view_count"], 1)
            self.assertEqual(route["selected_pipeline"]["pipeline_id"], "P0")
            serialized = "\n".join(
                path.read_text(encoding="utf-8")
                for path in output.glob("*.json")
            )
            self.assertNotIn(str(root.resolve()), serialized)

    def test_duplicate_images_do_not_create_multiview_geometry(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = root / "first.png"
            second = root / "second.png"
            self.make_image(first)
            second.write_bytes(first.read_bytes())
            request = self.make_request(root, [first, second])
            output = root / "bundle"
            run_acquisition(request, output)
            camera = read_json(output / "camera_evidence.json")
            self.assertEqual(camera["multiview"]["status"], "unavailable")
            self.assertEqual(
                camera["multiview"]["pairwise_geometry"][0]["degeneracy"],
                "duplicate_image_content",
            )

    def test_image_hash_mismatch_publishes_unavailable_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            self.make_image(image)
            request = json.loads(self.make_request(root, [image]).read_text())
            request["images"][0]["sha256"] = "0" * 64
            request_path = root / "bad-request.json"
            request_path.write_text(json.dumps(request), encoding="utf-8")
            output = root / "bundle"
            manifest = run_acquisition(request_path, output)
            self.assertEqual(manifest["status"], "unavailable")
            quality = read_json(output / "quality_report.json")
            self.assertEqual(quality["recommended_downstream_action"], "do_not_model")

    def test_valid_partial_bundle_has_zero_cli_exit_code(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            self.make_image(image)
            request = self.make_request(root, [image])
            output = root / "bundle"
            result = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("spatial_acquire.py")),
                    "analyze",
                    "--request",
                    str(request),
                    "--output-dir",
                    str(output),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(
                read_json(output / "spatial_acquisition_manifest.json")["status"],
                "partial",
            )

    def test_partial_legacy_evidence_is_cacheable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for relative in (
                "results/spatial_constraints.json",
                "depth/depth_raw.npy",
                "semantic_layout/semantic_layout.labels.npy",
            ):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"evidence")
            self.assertTrue(_legacy_output_cacheable(root))
            (root / "depth" / "depth_raw.npy").unlink()
            self.assertFalse(_legacy_output_cacheable(root))

    def test_v2_extensions_can_be_disabled_without_changing_v1_records(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "image.png"
            self.make_image(image)
            request_path = self.make_request(root, [image])
            request = json.loads(request_path.read_text(encoding="utf-8"))
            request["engine_config"]["enable_v2_layout"] = False
            request_path.write_text(json.dumps(request), encoding="utf-8")
            output = root / "bundle"
            manifest = run_acquisition(request_path, output)
            self.assertEqual(set(manifest["records"]), {
                "capture",
                "camera",
                "semantic_surfaces",
                "depth",
                "lines",
                "vanishing_frame",
                "planes",
                "scale_anchors",
                "topology",
                "seeds",
                "quality",
            })
            self.assertEqual(
                set(manifest["extensions"]),
                {
                    "observability_report_v1",
                    "pipeline_route_v1",
                },
            )
            validate_bundle(output)


if __name__ == "__main__":
    unittest.main()
