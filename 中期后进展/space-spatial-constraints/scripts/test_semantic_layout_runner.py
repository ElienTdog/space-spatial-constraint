#!/usr/bin/env python3
"""Tests for deterministic SegFormer semantic-layout artifact derivation."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_layout_runner import (
    MODEL_ID,
    STRUCTURAL_LABELS,
    labels_from_logits,
    make_artifact_manifest,
    resolve_inference_size,
    run_layout_validation,
    structural_statistics,
    validate_model_manifest,
    verify_saved_artifacts,
)


class SemanticLayoutRunnerTest(unittest.TestCase):
    def test_inference_size_preserves_3_to_4_aspect_ratio(self) -> None:
        self.assertEqual(resolve_inference_size(3024, 4032, 1024), (768, 1024))
        with self.assertRaisesRegex(ValueError, "multiple_of_32"):
            resolve_inference_size(3024, 4032, 1000)

    def test_labels_are_argmax_and_nearest_resized(self) -> None:
        logits = np.zeros((1, 150, 2, 3), dtype=np.float32)
        logits[0, STRUCTURAL_LABELS["wall"], 0, 0] = 10.0
        logits[0, STRUCTURAL_LABELS["floor"], 0, 1] = 10.0
        logits[0, STRUCTURAL_LABELS["ceiling"], 1, 2] = 10.0
        native, resized = labels_from_logits(logits, 4, 6)
        self.assertEqual(int(native[0, 0]), STRUCTURAL_LABELS["wall"])
        self.assertEqual(int(native[0, 1]), STRUCTURAL_LABELS["floor"])
        self.assertEqual(int(native[1, 2]), STRUCTURAL_LABELS["ceiling"])
        self.assertEqual(resized.shape, (4, 6))

    def test_statistics_reports_required_surfaces(self) -> None:
        labels = np.array([[0, 0, 3], [5, 147, 3]], dtype=np.uint8)
        confidence = np.full((2, 3), 0.9, dtype=np.float32)
        stats = structural_statistics(labels, confidence, (2, 3))
        self.assertEqual(stats["wall"]["pixel_count"], 2)
        self.assertEqual(stats["floor"]["pixel_count"], 2)
        self.assertEqual(stats["ceiling"]["pixel_count"], 1)
        self.assertEqual(stats["glass"]["pixel_count"], 1)

    def test_missing_model_creates_failure_json_only(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "input.png"
            from PIL import Image
            Image.new("RGB", (2, 2), color="white").save(image_path)
            output_dir = root / "output"
            with self.assertRaises(Exception):
                run_layout_validation(image_path, root / "missing-model", output_dir)
            self.assertFalse(output_dir.exists())

    def test_model_manifest_rejects_hash_changes(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir) / "model"
            model_dir.mkdir()
            weight = model_dir / "weights.bin"
            weight.write_bytes(b"original")
            from semantic_layout_runner import sha256_file
            (model_dir / "model_manifest.json").write_text(json.dumps({"model_id": MODEL_ID, "files": {"weights.bin": sha256_file(weight)}}), encoding="utf-8")
            validate_model_manifest(model_dir)
            weight.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                validate_model_manifest(model_dir)

    def test_verifier_rejects_labels_not_derived_from_logits(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            model_dir = root / "model"
            model_dir.mkdir()
            weight = model_dir / "weights.bin"
            weight.write_bytes(b"approved-model")
            from semantic_layout_runner import sha256_file, write_json
            write_json(model_dir / "model_manifest.json", {"model_id": MODEL_ID, "files": {"weights.bin": sha256_file(weight)}})

            image_path = root / "input.bin"
            image_path.write_bytes(b"input-bytes")
            run_dir = root / "run"
            run_dir.mkdir()
            logits = np.zeros((1, 150, 1, 1), dtype=np.float32)
            logits[0, STRUCTURAL_LABELS["floor"], 0, 0] = 5.0
            native, labels = labels_from_logits(logits, 2, 2)
            np.savez_compressed(run_dir / "semantic_layout.native_logits.npz", logits=logits)
            np.save(run_dir / "semantic_layout.labels_native.npy", native)
            np.save(run_dir / "semantic_layout.labels.npy", labels)
            write_json(run_dir / "semantic_layout.json", {"input": {"path": str(image_path)}})
            write_json(run_dir / "artifact_manifest.json", make_artifact_manifest(run_dir, model_dir, sha256_file(image_path)))
            labels[0, 0] = STRUCTURAL_LABELS["wall"]
            np.save(run_dir / "semantic_layout.labels.npy", labels)
            write_json(run_dir / "artifact_manifest.json", make_artifact_manifest(run_dir, model_dir, sha256_file(image_path)))
            with self.assertRaisesRegex(ValueError, "labels_not_derived_from_logits"):
                verify_saved_artifacts(run_dir, model_dir, replay=False)


if __name__ == "__main__":
    unittest.main()
