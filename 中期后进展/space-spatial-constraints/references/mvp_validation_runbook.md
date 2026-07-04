# MVP Validation Runbook

This runbook verifies whether `space-spatial-constraints` is truly feasible as an MVP. It must validate the real model pipeline:

```text
input image -> Depth Anything V2 -> YOLO anchors -> calibration -> spatial constraints JSON
```

Do not count a frontend demo, handwritten detections, reused old artifacts, or skipped model inference as a pass.

## 1. Validation Goal

The MVP passes only when all of these are true:

- The skill folder is structurally valid.
- Depth Anything V2 runs on the test image and writes a non-constant `depth_raw.npy`.
- YOLO runs on the same image and produces at least two usable anchor references.
- The automatic pipeline writes a final `spatial_constraints.json` with `success=true`.
- Final outputs include real artifacts for depth, detection, references, contours, and constraints.
- The result is reported as pipeline feasibility, not as guaranteed ground-truth room dimensions.

Default local paths:

```bash
WORKSPACE="/Users/bytedance/Documents/毕业设计中后期"
SKILL_DIR="$WORKSPACE/中期后进展/space-spatial-constraints"
PYTHON="/Users/bytedance/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3"
IMAGE="$WORKSPACE/中期后进展/test_cases/用户附件.png"
DEPTH_ROOT="$WORKSPACE/中期后进展/Depth-Anything-V2-main"
YOLO_MODEL="$WORKSPACE/中期后进展/yolo_workspace/models/yolo11s.pt"
YOLO_WORLD_MODEL="$WORKSPACE/中期后进展/yolo_workspace/yolov8s-worldv2.pt"
CLIP_ROOT="$WORKSPACE/中期后进展/CLIP-main/CLIP-main"
RUN_DIR="$WORKSPACE/中期后进展/test_cases/mvp_validation"
```

## 2. Verification Steps

Run every step from a clean terminal. Record each command, exit code, and key output.

Before sign-required validation, verify YOLO-World dependencies:

```bash
"$PYTHON" -c 'import sys; sys.path.insert(0, "'"$CLIP_ROOT"'"); import clip, tqdm, ftfy, regex; print("OK: yolo-world dependencies")'
```

If this fails, install the missing packages into the validation Python environment and keep using the local CLIP source path:

```bash
"$PYTHON" -m pip install tqdm ftfy regex
```

### Step 1: Skill Structure

```bash
cd "$WORKSPACE"
"$PYTHON" 中期后进展/space-spatial-constraints/scripts/validate_skill.py \
  中期后进展/space-spatial-constraints
```

Pass criteria:

- Exit code is `0`.
- Output contains `OK: space-spatial-constraints`.

Stop if this fails. Fix missing files, frontmatter, `agents/openai.yaml`, or required scripts before continuing.

### Step 2: Depth Anything V2

```bash
cd "$SKILL_DIR"
"$PYTHON" scripts/depth_anything_runner.py \
  --image "$IMAGE" \
  --output-depth "$RUN_DIR/depth/depth_raw.npy" \
  --output-vis "$RUN_DIR/depth/depth_vis.png" \
  --root "$DEPTH_ROOT" \
  --encoder vitb \
  --input-size 384
```

Pass criteria:

- Exit code is `0`.
- JSON has `success=true`.
- `depth_shape` equals the input image height and width.
- `depth_std > 1e-6`.
- `depth_raw.npy` and `depth_vis.png` exist.

Stop if this fails. Do not continue to YOLO or calibration with old depth files.

### Step 3: YOLO Anchor Detection

```bash
cd "$SKILL_DIR"
"$PYTHON" scripts/yolo_anchor_detector.py \
  --image "$IMAGE" \
  --output-json "$RUN_DIR/references/references_yolo.json" \
  --output-vis "$RUN_DIR/detections/yolo_detection_boxes.png" \
  --raw-json "$RUN_DIR/detections/yolo_raw_detections.json" \
  --model "$YOLO_MODEL" \
  --confidence 0.20 \
  --min-pixel-height 30 \
  --max-per-class 6 \
  --imgsz 1280 \
  --sign-mode required \
  --yolo-world-model "$YOLO_WORLD_MODEL" \
  --sign-confidence 0.05 \
  --sign-imgsz 1280 \
  --clip-root "$CLIP_ROOT" \
  --clip-cache-root "$RUN_DIR/clip_cache" \
  --sign-real-height 0.6 \
  --anchor-selection curated \
  --max-calibration-anchors 5 \
  --sign-min-pixel-height 120
```

Pass criteria:

- Exit code is `0`.
- `raw_detection_count > 0`.
- `kept_count >= 2`.
- `kept_count <= 5`.
- At least one kept reference has `class="sign"`.
- Every kept sign reference has `front_facing_check.accepted=true`.
- Every kept reference has `class`, `bbox`, `real_height`, `confidence`, `pixel_height`, and `detector`.
- Small or low-quality detected signs that are not useful for calibration are rejected rather than kept.
- `references_yolo.json`, `yolo_raw_detections.json`, and `yolo_detection_boxes.png` exist.

Stop if this fails. Do not handwrite fake references to pass the MVP. For sign validation, a detected sign that is slanted, clipped, or not verifiably front-facing must stay rejected.

### Step 4: End-To-End Automatic Pipeline

```bash
cd "$SKILL_DIR"
"$PYTHON" scripts/extract_spatial_constraints_auto.py \
  --image "$IMAGE" \
  --output-dir "$RUN_DIR/auto_run" \
  --space-type airport_corridor \
  --fx 6057 \
  --fy 6057 \
  --depth-anything-root "$DEPTH_ROOT" \
  --depth-encoder vitb \
  --depth-input-size 384 \
  --yolo-model "$YOLO_MODEL" \
  --yolo-confidence 0.20 \
  --yolo-imgsz 1280 \
  --max-per-class 6 \
  --sign-mode required \
  --yolo-world-model "$YOLO_WORLD_MODEL" \
  --sign-confidence 0.05 \
  --sign-imgsz 1280 \
  --clip-root "$CLIP_ROOT" \
  --clip-cache-root "$RUN_DIR/clip_cache" \
  --sign-real-height 0.6 \
  --anchor-selection curated \
  --max-calibration-anchors 5 \
  --sign-min-pixel-height 120
```

Pass criteria:

- Exit code is `0`.
- `auto_run/results/spatial_constraints.json` exists.
- Final JSON has `success=true`.
- `failure_reasons` is empty.
- At least two references are used.
- No more than five references are used.
- At least one sign reference is detected and passes the front-facing check.
- JSON includes `depth_report`, `yolo_report`, `camera_model`, `calibration`, `dimensions`, and `artifacts`.

### Step 5: Artifact And Credibility Audit

```bash
"$PYTHON" -c 'import json, pathlib, numpy as np
root = pathlib.Path("/Users/bytedance/Documents/毕业设计中后期/中期后进展/test_cases/mvp_validation/auto_run")
skill = pathlib.Path("/Users/bytedance/Documents/毕业设计中后期/中期后进展/space-spatial-constraints")
data = json.loads((root / "results/spatial_constraints.json").read_text(encoding="utf-8"))
depth = np.load(root / "depth/depth_raw.npy")
refs = json.loads((root / "references/references_yolo.json").read_text(encoding="utf-8"))
artifacts = data.get("artifacts", {})
exists = {
    k: ((skill / v).resolve().exists() if not pathlib.Path(v).is_absolute() else pathlib.Path(v).exists())
    for k, v in artifacts.items()
}
print(json.dumps({
    "success": data.get("success"),
    "failure_reasons": data.get("failure_reasons"),
    "warnings": data.get("warnings"),
    "manual_review_needed": data.get("manual_review_needed"),
    "references_used": len(data.get("references_used", [])),
    "references_used_classes": [r.get("name_en") or r.get("class") for r in data.get("references_used", [])],
    "references_rejected": len(data.get("references_rejected", [])),
    "kept_count": refs.get("kept_count"),
    "kept_reference_classes": [r.get("class") for r in refs.get("references", [])],
    "detector_rejected_reasons": [r.get("rejected_reason") for r in refs.get("rejected", [])],
    "negative_depth_ratio": data.get("calibration", {}).get("negative_depth_ratio"),
    "calibration_mae": data.get("calibration", {}).get("mae"),
    "calibration_rmse": data.get("calibration", {}).get("rmse"),
    "camera_source": data.get("camera_model", {}).get("source"),
    "dimensions": data.get("dimensions"),
    "confidence": data.get("confidence"),
    "depth_shape": list(depth.shape),
    "depth_std": float(np.nanstd(depth)),
    "yolo": data.get("yolo_report"),
    "sign_references": [r for r in refs.get("references", []) if r.get("class") == "sign"],
    "artifact_exists": exists,
}, ensure_ascii=False, indent=2))'
```

Pass criteria:

- `success=true`.
- `failure_reasons=[]`.
- `references_used >= 2`.
- `kept_count <= 5`.
- At least one item appears in `sign_references`.
- `negative_depth_ratio <= 0.25`.
- `depth_std > 1e-6`.
- Every value in `artifact_exists` is `true`.
- `dimensions` exists, while the report still treats dimensions as estimated constraints.

## 3. Boundary Conditions

- Missing Depth checkpoint, YOLO weights, or imports such as `torch`, `cv2`, or `ultralytics` is an environment blocker.
- YOLO with `kept_count < 2` means the automatic MVP fails for that image and setting.
- In sign-required validation, zero accepted front-facing sign anchors is a failure, even if person/chair anchors are enough.
- A negative `scale_factor` is not automatically a failure; relative depth direction can be inverted.
- Sign anchors use fixed `real_height` only. Sign width is not a scale source because sign width varies.
- Slanted, edge-clipped, or uncertain sign detections must be rejected.
- `visible_depth` is only the visible depth in the image, not the full room or corridor length.
- The current dimension method uses `structure_slice_depth_contour`; it is acceptable for MVP feasibility, but not enough for high-confidence architectural measurement.
- High calibration error means the pipeline is feasible but the measurement is not yet reliable.

## 4. Iteration Strategy

Change only one parameter per retry and record the result.

Depth retries:

- Keep `--encoder vitb`.
- Try `--input-size 384` first.
- Increase only if the image needs more detail and runtime is acceptable.

YOLO retries:

- Try `--confidence 0.20`, then `0.10`, then `0.05`.
- Try `--imgsz 1280`, then `960`, then `640` if runtime is a problem.
- Inspect `rejected` reasons before changing anchor rules.
- For sign retries, inspect `sign_front_facing_unknown`, `sign_not_front_facing`, and `sign_touches_image_edge` before changing prompts or thresholds.

Calibration retries:

- Inspect `references_rejected`, residuals, `negative_depth_ratio`, `mae`, and `rmse`.
- Prefer improving anchor quality or camera parameters before changing output schema.
- Do not remove failure checks just to force `success=true`.

Stop after three failures in the same stage with the same class of error. Write a blocker report instead of continuing blind.

## 5. Blocker Report Template

```text
Stage:
Command:
Exit code:
Observed error:
Artifacts generated:
Artifacts missing:
What was verified as real:
Likely cause:
Next required action:
```

## 6. Pass Report Template

```text
MVP status: PASS
Skill validation: PASS
Depth Anything: PASS, shape=<H,W>, depth_std=<value>
YOLO: PASS, raw_detection_count=<n>, kept_count=<n>
Sign anchor: PASS, accepted_sign_count=<n>
Auto pipeline: PASS, references_used=<n>
Credibility audit: negative_depth_ratio=<value>, mae=<value>, rmse=<value>
Artifacts:
- depth_raw.npy
- depth_vis.png
- yolo_raw_detections.json
- yolo_detection_boxes.png
- references_yolo.json
- spatial_constraints.json
- spatial_constraints.contour.csv
Conclusion:
The real automatic pipeline is feasible. Dimensions are estimated constraints and require further accuracy validation before being treated as ground truth.
```

## 7. Current Reference Run

The 2026-06-11 validation run passed the MVP feasibility check with these key results:

```text
Depth shape: [4032, 3024]
Depth std: 3.125821352005005
YOLO raw detections: 44
YOLO kept anchors: 12
Auto references used: 11
Failure reasons: []
Negative depth ratio: 0.23679520515768035
Calibration MAE: 4.400211684742091
Calibration RMSE: 5.74530600127787
```

Interpretation: the real pipeline is feasible, but the current calibration error is large enough that the dimensions should not be presented as reliable ground-truth measurements.

## 8. SegFormer-B1 Spatial Surface Validation

This is a separate real-model validation stage. It must not be described as a
Depth Anything, YOLO, or final-dimensions result.

```bash
cd "$SKILL_DIR"
python3 -m pip install --user -r references/semantic_layout_requirements.txt
python3 scripts/download_segformer_b1_model.py \
  --model-dir "$WORKSPACE/中期后进展/models/segformer-b1-ade20k"
python3 scripts/semantic_layout_runner.py \
  --image "$IMAGE" \
  --model-dir "$WORKSPACE/中期后进展/models/segformer-b1-ade20k" \
  --output-dir "$WORKSPACE/中期后进展/test_cases/segformer_b1_surface_validation" \
  --device cpu
python3 scripts/verify_semantic_layout_run.py \
  --run-dir "$WORKSPACE/中期后进展/test_cases/segformer_b1_surface_validation" \
  --model-dir "$WORKSPACE/中期后进展/models/segformer-b1-ade20k"
```

Pass criteria:

- The runner and verifier both exit `0`.
- The output includes `semantic_layout.native_logits.npz`, `labels_native.npy`,
  `labels.npy`, both PNG visualizations, `model_execution.json`,
  `model_execution.log`, `semantic_layout.json`, and `artifact_manifest.json`.
- `model_execution.json.forward_pass_count` is `2` and verifier output has
  `replay_performed=true`.
- `artifact_manifest.json` hashes every success artifact and the local model
  manifest; the verifier recomputes labels from logits and reruns the model.
- Any missing model, import error, changed input/model/artifact, or replay
  mismatch is a failure. Only `semantic_layout.failure.json` may be published
  for a failed run.
