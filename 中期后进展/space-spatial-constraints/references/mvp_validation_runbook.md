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
RUN_DIR="$WORKSPACE/中期后进展/test_cases/mvp_validation"
```

## 2. Verification Steps

Run every step from a clean terminal. Record each command, exit code, and key output.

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
  --imgsz 1280
```

Pass criteria:

- Exit code is `0`.
- `raw_detection_count > 0`.
- `kept_count >= 2`.
- Every kept reference has `class`, `bbox`, `real_height`, `confidence`, `pixel_height`, and `detector`.
- `references_yolo.json`, `yolo_raw_detections.json`, and `yolo_detection_boxes.png` exist.

Stop if this fails. Do not handwrite fake references to pass the MVP.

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
  --max-per-class 6
```

Pass criteria:

- Exit code is `0`.
- `auto_run/results/spatial_constraints.json` exists.
- Final JSON has `success=true`.
- `failure_reasons` is empty.
- At least two references are used.
- JSON includes `depth_report`, `yolo_report`, `camera_model`, `calibration`, `dimensions`, and `artifacts`.

### Step 5: Artifact And Credibility Audit

```bash
"$PYTHON" -c 'import json, pathlib, numpy as np
root = pathlib.Path("/Users/bytedance/Documents/毕业设计中后期/中期后进展/test_cases/mvp_validation/auto_run")
skill = pathlib.Path("/Users/bytedance/Documents/毕业设计中后期/中期后进展/space-spatial-constraints")
data = json.loads((root / "results/spatial_constraints.json").read_text(encoding="utf-8"))
depth = np.load(root / "depth/depth_raw.npy")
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
    "references_rejected": len(data.get("references_rejected", [])),
    "negative_depth_ratio": data.get("calibration", {}).get("negative_depth_ratio"),
    "calibration_mae": data.get("calibration", {}).get("mae"),
    "calibration_rmse": data.get("calibration", {}).get("rmse"),
    "camera_source": data.get("camera_model", {}).get("source"),
    "dimensions": data.get("dimensions"),
    "confidence": data.get("confidence"),
    "depth_shape": list(depth.shape),
    "depth_std": float(np.nanstd(depth)),
    "yolo": data.get("yolo_report"),
    "artifact_exists": exists,
}, ensure_ascii=False, indent=2))'
```

Pass criteria:

- `success=true`.
- `failure_reasons=[]`.
- `references_used >= 2`.
- `negative_depth_ratio <= 0.25`.
- `depth_std > 1e-6`.
- Every value in `artifact_exists` is `true`.
- `dimensions` exists, while the report still treats dimensions as estimated constraints.

## 3. Boundary Conditions

- Missing Depth checkpoint, YOLO weights, or imports such as `torch`, `cv2`, or `ultralytics` is an environment blocker.
- YOLO with `kept_count < 2` means the automatic MVP fails for that image and setting.
- A negative `scale_factor` is not automatically a failure; relative depth direction can be inverted.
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
