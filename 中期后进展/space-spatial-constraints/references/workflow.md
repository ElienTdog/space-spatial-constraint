# Spatial Constraints Workflow

## 1. Inputs

Automatic pipeline requires:

- RGB image path.

Optional:

- `--fx` and `--fy`.
- `--fov-degrees`.
- `--space-type`.

Manual fallback requires:

- RGB image path.
- Relative depth `.npy` path.
- Reference JSON with anchor `bbox` and `real_height`.

## 2. Camera Model

Use provided `fx/fy` first. If absent, estimate focal length from horizontal FOV:

```text
fx = image_width / (2 * tan(FOV / 2))
```

Default FOV is 65 degrees. Treat FOV-derived camera models as low-confidence assumptions.

## 3. Depth Anything

Run local Depth Anything V2 before anchor calibration:

```text
image -> depth_raw.npy + depth_vis.png
```

Validate that depth shape equals image height/width and that the depth standard deviation is non-zero.

## 4. YOLO Anchor Detection

Run local YOLO11 on the same image and convert detections into skill references. When sign anchors are enabled, also run YOLO-World with local CLIP support:

```text
raw detection -> eligibility filtering -> adaptive anchor curation -> calibration residual filtering
```

Default YOLO11 anchor classes are `person`, `bench`, `chair`, and `couch`. YOLO-World sign prompts include `sign`, `board`, `indicator`, `text`, `panel`, `notice`, `plaque`, `direction sign`, `gate sign`, `airport sign`, and `information board`.

Each emitted reference must contain `class`, `bbox`, `real_height`, `confidence`, `pixel_height`, `size_source`, and `detector`. In the default `curated` mode, `references` contains only the selected calibration anchors, not every usable detection. Raw model outputs stay in `detections/yolo_raw_detections.json`, and real but unselected candidates are recorded in `rejected`.

Sign anchors are normalized to `class: sign`. They use only `real_height`, default `0.6m`; sign width is not used for scale calibration. A sign must pass a front-facing check before it can become a reference. The check rejects edge-clipped signs, extreme aspect ratios, or sign crops without reliable near-horizontal sign edges.

Reject detections with tiny boxes, invalid coordinates, unsupported classes, or duplicate IoU. Adaptive anchor curation then selects at most five high-quality calibration anchors from the remaining candidates. The selection is image-dependent: multiple clear front-facing signs may be used when people are absent, while person-heavy images should keep only the clearest and most complete people. Small signs below the sign calibration height threshold are rejected even if YOLO-World detects them.

Use `--anchor-selection broad` only when comparing against the older many-anchor behavior. MVP validation should use the default `curated` mode.

## 5. Anchor Preparation

For each anchor:

1. Check `bbox`.
2. Infer `pixel_height` if missing.
3. Check `real_height`.
4. Reject tiny boxes.
5. Deduplicate by IoU.
6. Apply adaptive anchor curation unless broad mode is requested.
7. Sample relative depth at the bbox center using a small median window.
8. Estimate anchor distance:

```text
distance = fx * real_height / pixel_height
```

## 6. Depth Calibration

Fit:

```text
metric_depth = k * relative_depth + b
```

Allow positive or negative `k`. A negative `k` can be valid when the relative depth direction is inverted.

Reject or fail when:

- fewer than two usable anchors remain;
- calibrated non-positive depth ratio exceeds the threshold;
- large residuals remove too many references;
Low class diversity is reported as a quality warning instead of an automatic failure for person-heavy scenes.

## 7. Dimension Estimate

Current v1 does not use structural-line extraction. It uses a fallback horizontal depth slice:

- width from the X range of a valid structure slice;
- visible depth from the Z range of that slice;
- height from a central vertical band when reliable, otherwise `null`.

Call the depth result `visible_depth`, not full room length.

## 8. Reporting

Always report:

- Depth Anything output stats;
- YOLO raw and kept detection counts;
- sign detector mode and accepted sign count when sign detection is enabled;
- camera model source;
- anchors used and rejected;
- calibration `k`, `b`, error metrics, and negative depth ratio;
- dimensions with confidence;
- warnings and failure reasons.

If the output is uncertain, ask for better anchors, EXIF/focal data, or manual review.
