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

Run local YOLO11 on the same image and convert detections into skill references:

```text
YOLO detections -> references_yolo.json
```

Default anchor classes are `person`, `bench`, `chair`, and `couch`. Each emitted reference must contain `class`, `bbox`, `real_height`, `confidence`, `pixel_height`, `size_source`, and `detector`.

Reject detections with tiny boxes, invalid coordinates, unsupported classes, or duplicate IoU. Keep up to six same-class anchors for person-heavy scenes so calibration residual checks can remove poor anchors.

## 5. Anchor Preparation

For each anchor:

1. Check `bbox`.
2. Infer `pixel_height` if missing.
3. Check `real_height`.
4. Reject tiny boxes.
5. Deduplicate by IoU.
6. Deduplicate by class and IoU.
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
- camera model source;
- anchors used and rejected;
- calibration `k`, `b`, error metrics, and negative depth ratio;
- dimensions with confidence;
- warnings and failure reasons.

If the output is uncertain, ask for better anchors, EXIF/focal data, or manual review.
