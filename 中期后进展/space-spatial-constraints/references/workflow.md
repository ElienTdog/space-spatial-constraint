# Spatial Constraints Workflow

## 1. Inputs

Automatic pipeline requires:

- RGB image path.

Optional:

- `--fx` and `--fy`.
- `--fov-degrees`.
- `--space-type`.
- `--measurement-hints` when the user supplies real measured reference data.
- `--no-structure-frame` only for ablation or regression comparison.
- `--structure-line-min-length-ratio`, default `0.06`.

Manual fallback requires:

- RGB image path.
- Relative depth `.npy` path.
- Reference JSON with anchor `bbox` and `real_height`.

Optional measurement hints:

- Convert user natural language into `measurement_hints.v1` JSON first.
- Do not pass free-form natural language into Python.
- If no hints are supplied, run the existing YOLO + Depth Anything flow unchanged.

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

When `--measurement-hints` is provided, merge usable hint-derived distance
constraints with YOLO anchors before fitting. `point_distance` contributes a
direct real distance at a sampled pixel or bbox center. `object_height` and
`object_width` become distance constraints through the camera model and measured
pixel size. Weight hints by their confidence and uncertainty, and keep YOLO
anchors as real model evidence.

Allow positive or negative `k`. A negative `k` can be valid when the relative depth direction is inverted.

Reject or fail when:

- fewer than two usable anchors remain;
- calibrated non-positive depth ratio exceeds the threshold;
- large residuals remove too many references;
Low class diversity is reported as a quality warning instead of an automatic failure for person-heavy scenes.

## 7. Dimension Estimate

The current automatic pipeline still contains a conservative V1 spatial
reference-frame stage after calibration and before final reporting:

```text
RGB -> Canny -> HoughLinesP -> depth-filtered line candidates -> anchor-aligned local frame
```

Use person anchors first. The person's bbox bottom-center defines the local
measurement slice. If no person is available, use the highest-quality anchor
center. Width is accepted as `structure_frame_anchor_aligned` only when reliable
left and right structure-line boundaries cross the local slice.

If structure-line evidence is not reliable, fall back to a horizontal depth
slice:

- width from the X range of a valid structure slice;
- visible depth from the Z range of that slice;
- height from a central vertical band when reliable, otherwise `null`.

Call the depth result `visible_depth`, not full room length.
When fallback happens, keep the depth-slice result and warn with
`structure_frame_fallback_to_depth_slice`. Use `--no-structure-frame` only when
explicitly comparing against the older depth-slice-only behavior.

Structure-frame line evidence is reported in `spatial_frame`,
`structure_lines_used`, and `structure_lines_rejected`. It is only boundary
evidence; it must not replace Depth Anything, YOLO, or measurement hints.

For new true structure-line work, do not extend full-image generic line
selection as the recommended path. The current V2 candidate is the independent
semantic-depth VP trial:

```text
SegFormer-B1 ADE20K long-side 1024
-> floor/wall/ceiling soft probabilities
-> depth curvature support
-> person and clutter exclusion mask
-> weighted line fitting
-> shared VP eligibility gate
```

This trial is recorded in
`references/semantic_depth_vp_1024_record.md`. It can mark four structure
boundary rays as `eligible_for_dimensions`, but it is not yet integrated into
the final `dimensions` calculation. Treat V1 OpenCV structure-frame as a
baseline/fallback, not as the preferred next research direction.

If a valid `space_height` hint exists, use it as the reported
`dimensions.height` after calibration succeeds. Preserve the previous image
estimate in `height_before_measurement_hint` when present, and emit a warning if
the measured height conflicts with the image-derived estimate.

`segment_length` hints are checked after metric depth calibration. Report their
predicted length, absolute error, and whether they are consistent or conflicting;
do not use them to fake a successful calibration.

## 8. Reporting

Always report:

- Depth Anything output stats;
- YOLO raw and kept detection counts;
- sign detector mode and accepted sign count when sign detection is enabled;
- camera model source;
- anchors used and rejected;
- measurement hints used and rejected;
- structure frame, structure lines used, and structure lines rejected when requested;
- calibration `k`, `b`, error metrics, and negative depth ratio;
- calibration source counts for YOLO anchors and measurement hints;
- dimensions with confidence;
- warnings and failure reasons.

If the output is uncertain, ask for better anchors, EXIF/focal data, or manual review.
