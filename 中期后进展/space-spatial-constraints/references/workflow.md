# Spatial Constraints Workflow

## 0. Spatial Acquisition v1 Main Workflow

The primary entry points are:

```text
spatial_acquisition_request.v1
-> spatial-acquire inspect
-> immutable capture and EXIF normalization
-> per-view semantic, relative-depth, line, junction, and VP evidence
-> pairwise overlap and multi-view geometry when 2-5 views support it
-> acquisition-frame partial planes and topology
-> relative dimensions plus scale-graded metric hypotheses
-> preliminary observability report and P0-P4 route
-> model_spatial_inspection.v1
-> multimodal review of the original image and bound evidence
-> model_spatial_assessment.v1
-> spatial-acquire solve
-> deterministic assessment verification
-> RGB + semantic-contact local line refit
-> junction, VP, selected-camera plane, topology, layout, and section recompute
-> recomputed observability report and P0-P4 route
-> layout-linked Top-K Rhino seeds, G15, and quality report
-> spatial_acquisition_manifest.v1 written last
```

This main path supports oblique views and does not require every image to
produce a closed person-anchored rectangle. The remaining sections describe
the preserved legacy single-image implementation used as an evidence provider.
See `multiview_oblique_workflow.md` and
`spatial_acquisition_quality_gates_v1.md`.

The model assessment is semantic input, not geometry truth. A rejected weak
person anchor can invalidate its legacy calibration. A proposed door, tile, or
other object remains a bounded `vlm_prior` candidate until an algorithm or user
measurement validates it. Structural-line hints must match an existing
algorithmic line before they appear in verification output, and camera choices
must reference an existing camera hypothesis.

The invoking Agent performs the multimodal review; this Skill does not call a
model API. A verified line segment is a bounded search window, not output
geometry. `solve` accepts a replacement line only after deterministic RGB-edge
and semantic-contact support passes. Accepted surface regions can crop an
existing semantic class for plane refitting, but cannot invent a class. A
selected camera must already exist in `camera_evidence.v1`.

When `engine_config.enable_v2_layout=true`, the same run additionally performs:

```text
bounded camera hypotheses
-> camera-specific local-normal regions
-> deduplicated piecewise planes
-> plane intersections
-> open floor-polygon candidates
-> local cross-sections
-> Top-3 joint layout hypotheses
-> cheap image-space projection scoring
```

These outputs are optional manifest extensions, so the V1 record contract and
legacy consumers remain unchanged. See
`oblique_nonrectangular_quality_gates_v2.md`.

Every successful run also emits `observability_report.v1` and
`spatial_pipeline_route.v1`. The router selects the strongest eligible path:

```text
P4 multi-view + usable metric scale
P3 multi-view + relative scale
P2 single-view path + usable metric anchor
P1 single-view path + reliable camera intrinsics
P0 weak-prior fallback
```

See `pipeline_routing_v1.md`.

## 1. Inputs

Automatic pipeline requires:

- RGB image path.

Optional:

- `--fx` and `--fy`.
- `--fov-degrees`.
- `--space-type`.
- `--measurement-hints` when the user supplies real measured reference data.
- `--structure-frame-method auto|semantic-depth-vp|legacy|none`, default `auto`.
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
distance = fy * real_height / pixel_height
```

This is only a pinhole approximation for an upright, fully visible reference
whose top and bottom are at approximately the same depth. Camera pose,
distortion, truncation, and object-size variation remain error sources.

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
- the fitted scale slope is zero or numerically degenerate;
- calibrated non-positive depth ratio exceeds the threshold;
- large residuals remove too many references;
Low class diversity is reported as a quality warning instead of an automatic failure for person-heavy scenes.

## 7. Dimension Estimate

The default automatic structure-frame method is now `auto`:

```text
Depth Anything + YOLO + calibration
-> SegFormer-B1 ADE20K long-side 1024
-> semantic-depth VP structure lines
-> quality gate
-> person bottom-center projective anchor slice
-> line-guided width/height + conservative fallback depth
```

The semantic-depth VP stage combines SegFormer floor/wall/ceiling probabilities,
depth curvature, person/clutter exclusion, weighted line fitting, and a shared
vanishing-point gate. It is the preferred structure-line candidate because it
does not rely on full-image generic LSD/Hough line filtering.

The stage may update `dimensions.method` to
`semantic_depth_vp_projective_anchor_slice` only when:

- all four `left/right × ceiling_wall/floor_wall` boundaries are accepted;
- the shared VP is accepted;
- each accepted line passes minimum support/inlier/span thresholds;
- a person bottom-center ground anchor has valid metric depth;
- the projective slice corners can be constructed from the extended structure
  lines and lifted back to local 3D evidence.

The slice is built by projective construction: the bottom edge is the image
horizontal line through the person's bbox bottom-center, the floor corners are
its intersections with the extended floor-wall lines, and the ceiling corners
come from vertical lines through those floor corners intersecting the extended
ceiling-wall lines. Intersections may be outside the image and are preserved in
the artifact. Non-person references such as signs are recorded as candidates but
are not used for final dimensions unless a reliable ground projection is
available. Use `--slice-anchor-name yolo_person_5` to reproduce a specific
person-anchored slice.

If semantic-depth VP is rejected or the projective anchor slice cannot be built, the
pipeline keeps the existing V1/depth fallback. The V1 baseline remains:

```text
RGB -> Canny -> HoughLinesP -> depth-filtered line candidates -> anchor-aligned local frame
```

If no structure-line evidence is reliable, fall back to a horizontal depth
slice:

- width from the X range of a valid structure slice;
- visible depth from the Z range of that slice;
- height from a central vertical band when reliable, otherwise `null`.

Call the depth result `visible_depth`, not full room length. When fallback
happens, keep the depth-slice result and warn with
`structure_frame_fallback_to_depth_slice`,
`semantic_depth_vp_quality_gate_failed_fallback_to_legacy_or_depth_slice`, or
`semantic_depth_vp_projective_anchor_slice_failed_fallback_to_legacy_or_depth_slice` as
appropriate. Use `--structure-frame-method legacy` to compare against the older
OpenCV V1 baseline, `semantic-depth-vp` to disable V1 and test only the semantic
candidate plus depth fallback, and `none`/`--no-structure-frame` only for
depth-slice ablation.

Structure-frame line evidence is reported in `spatial_frame`,
`semantic_depth_vp_structure_frame`, `structure_lines_used`, and
`structure_lines_rejected`. It is only boundary evidence; it must not replace
Depth Anything, YOLO, or measurement hints. The phase record and ablations are
in `references/semantic_depth_vp_1024_record.md`.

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
