---
name: space-spatial-constraints
description: Extract explainable spatial constraints from indoor or transportation-space images by running Depth Anything V2 for relative depth, YOLO for scale-anchor detection, and robust depth calibration. Use when Codex needs to automatically generate anchor references from an image, calibrate relative depth, estimate visible width/height/depth with confidence and failure reasons, or produce JSON constraints for a modeling agent rather than unverified room dimensions. Also supports manual reference JSON as a fallback.
---

# Spatial Constraints

## Core Workflow

Use this skill to turn image evidence into a structured spatial-constraints JSON. Treat the result as a measured constraint set with uncertainty, not as guaranteed ground-truth room dimensions.

1. Prefer the automatic pipeline for a raw image: Depth Anything V2 generates relative depth, YOLO detects anchors, then geometry calibration estimates constraints.
2. Run `scripts/extract_spatial_constraints_auto.py` with the image and output directory.
3. If the user gives real measured reference data, convert it to `measurement_hints.v1` JSON and pass it with `--measurement-hints`.
4. Inspect `success`, `failure_reasons`, `warnings`, `camera_model`, `references_used`, `measurement_hints_used`, `calibration`, and `dimensions`.
5. If YOLO or calibration fails, report exact failure reasons and use manual references only as a fallback.

## Quick Command

```bash
python scripts/extract_spatial_constraints_auto.py \
  --image /path/to/image.png \
  --output-dir /path/to/run_dir \
  --space-type airport_corridor \
  --fx 6057 --fy 6057
```

Useful options:

```bash
--yolo-confidence 0.20
--yolo-model /path/to/yolo11s.pt
--sign-mode required
--yolo-world-model /path/to/yolov8s-worldv2.pt
--clip-root /path/to/CLIP-main
--depth-anything-root /path/to/Depth-Anything-V2-main
--max-per-class 6
--max-negative-depth-ratio 0.25
--measurement-hints /path/to/measurement_hints.json
--structure-frame-method auto
--semantic-long-side 1024
--slice-anchor-name yolo_person_5
--no-structure-frame
--structure-line-min-length-ratio 0.06
```

Manual fallback:

```bash
python scripts/extract_spatial_constraints.py \
  --image /path/to/image.png \
  --depth /path/to/depth_raw.npy \
  --references /path/to/references.json \
  --output /path/to/spatial_constraints.json \
  --measurement-hints /path/to/measurement_hints.json
```

## Measurement Hints

Measurement hints are optional real-world reference data from the user. If no
`--measurement-hints` file is provided, the pipeline must run exactly like the
normal YOLO + Depth Anything workflow.

When the user describes measurements in natural language, summarize them into a
reviewable JSON file before running Python. Do not let free-form text enter the
calibration code directly.

Supported hint types:

- `point_distance`: measured camera-to-point or camera-to-bbox distance.
- `object_height` and `object_width`: measured physical size for a visible bbox or named reference.
- `space_height`: measured room, corridor, or hall height.
- `segment_length`: measured distance between two marked image points, used as a consistency check.

Hints improve calibration only when they can be tied to image evidence. Invalid
or conflicting hints must be reported through `measurement_hints_rejected` or
`warnings`; they must not be used to fabricate YOLO detections or bypass Depth
Anything.

## Structure Frame

The default `--structure-frame-method auto` now runs the semantic-depth VP
candidate after Depth Anything, YOLO, and metric calibration. It uses
SegFormer-B1 ADE20K at `--semantic-long-side 1024`, depth curvature, a
person/clutter exclusion mask, weighted line fitting, and a shared VP quality
gate. If four semantic structure lines pass and a person bottom-center anchor
can form a valid projective anchor slice, the result may report
`dimensions.method = semantic_depth_vp_projective_anchor_slice`.

The slice is constructed from structure-line intersections, not from an image
scanline or an orthogonalized rectangle: the bottom edge passes through the
person bbox bottom-center, floor corners lie on the extended floor-wall lines,
and ceiling corners lie on the extended ceiling-wall lines through vertical
projective boundaries. Person anchors are preferred because the bbox
bottom-center is treated as ground contact. Non-person anchors such as signs are
reported as candidates but are not used for final dimensions without a reliable
ground projection. Use `--slice-anchor-name` when a specific person should be
used for a replayable experiment.

This is still a conservative experimental path: weak lines, especially
`left_floor_wall`, must remain visible as warnings and should reduce width
confidence. If semantic-depth VP fails, the result falls back to the V1
structure frame or the normal `structure_slice_depth_contour` dimensions. Use
`--structure-frame-method legacy` to test only the older OpenCV baseline,
`semantic-depth-vp` to test the semantic candidate without V1, and
`none`/`--no-structure-frame` only for ablation.

## SegFormer Surface Validation

Before integrating semantic layout into the measurement path, validate spatial
surfaces independently with the locally pinned SegFormer-B1 ADE20K checkpoint.
This validation does not run Depth Anything, YOLO, calibration, or dimensions.
For the current airport-image structure-line work, use `--long-side 1024`.
Lower resolution is coarser, while 1536 has been observed to overfit local
texture and should be treated as a rejection/ablation case, not the default.
Increasing `--long-side` is therefore an ablation, not an automatic upgrade:
keep the higher-resolution result only when its native semantic contact trace
is more coherent and its final structure/slice residuals improve over the
baseline. More boundary pixels alone are not evidence of a better spatial line.

Install the Python 3.9-compatible dependency, explicitly download the approved
model once, then run only from the local model directory:

```bash
python3 -m pip install --user -r references/semantic_layout_requirements.txt
python3 scripts/download_segformer_b1_model.py \
  --model-dir ../models/segformer-b1-ade20k
python3 scripts/semantic_layout_runner.py \
  --image ../test_cases/用户附件.png \
  --model-dir ../models/segformer-b1-ade20k \
  --output-dir ../test_cases/segformer_b1_surface_validation \
  --long-side 1024 \
  --device cpu
python3 scripts/verify_semantic_layout_run.py \
  --run-dir ../test_cases/segformer_b1_surface_validation \
  --model-dir ../models/segformer-b1-ade20k
```

The runner is offline after download and publishes a successful run only after
an independent local replay reproduces the saved raw logits. Inspect
`semantic_layout.failure.json` when a run fails; do not treat an overlay without
`artifact_manifest.json` and a passing verifier as real model evidence.

## Semantic-Depth VP Structure-Line Module

The preferred structure-line direction is `semantic_depth_vp_fitter.py`, not
full-image generic LSD/Hough line selection. It remains runnable as an
independent replayable module, and `extract_spatial_constraints_auto.py` now
calls it in `auto` mode before deciding whether to overwrite dimensions.

Use the 1024 SegFormer replay artifact by default:

```bash
python3 scripts/semantic_depth_vp_fitter.py \
  --image ../test_cases/用户附件.png \
  --semantic-run-dir ../test_cases/segformer_b1_1024_aspect_validation \
  --depth ../test_cases/IMG_3346_skill_run/depth/用户附件_depth_raw.npy \
  --person-references ../test_cases/IMG_3346_skill_run/refs/references_people_4_diagnostic.json \
  --output-dir ../test_cases/semantic_depth_vp_fit_1024
python3 scripts/semantic_depth_vp_fitter.py \
  --image ../test_cases/用户附件.png \
  --semantic-run-dir ../test_cases/segformer_b1_1024_aspect_validation \
  --depth ../test_cases/IMG_3346_skill_run/depth/用户附件_depth_raw.npy \
  --person-references ../test_cases/IMG_3346_skill_run/refs/references_people_4_diagnostic.json \
  --verify-run ../test_cases/semantic_depth_vp_fit_1024
```

See [references/semantic_depth_vp_1024_record.md](references/semantic_depth_vp_1024_record.md)
for the phase record, ablations, and limitations. Read the generated
`semantic_depth_vp_structure_frame.quality_gate` before trusting any
line-guided width.

### Autonomous Structure And Slice Refinement

For every semantic-depth VP run, the agent must treat the original image, the
semantic mask, the fitted structure lines, and the blue person-anchored slice
as one evidence loop. A plausible-looking line or rectangle is not sufficient.

1. Inspect the original image beside the native-resolution semantic mask before
   accepting a candidate. First identify which visible wall/ceiling/floor region
   is the intended spatial side; do not assume that every `wall-floor` contact
   is a room boundary.
2. Fit wall-ceiling candidates from the exact semantic contact band. For a
   floor-wall boundary interrupted by people, chairs, counters, or glazing,
   trace the wall lower envelope and floor upper envelope through short
   occlusions, then keep only its coherent run. Do not replace it with a
   generic RGB/Hough edge.
3. Couple each floor-wall search to the corresponding ceiling-wall line: use the
   ceiling line's inner endpoint to define the adjacent side search window. This
   prevents a central counter or distant partition from winning merely because
   it has more support pixels.
4. Check side visibility after fitting. A claimed left/right floor boundary must
   have inlier support in its matching outer image band. A central-only contact
   must be recorded as `boundary_not_observed_in_expected_side_region` and
   rendered as a local diagnostic, not presented as confirmed structure.
5. Keep all candidate points, rejected points, search windows, semantic contrast,
   VP residual, side-visibility result, and replacement decisions in the run
   artifact. When evidence remains weak, publish `best_available_estimate` with
   its warnings rather than inventing measurement-grade dimensions.
6. Treat the blue slice as a diagnostic constraint, not a decoration. Evaluate
   its anchor alternatives, in-image corners, left/right height disagreement,
   structure-line extrapolation, and containment of the selected ground anchor.
   For an aligned-view display, fit the blue rectangle jointly against all four
   lines with semantic evidence weights; never flatten it by blindly averaging
   two unreliable heights. Persist the per-line pixel residuals.
7. If a blue slice exposes a large residual, return to the failed boundary role
   and retry only that role's local semantic evidence. Do not silently keep the
   old line, and do not use the displayed rectangle for metric dimensions unless
   the underlying line evidence passes independently.

The fitted output must always identify whether a boundary is observed,
occlusion-bridged, or display-only inferred. The visual overlay and JSON must
agree about that status.

## Anchor Rules

YOLO v1 uses stable COCO anchors first: person, bench, chair, and couch. Person anchors are preferred because YOLO detects them reliably in transportation spaces.

Airport or transportation sign anchors are supported through YOLO-World when `--sign-mode` is `auto` or `required`. Sign anchors use only a fixed real height, default `0.6m`; sign width is not used for metric calibration because sign width varies by venue and design. A sign must be front-facing before it can be used as an anchor. Slanted signs, edge-clipped signs, or detections whose front-facing geometry cannot be verified are rejected and reported with a failure reason.

Avoid using column height, lights, screens, plants, or decorative objects as primary scale anchors.

Require at least two usable anchors. The default `curated` anchor selection keeps at most five calibration anchors, chosen from the clearest and most complete detections in the specific image. It may select multiple clear front-facing signs when people are absent, or select only the strongest people when no signs are available. More detections are kept as raw evidence, but they do not all participate in calibration. Use `--anchor-selection broad` only for comparison with the older many-anchor behavior.

More anchors help only when they are non-duplicate, visible, complete, and geometrically diverse. The script rejects tiny boxes, small signs that are poor calibration references, missing heights, duplicate boxes, invalid coordinates, unselected lower-quality anchors, and poor calibration results.

## Interpreting Results

- `scale_factor` may be negative. Do not force it positive; the sign can correctly encode that the relative depth direction is inverted.
- `visible_depth` is the depth visible in the image, not necessarily the full room or hall length.
- `dimensions.method` may be `semantic_depth_vp_projective_anchor_slice` when semantic-depth VP lines provide a person-grounded projective slice, or `structure_frame_anchor_aligned` for the older V1 baseline.
- If `height` is `null`, state that height was not reliably observed.
- If `measurement_hints_used` is non-empty, state which user measurements affected calibration or height.
- If `manual_review_needed` is true, explain which evidence should be supplied or corrected.

Read `references/schema.md` when implementing consumers of the JSON. Read `references/workflow.md` when modifying or extending the extraction procedure.
For the V2 semantic-layout extension, use [references/spatial_slice_target_reference.md](references/spatial_slice_target_reference.md)
as the visual product requirement: semantic surfaces identify candidates, DeepLSD plus vanishing-point reasoning
attempts to refine only their true spatial boundaries, and the person-anchored 3D slice determines the measured endpoints.
