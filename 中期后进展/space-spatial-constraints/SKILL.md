---
name: space-spatial-constraints
description: Extract explainable spatial constraints from indoor or transportation-space images by running Depth Anything V2 for relative depth, YOLO for scale-anchor detection, and robust depth calibration. Use when Codex needs to automatically generate anchor references from an image, calibrate relative depth, estimate visible width/height/depth with confidence and failure reasons, or produce JSON constraints for a modeling agent rather than unverified room dimensions. Also supports manual reference JSON as a fallback.
---

# Spatial Constraints

## Core Workflow

Use this skill to turn image evidence into a structured spatial-constraints JSON. Treat the result as a measured constraint set with uncertainty, not as guaranteed ground-truth room dimensions.

1. Prefer the automatic pipeline for a raw image: Depth Anything V2 generates relative depth, YOLO detects anchors, then geometry calibration estimates constraints.
2. Run `scripts/extract_spatial_constraints_auto.py` with the image and output directory.
3. Inspect `success`, `failure_reasons`, `warnings`, `camera_model`, `references_used`, `calibration`, and `dimensions`.
4. If YOLO or calibration fails, report exact failure reasons and use manual references only as a fallback.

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
--depth-anything-root /path/to/Depth-Anything-V2-main
--max-per-class 6
--max-negative-depth-ratio 0.25
```

Manual fallback:

```bash
python scripts/extract_spatial_constraints.py \
  --image /path/to/image.png \
  --depth /path/to/depth_raw.npy \
  --references /path/to/references.json \
  --output /path/to/spatial_constraints.json
```

## Anchor Rules

YOLO v1 uses stable COCO anchors first: person, bench, chair, and couch. Person anchors are preferred because YOLO detects them reliably in transportation spaces. Avoid using column height, lights, screens, plants, or decorative objects as primary scale anchors.

Require at least two usable anchors. More anchors help only when they are non-duplicate, visible, and geometrically diverse. The script rejects tiny boxes, missing heights, duplicate boxes, invalid coordinates, and poor calibration results.

## Interpreting Results

- `scale_factor` may be negative. Do not force it positive; the sign can correctly encode that the relative depth direction is inverted.
- `visible_depth` is the depth visible in the image, not necessarily the full room or hall length.
- If `height` is `null`, state that height was not reliably observed.
- If `manual_review_needed` is true, explain which evidence should be supplied or corrected.

Read `references/schema.md` when implementing consumers of the JSON. Read `references/workflow.md` when modifying or extending the extraction procedure.
