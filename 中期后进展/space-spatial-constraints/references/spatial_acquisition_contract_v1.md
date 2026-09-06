# Spatial Acquisition Contract v1

## Purpose

`spatial_acquisition_manifest.v1` is the portable entry point for spatial
evidence produced from one to five indoor images. It separates:

```text
observations -> masks, relative depth, lines, junctions, vanishing points
estimates    -> camera hypotheses, planes, topology, dimensions, Rhino seeds
reliability  -> status, confidence, intervals, hard gates, downgrade reasons
```

The bundle is not a survey. Without an L1/L2 scale source it remains:

```text
estimate_class = view-conditioned estimate
model_class = EstimateOnly
```

## Commands

```bash
python3 scripts/spatial_acquire.py inspect \
  --request /absolute/acquisition_request.json \
  --output-dir /absolute/inspection_bundle
python3 scripts/create_model_assessment_example.py \
  --inspection-bundle /absolute/inspection_bundle \
  --output /absolute/model_spatial_assessment.v1.json
python3 scripts/spatial_acquire.py solve \
  --inspection-bundle /absolute/inspection_bundle \
  --assessment /absolute/model_spatial_assessment.v1.json \
  --output-dir /absolute/solved_bundle
```

The generated assessment file is a bundle-bound scaffold. A multimodal model
must replace its example judgments after reviewing the image assets and
evidence indexed by `model_spatial_inspection.v1`. The `analyze` command
remains a deterministic one-stage compatibility path. The Skill itself does
not call a model API; the invoking Agent supplies the assessment.

Exit codes:

- `0`: a manifest was published and independently validated. Its business
  status may be `passed`, `partial`, or `unavailable`.
- `2`: request or contract invalid.
- `3`: runtime failure before a trustworthy manifest was published.

## Request

```json
{
  "schema_version": "spatial_acquisition_request.v1",
  "request_id": "uuid",
  "images": [
    {
      "image_id": "view-01",
      "path": "/absolute/reference.jpg",
      "sha256": "lowercase-sha256"
    }
  ],
  "space_type": "airport_concourse",
  "measurement_hints_file": null,
  "camera_calibration_file": null,
  "requested_capabilities": [
    "camera",
    "semantic_surfaces",
    "depth",
    "structural_lines",
    "vanishing_frame",
    "planes",
    "scale_anchors",
    "topology",
    "reconstruction_seeds"
  ],
  "engine_config": {}
}
```

Images are unordered. Geometry fusion is attempted only when pairwise overlap,
inlier, cheirality, and parallax gates pass. Images that cannot be fused remain
available as separate view groups.

## Bundle

```text
spatial_acquisition_manifest.json
capture_manifest.json
camera_evidence.json
semantic_surfaces.json
depth_evidence.json
line_junction_evidence.json
vanishing_frame.json
plane_evidence.json
scale_anchor_evidence.json
spatial_topology.json
reconstruction_seeds.json
quality_report.json
observability_report.v1.json
pipeline_route.v1.json
model_spatial_inspection.v1.json
model_spatial_assessment.v1.json
model_assessment_verification.v1.json
artifacts/views/view-XX/*
legacy/views/view-XX/*
```

Every requested capability has an explicit record. A missing capability uses
`status=unavailable`; it is never implied by omitting the file.

V2 piecewise-layout support is published through optional, hash-bound manifest
extensions while the fixed V1 `records` set remains unchanged:

```text
extensions.spatial_layout_hypotheses_v2 -> spatial_layout_hypotheses.v2.json
extensions.cross_section_evidence_v2    -> cross_section_evidence.v2.json
extensions.observability_report_v1       -> observability_report.v1.json
extensions.pipeline_route_v1             -> pipeline_route.v1.json
extensions.model_spatial_inspection_v1    -> model_spatial_inspection.v1.json
extensions.model_spatial_assessment_v1    -> model_spatial_assessment.v1.json
extensions.model_assessment_verification_v1
                                           -> model_assessment_verification.v1.json
extensions.semantic_feedback_recomputation_v1
                                           -> semantic_feedback_recomputation.v1.json
```

Old consumers may ignore `extensions`. V2 consumers must validate their
artifact IDs, input bindings, file SHA-256, and byte lengths exactly as they do
for V1 records.

`observability_report.v1` records which camera, scale, boundary, depth,
multi-view, plane, and room-depth observations are actually available.
`spatial_pipeline_route.v1` evaluates P0-P4 and selects the highest eligible
pipeline in this order:

```text
P4 multi-view plus metric scale
P3 multi-view with relative scale
P2 single-view path plus metric anchor
P1 single-view path plus reliable intrinsics
P0 single-view weak-prior fallback
```

See [pipeline_routing_v1.md](pipeline_routing_v1.md) for the exact policy.

`solve` requires exact assessment bindings to the inspection manifest,
inspection artifact, image hashes, and referenced evidence artifacts. It
preserves the inspection bundle and atomically publishes a derived bundle.
Rejected weak anchors invalidate dependent legacy calibration. Proposed
anchors remain `vlm_prior`; unmatched line hints and unknown camera IDs remain
rejected suggestions. Verified line hints are bounded search windows. They
change geometry only after local RGB-edge and semantic-contact fitting passes,
after which `solve` recomputes junctions, VP, selected-camera planes, topology,
layout, cross-sections, and layout-linked seeds. G15 and
`semantic_feedback_recomputation.v1` retain the before/after IDs and decisions.

Each JSON record includes:

- `schema_version`
- content-addressed `artifact_id`
- `request_id`
- ordered image IDs and SHA-256 bindings
- `status`
- `confidence`
- producer version, commit, source digest, and model metadata
- `warnings`
- `failure_reasons`

The root manifest contains relative paths, file SHA-256, and byte lengths.
Absolute input/model paths are not published. The manifest is written last
after internal validation, then the staging directory is atomically renamed.

## Coordinate Systems

Image coordinates use top-left origin, +x right, +y down, pixels.

The acquisition frame uses:

```text
+X right
+Y longitudinal forward
+Z gravity up
```

The acquisition frame is not Rhino world coordinates. Relative reconstruction
uses `unit=relative`. Only L1/L2 scale can upgrade geometry to meters.

## Scale Levels

```text
L1 user measurement or fiducial
L2 calibrated multi-view geometry with known baseline
L3 verified known building element
L4 EXIF plus camera-height prior
L5 detected-object or monocular-model prior
```

L3-L5 values may produce metric hypotheses, but never `DimensionedModel`.
Unknown values stay `null`. Defaults are tagged `source=bounded_default`.

## Compatibility

The old `extract_spatial_constraints_auto.py` and
`spatial_constraints.json` remain available under `legacy/`. They do not decide
the v1 bundle status. The adapter preserves their evidence and explicitly maps
relative depth, weak scale anchors, warnings, and diagnostic slices.
