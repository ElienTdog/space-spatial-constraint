# Spatial Acquisition Quality Gates v1

All numerical thresholds are provisional until a separated real multi-view
validation set exists. Increasing the `passed` rate is not an optimization goal.

## Status

| Status | Meaning | Downstream use |
| --- | --- | --- |
| `passed` | All hard gates for that capability passed | Strong or soft prior according to scale |
| `partial` | Artifact is valid but incomplete or uncertain | Soft prior only |
| `unavailable` | Missing, invalid, unbound, or uninterpretable | Do not initialize from it |

No confidence score may override a hard gate.

## Gates

### G0 Process and Contract

- Strict `spatial_acquisition_request.v1`.
- One completed manifest per output directory.
- `partial` and `unavailable` business results still exit `0` when the bundle is valid.
- Cancellation or runtime failure removes staging and does not publish a manifest.

### G1 Input and Artifact Integrity

- Request image SHA-256 matches the bytes.
- Image decodes with positive dimensions and matching media type.
- All manifest paths are relative and cannot contain `..`.
- Symlinks inside the bundle are forbidden.
- Every file hash and byte length verifies.
- Stable semantic content produces a stable artifact ID.

Failure forces bundle `unavailable` and `do_not_model`.

### G2 Camera

- EXIF orientation is recorded and normalization creates a derived image.
- Intrinsics source is explicit.
- Assumed FOV is always `partial`.
- Unknown distortion is explicit; it is not silently called calibrated.
- A single VP cannot create a passed Manhattan frame or complete rotation.

### G3 Semantic Surfaces

- Floor, wall/glass, and ceiling observations are reported independently.
- Glass zero pixels means unavailable evidence, not confirmed absence.
- Exclusion masks keep people, seats, signs, and temporary objects out of
  structural objectives.
- Left/right wall assignment is deferred to geometry.

### G4 Depth

- Raw monocular output remains `depth_kind=relative`.
- Weak object-prior affine alignment does not change depth kind to metric.
- Shape, finite values, dynamic range, scale/shift residuals, and uncertainty
  availability are explicit.

### G5 Lines and Junctions

- Lines bind image dimensions and in-range endpoints.
- RGB LSD/DeepLSD lines need semantic, depth, direction-cluster, or plane support.
- Occlusion-inferred lines preserve observed and inferred segments.
- Junctions bind incident line IDs.

### G6 Vanishing Frame and Multi-view Camera

Initial pair thresholds:

```text
minimum geometric inliers = 40
minimum inlier ratio = 0.30
RANSAC threshold = max(1.5 px, diagonal * 0.0015)
minimum cheirality ratio = 0.70
minimum median parallax = 1.0 degree
VP mean residual <= image diagonal * 0.01
```

Homography-dominant low-parallax pairs are overlap/rotation evidence only, not
3D reconstruction.

### G7 Planes and Topology

- Plane normals and offsets declare the acquisition coordinate frame and unit.
- Relative depth produces relative offsets.
- Single-view planes remain `partial`.
- Missing sides remain unavailable; the graph is not forced closed.
- Relations preserve evidence IDs and residuals.

### G8 Scale and Dimensions

- `DimensionedModel` requires L1 or verified L2.
- L3-L5 remain `EstimateOnly`.
- Width requires two supported lateral planes.
- Height requires supported floor and ceiling planes.
- Visible depth is only the visible range; non-positive values become `null`.
- `best_available` and display-only slices cannot drive strong dimensions.

### G9 Reconstruction Seeds

- At most three unique parameter digests.
- Rank begins at one.
- Every parameter has value, unit, bounds, confidence, and source.
- Seeds remain within Rhino hard bounds.
- A seed cannot have a stronger status than its critical evidence.

Search guidance:

```text
passed dimension prior  -> about +/-10%
partial dimension prior -> about +/-30% or Top-K
unavailable             -> do not lock the parameter
```

### G14 Model Assessment Binding

- Assessment manifest ID, inspection artifact ID, request ID, image SHA set,
  and cited evidence artifact IDs must match the inspection bundle.
- A model cannot reject or replace a user measurement.
- A proposed object anchor is `vlm_prior` and cannot become L1/L2.
- Rejecting, reclassifying, or changing the size prior of a weak anchor
  invalidates metric dimensions calibrated from the old anchor set.
- A structural-line hint must match an algorithmic line; an unmatched hint
  remains rejected.
- A model may rank existing camera hypotheses but cannot create intrinsics or
  replace reliable calibration with an assumed-FOV candidate.
- A model route recommendation is advisory and cannot bypass P0-P4
  eligibility.

### G15 Semantic Feedback Recomputation

- Model line segments define local search windows only.
- A refined line requires RGB-edge support, semantic-contact support, bounded
  angular change, minimum span, and deterministic RANSAC inliers.
- Junctions and vanishing points are rebuilt from accepted lines.
- Surface ROIs may constrain only an already supported semantic class.
- Camera feedback may select only an existing hypothesis; reliable calibration
  cannot be downgraded to assumed FOV.
- Planes, topology, relative dimensions, V2 layout, cross-sections, and seeds
  are rebuilt under the selected camera when runtime evidence is available.
- The report records source/output artifact IDs and every accepted or rejected
  line refinement. Semantic feedback never upgrades metric scale.

## Required Negative Tests

- Wrong input/image/artifact hash or byte length.
- Absolute path, path traversal, or symlink.
- Relative depth labeled as meter.
- Assumed FOV labeled passed/calibrated.
- RGB texture line accepted without structural support.
- Out-of-range line endpoint.
- Single VP labeled full Manhattan frame.
- Duplicate or pure-rotation images labeled valid 3D.
- Weak scale labeled `DimensionedModel`.
- `partial` evidence promoted to a passed seed.
- Duplicate or out-of-policy seed.
- Manifest published after a staging failure.
- Assessment bound to another inspection manifest or image hash.
- Unmatched model line promoted to geometry.
- Model rejection of a user measurement accepted.
- Model-proposed object prior promoted to metric scale.
- Model line hint accepted without semantic-contact support.
- Proposed anchor interval conflicting with its object-class policy.
