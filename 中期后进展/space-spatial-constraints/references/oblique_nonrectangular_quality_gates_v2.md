# Oblique and Non-Rectangular Quality Gates V2

V2 extends, rather than replaces, the V1 G0-G9 gates. All thresholds remain
provisional until real oblique and multi-view ground truth is available.

## G10 Camera-Plane Joint Consistency

- Keep 1-8 bounded camera hypotheses when calibration is incomplete.
- Fit piecewise planes separately under each camera hypothesis.
- Score VP consistency, vertical direction, floor/ceiling normals, structural
  support, depth residual, and camera prior independently.
- Assumed-FOV candidates are always `partial`.
- A single VP never produces a complete Manhattan frame.
- A winning score is only a ranking signal; it cannot promote a failed gate.

## G11 Plane Arrangement

- Every plane declares role, unit, camera hypothesis, support images, source
  evidence, uncertainty, and observation status.
- Single-view relative-depth planes remain `partial`.
- Same-role planes within 12 degrees and a 25% aligned-offset interval are
  deduplicated before arrangement.
- Horizontal floor/ceiling candidates require a gravity-axis consistency
  score of at least `abs(normal.z) >= 0.75`.
- Plane-normal sign is normalized before offset comparison.
- Every intersection binds exactly two plane IDs.
- Floor-floor, ceiling-ceiling, and floor-ceiling pairs cannot create topology
  edges merely because noisy estimates are non-parallel.

## G12 Polygon and Closure

- A floor polygon is generated from floor/lateral plane intersections.
- Single-view or assumed-camera layouts remain open.
- Missing boundaries are explicit `open_boundary` records.
- `closed=true` requires cross-view support for every participating plane and
  cannot contain a `bounded_default` vertex or edge.
- Width stays unavailable when fewer than two independent side planes intersect
  a cross-section.
- A non-orthogonal classification under assumed FOV is downgraded to
  `open_partial`; camera uncertainty cannot be mistaken for building geometry.

## G13 Layout Seed

- At most three layout hypotheses are published.
- Every hypothesis binds a camera, plane subset, intersection subset, floor
  polygon, cross-sections, and a stable geometry signature.
- Signatures must be unique.
- Rank 2/3 explicitly state how they differ from rank 1.
- `observed_ratio + inferred_ratio + default_ratio = 1`.
- Projection scoring is only a cheap rejection/ranking stage.
- V2 hypotheses remain independent of the legacy scalar Rhino seed.

## Current MVP Boundary

Implemented:

- bounded multi-FOV candidates;
- camera-specific piecewise planes;
- plane deduplication and arrangement;
- open arbitrary-vertex floor outlines;
- local cross-sections;
- Top-3 camera/plane/topology hypotheses;
- low-cost projection overlays;
- optional manifest extensions preserving the V1 record set.

Deferred until source data exists:

- real lounge and D12 image validation;
- calibrated L-shaped and trapezoidal scenes;
- real 3-5 view accuracy;
- uncertainty from repeated neural inference;
- Rhino adapter and objective A/B.
