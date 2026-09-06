# Method Review: Oblique and Non-Rectangular Spaces

The implementation sequence, v2 artifact design, quality gates, test metrics,
and Rhino migration are specified in
[`references/oblique_nonrectangular_spatial_acquisition_v2_plan.md`](../../references/oblique_nonrectangular_spatial_acquisition_v2_plan.md).

## Conclusion

The current v1 is materially safer than the original front-view slice method:
it can preserve masks, relative depth, structural lines, vanishing evidence,
partial planes, and a non-closed topology. It should produce useful local
evidence for both supplied airport images.

It is not yet a reliable complete-space reconstruction method for:

- a truly non-rectangular floor plan;
- only one visible lateral boundary;
- glass/reflection-dominated facades;
- a single image with unknown intrinsics and incomplete Manhattan directions.

For these cases the correct result is usually `partial`, with a partial plane
graph and unavailable dimensions. A complete rectangular seed would be an
unsupported assumption.

## Expected Behavior on the Two Images

### Lounge

Likely useful:

- floor/ceiling masks;
- a left glazed-or-wall region;
- a longitudinal direction from ceiling/window lines;
- relative near/far ordering.

Likely unreliable:

- person-scale anchors because the people are small;
- floor-plane support because sofas cover most of the near floor;
- right lateral plane and full width;
- full Manhattan frame;
- glass classification.

Expected output: local planes and soft direction evidence. Complete width,
metric height, room depth, and closure should remain unavailable.

### Gate D12 Hall

Likely useful:

- strong longitudinal line cluster;
- floor and ceiling regions;
- a right glazed facade candidate;
- a left partition/wall candidate;
- relative depth and local topology.

Likely unreliable:

- distinguishing curtain-wall mullions from structural room boundaries;
- depth on transparent glass and reflected floor;
- full camera pose if only one VP cluster passes;
- full width because opposite planes may not be parallel or jointly observed;
- treating the red gate volume as the end wall of the whole hall.

Expected output: stronger direction evidence than the lounge case, but still a
partial, piecewise model rather than surveyed room dimensions.

## Current Method Gaps

### 1. Unknown Camera Orientation Pollutes Single-View Plane Normals

When no reliable multi-view pose exists, the current plane path uses a
camera-level prior. With only an assumed 65-degree FOV and one VP, plane
normals are camera-relative approximations, not reliable gravity-aligned world
normals.

Impact:

- floor/ceiling parallelism may be wrong;
- wall components can be fitted with ceiling-like normals;
- relative height can vary materially with camera hypothesis.

### 2. Piecewise Planes Are Reduced to One Width/Height/Depth

The current result computes:

- one height from a parallel floor/ceiling pair;
- one width from a parallel wall pair;
- visible depth from centroid range.

This does not represent an L-shaped, trapezoidal, fan-shaped, or multi-bay
space. Such spaces need a plane arrangement, multiple cross-sections, and
possibly several local widths.

### 3. Single-View Plane Fitting Is Depth-Prior Dominated

Plane fitting backprojects monocular relative depth and runs RANSAC inside
semantic connected components. A low residual proves internal agreement with
that depth field; it does not prove the physical surface is metrically planar.

Glass, reflections, seats, signs, and segmentation leakage can create false
components with deceptively low residuals.

### 4. Glass Evidence Is Weak

The semantic model can report zero glass pixels even for visible glazed
facades. Merging wall and glass avoids total loss, but does not distinguish:

- opaque wall;
- transparent curtain wall;
- reflected floor;
- exterior structure seen through glass.

### 5. Repeated Lines Can Dominate the VP

Window mullions, ceiling seams, lighting strips, and seat rows create strong,
repeated line clusters. A line can be geometrically consistent without being a
room boundary. Current semantic-band filtering reduces this risk but does not
fully model line hierarchy.

### 6. Top-K Seeds Are Not Yet Topology Hypotheses

Current Top-K generation varies width/depth factors around a metric hypothesis
and selects one camera hypothesis. It does not yet generate alternatives such
as:

- open left side vs observed left wall;
- straight hall vs L-shaped branch;
- glass facade vs exterior structure;
- one ceiling plane vs stepped ceiling;
- alternative camera focal/pose plus plane arrangement.

## Recommended Optimization Order

### P0: Geometry-Type and Observability Contract

Add:

```text
geometry_type:
  rectangular_box
  corridor
  open_partial
  piecewise_planar
  non_manhattan
  unavailable

observability:
  observed
  inferred
  bounded_default
  unavailable
```

Every plane, boundary, cross-section, and Rhino component must declare this.
Do not emit `rectangular_box` unless closure is actually supported.

### P0: Camera/Plane Joint Hypotheses

Instead of fitting planes after fixing one assumed-FOV camera:

1. Generate focal and orientation candidates from EXIF, vertical lines, VP
   pairs, and bounded FOV priors.
2. Fit floor/ceiling/wall planes under each camera candidate.
3. Jointly score VP residual, semantic boundary support, depth residual,
   gravity consistency, and plane intersections.
4. Preserve the top camera-plane hypotheses instead of selecting one early.

### P0: Plane Arrangement as the Rhino Seed

Replace the single box dimensions as the primary geometric seed with:

```text
plane_nodes[]
intersection_edges[]
floor_polygon_candidates[]
cross_sections[]
open_boundaries[]
visibility_frustums[]
```

Each floor polygon candidate should support an arbitrary number of edges.
`width` becomes an optional summary, not the core geometry.

### P1: Plane Validation Beyond RANSAC Residual

Require a candidate plane to pass several independent checks:

- semantic mask purity;
- depth-normal consistency;
- edge/contact support;
- minimum 2D area and spatial spread;
- no domination by excluded furniture/person pixels;
- plausible relation to gravity or another plane;
- cross-view reprojection consistency when multiple views exist.

### P1: Glass and Reflection Handling

Add a separate transparent-surface evidence path using:

- window-frame grid regularity;
- semantic wall/window probabilities;
- depth discontinuity and invalidity patterns;
- reflection symmetry cues;
- exterior-content visibility;
- cross-view persistence.

Keep `wall`, `glass_plane`, and `seen_through_glass` as distinct evidence.

### P1: Architectural Line Hierarchy

Classify line candidates into:

- surface contact boundary;
- plane intersection;
- facade/mullion repetition;
- ceiling/light seam;
- furniture edge;
- unknown.

Only surface-contact and plane-intersection lines can directly define topology.
Repeated lines may support a VP but cannot define room closure by themselves.

### P2: Depth Uncertainty

Run depth at multiple scales or with perturbations and publish per-pixel
dispersion. Down-weight transparent, reflective, and high-gradient regions
before plane fitting. Fit planes with uncertainty-weighted residuals.

### P2: Real Top-K Topology Search

Generate Top-K over joint:

```text
camera hypothesis
+ plane subset
+ plane role assignment
+ intersection graph
+ scale hypothesis
```

Use a cheap renderer to compare image-space masks, edges, and depth ordering
before sending candidates to Rhino.

## Required Test Metrics

With no metric ground truth:

- requested artifact completeness;
- deterministic manifest identity;
- accepted/rejected structural-line counts by source;
- number and support of VPs;
- plane count, support area, inlier ratio, and residual;
- open-boundary count;
- closure status;
- percentage of geometry marked observed/inferred/default;
- no false `DimensionedModel`;
- no false complete width.

With future measurements:

- camera rotation/focal error;
- plane normal angular error;
- plane offset and intersection error;
- floor polygon IoU or vertex distance;
- width/height interval coverage;
- Rhino initial objective and convergence budget.
