# Multi-view and Oblique-view Workflow

## Main Path

```text
1-5 immutable captures
-> orientation normalization and EXIF
-> per-view semantic/depth/line evidence
-> camera hypotheses
-> pairwise SIFT/ORB matching
-> Fundamental/Essential/Homography diagnostics
-> view graph and connected groups
-> relative pose, triangulation, PnP, bundle adjustment
-> per-view relative-depth alignment
-> acquisition-frame planes and topology
-> relative dimensions and weak/strong metric hypotheses
-> Top-K reconstruction seeds
```

## Why the Old Slice Is Not the Main Geometry

The old slice intersects four extended image lines with a horizontal line
through a person. It is useful when the camera is close to the space axis and
all four boundaries are visible. Under an oblique view, an image-horizontal
edge is not a stable 3D section and extrapolated sides can dominate the result.

The v1 path instead:

1. Estimates camera direction and an acquisition coordinate frame.
2. Fits visible floor, ceiling, and lateral planes from semantic masks and
   relative depth.
3. Uses multi-view pose and tracks when available.
4. Intersects a 3D plane normal to the longitudinal axis with observed spatial
   planes.
5. Returns a partial plane graph when the room is not fully observed.

The person bottom-center remains one possible floor support point. It is no
longer required for every result.

## Multi-view Geometry

Input order is not trusted. Every image pair is evaluated independently.

Accepted 3D pairs require:

- enough mutual ratio-test matches;
- robust Fundamental/Essential inliers;
- cheirality;
- useful parallax;
- no duplicate-content or homography-dominant low-parallax degeneracy.

Accepted pairs form a view graph. Each connected component is a view group.
Unconnected views remain separate instead of being forced into one coordinate
system.

An initial pair supplies relative scale. Additional views are registered with
2D-3D PnP and new tracks are triangulated. Bundle adjustment uses a robust
loss, fixes the first camera, and holds one translation norm as the scale
gauge. This still has no meter scale unless a baseline or measurement is known.

## Plane Evidence

Each semantic class is split by connected components. Relative depth is
converted into an explicitly relative range before backprojection. Plane
RANSAC records:

- coordinate frame and unit;
- semantic role;
- support pixels and sample count;
- inlier ratio;
- mean and p95 residual;
- normal and relative offset;
- image support bounds.

The first version publishes observed per-view planes. Cross-view merging is
allowed only when camera pose and track evidence are sufficient. Missing walls
remain missing.

## Fallbacks

- Single image: per-view camera, surfaces, depth, lines, VP, relative planes.
- No overlap: separate view groups and per-view evidence.
- Pure rotation: overlap evidence only; no triangulation.
- One visible wall: local plane graph; width unavailable.
- No strong scale: relative geometry plus bounded weak metric hypotheses.
- Legacy extractor failure: requested v1 records still exist with explicit
  unavailable state.
