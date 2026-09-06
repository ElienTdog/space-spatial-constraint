# Multi-view Capture Guide

The CLI accepts arbitrary one-to-five-image input. These guidelines improve the
chance that images form a useful 3D view group; failure to follow them must
cause an explicit downgrade, not rejection of all per-view evidence.

## Recommended Capture

- Use three to five views of the same space.
- Keep roughly 50-70% visual overlap between adjacent views.
- Move laterally or forward between views; do not only rotate in place.
- Include floor-wall and ceiling-wall contacts where possible.
- Include texture distributed across floor, walls, and distant structure.
- Keep exposure and zoom stable.
- Preserve original EXIF.
- Photograph the missing side when one wall is absent from the first view.

## Scale

For reliable meters, include one of:

- a measured segment linked to two image points;
- a fiducial marker;
- a known building element with verified dimensions;
- a calibrated camera baseline.

People, seats, and signs are weak priors. They can initialize hypotheses but
cannot turn the result into a surveyed `DimensionedModel`.

## Automatic Feedback

The quality report may recommend:

- `insufficient_overlap`: take an intermediate view.
- `low_parallax`: move sideways instead of rotating in place.
- `one_lateral_plane_unobserved`: photograph the missing wall and its contacts.
- `absolute_scale_unavailable`: add a real measurement or marker.
- `camera_intrinsics_weak`: preserve EXIF or provide a calibration profile.

## Current Validation Boundary

The implementation includes mathematical and degradation tests for multi-view
geometry. Real multi-view accuracy remains unvalidated until a same-space photo
set and at least one independent geometric reference are available.
