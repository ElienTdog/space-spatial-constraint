# User Oblique Spaces 2026-09-02

## Purpose

This set evaluates whether spatial acquisition behaves honestly on:

- oblique single-view capture;
- only partially visible room boundaries;
- large glazed facades and repeated mullions;
- furniture and people occluding floor/wall contacts;
- spaces that must not be forced into one rectangular room box.

The two cases were supplied in chat. The chat previews are visible to the
model, but the client did not expose the original image bytes as filesystem
attachments. Therefore this directory registers the cases and expected
behavior without inventing image files or hashes.

When source bytes become available, bind them as:

```text
inputs/lounge_glazed_facade_oblique.<jpg|png>
inputs/gate_d12_glazed_hall_oblique.<jpg|png>
```

Then replace each `source_file_status`, `relative_path`, `sha256`, `width`, and
`height` in `dataset_manifest.json` from verified file metadata before running
the acquisition CLI.

## Cases

### lounge_glazed_facade_oblique

Airport lounge with a full-height glazed facade on the left, a partially
visible right boundary, repeated ceiling strips, sofas occupying most of the
floor, and small people in the middle/far range.

This is primarily a partial-observation and occlusion test. The image should
not be treated as evidence for a closed rectangular room or a metric width.

### gate_d12_glazed_hall_oblique

Airport gate hall photographed strongly oblique to the facade. It includes a
large curtain wall, repeated steel/window framing, glossy floor reflections,
rows of seats, a sloped left image boundary, and a red gate volume.

This is primarily an oblique-camera, reflection, repeated-line, and
piecewise-plane test. Window mullions and lighting strips must not be promoted
to room boundaries solely because they form strong line clusters.

## Evaluation Boundary

Without independent dimensions, EXIF, or a calibrated baseline, these cases
can validate:

- artifact integrity and deterministic replay;
- semantic, depth, line, VP, and partial-plane evidence;
- explicit degradation and failure reasons;
- no forced closed room;
- no false metric claim.

They cannot validate absolute width, height, depth, or real multi-view
accuracy.

## Run Layout

Each bound image should produce:

```text
runs/<case_id>/
├── spatial_acquisition_manifest.json
├── quality_report.json
├── plane_evidence.json
├── reconstruction_seeds.json
└── ...
```

The full acceptance rules are in `expected_behavior.json`.
