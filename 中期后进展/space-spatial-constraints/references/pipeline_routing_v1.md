# Spatial Acquisition Pipeline Routing v1

The acquisition engine selects one of five pipelines from measured
observability. Pipeline selection is deterministic; an LLM or VLM may propose
scene roles and bounded hypotheses but cannot override eligibility gates.

| Pipeline | Minimum usable evidence | Metric claim |
| --- | --- | --- |
| P0 | One image and any usable spatial evidence | Never |
| P1 | P0 plus reliable calibration, EXIF intrinsics, or orthogonal VP fit | Never without scale |
| P2 | Single-view path plus usable L1/L2 scale evidence | Only when all required dimensions are independently supported |
| P3 | At least one accepted multi-view group with sufficient parallax | Relative unless scale is added |
| P4 | P3 plus usable L1/L2 metric scale | Allowed only after complete metric seed gates |

Routing priority is `P4 -> P3 -> P2 -> P1 -> P0`. A more capable pipeline is
selected only when every required observation is available.

Each successful bundle publishes:

```text
observability_report.v1.json
pipeline_route.v1.json
```

The observability report records camera-source quality, structural-boundary
coverage, relative-depth availability, scale degeneracy, accepted multi-view
pairs, registered views, plane roles, available relative dimensions, and
missing observations.

The route records all five eligibility decisions, the selected pipeline,
ranked camera hypothesis IDs, seed policy, search-radius recommendation, and
the smallest useful additional inputs. Typical requests are:

```text
one_user_measurement_or_fiducial
one_additional_laterally_translated_view
view_showing_room_depth_endpoint
```

## Seed Safety

- A vertical image measurement uses `fy`, not `fx`.
- A near-zero affine depth-calibration slope is rejected.
- `visible_depth` is not promoted to full Rhino room depth.
- Metric dimensions outside Rhino policy are rejected, not clipped into a
  plausible-looking result.
- Weak or missing scale produces `EstimateOnly`.
- Relative geometry may shape a seed, but its meter scale remains explicitly
  based on a bounded default.
- Ranked V2 camera hypotheses are forwarded to seed generation.

## LLM/VLM Boundary

An LLM or VLM may:

- identify likely scene type and surface roles;
- propose ambiguous boundary or scale-anchor candidates;
- rank bounded alternatives;
- request the missing observation with the highest expected value.

It may not:

- invent EXIF, calibration, measurements, or hidden boundaries;
- label a statistical object prior as measured scale;
- upgrade relative depth to meters;
- override a failed integrity, camera, geometry, or scale gate.

All model-supplied priors must use `source=vlm_prior` and remain inferred until
validated by deterministic image geometry or user-provided evidence.

## Inspect And Solve

The multimodal path is explicitly two-stage:

```text
spatial-acquire inspect
-> model_spatial_inspection.v1
-> model_spatial_assessment.v1
-> spatial-acquire solve
-> model_assessment_verification.v1
-> recomputed observability, route, seeds, and quality
```

`model_spatial_assessment.v1` is bound to the inspection manifest ID,
inspection artifact ID, image SHA set, and algorithm evidence artifact IDs.
`solve` rejects stale or cross-image assessments.

Before final routing, `solve` publishes
`semantic_feedback_recomputation.v1`. Verified structural hints are locally
refit against RGB edges and semantic contact bands, the selected existing
camera candidate drives plane/layout recomputation, and surface feedback only
constrains supported classes. The resulting observability report and route use
the recomputed artifacts; model recommendations still cannot bypass P0-P4
eligibility or upgrade scale.

Deterministic verification applies these rules:

- Existing detector anchors may be accepted, rejected, or marked uncertain.
- Rejecting or changing a weak anchor invalidates legacy calibration that
  depended on that fixed object-size prior.
- A newly proposed anchor remains an L5 `vlm_prior` candidate and is not a
  metric measurement.
- A structural-line hint must match an existing algorithmic line within the
  normalized endpoint tolerance.
- A camera recommendation may rank only an existing camera hypothesis.
- A recommended P0-P4 route is advisory; deterministic eligibility and route
  priority remain authoritative.

Use `scripts/create_model_assessment_example.py` after `inspect` to create a
bundle-bound scaffold. The checked-in example at
`references/examples/model_spatial_assessment.v1.example.json` shows the
complete output shape but intentionally contains illustrative binding IDs.
