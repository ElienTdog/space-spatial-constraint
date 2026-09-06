# Blocked Validation

## Real Multi-view Accuracy

Status: blocked by missing validation data, not by implementation failure.

The current workspace has no same-space set of 3-5 overlapping photographs
with independent dimensions or camera baseline. Therefore this version can
verify multi-view contracts, degeneracy handling, pose recovery, PnP,
triangulation, bundle adjustment, depth alignment, and plane grouping with
analytic fixtures, but cannot claim real-scene multi-view accuracy.

Required evidence to clear:

- 3-5 overlapping views with lateral camera motion;
- at least one measured length or calibrated baseline;
- independent reference for camera/plane consistency;
- Rhino initial-objective and convergence comparison.

The production output exposes this limitation as:

```text
validation_scope =
capability_implemented_real_multiview_accuracy_unvalidated
```

## Final Git Commit

Status: resolved.

The ordinary sandboxed terminal could not write the parent repository object
database used by this Git worktree. The host shell channel was used after
scoping and validating the staged files. The branch HEAD now contains the
complete verified 1.3.0 implementation on
`feat/spatial-acquisition-multiview-oblique-v1`.

## User-Supplied Oblique Test Images

Status: test cases registered; real execution pending source-byte binding.

Two images are present in chat previews, but the client did not expose their
original bytes as filesystem attachments. The test directory records scene
IDs, visual risks, expected behavior, and explicit unavailable source fields.
No image hash, resolution, or model result is claimed until the exact bytes
are available.

## V2 Full-Plan Validation

Status: minimum deliverable implemented; default-path promotion remains
blocked.

The following full-plan items cannot be honestly completed with current data:

- lounge and D12 execution because their source bytes are unavailable;
- measured L-shaped and trapezoidal validation scenes;
- real 3-5 image same-space evaluation;
- calibrated camera/plane covariance thresholds;
- Rhino V1/V2 objective and iteration A/B.

The following algorithmic stages are deferred rather than represented as
completed:

- three-pass neural depth uncertainty inference;
- full multi-scale/flip semantic ensemble;
- Rhino adapter changes.

V2 remains an optional manifest extension and does not replace the V1 default
path until those gates are cleared.

## P1-P4 Real Accuracy

Status: routing is implemented; real accuracy remains data-blocked.

The current real fixture correctly routes to P0 because it has one image,
assumed FOV, no trustworthy absolute scale, no relative width, and no observed
full-room depth endpoint. P1-P4 have deterministic and analytic tests, but
cannot be promoted as real-scene validated without:

- P1: an image with trustworthy EXIF or a camera calibration profile;
- P2: a single view with image-bound user measurement or fiducial;
- P3: two to five overlapping laterally translated views;
- P4: the P3 set plus a measured length or calibrated baseline.

The two-stage multimodal path is now implemented through
`model_spatial_inspection.v1`, `model_spatial_assessment.v1`, and
`model_assessment_verification.v1`. It intentionally does not add a separate
pixel-level VLM. The foundation model assesses the original image together
with deterministic evidence, while `solve` verifies bindings and preserves
geometry and scale hard gates.

Current remaining limitation: model-proposed object anchors are retained as
bounded L5 candidates only. Re-estimating depth calibration from a newly
proposed anchor requires an independently validated physical dimension or user
measurement; the system does not promote a population prior to metric truth.

## Semantic Feedback Accuracy Scope

Status: implemented and tested on one real P0 image; broader accuracy remains
data-blocked.

The 1.3.0 test proves that current-Agent feedback can deterministically change
line, VP, plane, topology, layout, cross-section, and seed artifacts while
preserving hard gates and replay identity. It does not establish:

- whether the refined single-view geometry is metrically accurate;
- whether the assumed 65-degree FOV is the true camera;
- whether the changed relative visible depth is closer to ground truth;
- P1-P4 real-scene semantic-feedback accuracy;
- downstream Rhino objective improvement.

Clearing these claims requires calibrated or measured scenes and the
same-space multi-view data already listed above.

The 1.2.0 state is recoverable from the SHA-256-locked baseline archive.
The 1.3.0 implementation is committed; only a separate 1.2.0 tag was not
created because the baseline is represented by the locked archive and manifest.
