# Spatial Acquisition V1/V2 Validation

## Validation Target

- Branch: `feat/spatial-acquisition-multiview-oblique-v1`
- Preserved baseline commit: `dddbe18`
- Real input SHA-256:
  `fce61f0a6f2a27af8f38f66b4004fc9ea9c995a3ed5c0b277773ac4c8e06b3b0`
- Source tree digest used by the final run:
  `0d41e6ddd743e6e1bd92a62f5724ef92c2b24830e22b8f9642d0d61e2affe10`
- Full validated bundle during this run: `/tmp/airport_single_view_v1`

The full generated bundle is not committed. Its immutable identities and
results are recorded below; model outputs can be reproduced from the request,
source digest, and model lock.

## Commands

```bash
python3 scripts/validate_skill.py
python3 -m unittest discover scripts -p 'test_*.py'
python3 scripts/spatial_acquire.py analyze \
  --request validation_runs/airport_single_view_request.json \
  --output-dir /tmp/airport_single_view_v1
python3 scripts/validate_acquisition_bundle.py \
  --bundle /tmp/airport_single_view_v1
```

## Automated Verification

```text
Skill validation: OK
Unit tests: Ran 108 tests ... OK
Bundle validation: success=true
Bundle status: partial
Record count: 11
File count: 58 total, 46 non-record files in the manifest
Bundle bytes: 44,253,370
Absolute path scan across published JSON/log files: 0 matches
Content-addressed cache replay: same manifest identity
Original worktree vs `dddbe18` content comparison: identical
```

Artifact identities:

```text
manifest_id:
sha256:3222ab1f143285eed2e70682a26b7eb62bd67deebf5e9dc3cdac140d923300ed

manifest file SHA-256:
f282b0686828f371276786f2282a83b1f969ed12ca945289dd3aae16d5d61842

quality_report.json:
a196cdcf694032464c09f38551b389364ac2ebc9cfc44fb4501bf2a0ae882985

plane_evidence.json:
4e7093ed0aa50147c6769fb74202cd3a6d27dfde3f2a532545d2d5d1c11b9990

reconstruction_seeds.json:
1eeec68f297f121962164871d135b189bc7dcd4d3856f988866a481bbde24ce0
```

The same request was replayed into
`/tmp/airport_single_view_v1_replay`. The cache was revalidated and the
manifest ID remained exactly:

```text
sha256:3222ab1f143285eed2e70682a26b7eb62bd67deebf5e9dc3cdac140d923300ed
```

## Real Single-Image Result

| Capability | Status | Evidence |
| --- | --- | --- |
| Input integrity | `passed` | Image and all 46 artifact references rehashed |
| Camera | `partial` | Horizontal FOV remains assumed at 65 degrees |
| Semantic surfaces | `partial` | Floor/wall/ceiling observed; glass and main beam unavailable |
| Relative depth | `passed` | Finite full-resolution Depth Anything output |
| Metric depth | `partial` | Weak object-prior alignment; raw depth stays relative |
| Structural lines | `passed` | Semantic-constrained lines plus RGB candidates |
| Vanishing frame | `partial` | Useful direction evidence; complete Manhattan frame unavailable |
| Planes | `partial` | Four relative single-view planes |
| Topology | `partial` | Local graph is not forced closed |
| Metric dimensions | `partial` | L5 hypothesis only; not eligible for dimensions |
| Reconstruction seeds | `partial` | Two unique bounded hypotheses |
| Multi-view geometry | `unavailable` | Correct for a one-image request |

World-plane result:

```json
{
  "unit": "relative",
  "width": null,
  "height": 0.585653,
  "visible_depth": 1.541758
}
```

The missing width is deliberate: this image does not independently establish
two trustworthy lateral planes. The implementation no longer mirrors or
extends a blue image-space rectangle to fabricate a complete room width.

Legacy evidence remains available but is demoted:

```text
semantic_depth_vp eligible_for_dimensions = false
semantic_depth_vp used_for_dimensions = false
visible_depth = null
visible_depth confidence = 0.0
manual_review_needed = true
```

The old L5 person-scale estimate reported a zero-slope depth calibration and
an out-of-policy width. The v1 output preserves it only as a weak metric
hypothesis, records the interval and warning, keeps `EstimateOnly`, and reduces
seed confidence to `0.15`.

## Multi-view Capability Validation

No same-space multi-view photo set is currently available. Multi-view tests use
analytic projections only and therefore validate implementation mechanics, not
real-scene accuracy:

- mutual SIFT/ORB match filtering;
- Essential/Fundamental/Homography diagnostics;
- duplicate and low-parallax rejection;
- relative pose and cheirality;
- triangulation;
- third-view PnP;
- robust bundle adjustment;
- view-group separation;
- sparse-SfM to monocular-depth scale/shift alignment;
- cross-view plane grouping.

These tests must not be cited as a real multi-view accuracy result.

## Remaining Validation

A future real multi-view benchmark needs:

- 3-5 overlapping views of each same space with lateral camera motion;
- at least one measured dimension or calibrated baseline;
- independent camera, plane, and topology reference;
- Rhino initial objective and fixed-budget convergence A/B.

## V2 Minimum Delivery

The V2 plan was reviewed against the implementation before execution. Three
scope corrections were applied:

- V2 is published through optional root-manifest extensions; the fixed eleven
  V1 records remain unchanged.
- Camera-plane scoring is iterative: generate bounded camera hypotheses, fit
  planes under each camera, then score the joint explanation.
- Missing lounge/D12 source bytes, non-rectangular ground truth, real
  multi-view data, and Rhino A/B are not treated as completed validation.

Latest real airport run:

```text
bundle: /tmp/airport_single_view_v2
manifest_id:
sha256:047966327258161a048300c2fe54cf3ecc439df7c3dba3085ab5935e22b7927e

source_tree_digest:
e1cd57e0009b1ddef6090b35864fd1f0a977dd4bac78b368dafbda797fa007ec

V1 records: 11
V2 extensions: 2
files: 65
bytes: 46,664,863
status: partial
unit tests: 128 passed
```

V2 extension hashes:

```text
spatial_layout_hypotheses.v2.json:
74de0e5d4ad50f3693bfc7149a6674e62136036777434a3c58fa6c4ec9c57629

cross_section_evidence.v2.json:
cb7d25acf903587b38ae644c9dcb8c21a167a9b33e2f59f63e4260c99c4d6a83
```

The real single-view V2 result contains:

- five bounded FOV hypotheses: 45, 55, 65, 75, and 85 degrees;
- Top-3 joint hypotheses using 45, 65, and 75 degrees;
- four selected planes and five arrangement edges per hypothesis;
- three-vertex, two-edge open floor outlines;
- two explicit open boundaries per hypothesis;
- three local cross-sections per hypothesis;
- all local widths unavailable because only one independent side boundary is
  supported;
- no forced closure and no `DimensionedModel`;
- three projection overlays.
- 12 plane nodes and 15 intersection edges across all three candidates;
- no local width estimate in any of the nine cross-sections.

The first raw V2 attempt produced 54 planes and 459 pairwise intersections.
That result was rejected as over-segmented. Plane sign normalization,
same-role deduplication, role-specific limits, horizontal-surface checks, and
semantic-pair intersection gates reduced the accepted output to 12 plane nodes
and 15 intersections across all three camera hypotheses.

## P0-P4 Router Validation

Commands:

```bash
python3 scripts/validate_skill.py
python3 -m unittest discover scripts -p 'test_*.py'
python3 scripts/spatial_acquire.py analyze \
  --request validation_runs/airport_single_view_request.json \
  --output-dir /tmp/space-acquisition-router-final-a-...
python3 scripts/validate_acquisition_bundle.py \
  --bundle /tmp/space-acquisition-router-final-a-...
```

Results:

```text
skill validation: OK
unit tests: 141 passed
bundle verification: passed
bundle status: partial
records: 11
extensions: 4
published JSON/log absolute path matches: 0
```

The real single-image route is:

```text
selected_pipeline: P0
metric_scale_usable: false
legacy calibration: failed, degenerate_depth_calibration_slope
model_class: EstimateOnly
metric hypotheses: 0
seed cameras: 45deg, 65deg, 75deg ranked V2 hypotheses
```

The former `34.40m` weak width is no longer clipped to the Rhino `30m` limit
and emitted as evidence. P0 emits bounded default scale hypotheses instead.

Two independent output directories produced the same manifest identity:

```text
sha256:35365661d33aa4de97ec03842a501b349deed23bf1b0275b0e79befb2683f819
```

The second run used the content-addressed partial-result cache and did not
rerun the neural extractors.

## Second Real Single-Image Case

The repository-adjacent `3024x4032` user attachment was registered as
`validation_runs/user_attachment_single_view_request.json` and run twice.

```text
manifest ID:
sha256:b546abad337f3fcf3d31c85e6a8388049cfd3103dfe40931f1acfeecf801854c

route: P0
bundle: partial
model class: EstimateOnly
relative width: unavailable
relative height: 0.930256
relative visible depth: 0.473295
```

Its weak object-prior metric hypotheses are:

```text
width: 6.085769m, 4.990330m, 7.181207m
height: 4.127067m
depth: bounded defaults, not observed full-room depth
```

These numbers are testable hypotheses, not validated dimensions. The fixture
has no ground-truth measurement, reliable intrinsics, second view, or visible
full-depth endpoint. Independent bundle verification and repeated manifest
identity passed.

## Multimodal Inspect/Solve Validation

The final source tree added the two-stage flow:

```text
spatial-acquire inspect
-> model_spatial_assessment.v1
-> spatial-acquire solve
```

Automated verification:

```text
skill validation: passed
unit tests: 146 passed, 0 skipped
git diff --check: passed
assessment binding mismatch: rejected
unmatched model line: rejected
model rejection of user measurement: blocked
weak-anchor rejection: legacy calibration invalidated
```

The real airport image was inspected with source tree digest:

```text
72aa94a8a8894e4888476910e3641433bd7336aa4ad12e723a1c885b54268906
```

Final identities:

```text
inspection manifest:
sha256:3a200ebd8988808579dcd281b9ad15e112c22e1e6621cd3084b51ebd1236d125

model assessment:
sha256:98c957ab71b0d57bd37f78903d5db206bdc163236eb065412d57d9f688fb3e3b

assessment verification:
sha256:9060b2dbbc40f8d6f1536d34df985cc9f03a359ccd819b64d4cd43f54d73c1b0

solved manifest and independent replay:
sha256:20a0eda004ad93ecf80b2eeb59494c4bda6e8cd4ce13a5b92b8414cff9368d4b
```

The assessment rejected both 30-pixel person anchors because age, height, and
pose were not resolvable. It proposed the moving-walkway handrail only as an
L5 `vlm_prior`, verified four algorithm-bound structural-line hints, verified
three semantic surface roles, and retained the existing 65-degree assumed-FOV
camera candidate. The solved result correctly remained:

```text
pipeline: P0
scale level: unavailable
model class: EstimateOnly
seed count: 3
G14 model assessment binding: partial
```

The full machine-readable record is
`validation_runs/model_assessment_two_stage/VALIDATION_SUMMARY.json`.

## Semantic Feedback 1.3.0 Agent Test

The Skill did not call a model API. The current Agent inspected the real
airport image, semantic masks, depth visualization, line overlay, camera
candidates, and preliminary geometry, then wrote:

```text
validation_runs/semantic_feedback_agent_assessment_v1_3_0.json
```

Final identities:

```text
1.2.0 baseline archive:
63457a989b35c8b941e0f74127c6de22fec368d15a7cc45b3aa12e9ef1cbf34f

inspection manifest:
sha256:20b6ff5844dc861723ac7091cf2e67f7ce017f4067513ee2fa94ea104bb0859d

current-Agent assessment:
sha256:4e63c14dd9cea9ab4e81c4504f8ff1d1a6d6ed9a580c925b2510e0e17f3f37b9

semantic-feedback report:
sha256:10ed17c8e958ee4cbb56f04e88e5ad2a061529631d6f5845783aeb338c9438f3

solved manifest and independent replay:
sha256:4423cac97eee27cbbbe9358fa547be0eed9751eb0b33eced1fdd243962590f1c
```

Observed deterministic changes:

```text
line refinements: 4 passed, 0 rejected
line RANSAC inliers: 131, 407, 562, 580
line p95 residuals: 1.891020, 1.910634, 1.877604, 1.890313 px
VP inlier lines: 5 -> 7
VP point: (574.746014, 596.139956) -> (575.369693, 594.075149)
relative height: 0.585653 -> 0.585653
relative visible depth: 1.541758 -> 1.440738
relative width: unavailable -> unavailable
layout hypotheses: 3 -> 1 selected-camera hypothesis
65-degree projection score: 0.566036 -> 0.577899
seeds: 3 -> 3, all linked to the recomputed layout and selected camera
G15 semantic feedback: passed
```

Scale remained conservative:

```text
route: P0
model class: EstimateOnly
applied anchors: 0
proposed L5 anchors: 1
full room depth: unavailable
```

Final verification:

```text
unit tests: 152 passed, 0 skipped
skill validation: passed
inspection and two solved bundles: independently validated
replay manifest identity: exact match
published JSON/log absolute-path matches: 0
git diff --check: passed
```

Machine-readable details are in
`validation_runs/semantic_feedback_agent_test_1_3_0/VALIDATION_SUMMARY.json`.
