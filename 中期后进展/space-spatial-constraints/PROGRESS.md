# Rhino Modeling Skill MVP Progress

## 2026-08-14

- Goal: convert one real project image plus its real constraints artifact into an editable Rhino skeleton spec, script, and evidence report.
- Priority order: real evidence, preserve existing artifacts, runnable MVP, concise docs, broader feature completeness.
- Baseline verified before edits:
  - `git status --short` showed existing dirty files in `scripts/semantic_depth_vp_fitter.py` and `scripts/test_semantic_depth_vp_fitter.py`; these are outside this task.
  - `python3 scripts/validate_skill.py` -> `OK: space-spatial-constraints`.
  - `python3 -m unittest discover scripts -p 'test_*.py'` -> `Ran 45 tests ... OK`.
  - Real image `test_cases/web_airport_20260705/input.png` -> `(1024, 859)`.
  - Real constraints -> `success=True`, `space_type=airport_concourse`, `references_used=2`, `method=structure_frame_anchor_aligned`.
- Maximum risk: `visible_depth=0.0`, so the MVP must not invent a surveyed floor depth. The Rhino script should mark the model as an editable draft skeleton.

## 2026-08-14 end-to-end continuation

- User clarified the next target: verify and connect the full one-photo MVP, not just convert a pre-existing constraints artifact.
- Real command reran `scripts/extract_spatial_constraints_auto.py` on `test_cases/web_airport_20260705/input.png` into `test_cases/rhino_skill_e2e/auto_run`.
- Extract stage completed with `success=true`, `references_used=4`, generated depth, YOLO, semantic layout, semantic-depth VP, and `results/spatial_constraints.json`.
- The new constraints were converted into `test_cases/rhino_skill_e2e/rhino_mvp`.
- Important limitation remains: semantic-depth VP was not eligible for dimensions and `visible_depth=0.0`, so Rhino output is still an editable evidence skeleton, not surveyed truth.

## 2026-08-14 vertical slice accuracy check

- User clarified that the priority is improving the vertical spatial slice, not merely passing Rhino output downstream.
- Added `scripts/export_vertical_spatial_slice.py` to export a person-anchored vertical slice from real semantic-depth VP lines.
- Real output written to `test_cases/rhino_skill_e2e_wrapper/vertical_slice_v2`.
- Current evidence says the slice should not drive precise width/height yet:
  - `assessment.status=needs_manual_boundary_review`
  - `accepted_boundary_count=3 / 4`
  - rejected role: `left_ceiling_wall`
  - rejection reason: `insufficient_semantic_boundary_contrast`
  - `visible_depth=0.0`
  - no manual target JSON was provided, so no corner-error accuracy score was computed.
- Added tests; full suite now reports `Ran 55 tests ... OK`.

## 2026-09-02 spatial acquisition v1

- Created isolated branch `feat/spatial-acquisition-multiview-oblique-v1`
  and worktree
  `/Users/bytedance/Documents/毕业设计中后期-worktrees/spatial-acquisition-multiview-oblique-v1`.
- Preserved the complete pre-existing extraction state as commit `dddbe18`;
  a content-only directory comparison confirmed the original worktree was not
  modified.
- Added `spatial-acquire analyze` for one to five unordered images.
- Added parallel capture, camera, semantic, depth, line/junction, vanishing
  frame, plane, scale-anchor, topology, seed, and quality records.
- Added content-addressed artifact IDs, input and model locks, relative paths,
  file hashes, byte lengths, staging cleanup, atomic publish, and independent
  bundle verification.
- Added classic multi-view geometry:
  - SIFT with ORB fallback;
  - mutual ratio matching;
  - Fundamental/Essential/Homography diagnostics;
  - cheirality and parallax gates;
  - view groups, triangulation, third-view PnP, and robust bundle adjustment.
- Replaced the mandatory front-view slice assumption with acquisition-frame
  relative planes and a partial topology graph. Missing sides remain
  unavailable instead of being mirrored into a closed room.
- Preserved the old person slice as diagnostic evidence only.
- Fixed Depth Anything CPU/MPS device inconsistency.
- Fixed legacy eligibility propagation:
  - `best_available` and inconsistent rectangles cannot drive dimensions;
  - non-positive visible depth becomes `null` with confidence `0`;
  - L5 zero-slope calibration lowers seed confidence to `0.15`.
- Validation:
  - `python3 scripts/validate_skill.py` -> OK.
  - `python3 -m unittest discover scripts -p 'test_*.py'`
    -> `Ran 108 tests ... OK`.
  - Real airport single-image bundle -> `partial`, 11 records, 58 files,
    44,253,370 bytes.
  - Independent bundle verification -> passed.
  - Published JSON/log absolute-path scan -> 0 matches.
  - Same-request cache replay -> identical manifest ID.
- Final real bundle manifest ID:
  `sha256:3222ab1f143285eed2e70682a26b7eb62bd67deebf5e9dc3cdac140d923300ed`.

## 2026-09-02 user oblique-space test set

- Registered two user-supplied airport images as:
  - `lounge_glazed_facade_oblique`
  - `gate_d12_glazed_hall_oblique`
- Added `test_sets/user_oblique_spaces_20260902/` with:
  - dataset manifest;
  - per-case risk tags and unavailable ground-truth fields;
  - executable acceptance expectations;
  - method review and optimization priorities;
  - a stable `inputs/` directory.
- The chat client did not expose the source image bytes as files. Asset path,
  dimensions, and SHA-256 remain explicitly `null`; no substitute images were
  downloaded or fabricated.
- Corrected plane-distance computation to be invariant to plane-normal sign.
  Airport reference replay changed relative height from the invalid `0.415295`
  to `0.585653`; width remains unavailable.
- Added the plane-normal sign regression. Full suite:
  `Ran 108 tests ... OK`.

## 2026-09-03 oblique and non-rectangular V2 minimum delivery

- Reviewed `references/oblique_nonrectangular_spatial_acquisition_v2_plan.md`.
- Preserved the fixed 11-record V1 contract and added two optional,
  content-addressed manifest extensions:
  - `spatial_layout_hypotheses.v2.json`
  - `cross_section_evidence.v2.json`
- Added five bounded FOV candidates for images without EXIF/calibration.
- Added per-camera local-normal region splitting and piecewise plane fitting.
- Added same-role plane deduplication, plane intersections, open arbitrary-edge
  floor outlines, local cross-sections, and projection overlays.
- Added Top-3 joint camera/plane/topology hypotheses. They differ by camera and
  camera-specific plane set, not scalar width multipliers.
- The first real V2 attempt over-segmented the airport image into 54 planes and
  459 intersections. It was rejected and tightened to:
  - 12 plane nodes across all three hypotheses;
  - 4 selected planes per hypothesis;
  - 5 selected intersections per hypothesis;
  - 3-vertex, 2-edge open floor outline per hypothesis;
  - 2 explicit open boundaries per hypothesis;
  - no local width estimate.
- Real result remains `partial`, `open_partial`, `EstimateOnly`.
- Latest full suite: `Ran 128 tests ... OK`.
- Latest V2 manifest:
  `sha256:047966327258161a048300c2fe54cf3ecc439df7c3dba3085ab5935e22b7927e`.

## P0-P4 observability routing

- Added content-addressed `observability_report.v1` and
  `spatial_pipeline_route.v1` manifest extensions.
- Added deterministic routing priority:
  `P4 multi-view metric -> P3 multi-view relative -> P2 single-view metric
  -> P1 reliable-camera single-view -> P0 weak-prior fallback`.
- The route reports missing observations and the smallest useful user inputs;
  its LLM policy permits bounded `vlm_prior` proposals but forbids hard-gate
  overrides and unobserved metric claims.
- Routed V2 camera rankings into reconstruction seeds. The real airport replay
  now binds its three seeds to the ranked 45, 65, and 75 degree hypotheses.
- Corrected vertical reference distance to use `fy`.
- A zero or numerically degenerate depth-calibration slope now fails metric
  calibration instead of producing a constant-depth meter map.
- `visible_depth` is no longer promoted to full Rhino room depth.
- Out-of-policy metric values are rejected instead of clipped into plausible
  Rhino dimensions.
- `DimensionedModel` now requires P2/P4 and complete evidence-backed width,
  height, and depth parameters.
- Partial legacy runs are cached by evidence completeness rather than business
  success, restoring deterministic same-request manifest identity.
- Full suite: `Ran 141 tests ... OK`; skill validation and `git diff --check`
  pass.
- Real single-image replay selected `P0`, rejected the zero-slope metric
  calibration, emitted `EstimateOnly`, and produced identical repeated
  manifest ID
  `sha256:35365661d33aa4de97ec03842a501b349deed23bf1b0275b0e79befb2683f819`.
- A second real `3024x4032` user attachment also selected P0 and produced
  three camera-bound `EstimateOnly` seeds. Its weak object-prior width/height
  remain partial, full depth remains a bounded default, and repeated manifest
  identity is
  `sha256:b546abad337f3fcf3d31c85e6a8388049cfd3103dfe40931f1acfeecf801854c`.

## Multimodal inspect and solve

- Added `spatial-acquire inspect` without changing the deterministic
  `analyze` compatibility path.
- Added content-addressed `model_spatial_inspection.v1`,
  `model_spatial_assessment.v1`, and
  `model_assessment_verification.v1` extensions.
- Added a bundle-bound assessment scaffold generator and a checked-in
  full-shape example.
- Added strict binding to inspection manifest, inspection artifact, request,
  image SHA set, and cited algorithm evidence.
- Added deterministic verification for anchor decisions, surface roles,
  structural-line hints, camera ranking, missing observations, and route
  recommendations.
- Weak anchors rejected, reclassified, or assigned a new model size prior now
  invalidate the legacy calibration that depended on them.
- Proposed objects remain L5 `vlm_prior` candidates and never become metric
  measurements.
- `solve` atomically derives a new bundle and recomputes scale eligibility,
  observability, P0-P4 route, Top-K seeds, quality, and G14.
- Real airport assessment rejected two unresolved 30-pixel people, proposed a
  moving-walkway handrail only as a weak prior, and verified four
  algorithm-bound structural lines.
- Final real result remains honest: `P0`, `EstimateOnly`, no applied scale
  anchors, one proposed prior, three seeds.
- Full suite: `Ran 146 tests ... OK`; repeated solve produced manifest
  `sha256:20a0eda004ad93ecf80b2eeb59494c4bda6e8cd4ce13a5b92b8414cff9368d4b`.

## 2026-09-06 semantic-feedback recomputation 1.3.0

- Froze the complete 1.2.0 source state as
  `evidence/baselines/space-spatial-constraints-1.2.0-baseline.tar.gz`,
  SHA-256
  `63457a989b35c8b941e0f74127c6de22fec368d15a7cc45b3aa12e9ef1cbf34f`.
- Kept model execution outside the Skill. The current Agent reviewed the real
  image and inspection evidence and emitted the bundle-bound assessment in
  `validation_runs/semantic_feedback_agent_assessment_v1_3_0.json`.
- Added deterministic local line fitting from RGB edges plus semantic contact
  bands. Model segments are search windows and cannot become geometry without
  the algorithmic quality gate.
- Rebuilt junction/VP evidence, selected-camera planes, topology, relative
  dimensions, V2 layout, cross-sections, and layout-linked seeds.
- Added class-aware proposed-anchor interval checks. Accepted proposals remain
  L5 nonmetric priors.
- Added `semantic_feedback_recomputation.v1` and G15 with source/output
  artifact IDs and accepted/rejected refinement details.
- Real airport result: 4/4 line refinements passed, 0 rejected; VP inlier lines
  increased from 5 to 7; the selected 65-degree layout projection score changed
  from `0.566036` to `0.577899`.
- The final result remains honest: `P0`, `EstimateOnly`, relative width
  unavailable, no applied scale anchor, one proposed handrail prior.
- Final solve and independent replay produced the identical manifest:
  `sha256:4423cac97eee27cbbbe9358fa547be0eed9751eb0b33eced1fdd243962590f1c`.
- Full suite: `Ran 152 tests ... OK`; skill validation, bundle validation,
  JSON validation, absolute-path scan, and `git diff --check` pass.
