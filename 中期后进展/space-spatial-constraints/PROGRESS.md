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
