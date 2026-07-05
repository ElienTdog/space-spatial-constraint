# Project Agent Instructions

This repository has project-specific memory under `project_memory/`.

Before doing non-trivial work in this project, read these files first:

1. `project_memory/README.md`
2. `project_memory/core_memory.md`
3. `project_memory/iteration_timeline.md`

Then inspect the current repo state and relevant source files before acting. Do not rely only on implicit chat memory.

Key project rules:

- Treat model evidence as the proof standard. A successful run requires real artifacts, not a plausible narrative.
- All execution data, test results, metrics, artifact counts, and conclusions must come from actual commands or files. If something was not run or cannot be verified, say so explicitly.
- Do not fake Depth Anything, YOLO, semantic segmentation, structure-line, or calibration results.
- If a model or pipeline step fails, report the exact failing stage and error.
- The user's "空间切面" means the person-anchored 3D spatial cross-section described in `project_memory/core_memory.md`, not a generic 2D rectangle.
- Red lines mean true spatial structure boundaries; green means YOLO person bbox; blue means the person-grounded projective slice.
- Measurement hints are optional and additive. They must not replace Depth Anything or YOLO evidence.
- Keep changes surgical and document any new project summary in `project_memory/session_summaries/`.
