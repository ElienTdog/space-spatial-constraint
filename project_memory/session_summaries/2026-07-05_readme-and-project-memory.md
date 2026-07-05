# 2026-07-05 README And Project Memory Setup

## What Changed

- 新增根目录 `README.md`，把项目背景、当前 pipeline、阶段时间线、验证 artifact、限制和下一步整理为 GitHub 项目首页。
- 新增根目录 `AGENTS.md`，要求未来非平凡项目工作先读取 `project_memory/`。
- 新增 `project_memory/`：
  - `README.md`
  - `core_memory.md`
  - `iteration_timeline.md`
  - `session_summaries/`

## Verified Facts

- 当前仓库远端是 `git@github.com:ElienTdog/space-spatial-constraint.git`。
- README 已提交并推送到 `codex/semantic-depth-vp-integration` 分支。
- 当前项目核心工作目录是 `中期后进展/space-spatial-constraints`。
- 项目已有真实 Depth Anything + YOLO 自动 pipeline 证据链；README 中将它表述为研究型 MVP，而不是产品级稳定测量系统。

## Core Memory Captured

- “空间切面”是 person-anchored 3D spatial cross-section，不是普通 2D 矩形。
- 红线是真实空间结构边界，绿框是 YOLO person bbox，蓝框/蓝线是人物脚底深度处的空间横截面投影。
- 蓝色切面角点应由红色结构线或其合理延长线约束。
- 不允许伪造 Depth Anything、YOLO、semantic segmentation、structure-line 或 calibration 结果。
- measurement hints 只能作为可选补充，不能替代模型证据。

## Next Conversation Reminder

新会话如果继续做这个项目，应先读：

1. `AGENTS.md`
2. `project_memory/core_memory.md`
3. `project_memory/iteration_timeline.md`
4. `中期后进展/space-spatial-constraints/references/spatial_slice_target_reference.md`
5. `中期后进展/space-spatial-constraints/references/semantic_depth_vp_1024_record.md`
