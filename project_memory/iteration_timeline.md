# Iteration Timeline

更新时间：2026-07-05

## 1. Baseline Skill And Manual References

建立 `space-spatial-constraints` skill 结构，定义图像、深度、reference JSON 和输出 schema。这个阶段证明了可以把参考点和深度转换成结构化空间约束，但主要依赖手工 references。

## 2. Automatic Depth Anything + YOLO Foundation

从手工 references 过渡到自动模型链路：

- `depth_anything_runner.py`
- `yolo_anchor_detector.py`
- `extract_spatial_constraints_auto.py`

目标变成真实调用 Depth Anything V2 和 YOLO，再进入标定与空间约束计算。早期主要问题是本机 Python 环境、OpenCV/Pillow/Ultralytics 动态库和 heavy imports。

## 3. Real Pipeline Validation And Fixes

完成真实端到端验证，并修复两个关键问题：

- `depth_anything_runner.py` 的 `torchvision` shim 干扰同进程 YOLO。
- 自动 pipeline 未预创建输出目录，导致 contour CSV 写入失败。

此后项目明确以 artifact 链作为成功标准。

## 4. Adaptive Anchors And Measurement Hints

加入 anchor curation 和 `measurement_hints.v1`：

- 从 YOLO/YOLO-World 原始检测中选择更可靠的标定锚点。
- 支持 `point_distance`、`object_height`、`object_width`、`space_height`、`segment_length`。
- hints 保持可选、可拒绝、可审计；不能替代模型输出。

## 5. MVP Progress Audit

本地已有 `中期后进展/test_cases/mvp_validation/auto_run` 作为 MVP 证据目录，包含深度、YOLO references、最终 constraints JSON 等 artifact。

这个证据说明主链路可行，但不能等同于“所有场景都稳定”或“每次新总结都重新跑过模型”。

## 6. Plane-First / Semantic Boundary Research

为逼近用户标注图中的红色空间线，项目从全图线段检测转向语义和几何优先：

- 研究 GeoCalib、ZeroPlane、PlaneRecTR、SRW-Net、DeepLSD 等路线。
- 发现全图 LSD/Hough 会产生大量非结构线，不能直接代表墙地线或墙顶线。
- 确立先找 floor/wall/ceiling 语义面，再结合深度、消失点和局部线段证据的方向。

## 7. Semantic-Depth VP Structure Lines

在 `codex/semantic-depth-vp-integration` 中保守接入 semantic-depth VP：

- SegFormer-B1 ADE20K 默认 long-side 1024。
- 结合语义概率、深度曲率、person/clutter exclusion 和 weighted line fitting。
- 四条结构线、共享 VP 和质量门通过后，才允许写入 `semantic_depth_vp_projective_anchor_slice`。

当前机场图中四条边界可通过，但左侧 floor-wall 较弱，尺寸置信度应保守。

## 8. Projective Person Anchor Slice

修正蓝色空间切面的构造方式：

- 旧思路：根据 anchor depth 在 3D 求交后正交化矩形，可能让蓝色角点偏离红色结构线。
- 新思路：先在图像中通过红色结构线及其延长线构造 projective slice，再估计 3D 尺寸。

这一步把“蓝色切面必须受红色空间结构线约束”固化为项目核心要求。

## 9. GitHub README And Explicit Project Memory

2026-07-05 新增 GitHub `README.md`，统一梳理项目背景、阶段进展、验证证据和限制。

随后新增 `project_memory/` 和根目录 `AGENTS.md`，用于让新会话先读取项目核心记忆，避免反复忘记“切面”等基本定义。
