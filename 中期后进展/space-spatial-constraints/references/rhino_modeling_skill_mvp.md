# Rhino 建模 Skill MVP

## MVP 定位

这个 MVP 不是重新做一套测绘系统，而是把现有“空间约束提取”项目收敛成一个 Rhino 建模 skill 的第一步：

```text
真实项目图片
-> 真实 spatial_constraints.json
-> Rhino 可编辑空间骨架规格
-> Rhino Python 草模脚本
-> 证据报告
```

旧的 Depth Anything、YOLO、semantic-depth VP pipeline 在这里扮演 evidence provider。MVP 只消费已经真实生成的 artifact，不重新跑模型，不下载权重，不启动 Rhino。

## 真实输入

当前验收使用仓库内同一个机场大厅案例：

- 图片：`test_cases/web_airport_20260705/input.png`
- constraints：`test_cases/web_airport_20260705/auto_boundary_contrast_strict_run/results/spatial_constraints.json`

转换器会读取真实图片尺寸，并校验 constraints 的 `success=true`。如果图片或 constraints 不存在，CLI 必须非 0 退出。

## 输出

`scripts/spatial_constraints_to_rhino_spec.py` 会生成：

- `spatial_model_spec.json`：给 AI/Rhino skill 使用的结构化草模规格。
- `create_rhino_model.py`：可读 Rhino Python 草案，负责建图层、地面宽度/矩形、主轴、高度线、锚点和证据文字。
- `EVIDENCE_REPORT.md`：中文证据报告，说明输入路径、图片尺寸、采用字段、warnings 和解释边界。

如果要从一张照片开始跑完整 MVP，可以使用：

```bash
python3 scripts/image_to_rhino_skill_mvp.py \
  --image test_cases/web_airport_20260705/input.png \
  --output-dir test_cases/rhino_skill_e2e_wrapper \
  --space-type airport_concourse
```

这个封装脚本会先调用 `scripts/extract_spatial_constraints_auto.py` 生成新的
`auto_run/results/spatial_constraints.json`，再调用
`scripts/spatial_constraints_to_rhino_spec.py` 生成 `rhino_mvp/` 下的 Rhino 草模文件。

## 从空间约束到 Rhino 建模

当前转换只做最小可编辑骨架：

- `floor_plate`：有可靠 `visible_depth` 时画地面矩形；本案例 `visible_depth=0.0`，所以只保留宽度线，不伪造深度。
- `main_axis`：表达空间方向；深度未知时作为草模轴线。
- `height_marker`：使用 constraints 里的高度估计画高度标注。
- `anchor_markers`：把 YOLO person anchors 转成 Rhino 点位和文字，方便人工核对尺度来源。
- `evidence_text`：把 warnings 和证据边界写入 Rhino 场景。

这一步的价值是让 AI 可以在 Rhino 里基于真实证据继续建模，而不是让 AI 从一张图直接幻觉出完整 BIM。

## 当前不做什么

- 不重新运行 Depth Anything、YOLO、SegFormer、DeepLSD 或 semantic-depth VP。
- 不宣称输出是准确测绘结果。
- 不把 `visible_depth=0.0` 解释成真实走廊长度。
- 不启动 Rhino，也不做 Rhino MCP 真机联动。
- 不改旧 pipeline、旧测试、旧 artifact 或 schema。

## 下一步

后续可以接近 Reer / Rhino MCP 类交互方式：AI 读取 `spatial_model_spec.json`，在 Rhino 中调用工具创建、选择、调整、命名对象，并把用户的人工修正写回 spec。更完整版本可以增加：

- Rhino MCP live session：由 AI 在 Rhino 里实际建模并读取对象状态。
- 人工测量回填：用户在 Rhino 里输入真实宽度、层高或柱距，作为 measurement hints 反向校正。
- 多视角合并：用多个图片的 constraints 合并成更稳定的空间骨架。
- 结构线可视核对：把红线/绿框/蓝色切面作为 Rhino 或报告里的证据图层。

## 垂直空间切面质量门

为了避免把不可靠的 fallback 宽高继续送进 Rhino，新增：

```bash
python3 scripts/export_vertical_spatial_slice.py \
  --image test_cases/web_airport_20260705/input.png \
  --constraints test_cases/rhino_skill_e2e_wrapper/auto_run/results/spatial_constraints.json \
  --semantic-depth-vp-report test_cases/rhino_skill_e2e_wrapper/auto_run/semantic_depth_vp/semantic_depth_vp_report.json \
  --semantic-depth-vp-lines test_cases/rhino_skill_e2e_wrapper/auto_run/semantic_depth_vp/semantic_depth_vp_lines.json \
  --output-dir test_cases/rhino_skill_e2e_wrapper/vertical_slice_v2
```

输出：

- `vertical_spatial_slice.json`
- `vertical_spatial_slice.overlay.png`
- `VERTICAL_SLICE_REPORT.md`

当前机场图的判断是 `needs_manual_boundary_review`。原因不是没跑通，而是 semantic-depth VP 只有 3/4 条边界通过质量门，`left_ceiling_wall` 因 `insufficient_semantic_boundary_contrast` 被拒绝，且 `visible_depth=0.0`。因此这一版应把 Rhino 结果视为证据草模，而不是强尺寸模型。
