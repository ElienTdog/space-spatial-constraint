# Semantic-Depth VP 1024 阶段记录

> 记录日期：2026-07-04  
> 状态：阶段性实验结论，尚未接入最终尺寸计算主链路  
> 推荐默认：SegFormer-B1 ADE20K `--long-side 1024`

## 1. 目标

本阶段的目标是从单张机场/室内透视照片中提取真实空间结构线，而不是提取普通图像边缘：

- 墙-顶交线；
- 墙-地交线；
- 左右墙或立面边界；
- 走廊主消失方向；
- 后续以 YOLO person bbox 脚底中心定位人物深度，在该深度处生成空间横截面并计算 `width`、`height`、`visible_depth`。

关键约束是：必须由真实模型推理和可 replay artifact 支撑，不能手绘红线，也不能把通用图像线段伪装成空间结构线。

## 2. 已尝试路线

### Depth Anything + YOLO + measurement hints

前期主链路已经能真实运行：

```text
RGB image
-> Depth Anything V2 relative depth
-> YOLO anchor / person detection
-> depth calibration
-> optional measurement_hints.v1
-> dimensions JSON
```

这条链路解决了深度、人物检测和尺度标定问题，但不能单独说明墙-地、墙-顶结构线在哪里。

### V1 OpenCV / LSD / Hough 结构线

曾尝试用图像线段作为结构边界候选，再结合语义边界带、深度过滤和 VP 筛选。但在机场图上失败：

```text
raw_lsd_lines = 9488
ceiling_wall = 0
floor_wall = 0
main_vp = null
```

原因不是线段检测不够多，而是线段太多：标牌、灯带、座椅、玻璃反射、门框和纹理都会被检出。通用线段本身没有空间语义，不能作为主判断依据。

### 模型调研

调研过 MoGe-2、VGGT、PlaneRecTR、ZeroPlane、GeoCalib、PerspectiveFields、DSINE、DeepLSD 等路线。结论是：

- 点云/单图 3D 重建路线很强，但会把项目变成“还原整体 3D”，偏离当前不走点云的设计意图。
- 平面重建模型更接近最终目标，但会引入另一套几何与尺度来源，当前 CPU/M4 环境也不适合马上作为主线。
- DeepLSD 适合局部精修，不适合全图主检测，因为它仍然不知道线段是否属于空间结构。
- 语义分割最适合作为本阶段主信号：先判断哪些区域是 floor / wall / ceiling，再做几何约束。

### SegFormer 分辨率验证

SegFormer-B1 ADE20K 已完成真实推理与 replay。对同一机场图测试了 512、1024、1536 三档输入：

| long-side | native logits | 结论 |
|---:|---:|---|
| 512 | 128×96 | 可用但边界较粗 |
| 1024 | 256×192 | 当前最平衡 |
| 1536 | 384×288 | 局部纹理和玻璃/立面细节增强，后续 VP gate 拒绝 |

因此当前默认固定为 1024。更高分辨率不自动代表更好结构线。

## 3. 当前方案

当前阶段采用：

```text
SegFormer soft semantic probabilities
  + Depth Anything relative-depth curvature
  + YOLO/person and clutter exclusion mask
  + weighted RANSAC line fitting
  + shared vanishing point constraint
  -> four semantic-depth VP boundary rays
```

这条路线有几个明确原则：

- 不重建点云；
- 不跑全图 LSD/DeepLSD 作为主检测器；
- 只在 wall/floor/ceiling 语义支持附近寻找结构线；
- 用深度曲率增强真实空间突变；
- 用人物/座椅/标牌遮挡 mask 排除动态或非结构区域；
- 四条线必须通过共同 VP 与最小 support 检查，才能标记为 `eligible_for_dimensions`。

核心脚本：

- `scripts/semantic_layout_runner.py`
- `scripts/semantic_structure_line_trial.py`
- `scripts/semantic_depth_vp_fitter.py`

当前结果仍是独立实验模块，尚未接入 `extract_spatial_constraints_auto.py` 的最终尺寸计算。

## 4. 验证结果

1024 final run：

```text
success = true
method = semantic_depth_vp_fitted
accepted lines = 4
partial = 0
eligible_for_dimensions = true
VP accepted = true
VP mean residual = 0.437863 native px
```

四条线的证据强弱：

| boundary | inliers | support score | 评价 |
|---|---:|---:|---|
| left ceiling-wall | 341 | 35.880321 | 强 |
| right ceiling-wall | 305 | 33.849961 | 强 |
| right floor-wall | 226 | 25.626119 | 强 |
| left floor-wall | 63 | 1.591747 | 最弱，需要降权 |

消融结论：

| 输入信号 | 结果 |
|---|---|
| semantic + depth | 4 条 accepted，VP accepted |
| semantic only | 4 条 accepted，说明语义结构信号很强 |
| depth only | VP rejected，不能单靠深度曲率提结构线 |

遮挡 mask 结论：

| exclusion mode | 结果 |
|---|---|
| person boxes + semantic clutter | 4 条 accepted，VP accepted |
| boxes only | 4 条 accepted，VP accepted |
| clutter only | VP rejected |
| no exclusion | VP rejected |

这说明 YOLO person boxes 在排除前景遮挡方面确实有用。

## 5. 精简证据

仓库只保存压缩后的证据图和 JSON 摘要，原始 `.npy`、`.npz`、完整 `test_cases/` 留在本地 artifact 目录。

- [1024 overlay](assets/semantic_depth_vp_1024/semantic_depth_vp_1024_overlay.jpg)
- [512/1024/1536 对比](assets/semantic_depth_vp_1024/resolution_512_1024_1536_compare.jpg)
- [semantic-depth 消融图](assets/semantic_depth_vp_1024/semantic_depth_ablation.jpg)
- [depth-only negative control](assets/semantic_depth_vp_1024/depth_only_negative_control.jpg)
- [validation summary](assets/semantic_depth_vp_1024/validation_summary.json)

本地完整 artifact 目录：

```text
中期后进展/test_cases/semantic_depth_vp_fit_1024_final2
中期后进展/test_cases/semantic_depth_vp_validation_audit
```

## 6. 当前限制

- 左侧 floor-wall 是当前最弱边界，不能在尺寸计算中和其它三条线等权使用。
- SegFormer-B1 对玻璃/反光立面的 `windowpane` 支持较弱，当前不应伪造 `glass_partition` 判断。
- 1536 会放大局部纹理和右侧立面竖线，当前应作为失败反例，而不是默认高精度模式。
- 当前模块尚未输出最终蓝色空间截面，也没有写入主 `dimensions` 字段。
- 目前验证集中在一张机场图，需要增加更多机场、走廊、开放大厅、普通室内和失败样例。

## 7. 下一步计划

下一步不再继续全图 LSD 筛选，而是把 semantic-depth VP 作为主候选结构线模块接入：

```text
extract_spatial_constraints_auto.py
  -> Depth Anything
  -> YOLO / person refs
  -> SegFormer-B1 long-side 1024
  -> semantic_depth_vp_fitter
  -> quality gate
  -> person-depth cross-section
  -> dimensions with evidence
```

接入前必须补齐：

- quality gate：4 条线 accepted、VP accepted、最小 inliers/span/score，左侧 floor-wall 更严格；
- 数值防护：partial/failure 线不能产生 overflow / divide-by-zero warning；
- schema：输出 `semantic_depth_vp_structure_frame`，并区分 observed/inferred/eligible；
- 更多图片验证：至少覆盖机场走廊、玻璃墙、开放大厅、多人遮挡和普通室内；
- fallback：不满足 gate 时保留原深度切片或 V1 structure-frame fallback，不输出伪高置信尺寸。
