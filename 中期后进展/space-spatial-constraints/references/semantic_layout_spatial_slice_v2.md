# Semantic Layout Spatial Slice V2 Execution Path

本文档记录下一阶段 `space-spatial-constraints` 的 V2 设计方向。目标是在修改
`SKILL.md` 或 Python pipeline 之前，先明确完整执行路径、已有能力、新增能力、
输出语义和验证标准。

## 1. 背景与目标

当前 pipeline 已经可以完成：

```text
RGB image
-> Depth Anything V2
-> YOLO anchor detection
-> depth calibration
-> optional measurement hints
-> optional OpenCV structure-frame V1
-> dimensions JSON
```

但 V1 的结构线阶段存在一个核心问题：它检测的是图像里的直线候选，而不是
空间语义结构线。`Canny + HoughLinesP` 很容易把门框、座椅边缘、灯带、装饰线、
标识牌边缘、人物轮廓等都当成结构线。即使结合 depth 过滤，它也仍然不知道
某条线是否属于地面-墙面、墙面-天花板、左墙或右墙边界。

V2 的目标不是继续增加全图结构线数量，而是回答更明确的问题：

- 人所在的位置在哪里？
- 人所在位置对应的局部空间截面在哪里？
- 这个截面和地面、天花板、左墙、右墙的交界在哪里？
- 宽度、高度、可见深度分别从哪到哪计算？
- 如果证据不足，哪些部分需要 fallback 或人工参考数据？

因此 V2 的核心方法命名为：

```text
semantic_layout_spatial_slice
```

它以语义空间面为主，结构线为边界精修，Depth Anything 为三维尺度基础，
YOLO person 为局部截面定位，measurement hints 为实测尺度约束。

本设计的固定视觉验收目标见
[spatial_slice_target_reference.md](spatial_slice_target_reference.md)。其中红色结构边界、
绿色 person anchor 与蓝色空间切面共同定义了 V2 的预期结果，不能仅以泛化的
`floor/wall/ceiling` mask 代替。

## 2. 用户意图对应的算法表达

用户图示中的颜色含义：

- 红色：空间结构线，包括墙-地、墙-顶、左右墙边界、走廊/大厅主消失方向。
- 绿色：YOLO 检测到的人，用于定位人在空间中的位置。
- 蓝色：基于人所在位置建立的空间切面，用于计算该位置附近的宽、高和可见深度。

V2 中蓝色框不应被实现为普通 2D 图像矩形。它应被定义为：

```text
一个经过 person bottom-center 的 3D 空间截面，
通常近似垂直于走廊/空间主方向，
并与 floor、ceiling、left wall、right wall 相交。
```

换句话说，蓝色框是三维截面投影到图像上的结果，而不是先在图像上任意画框
再反推空间尺寸。

建议输出语义：

```json
{
  "spatial_frame": {
    "method": "semantic_layout_spatial_slice",
    "origin_anchor": "person_bottom_center",
    "slice_plane": {
      "definition": "cross_section_at_anchor_depth",
      "orientation_source": "layout_axis_or_vanishing_point"
    },
    "layout_surfaces": {
      "floor": "...",
      "ceiling": "...",
      "left_wall": "...",
      "right_wall": "..."
    },
    "width_endpoints": {
      "left": "left_wall_at_slice",
      "right": "right_wall_at_slice"
    },
    "height_endpoints": {
      "bottom": "floor_at_slice",
      "top": "ceiling_at_slice"
    },
    "visible_depth_axis": "...",
    "confidence": 0.0,
    "fallback_reasons": []
  }
}
```

## 3. 已有能力

### 3.1 Depth Anything V2

已有自动入口会运行 Depth Anything V2，并生成：

- raw relative depth。
- depth visualization。
- 后续用于 metric calibration 的 depth array。

V2 不替代 Depth Anything。语义分割和结构线都只是帮助确定空间边界，metric
空间坐标仍然依赖 depth calibration 之后的 `metric_depth`。

### 3.2 YOLO Anchor Detection

已有自动入口会运行 YOLO，当前 anchor 重点包括：

- person。
- bench。
- chair。
- couch。
- 可选 sign / airport sign 等 YOLO-World anchor。

V2 中 person anchor 的作用会更加明确：

```text
person bbox bottom-center -> ground contact point -> local spatial slice origin
```

如果没有 person，则可 fallback 到最高质量 anchor center，但该结果应降低置信度，
并输出 `anchor_not_suitable_for_spatial_slice` 或类似 warning。

### 3.3 Depth Calibration

已有 pipeline 可以使用 YOLO anchor 的真实高度估计距离，并拟合：

```text
metric_depth = k * relative_depth + b
```

V2 应继续沿用此能力。空间截面、平面拟合、边界端点计算都应发生在
`metric_depth` 可用之后。

### 3.4 Measurement Hints

已有 `measurement_hints.v1` 支持：

- `point_distance`
- `object_height`
- `object_width`
- `space_height`
- `segment_length`

V2 中 hints 的作用保持“可选增强”：

- 有 hint 就融合使用。
- 没有 hint 就走自动链路。
- hint 不能伪造 YOLO 检测。
- hint 不能跳过 Depth Anything。
- 冲突 hint 必须进入 rejected 或 warnings。

对 V2 特别重要的是：

- `space_height` 可以直接约束 ceiling-floor 距离。
- `point_distance` 可以修正 person anchor 所在局部深度。
- `segment_length` 可以验证截面宽度或可见深度是否合理。

### 3.5 Structure Frame V1

已有 V1：

```text
RGB -> Canny -> HoughLinesP -> depth-filtered line candidates
```

当前 V1 可以提供：

- `structure_lines_used`
- `structure_lines_rejected`
- `spatial_frame`
- fallback warnings

但 V1 不具备空间语义识别能力。V2 中它只能作为 fallback 或 debug baseline，
不应作为主判断依据。

## 4. V2 新增能力

### 4.1 Semantic Layout Segmentation

新增一个语义布局阶段，优先识别和输出以下空间面：

- floor
- ceiling
- wall
- left_wall
- right_wall
- back_wall 或 far_wall，可选
- door / window / glass，可选，用于降低误判
- clutter / object，可选，用于遮挡识别

第一版建议使用 ADE20K 语义分割模型，例如 SegFormer。原因：

- ADE20K 是 scene parsing 数据集，更接近墙、地、天花板等场景语义。
- SegFormer 有从小到大的模型族，适合先做 MVP 验证。
- 相比 SAM，SegFormer 直接输出类别，更适合 `floor/wall/ceiling` 判断。

不建议第一版把 SAM/SAM2 作为主干，因为 SAM/SAM2 输出的是 promptable object
mask，不直接输出语义类别。SAM/SAM2 可以作为后续交互修正工具，例如用户点击
“这是地面”或“这是右墙”。

### 4.2 Layout Surface Normalization

语义分割只会输出像素 mask，不会自动告诉我们“左墙”和“右墙”。因此需要
新增 surface normalization：

```text
semantic mask
-> connected components
-> depth statistics
-> image position prior
-> vanishing direction prior
-> normalized layout surfaces
```

初步规则：

- floor：通常位于图像下半部分，且与 person bottom-center 接触区域相近。
- ceiling：通常位于图像上半部分。
- wall：位于左右或远端区域。
- left_wall / right_wall：可由图像位置、主消失方向、depth plane 拟合共同判断。
- far_wall：如果远端墙面可见，则用于 visible depth 或 full_length 判断。

如果只有 `wall` 但无法可靠区分 left/right，应输出：

```text
left_right_wall_assignment_uncertain
```

而不是强行给出左右墙边界。

### 4.3 Depth Plane Fitting

对每个可靠语义面，从 `metric_depth` 中采样点云，并拟合三维平面：

```text
floor_mask + metric_depth -> floor_plane
ceiling_mask + metric_depth -> ceiling_plane
wall_mask + metric_depth -> wall_plane candidates
```

拟合建议：

- 使用 mask 内有效 depth 点。
- 对点进行下采样，避免计算过重。
- 使用 RANSAC 或鲁棒最小二乘，减少人物、座椅、标识牌等遮挡影响。
- 输出 plane residual、inlier ratio、support pixel count。

平面必须有质量门槛。质量不足时输出 fallback reason：

- `layout_surface_missing`
- `layout_surface_too_small`
- `layout_surface_depth_invalid`
- `layout_plane_fit_low_inlier_ratio`
- `layout_plane_residual_too_high`

### 4.4 Spatial Axis Estimation

需要估计空间主方向，用于定义“人所在位置的横截面”。

可用来源按优先级：

1. 语义面几何：floor 与 wall 的交线方向。
2. DeepLSD 或 V1 line candidates 的消失点聚类。
3. Depth point cloud 中走廊方向的主方向。
4. fallback：图像中心透视方向或当前旧 depth slice。

输出建议：

```json
{
  "layout_axis": {
    "source": "floor_wall_intersection|vanishing_point|depth_pca|fallback",
    "direction_3d": [0, 0, 1],
    "confidence": 0.0
  }
}
```

如果 axis 不可靠，宽度截面仍可尝试，但置信度必须降低，并输出：

```text
layout_axis_uncertain
```

### 4.5 Person-Anchored Spatial Slice

用 person anchor 建立局部空间截面：

```text
person bbox bottom-center
-> sample metric depth around bottom-center
-> convert pixel to 3D point
-> project point to floor plane if floor plane reliable
-> define slice plane at that 3D position
```

slice plane 初步定义：

```text
passes through person ground point
normal parallel to layout_axis
vertical direction aligned with gravity/floor-ceiling normal
horizontal direction across left-right wall span
```

如果没有可靠 floor plane，则使用 person bottom-center 的 metric depth 点作为
近似 slice origin，并输出：

```text
floor_plane_unavailable_for_anchor_projection
```

### 4.6 Boundary Intersection

用 slice plane 与空间面相交，得到截面边界：

- width left endpoint：slice plane 与 left wall / floor 或 left wall 边界的交点。
- width right endpoint：slice plane 与 right wall / floor 或 right wall 边界的交点。
- height bottom endpoint：slice plane 与 floor 的交点。
- height top endpoint：slice plane 与 ceiling 的交点。

第一版可先近似为：

```text
在 slice 附近投影回图像，
寻找 floor/wall/ceiling mask 边界，
再用 metric_depth 反投影到 3D。
```

后续更严格版本再做完整三维平面求交。

需要明确输出每个 endpoint 的来源：

```json
{
  "pixel": [x, y],
  "xyz": [X, Y, Z],
  "source": "semantic_mask_boundary|plane_intersection|measurement_hint",
  "surface_ids": ["floor", "right_wall"],
  "confidence": 0.0
}
```

### 4.7 DeepLSD Boundary Refinement

DeepLSD 不是 V2 的空间面主判断器，但它是完整 V2 目标中的**边界精修阶段**。启用
`semantic_layout_spatial_slice` 时，系统应在语义边界带内尝试 DeepLSD 与消失点/主方向
一致性筛选：

```text
semantic boundary band
-> DeepLSD line candidates only near this band
-> choose lines consistent with layout axis / surface boundary
-> refine endpoints
```

这样可以避免 V1 的全图线段杂乱问题。DeepLSD 搜索范围应由语义 mask 限制，
不应重新回到“全图找线再猜哪条有用”。

实现可以先分开验证语义面和 depth 平面，以便定位失败来源；但这只是开发阶段的 baseline，
不是最终目标链路。接入后的运行语义应是“始终尝试、按证据接受”：

```json
{
  "boundary_refinement": {
    "attempted": true,
    "method": "deeplsd_vanishing_point_guided",
    "accepted_lines": [],
    "rejected_lines": [],
    "fallback_to_semantic_depth_boundary": false
  }
}
```

## 5. 推荐完整执行路径

### 5.1 自动 pipeline

```text
Input image
  |
  v
Depth Anything V2
  -> relative_depth
  -> depth_vis
  |
  v
YOLO / YOLO-World
  -> person anchors
  -> scale anchors
  |
  v
Measurement hints normalization, optional
  -> point_distance / object_height / space_height / segment_length
  |
  v
Depth calibration
  -> metric_depth
  -> calibration sources
  |
  v
Semantic layout segmentation
  -> floor/wall/ceiling masks
  -> layout confidence
  |
  v
Layout surface normalization
  -> floor / ceiling / left_wall / right_wall candidates
  |
  v
Depth plane fitting
  -> floor_plane / ceiling_plane / wall_plane candidates
  |
  v
Spatial axis estimation
  -> corridor or space main direction
  |
  v
Person-anchored spatial slice
  -> anchor ground point
  -> slice plane
  |
  v
Boundary intersection
  -> width endpoints
  -> height endpoints
  -> visible depth axis
  |
  v
DeepLSD + vanishing-point boundary refinement (attempt)
  -> refined semantic boundaries
  -> reject low-confidence / semantically inconsistent lines
  |
  v
Final spatial constraints JSON
```

### 5.2 Fallback path

V2 不应让新增阶段破坏原有能力。推荐 fallback：

```text
semantic_layout_spatial_slice failed
-> try structure_frame_anchor_aligned if still available
-> fallback to structure_slice_depth_contour
```

对应 warnings：

- `semantic_layout_fallback_to_structure_frame`
- `semantic_layout_fallback_to_depth_slice`
- `layout_surface_missing`
- `layout_axis_uncertain`
- `spatial_slice_boundary_uncertain`

## 6. 输出字段建议

新增顶层字段：

```json
{
  "semantic_layout": {
    "model": "segformer_ade20k",
    "surfaces": [],
    "masks_summary": {},
    "warnings": []
  },
  "layout_planes": {
    "floor": {},
    "ceiling": {},
    "left_wall": {},
    "right_wall": {}
  },
  "layout_axis": {},
  "spatial_frame": {},
  "boundary_refinement": {}
}
```

`dimensions.method` 新增：

```text
semantic_layout_spatial_slice
```

已有方法继续保留：

```text
structure_frame_anchor_aligned
structure_slice_depth_contour
```

`dimensions` 字段建议：

```json
{
  "width": 0.0,
  "height": 0.0,
  "visible_depth": 0.0,
  "method": "semantic_layout_spatial_slice",
  "width_source": "semantic_layout_slice",
  "height_source": "semantic_layout_slice|measurement_hint",
  "visible_depth_source": "layout_axis_depth_range",
  "width_at_anchor_slice": 0.0,
  "height_at_anchor_slice": 0.0,
  "full_length": null
}
```

注意：

- `width_at_anchor_slice` 是人所在截面的宽度。
- `height_at_anchor_slice` 是人所在截面的高度。
- `visible_depth` 是当前图片可见深度，不一定是完整空间长度。
- `full_length` 只有在远端边界明确或用户提供 hint 时才输出，否则为 `null`。

## 7. 置信度设计

V2 需要避免输出伪精确值。建议每个关键阶段都有置信度：

```text
semantic_layout_confidence
plane_fit_confidence
axis_confidence
anchor_confidence
boundary_confidence
overall_spatial_frame_confidence
```

总体置信度可由以下因素降低：

- 缺少 person anchor。
- person 脚底被遮挡。
- floor mask 与 person bottom-center 不接触。
- ceiling mask 不可见。
- wall mask 过小或被严重遮挡。
- left/right wall 无法区分。
- depth plane inlier ratio 低。
- DeepLSD / structure line 与语义边界冲突。
- measurement hint 与模型估计冲突。

低置信度时必须输出 warning，而不是静默给结果。

## 8. 技术选型建议

### 8.1 第一阶段 MVP

推荐：

```text
SegFormer ADE20K
+ current Depth Anything
+ current YOLO
+ current measurement hints
+ no DeepLSD initially
```

目标是先验证语义布局路线是否能在真实测试照片上稳定得到 floor/wall/ceiling。

第一阶段不追求完整三维平面求交，可以先完成：

- 语义 mask 输出。
- person bottom anchor。
- anchor 附近的语义截面可视化。
- 初步 width / height endpoints。
- 失败原因和 debug 图。

### 8.2 第二阶段边界精修

如果语义 mask 能稳定找出空间面，再接：

```text
DeepLSD boundary refinement
```

DeepLSD 只在语义边界附近运行或筛选，不做全图无约束结构线选择。

### 8.3 暂不推荐作为第一主干

SAM/SAM2：

- 优点：mask 质量强，交互式提示好用。
- 问题：默认不直接输出 wall/floor/ceiling 类别。
- 建议：后续作为人工修正或 promptable refinement。

HAWP / TP-LSD：

- 优点：比 OpenCV Hough 更强。
- 问题：仍主要解决线段/线框，不直接解决空间面语义。
- 建议：作为对照实验或后续替换线段层。

## 9. Debug 可视化要求

V2 每次真实测试必须输出过程图，否则很难判断错误来自哪里：

- `01_original.jpg`
- `02_yolo_anchors.jpg`
- `03_depth_vis.jpg`
- `04_semantic_layout_masks.jpg`
- `05_layout_surfaces_normalized.jpg`
- `06_person_anchor_slice.jpg`
- `07_layout_planes_projection.jpg`
- `08_width_height_endpoints.jpg`
- `09_boundary_refinement_lines.jpg`，如果启用 DeepLSD

可视化必须区分：

- 原始语义 mask。
- 归一化后的 floor/ceiling/left_wall/right_wall。
- person bottom-center。
- slice plane projection。
- width endpoints。
- height endpoints。
- fallback 使用的旧 depth slice。

## 10. 验证标准

### 10.1 无 V2 或 V2 失败

- 原有 Depth Anything、YOLO、calibration 仍真实执行。
- 原有 `structure_slice_depth_contour` fallback 仍可用。
- 不因为 segmentation 失败而导致整体 pipeline 崩溃。

### 10.2 V2 成功

输出必须说明：

- 用了哪个 segmentation 模型。
- 哪些 layout surfaces 被识别。
- person anchor 如何确定 slice。
- width 从哪到哪。
- height 从哪到哪。
- visible depth 沿哪个方向计算。
- 是否使用 measurement hints。
- 是否使用 boundary refinement。

### 10.3 V2 失败

必须明确失败原因，例如：

- `layout_surface_missing`
- `floor_mask_not_connected_to_anchor`
- `left_right_wall_assignment_uncertain`
- `layout_plane_fit_low_inlier_ratio`
- `layout_axis_uncertain`
- `spatial_slice_boundary_uncertain`

不能输出看似精确但没有证据的宽高。

## 11. 第一版实现边界

为了避免过度实现，第一版建议只做：

1. 新增 segmentation runner。
2. 输出语义 mask 和 debug 图。
3. 将 mask 归一化为 floor / ceiling / wall candidates。
4. 用 person bottom-center 建立 2D/3D 混合 slice 诊断。
5. 尝试基于 mask boundary + metric depth 给 width/height endpoints。
6. 失败时诚实 fallback。

第一版暂不做：

- 复杂自然语言解析。
- 多帧 SLAM。
- 完整 room layout 模型训练。
- SAM 交互式修正。
- DeepLSD 全量接入。
- 对 `full_length` 做无根据估计。

## 12. 待决策问题

实施前需要确认：

- 第一版 segmentation 模型使用 SegFormer-B0、B1 还是更大版本。
- 是否可以下载并缓存模型权重。
- 输出 mask 是否保存为 PNG、NPY、JSON polygon，或三者都保存。
- 是否将 V2 默认开启，还是先通过 `--use-semantic-layout` 控制。
- 如果 V2 默认开启，失败 fallback 是否应只给 warning，不改变原有输出。
- 是否需要手动 hint 支持用户标注“这条是左墙/右墙/地面边界”。

建议默认策略：

```text
V2 实验阶段先用显式参数开启。
等真实测试稳定后，再改为默认开启。
```

## 13. 与现有 skill 的关系

当前 `SKILL.md` 描述的真实链路仍然有效：

```text
Depth Anything -> YOLO -> calibration -> dimensions
```

V2 不是替换这些阶段，而是在 calibration 之后、dimensions 之前新增：

```text
semantic layout -> spatial slice -> boundary endpoints
```

如果 V2 失败，系统必须回到当前已有路径，且输出明确 warning。

最终目标是让 `dimensions` 不再只是一个统计深度切片，而是能解释为：

```text
在 person anchor 所在位置，
基于 floor / ceiling / wall 语义面和 metric depth，
计算出的可解释空间截面尺寸。
```
