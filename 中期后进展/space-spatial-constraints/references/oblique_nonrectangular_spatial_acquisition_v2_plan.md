# 斜视与非矩形空间采集 V2 详细方案

## 1. 目标

把当前 Skill 从：

```text
图片
-> 找四条边
-> 估计一个宽 × 高 × 深的矩形空间
```

升级为：

```text
1–5 张图片 + 可选实测/相机信息
-> 多个相机假设
-> 每张图的观测证据
-> 分片平面与平面交线
-> 开放或闭合的空间拓扑
-> 任意边数的地面轮廓候选
-> Top-K Rhino 几何初值
```

V2 的核心不是“任何图片都算出一个尺寸”，而是：

1. 斜拍时不再依赖正视矩形切面。
2. L 形、梯形、多折面空间不再被强制变成矩形盒子。
3. 看不见的边界保持未知，不自动镜像或补齐。
4. 观测、推断、默认值和可靠程度始终分开。
5. Rhino 接收的是可编辑的平面拓扑，而不只是三个尺寸。

## 2. 支持范围

### 2.1 V2 重点支持

- 正视或斜视的矩形空间。
- 走廊、候机厅、大堂、交通空间。
- L 形、梯形、转折空间。
- 墙地顶由若干平面组成的分片平面空间。
- 一张图只看到局部边界的开放空间。
- 1–5 张存在或不存在重叠关系的图片。
- 大面积玻璃、家具和人物遮挡，但结果允许降级。

### 2.2 暂不承诺

- 大面积曲面作为主体的空间。
- 自由形态建筑、洞穴、连续双曲面。
- 仅凭一张无尺度图片得到测绘级米制精度。
- 被完全遮挡或完全没有拍到的边界。
- 没有任何纹理、线条或语义面的纯白空间。

这些情况可以输出局部证据或 `unsupported_curved_geometry`，但不能伪造完整几何。

## 3. 核心设计原则

### 3.1 不再把 `width/height/depth` 当作主数据

主数据改为：

```text
plane_nodes
intersection_edges
surface_regions
floor_polygon_candidates
cross_sections
open_boundaries
visibility_frustums
```

`width/height/depth` 只作为某一截面或候选模型的摘要。

### 3.2 每条几何都带可观测状态

统一使用：

```text
observed        图片中有直接证据
cross_view      多图共同验证
inferred        根据已观察几何推断
bounded_default Rhino 搜索所需的边界默认值
unavailable     没有足够证据
```

`inferred` 和 `bounded_default` 不能升级成 `observed`。

### 3.3 相机与空间几何联合求解

不能先假定 65° FOV，再把所有平面建立在该相机上。V2 同时保留多个相机候选，并比较每个相机下的平面和拓扑解释能力。

### 3.4 不要求所有空间闭合

允许：

- 只有地面和顶面。
- 只有单侧墙。
- 平面图只有三条边，另一侧是开放边界。
- 多个互不连通的局部空间片段。

### 3.5 质量门优先于综合分数

综合得分不能覆盖以下硬条件：

- 无尺度证据不能发布强米制模型。
- 只有一组 VP 不能发布完整 Manhattan frame。
- 没有两侧平面不能发布完整宽度。
- 不可见边界不能标成 observed。
- 玻璃分割为 0 不能解释为现场没有玻璃。

## 4. V2 输出结构

保留现有 V1 artifact，不删除字段。新增并列输出：

```text
spatial-acquisition-run/
├── spatial_acquisition_manifest.json
├── capture_manifest.json
├── camera_evidence.json
├── semantic_surfaces.json
├── depth_evidence.json
├── line_junction_evidence.json
├── vanishing_frame.json
├── plane_evidence.json
├── spatial_topology.json
├── scale_anchor_evidence.json
├── reconstruction_seeds.json
├── quality_report.json
├── spatial_layout_hypotheses.v2.json
├── cross_section_evidence.v2.json
└── artifacts/
```

### 4.1 `spatial_layout_hypotheses.v2`

建议核心结构：

```json
{
  "schema_version": "spatial_layout_hypotheses.v2",
  "geometry_type": "piecewise_planar",
  "coordinate_system": "acquisition_frame",
  "unit": "relative",
  "hypotheses": [
    {
      "hypothesis_id": "layout-01",
      "rank": 1,
      "camera_hypothesis_ids": ["view-01-camera-vp-fov-02"],
      "plane_node_ids": [
        "floor-01",
        "ceiling-01",
        "lateral-01"
      ],
      "intersection_edge_ids": [
        "floor-lateral-01"
      ],
      "floor_polygon": {
        "status": "partial",
        "vertices": [],
        "open_boundary_ids": ["open-right-01"]
      },
      "cross_section_ids": ["section-01", "section-02"],
      "observed_ratio": 0.62,
      "inferred_ratio": 0.08,
      "default_ratio": 0.30,
      "confidence": 0.48,
      "status": "partial",
      "warnings": []
    }
  ]
}
```

### 4.2 平面节点

每个平面保存：

```json
{
  "plane_id": "lateral-01",
  "role": "wall_or_glass",
  "normal": [0.98, 0.08, 0.02],
  "offset": -1.42,
  "unit": "relative",
  "observation_status": "observed",
  "support_image_ids": ["view-01", "view-02"],
  "support_region_ids": ["region-12", "region-24"],
  "support_line_ids": ["line-31", "line-46"],
  "inlier_ratio": 0.71,
  "angular_uncertainty_degrees": 4.2,
  "offset_interval": [-1.55, -1.31],
  "confidence": 0.66
}
```

### 4.3 平面交线

```json
{
  "intersection_edge_id": "floor-lateral-01",
  "plane_ids": ["floor-01", "lateral-01"],
  "line_3d": {
    "point": [0.0, 1.2, 0.0],
    "direction": [0.0, 1.0, 0.0]
  },
  "visible_segments": [],
  "occluded_segments": [],
  "observation_status": "observed",
  "source_evidence_ids": []
}
```

### 4.4 任意边数地面轮廓

```json
{
  "floor_polygon_id": "floor-polygon-01",
  "geometry_type": "open_partial",
  "vertices": [
    {"vertex_id": "v1", "point": [0.0, 0.0, 0.0], "status": "observed"},
    {"vertex_id": "v2", "point": [4.2, 0.0, 0.0], "status": "observed"},
    {"vertex_id": "v3", "point": [4.2, 8.0, 0.0], "status": "inferred"}
  ],
  "edges": [
    {"from": "v1", "to": "v2", "status": "observed"},
    {"from": "v2", "to": "v3", "status": "observed"}
  ],
  "closed": false,
  "open_boundary_ids": ["open-left-01"]
}
```

## 5. 完整算法流程

## 5.1 阶段 A：图片接入与分组

输入 1–5 张图片，每张图片先独立处理。

步骤：

1. 校验 SHA-256、格式和解码。
2. 按 EXIF orientation 归一化。
3. 读取焦距、35mm 等效焦距、设备型号和拍摄时间。
4. 感知模糊、曝光、分辨率和裁切风险。
5. 多图时计算图像对重叠关系。
6. 将图片分成若干 `view_group`。

多张图不是必须强行融合：

```text
有足够重叠和视差 -> 同一 3D view group
只有重叠没有视差 -> 旋转/外观辅助组
不重叠 -> 独立证据组
重复图 -> duplicate，不参与 3D
```

新增拍摄质量报告：

```json
{
  "overlap_status": "partial",
  "parallax_status": "unavailable",
  "blur_score": 0.18,
  "exposure_status": "passed",
  "recommended_recapture": "move_left_keep_60_percent_overlap"
}
```

## 5.2 阶段 B：相机候选

对每张图生成 3–8 个相机候选，而不是只保留一个。

优先级：

1. 用户提供相机标定。
2. EXIF 焦距与传感器信息。
3. 三组正交 VP。
4. 两组 VP + 垂直方向。
5. 单 VP + EXIF。
6. 单 VP + 多个 FOV 候选。
7. 无 VP 时使用有界 FOV 候选。

无可靠数据时，不只用 65°，而是生成例如：

```text
45° / 55° / 65° / 75° / 85°
```

每个候选记录：

- `fx/fy/cx/cy`
- 畸变状态
- roll/pitch/yaw
- 来源
- VP 残差
- 重力一致性
- 平面解释分数
- 不确定区间

### 相机候选评分

```text
camera_score =
  0.25 × VP 一致性
+ 0.20 × 垂直线一致性
+ 0.20 × 地面/顶面法向一致性
+ 0.15 × 结构边界重投影
+ 0.10 × 深度平面残差
+ 0.10 × EXIF/标定先验
```

没有 EXIF 或标定时，相机状态最高为 `partial`。

## 5.3 阶段 C：观测证据

### 语义面

继续使用 SegFormer，但增加：

- 多尺度推理。
- 原图与水平翻转的一致性检查。
- 每像素类别不确定性。
- 家具、人物、座椅、标识和灯具 exclusion mask。
- 不把 wall 自动分成 left/right。

目标类别：

```text
floor
ceiling
wall
glass_plane
beam
column
opening
occluder
unknown_structure
```

### 深度

Depth Anything 仍输出相对深度。

增加不确定性估计：

1. 原始尺度推理。
2. 缩放输入推理。
3. 翻转输入推理。
4. 比较三次结果的相对排序与局部方差。

输出：

```text
relative_depth
depth_uncertainty
invalid_or_unstable_mask
glass_reflection_risk_mask
```

平面拟合时使用：

```text
weight = semantic_confidence × depth_stability × non_occlusion
```

### 结构线

候选来源：

- 语义接触边界。
- 深度折线。
- OpenCV LSD。
- DeepLSD。
- 多视图重复出现的线。

每条线先分类：

```text
surface_contact
plane_intersection
facade_mullion
ceiling_seam
lighting_strip
furniture_edge
unknown
```

只有 `surface_contact` 和 `plane_intersection` 可以直接定义空间拓扑。

幕墙框、灯带等重复线可以帮助估计 VP，但不能单独闭合房间。

## 5.4 阶段 D：多视图几何

复用现有经典几何链路：

```text
SIFT/ORB
-> 双向 ratio match
-> Fundamental/Essential/Homography
-> cheirality
-> parallax
-> view graph
-> recoverPose
-> triangulation
-> PnP
-> bundle adjustment
```

增加：

1. 轨迹必须跨至少两图。
2. 玻璃和反射区域的匹配降低权重。
3. 动态人物和座椅区域不进入位姿主目标。
4. 每个相机候选都与多视图位姿联合打分。
5. 输出 camera pose covariance 或 bootstrap 区间。

只有已知相机基线或真实测量时，多视图尺度才能升级为米。

## 5.5 阶段 E：平面候选

不要只在整个语义 connected component 上拟合一个平面。

改为：

1. 在语义区域内计算局部深度法向。
2. 按法向、深度连续性和图像连接关系区域生长。
3. 每个区域独立 RANSAC。
4. 小平面按法向、offset、交界线和多图重投影合并。
5. 同一语义区域允许存在多个不同平面。

例如 L 形墙体应得到：

```text
wall-plane-01
wall-plane-02
```

而不是一个平均墙面。

### 平面通过条件

一个平面必须同时评估：

- 最小图像面积。
- 最小空间分布范围。
- RANSAC inlier ratio。
- 深度残差。
- 法向不确定性。
- 语义纯度。
- 接触边界支持。
- exclusion 覆盖率。
- 与重力或其他平面的关系。
- 多图重投影一致性。

单图相对深度平面最高为 `partial`；跨图验证后才可能 `passed`。

## 5.6 阶段 F：非矩形拓扑

### 平面排列

对所有通过质量门的平面计算：

- 平行关系。
- 正交关系。
- 非正交夹角。
- 两平面交线。
- 三平面交点。
- 可见交线与遮挡段。
- 平面之间的前后关系。

不要假设所有墙互相正交。

### 地面轮廓

地面与各侧向平面的交线投影到地面坐标系，形成边界候选。

使用图搜索构造：

- 闭合多边形。
- 开放折线。
- L 形。
- 梯形。
- 多候选轮廓。

候选评分：

```text
layout_score =
  0.25 × 平面证据
+ 0.20 × 交线证据
+ 0.15 × 语义边界覆盖
+ 0.15 × 深度顺序一致性
+ 0.10 × 相机重投影
+ 0.10 × 多图一致性
+ 0.05 × 最小推断原则
```

“最小推断原则”用于惩罚大量不可见补面。

### 空间类型

输出：

```text
rectangular_box
corridor
l_shaped
polygonal_piecewise_planar
open_partial
non_manhattan
unsupported_curved_geometry
unavailable
```

分类本身也有状态和置信度。

## 5.7 阶段 G：尺度

尺度等级保持：

```text
L1 用户实测/标尺/二维码
L2 已知基线的多视图几何
L3 已验证建筑构件
L4 EXIF + 相机高度
L5 人物/座椅/模型先验
```

增加硬规则：

- 只有单一类别锚点时，置信度封顶。
- `scale_factor≈0` 为退化校准。
- 锚点位于远处或像素高度过小时拒绝。
- 多锚点必须有空间分布和 leave-one-out 稳定性。
- L3–L5 不能发布 `DimensionedModel`。

V2 的尺度作用于整个平面拓扑，不再只缩放一个盒子。

## 5.8 阶段 H：Top-K 联合候选

Top-K 不再是：

```text
宽一点 / 中等 / 窄一点
```

而是联合候选：

```text
camera hypothesis
+ plane subset
+ plane role assignment
+ plane topology
+ floor polygon
+ scale hypothesis
```

示例：

```text
候选 1：单侧开放走廊
候选 2：L 形转折空间
候选 3：右侧玻璃面 + 远端开放边界
```

每个候选必须记录与其他候选的差异原因。

## 5.9 阶段 I：低成本投影筛选

进入 Rhino 前，先用 Python/OpenCV 做一次便宜筛选：

1. 将 3D 平面、交线和轮廓投影回原图。
2. 比较：
   - 语义 mask IoU。
   - 结构边界距离。
   - VP 方向误差。
   - 深度前后顺序。
   - 遮挡关系。
3. 去掉明显不一致候选。
4. 只把 Top 1–3 送入 Rhino。

这一步避免把所有组合都交给真实 Rhino Loop。

## 5.10 阶段 J：Rhino 搜索

Rhino 输入不再只是：

```text
width
height
depth
```

而是：

```text
planes
polygon edges
open boundaries
camera
scale
parameter intervals
evidence weights
```

搜索规则：

```text
passed       ±10%
partial      ±30%
unavailable  不锁定
```

拓扑变量需要离散搜索：

- 是否存在某侧墙。
- 某两平面是否属于同一面。
- 远端是墙还是开放边界。
- 是否存在 L 形转折。

Rhino 每轮只调整当前候选允许变化的参数，不能修改 observed evidence。

## 6. 质量门

## G0–G9 保留

继续保留 V1 的完整性、相机、语义、深度、线、VP、平面、尺度和 seed gate。

## 新增 G10–G13

### G10 相机-平面联合一致性

- 地面与重力关系合理。
- 顶面与地面关系有证据。
- 相机候选变化不会导致平面结果完全失稳。
- 单图 assumed-FOV 结果不得标记 passed。

### G11 平面排列

- 每条交线绑定两个通过 gate 的平面。
- 三平面交点残差可解释。
- 不同法向平面不能被错误合并。
- 同一平面重复观测不能被误认为两侧墙。

### G12 轮廓和闭合

- 闭合轮廓的每条边都有证据状态。
- `closed=true` 不能依赖纯默认边界。
- 开放空间必须保留 `open_boundaries`。
- 非矩形轮廓不降维成单一 width。

### G13 Rhino seed

- 每个 Rhino 面绑定 plane ID。
- 每个顶点绑定交线或推断规则。
- Seed 之间不是单纯数值缩放。
- observed/inferred/default 比例明确。

## 7. 测试集方案

## 7.1 测试类别

至少建立：

```text
A 正视矩形控制组
B 斜视矩形空间
C 单侧墙缺失
D L 形空间
E 梯形/非正交空间
F 玻璃幕墙
G 反射地面
H 家具重遮挡
I 3–5 张多视图
J 曲面负例
```

当前可纳入：

- 现有机场走廊图：A/B/F/H。
- 用户 lounge 图：B/C/F/H。
- 用户 D12 图：B/F/G/H。

还缺：

- 有真实尺寸的 L 形空间。
- 非正交梯形空间。
- 同一空间 3–5 张多视图。
- 曲面负例。

## 7.2 标注

每个场景分三层：

### 图片级

- EXIF。
- 同场景组。
- 拍摄顺序。
- 模糊、曝光、反射和玻璃标签。

### 2D 级

- floor/wall/ceiling/glass mask。
- 结构边界。
- VP 支持线。
- 关键 junction。
- 遮挡区域。

### 3D/实测级

- 至少一个尺度。
- 相机位置或基线。
- 主要平面法向。
- 地面轮廓。
- 墙地顶交线。

无法标注的字段必须 `unavailable`。

## 7.3 无真值测试

没有尺寸时只能验证：

- 输出完整性。
- 重复运行确定性。
- 不强制闭合。
- 不生成强米制模型。
- 不把单 VP 当完整相机。
- 不把玻璃 0 像素当不存在玻璃。
- observed/inferred/default 状态正确。

## 7.4 有真值测试

目标阈值先作为 provisional：

```text
多图相机旋转中位误差        <= 5°
单图相机旋转中位误差        <= 10°
平面法向中位误差            <= 8°
地面轮廓顶点误差            <= 空间对角线 5%
L1/L2 尺度尺寸误差          <= 10%
尺寸区间真值覆盖率          >= 90%
错误闭合率                  = 0
错误 DimensionedModel 比例 = 0
```

## 7.5 Rhino A/B

同一输入比较：

```text
Baseline：V1 矩形宽高深 seed
Candidate：V2 平面拓扑 Top-K seed
```

验收目标：

- 中位初始 objective 降低至少 20%。
- 达到首次 accepted 的迭代数降低至少 25%。
- 固定预算最终 objective 不劣于 V1。
- 正视矩形控制组不回归。
- 非矩形空间不被错误闭合。

未达到时保留 V1，不替换默认主路径。

## 8. 分阶段实施

## Phase 0：冻结基线

目标：

- 保留当前 V1。
- 固定现有机场图结果。
- 补齐两张用户图片的原始文件和 SHA-256。

文件：

- `VALIDATION.md`
- `test_sets/user_oblique_spaces_20260902/`
- `scripts/test_*.py`

完成条件：

- 现有 108 项测试继续通过。
- V1 manifest 可确定性重放。
- 用户测试图完成真实文件绑定。

## Phase 1：数据契约

新增：

- `references/schemas/spatial_layout_hypotheses.v2.schema.json`
- `references/schemas/cross_section_evidence.v2.schema.json`
- `references/oblique_nonrectangular_quality_gates_v2.md`
- `scripts/layout_contracts.py`
- `scripts/test_layout_contracts.py`

完成条件：

- 支持任意数量平面和任意边数轮廓。
- 每条几何有 evidence IDs 与 observation status。
- 不删除 V1 artifact。

## Phase 2：相机候选

修改：

- `scripts/camera_geometry.py`
- `scripts/line_junction_evidence.py`

新增：

- `scripts/camera_hypothesis_search.py`
- `scripts/test_camera_hypothesis_search.py`

完成条件：

- 无 EXIF 时产生多个有界 FOV 候选。
- 两/三 VP 可恢复姿态。
- 单 VP 不产生完整 Manhattan frame。
- 每个候选有评分和区间。

## Phase 3：不确定性与平面

修改：

- `scripts/acquisition_evidence.py`
- `scripts/plane_topology.py`

新增：

- `scripts/depth_uncertainty.py`
- `scripts/plane_region_growing.py`
- `scripts/test_plane_region_growing.py`

完成条件：

- 同一 wall mask 可拆出多个平面。
- 玻璃/反射/家具区域降低权重。
- 平面法向正负号不影响距离。
- 单图平面保持 partial。

## Phase 4：平面排列与非矩形轮廓

新增：

- `scripts/plane_arrangement.py`
- `scripts/floor_polygon_hypotheses.py`
- `scripts/cross_section_builder.py`
- `scripts/test_plane_arrangement.py`
- `scripts/test_floor_polygon_hypotheses.py`

完成条件：

- 支持开放折线、矩形、L 形和任意多边形。
- 不可见边界不自动闭合。
- 输出多个拓扑候选。
- 每个顶点可追溯到平面交线。

## Phase 5：联合 Top-K

修改：

- `scripts/reconstruction_seeds.py`

新增：

- `scripts/layout_hypothesis_search.py`
- `scripts/cheap_projection_scorer.py`
- `scripts/test_layout_hypothesis_search.py`

完成条件：

- Top-K 至少在相机、平面子集或拓扑上有真实差异。
- 不再只是宽度乘系数。
- 每个候选有分项得分和差异说明。

## Phase 6：Rhino 接口

V2 只在上游稳定后修改下游。

Rhino adapter 需要支持：

- 任意平面。
- 任意边数 floor polygon。
- 开放边界。
- plane ID 与 object ID 映射。
- 拓扑离散变量。
- 每参数搜索区间。

完成条件：

- V1 与 V2 可并列 A/B。
- 不覆盖 V1 adapter。
- Rhino 输出可回写每条 plane/edge 的 residual。

## Phase 7：真实数据验收

依次执行：

1. 现有机场单图。
2. 用户 lounge 单图。
3. 用户 D12 单图。
4. L 形真值场景。
5. 非正交真值场景。
6. 3–5 图同场景。
7. Rhino A/B。

输出：

- 每场景 process images。
- 每场景 artifact bundle。
- V1/V2 字段对照。
- 定量指标。
- 失败原因。
- 是否允许成为默认路径。

## 9. 推荐开发顺序

最重要的顺序是：

```text
先改数据表达
-> 再改相机
-> 再改平面
-> 再做非矩形拓扑
-> 再做 Top-K
-> 最后接 Rhino
```

不要先继续调宽高公式。只要主输出仍然是单个
`width/height/depth`，非矩形空间就只能被压扁成错误盒子。

## 10. 最小可交付版本

第一轮不需要一次完成全部 V2。建议最小版本只完成：

1. 多 FOV 相机候选。
2. 同一语义区域拆多个平面。
3. 平面交线。
4. 开放地面折线。
5. `geometry_type=open_partial|piecewise_planar`。
6. Top-3 相机 + 平面子集候选。
7. Python 投影评分。

这一版已经能显著改善斜拍、单侧墙缺失和 L 形空间，同时不会立即修改 Rhino 下游。

## 11. 最终验收定义

V2 可以替代默认路径，必须同时满足：

1. 斜视图片不依赖水平人物切面。
2. 非矩形空间不被强制矩形化。
3. 没有尺度时不发布强米制模型。
4. 所有不可见边界保持 unavailable 或 inferred。
5. Top-K 是真正不同的空间拓扑候选。
6. 两张用户测试图都有完整过程图和失败解释。
7. 真实 L 形和多视图数据完成定量验证。
8. Rhino A/B 达到 objective 与迭代收益目标。
9. 正视矩形控制组无明显回归。
10. V1 产物和历史证据完整保留。
