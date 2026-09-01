# 空间切面目标效果基准

> 状态：需求基准，不是当前 V1 已经达到的输出效果。  
> 关联设计：[semantic_layout_spatial_slice_v2.md](semantic_layout_spatial_slice_v2.md)

![用户标注的空间切面目标图](assets/semantic_layout_target_reference.png)

## 图中标记的固定含义

- **红色**：真实空间结构边界线，而非任意图像强边缘。重点是墙-地、墙-顶、
  左右墙/立面边界，以及走廊或大厅的主消失方向。
- **绿色**：YOLO 检出的 person bbox。其 `bottom-center` 代表人物与地面的接触位置，
  是局部空间定位锚点。
- **蓝色**：经过该人物位置的三维空间横截面。在用户设定的“相机朝向与空间主方向
  对齐”情形下，展示层应拟合为标准矩形；左右边是该深度的左右空间边界，上下边是
  ceiling 与 floor。原始投影四边形须作为审计证据保留，不能因矩形化而被覆盖。

## 不可改变的目标链路

```text
语义分割：找出 floor / ceiling / wall 等空间面候选
-> DeepLSD + 消失点：仅在语义面交界附近筛选并修准红色空间边界线
-> metric depth + 平面拟合：确认边界所属的 3D 空间面与尺度
-> YOLO person bottom-center：定位人物所在的 3D 地面点
-> 该点的横截面与结构面求交：生成蓝色截面及 width / height / visible_depth
```

DeepLSD 不是全图无约束找线的主判断器：每次 V2 运行都应当**尝试**在语义边界带内
提取和消失点一致的线段；若候选线与语义面、深度平面或主方向不一致，则必须拒绝，
并明确记录 warning 和 fallback。没有可靠结构线时，系统可以回退到语义面+深度的边界，
但不得将普通 Hough 图像线段误称为红色空间结构线。

## V2 可验收的调试证据

每个 V2 真实运行应至少能保存以下可视化或对应 JSON evidence：

1. `semantic_layout.overlay.png`：floor/wall/ceiling mask。
2. `structure_boundary_candidates.png`：语义边界带内的 DeepLSD 候选、接受与拒绝原因。
3. `layout_axis_vanishing_point.png`：被采用的主方向/消失点证据。
4. `person_anchor_slice.png`：绿色 person anchor 与蓝色切面。
5. `spatial_surfaces_projection.png`：切面同 floor/ceiling/left_wall/right_wall 的交点。
6. `spatial_constraints.json`：每个端点的来源、置信度、warning 和 fallback reason。
7. `vertical_spatial_slice.rectified.png`：由原始投影四边形经单应变换得到的正视切片；
   必须同时记录矩形拟合状态，只有两侧 ceiling 证据一致时才可用于强尺寸估计。

当前 OpenCV Structure Frame V1 只是历史基线：它能生成线段候选，但尚不能满足图中红线
的语义要求。任何 V2 实现都应以本页图示和上述证据要求为准。
