# Core Project Memory

更新时间：2026-07-05

## Project Identity

这是一个毕业设计项目，核心目标是从机场、走廊、室内大厅等单张透视图像中提取可审计的空间约束，而不是直接宣称得到建筑测绘级真值。

当前主工作区：

```text
中期后进展/space-spatial-constraints
```

用户侧主入口：

```text
scripts/extract_spatial_constraints_auto.py
```

实现是“一个主入口 + 多个支撑模块”，不是一个巨型 Python 文件。

## Non-Negotiable Requirements

1. 真实运行优先。Depth Anything、YOLO、SegFormer、DeepLSD 或任何模型阶段都不能用手写结果冒充。
2. artifact 是证明标准。可信结果至少需要深度、检测、references、constraints JSON 和必要可视化。
3. 所有执行数据、测试结果、指标、artifact 数量和阶段结论都必须来自真实命令或真实文件。没有运行、没有看到文件、或无法验证时，必须明确说“未运行/未验证”，不能编造数据来生成结论。
4. 失败要如实报告。不要为了展示效果伪造成功；要指出失败阶段、错误、缺少的模型或不满足的质量门。
5. measurement hints 是可选补充。用户给实测数据时可以用；没给时必须沿用原本 Depth Anything + YOLO 流程。
6. hints 不替代模型证据。它们只能参与标定、校验或覆盖明确的高度等量，不能生成假的 YOLO 检测或假的深度。
7. 输出是估计空间约束，不是绝对真值。`visible_depth` 是图像可见深度，不是完整房间或走廊长度。
8. 不要把普通图像强边缘当空间结构线。灯带、玻璃、门框、标牌、座椅和纹理都可能是干扰。

## Meaning Of Spatial Slice

用户说的“切面”不是普通 2D 框，也不是随便画出的矩形。

本项目里的空间切面指：

```text
YOLO person bbox bottom-center
-> 人物脚底对应的地面接触点
-> 在该人物深度处生成一个三维空间横截面
-> 横截面左右边对应左右空间边界
-> 上下边对应 ceiling 与 floor
-> 用这个截面估计 width / height / visible_depth
```

颜色含义：

- 红色：真实空间结构边界线，重点是墙-地、墙-顶、左右墙或立面边界、走廊主消失方向。红线不是任意 Hough/LSD 强边缘。
- 绿色：YOLO 检出的 person bbox。`bottom-center` 代表人物与地面的接触位置。
- 蓝色：经过该人物位置的三维空间横截面投影。蓝色角点应由红色结构线或其合理延长线的交点约束，而不是随意正交化出来。

当前 projective slice 规则：

- 以 YOLO person bbox bottom-center 作为 ground contact anchor。
- bottom edge 经过脚底中心。
- floor corners 由 bottom edge 与左右 floor-wall 结构线延长线求交得到。
- ceiling corners 由竖直投影边界与左右 ceiling-wall 结构线延长线求交得到。
- 先满足图像几何约束，再估计 3D 坐标和尺寸。

## Preferred Technical Direction

当前方向不是全图找线，而是 semantic-depth VP：

```text
Depth Anything + YOLO
-> SegFormer floor/wall/ceiling semantic support
-> depth curvature
-> person/clutter exclusion
-> weighted line fitting
-> shared vanishing point gate
-> projective person anchor slice
```

DeepLSD / LSD / Hough 可以作为局部候选或诊断工具，但不应全图无约束决定红色空间线。

SegFormer-B1 ADE20K 当前默认 `--semantic-long-side 1024`。512 边界较粗，1536 容易放大局部纹理和玻璃/立面细节，当前不应默认认为更高分辨率更好。

## Known Evidence Standards

自动 pipeline 可信运行通常要有：

```text
depth/depth_raw.npy
depth/depth_vis.png
detections/yolo_raw_detections.json
detections/yolo_detection_boxes.png
references/references_yolo.json
results/spatial_constraints.json
results/spatial_constraints.contour.csv
```

semantic-depth VP 阶段还应关注：

```text
semantic_layout overlay
semantic_depth_vp_structure_frame
accepted/rejected structure lines
vanishing point quality gate
person anchor slice overlay
validation_summary.json
```

## Communication Preferences

- 用户希望项目梳理基于文件、git 历史、artifact 和真实验证，而不是泛泛总结。
- 用户不希望每次都重新解释已经讲过的核心概念；新会话应优先读取本目录。
- 对项目价值判断要直接：哪些已验证、哪些只是原型、哪些还需要更多样例。
- 对模型运行要诚实：如果跑不通，告诉用户哪里失败，而不是生成看起来成功的结果。
