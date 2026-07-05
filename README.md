# Space Spatial Constraint

这是一个面向毕业设计的空间约束提取项目。目标不是从单张图像中宣称得到绝对真实的建筑尺寸，而是把图像证据转换成可审计的空间约束 JSON：相对深度、检测锚点、尺度标定、结构线证据、估计宽高和可见深度都需要有模型输出和 artifact 支撑。

项目当前重点在 `中期后进展/space-spatial-constraints`。它以一个主入口脚本串起 Depth Anything V2、YOLO、可选实测提示和结构线推理，最终生成可供建模或空间理解流程继续使用的约束结果。

## Project Background

毕业设计的问题背景是：给定机场、走廊、室内大厅等透视图像，如何从视觉线索中提取“空间可用尺寸”和“结构边界”，让后续系统不只依赖主观描述或手工标注。

早期难点有三个：

- 单张图像的 Depth Anything 输出是相对深度，不能直接等价于米制距离。
- YOLO 可以检测人物、座椅、标牌等物体，但这些检测必须被转成可靠的尺度锚点，不能手写假参考点。
- 图像里的强边缘不等于真实空间结构线。灯带、玻璃、标牌、座椅和纹理都会干扰墙地线、墙顶线和走廊消失方向。

因此项目逐步形成了一个保守原则：每一步都必须留下证据；失败时报告失败原因；不能把旧 artifact、手绘线或伪造检测结果当成真实运行成功。

## Current Pipeline

核心自动流程：

```text
input image
-> Depth Anything V2 relative depth
-> YOLO / YOLO-World anchor detection
-> adaptive anchor curation
-> metric depth calibration
-> optional measurement_hints.v1
-> semantic-depth VP structure-line fitting
-> person bottom-center projective anchor slice
-> spatial_constraints.json
```

用户侧主要运行一个入口：

```bash
cd 中期后进展/space-spatial-constraints
python scripts/extract_spatial_constraints_auto.py \
  --image ../test_cases/用户附件.png \
  --output-dir ../test_cases/example_run \
  --space-type airport_corridor \
  --fx 6057 \
  --fy 6057 \
  --structure-frame-method auto \
  --semantic-long-side 1024
```

实现上不是一个巨型 Python 文件，而是一个主入口加多个职责清晰的模块：

- `scripts/extract_spatial_constraints_auto.py`: 自动流水线主入口。
- `scripts/depth_anything_runner.py`: 运行本地 Depth Anything V2，输出 `depth_raw.npy` 和 `depth_vis.png`。
- `scripts/yolo_anchor_detector.py`: 运行 YOLO / YOLO-World，输出检测框、原始检测和规范化 anchor references。
- `scripts/extract_spatial_constraints.py`: 使用深度、锚点和相机参数做标定与尺寸估计。
- `scripts/measurement_hints.py`: 把用户给出的实测线索作为可选、可拒绝的额外约束。
- `scripts/semantic_depth_vp_fitter.py`: 结合语义分割、深度曲率、遮挡排除和消失点约束拟合空间结构线。

## Iteration Timeline

### 1. Baseline Skill And Manual References

项目最早建立了 `space-spatial-constraints` skill 结构，定义输入图像、相对深度、手工 reference JSON 和输出 schema。这个阶段验证了“把参考点和深度转换成空间约束 JSON”的基本可行性，但还没有完成真正自动化。

对应 Git 基线：`Initial baseline for space spatial constraints skill`。

### 2. Automatic Depth Anything + YOLO Foundation

随后项目从手工 reference 过渡到自动模型链路：

- 新增 Depth Anything V2 wrapper。
- 新增 YOLO anchor detector。
- 新增 `extract_spatial_constraints_auto.py` 串联深度、检测和空间约束计算。
- 文档更新为优先使用自动流水线，手工 references 只作为 fallback。

这一阶段解决了“必须真实调用 YOLO 和 Depth Anything”的方向问题，但早期验证还不完整，主要问题集中在本机 Python 环境、OpenCV/Pillow/Ultralytics 动态库和 heavy import 上。

### 3. Real End-To-End Validation And Repair

之后完成了真实端到端验证，并修复两个关键问题：

- Depth Anything 的 `torchvision` shim 会干扰同进程 YOLO，修复为优先使用真实 `torchvision.transforms`。
- 自动流水线没有预创建 `depth/`、`detections/`、`references/`、`results/` 目录，导致 contour CSV 写入失败，修复为阶段开始前创建目录。

验证证据包括：

- Depth Anything 在测试图上输出非恒定 `depth_raw.npy` 和 `depth_vis.png`。
- YOLO 在同一图像上输出 `yolo_raw_detections.json` 和 `yolo_detection_boxes.png`。
- 自动入口输出 `spatial_constraints.json`，并包含 `success=true`、标定结果和估计 dimensions。

这一阶段确立了项目的证明标准：只看 artifact 链，不看口头声明。

### 4. Adaptive Anchors And Measurement Hints

后续加入了两类增强：

- Anchor curation: 从 YOLO/YOLO-World 的原始检测中选择更适合标定的少量锚点，拒绝过小、重复、裁切、角度不可靠或缺少尺寸来源的候选。
- `measurement_hints.v1`: 用户可以给出真实测量信息，例如点距离、物体高度、物体宽度、空间高度或线段长度。

这一阶段的重要约束是：measurement hints 只能作为可选、可审计的补充，不能替代 YOLO 或 Depth Anything。没有 hints 时，原自动流程必须保持不变。

### 5. Progress Audit And MVP Evidence

中期进展审计时，项目已经具备一个可运行 MVP 证据链：

```text
Depth Anything V2
-> YOLO anchors
-> calibration
-> spatial constraints JSON
-> depth / detection / references / results artifacts
```

本地已有验证目录 `中期后进展/test_cases/mvp_validation/auto_run`，其中包含成功的自动运行结果、非恒定深度图、YOLO references 和最终 constraints JSON。该证据说明 MVP 路径可行，但不等于每次 README 更新都重新跑了一遍模型。

### 6. Plane-First And Semantic Boundary Research

为了逼近用户标注图里的红色空间边界，项目开始从“普通图像线段”转向“语义和几何优先”的结构线方案。

调研和尝试包括：

- GeoCalib: 用于单图相机内参和重力方向估计。
- ZeroPlane / PlaneRecTR / SRW-Net 等平面或 wireframe 路线。
- DeepLSD: 更适合在语义边界附近做精修，而不是全图无约束找线。
- SegFormer-B1 ADE20K: 用于 floor / wall / ceiling 等语义面候选。

阶段结论是：全图 LSD/Hough 会产生大量非结构线，不能直接代表墙地线或墙顶线。更合理的方向是先找语义面，再在语义边界带中结合深度、消失点和局部线段证据。

### 7. Semantic-Depth VP Structure Lines

最新阶段在 `codex/semantic-depth-vp-integration` 分支上接入了 semantic-depth VP 结构线模块：

- SegFormer-B1 ADE20K 默认使用 `--long-side 1024`。
- 结合语义概率、Depth Anything 深度曲率、person/clutter exclusion mask 和 weighted line fitting。
- 使用共享 vanishing point gate 检查四条结构边界。
- 只有四条线、VP 和质量门通过时，才允许写入 `dimensions.method = semantic_depth_vp_projective_anchor_slice`。

当前 1024 阶段记录显示四条边界可被接受，但左侧 floor-wall 仍是弱边界，因此尺寸置信度需要保守处理。

### 8. Projective Person Anchor Slice

最近一次集成修正了蓝色空间切面的构造方式。早期版本曾把 anchor depth 转为 3D 后再正交化矩形，容易破坏“蓝色角点必须落在红色结构线交点上”的目标约束。

当前方案改为：

- 以 YOLO person bbox bottom-center 作为地面接触点。
- 经过脚底中心作图像水平 bottom edge。
- bottom edge 与左右 floor-wall 延长线求交得到 floor corners。
- 竖直投影边界与 ceiling-wall 延长线求交得到 ceiling corners。
- 再估计这些角点的局部 3D 坐标、width 和 height。

这使蓝色切面先满足图像几何约束，再进行 3D 尺寸估计。`visible_depth` 仍保守沿用 depth-slice fallback，并明确不是完整走廊长度。

## Validation Artifacts

一个可信运行通常至少应包含：

```text
depth/depth_raw.npy
depth/depth_vis.png
detections/yolo_raw_detections.json
detections/yolo_detection_boxes.png
references/references_yolo.json
results/spatial_constraints.json
results/spatial_constraints.contour.csv
```

对于 semantic-depth VP 阶段，还会关注：

```text
semantic_layout overlay
semantic_depth_vp_structure_frame
structure lines accepted / rejected
vanishing point quality gate
person anchor slice overlay
validation_summary.json
```

项目中的重要文档：

- `中期后进展/space-spatial-constraints/SKILL.md`
- `中期后进展/space-spatial-constraints/references/workflow.md`
- `中期后进展/space-spatial-constraints/references/schema.md`
- `中期后进展/space-spatial-constraints/references/mvp_validation_runbook.md`
- `中期后进展/space-spatial-constraints/references/spatial_slice_target_reference.md`
- `中期后进展/space-spatial-constraints/references/semantic_depth_vp_1024_record.md`

## Current Limitations

- 输出是估计空间约束，不是建筑测绘级真值。
- `visible_depth` 表示图像中可见深度，不代表完整房间或走廊长度。
- 语义结构线目前主要在机场图上验证，仍需要更多普通室内、开放大厅、玻璃墙、多遮挡和失败样例。
- 左侧 floor-wall 等弱边界会影响 width/height 置信度，不能无条件高置信输出。
- 模型权重、虚拟环境、大体积 test artifacts 不适合作为核心源码提交，应通过说明文档和可复现实验路径管理。

## Next Steps

- 扩展 8 到 12 张多场景验证集，覆盖机场、走廊、开放大厅、普通室内和失败场景。
- 建立结构线阈值表，记录 VP residual、line support、inliers、span、dimension method 和 warnings。
- 完善论文实验章节，解释为什么 depth-only 不够、为什么全图 Hough/LSD 不可靠、为什么 1024 是当前 SegFormer 默认分辨率。
- 继续把 semantic-depth VP 输出和最终 `spatial_constraints.json` schema 对齐，让每条尺寸都能追溯到对应模型证据。
- 增加更清晰的 artifact 展示页或 demo，让非技术读者能直接看到红色结构线、绿色 person anchor 和蓝色空间切面之间的关系。

## Repository Status

当前 README 总结的是截至 2026-07-05 的本地项目进展与历史对话脉络。项目已具备真实 Depth Anything + YOLO 自动流水线和阶段性 semantic-depth VP 集成，但仍应按研究型 MVP 对待：可以展示方法闭环和 artifact 证据，不能把单图实验结果包装成泛化稳定的产品级测量系统。
