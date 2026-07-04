# 空间面识别方法调研与技术选型

> 调研日期：2026-06-19  
> 状态：设计调研，不改变当前运行链路，不下载模型  
> 关联文档：[semantic_layout_spatial_slice_v2.md](semantic_layout_spatial_slice_v2.md)

## 1. 要解决的准确问题

本项目不是泛泛地把图片中的物体分出来，而是要对单张空间照片建立一个**可解释的局部空间参考系**：

1. 找出人物脚下的地面，以及人物所在深度附近的左墙、右墙、顶面等空间面。
2. 用人物 YOLO anchor 的脚底位置作为局部切面的定位点。
3. 在同一切面上明确宽度的左右端点、高度的上下端点，并和已有深度、标定、实测 hints 融合。
4. 每个端点都能追溯到模型 mask、深度平面或结构边界；证据不足时必须 fallback，不能输出伪精确数值。

这意味着“空间面识别”至少包含三个不同的问题：

| 子问题 | 需要的输出 | 语义分割能否单独完成 |
|---|---|---|
| 语义识别 | 像素是 floor / wall / ceiling / 非结构物 | 可以 |
| 同类面拆分 | 左墙与右墙都是 wall，需拆为不同表面 | 不可以，需要 depth plane clustering |
| 切面边界定位 | 人物深度处，切面与四个空间面的交点 | 不可以，需要相机几何、深度与平面拟合 |

因此，正确的目标不是寻找一个“万能分割模型”，而是选择一个稳定的语义面候选器，再由已有的 Depth Anything 和后处理完成几何推理。

## 2. 评价标准

候选方案按下列标准比较，而不是只看论文 leaderboard：

1. **语义契合度**：是否直接输出 `floor`、`wall`、`ceiling` 等类别。
2. **空间可用性**：mask 是否足够连续，能作为 RANSAC 平面拟合和切面求交的候选区域。
3. **机场/走廊鲁棒性**：能否在玻璃墙、反光地面、吊顶、标牌和人群存在时避免把大量非结构物当边界。
4. **部署可行性**：能否用 PyTorch + Transformers 接到当前 Python skill，而不引入一个难维护的大型训练框架。
5. **可解释性与 fallback**：能否保存类别 mask、置信度和过滤原因，失败时退回当前 `structure_slice_depth_contour`。
6. **计算成本**：本机目前可用的默认 Python 有 PyTorch 和 OpenCV，但没有 `transformers`，且未检测到可用 MPS；首版需要把 CPU 推理时间和检查点体积纳入考虑。

## 3. 方法族概览

### 3.1 闭集语义分割：最适合做主链路

输入 RGB，输出每个像素的固定类别，例如 ADE20K 的墙、地面、天花板、门、窗、玻璃等。

优点：类别稳定、可批量自动运行、输出正好适合作为深度平面拟合的候选点。  
缺点：同一类别内不会自动区分左墙和右墙；mask 边缘通常不是精确几何线。

这类方法应当是 V2 的**第一主模型**。

### 3.2 全景/实例/通用分割：能力更全，但不是当前必要条件

这类模型在语义分割外还能输出实例或全景分割。例如实例可将相邻但不同的物体拆开；全景分割把 thing 和 stuff 统一处理。

它们对“物体”更有帮助，但 `wall`、`floor`、`ceiling` 属于连续的 stuff 区域。对本项目最关键的“把同类 wall 拆为左右两个 3D 平面”，仍然要由深度与几何完成，模型本身并没有消除这一环。

### 3.3 提示式或开放词汇分割：适合作为人工辅助，不适合默认自动主链路

SAM/SAM2、Grounded-SAM、CLIPSeg 等可以根据点、框或文本返回 mask。它们的价值在于：当用户愿意标记某一面时，可以很快得到候选 mask。

问题是默认自动运行时，系统还得先可靠地知道该 prompt 指向哪一面；而 SAM 原生输出的是候选区域，不直接给出 `floor/wall/ceiling` 语义。文本分割也会受提示词和域偏移影响。因此它们不适合作为当前无人工交互 skill 的主判据。

### 3.4 单图平面分割/重建：几何上接近目标，但不适合替换现有链路

PlaneRCNN 一类方法直接预测每个平面实例、mask 和平面参数，在问题定义上很接近“左墙、右墙、地面、顶面”。

但它通常依赖专门训练数据、相机内参假设和独立模型栈；它检测的是“几何平面”，并不必然知道该平面是墙、地还是桌面/广告牌。对于当前项目，直接引入会同已有 Depth Anything 的深度、现有标定和 measurement hints 形成两套可能冲突的几何来源，且维护和验证成本高。

更合理的用法是：保留其“平面实例”思想，在**已有标定后的 metric depth**上，对语义 mask 内点做 RANSAC/鲁棒平面拟合。这既能分开同类墙面，也保持当前链路只有一个尺度真值来源。

### 3.5 室内布局估计：输入假设不匹配

HorizonNet 等 room-layout 方法直接预测墙-地、墙-顶和墙-墙边界，似乎与红色结构线目标非常接近。

但经典 HorizonNet 的输入是假设为单张 360 度全景图。当前 skill 面向普通透视照片，且机场大厅、长走廊和开放空间不满足典型封闭房间的 cuboid/layout 假设。因此不应直接作为本项目 V2 的基础模型。

### 3.6 传统结构线：只能做局部细化

当前 `Canny + HoughLinesP` 的失败并不意外：它会响应标牌、玻璃隔断、椅子、灯带等强边缘，却没有“这是空间表面边界”的语义。

DeepLSD/HAWP 可改善线段质量或 junction/wireframe 表达，但仍不能单独判断结构线属于墙、地还是非结构物。它们应该在已得到的 wall/floor/ceiling mask 边界附近，用于把粗 mask 边缘贴到真实图像边缘，而不是反过来主导空间面选择。

## 4. 主要候选模型比较

| 方案 | 输出与任务匹配 | 模型/工程成本 | 对本 skill 的判断 |
|---|---|---|---|
| **SegFormer ADE20K** | 直接语义分割；适合提取 floor/wall/ceiling 候选区 | 轻量 MLP decoder；可经 Hugging Face Transformers 使用 | **首选**：精度、体积、接入复杂度平衡最好 |
| **Mask2Former ADE20K** | 高质量通用分割，支持 semantic/instance/panoptic | Mask Transformer + Detectron2/复杂配置常见；更重 | 候选升级：只有 SegFormer 在目标照片上 mask 明显不足时再评估 |
| **OneFormer ADE20K** | 一个模型覆盖三种分割任务，任务 token 可切换 | 更大、更复杂；通用性超过当前需求 | 不推荐首版：能力冗余，不能替代后续平面拟合 |
| **UPerNet + ConvNeXt/Swin** | 传统强基线，语义 mask 质量好 | checkpoint、配置和推理栈通常比 SegFormer 繁重 | 可作为离线精度对照，不作为当前默认部署 |
| **PlaneRCNN/平面实例模型** | 直接给平面实例和参数，几何意义强 | 训练域、相机模型、模型栈与现有深度可能冲突 | 不作为主链路；借鉴其输出思想，用 depth 上拟合实现 |
| **SAM/SAM2 + prompt** | 可快速给用户指定区域做高质量 mask | 无原生空间语义；自动 prompt 难，模型通常较大 | 后续交互增强，不做无提示默认模式 |
| **CLIPSeg/开放词汇** | 可用文字请求 `floor`/`ceiling` | 文本歧义、区域一致性不稳定 | 只作为探索/人工备选 |
| **HorizonNet/room layout** | 直接输出房间布局边界 | 面向 360 全景和房间假设 | 当前普通透视照片不适合 |

### 4.1 SegFormer

SegFormer 是层级 Transformer encoder 加轻量 MLP decoder 的闭集语义分割模型。它有 B0 到 B5 多个尺度，论文明确强调其 decoder 简单、效率高，并给出 B4 为 64M 参数的例子。对本项目最重要的是，它能在 ADE20K 场景解析设置下直接输出结构面类别，而不需要新训练即可先验证。

对当前模型仓库的实际检查点体积已做过响应头核对：

| 检查点 | fp32 权重下载体积 | 首版定位 |
|---|---:|---|
| `segformer-b0-finetuned-ade-512-512` | 15.1 MB | 极快 smoke test；最适合先验证类别与输出格式 |
| `segformer-b1-finetuned-ade-512-512` | 54.9 MB | CPU 环境的低成本基线 |
| `segformer-b2-finetuned-ade-512-512` | 110.0 MB | **推荐的 V2 默认候选**：仍可控，通常比 B0/B1 更有空间细节余量 |

这里的“默认候选”不是未经验证地写死为默认运行模型。应先在真实测试照片集做 B0/B1/B2 的 A/B 对比，以结构面可用性而不是总 mIoU 决定最终默认尺度。

### 4.2 Mask2Former

Mask2Former 使用 masked attention，能统一处理 semantic、instance 和 panoptic 分割。论文在 ADE20K semantic segmentation 上报告了很强的结果，理论上可获得比轻量方案更精细的区域。

它不应作为当前第一选择，原因不是效果不好，而是：

1. 本项目不需要实例/全景任务；需要的是稳定的三类结构面候选。
2. 更重的 backbone 与常见 Detectron2/MMDetection 工程栈会增加环境和模型兼容性风险。
3. 更高的二维分割分数不等于更好的 3D 切面边界；最终结果仍受深度平面、相机几何和反光/玻璃干扰影响。

它是一个合理的第二阶段对照模型，而不是首版依赖。

### 4.3 OneFormer

OneFormer 在训练一次后可按 task token 执行 semantic、instance 或 panoptic 分割。这个设计很漂亮，但当前 skill 不需要在运行时动态切换三项任务。

与 Mask2Former 相同，它也不能解决“同为 wall 的多个三维平面要怎样拆开”的核心几何问题。为此承担更高推理和维护成本，不划算。

### 4.4 UPerNet + ConvNeXt/Swin 等强语义基线

这一类属于成熟的高性能场景解析路线。若以后要撰写论文实验，可以把它作为“比 SegFormer 更重的强语义基线”，用于比较结构面 mask 的质量。

不过它不提供当前 skill 所缺的特殊能力，工程上又更依赖模型配置体系。除非 B2 的真实场景验证明显不足，否则不建议先引入。

### 4.5 PlaneRCNN 及平面实例路线

PlaneRCNN 的输出形式最接近最终几何目标：每个 plane 有实例 mask 与平面参数。它适合被视为未来 V3 的研究对照，而不是现在直接采用：

1. 当前已有 Depth Anything + 用户尺度 hints，重复预测平面深度会导致尺度来源不清楚。
2. “检测到一块平面”不等于“它是墙/顶/地”，仍需语义解释。
3. 单图平面重建对内参、训练域和纹理条件较敏感；机场玻璃、反射与远处人群正是容易让平面边界不稳的区域。

V2 采用“语义 mask 限定候选点 + metric depth 拟合平面”的混合方式，会更容易审计、也更能和现有管线共享校准结果。

## 5. 推荐选型

### 结论：以 `SegFormer-B2 + ADE20K` 做 V2 主语义模型

推荐的不是“只跑一个 SegFormer 就算完成”，而是以下完整组合：

```text
RGB
  -> SegFormer-B2 ADE20K: floor / wall / ceiling semantic masks
  -> mask 清理与置信度检查
  -> 已标定 metric_depth 内的鲁棒平面拟合
  -> 将多个 wall connected components / planes 识别为 left / right / rear
  -> YOLO person bottom-center 投影到 floor plane
  -> 建立该 3D 点的横截面
  -> 与四个空间面求交，得到 width / height endpoints
  -> DeepLSD + 消失点在这些候选边界附近尝试细化，并拒绝不一致线段
  -> 输出 evidence、confidence、warnings 或 fallback
```

选择 B2 的理由：

1. **任务刚好匹配**：ADE20K 场景解析可以直接产生 V2 所需的语义面候选。
2. **体积可控**：权重约 110 MB，远低于很多通用/提示式大模型，也不会复制已有 Depth Anything 的职责。
3. **工程路径短**：只需要引入 `transformers`，不需要先接入 Detectron2、MMDetection 或单独训练框架。
4. **可缩放验证**：B0/B1/B2 checkpoint 规格一致，可在同一输出 schema 下 A/B 比较，选择真实图片上最可靠的模型。
5. **诚实 fallback 容易实现**：语义 mask 面积、连通性、置信度和 depth 平面残差都可量化，证据不足就回退到当前深度切片链路。

### 明确不建议的首版选择

- 不以 Hough/DeepLSD/HAWP 做主检测器：它们没有空间面语义。
- 不以 SAM/SAM2 或 Grounded-SAM 做无提示自动主模型：它们没有固定的 floor/wall/ceiling 标签和稳定的自动选择规则。
- 不以 PlaneRCNN 取代 Depth Anything + calibration：会同时引入第二套尺度与几何预测。
- 不以 HorizonNet 直接处理普通照片：输入投影和场景假设不对。

## 6. V2 应如何使用语义结果

### 6.1 只保留结构面候选

将分割类别归一化为：

```json
{
  "floor": ["floor", "carpet", "ground"],
  "ceiling": ["ceiling"],
  "wall": ["wall", "building", "glass_wall_if_supported"]
}
```

类别映射必须与选定 checkpoint 的 `id2label` 一起保存，不能凭字符串猜测。非结构类（person、chair、signboard、luggage、lamp）必须在面拟合前排除；可同时使用 YOLO bbox 作为动态物体遮罩。

### 6.2 用深度将同类 wall 拆为不同平面

一个 `wall` mask 可能同时覆盖左墙、右墙和远处后墙。处理方式：

1. 对 wall mask 做 connected-components，先按二维连通区域分开。
2. 对每个区域采样 metric depth，结合近似相机内参反投影成 3D 点。
3. 使用 RANSAC 拟合平面，按法向、深度范围和残差继续分裂。
4. 根据与人物脚下点、图像左右位置、可见性和法向方向，将平面标为 `left_wall`、`right_wall`、`rear_wall` 或 `unknown_wall`。

语义结果只负责告诉系统“这片像墙”；几何步骤负责证明“这片是人物左侧的那面墙”。

### 6.3 用人物建立切面

人物优先使用最高质量 person bbox 的 `bottom-center`。该像素必须同时满足：落入有效 floor mask、深度有效、拟合 floor plane 的残差足够低。否则输出 `person_anchor_not_on_reliable_floor`，而不是把人物随意投到某个平面。

在人物 3D 脚下点建立与空间主方向正交的横向切面：

- 与 left/right wall 求交：宽度端点。
- 与 floor/ceiling 求交：高度端点。
- 与主方向上的远端面或可见深度范围求交：visible depth 候选。

`space_height` hint 可以作为高度的软观测或对尺度的约束，不能伪造 ceiling mask；若它覆盖低置信度高度估计，必须记入 `calibration.sources` 和 warning。

## 7. 验证方案：先证伪，再接入默认路径

在任何默认启用前，先准备至少 10-20 张真实目标场景图片，包含机场走廊、室内大厅、玻璃墙、反光地面、多人遮挡、普通房间和失败场景。每张图人工画出：floor、ceiling、可见 left/right wall，以及人物切面真值边界的近似标注。

### 7.1 第一轮：仅比较分割模型

比较 B0、B1、B2，保存同尺寸的 overlay：

- `semantic_layout.mask.png`
- `semantic_layout.overlay.png`
- `semantic_layout.json`（类别面积、连通域数、平均/分位置信度）

验收不是“看起来颜色不错”，而是：

1. 人物脚下点落入 floor mask 的比例。
2. 目标深度附近是否能同时找到足够大的左/右墙候选和顶面候选。
3. 遮挡、反光和标牌是否大量侵蚀结构面。
4. B2 相比 B1 的提升是否足以抵消实际 CPU 延迟。

### 7.2 第二轮：语义 + depth 平面

固定表现最好的语义模型，验证：

1. floor、ceiling、left/right wall 的平面残差和内点比例。
2. 同类 wall 是否被正确拆成可解释的平面实例。
3. 人物切面的 width/height endpoints 是否落在人工标注的结构边界附近。
4. 失败时 warning 和 fallback 是否完整，而非返回带虚假高置信度的尺寸。

### 7.3 第三轮：与旧链路对比

每张图片并排记录：

| 指标 | 旧深度切片 | V2 语义布局切面 |
|---|---|---|
| `dimensions.method` | `structure_slice_depth_contour` | `semantic_layout_anchor_slice` 或 fallback |
| width / height / visible_depth | 数值及区间 | 数值及区间 |
| 端点证据 | depth contour | semantic mask + plane + optional line |
| confidence | 当前得分 | 各 surface 与切面得分 |
| warnings | 原有 warnings | 新增语义/几何 warnings |

只有当 V2 在目标照片上的端点解释性和失败行为都优于旧链路，才把 `--use-semantic-layout` 变为默认开启。

## 8. 对当前环境和工程的影响

本机当前默认 Python 已验证有 `torch 2.8.0` 和 `cv2`，但没有 `transformers`，且未检测到可用 MPS。第一版真正执行前需要：

1. 安装/锁定 `transformers` 及其最小依赖版本。
2. 下载一个经过审核的 ADE20K SegFormer checkpoint；下载动作应显式记录，不能临时在线隐式拉取。
3. 在 CPU 跑真实图片，记录端到端时间和内存；不要声称实时。
4. 保持 `Depth Anything -> YOLO -> calibration` 真实执行；语义阶段只新增证据，不能替代这些阶段。

若运行环境未来可用 MPS/CUDA，可再优化 device 选择；这不是首版正确性前提。

## 9. 可执行的下一步

推荐按以下顺序实施：

1. 新增一个最小 `semantic_layout_runner.py`，只做 SegFormer B0/B1/B2 的真实推理和 artifact 输出，不改变尺寸计算。
2. 为 10-20 张真实照片生成 overlay，人工和半自动统计结构面可用性；据此确定 B1 或 B2。
3. 将最优模型的 mask 接入 `metric_depth` 平面拟合，先只输出 `spatial_surfaces`，不改变 `dimensions`。
4. 验证人物锚点和四面求交后，再让 `dimensions.method` 使用 V2 结果。
5. 在语义和深度平面稳定后接入 DeepLSD + 消失点边界细化；每次 V2 运行都尝试该阶段，
   但只有端点有可量化提升且证据一致时才采用其结果。

这条顺序能让每一层失败都可定位：是分割类别错、平面拟合错、人物锚点错，还是求交/尺度错，而不会把所有不确定性揉成一个“结构线没找对”。

## 10. 参考资料

- SegFormer: [Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)
- ADE20K: [Semantic Understanding of Scenes through the ADE20K Dataset](https://arxiv.org/abs/1608.05442)
- Mask2Former: [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527)
- OneFormer: [One Transformer to Rule Universal Image Segmentation](https://arxiv.org/abs/2211.06220)
- PlaneRCNN: [3D Plane Detection and Reconstruction from a Single Image](https://arxiv.org/abs/1812.04072)
- Segment Anything: [Segment Anything](https://arxiv.org/abs/2304.02643)
- CLIPSeg: [Image Segmentation Using Text and Image Prompts](https://arxiv.org/abs/2112.10003)
- HorizonNet: [Learning Room Layout with 1D Representation and Pano Stretch Data Augmentation](https://arxiv.org/abs/1901.03861)
- SegFormer ADE20K checkpoints: [B0](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), [B1](https://huggingface.co/nvidia/segformer-b1-finetuned-ade-512-512), [B2](https://huggingface.co/nvidia/segformer-b2-finetuned-ade-512-512)
