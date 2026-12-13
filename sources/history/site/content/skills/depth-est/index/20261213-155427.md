+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "深度估计"
skill_id = "depth-est"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:51"
version = 2
description = "深度估计：单目/双目、Metric3D 几何自适应、Depth Anything 半监督数据引擎、DPT ViT 密集预测、Marigold 扩散先验，含对比表与面试追问链。"
math = false
+++

# 深度估计

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`depth-est`

## 技能概述

深度估计从图像预测每个像素到相机的距离，是 3D 感知、重建、导航的基础。方法分**双目/多视图**（靠几何视差，需标定）和**单目**（靠学习先验，尺度歧义）。近年进展：**Depth Anything** 用半监督+强数据增广+海量无标注图像训练出强泛化的相对深度模型；**Metric3D** 用几何自适应把相对深度转成公制尺度；**DPT** 用 ViT 做密集预测；**Marigold** 用扩散模型先验提升细节。核心矛盾是**尺度歧义**（单目）、**泛化**（域变化）、**精度与成本**（见 `ad-projgeo`、`3d-gen`、`slam`）。

主线：**双目几何 → 单目学习 → 尺度恢复（Metric3D）→ 大规模数据引擎（Depth Anything）→ ViT/扩散方法**。

```mermaid
flowchart TD
    A[图像] --> B{有双目/多视图?}
    B -->|是| C[几何视差匹配<br/>SGM/立体匹配]
    B -->|否 单目| D[学习式深度<br/>DPT ViT]
    D --> E[相对深度]
    E --> F[Metric3D<br/>几何自适应→公制尺度]
    G[Depth Anything<br/>半监督+强增广] --> D
    H[Marigold 扩散先验] --> D
    C & F --> I[深度图 → 3D/导航]
```

## 双目与单目

- **双目/立体重建**：按对极约束搜索同名点，视差 $d$ → 深度 $Z=fb/d$（$f$ 焦距、$b$ 基线）。精度依赖基线与标定，几何可靠但需多相机（见 `ad-projgeo` 的 SGM/Census）；
- **单目深度**：从单张图预测深度，依赖学习到的语义/几何先验（物体大小、透视、遮挡）。优点是只需一个相机，难点是**尺度不确定**——无法从单图区分"小物体近"与"大物体远"。

## 关键方法

| 方法 | 思路 | 特点 |
| --- | --- | --- |
| Depth Anything | 半监督（标注+海量无标注）+ 强数据增广 + 大模型 | 泛化强、相对深度 SOTA |
| Metric3D | 用相机内参/几何自适应消除尺度歧义 | 输出公制（米）深度 |
| DPT | ViT 作 backbone + 多尺度融合头 | 密集预测精度高 |
| Marigold | 用扩散模型先验做深度（把深度当生成任务） | 细节好、可零样本泛化 |
| MiDaS | 混合多数据集训练相对深度 | 早期泛化代表 |

**Depth Anything** 的数据引擎：用少量标注数据 + 大量无标注图像，通过**强色相/裁剪增广**和一致性约束训练，让模型从海量数据中学习鲁棒的深度先验。**Metric3D** 解决单目尺度：利用相机内参把网络预测的归一化深度转成真实尺度（"canonical camera" 归一化的几何自适应）。

## 公制尺度与评测

- **相对深度 vs 绝对（公制）深度**：相对只保序（谁近谁远），公制给出真实米数；导航/规划需公制；
- **尺度恢复**：Metric3D 式几何自适应、已知物体尺寸、或融合 IMU/LiDAR（见 `ad-localization`）；
- **评测指标**：AbsRel、RMSE、$\delta<1.25$ 阈值准确率；分 indoor/outdoor、zero-shot 跨数据集评测泛化。

## 工程要点

- **泛化**：单目模型在训练域外表现下降（见 `distribution-shift`），大数据引擎提升泛化；
- **尺度一致性**：视频序列深度要时序一致（避免抖动），可加时序约束；
- **与下游结合**：深度图用于 3D 检测（见 `det-3d`）、BEV 转换（见 `bev`）、SLAM（见 `slam`）、三维生成（见 `3d-gen`）；
- **实时性**：密集预测开销大，端侧需轻量模型（见 `edge-infer`、`deploy-codesign`）。

## 面试追问链

1. **Q**：单目深度的尺度歧义是什么？
   **A**：单张图无法区分"小物体离得近"与"大物体离得远"，只能恢复相对深度（保序），无法确定真实米数。需内参几何（Metric3D）、已知尺寸或多传感器（LiDAR/双目）恢复公制尺度。
2. **Q**：Depth Anything 为什么泛化好？
   **A**：用半监督（标注 + 海量无标注图像）和强数据增广训练，从大规模多样数据学到鲁棒的深度先验，减少对特定数据集分布的过拟合。
3. **Q**：Metric3D 的几何自适应解决什么？
   **A**：把网络在归一化设置下预测的相对深度，利用相机内参与"canonical camera"假设转成真实公制深度，从而在不依赖已知物体尺寸的情况下恢复尺度。
4. **Q**：相对深度和绝对深度各适合什么？
   **A**：相对深度适合只需顺序/结构的任务（如 3D 重建的形状、背景虚化）；绝对（公制）深度用于需要真实距离的任务（导航、规划、避障、测量）。

## 推荐学习资源

- [Depth Anything 论文 (arXiv:2401.10891)](https://arxiv.org/abs/2401.10891)
- [Metric3D 论文 (arXiv:2305.10872)](https://arxiv.org/abs/2305.10872)
- [DPT / Vision Transformers for Dense Prediction (arXiv:2103.13413)](https://arxiv.org/abs/2103.13413)
- [Marigold 论文 (arXiv:2312.02175)](https://arxiv.org/abs/2312.02175)
- [MiDaS 论文 (arXiv:1907.01341)](https://arxiv.org/abs/1907.01341)

## 关联技能点

→ `ad-projgeo`、`det-3d`、`bev`、`slam`、`3d-gen`、`ad-localization`

