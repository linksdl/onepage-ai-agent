+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "前馈几何基础模型"
skill_id = "ff-3d"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "前馈几何基础模型：DUSt3R/VGGT 点图前馈、MapAnything 任意先验与度量尺度、流式长序列与寄存器注意力扩展，含对比表与面试追问链。"
math = false
+++

# 前馈几何基础模型

> **等级**：高阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`ff-3d`

## 技能概述

前馈几何基础模型把三维几何恢复从"逐场景优化"（SfM/NeRF 要优化）变成**一次前馈**：输入图像，网络直接输出相机位姿、深度、**点图（pointmap）**、轨迹等几何量。**DUSt3R/VGGT** 是代表——点图是每像素对应的三维点（在统一坐标系），两张图的点图对齐即得相对位姿，无需传统特征匹配+三角化+BA 的流水线。**MapAnything** 支持任意先验与度量尺度；流式长序列与寄存器注意力扩展使其能处理视频/大场景。这是三维视觉从"几何流水线"走向"基础模型"的范式转变（见 `3d-gen`、`ad-projgeo`、`slam`）。

主线：**传统 SfM 的复杂 → 点图表示 → DUSt3R/VGGT 前馈 → 尺度与先验（MapAnything）→ 长序列与扩展**。

```mermaid
flowchart TD
    A[图像/图像对] --> B[前馈网络<br/>DUSt3R/VGGT]
    B --> C[点图 pointmap<br/>每像素3D点]
    C --> D[相机位姿/深度/轨迹]
    E[任意先验 + 度量尺度] --> B
    F[流式长序列 + 寄存器注意力] --> B
    D --> G[重建/定位/感知]
```

## 点图（Pointmap）表示

- **定义**：为图像每个像素预测其在统一三维坐标系中的 3D 点（X,Y,Z）；
- **优势**：把"位姿+深度+匹配"统一到一个稠密表示——两张图的点图若在共同坐标系，对应点的差即相对位姿，无需显式特征匹配/三角化；
- **训练**：用大规模多视图数据 + 3D 真值（合成/重建）监督，学习泛化的几何先验；
- **对比**：传统 SfM = 特征提取 → 匹配 → 对极几何 → 三角化 → BA 优化（见 `ad-projgeo`），多阶段、易失败；前馈一步到位、鲁棒。

## 代表方法

| 方法 | 输出 | 特点 |
| --- | --- | --- |
| DUSt3R | 两图点图 + 相对位姿 | 无标定也能恢复几何，前馈 SfM |
| VGGT | 位姿/深度/点图/轨迹统一 | 一个 Transformer 输出多几何量 |
| MapAnything | 任意先验 + 度量尺度 | 可注入相机/深度等先验，输出真实尺度 |
| 传统 SfM/NeRF | 逐场景优化 | 精确但慢、需多阶段 |

**DUSt3R**（Dense Unconstrained Stereo 3D Reconstruction）：对图像对直接回归点图，在统一坐标系对齐，从而同时得到 3D 结构与相对相机位姿，对无标定、无重叠等困难情况鲁棒。**VGGT** 用一个大规模 Transformer 统一预测多种几何量（位姿、深度、点图、轨迹），成为通用几何基础模型。**MapAnything** 支持注入任意先验（已知内参/深度/部分位姿）并输出**度量尺度**（真实米数，见 `depth-est` 的尺度问题）。

## 扩展：长序列与注意力

- **流式长序列**：视频/大场景帧数多，需流式处理（逐帧增量更新点图/位姿），避免一次性塞入所有帧（见 `ctx-window` 的窗口管理思想）；
- **寄存器注意力（register tokens）**：Transformer 中引入少量"寄存器"token 作为信息瓶颈/全局聚合点，提升长序列效率与稳定性（类似 ViT 的 register，见 `vit`）；
- **大场景**：分块 + 全局对齐（见 `slam` 的图优化）。

## 工程要点

- **尺度恢复**：前馈点图默认是相对尺度，度量尺度需先验或几何锚点（见 `depth-est`、`Metric3D`）；
- **泛化**：训练数据多样性决定对未见场景的泛化（见 `distribution-shift`、`data-pipeline`）；
- **下游**：重建（`3d-gen`）、定位（`ad-localization`、`slam`）、感知（`det-3d`、`bev`）、具身（`3d-llm`）；
- **效率**：前馈快但大模型推理仍有成本（见 `edge-infer`、`deploy-codesign`）。

## 面试追问链

1. **Q**：点图（pointmap）表示的核心优势？
   **A**：把位姿、深度、匹配统一成一个稠密 3D 表示——两图点图在共同坐标系下对齐即可得相对位姿与结构，无需传统 SfM 的特征匹配→三角化→BA 多阶段流水线，鲁棒且一步到位。
2. **Q**：DUSt3R 和传统 SfM 的本质区别？
   **A**：传统 SfM 是逐场景的多阶段几何优化（匹配、对极、三角化、BA），依赖初始化、易在弱纹理/无重叠处失败；DUSt3R 用学习的前馈网络直接回归点图与位姿，无需逐场景优化，对困难情况更鲁棒、速度快。
3. **Q**：为什么度量尺度是个难点？
   **A**：单目/前馈重建默认只能恢复相对尺度（见 `depth-est`），无法区分"小物体近"与"大物体远"。MapAnything 等通过注入已知内参/深度先验或几何锚点恢复真实米制尺度。
4. **Q**：寄存器注意力解决什么问题？
   **A**：长序列 Transformer 中，用少量专门的 register token 作为全局信息聚合点/瓶颈，提升对长序列的处理效率与稳定性，避免所有 token 两两注意力的开销与噪声。

## 推荐学习资源

- [DUSt3R 论文 (arXiv:2401.10891 相近)](https://arxiv.org/search/?query=DUSt3R+pointmap+3D+reconstruction&searchtype=all)
- [VGGT 论文](https://arxiv.org/search/?query=VGGT+visual+geometry+grounding+transformer&searchtype=all)
- [3D Gaussian Splatting (arXiv:2308.04079)](https://arxiv.org/abs/2308.04079)
- [Open3D 官方文档](https://www.open3d.org/)

## 关联技能点

`3d-gen`（三维生成）、`ad-projgeo`（射影几何）、`slam`（SLAM）、`depth-est`（深度估计）、`det-3d`（3D 检测）、`bev`（BEV 表征）、`vit`（Vision Transformer）、`llm-system`（推理系统）。
