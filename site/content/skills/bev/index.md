+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "BEV"
skill_id = "bev"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "BEV 感知：视图变换（LSS 深度分布/BEVFormer Transformer）、多相机融合、时序 BEV 与占据栅格，含对比表与面试追问链。"
math = true
+++

# BEV 感知

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`bev`

## 技能概述

BEV（Bird's Eye View，鸟瞰图）感知把多个环视相机的图像特征统一变换到鸟瞰坐标系，在 BEV 空间里做检测、分割、占据预测。相比在每张图独立检测再后融合，BEV 让多相机在特征层就融合、天然对齐、便于接下游规划。核心是**视图变换（View Transformation）**：LSS 用深度分布把图像特征"抬"到 3D，BEVFormer 用 Transformer 查询交叉注意力。

主线：**为什么 BEV → 视图变换（LSS vs BEVFormer）→ 多相机/时序融合 → 占据网络 → 应用**。

```mermaid
flowchart TD
    A[多相机图像] --> B[图像 backbone 提特征]
    B --> C{视图变换}
    C --> C1[LSS<br/>预测深度分布 → 体素/pillar → BEV]
    C --> C2[BEVFormer<br/>BEV query + 跨相机/时序注意力]
    C1 & C2 --> D[BEV 特征图]
    D --> E[任务头]
    E --> E1[3D检测]
    E --> E2[车道线/分割]
    E --> E3[占据栅格 Occupancy]
    D --> F[时序融合<br/>BEV 对齐历史帧]
```

## 为什么 BEV

环视多相机各有视野，直接在图像空间检测结果要跨相机去重/关联（后融合，误差累积）。BEV 把特征统一到一个坐标系：多相机信息在特征层自然融合、尺度一致、无重复；且 BEV 表示与规划/控制同坐标系，端到端更顺（见 `e2e-ad`/`cv-det`）。

## 视图变换：LSS vs BEVFormer

**LSS（Lift-Splat-Shoot）**：显式深度方法。对每个图像像素预测一个**深度分布**（categorical depth），把图像特征按深度概率"抬升（Lift）"到 3D 视锥点，再"拍扁（Splat）"到 BEV 网格（体素/pillar 聚合），最后 BEV 卷积。依赖深度估计质量，可解释、工程成熟。

**BEVFormer**：隐式方法。维护一组 BEV 查询网格（BEV queries），每个 query 通过**空间交叉注意力**从多相机图像特征里聚合信息、通过**时序自注意力**融合历史 BEV，无需显式深度监督。端到端学习变换，效果强，但算力大。

| 方法 | 变换方式 | 优点 | 缺点 |
| --- | --- | --- | --- |
| LSS | 显式深度分布 | 可解释、高效 | 依赖深度精度 |
| BEVFormer | Transformer 注意力 | 端到端、强 | 算力大 |
| IPM | 平面假设 Homography | 极简 | 只适地面、忽略高度 |

## 多相机与时序融合

多相机变换要靠**外参**（相机到车体，见 `ad-geo`）把各相机特征投到统一 BEV。时序融合把历史帧 BEV 用 ego-motion 对齐后聚合（BEVDet4D/BEVFormer），能利用时间信息、改善遮挡与速度估计，** Streaming** 场景常用。对齐依赖位姿估计（见 `slam`/`ad-localization`）。

## 占据栅格（Occupancy）

BEV 之上更细的是 **3D 占据网络**（Occupancy Networks）：预测空间每个体素是否被占据及语义，比 3D 框更精细地描述任意形状障碍物（异形车、路障），是纯视觉方案的重要方向（如 Occupancy from camera）。

## 代码：LSS 深度分布升维概念

```python
import torch
# 概念示意：图像特征 [B,C,H,W] + 深度分布 [B,D,H,W] → BEV
def lift_splat(img_feat, depth_prob):
    B,C,H,W = img_feat.shape
    D = depth_prob.shape[1]
    # 每个像素按深度分布复制到 D 个深度 bin（加权）
    feat_3d = img_feat.unsqueeze(2) * depth_prob.unsqueeze(1)   # [B,C,D,H,W]
    feat_3d = feat_3d.flatten(0,1)                               # [B*C,D,H,W]
    # 依相机内外参把 (u,v,d) 投影到 BEV 网格并聚合（splat）
    # bev = scatter_add(feat_3d → bev_grid)  ← 实际需坐标变换+池化
    return feat_3d   # 概念输出
print("LIFT-SPLAT：图像特征 × 深度分布 → 3D 视锥 → BEV 聚合")
```

## 面试追问链

- **Q：为什么要做 BEV 而不是图像空间检测？** → 多相机在特征层融合、无跨相机重复、与规划同坐标系。
- **Q：LSS 和 BEVFormer 的本质区别？** → LSS 显式预测深度再投影；BEVFormer 用注意力隐式学习视图变换。
- **Q：LSS 的深度分布为什么用 categorical？** → 相比回归单一深度，分布能表达不确定性、训练更稳。
- **Q：时序 BEV 融合为什么难？** → 要按 ego-motion 对齐历史帧，位姿误差会造成错位鬼影。
- **Q：占据网络比 3D 检测强在哪？** → 能描述任意形状/异形障碍物，不依赖预定义框。
- **Q：BEV 依赖哪些标定？** → 相机内参、外参（相机-车体）和位姿（见 `ad-geo`/`slam`）。
- **Q：BEV 在端到端自动驾驶里的角色？** → 作为统一感知表征喂给规划/决策模块（见 `e2e-ad`）。
- **Q：IPM 的局限？** → 假设地面平坦、忽略高度，对立体物/上下坡误差大，只能做简单车道线。

## 推荐学习资源

- [LSS 论文](https://arxiv.org/abs/1906.05099)
- [BEVFormer 论文](https://arxiv.org/abs/2203.17270)
- [nuScenes 数据集](https://www.nuscenes.org/)

## 关联技能点

→ `cv-det`（3D 检测）、`ad-geo`（坐标变换）、`slam`（位姿）、`e2e-ad`（端到端驾驶）、`mm-fusion`（多模态融合）、`sensors`（多相机标定）
