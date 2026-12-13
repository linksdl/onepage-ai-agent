+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "轨迹预测"
skill_id = "traj-pred"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "轨迹预测：多模态轨迹生成、地图先验融合、交互建模与评估指标（ADE/FDE），含公式、对比表与面试追问链。"
math = true
+++

# 轨迹预测

> **等级**：进阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`traj-pred`

## 技能概述

自动驾驶要预判周围车辆/行人未来几秒的轨迹，才能安全规划。难点是**多模态**——未来有多种可能（前车可能直行也可能变道），不能只给一条平均轨迹（平均线可能落在车道中间这种不可能的位置）。主流方法生成多条候选轨迹并打分，融合地图先验（车会沿车道走）与交互建模（车之间互相影响）。

主线：**问题定义 → 多模态表示 → 地图/交互建模 → 方法演进 → 评估**。

```mermaid
flowchart TD
    A[历史轨迹<br/>周围目标] --> B[上下文编码]
    C[地图先验 HD Map] --> B
    D[交互 目标间关系] --> B
    B --> E[多模态轨迹生成<br/>K条候选+概率]
    E --> F[打分/选最可能]
    F --> G[下游规划决策]
    E --> H[评估 ADE/FDE/minFDE]
```

## 问题与多模态

输入：目标历史轨迹 $(x_t,y_t)_{t\le t_0}$、自车状态、地图；输出：未来 $T$ 步轨迹 $(x_{t+i},y_{t+i})$。因为未来不确定，**多模态输出**是关键：预测 $K$ 条轨迹 $\{(\hat\tau_k,p_k)\}$ 及各自概率，而不是一条。常用**混合密度网络（MDN）**输出高斯混合参数，或 anchors/候选点 + 分类打分。

## 地图与交互建模

- **地图先验**：车道拓扑（见 `hd-map`）强约束车辆轨迹——车大概率沿车道中心线行驶。把车道中心线/可行驶区域编码进模型（如 LaneGCN 从车道图取特征）显著提升精度；
- **交互建模**：目标间相互影响（跟车、让行、并道博弈）。用**注意力**（见 `tf-attention`）建模目标间关系，或图网络（见 `gnn`），或社会力模型。

## 方法演进

- **物理/经典模型**：恒速/恒加速度、卡尔曼滤波（见 `kalman`）——简单基线；
- **深度学习**：LSTM encoder-decoder（社交 LSTM）、Transformer（时空注意力）、 based on 锚点/heatmap；
- **生成式/多模态**：CVAE、扩散模型生成多条轨迹（见 `diffusion`）、Transformer 自回归；
- **端到端联合**：感知-预测-规划一体（见 `e2e-ad`）。

| 方法 | 特点 |
| --- | --- |
| 恒速/KF | 简单基线、短期准 |
| LSTM/Transformer | 学习复杂模式 |
| 生成式多模态 | 覆盖多种未来 |
| 地图增强 | 精度显著提升 |

## 评估

- **ADE（Average Displacement Error）**：预测轨迹与真值逐点 L2 的平均；
- **FDE（Final Displacement Error）**：终点误差；
- 多模态用 **minADE/minFDE**（取与真值最接近那条候选的误差），或考虑概率的 **neg log-likelihood**；
- 还有按交互/场景细分（路口、并道）。

## 代码：多模态输出概念

```python
import torch, torch.nn as nn
# 概念：模型输出 K 条轨迹 + 每条概率（Gaussian Mixture 简化）
def gaussian_mixture_nll(pred_trajs, probs, gt, sigma=1.0):
    # pred_trajs: [B,K,T,2], probs:[B,K], gt:[B,T,2]
    dist2 = ((pred_trajs - gt.unsqueeze(1)) ** 2).sum(-1)        # [B,K,T]
    neg_logp = dist2.mean(-1) / (2*sigma**2) - torch.log(probs + 1e-8)
    return neg_logp.min(dim=1)[0].mean()                          # 用最接近的模式

# K=6 条候选，minFDE 评估取终点最近者
```

## 面试追问链

- **Q：为什么轨迹预测要多模态？** → 未来有多种合理可能，单条平均轨迹可能落在不可能的位置（如两车道中间）。
- **Q：地图先验为什么重要？** → 车辆大概率沿车道走，车道拓扑强约束，显著提精度（见 `hd-map`）。
- **Q：怎么建模目标间交互？** → 注意力/图网络建模目标关系（跟车/让行/博弈），见 `tf-attention`/`gnn`。
- **Q：ADE 和 FDE 区别？** → ADE 是全程逐点平均误差，FDE 是终点误差；minADE/minFDE 用于多模态。
- **Q：恒速模型为什么是重要基线？** → 短期预测相当准且零成本，新方法必须显著超过它才有价值。
- **Q：扩散模型怎么做轨迹预测？** → 把轨迹生成当去噪过程，采样多条未来轨迹，天然多模态。
- **Q：轨迹预测和规划的关系？** → 预测给出他车未来，规划据此决策自车轨迹（见 `decision`/`path-planning`）。
- **Q：预测的不确定性怎么处理？** → 多模态输出+概率，规划做鲁棒决策（考虑多种未来），见 `e2e-ad`。

## 推荐学习资源

- [Social LSTM 论文](https://arxiv.org/abs/1606.07503)
- [LaneGCN 论文](https://arxiv.org/abs/2005.02549)
- [nuScenes 预测基准](https://www.nuscenes.org/)

## 关联技能点

→ `hd-map`（地图先验）、`gnn`（交互建模）、`tf-attention`（时空注意力）、`diffusion`（多模态生成）、`decision`/`path-planning`（规划）、`bev`（感知表征）
