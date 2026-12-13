+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "对比学习"
skill_id = "contrastive"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "对比学习：InfoNCE 损失、正负样本构造、MoCo/SimCLR/SimSiam/SwAV 自监督范式、温度系数与坍塌问题，含公式与面试追问链。"
math = true
+++

# 对比学习

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`contrastive`

## 技能概述

对比学习的目标是"拉近相似的、推远不相似的"——不依赖人工标签，靠数据自身的两个增强视图作为正样本、batch 内其他样本作负样本，学出高质量表征。InfoNCE 是核心损失，MoCo/SimCLR 是两大经典范式，还有无需负样本的 BYOL/SimSiam（防坍塌）。它是自监督学习的主流，也为 CLIP 等多模态对齐奠定基础。

主线：**核心思想 → InfoNCE → 正负样本与温度 → MoCo/SimCLR → 无负样本方法与坍塌**。

```mermaid
flowchart TD
    A[样本 x] -->|两种增强| B[x₁, x₂ 正样本对]
    B --> C[编码器 f + 投影头 g]
    C --> D[表征 h / z]
    D --> E[InfoNCE<br/>拉近正对 推远负对]
    D --> F{范式}
    F --> F1[SimCLR<br/>大batch 常见负样本]
    F --> F2[MoCo<br/>队列+动量编码器]
    F --> F3[SimSiam/BYOL<br/>无负样本 防坍塌]
    E --> G[下游任务微调/线性探针]
```

## InfoNCE 损失

给定锚样本 $i$，正样本 $i+$，负样本集合 $\{j\}$：
$$\mathcal{L}_i=-\log\frac{\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_{i+})/\tau)}{\sum_{j}\exp(\mathrm{sim}(\mathbf{z}_i,\mathbf{z}_j)/\tau)}$$
其中 $\mathrm{sim}$ 通常是余弦相似度，$\tau$ 是**温度系数**（越小越关注难负样本）。本质是在一个分类任务里把正样本认出来——最大化正对相似度、最小化与所有负样本的相似度。InfoNCE 与互信息下界相关。

## 正负样本与温度

- **正样本**：同一图像的两个随机增强（裁剪/颜色抖动/模糊）——增强策略决定学到的不变性；
- **负样本**：batch 内其他样本（SimCLR）、或维护一个负样本队列（MoCo）；
- **温度 $\tau$**：控制相似度分布的锐度，太小训练不稳、太大区分度差，通常 0.1-0.5。

**hard negative**（难负样本）更重要——与锚相似但不是同类的样本提供更强梯度，常见策略有 hard-negative mining。

## 经典范式

**SimCLR**：简单直接——大 batch（8192）提供足够负样本，两个增强视图 + InfoNCE + MLP 投影头。证明"大 batch + 强增强"就能学好表征。

**MoCo**：用**队列**存历史负样本（突破 batch 大小限制）+ **动量编码器**（key 编码器缓慢更新，提供一致的表征）。小 batch 也能学得好。

**SimSiam/BYOL/SwAV**：**不需要负样本**，靠 stop-gradient + 预测头（SimSiam）或在线/目标网络（BYOL）避免**表征坍塌**（所有样本映射到同一点）。SwAV 用聚类分配代替负样本。

| 方法 | 负样本 | 关键机制 |
| --- | --- | --- |
| SimCLR | batch 内 | 大 batch + 强增强 |
| MoCo | 队列 | 动量编码器 + 队列 |
| SimSiam/BYOL | 无 | stop-grad + 预测头防坍塌 |
| SwAV | 聚类 | online cluster 分配 |

## 应用

自监督预训练（图像/语音/文本）、跨模态对齐（**CLIP** 用对比学习对齐图文，见 `embedding`/`omni`）、检索（学 embedding）、推荐。对比损失也用于有监督场景（SupCon）。

## 代码：SimCLR 核心损失

```python
import torch, torch.nn.functional as F

def info_nce(z1, z2, tau=0.2):
    # z1,z2: [B,d] 两个视图的归一化表征
    z1 = F.normalize(z1, dim=1); z2 = F.normalize(z2, dim=1)
    z = torch.cat([z1, z2], dim=0)                  # [2B,d]
    sim = z @ z.T / tau                             # [2B,2B] 相似度
    B = z1.size(0)
    labels = torch.cat([torch.arange(B), torch.arange(B)])  # 正样本配对索引
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
    mask = 1 - torch.eye(2*B)                       # 排除自己
    loss = -(labels * F.log_softmax(sim, dim=1) * mask).sum() / (2*B)
    return loss
```

## 面试追问链

- **Q：对比学习为什么能自监督学表征？** → 增强视图不变性 + 样本区分性，迫使编码器提取本质特征。
- **Q：InfoNCE 的物理意义？** → 把正样本从负样本中识别出来的交叉熵，等价于最大化互信息下界。
- **Q：温度系数 τ 的作用？** → 缩放相似度，控制对难负样本的敏感度，影响梯度分布与收敛。
- **Q：MoCo 为什么用队列和动量编码器？** → 队列扩大负样本规模不占 batch 内存；动量编码器提供稳定一致的表征。
- **Q：SimCLR 为什么需要大 batch？** → 负样本来自 batch 内，batch 越大负样本越多、表征越好。
- **Q：什么是表征坍塌？无负样本方法怎么防？** → 所有输入映射到同一点；SimSiam 用 stop-gradient + 预测头、BYOL 用目标网络打破对称。
- **Q：数据增强为什么重要？** → 定义什么变换下表征应不变，增强策略决定学到哪些不变性。
- **Q：对比学习和 CLIP 的关系？** → CLIP 用对比学习在图文对上学对齐，是对比学习的跨模态应用（见 `embedding`）。

## 推荐学习资源

- [SimCLR 论文](https://arxiv.org/abs/2002.05709)
- [MoCo 论文](https://arxiv.org/abs/1911.05722)
- [BYOL 论文](https://arxiv.org/abs/2006.07733)
- [SimSiam 论文](https://arxiv.org/abs/2011.10566)

## 关联技能点

→ `embedding`（表征学习）、`omni`（CLIP 对齐）、`ml-cluster`（聚类评估）、`cv-det`（预训练 backbone）、`augmentation`（数据增强）
