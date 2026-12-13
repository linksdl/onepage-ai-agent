+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "迁移学习"
skill_id = "transfer-learning"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "迁移学习：域与任务的形式化定义、按源域和目标域关系的分类、微调与特征提取两种用法，以及负迁移。"
math = true
+++

# 迁移学习

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`transfer-learning`

## 概念

传统机器学习假设训练数据和测试数据同分布。目标场景标注数据很少时，可以把相关领域学到的知识迁移过来，这就是迁移学习：利用源域（source domain）的知识提升目标域（target domain）学习器的表现，减少对目标域标注数据的依赖。

- **域** $\mathcal{D}=\{\mathcal{X}, P(X)\}$，由特征空间 $\mathcal{X}$ 和边缘分布 $P(X)$ 决定。
- **任务** $\mathcal{T}=\{\mathcal{Y}, f(\cdot)\}$，由标签空间 $\mathcal{Y}$ 和目标预测函数决定。

给定源域 $\mathcal{D}_s$、源任务 $\mathcal{T}_s$、目标域 $\mathcal{D}_t$、目标任务 $\mathcal{T}_t$，迁移学习利用 $\mathcal{D}_s$ 和 $\mathcal{T}_s$ 中的知识提升目标域上目标函数 $f_t(\cdot)$ 的效果，其中 $\mathcal{D}_s\neq\mathcal{D}_t$ 或 $\mathcal{T}_s\neq\mathcal{T}_t$。

## 分类

| 分类角度 | 类别 | 含义 |
|---|---|---|
| 按特征空间 | 同构 / 异构迁移 | 源域与目标域特征空间相同 / 不同 |
| 按目标域标签 | 归纳式 | 目标域有少量标签 |
| | 直推式 | 目标域无标签，训练时可用目标域数据，相当于域适应 |
| | 无监督式 | 源域与目标域都没有标签 |
| 按迁移的内容 | 基于实例 | 对源域样本加权，使其接近目标域分布 |
| | 基于特征 | 学习域不变的特征表示 |
| | 基于模型参数 | 共享或正则化模型参数，如预训练后微调 |
| | 基于关系 | 迁移样本之间的关系规则 |

```mermaid
flowchart LR
    S[源域数据] --> P[预训练模型]
    P --> A{目标域情况}
    A -- 数据很少 --> B[特征提取：冻结骨干<br/>只训练新分类头]
    A -- 数据较多 --> C[微调：用小学习率更新全部参数]
    A -- 与源域分布差异大 --> D[域适应：对齐特征分布]
    B --> O[目标域模型]
    C --> O
    D --> O
```

源域与目标域相关性不足时，迁移来的知识可能降低目标域上的效果，称为**负迁移**。能否迁移取决于两个域在特征空间、数据分布和任务上的相近程度。

## 代码：预训练模型做迁移学习

```python
import torch.nn as nn
from torchvision import models

# 特征提取：冻结卷积骨干，只训练最后的全连接层
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
for param in model.parameters():
    param.requires_grad = False
model.fc = nn.Linear(model.fc.in_features, 2)   # 新任务有 2 个类别

# 微调：取消上面的 requires_grad = False，骨干用更小的学习率
# optimizer = torch.optim.AdamW([
#     {"params": model.conv1.parameters(), "lr": 1e-5},
#     {"params": model.fc.parameters(), "lr": 1e-3},
# ])
```

## 对照表

| 做法 | 适用条件 | 训练成本 | 过拟合风险 |
|---|---|---|---|
| 特征提取，冻结骨干 | 目标域数据很少，且与源域相似 | 低 | 低 |
| 微调，更新全部参数 | 目标域数据较多 | 高 | 中 |
| 域适应 | 两个域分布差异明显 | 中 | 取决于对齐效果 |

## 参考来源

- [A Comprehensive Survey on Transfer Learning（arXiv 1911.02685）](https://arxiv.org/abs/1911.02685)
- [PyTorch 官方迁移学习教程](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)
