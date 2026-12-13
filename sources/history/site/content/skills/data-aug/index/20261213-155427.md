+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数据增强"
skill_id = "data-aug"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "数据增强：图像几何/颜色变换（翻转、裁剪、缩放、色彩抖动）、Mixup/CutMix/RandAugment/AutoAugment 等强增强、文本与语音增强，以及语义保持约束与增强强度选择。以动手学深度学习图像增广章节为主体，含代码与面试追问链。"
math = false
+++

# 数据增强

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`data-aug`

## 技能概述

数据增强（Data Augmentation）通过对训练样本施加**语义保持的变换**人为扩大数据多样性，是缓解过拟合、提升泛化最廉价有效的手段之一。动手学深度学习用图像增广演示了翻转、裁剪、色彩变换如何显著提升模型泛化；现代方法进一步发展到 Mixup/CutMix、AutoAugment 等自动/强增强策略。

核心原则：**变换必须保持标签不变**（翻转一张猫图还是猫），否则会引入噪声、适得其反。

```mermaid
flowchart TD
    A[原始样本] --> B[几何变换<br/>翻转/裁剪/旋转/缩放]
    A --> C[颜色变换<br/>亮度/对比度/色调抖动]
    A --> D[强增强<br/>Mixup/CutMix/RandAugment]
    B --> E[扩充后的训练集]
    C --> E
    D --> E
    E --> F[训练更鲁棒的模型]
    G[语义保持约束<br/>变换不改变标签] -.-> B
```

## 图像增强基础（文档主体）

**几何变换**：翻转（水平翻转最常用，垂直翻转慎用——很多物体上下颠倒不合理）、裁剪（随机裁剪让物体出现在不同位置、不同比例）、旋转、缩放、平移。随机裁剪 + 翻转几乎是图像任务的标配。

**颜色变换**：改变亮度、对比度、饱和度、色调。让模型对光照/色彩变化不敏感，关注形状与纹理本质。

**组合多种增广**：把多个变换按概率随机组合（如 torchvision 的 `Compose`），制造海量多样性。文档强调增强只在**训练时**用，推理时用原图（或确定性的中心裁剪）。

## 现代强增强（补充）

| 方法 | 做法 | 效果 |
|---|---|---|
| Mixup | 两张图及标签按 $\lambda$ 线性混合 | 平滑决策边界、抗噪 |
| CutMix | 用另一张图的裁剪块覆盖，标签按面积混合 | 保留局部信息、更强 |
| RandAugment | 随机选 N 个变换、统一幅度 | 少超参、易部署 |
| AutoAugment | 强化学习搜索最优增强策略 | 效果好但搜索贵 |
| MixUp/CutMix 的标签 | 软标签（按比例） | 正则化效果 |

**语义保持约束**：几何/颜色变换通常安全；但 Mixup 这类产生"非自然"样本的方法靠软标签保证合理。过强的增强（如把数字 6 旋转成 9）会破坏标签，需谨慎。

## 文本 / 语音增强（补充）

**文本**：同义词替换、回译、随机删词/换序、词向量近邻替换；NLP 中增强更易破坏语义，需小心。**语音**：加噪、变速、时域遮蔽（SpecAugment）。

## 代码

```python
from torchvision import transforms

train_tf = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
])

# Mixup：lambda ~ Beta(alpha, alpha)
import torch
def mixup(x, y, alpha=0.2):
    lam = torch.distributions.Beta(alpha, alpha).sample()
    perm = torch.randperm(x.size(0))
    return lam*x + (1-lam)*x[perm], lam*y + (1-lam)*y[perm]
```

## 面试追问链

- **Q：数据增强为什么有效？** → 扩大有效数据量、引入归纳偏置（不变性）、缓解过拟合、提升泛化。
- **Q：为什么增强只在训练用？** → 推理要确定性的真实分布评估；随机增强会让预测不稳定。
- **Q：水平翻转都能用吗？** → 多数自然图像可以，但文字、方向敏感任务（如数字 6/9）不行。
- **Q：Mixup/CutMix 为什么有效？** → 构造软标签、平滑决策边界、鼓励线性行为、抗噪抗过拟合。
- **Q：增强越强越好吗？** → 不是；过强会破坏语义、分布偏移过大反而掉点，需按任务调优。
- **Q：AutoAugment/RandAugment 区别？** → AutoAugment 搜索最优策略（贵），RandAugment 用少量超参随机组合（简单高效）。

## 推荐学习资源

- [动手学深度学习：图像增广（在线版）](https://zh.d2l.ai/chapter_computer-vision/image-augmentation.html)
- [Mixup 论文 (arXiv:1710.09412)](https://arxiv.org/abs/1710.09412)
- [CutMix 论文 (arXiv:1905.04899)](https://arxiv.org/abs/1905.04899)
- [RandAugment 论文 (arXiv:1909.13719)](https://arxiv.org/abs/1909.13719)

## 关联技能点

→ `ml-linear`、`ml-svm`、`ml-tree`、`ml-cluster`、`metrics`
