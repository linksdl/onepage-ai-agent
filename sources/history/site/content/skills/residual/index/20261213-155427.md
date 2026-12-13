+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "残差连接"
skill_id = "residual"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "残差连接：用捷径把输入直接加到输出上，为梯度开一条高速路，让上百层网络可训练。含残差块公式与梯度推导、退化问题、Bottleneck/Pre-Activation 结构、与 LayerNorm 残差流的关系（Pre/Post-Norm）、DenseNet 密集连接对比。"
math = true
+++

# 残差连接

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`residual`

## 技能概述

残差连接（Residual / Skip Connection）是现代深度网络的地基。它的做法极其简单：**把某一层的输入直接加到它的输出上**，让网络只需学习输入与输出之间的"残差" $\mathcal{F}(x) = \mathcal{H}(x) - x$，而不是完整的映射 $\mathcal{H}(x)$：

$$
y = \mathcal{F}(x) + x
$$

别小看这一个加法——它为梯度回传开了一条"高速路"，使上百层甚至上千层的网络可以被稳定训练。ResNet、Transformer、UNet 乃至各类 VLA 模型，残差连接无处不在。

一句话记住：**让网络学"增量"而非"全量"，恒等映射触手可及，梯度一路畅通**。

## 为什么需要：退化问题

在残差连接出现前，人们发现一个反直觉现象：更深的网络反而**训练误差更大**——不是过拟合，而是优化本身变难了。这被称为**退化问题（degradation problem）**。

理论上，一个 56 层网络至少不该比 18 层差：只要多出来的层学成恒等映射（输入=输出），性能就不会下降。但让一堆非线性层精确拟合恒等映射并不容易。残差连接把这件事变简单了：如果让 $\mathcal{F}(x) = 0$，那么 $y = x$ 就是完美的恒等映射——**把残差分支的权重推向 0，比让一堆层拟合恒等映射容易得多**。

## 梯度高速路：为什么能让深层可训练

残差连接最关键的价值在反向传播。对 $y = \mathcal{F}(x) + x$ 求梯度：

$$
\frac{\partial y}{\partial x} = \frac{\partial \mathcal{F}(x)}{\partial x} + 1
$$

那个"+1"是点睛之笔：即使残差分支的梯度 $\partial\mathcal{F}/\partial x$ 很小，总梯度也至少有一条恒等通道（值为 1）可以回传，**梯度不会在深层连乘中消失**。这彻底缓解了深层网络的梯度消失问题，让训练极深网络成为可能。

```mermaid
flowchart LR
  X[输入 x] --> F[残差分支 F x]
  X -.->|捷径 恒等| PLUS((+))
  F --> PLUS
  PLUS --> Y[输出 y = F x + x]
  style PLUS fill:#f9d976
```

## 残差块的常见变体

- **基本块（Basic Block）**：两个 3×3 卷积堆叠，配残差连接，用于较浅的 ResNet（18/34）。
- **瓶颈块（Bottleneck）**：1×1 降维 → 3×3 → 1×1 升维，减少计算量，用于深层 ResNet（50/101/152）。
- **Post-Activation vs Pre-Activation**：原始 ResNet 是"卷积→BN→ReLU→相加→ReLU"（相加在激活之后）；Pre-Activation 变体把 BN/ReLU 放在残差分支的卷积之前，梯度流更顺畅、效果更好，是后来的主流。
- **维度不匹配**：当残差分支改变了通道数或分辨率，捷径要用 1×1 卷积做投影（projection shortcut）后再相加。

## 与 Transformer 残差流的关系

Transformer 的每一个子层（自注意力、FFN）都包在一层残差连接里：

$$
x = x + \text{Sublayer}(\text{Norm}(x))
$$

这里的残差主干（"$x +$"）就是一条贯穿全网络的梯度高速路。这也解释了为什么**Pre-Norm 比 Post-Norm 更稳**：Pre-Norm 把归一化放进子层内部，残差主干上没有任何归一化操作，梯度可以无损地沿恒等路径回传（参见"归一化层"技能）。

在 LLM、VLA 等超深模型里，"残差流（residual stream）"是一个核心概念——信息沿这条主干逐层流动、被各层读写，残差连接保证了这条信息高速公路始终通畅。

## DenseNet：把捷径做到极致

DenseNet 是残差思想的另一种延伸：不只用加法，而是把每一层的输出与后面**所有层**的输入在通道维拼接（concatenate）：

$$
x_\ell = [x_0, x_1, \dots, x_{\ell-1}]
$$

这样每层都能直接访问前面所有层的特征，梯度也能从任意层直达浅层。代价是通道数随深度线性增长、显存开销大。相比之下，ResNet 用逐元素相加、不增加通道，更省显存，因此更为通用。

## 常见陷阱与面试追问链

- **核心公式**：$y = \mathcal{F}(x)+x$，反向传播 $\partial y/\partial x = \partial\mathcal{F}/\partial x + 1$，那个 +1 是梯度高速路的关键。
- **追问链**：为什么需要残差（退化问题：深层难优化）→ 残差怎么解决（恒等映射触手可及）→ 梯度为何通畅（+1 恒等通道）→ 维度不匹配怎么办（1×1 投影）→ 与 Transformer 的关系（残差流 + Pre-Norm）。
- **概念辨析**：残差学的是"增量"，不是完整映射；Pre-Activation 把 BN/ReLU 前置更稳；DenseNet 用拼接而非相加。
- **落地要点**：超深网络几乎必配残差；残差主干上别放会破坏梯度恒等性的操作（这也是 Pre-Norm 的动机）。

## 推荐学习资源

- [ResNet 原论文：Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385)
- [Identity Mappings in Deep Residual Networks（Pre-Activation 分析）](https://arxiv.org/abs/1603.05027)
- [DenseNet 论文](https://arxiv.org/abs/1608.06993)
- [动手学深度学习：残差网络](https://zh.d2l.ai/chapter_convolutional-modern/resnet.html)

## 关联技能点

→ `dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
