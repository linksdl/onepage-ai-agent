+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "损失函数"
skill_id = "loss-func"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "损失函数：损失/代价/目标函数的概念区分，回归损失（MSE/MAE/Huber）、分类损失（交叉熵/BCE/Focal）、分布损失（KL）、对比损失（InfoNCE），以及 Label Smoothing 等技巧与选型指南。以算法岗面试宝典损失函数知识点为基础，含公式、对比表与面试追问链。"
math = true
+++

# 损失函数

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`loss-func`

## 技能概述

损失函数衡量模型预测与真实值的差距，是训练目标的载体——选对损失函数往往比调模型结构更重要。先分清三个易混概念：**损失函数（Loss）**针对单个样本、**代价函数（Cost）**是整个训练集损失的平均、**目标函数（Objective）**是最终要优化的量（代价 + 正则项）。面试常在这里设陷阱。

```mermaid
flowchart TD
    A[损失函数选型] --> B{任务类型}
    B -->|回归| C[MSE / MAE / Huber]
    B -->|二分类| D[BCE 二元交叉熵]
    B -->|多分类| E[交叉熵 CE<br/>+Softmax]
    B -->|分布匹配| F[KL 散度]
    B -->|对比学习| G[InfoNCE]
    C --> H[类别不平衡?]
    D --> H
    E --> H
    H -->|是| I[Focal Loss]
    E --> J[过拟合/过度自信?]
    J -->|是| K[Label Smoothing]
```

## 概念辨析

- **损失函数** $L_i(\theta)=L(h_\theta(x_i),y_i)$：单样本的误差。
- **代价函数** $J(\theta)=\frac{1}{n}\sum_i L_i(\theta)$：全训练集平均损失。
- **目标函数**：$J(\theta)+\lambda\Omega(\theta)$，代价加正则项，是优化算法真正最小化的对象。

## 回归损失

**MSE（均方误差）** $L=(y-\hat y)^2$：处处可导、对大误差惩罚重（平方），但对**异常值敏感**。

**MAE（平均绝对误差）** $L=|y-\hat y|$：对异常值鲁棒，但在 0 处不可导、梯度恒定。

**Huber Loss**：二者折中，误差小时用 MSE（平滑）、误差大时用 MAE（抗噪）：

$$L_\delta(e)=\begin{cases}\frac{1}{2}e^2 & |e|\le\delta\\ \delta(|e|-\frac{1}{2}\delta) & |e|>\delta\end{cases}$$

## 分类损失

**二元交叉熵 BCE** $L=-[y\log\hat y+(1-y)\log(1-\hat y)]$，配 sigmoid 用于二分类/多标签。

**交叉熵 CE（多分类）** $L=-\sum_k y_k\log\hat y_k$，配 softmax。它等价于最大似然（见 `ml-linear`/`math-prob`），且 softmax+CE 的梯度 $\hat y-y$ 简洁、避免单独 sigmoid 的饱和问题。

**Focal Loss**：解决类别极度不平衡（如目标检测前景/背景 1:1000）：

$$L=-\alpha(1-\hat y_t)^\gamma\log\hat y_t$$

$\gamma>0$ 降低易分样本的权重，让模型聚焦难分样本。

## 分布与对比损失

**KL 散度** $D_{KL}(P\|Q)=\sum_x P(x)\log\frac{P(x)}{Q(x)}$：衡量两个概率分布差异，非对称。VAE、知识蒸馏、RL（KL 惩罚）大量使用。交叉熵 = 熵 + KL，故最小化 CE 等价于让预测分布逼近真实分布。

**InfoNCE（对比损失）**：对比学习/自监督的核心（如 MoCo/SimCLR/CLIP）：

$$L=-\log\frac{\exp(q\cdot k_+/\tau)}{\sum_{i}\exp(q\cdot k_i/\tau)}$$

温度系数 $\tau$ 调节分布锐度，把正样本对拉近、负样本对推远（见 `contrastive`）。

## Label Smoothing

把 one-hot 硬标签软化：$y_k'=(1-\epsilon)y_k+\epsilon/K$。防止模型对训练标签过度自信，改善泛化与校准，Transformer 训练常用。

## 选型速查表

| 场景 | 推荐损失 |
|---|---|
| 回归、无异常值 | MSE |
| 回归、有异常值 | MAE / Huber |
| 二分类 | BCE |
| 多分类 | CE + softmax |
| 类别不平衡 | Focal / 加权 CE |
| 分布匹配/蒸馏 | KL |
| 对比/检索 | InfoNCE / Triplet |
| 防止过度自信 | Label Smoothing |

## 面试追问链

- **Q：损失/代价/目标函数区别？** → 单样本 / 全样本平均 / 代价+正则。
- **Q：MSE 和 MAE 怎么选？** → MSE 平滑但对异常值敏感；MAE 鲁棒但 0 处不可导。Huber 折中。
- **Q：分类为什么用交叉熵不用 MSE？** → CE 对应最大似然，配 softmax 梯度简洁、避免饱和；MSE 配 sigmoid 学习慢。
- **Q：Focal Loss 解决什么？** → 类别极不平衡，降低易分样本权重、聚焦难样本。
- **Q：KL 散度对称吗？** → 不对称，$D_{KL}(P\|Q)\ne D_{KL}(Q\|P)$；JSD 是对称版本。
- **Q：InfoNCE 中温度的作用？** → $\tau$ 越小分布越尖锐、更关注难负样本；过大则区分度下降。
- **Q：Label Smoothing 为什么有效？** → 软化硬标签、防止过度自信、提升泛化与概率校准。

## 推荐学习资源

- [《Deep Learning》Goodfellow 等](https://www.deeplearningbook.org/)
- [PyTorch 官方文档 —— Loss functions](https://pytorch.org/docs/stable/nn.html#loss-functions)
- [Focal Loss 论文 (arXiv:1708.02002)](https://arxiv.org/abs/1708.02002)
- [SimCLR 论文 (arXiv:2002.05709)](https://arxiv.org/abs/2002.05709)

## 关联技能点

→ `ml-linear`、`math-prob`、`contrastive`、`dl-cnn`、`dl-rnn`、`transformer`
