+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练范式"
skill_id = "dl-train"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "训练范式与泛化：训练误差 vs 泛化误差、过拟合/欠拟合诊断与模型选择（验证集/K折交叉验证）、权重衰减(L2正则)、Dropout 的无偏噪声注入、优化器选择。以动手学深度学习「模型选择/权重衰减/暂退法」几节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 训练范式

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-train`

## 技能概述

训练一个模型不只是"跑梯度下降"，核心挑战是**泛化**：在没见过的数据上也要表现好。本篇围绕"训练误差 vs 泛化误差"这条主线，讲三件事：如何**诊断**过拟合/欠拟合（验证集、K 折交叉验证）、如何用正则化**对抗**过拟合（权重衰减、Dropout）、以及如何选优化器。动手学深度学习的模型选择、权重衰减、暂退法三节是主体。

```mermaid
flowchart TD
    A[训练模型] --> B[训练误差 vs 验证误差]
    B --> C{诊断}
    C -->|训练差验证也差| D[欠拟合<br/>模型太简单]
    C -->|训练好验证差| E[过拟合<br/>模型太复杂]
    D --> F[加复杂度/加特征/训更久]
    E --> G[正则化<br/>权重衰减 L2]
    E --> H[Dropout 随机置零]
    E --> I[更多数据/数据增强]
    E --> J[早停 early stopping]
    G --> K[模型选择<br/>验证集/K折交叉验证]
```

## 训练误差 vs 泛化误差

**训练误差**是模型在训练集上的误差；**泛化误差**是模型在从同一分布抽取的无限新样本上的期望误差——后者才是我们真正关心的，但永远无法精确计算，只能用**独立测试集**估计。文档用"学生背考题 vs 理解原理"的类比讲清：训练集表现好不等于泛化好（死记硬背 = 过拟合）。

模型容量与误差的关系是核心：**容量太小 → 欠拟合**（训练和测试误差都高）；**容量太大 + 数据少 → 过拟合**（训练误差低、泛化误差高）；理想是两者都低。深度学习的关键不是记住训练数据，而是获得泛化能力。

## 模型选择：验证集与 K 折交叉验证

不能用测试集调超参数（会泄露测试信息）。正确做法是把数据分三份：**训练集**（拟合参数）、**验证集**（选超参/模型）、**测试集**（最终评估，只能用一次）。数据少时用 **K 折交叉验证**：把数据分 K 份，轮流用 K-1 份训练、1 份验证，取平均误差，充分利用数据。

## 权重衰减（L2 正则化）

权重衰减通过惩罚大权重限制模型复杂度。在线性回归损失上加 $L_2$ 范数惩罚：

$$L(\mathbf{w},b)=\frac{1}{n}\sum_{i=1}^n\frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)})^2+\frac{\lambda}{2}\|\mathbf{w}\|^2$$

$\lambda\ge0$ 控制正则强度：$\lambda=0$ 无正则，$\lambda$ 越大越倾向小权重、模型越简单。梯度下降更新时，$L_2$ 惩罚等价于每步让权重额外乘以 $(1-\eta\lambda)$（逐渐"衰减"），故名权重衰减。贝叶斯视角它对应高斯先验（见 `math-prob`）。注意**只惩罚权重、通常不惩罚偏置**。

## Dropout（暂退法）

Dropout 从"**平滑性/扰动稳健性**"角度做正则：好模型应对输入的微小扰动不敏感（Bishop 证明加输入噪声等价于 Tikhonov 正则）。Srivastava 等把这一思想用到网络内部层——训练时以概率 $p$ 随机把每个中间激活置零：

$$h'=\begin{cases}0 & \text{概率 }p\\ \dfrac{h}{1-p} & \text{其余}\end{cases}$$

除以 $1-p$ 是为了保持期望 $E[h']=h$（**无偏**），避免丢弃后整体尺度变小。直觉：Dropout 破坏神经元间的"共适应性"（co-adaptation），迫使每个神经元不依赖特定邻居，类似有性生殖打散共适应基因——相当于训练了大量共享权重的子网络并取平均。

**关键点**：只在训练时开 Dropout，推理时关闭（或用 inverted dropout 的训练期缩放保证期望一致）。PyTorch `nn.Dropout(p)` 在 `model.train()` 生效、`model.eval()` 自动关闭。

## 过拟合诊断与对策

| 现象 | 训练误差 | 验证误差 | 对策 |
|---|---|---|---|
| 欠拟合 | 高 | 高 | 加大模型/更多特征/减小正则/训更久 |
| 过拟合 | 低 | 高 | 更多数据/正则(L2/Dropout)/数据增强/早停/减小模型 |
| 正常 | 低 | 低且接近训练误差 | — |

**优化器选择**：SGD + momentum 是基线；Adam/AdamW 自适应学习率、收敛快，Transformer 常用 AdamW（解耦权重衰减）。学习率调度（warmup + cosine）对稳定训练很重要。

## 代码

```python
import torch.nn as nn
import torch.optim as optim

model = nn.Sequential(
    nn.Linear(256, 128), nn.ReLU(),
    nn.Dropout(0.5),              # 训练时随机丢弃 50%
    nn.Linear(128, 10)
)

# AdamW：解耦权重衰减，Transformer 标配
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()   # 开启 dropout
# ... 训练 ...
model.eval()    # 关闭 dropout，用训练模式下的缩放
```

## 面试追问链

- **Q：训练误差低、验证误差高说明什么？** → 过拟合；对策：更多数据、正则、Dropout、早停、减小模型复杂度。
- **Q：L2 正则为什么叫权重衰减？** → 梯度更新里权重每步乘 $(1-\eta\lambda)$，逐渐衰减。
- **Q：Dropout 为什么要除以 $1-p$？** → 保持激活期望不变（无偏），否则丢弃会让整体尺度变小、训练和测试分布不一致。
- **Q：Dropout 训练和推理行为不同？** → 训练时随机置零，推理时关闭并用期望值（inverted dropout 训练期已缩放）。
- **Q：为什么不能用测试集调超参？** → 会让测试集信息泄露进模型选择，泛化估计失真；应使用验证集/K 折。
- **Q：AdamW 和 Adam 区别？** → AdamW 把权重衰减与自适应学习率解耦，正则效果更正确，Transformer 常用。

## 推荐学习资源

- [动手学深度学习：模型选择、欠拟合和过拟合（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html)
- [动手学深度学习：权重衰减（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html)
- [动手学深度学习：暂退法（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html)
- [Srivastava et al. 2014：Dropout 原始论文](https://www.cs.toronto.edu/~hinton/absps/JMLRdropout.pdf)

## 关联技能点

→ `math-prob`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
