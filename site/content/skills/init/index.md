+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "参数初始化"
skill_id = "init"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "参数初始化：为什么初始化决定训练能否开始，梯度消失/爆炸与对称性破坏问题，Xavier/Glorot 与 Kaiming/He 初始化的推导与选择，正交初始化与预训练即初始化。以动手学深度学习「数值稳定性和模型初始化」一节为主体，含公式、代码与面试追问链。"
math = true
+++

# 参数初始化

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`init`

## 技能概述

参数初始化看似只是"给权重填个初始值"，实则决定了训练能否开始、能否稳定。糟糕的初始化会导致**梯度消失/爆炸**（信号在深层被放大或淹没）和**对称性破坏失败**（同一层神经元学到完全相同的东西）。好的初始化让前向激活和反向梯度的方差在各层间保持稳定，这是深层网络可训练的前提。

```mermaid
flowchart TD
    A[参数初始化] --> B{初始化不当会怎样?}
    B -->|方差逐层缩小| C[梯度消失<br/>sigmoid 饱和 / 深层无梯度]
    B -->|方差逐层放大| D[梯度爆炸<br/>激活值溢出 / loss NaN]
    B -->|权重全相同| E[对称性问题<br/>神经元学到相同特征]
    C --> F[Xavier 初始化<br/>前向+反向方差折中<br/>适配 tanh/sigmoid]
    D --> G[Kaiming 初始化<br/>针对 ReLU 半激活]
    E --> H[随机小值打破对称]
    F --> I[正交初始化 / 预训练初始化]
    G --> I
```

## 梯度消失与梯度爆炸

深层网络是大量矩阵乘与非线性函数的复合。若每层激活的方差被持续缩小，传到浅层的梯度趋近 0（**梯度消失**）——sigmoid 是常见元凶，其两端饱和区导数接近 0，多层连乘后梯度指数衰减。若方差被持续放大，激活值或梯度指数增长（**梯度爆炸**），导致 loss 变 NaN、数值溢出。

文档用 $y=2\mathbf{x}^\top\mathbf{x}$ 与 sigmoid 导数曲线直观展示了：sigmoid 在 $|x|$ 稍大处导数几乎为 0，是其不再用作隐藏层激活、改用 ReLU 的原因之一（见技能 `activation`）。

## 对称性问题

若把一层的所有权重初始化为**相同的值**，那么每个神经元的输出、梯度、更新都完全相同——它们会永远学到一样的特征，这一层等价于只有一个神经元。**必须用随机小值打破对称**，让不同神经元走上不同的学习轨迹。这也是为什么"全部初始化为 0"是错误做法（除非是偏置）。

## Xavier（Glorot）初始化推导

考虑一个无非线性全连接层，$o_i=\sum_{j=1}^{n_\mathrm{in}} w_{ij}x_j$，权重独立同分布、零均值方差 $\sigma^2$，输入零均值方差 $\gamma^2$。由独立性：

$$\mathrm{Var}[o_i]=n_\mathrm{in}\,\sigma^2\gamma^2$$

要让前向方差保持不变，需 $n_\mathrm{in}\sigma^2=1$；同理反向传播要让梯度方差不变，需 $n_\mathrm{out}\sigma^2=1$。两者无法同时满足，Xavier 取折中：

$$\sigma^2=\frac{2}{n_\mathrm{in}+n_\mathrm{out}}$$

即从 $U\!\left(-\sqrt{6/(n_\mathrm{in}+n_\mathrm{out})},\ \sqrt{6/(n_\mathrm{in}+n_\mathrm{out})}\right)$（或同方差正态分布）采样。Xavier 假设激活在原点附近近似线性，适合 **tanh / sigmoid**。

## Kaiming（He）初始化

ReLU 会丢掉约一半的负半轴激活，使方差再打个折。Kaiming 针对 ReLU 系激活重新推导，前向保持方差取

$$\sigma^2=\frac{2}{n_\mathrm{in}}\quad(\text{He Normal}),\qquad U\!\left(-\sqrt{6/n_\mathrm{in}},\sqrt{6/n_\mathrm{in}}\right)\ (\text{He Uniform})$$

这是 PyTorch `nn.init.kaiming_normal_` 的默认值，也是用 ReLU/GELU 的网络（CNN、Transformer FFN）的标准选择。Leaky ReLU 可加 $1/a^2$ 修正（$a$ 为负斜率）。

## 其它初始化

- **正交初始化**：权重初始化为正交矩阵，理论上保持范数、梯度更稳定，常用于 RNN 和极深网络。
- **常数/零初始化**：偏置常初始化为 0（或 ReLU 网络里给个小正数避免 dead neuron）；权重不能全零。
- **预训练即初始化**：用预训练权重初始化下游模型，是最强的"初始化"——起点已在好的参数区域，收敛快、数据需求少（迁移学习的核心）。

## PyTorch 代码

```python
import torch.nn as nn

linear = nn.Linear(256, 128)

nn.init.xavier_uniform_(linear.weight)   # tanh/sigmoid
nn.init.xavier_normal_(linear.weight)
nn.init.kaiming_normal_(linear.weight, nonlinearity='relu')  # ReLU 默认
nn.init.kaiming_uniform_(linear.weight, a=0.01)              # LeakyReLU
nn.init.zeros_(linear.bias)              # 偏置置零
# 正交初始化
nn.init.orthogonal_(linear.weight)
```

## 面试追问链

- **Q：为什么不能把权重全初始化为 0？** → 对称性问题：同层所有神经元输出/梯度相同，永远学到相同特征。
- **Q：Xavier 和 Kaiming 怎么选？** → tanh/sigmoid 用 Xavier（$\frac{2}{n_{in}+n_{out}}$）；ReLU 系用 Kaiming（$\frac{2}{n_{in}}$），因 ReLU 丢弃负半轴。
- **Q：Xavier 为什么要折中？** → 前向方差不变需 $n_{in}\sigma^2=1$，反向需 $n_{out}\sigma^2=1$，一般 $n_{in}\ne n_{out}$，只能取平均折中。
- **Q：梯度消失/爆炸怎么解决？** → 合适初始化 + ReLU 系激活 + 归一化层(BN/LN) + 残差连接 + 梯度裁剪(爆炸)。
- **Q：Bias 怎么初始化？** → 通常置 0；ReLU 网络有时给小正数避免神经元一开始死亡。
- **Q：预训练权重算初始化吗？** → 是最有效的初始化——把在大数据上学到的表示迁移到下游，收敛更快、泛化更好。

## 推荐学习资源

- [动手学深度学习：数值稳定性和模型初始化（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/numerical-stability-and-init.html)
- [《Deep Learning》Goodfellow 等](https://www.deeplearningbook.org/)
- [PyTorch 官方文档 —— nn.init](https://pytorch.org/docs/stable/nn.init.html)
- [Stanford CS231n 计算机视觉](https://cs231n.stanford.edu/)

## 关联技能点

→ `activation`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
