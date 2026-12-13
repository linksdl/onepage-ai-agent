+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "深度学习优化"
skill_id = "dl-opt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 14:08"
version = 2
description = "深度学习优化器：从 SGD 到 Momentum、AdaGrad、RMSProp、Adam/AdamW 的演进与公式，学习率调度（warmup/cosine/阶梯）、梯度裁剪与训练稳定性，并延伸到 Muon/SOAP 等现代矩阵优化器。以动手学深度学习优化章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 深度学习优化

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-opt`

## 技能概述

优化器决定"参数沿什么方向、走多大步更新"。深度学习的优化从朴素 SGD 出发，针对两个核心难题演进：**条件数不佳**（不同方向曲率差异大，SGD 震荡）和**学习率难调**。动量用惯性加速，AdaGrad/RMSProp 为每个参数自适应缩放学习率，Adam 把两者结合成为默认选择。再到学习率调度、梯度裁剪保证训练稳定。

一句话串起：**SGD → +动量（惯性）→ +二阶矩自适应（RMSProp）→ Adam（动量+自适应+偏差校正）→ AdamW（解耦权重衰减）**。

```mermaid
flowchart TD
    A[SGD<br/>x -= ηg] --> B[Momentum<br/>v=βv+g<br/>惯性加速/减震荡]
    B --> C[AdaGrad<br/>按累计平方梯度缩放<br/>学习率单调衰减]
    C --> D[RMSProp<br/>指数平均平方梯度<br/>解决AdaGrad衰减过快]
    D --> D2[Adadelta<br/>无需预设学习率<br/>用参数变化率定步长]
    B --> E[Adam<br/>一阶动量v + 二阶矩s<br/>+偏差校正]
    D --> E
    E --> F[AdamW<br/>权重衰减与自适应解耦]
    F --> G[现代优化器<br/>Muon/SOAP 矩阵级]
    H[学习率调度<br/>warmup/cosine/step] -.-> A
    I[梯度裁剪<br/>防爆炸] -.-> A
```

## SGD 与条件数问题

小批量 SGD：$\mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\eta\mathbf{g}_t$。问题是当损失曲面"条件数不佳"（某个方向曲率极大、另一个极小，像狭长峡谷），SGD 会在陡峭方向来回震荡、在平缓方向进展缓慢。文档用二次凸函数 $f(x)=x_1^2+10x_2^2$ 展示了这种现象。

## Momentum（动量）

动量用指数加权移动平均累积历史梯度，相当于给更新加了"惯性"：

$$\mathbf{v}_t\leftarrow\beta\,\mathbf{v}_{t-1}+\mathbf{g}_t,\qquad \mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\eta\,\mathbf{v}_t$$

$\beta$ 常取 0.9。直觉：梯度方向一致的维度动量累积、加速前进；方向反复横跳的维度动量相互抵消、抑制震荡。有效步长放大约 $\frac{1}{1-\beta}=10$ 倍，故学习率要相应调小。Nesterov 动量先"看一步"再更新，收敛更好。

## AdaGrad 与 RMSProp

**AdaGrad** 用累计平方梯度为每个参数缩放学习率：$\mathbf{s}_t\leftarrow\mathbf{s}_{t-1}+\mathbf{g}_t^2$，$\mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\frac{\eta\,\mathbf{g}_t}{\sqrt{\mathbf{s}_t}+\epsilon}$。频繁更新的参数学习率自动变小、稀疏参数保持较大——适合稀疏数据。但 $\mathbf{s}_t$ 单调增导致学习率最终趋 0，训练后期停滞。

**RMSProp** 改用指数加权平均，解决 AdaGrad 衰减过快：

$$\mathbf{s}_t\leftarrow\gamma\,\mathbf{s}_{t-1}+(1-\gamma)\mathbf{g}_t^2,\qquad \mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\frac{\eta\,\mathbf{g}_t}{\sqrt{\mathbf{s}_t}+\epsilon}$$

**Adadelta** 更进一步，**完全去掉学习率超参**：维护梯度平方的泄漏平均 $\mathbf{s}_t$ 和参数变化量平方的泄漏平均 $\Delta\mathbf{x}_t^2$，用两者之比自适应缩放步长——$\mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\frac{\sqrt{\Delta\mathbf{x}_{t-1}^2+\epsilon}}{\sqrt{\mathbf{s}_t+\epsilon}}\mathbf{g}_t$。它靠"参数自身的变化率"定步长，无需预设 $\eta$，但实现更复杂，现已较少使用。

## Adam：动量 + 自适应（文档核心）

Adam 同时维护一阶矩（动量）$\mathbf{v}_t$ 和二阶矩 $\mathbf{s}_t$：

$$\mathbf{v}_t=\beta_1\mathbf{v}_{t-1}+(1-\beta_1)\mathbf{g}_t,\qquad \mathbf{s}_t=\beta_2\mathbf{s}_{t-1}+(1-\beta_2)\mathbf{g}_t^2$$

典型 $\beta_1=0.9,\beta_2=0.999$。因 $\mathbf{v}_0=\mathbf{s}_0=0$ 存在初始偏差，做**偏差校正**：

$$\hat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_1^t},\qquad \hat{\mathbf{s}}_t=\frac{\mathbf{s}_t}{1-\beta_2^t}$$

更新：

$$\mathbf{x}_t\leftarrow\mathbf{x}_{t-1}-\frac{\eta\,\hat{\mathbf{v}}_t}{\sqrt{\hat{\mathbf{s}}_t}+\epsilon}$$

Adam 兼具动量的加速和 RMSProp 的自适应，对学习率鲁棒、收敛快，是当今默认优化器。$\epsilon\approx10^{-6}$ 保数值稳定。**AdamW** 把权重衰减与自适应更新解耦（不把衰减项塞进梯度），修正了 Adam + L2 正则效果打折的问题，是 Transformer 训练标配。

## 学习率调度与稳定性

训练中逐步降低学习率能提升精度、减少过拟合；原则是要衰减，但比 $\mathcal{O}(t^{-1/2})$ 慢些更利于收敛。

- **Warmup**：训练初期学习率从 0 线性升到峰值，避免早期大梯度把模型带偏、防止发散（Transformer 必备）。
- **Cosine 衰减**：峰值后按余弦曲线平滑降到 $\eta_T$，收敛更稳。公式为
$$\eta_t=\eta_T+\frac{\eta_0-\eta_T}{2}\big(1+\cos(\pi t/T)\big),$$
  $t$ 是当前步、$T$ 是总步数，在 CV 任务里很流行。
- **阶梯衰减 / 指数衰减**：到一定 epoch 按因子下调；另有 $\eta=\eta_0(t+1)^{-1/2}$ 的平方根衰减。
- **调度时机**：每当验证进展趋稳就降学习率很有效——能让参数收敛到更小方差的解。
- **梯度裁剪**：梯度范数超过阈值就缩放（$\mathbf{g}\leftarrow\frac{\tau}{\|\mathbf{g}\|}\mathbf{g}$），防梯度爆炸，RNN/大模型常用。
- **归一化**（BN/LN，见 `norm`）平滑损失曲面，也改善优化。

## 现代矩阵优化器（延伸）

Adam 逐元素自适应，忽略参数矩阵结构。**Muon** 用 Newton-Schulz 迭代对梯度矩阵做正交化，在 LLM 训练中展现优势；**SOAP** 用 Shampoo 式二阶结构 + Adam 结合。这类"矩阵感知"优化器是当前大模型训练前沿。

## 代码

```python
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR

# AdamW + warmup + cosine（Transformer 标配）
optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01, betas=(0.9, 0.95))
scheduler = CosineAnnealingLR(optimizer, T_max=1000)

# 梯度裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step(); scheduler.step()

# 手写 Adam 更新核心
def adam_step(x, g, v, s, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    v = b1*v + (1-b1)*g
    s = b2*s + (1-b2)*g*g
    v_hat, s_hat = v/(1-b1**t), s/(1-b2**t)
    x = x - lr*v_hat/(s_hat**0.5 + eps)
    return x, v, s
```

## 面试追问链

- **Q：Momentum 解决了什么？** → 条件数不佳时的震荡；动量累积一致方向、抵消震荡方向，加速收敛。
- **Q：AdaGrad 的缺陷？** → 累计平方梯度单调增，学习率衰减到 0，后期停滞；RMSProp 用指数平均修复。
- **Q：Adadelta 有什么特别？** → 不需要预设学习率，用参数自身变化量平方与梯度平方之比自适应定步长，代价是多维护两个状态变量。
- **Q：Adam 为什么做偏差校正？** → $\mathbf{v}_0=\mathbf{s}_0=0$ 使初期估计偏小，除以 $1-\beta^t$ 修正。
- **Q：AdamW 和 Adam 区别？** → AdamW 解耦权重衰减，正则效果更正确，LLM 标配。
- **Q：为什么需要 warmup？** → 初期梯度大且不稳定，小学习率预热避免模型被带偏、训练崩溃。
- **Q：梯度裁剪解决什么？** → 梯度爆炸（尤其 RNN/深层），限制梯度范数防参数一步跳飞。
- **Q：SGD 和 Adam 怎么选？** → Adam 收敛快、对 lr 鲁棒，默认首选；SGD+momentum 泛化有时更好、CV 常用，需仔细调 lr。

## 推荐学习资源

- [动手学深度学习：优化算法章节（在线版）](https://zh.d2l.ai/chapter_optimization/)
- [Adam 论文 (arXiv:1412.6980)](https://arxiv.org/abs/1412.6980)
- [AdamW 论文 (arXiv:1711.05101)](https://arxiv.org/abs/1711.05101)
- [Boyd《Convex Optimization》](https://web.stanford.edu/~boyd/cvxbook/)

## 关联技能点

→ `norm`、`math-linear`、`math-prob`、`math-opt`、`math-info`、`math-calc`
