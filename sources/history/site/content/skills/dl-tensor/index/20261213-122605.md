+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "张量运算与矩阵分解"
skill_id = "dl-tensor"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "张量运算与矩阵分解：einsum、条件数与数值稳定性、正交初始化、低秩近似与 LoRA，含对比表与面试追问链。"
math = false
+++

# 张量运算与矩阵分解

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-tensor`

## 技能概述

深度学习本质是**张量运算与矩阵分解**。核心工具：**einsum** 用简洁记号表达复杂多维张量收缩（注意力、batch 矩阵乘）；**条件数与数值稳定性**决定计算是否会放大误差（见 `dl-num`）；**正交初始化**保持信号在深层网络中稳定传播；**低秩近似**（SVD 等）既是压缩基础也是 **LoRA** 微调的理论根基（见 `ft-tools`、`quantization`）。这些是理解 Transformer、优化与模型压缩的数学底座（见 `ml-math`、`linear-algebra`）。

主线：**einsum 张量收缩 → 条件数与稳定性 → 正交初始化 → 低秩近似 → LoRA**。

```mermaid
flowchart TD
    A[张量运算] --> B[einsum<br/>多维收缩]
    A --> C[条件数<br/>误差放大]
    C --> D[数值稳定性]
    A --> E[正交初始化<br/>稳定信号传播]
    A --> F[低秩近似 SVD]
    F --> G[LoRA 微调]
    F --> H[模型压缩]
```

## einsum（爱因斯坦求和）

einsum 用下标记号表达张量运算，避免繁琐的 reshape/transpose：

- 矩阵乘：$C_{ij}=\sum_k A_{ik}B_{kj}$ → `np.einsum('ik,kj->ij', A, B)`；
- batch 矩阵乘：`'bik,bkj->bij'`；
- 注意力 $QK^T$：`'bqhd,bkhd->bqhk'`（多头维度对齐）；
- 求迹、外积、逐元素乘、转置都能表达。

**优势**：简洁、避免中间张量、表达力强（PyTorch `torch.einsum`、einops 库）。读懂下标重复（求和）与输出下标是关键是。

## 条件数与数值稳定性

- **矩阵条件数** $\kappa(A)=\|A\|\cdot\|A^{-1}\|$，衡量"病态"程度——$\kappa$ 大表示小输入扰动会被放大成大输出误差；
- **影响**：求解线性方程、矩阵求逆、优化收敛都受条件数影响；病态矩阵导致数值不稳定（见 `dl-num` 的 LogSumExp、epsilon 保护）；
- **对策**：正则化（加 $\lambda I$ 改善条件数，如岭回归）、归一化/白化、SVD 截断小奇异值、稳定算法（QR 而非正规方程）。

## 正交初始化

- 用**正交矩阵**（$W^TW=I$）初始化权重，使线性层保持范数（等距变换），避免前向激活爆炸/消失、反向梯度爆炸/消失；
- 对深层网络/RNN 尤其重要（见 `ml-math` 的梯度问题）；
- 实现：QR 分解随机矩阵取 Q，或 SVD；缩放增益（gain）适配激活函数（如 ReLU 用 $\sqrt 2$）。

## 低秩近似与 LoRA

- **SVD**：$W=U\Sigma V^T$，保留最大的 k 个奇异值得到最优低秩近似 $W\approx U_k\Sigma_k V_k^T$（Frobenius 范数意义下最优，Eckart–Young 定理）；
- **低秩的意义**：很多权重矩阵**内在秩低**（冗余），可用小得多的参数近似；
- **LoRA**：冻结预训练权重 $W_0$，只训练低秩增量 $\Delta W=BA$（$B\in\mathbb{R}^{d\times r}, A\in\mathbb{R}^{r\times k}$，$r\ll d$），大幅减少可训练参数，抗灾难性遗忘（见 `ft-tools`、`cpt`）；
- **压缩**：低秩分解 + 量化结合压缩模型（见 `quantization`）；
- **秩的选择**：r 越小越省但表达力受限，需按任务调。

## 面试追问链

1. **Q**：einsum 相比普通矩阵运算的优势？
   **A**：用下标记号统一表达多维张量的收缩/转置/广播，代码简洁、不易出错、避免中间张量开销；注意力里的 batch×head×seq 多维乘用 einsum/einops 尤其清晰。
2. **Q**：条件数大意味着什么？
   **A**：矩阵接近奇异，输入的小扰动/舍入误差会被放大成大输出误差，导致数值不稳定、求解不准、优化困难。对策：正则化、白化、SVD 截断、用稳定算法。
3. **Q**：为什么要正交初始化？
   **A**：正交矩阵是等距变换（保持范数），让信号在深层网络前向/反向传播时不爆炸也不消失，改善深层/RNN 的训练稳定性。
4. **Q**：LoRA 为什么有效？
   **A**：预训练权重更新矩阵 $\Delta W$ 往往内在低秩，用两个小矩阵 $B A$（秩 r 远小于原维度）就能近似，只训这少量参数即可适配新任务，省参数省显存且抗遗忘。

## 推荐学习资源

- [3Blue1Brown 线性代数的本质](https://www.3blue1brown.com/topics/linear-algebra)
- [MIT OCW 线性代数 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/)
- [LoRA 论文 (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685)
- [einops 库文档](https://einops.rocks/)

## 关联技能点

`dl-num`（数值方法）、`quantization`（模型量化）、`ft-tools`（微调工具）、`cpt`（继续预训练）、`ml-math`（数学基础）、`linear-algebra`（线性代数）、`train-framework`（训练框架）、`attention`（注意力机制）。
