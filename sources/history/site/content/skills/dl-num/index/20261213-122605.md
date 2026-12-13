+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数值方法"
skill_id = "dl-num"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "数值方法：FP16/BF16/FP32 浮点格式、Loss Scaling、LogSumExp 稳定性、PTQ/QAT 量化数学，含对比表与面试追问链。"
math = false
+++

# 数值方法

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-num`

## 技能概述

深度学习训练/推理涉及大量数值计算，**数值精度与稳定性**直接影响能否收敛、是否能部署。核心知识：**浮点格式**（FP32/FP16/BF16 的位数分配与动态范围）、**混合精度训练**与 **Loss Scaling**（防 FP16 梯度下溢）、**数值稳定技巧**（LogSumExp、softmax 稳定实现避免溢出）、**量化数学**（PTQ/QAT 把权重/激活映射到低比特定点数）。这与 `quantization`、`train-framework`、`edge-infer`、`dl-tensor` 紧密相关（见 `cpp` 的内存对齐、`simd`）。

主线：**浮点格式 → 混合精度与 Loss Scaling → 数值稳定技巧 → 量化数学**。

```mermaid
flowchart TD
    A[数值计算] --> B[浮点格式<br/>FP32/FP16/BF16]
    B --> C[混合精度训练]
    C --> D[Loss Scaling<br/>防梯度下溢]
    A --> E[数值稳定<br/>LogSumExp/softmax]
    A --> F[量化<br/>PTQ/QAT]
    F --> G[INT8/INT4 部署]
```

## 浮点格式对比

| 格式 | 符号/指数/尾数 | 动态范围 | 精度 | 用途 |
| --- | --- | --- | --- | --- |
| FP32 | 1/8/23 | 大 | 高 | 训练主权重 |
| FP16 | 1/5/10 | 小（易溢出/下溢） | 中 | 混合精度计算 |
| BF16 | 1/8/7 | 大（同 FP32） | 低 | 训练（不易溢出） |
| FP8 | 1/4/3 等 | 更小 | 低 | 大模型训练/推理 |

- **FP16** 尾数多（精度较高）但指数少（范围窄），易下溢（梯度变小到 0）；
- **BF16** 指数与 FP32 相同（范围大）但尾数少（精度低），训练更稳，是 Ampere+ 主流；
- 混合精度：计算用 FP16/BF16（快、省显存），主权重/累加用 FP32（保精度）。

## 混合精度与 Loss Scaling

- **混合精度训练**：权重存 FP32 主副本，前向/反向用 FP16/BF16，优化器更新 FP32 主权重——提速省显存又保精度（见 `train-framework`）；
- **Loss Scaling**：FP16 梯度很小易下溢为 0。把 loss 乘一个缩放因子 $S$（如 1024）→ 梯度放大 → 反向传播 → 更新前除以 S 还原。BF16 因动态范围大通常不需要。

## 数值稳定技巧

- **LogSumExp**：直接算 $\log\sum e^{x_i}$ 当 $x_i$ 大时 $e^{x_i}$ 溢出。稳定做法：$\max(x)+\log\sum e^{x_i-\max(x)}$；
- **Softmax**：减去最大值（$e^{x_i-\max}$）不改变结果但防溢出；
- **交叉熵**：把 log + softmax 合并实现（log-softmax），避免 $\log 0$；
- **避免极小量相减**：数值分析中两个接近数相减放大误差，改用代数变形；
- **epsilon 保护**：除法/对数加小 $\epsilon$ 防除零/$\log 0$。

这些技巧是框架底层实现的关键（见 `dl-tensor` 的条件数/稳定性）。

## 量化数学（PTQ/QAT）

把浮点值映射到低比特定点：$q=\mathrm{clip}(\mathrm{round}(x/s)+z,\,q_{min},q_{max})$，反量化 $\hat x=s(q-z)$。

- **s（scale）** 与 **z（zero point）**：量化的步长与零点，决定映射范围；
- **PTQ（训练后量化）**：训练完直接量化，用校准数据统计范围定 s/z，简单快速但精度可能降；
- **QAT（量化感知训练）**：训练时模拟量化（fake quantization），让模型适应低精度，精度更高但需重训（见 `quantization`、`edge-infer`）；
- **per-tensor / per-channel**：量化粒度越细精度越高（见 `edge-infer` 的 INT4 per-group）；
- **溢出与饱和**：动态范围外的 clamp 造成信息损失，需合适校准。

## 面试追问链

1. **Q**：FP16 和 BF16 的区别，训练选哪个？
   **A**：FP16 尾数 10 位（精度高）但指数 5 位（范围窄，易下溢），需 Loss Scaling；BF16 尾数 7 位（精度低）但指数 8 位（范围与 FP32 相同，不易溢出），训练更稳。支持的硬件上 BF16 更省心。
2. **Q**：为什么要 Loss Scaling？
   **A**：FP16 梯度值很小易下溢为 0，导致参数不更新。放大 loss 使梯度落在 FP16 可表示范围，更新前再缩小还原，避免下溢丢失梯度。
3. **Q**：softmax 的数值稳定实现怎么做？
   **A**：计算 $e^{x_i}$ 前减去 $\max(x)$——$e^{x_i-\max}\in(0,1]$ 不会溢出，而 softmax 对平移不变，结果相同。交叉熵配合 log-softmax 避免 $\log 0$。
4. **Q**：PTQ 和 QAT 的区别？
   **A**：PTQ 训练后用校准数据直接确定量化参数，快速但精度可能下降；QAT 在训练中模拟量化让模型适应低精度，精度更高但需重新训练/微调。

## 推荐学习资源

- [混合精度训练论文 (arXiv:1710.03740)](https://arxiv.org/abs/1710.03740)
- [量化综述 (arXiv:2103.05622)](https://arxiv.org/abs/2103.05622)
- [NVIDIA BF16 说明](https://developer.nvidia.com/blog/bfloat16-and-bfloat16/)
- [Numerical Computing 经典 (NR 书)](https://numerical.recipes/)

## 关联技能点

`quantization`（模型量化）、`dl-tensor`（张量运算与矩阵分解）、`train-framework`（训练框架）、`edge-infer`（端侧推理）、`llm-system`（推理系统）、`cpp`（内存布局）、`simd`（向量化）、`dl-gen`（生成模型数学）。
