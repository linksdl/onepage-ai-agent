+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "剪枝"
skill_id = "prune"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "结构化/非结构化剪枝、稀疏训练、迭代幅度剪枝、Lottery Ticket 假设与剪枝微调，含方法对比、代码与面试追问链。"
math = false
+++

# prune

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`prune`

## 技能概述

模型剪枝通过去掉不重要的权重/结构来压缩模型、加速推理。分两大派：**非结构化剪枝**（去掉单个权重，产生稀疏矩阵，需专用硬件/库才能加速）和**结构化剪枝**（去掉整通道/整层，直接用常规硬件加速）。核心问题：按什么标准判断"不重要"、剪多少、剪完怎么微调恢复精度。

```mermaid
flowchart TD
    A[预训练模型] --> B{剪枝粒度}
    B -->|非结构化| C[按权重幅度剪枝<br/>产生稀疏]
    B -->|结构化| D[按通道/滤波器范数剪枝]
    C & D --> E[剪枝后微调<br/>恢复精度]
    E --> F[迭代剪枝: 剪一点训一点]
    F --> G[压缩模型]
```

## 剪枝方法

| 方法 | 粒度 | 判据 | 硬件加速 |
|---|---|---|---|
| 幅度剪枝 | 非结构化 | $|w|$ 小于阈值置零 | 需稀疏库 |
| 通道剪枝 | 结构化 | 通道范数/L1 | 直接加速 |
| 迭代幅度剪枝（IMP） | 非结构化 | 多轮剪枝+重训 | 需稀疏库 |
| Lottery Ticket | 非结构化 | 找可独立训练到原精度的子网络 | 研究价值 |

## 关键概念

- **幅度剪枝**：假设绝对值小的权重不重要，简单有效。
- **结构化剪枝**：按通道/滤波器整体剪，保持规则结构，能直接用 BLAS/GPU 加速。
- **迭代剪枝**：一次性剪太多会掉点严重；分多轮，每轮剪一点再微调。
- **稀疏训练**：训练时加稀疏正则（如 L1），让模型天然趋向稀疏。

## 代码：幅度剪枝骨架

```python
import torch
def magnitude_prune(model, sparsity=0.5):
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'weight' not in name: continue
            flat = param.data.abs().flatten()
            threshold = torch.quantile(flat, sparsity)
            mask = param.data.abs() > threshold
            param.data.mul_(mask.float())   # 置零
    return model
# 剪枝后需微调恢复精度
```

## 面试追问链

- **Q：结构化 vs 非结构化剪枝？** → 非结构化剪单个权重、压缩率高但需稀疏硬件/库；结构化剪整通道、直接用常规硬件加速但压缩率较低。
- **Q：为什么幅度小的权重可以不重要？** → 直觉是小权重对输出贡献小；幅度剪枝简单且有理论/经验支持。
- **Q：为什么要迭代剪枝？** → 一次剪太多破坏网络、精度难恢复；分多轮剪枝+微调能保持精度同时达到高稀疏度。
- **Q：Lottery Ticket 假设是什么？** → 大模型里存在稀疏子网络（中奖彩票），从头单独训练就能达到原模型精度；剪枝是找到它。
- **Q：剪枝和量化的区别？** → 剪枝去掉权重（稀疏/结构），量化降低权重精度（FP32→INT8）；二者可叠加使用。

## 推荐学习资源

- [Learning weights for deep networks（Han et al. 剪枝综述）](https://arxiv.org/abs/1512.08571)
- [The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635)
- [torch.nn.utils.prune 文档](https://pytorch.org/docs/stable/nn.html#torch-nn-utils-prune)

## 关联技能点

→ `quant`、`distill`、`pt-amp`、`edge-infer`、`vllm`、`model-merge`

