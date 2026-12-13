+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "混合精度训练"
skill_id = "pt-amp"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "混合精度训练：FP16/BF16、GradScaler 与 loss scaling、梯度溢出处理、FP8 训练（E4M3/E5M2、细粒度分块缩放、DeepSeek-V3），含原理、对比表与面试追问链。"
math = true
+++

# pt-amp

> **等级**：基础 ｜ **子领域**：预训练 ｜ **技能 ID**：`pt-amp`

## 技能概述

混合精度训练（AMP）用低精度（FP16/BF16/FP8）做计算以提速省显存，同时用 FP32 保存主权重保证精度。核心难点是低精度的数值范围小、梯度容易下溢（变小到 0）或溢出（变 Inf）。GradScaler 通过 loss scaling 放大梯度避免下溢，BF16 靠更大的指数范围天然防溢出，FP8 则引入细粒度分块缩放。

```mermaid
flowchart TD
    A[FP32 主权重] --> B[转低精度计算<br/>FP16/BF16/FP8]
    B --> C[前向 + 损失]
    C --> D[GradScaler 放大 loss]
    D --> E[反向得放大梯度]
    E --> F[反缩放 + 溢出检查]
    F --> G{溢出?}
    G -->|是| H[跳过更新/调缩放]
    G -->|否| I[FP32 主权重更新]
```

## 精度格式对比

| 格式 | 位宽 | 指数位 | 特点 |
|---|---|---|---|
| FP32 | 32 | 8 | 精度高、慢、占显存 |
| FP16 | 16 | 5 | 快但范围小、易溢出/下溢 |
| BF16 | 16 | 8 | 范围同 FP32、精度低、训练稳 |
| FP8 E4M3 | 8 | 4 | 高精度低范围（激活） |
| FP8 E5M2 | 8 | 5 | 大范围低精度（梯度） |

## GradScaler 与 loss scaling

低精度下小梯度会下溢为 0。做法：前向 loss 乘一个大的 scale（如 $2^{16}$），让梯度落在可表示范围；反向后除以 scale 还原。若检测到 Inf/NaN（溢出），跳过本次更新并减小 scale；稳定一段时间后增大 scale。

## FP8 训练

FP8 动态范围极窄，需**细粒度分块缩放**（per-block/per-tensor scaling）：对权重/激活分块各自算缩放因子，避免全局缩放导致精度损失。DeepSeek-V3 等用 FP8 训练大模型，配合分块缩放与高精度累加。

## 代码：PyTorch AMP 骨架

```python
import torch
scaler = torch.cuda.amp.GradScaler()
for x, y in loader:
    optimizer.zero_grad()
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        out = model(x)
        loss = criterion(out, y)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()          # 自动调整 scale
```

## 面试追问链

- **Q：为什么用混合精度？** → 低精度计算快、省显存、可用 Tensor Core；混合精度在保持精度的同时获得这些收益。
- **Q：FP16 和 BF16 怎么选？** → FP16 精度高但范围小易溢出，需 GradScaler；BF16 范围大训练稳、无需 scaling，但精度略低；有 BF16 硬件优先 BF16。
- **Q：什么是 loss scaling？** → 放大 loss 使梯度远离下溢区，反向后还原；配合溢出检测动态调整缩放因子。
- **Q：FP8 为什么需要细粒度缩放？** → FP8 动态范围极窄，全局缩放会让大部分值精度损失；分块缩放让每块用自己的缩放因子，保留精度。
- **Q：主权重为什么用 FP32？** → 低精度更新会累积误差、小更新丢失；FP32 主权重保证更新的精确性，计算时才转低精度。

## 推荐学习资源

- [PyTorch AMP 官方文档](https://pytorch.org/docs/stable/amp.html)
- [Mixed Precision Training 论文](https://arxiv.org/abs/1710.03740)
- [DeepSeek-V3 技术报告（FP8 训练）](https://arxiv.org/abs/2412.19437)

## 关联技能点

→ `dl-num`、`pt-data`、`pytorch`、`train-stability`、`quant`、`scaling-law`

