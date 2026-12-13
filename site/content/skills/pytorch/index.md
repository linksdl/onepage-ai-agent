+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PyTorch"
skill_id = "pytorch"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "PyTorch 训练框架（复合技能）：计算图与 autograd、Dataset/DataLoader、混合精度、分布式训练、显存优化与调试，串联 pt-autograd/pt-data/pt-amp/pt-ckpt 等原子技能。"
math = false
+++

# pytorch

> **等级**：进阶 ｜ **子领域**：工具使用 ｜ **技能 ID**：`pytorch`

## 技能概述

PyTorch 是研究与工程的主流深度学习框架，动态图、Python 原生、调试友好。作为一个复合技能，它串联多个原子技能：**autograd**（自动微分）、**数据管道**（DataLoader）、**混合精度**（AMP）、**显存管理**（checkpoint/offload）、**分布式训练**（DDP/FSDP）。掌握 PyTorch 意味着能高效实现、训练、调试模型。

```mermaid
flowchart TD
    A[PyTorch 复合技能] --> B[pt-autograd<br/>计算图与反向]
    A --> C[pt-data<br/>数据管道]
    A --> D[pt-amp<br/>混合精度]
    A --> E[pt-ckpt<br/>显存与checkpoint]
    A --> F[dist-train<br/>分布式训练]
    B & C & D & E & F --> G[高效训练循环]
```

## 训练循环骨架

```python
for epoch in range(epochs):
    model.train()
    for batch in loader:
        x, y = batch
        optimizer.zero_grad()
        with torch.cuda.amp.autocast():
            out = model(x)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    validate(model, val_loader)
```

## 关键能力地图

| 能力 | 原子技能 | 要点 |
|---|---|---|
| 自动微分 | pt-autograd | 计算图、自定义梯度、no_grad |
| 数据 | pt-data | Dataset/Sampler/collate/多进程 |
| 精度 | pt-amp | FP16/BF16/FP8、GradScaler |
| 显存 | pt-ckpt | 梯度累积、checkpoint、offload |
| 分布式 | dist-train | DDP/FSDP/ZeRO |

## 调试技巧

- 显存爆炸：检查是否忘记 `no_grad`、梯度未清零、中间变量未释放；用 `torch.cuda.memory_summary()`。
- 梯度异常：用 `torch.nn.utils.clip_grad_norm_`、检查 NaN/Inf、Hook 监控梯度。
- 复现性：固定随机种子、cudnn deterministic。

## 面试追问链

- **Q：PyTorch 动态图 vs TensorFlow 静态图？** → 动态图每次前向构建计算图，调试灵活、Python 原生；静态图先定义后执行，优化与部署友好但调试难。
- **Q：zero_grad 为什么必要？** → PyTorch 梯度默认累加，不清零会把多个 batch 的梯度叠加，导致错误更新。
- **Q：no_grad 的作用？** → 关闭梯度记录，推理/冻结参数时省显存、加速。
- **Q：梯度累积怎么用？** → 小 batch 多次前向反向累积梯度，再统一 step，模拟大 batch 效果（显存受限时）。
- **Q：如何定位显存泄漏？** → 用 memory_summary 看分配，检查是否持有计算图引用（如保存 loss 用于日志）、异常张量未释放。

## 推荐学习资源

- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [PyTorch 性能调优指南](https://pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
- [动手学深度学习 PyTorch 版](https://d2l.ai/)

## 关联技能点

→ `pt-autograd`、`pt-data`、`pt-amp`、`pt-ckpt`、`dist-train`、`python`

