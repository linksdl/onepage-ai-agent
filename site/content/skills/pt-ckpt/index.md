+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "checkpoint 与显存优化"
skill_id = "pt-ckpt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "checkpoint 与显存优化：模型保存恢复、梯度累积、显存分析、混合精度与 offload/重计算，含公式与面试追问链。"
math = false
+++

# checkpoint 与显存优化

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`pt-ckpt`

## 技能概述

训练大模型时显存是最紧的资源，稍不注意就 OOM。这个技能覆盖两类实用工程：**checkpoint 管理**（保存/恢复训练状态、断点续训）与**显存优化**（梯度累积、混合精度、激活重计算、offload、显存分析）。掌握它们才能把大模型在有限 GPU 上训起来、训稳。

主线：**显存都花在哪 → checkpoint 保存恢复 → 梯度累积 → 混合精度/重计算/offload → 显存分析工具**。

```mermaid
flowchart TD
    A[显存占用] --> A1[模型参数]
    A --> A2[梯度]
    A --> A3[优化器状态]
    A --> A4[激活值]
    A1 & A2 & A3 & A4 --> B[优化]
    B --> C[checkpoint<br/>save/load 断点续训]
    B --> D[梯度累积<br/>小batch模拟大batch]
    B --> E[混合精度 AMP]
    B --> F[激活重计算 checkpoint]
    B --> G[offload 到CPU/NVMe]
    B --> H[显存分析 torch.cuda.memory]
```

## 显存构成

训练显存 ≈ 参数 + 梯度 + 优化器状态 + 激活：
- 参数（FP16：2B/参数）；
- 梯度（2B/参数）；
- Adam 状态（FP32 动量+方差+主权重：12B/参数）；
- 激活值：随 batch/序列长/层数增长，常是最大头。

7B 模型纯参数相关就要 ~14B/参数 ≈ 98GB（混合精度 Adam，见 `dist-train`），加激活更多——必须靠分片/量化/offload。

## Checkpoint 管理

保存内容不止模型权重：还要存**优化器状态、学习率调度器状态、epoch/step、随机种子**，才能精确断点续训。格式：PyTorch `torch.save({"model":..., "optimizer":..., "epoch":...})`；大模型用分片 checkpoint（FSDP/DeepSpeed）。**增量/定期保存** + 保留最近 N 个，防止训练中断丢失进度。HuggingFace 的 `save_pretrained`/`from_pretrained` 简化模型部分（见 `hf-stack`）。

## 梯度累积

显存装不下大批次时，用**梯度累积**模拟大 batch：连续跑 $k$ 个小 batch，累加梯度（不更新），每 $k$ 步才 `optimizer.step()` 并清零。等效 batch = 小 batch × $k$。注意损失要除以 $k$ 保持尺度，BN/LayerNorm 等统计量略有差异。

```python
accum_steps = 4
optimizer.zero_grad()
for i, batch in enumerate(loader):
    loss = model(batch) / accum_steps       # 缩放
    loss.backward()                          # 梯度累积
    if (i+1) % accum_steps == 0:
        optimizer.step(); optimizer.zero_grad()
```

## 混合精度 / 重计算 / offload

- **混合精度（AMP）**：FP16/BF16 算前向反向、FP32 累加，减半显存、提速（见 `dist-train`）；
- **激活重计算（gradient checkpointing）**：前向不存中间激活，反向时重算——用**计算换显存**，可省大量激活显存，代价是约 30% 额外计算；
- **offload**：把优化器状态/参数临时卸载到 CPU 内存或 NVMe（DeepSpeed ZeRO-Offload/Infinity），用通信换显存；
- **显存池化/碎片**：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments` 减少碎片。

## 显存分析工具

- `torch.cuda.memory_allocated()/max_memory_reserved()` 看占用；
- `torch.cuda.memory_summary()` 详细报告；
- `torch.profiler` / Nsight 看显存与算子；
- 遇到 OOM 逐项排查：batch、序列长、激活、是否有张量未释放（`.detach()`/作用域）。

| 手段 | 省什么 | 代价 |
| --- | --- | --- |
| AMP | 参数/激活减半 | 精度管理 |
| 梯度累积 | 大batch显存 | 无（多步） |
| 重计算 | 激活 | 计算↑30% |
| offload | 状态/参数 | 通信慢 |

## 面试追问链

- **Q：训练显存主要花在哪？** → 参数、梯度、优化器状态、激活，激活常是大头。
- **Q：checkpoint 要保存什么才能续训？** → 模型权重+优化器状态+调度器+step+种子，缺一不可精确恢复。
- **Q：梯度累积为什么能模拟大batch？** → 多次小batch累加梯度再更新，等效大batch的梯度方向。
- **Q：梯度累积时损失为什么要除以累积步数？** → 保持梯度尺度与真实大batch一致，避免学习率失配。
- **Q：激活重计算的取舍？** → 省显存但增加约30%计算（反向时重算前向）。
- **Q：AMP 里 FP32 主权重的作用？** → 低精度计算快，FP32 累加保证更新精度、防下溢。
- **Q：OOM 怎么排查？** → 看 memory_summary、降 batch/序列、开重计算/AMP/offload、查未释放张量。
- **Q：offload 的代价？** → CPU/NVMe 与 GPU 间通信慢，用时间换显存。

## 推荐学习资源

- [PyTorch 显存管理文档](https://pytorch.org/docs/stable/cuda.html)
- [DeepSpeed ZeRO-Offload 文档](https://deepspeed.readthedocs.io/)
- [混合精度训练指南](https://pytorch.org/docs/stable/amp.html)

## 关联技能点

→ `dist-train`（分布式/分片）、`cuda`（GPU 显存模型）、`quant`（量化省显存）、`init`（初始化）、`mlops`（checkpoint 管理）、`llm-system`（推理显存）
