+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练框架"
skill_id = "train-framework"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "训练框架：Megatron-LM/DeepSpeed、ZeRO 显存优化、张量/流水线/数据并行与 3D 并行，含对比表与面试追问链。"
math = false
+++

# 训练框架

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`train-framework`

## 技能概述

大模型训练的核心矛盾是**模型/激活/优化器状态放不进单卡显存**，且算力利用率要高。现代训练框架（Megatron-LM、DeepSpeed、FSDP）通过**多维并行**和**显存优化**解决这一问题：数据并行、张量并行、流水线并行、专家并行，加上 ZeRO 分片状态、激活重计算、混合精度。选择并配置合理的并行策略，是把理论算力转化为实际吞吐的关键（也与 `scaling-law` 的算力预算、`dist-train` 的工程落地紧密相关）。

主线：**显存账本 → 并行维度 → ZeRO 分片 → 3D 并行组合 → 通信与吞吐权衡**。

```mermaid
flowchart TD
    A[大模型训练] --> B[显存构成<br/>参数/梯度/优化器/激活]
    B --> C[数据并行 DP]
    B --> D[张量并行 TP<br/>层内切分]
    B --> E[流水线并行 PP<br/>层间切分]
    C & D & E --> F[3D 并行组合]
    B --> G[ZeRO<br/>分片优化器/梯度/参数]
    G --> H[激活重计算/混合精度]
    F & H --> I[高 MFU 训练]
```

## 显存账本

训练时单卡显存大致由四部分构成（以 Adam、混合精度为例）：

- **模型参数**：FP16/BF16，$2\Phi$ 字节（$\Phi$ 为参数量）；
- **梯度**：FP16，$2\Phi$；
- **优化器状态**：FP32 的动量/方差 + FP32 主权重，$12\Phi$；
- **激活值**：与 batch、序列长度、层数相关，可用重计算（checkpointing）换显存。

合计约 $16\Phi$ + 激活——7B 模型就要 ~112GB 仅存状态，单卡放不下，必须分片/并行。

## 并行策略对比

| 策略 | 切什么 | 通信量 | 适用 |
| --- | --- | --- | --- |
| 数据并行 DP | 数据切给多卡，每卡全模型 | AllReduce 梯度（大） | 模型能放进单卡 |
| 张量并行 TP | 层内矩阵按行/列切到多卡 | 层内 AllReduce（频繁、延迟敏感） | 节点内高带宽（NVLink） |
| 流水线并行 PP | 按层切分成 stage | stage 间传激活（点对点） | 跨节点、模型很深 |
| 序列/上下文并行 SP/CP | 切分序列维度 | 环通信 | 超长序列 |
| 专家并行 EP | MoE 专家分散到多卡 | All-to-All | 稀疏大模型（见 `moe`） |
| ZeRO | 分片参数/梯度/优化器状态 | 按阶段增加 | 通用显存优化 |

- **ZeRO-1/2/3**：分别切分优化器状态 / +梯度 / +模型参数。ZeRO-3 让每卡只存一部分参数，使用前 AllGather，显存最省但通信最多（FSDP 是 PyTorch 的类似实现）；
- **3D 并行**：TP（节点内）× PP（跨节点）× DP（ZeRO），Megatron + DeepSpeed 组合，是千卡训练的标准配方。

## 流水线气泡与调度

朴素 PP 会有**气泡**（bubble）：stage 间串行依赖导致部分卡空转。优化手段：

- **微批次（micro-batch）**：把一个 batch 拆成多个微批流水，填满流水线；
- **1F1B / Interleaved**：前向反向交错、虚拟 stage，减少气泡；
- **气泡占比** ≈ $(p-1)/(m+p-1)$，$p$ 为 stage 数、$m$ 为微批数——微批越多气泡越小，但激活显存增加。

## 其它关键技术

- **混合精度**：BF16/FP16 计算 + FP32 主权重，配合 loss scaling 防下溢；
- **激活重计算**：只存部分激活，反向时重算，用算力换显存；
- **通信优化**：梯度桶、重叠通信与计算、拓扑感知排列（把通信重的 TP 放节点内）；
- **MFU（Model FLOPs Utilization）**：实际算力/理论峰值，是衡量训练效率的核心指标，好训练 MFU 可达 40%+；
- **容错**：checkpoint 保存/恢复、故障检测（见 `pt-ckpt`、`dist-train`）。

## 面试追问链

1. **Q**：为什么 7B 模型训练单卡放不下？
   **A**：Adam 混合精度下参数+梯度+优化器状态约 $16\Phi$ 字节，7B 约 112GB，还未算激活，超过单卡显存，必须 ZeRO 分片/并行。
2. **Q**：TP 和 PP 怎么选？
   **A**：TP 切层内矩阵、通信频繁延迟敏感，适合节点内 NVLink 高带宽；PP 按层切、点对点传激活，适合跨节点。两者常组合成 3D 并行。
3. **Q**：ZeRO-1/2/3 区别？
   **A**：ZeRO-1 切优化器状态，ZeRO-2 再切梯度，ZeRO-3 连参数也切分（用时 AllGather）。切得越多越省显存但通信越大。
4. **Q**：流水线气泡怎么减少？
   **A**：用更多微批次填满流水线，采用 1F1B、交错虚拟 stage 等调度；气泡占比约 $(p-1)/(m+p-1)$。
5. **Q**：什么是 MFU，为什么比"吞吐 token/s"更本质？
   **A**：MFU 是实际利用的浮点算力占硬件峰值的比例，归一化掉硬件差异，能客观比较不同集群/配置的训练效率。

## 推荐学习资源

- [Megatron-LM 论文 (arXiv:1909.08053)](https://arxiv.org/abs/1909.08053)
- [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/)
- [PyTorch FSDP 文档](https://pytorch.org/docs/stable/fsdp.html)
- [分布式训练最佳实践](https://arxiv.org/abs/2302.01318)

## 关联技能点

`dist-train`（分布式训练）、`scaling-law`（缩放定律）、`moe`（混合专家）、`pt-ckpt`（checkpoint 与显存）、`ft-tools`（微调工具）、`cuda`（CUDA 编程）、`model-merge`（模型融合）。
