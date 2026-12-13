+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型量化"
skill_id = "quant"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "模型量化：PTQ/QAT、INT8/INT4、GPTQ/AWQ/SmoothQuant/bitsandbytes 工具链、量化感知训练与精度-速度权衡，含方法对比、代码与面试追问链。"
math = true
+++

# quant

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`quant`

## 技能概述

量化把模型权重/激活从 FP32 降到 INT8/INT4，显著减小模型体积、加速推理、降显存。核心挑战是精度损失：低比特表示范围有限，需选择量化策略与校准方法。两大范式：**PTQ**（训练后量化，无需重训，简单）和 **QAT**（量化感知训练，精度更高但需训练）。

```mermaid
flowchart TD
    A[FP32 模型] --> B{量化范式}
    B -->|PTQ| C[校准后直接量化<br/>GPTQ/AWQ/SmoothQuant]
    B -->|QAT| D[插入伪量化节点训练]
    C --> E[INT8/INT4 模型]
    D --> E
    E --> F[推理加速/省显存]
```

## 量化方法

| 方法 | 类型 | 特点 |
|---|---|---|
| PTQ 校准 | 训练后 | MinMax/Entropy 校准，简单 |
| GPTQ | 训练后权重量化 | 二阶信息，逐层量化，LLM 常用 |
| AWQ | 训练后 | 激活感知，保护显著权重 |
| SmoothQuant | 训练后 | 平滑激活异常值，权重激活都量化 |
| QAT | 量化感知训练 | 模拟量化误差训练，精度最高 |
| bitsandbytes | 工具链 | NF4/INT8 量化，QLoRA 基础 |

## 关键概念

- **量化映射**：$q=\mathrm{round}(x/s)+z$，$s$ 是缩放因子、$z$ 是零点；反量化 $x=s(q-z)$。
- **对称/非对称**：对称零点为 0，非对称能更好利用范围。
- **per-tensor/per-channel**：通道级缩放精度更高。
- **INT4 与 NF4**：4 比特，NF4 是非均匀浮点格式（QLoRA 用），更适合正态分布权重。

## 代码：对称量化骨架

```python
def quantize_int8(x):
    scale = x.abs().max() / 127
    q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return q, scale

def dequantize(q, scale):
    return q.float() * scale
```

## 面试追问链

- **Q：PTQ 和 QAT 的区别？** → PTQ 训练后直接量化（快、无需数据训练、精度略降）；QAT 训练时模拟量化误差（精度高、需训练成本）。
- **Q：为什么 LLM 量化难？** → 激活有极端异常值（outlier），少量大值主导范围，导致大部分权重精度损失；SmoothQuant/AWQ 专门处理。
- **Q：GPTQ 的核心思想？** → 用二阶（Hessian）信息指导逐层权重量化，补偿量化误差，在极低比特下保持精度。
- **Q：INT8 和 INT4 的取舍？** → INT8 精度损失小、广泛支持；INT4 压缩更狠、加速更多但精度风险大，需更精细方法（GPTQ/AWQ/NF4）。
- **Q：量化和混合精度的区别？** → 混合精度（FP16/BF16）仍是浮点；量化是降到整数（INT8/INT4），压缩与加速更激进。

## 推荐学习资源

- [GPTQ 论文](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [SmoothQuant](https://arxiv.org/abs/2211.10438)

## 关联技能点

→ `prune`、`onnx-trt`、`pt-amp`、`vllm`、`edge-infer`、`distill`

