+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Adapter / Prefix / Prompt 微调"
skill_id = "peft-adapter"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "非低秩 PEFT 谱系：Adapter、Prefix/Prompt Tuning、P-Tuning v2、(IA)³，与 LoRA 低秩路线的机制差异与取舍。"
math = true
+++

# Adapter / Prefix / Prompt 微调

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`peft-adapter`

## 技能概述

这是一类**不靠低秩重参数化**的参数高效微调（PEFT）方法：在层间插入小模块（Adapter）或在输入侧拼可训练的软提示（Prefix/Prompt Tuning），只训练新增参数。它与 LoRA 的低秩路线并列，是 PEFT 的另一大谱系。

> 本地课程《09 · PEFT 与 LoRA》内部把 PEFT 分为 1.1 总览 / 1.2 Adapter / 1.3 Prompt 系 / 1.4 LoRA 系四个平级部分——本技能对应 1.2–1.3，`lora` 对应 1.4。

## PEFT 方法谱系

```mermaid
flowchart TD
  A[PEFT 参数高效微调] --> B[增加额外参数]
  A --> C[选取部分参数]
  A --> D[重参数化]
  B --> B1[Adapter 系列<br/>AdapterFusion/Drop/MAM]
  B --> B2[Prompt 系列<br/>Prefix/Prompt/P-Tuning v2]
  B --> B3[(IA)³]
  C --> C1[BitFit 只训 bias]
  D --> D1[LoRA/QLoRA/AdaLoRA/DoRA<br/>见 lora 技能]
```

## 核心机制

**Adapter** 在每个 Transformer 层的 FFN 后插入一个 down-up 小瓶颈，先降维到 $r$ 再升回原维度，只训练瓶颈参数：

$$h \leftarrow h + W_{up}\,\mathrm{GeLU}(W_{down}\,h)$$

**Prefix Tuning** 在每层注意力的 Key/Value 前拼接可训练的前缀向量；**Prompt Tuning** 只在输入层拼软提示；**P-Tuning v2** 在每层都加，兼顾深层任务；**(IA)³** 只学习对注意力与 FFN 激活的缩放向量，参数极少。

## 方法对比

| 方法 | 训练参数 | 推理延迟 | 特点 |
| --- | --- | --- | --- |
| Adapter | 中（瓶颈层） | 略增（额外路径） | 模块化强，可组合多任务 |
| Prefix Tuning | 少 | 略增（占序列长度） | 不改底座结构 |
| Prompt Tuning | 极少 | 几乎无 | 对底座规模敏感，大模型上更稳 |
| (IA)³ | 极少 | 几乎无 | 只缩放激活 |
| LoRA（见 `lora`） | 少 | 零（可合并） | 低秩重参数化，热切换方便 |

## 与 LoRA 的取舍

LoRA 能把增量合并回底座、推理零延迟；Adapter/Prefix 系在推理时要保留额外结构或占用上下文长度，通常更慢，但在某些生成与多任务场景表达力更强。JD 会分别点名 LoRA / QLoRA / Adapter，需能说清各自机制与适用。

```python
from peft import PromptTuningConfig, get_peft_model, TaskType
config = PromptTuningConfig(
    task_type=TaskType.CAUSAL_LM,
    num_virtual_tokens=20,   # 软提示长度
    prompt_tuning_init="TEXT",
    prompt_tuning_init_text="请用中文回答：",
)
model = get_peft_model(model, config)
```

## 面试追问链

PEFT 四大类怎么分 → Adapter 为什么推理变慢 → Prefix/Prompt/P-Tuning v2 的区别（加在哪一层）→ AdapterFusion 如何组合多任务适配器 → 什么场景选 LoRA 而非 Adapter。

## 推荐学习资源

- [LoRA 原论文（含 PEFT 谱系对比）](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT 文档](https://huggingface.co/docs/peft/)

## 关联技能点

→ `lora`、`sft`、`dpo`、`quant`、`peft`
