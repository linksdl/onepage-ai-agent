+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "深度学习优化"
skill_id = "dl-opt"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Momentum/RMSProp/Adam/AdamW 解耦衰减、Warmup/Cosine/WSD 调度、Muon/SOAP 矩阵优化器、BN 与训练稳定性、梯度裁剪"
math = false
source = "sources/content/skills/dl-opt.md"
+++

# 深度学习优化

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-opt`

## 技能概述

Momentum/RMSProp/Adam/AdamW 解耦衰减、Warmup/Cosine/WSD 调度、Muon/SOAP 矩阵优化器、BN 与训练稳定性、梯度裁剪

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/Interview-for-Algorithm-Engineer | 深度学习优化方法知识点.md | MD |
| AI Basics/动手学深度学习 | adam.md | MD |
| AI Basics/动手学深度学习 | momentum_origin.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/Extra-Chapter/vlm-concatenation-finetune/README.md`（sha `f834c01ee779`）· 微调超参数设置

**学习率**

由于仅仅针对特征映射层（connector）进行训练，且conntector由于要对齐Qwen3的维度因此参数为随机初始化（理论上可以采用一些独特的初始化策略提升性能，但考虑到模型较小因此笔者没关注初始化策略）。因此学习率设置为lora中较为流行的1e-4学习率策略。

为了保障有效收敛，学习率衰减基本是必备的trick，采用的是社区比较流行的cosine学习率衰减，衰减至0。warm up为整体步长的10%（在超过1000k step的情况下固定为50）。

**batch size**

Batch size通常来说越大越好，然而由于VLM模型的文本长度太大，因此采用每卡1 batch和4梯度累加（grad accelerate），在8卡训练中等效32 Batch size。

**训练参数设置代码**

```python
training_args = TrainingArguments(
    seed=42,
    data_seed=42,
    max_steps=200,
    # num_train_epochs=1,  # 训练1个epoch 约1k steps
    per_device_train_batch_size=1,
    gradient_accumulation_steps=4,
    dataloader_pin_memory=False,
    warmup_ratio=0.1,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    weight_decay=0.01,
    logging_steps=5,
    eval_strategy="steps",
    eval_steps=0.125,
    save_strategy="steps",
    save_steps=0.125,
    save_total_limit=8,
    optim="adamw_torch",
    bf16=True,
    output_dir=f"./model/freeze_except_connector_cocovqa",
    overwrite_output_dir=False,
    report_to="swanlab",
    run_name="freeze_except_connector_cocovqa",
    remove_unused_columns=False,
    gradient_checkpointing=False,
)
```

