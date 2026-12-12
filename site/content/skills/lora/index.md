+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LoRA / QLoRA"
skill_id = "lora"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "低秩分解、秩选择、QLoRA 量化基座、Prefix Tuning/Adapter、全线性层覆盖、learns less/forgets less"
math = false
source = "sources/content/skills/lora.md"
+++

# LoRA / QLoRA

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`lora`

## 技能概述

低秩分解、秩选择、QLoRA 量化基座、AdaLoRA SVD 动态分配秩、DoRA 幅值+方向分解、Prefix/Adapter/Prompt Tuning/P-Tuning v2/(IA)³ PEFT 谱系（参数效率 100%→0.01%）、全线性层覆盖、learns less/forgets less

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 30-如何使用 PEFT库 中 LoRA？.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 33 4.2_QLoRA.pdf | PDF |
| Learning/LLMs | 30-如何使用 PEFT库 中 LoRA？.pdf | PDF |
| Learning/LLMs-Interview | 09-PEFT与LoRA.md | MD |
| Learning/LLMs-Interview | 09-PEFT与LoRA.pdf | PDF |
| LLMs/LLMs | 34-基于lora的llama2二次预训练.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 31 4.1_LoRA.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 类LoRA技术基础.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 如何使用 PEFT库 中 LoRA？
- 宁静致远 2024年01月28日 10:12
- 本文章 主要介绍 使用 LoRA 对 大模型进行 高效参数微调，涉及内容：
- • 如何使用 PEFT库 中 LoRA？
- 4 如何 向 模型 加入PEFT策略？
- • 四、PEFT库 中 LoRA 模块 代码介绍
- 1 PEFT库 中 LoRA 模块 整体实现思路
- 2 PEFT库 中 LoRA 模块 _find_and_replace() 实现思路
- 3 PEFT库 中 Lora层的 实现思路
- • 五、使用 LoRA 对 大模型进行 高效参数微调，如何进行存储？
- • 六、使用 LoRA 对 大模型进行 推理，如何进行加载？
- • 七、huggingface大模型如何加载多个LoRA并随时切换？
- PEFT库 中 LoRA 模块使用；
- PEFT库 中 LoRA 模块 代码介绍；
- 在推理时如何先进行weight的合并在加载模型进行推理；
- 注意：target_modules中的作用目标名在不同模型中的名字是不一样的。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
