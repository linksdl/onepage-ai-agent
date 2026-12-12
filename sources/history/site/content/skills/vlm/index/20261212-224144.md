+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLM"
skill_id = "vlm"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "视觉编码器 + 投影层 + LLM 的组合设计"
math = false
source = "sources/content/skills/vlm.md"
+++

# VLM

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`vlm`

## 技能概述

视觉编码器 + 投影层 + LLM 的组合设计

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7&8 sec4 LLM&VLM for planning.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec3_2_TS-VLM.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec3_DynRsl-VLM.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Large VLM-based Vision-Language-Action Models for Robotic Manipulation A Survey.pdf | PDF |
| LLMs-Re/Transformer专题.pdf | Transformer专题.pdf | PDF |
| LLMs-Re/LLMs 面试之模型基础专题.pdf | LLMs 面试之模型基础专题.pdf | PDF |
| LLMs-Re/LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf | PDF |
| LLMs-Re/大模型微调.pdf | 大模型微调.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Pick up the drink; 3.
- Bring it to me; 4.
- Pick up the snack; 6.
- Bring it to me; 7.
- 设计一个 “轻量级、高效率” 的视觉语言模型（TS-VLM），让它能聪明地
- 融合多摄像头数据，用自然语言回答自动驾驶相关的问题（比如 “车后右侧
- ”），同时模型要小、计算要快，能直接装在
- 以轻量高效的技术设计，实现自动驾驶多视图视觉问答，解决自动驾驶多模态
- 传统模块化系统 模块独立，易于调试，可解释 易出现级联错误，泛化能力差
- 端到端系统 联合优化，性能更强 黑盒决策，缺乏可解释性
- 早期VLMs（如CLIP、BLIP） 支持视觉-语言对齐，零样本 能力强 缺乏多视图融合机制，计算量 大
- • Q0:端到端模型的“黑箱”问题：缺乏可解释性，难以满足安全关键场景需求。
- • Q2:模型笨重，计算成本高，无法实时部署
-  构建可解释性的端到端系统，生成的答案能对应场景逻辑。
-  高效融合多视图传感器数据，准确完成自动驾驶相关的 “视觉问答任务”。
-  效率与性能平衡：设计轻量化模型，在保证多视图推理精度的同时降低计算开销，适配实时部

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
