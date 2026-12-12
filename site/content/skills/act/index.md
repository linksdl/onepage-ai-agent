+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ACT"
skill_id = "act"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "CVAE 动作分块、高频双臂模仿（Action Chunking）"
math = false
source = "sources/content/skills/act.md"
+++

# ACT

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`act`

## 技能概述

CVAE 动作分块、高频双臂模仿（Action Chunking）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition-checkpoint.ipynb | IPYNB |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Smolvla A vision-language-action model for affordable and efficient robotics.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf | PDF |
| Learning/LLMs | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| Learning/LLMs-Interview | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 协同推理和行动 ReAct.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Sorbonne University, v valeo.
- Figure 1 ∣ SmolVLA.
- SmolVLA consists of a compact pretrained vision-language model, discarding the last L − N layers (scissors icon).
- The remaining layers embed three inputs: (i) language instruction, (ii) RGB image(s), and (iii) robot sensorimotor state.
- SmolVLA is pretrained on public community datasets and evaluated on low-cost robots.
- In particular, robotic policies (Zhao et al.
- We evaluate SmolVLA on both simulated environments and real-world settings on multiple tasks.
- Vision-language models (VLMs).
- Typically, VLMs (Alayrac et al.
- Other works have shown the benefits of not relying on pretrained vision encoders (Bavishi et al.
- Several works aim to reduce training costs by using smaller, more diverse datasets (Liu et al.
- Korrapati, 2024; Yao et al.
- Vision-language-action models (VLAs).
- Early efforts such as Octo (Team et al.
- In this, both Black et al.
- Recently, Pertsch et al.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
