+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模仿学习"
skill_id = "il"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "BC/Diffusion Policy、动作表征、多模态、数据效率"
math = false
source = "sources/content/skills/il.md"
+++

# 模仿学习

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`il`

## 技能概述

BC/Diffusion Policy、动作表征、多模态、数据效率

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf | PDF |
| LLMs/llm-cookbook | 4.检查输入-监督 Moderation.ipynb | IPYNB |
| LLMs/llm-cookbook | 5.处理输入-思维链推理 Chain of Thought Reasoning.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 3-filter-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 3-filter-notebook-checkpoint.ipynb | IPYNB |
| AI Basics/动手学强化学习 | IL&DRL_ERIC.pptx | PPTX |
| AI Basics/动手学强化学习 | dyna.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- OpenVLA variants fine-tuned for ManiSkill3.
- ManiSkill3 to evaluate RPD.
- The camera perspectives shown in Fig.
- ManiSkill3 calls this the human camera.
- Diffusion Policy unstable.
- Middle: Increase depth could be harmful to the model performance.
- Diffusion Policy in Robotics.
- Diffusion Policy in transformer architecture fails to scale up.
- Policy, we leverage MetaWorld as our testbed.
- Top: Overview of Our ScaleDP.
- Bottom: Details of our ScaleDP block.
- Cross-attention block.
- Adaptive Layer Norm (AdaLN) block.
- Non-causal Attention.
- ScaleDP-S, ScaleDP-B, ScaleDP-L, and ScaleDP-H.
- Table I gives details of the configs.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
