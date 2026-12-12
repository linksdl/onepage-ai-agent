+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型基强化学习"
skill_id = "model-rl"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "世界模型 RL（DreamerV3/TD-MPC2/Dreamer 4）、MuZero 表征学习、想象 rollout 与 RSSM"
math = false
source = "sources/content/skills/model-rl.md"
+++

# 模型基强化学习

> **等级**：高阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`model-rl`

## 技能概述

世界模型 RL（DreamerV3/TD-MPC2/Dreamer 4）、MuZero 表征学习、想象 rollout 与 RSSM

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | 3d-vla A 3d vision-language-action generative world model.pdf | PDF |
| RL Books/RLbook2020.pdf | RLbook2020.pdf | PDF |
| LLMs/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| LLMs/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 世界模型与自动驾驶小班课（视频+答疑）.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 4.3 基于世界模型的一段式端到端.pdf | PDF |
| AI Basics/动手学强化学习 | 第12章-PPO算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 第19章-目标导向的强化学习.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Taking a step forward, recent works (Huang et al.
- What should I do next?
- Detect the knife with 3D B-box.
- Describe the task with 3D B-box.
- This[locationtokens]is?
- Pick up the red cup.
- Push the blue block into the drawer.
- What will happen if <action> ?
- Examples from our 3D Embodied Instruction Tuning Dataset.
- User: <scene>[embed]</scene> Executenow.
- User: The initial scene is <scene>[embed]</scene> Findsome snacks for me.
- Overview of our 3D-VLA pipeline.
- The left part shows our goal-generation capability.
- This generated goal state can then be fed back to our model to guide the robot control.
- Our data are curated from various sources.
- Robot Datasets: We select 12 datasets (Brohan et al.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
