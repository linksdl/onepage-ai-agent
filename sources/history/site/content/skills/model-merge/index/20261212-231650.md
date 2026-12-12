+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型融合"
skill_id = "model-merge"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "mergekit、Task Arithmetic"
math = false
source = "sources/content/skills/model-merge.md"
+++

# 模型融合

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`model-merge`

## 技能概述

mergekit、Task Arithmetic

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3. 用一个简单的界面完成NLP任务 NLP tasks with a simple interface.ipynb | IPYNB |
| LLMs/LLMs | 《知识图谱与大模型融合实践研究报告》.pdf | PDF |
| AI Basics/动手学强化学习 | AVID Learning Multi-Stage Tasks viaPixel-Level Translation of Human Videos.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | A Survey of Embodied AI：From Simulators to Research Tasks.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | sarm_subtask_annotation_code_explained_zh.md | MD |
| Learning/LLMs | 3. 用一个简单的界面完成NLP任务 NLP tasks with a simple interface.ipynb | IPYNB |
| Learning/LLMs | 《知识图谱与大模型融合实践研究报告》.pdf | PDF |
| Learning/LLMs-Interview | 3. 用一个简单的界面完成NLP任务 NLP tasks with a simple interface.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大脑+小脑算法与实战全栈教程 一年期.pdf`（sha `576dc937f3d1`）· 第4页

第⼀阶段：技术研究主要聚焦于抓取位姿检测（Grasp Pose Detection），通过点云或图像预测合适的末端执⾏器姿
态，实现静态物体的抓取。然⽽这⼀阶段的策略多为单步决策，缺乏对任务上下⽂和动作序列的建模，难以胜任复杂
操作任务。
第⼆阶段：技术研究逐步迈⼊⾏为克隆（Behavior Cloning）阶段，机器⼈可以借助专家演示数据学习从感知到控制的
端到端映射，具备了模仿⼈类完成复杂任务的能⼒。但这⼀阶段也暴露出了泛化能⼒弱、误差累积、在多⽬标场景中
表现不佳等问题。
第三阶段：2023年兴起的Diffusion Policy⽅法引⼊了序列建模的范式创新。它通过扩散模型⽣成整个动作轨迹，从⽽
更好地捕捉任务执⾏中的时序结构与多样性，⼤幅提升了策略的稳定性与泛化能⼒。进⼀步地，2024年时随着⼤模型
技术的发展，具身智能进⼊了Vision-Language-Action（VLA）模型阶段。这⼀阶段强调多模态协同与任务泛化能⼒的
提升，代表性⼯作如 OpenVLA、RT-2、PI0 等。这些VLA模型融合了视觉感知、语⾔理解与动作⽣成模块，使机器⼈
能够“听得懂⼈类指令、看得懂真实世界、做得出合理动作”。相⽐于前两阶段的⽅法，VLA不仅能完成复杂任务，还
⽀持零样本或⼩样本的快速泛化，体现出从“感知+控制”向“感知+推理+⾏动”的范式跃迁。

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大脑+小脑算法与实战全栈教程.pdf`（sha `f65909e5b22e`）· 第4页

表现不佳等问题。
第三阶段：2023年兴起的Diffusion Policy⽅法引⼊了序列建模的范式创新。它通过扩散模型⽣成整个动作轨迹，从⽽
更好地捕捉任务执⾏中的时序结构与多样性，⼤幅提升了策略的稳定性与泛化能⼒。进⼀步地，2024年时随着⼤模型
技术的发展，具身智能进⼊了Vision-Language-Action（VLA）模型阶段。这⼀阶段强调多模态协同与任务泛化能⼒的
提升，代表性⼯作如 OpenVLA、RT-2、PI0 等。这些VLA模型融合了视觉感知、语⾔理解与动作⽣成模块，使机器⼈
能够“听得懂⼈类指令、看得懂真实世界、做得出合理动作”。相⽐于前两阶段的⽅法，VLA不仅能完成复杂任务，还
⽀持零样本或⼩样本的快速泛化，体现出从“感知+控制”向“感知+推理+⾏动”的范式跃迁。
第四阶段：进⼊ 2025 年以来，业界与学界开始进⼀步探索 VLA 模型与强化学习（RL）、世界模型（World Model）、
触觉感知（Tactile Sensing） 等模块的融合，试图弥补当前VLA模型“只能理解不能反馈”、“只能关注当下不能看⻅未
来”“只能看不能触”的局限。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/VLA+RL算法与实战课程（一年期）.pdf`（sha `403490643197`）· 第7页

本课程不仅讲解VLA与RL的核⼼理论，还通过实战引导学员完成代码实现，复现经典论⽂中的实验，培养独⽴解决实
际问题的能⼒。
VLA属于具身智能领域的第⼀代技术，⽽VLA + RL 的结合标志着具身智能2.0时代的到来。课程将重点讲解如何在VLA
和RL之间建⽴有效的协同关系，包括：
让VLA的语义理解能⼒与RL的策略学习能⼒深度融合；
使⽤VLA的预训练信息引导RL的探索过程；
深⼊探讨RL中的reward model设计及其对优化的影响；
通过RL的奖励信号修正VLA策略的执⾏稳定性；
⽐较VLA + Ofﬂine RL与VLA + Online RL的不同应⽤场景与优化⽅法；
这是当前顶级会议论⽂中最常⻅的创新切⼊点。
课程内容覆盖：
📌  核⼼算法：
Transformer VLA架构（如OpenVLA、pi0.5、Gr00tN1.5等）；
强化学习算法：PPO、SAC、TD3、Q-learning等；
📌  ⾼阶⼯具链：
Libero、RLinf、SimpleVLA+RL等仿真环境与⼯具
深度讲解强化学习中的难点,ORM/PRM奖励设计、鲁棒性、安全约束等；
模型融合范式：包括Reward Shaping、Critic Network引导、Policy Lifting等⽅法；
2) VLA + RL的多样化结合⽅案
3）从环境搭建到完整科研闭环
发起拼团
单独购买
 距离活动结束仅剩 34 天 02 : 47 : 41详情 ⽬录

