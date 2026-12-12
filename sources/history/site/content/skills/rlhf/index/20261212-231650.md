+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RLHF"
skill_id = "rlhf"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "偏好数据、奖励建模、PPO 对齐训练、RLAIF/Constitutional AI、对齐税"
math = false
source = "sources/content/skills/rlhf.md"
+++

# RLHF

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`rlhf`

## 技能概述

偏好数据、奖励建模、PPO 对齐训练、RLAIF/Constitutional AI、对齐税

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |
| Learning/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |
| Learning/LLMs-Interview | 11-RLHF与对齐.md | MD |
| Learning/LLMs-Interview | 11-RLHF与对齐.pdf | PDF |
| AI Basics/动手学强化学习 | 第12章-PPO算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | PPO (v3).pdf | PDF |
| LLMs-Re/LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf | PDF |
| Learning/AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 大模型（LLMs）强化学习——RLHF及其变种面
- 宁静致远 2024年01月27日 20:47
- 一、介绍一下 LLM的经典预训练Pipeline？
- • 大模型（LLMs）强化学习——RLHF及其变种面
- • 一、介绍一下 LLM的经典预训练Pipeline？
- 1 具体介绍一下 预训练（Pre-training）？
- • 三、有监督微调（Supervised Tinetuning）篇
- 1 具体介绍一下 有监督微调（Supervised Tinetuning）？
- 2 有监督微调（Supervised Tinetuning）的训练数据格式是什么样？
- 3 预训练（Pre-training） vs 有监督微调（Supervised Tinetuning）区别？
- 1 简单介绍一下 对齐（Alignment）？
- 2 如何在在预训练好的模型上进行有监督微调？
- 3 如何在有监督微调模型基础上创建一个RM模型？
- 4 如何基于RM模型使用PPO算法微调SFT模型？
- 5 instructGPT的原理，讲讲rlhf和reward？
- 2 LLaMA 2 中 Margin Loss 的 实现逻辑？

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/3.2.奖励信号设计与优化.pdf`（sha `85e8b41842ca`）· 第13页

r
具身智能之心
奖励来源
人类对齐奖励（Human-aligned Rewards）：
人类对齐奖励代表人类的偏好，确保智能体通过策略更新与人类的价值观对齐，
从而更有效地实现人类需求。基于人类反馈的强化学习（RLHF）通过训练一个奖励模型，
该模型基于人类对行为对的偏好比较来进行学习。
SEED 应用RLHF通过评估反馈克服奖励稀疏性。
除了静态的偏好数据集，交互式方法在训练过程中主动询问人类反馈。
DemPref通过迭代地在策略生成的轨迹上查询偏好标签，提高了人类反馈循环中的样本效率
Sirius 和Transic使得人类能够在训练过程中细化学习到的奖励函数，从而提供人类在环中的奖励塑造。
Learning Reward Functions from Diverse Sources of Human Feedback: Optimally Integrating Demonstrations and Preferences

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第19页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
• 目的：对齐人类偏好/个性化、减少幻觉
• 主流技术： Reinforcement Learning with Human Feedback(RLHF)、DPO等等
• 公开数据集：
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/39 4.5_DPO代码实战.pdf`（sha `ea9747f419b4`）· 第7页

 DPO的创新点：
 RLHF的目标函数：
➢ 公式：
➢ 奖励函数：
• x-prompt | y-response
• 训练模型获得尽可能多的奖励
➢ KL散度：
• 保持训练模型与reference model的分布一致
DPO的算法pipline梳理
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.4-强化学习.pdf`（sha `b7a3e9047be6`）· 第5页

2.4 强化学习与RLHF
自动驾驶之心
• 监督学习 vs 强化学习
• 训练真值：标签 -> 环境
• 优化目标：最小化损失 -> 最大化reward
• 优化策略：梯度下降 -> 梯度上升
• 你能准确描述正确答案——监督学习
• 你不能准确描述正确答案，但知道正确答案有哪些特点，错误答案有哪些特点——强化学习

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.4-强化学习.pdf`（sha `b7a3e9047be6`）· 第14页

2.4.2 RLHF
自动驾驶之心
• RLHF：Reinforcement Learning from Human Feedback
• 用海量数据预训练的LLM，已经充分学习了知识，但还不具备精准回答问题的能力
• RLHF能对LLM进行精调训练，强化LLM回答问题的准确性
• 在研发专项功能的LLM中应用广泛
• 预训练
• RLHF
• 基于预训练得到的LLM
海量数据 LLM 预训练Loss Next word prediction
精筛数据
人造数据 LLM 人工打分 人工排序 Reward RL 训练
“你最喜爱
的运动员是
谁？”
“梅西”
“詹姆斯”
“卡梅隆”
“詹姆斯·卡梅隆”
5
5
2
0
PPO

