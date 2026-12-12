+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "知识蒸馏"
skill_id = "distill"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "软标签、特征蒸馏、大模型蒸馏、推理轨迹蒸馏（R1）、在线策略蒸馏（GKD）"
math = false
source = "sources/content/skills/distill.md"
+++

# 知识蒸馏

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`distill`

## 技能概述

软标签、特征蒸馏、大模型蒸馏、推理轨迹蒸馏（R1）、在线策略蒸馏（GKD）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| LLMs/LLMs | 81-大模型蒸馏篇.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 3.3-Plan-R1.pdf | PDF |
| AI Basics/动手学深度学习 | kaggle-cifar10.md | MD |
| AI Basics/动手学深度学习 | kaggle-cifar10_origin.md | MD |
| AI Basics/动手学机器学习 | chapter1.md | MD |
| AI Basics/动手学机器学习 | chapter1_FR.md | MD |
| AI Basics/动手学数据结构与算法 | CMakeLists.txt | TXT |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第五章/5.1 量化概念介绍.pdf`（sha `f45ba45ed8af`）· 第10页

自动驾驶之心
www.zdjszx.com
知识蒸馏
参考资料: Knowledge Distillation: A Survey
基于响应的知识
（response-based
knowledge），基于特征
的知识（ feature-based
knowledge）, 基于关系的
知识（relation-based
knowledge）
知识蒸馏的结构图
基于响应的知识
基于特征的知识

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter8/第八章 大模型强化学习.md`（sha `53e8212b9e19`）· 8.2 On-Policy Distillation

大模型能力蒸馏通常由一个较强的 Teacher 和一个较小的 Student 组成。传统知识蒸馏使用预先收集好的数据，让 Student 拟合 Teacher 在这些固定样本上的概率分布。随着 Student 在训练中不断变化，固定数据与 Student 真正会访问的状态之间可能出现偏差。

On-Policy Distillation（OPD）让 Student 使用当前策略生成回答，再由 Teacher 对 Student 已经走过的轨迹逐 token 打分。这样，每一轮监督都位于 Student 当前的状态分布上。Teacher 无需重新生成一套答案，也无需参与反向传播，它只为 Student 的动作提供稠密概率反馈。

OPD 近年逐渐成为大模型训练中的重要方向。它可以用于推理能力迁移、能力恢复以及持续学习，还能够与强化学习的数据流自然结合：Student rollout 对应 on-policy 轨迹，Teacher logprob 对应逐 token 训练信号，Student 更新后再生成下一批轨迹。

