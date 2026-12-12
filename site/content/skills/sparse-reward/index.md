+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "稀疏奖励与内在激励"
skill_id = "sparse-reward"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "奖励塑形（接近性/接触力/姿态）、Reward Hacking、好奇心 ICM、课程学习/逆向课程生成、HER 事后重标记"
math = false
source = "sources/content/skills/sparse-reward.md"
+++

# 稀疏奖励与内在激励

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`sparse-reward`

## 技能概述

奖励塑形（接近性/接触力/姿态）、Reward Hacking、好奇心 ICM、课程学习/逆向课程生成、HER 事后重标记

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3.微调的应用场景 Where Finetuning Fits In.ipynb | IPYNB |
| LLMs/llm-cookbook | 7. 其他技术 Other techniques.md | MD |
| LLMs/LLMs | The Llama 3 Herd of Models.pdf | PDF |
| AI Basics/动手学计算机视觉 | 14-human-pose-estimation.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 14-human-pose-estimation-checkpoint.ipynb | IPYNB |
| AI Basics/动手学强化学习 | Reward (v3).pdf | PDF |
| AI Basics/动手学强化学习 | Unsupervised Perceptual Rewards.pdf | PDF |
| AutoDrive/03-规划控制与预测 | CMakeLists.txt | TXT |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/3.2.奖励信号设计与优化.pdf`（sha `85e8b41842ca`）· 第5页

r
具身智能之心
Reward基础概念
奖励塑形（Rewardshaping）：
通过设计奖励函数，使智能体在执行某些动作时获得中间奖励。
这种方法通过人为设计中间奖励来加速学习。
比如稀疏奖励转为稠密奖励
奖励黑客（Reward hacking ）:
在强化学习中，智能体通过操控或滥用奖励机制来获得不符合
预期或有害的行为结果。这种现象发生在智能体为了最大化奖
励而采取了原本设计者并不希望它采取的策略或行动，通常这
种策略或行动是偏离目标的。

