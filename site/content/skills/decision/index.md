+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "决策规划"
skill_id = "decision"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "行为决策、POMDP 建模、时空联合规划"
math = false
source = "sources/content/skills/decision.md"
+++

# 决策规划

> **等级**：高阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`decision`

## 技能概述

行为决策、POMDP 建模、时空联合规划

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/03-规划控制与预测 | 3_12. decision_making_and_planning_framework.pptx.pptx | PPTX |
| AutoDrive/03-规划控制与预测 | 3_12. decision_making_and_planning_framework.pptx.pptx | PPTX |
| Learning/03-规划控制与预测 | 3_12. decision_making_and_planning_framework.pptx.pptx | PPTX |
| Learning/03-规划控制与预测 | 3_12. decision_making_and_planning_framework.pptx.pptx | PPTX |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | 2.1 Diffuser与Decision Diffuser.pdf | PDF |
| AI Basics/动手学强化学习 | 机械臂运动学建模及解算方法综述_冷舒.caj | CAJ |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 3.3 过度建模.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 3.1 VLA动作建模与RL优化.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Classifier-Guided方法需要额外训练一个classifier网络
- 对将条件生成模型作为离线决策制定中的有效工具进行说明
- 使用无分类器指导和低温采样，而不是动态规划，以获取最大回报的轨迹
- 利用条件生成模型的框架，在推断过程中灵活地组合约束和组合技能
- Online-RL有一个比较常见的问题，就是需要不断与环境做交互以探索和评估
- 其问题是在于update policy是很快的，但是
- 与环境做交互是一件很低效的事情，同时搭建一个好的simulator并不是一
- Offline-RL虽然在一定程度上摆脱了环境交互的需求，但是又面临分布偏移
- (distributional shift)、数据采样偏差、探索问题、数据质量、样本效率
- 和不稳定性等挑战，限制了其在实际应用中的性能。
- 近期在条件生成建模方面的改进使得仅通过语言描述就能生成高质量的图像成为可能。
- 于是该文章研究这些方法是否能够直接解决顺序决策问题，并非通过强化学习(RL)的视
- 角来看待决策制定，而是通过条件生成建模的角度， 能够利用上Offline-Dataset中的信
- 息，避免time-consuming的采样过程，同时又能避免Offline-RL中的一些弊端 (值估计)，
- 本文采取的做法是: 通过Offline-Dataset的指引来训练DD(Decision-Diffuser)，DD要做的事情就
- 以及条件𝐶来生成目标的下一个状态s!

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
