+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DPO"
skill_id = "dpo"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "直接偏好优化、无奖励模型的推导与应用、IPO/KTO/ORPO/SimPO 变体"
math = false
source = "sources/content/skills/dpo.md"
+++

# DPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`dpo`

## 技能概述

直接偏好优化、无奖励模型的推导与应用、IPO/KTO/ORPO/SimPO 变体

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 39 4.5_DPO代码实战.pdf | PDF |
| LLMs/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 41 4.6_KTO.pdf | PDF |
| Learning/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- • 保持训练模型与reference model的分布一致
- ➢ 含义：KL散度通常用于比较一个概率分布与另一个参考概率分布的接近程度
- ➢ 假设我们有两个概率分布 P 和 Q，其中 P 是真实分布，而 Q 是模型或估计分布。
- • 非负性：KL散度总是非负的，即 DKL(P∣∣Q)≥0；
- • 零值条件：只有当 P 和 Q完全相同时，KL散度才等于零，即 DKL(P∣∣Q)=0，当且仅当 P=Q；
- • 不对称性：KL散度不是距离度量，因为它不满足对称性和三角不等式。
- • 假设有两个离散的概率分布 P 和 Q，它们分别定义为P={0.
- • 可以将这些概率分布看作是三个可能事件的发生概率，
- • 那么分布 P 和 Q 之间的差异程度为0.
- • 简单版本：将KL散度带入RLHF的目标函数
- 可以求解出最优策略，再将最优策略的公
- ➢ Bradley-Terry model是一种用于比较和排序多个项目或实体的统计模型。
- 它最初由Ralph Bradley和Milton Terry在
- 1952年提出，主要用于体育比赛中的胜负预测。
- • 每个项目或实体都有一个潜在的能力值，这个值反映了该项目在与其他项目比较时获胜的概率；
- • 每个项目 i 有一个潜在的能力值 αi，当项目 i 和项目 j 进行比较时，项目 i 获胜的概率为：

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
