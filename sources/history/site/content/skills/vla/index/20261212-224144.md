+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA"
skill_id = "vla"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "RT-1/RT-2/OpenVLA/π0 技术路线对比、残差 VLA（冻结骨干+RL 残差修正）"
math = false
source = "sources/content/skills/vla.md"
+++

# VLA

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla`

## 技能概述

RT-1/RT-2/OpenVLA/π0 技术路线对比、残差 VLA（冻结骨干+RL 残差修正）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 2.5 RT-2&OpenVLA算法详解.pptx | PPTX |
| PhyAIs/20250120-具身智能VLA算法与实战教程（视频+答疑）-ok | 2.5 RT-2&OpenVLA算法详解.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | VLA+RL算法与实战课程（一年期）.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | 3d-vla A 3d vision-language-action generative world model.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 5 物理世界强化学习.pdf | PDF |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf | PDF |
| Interview/VLA算法工程师面试题库.pdf | VLA算法工程师面试题库.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- RT-2的base基座大模型 OpenVLA的base基座大模型
- 给定问题（Language）,观测（Observation）,生成最后能够让
- Next token prediction!
- PALI-X的词表里面就有0-999的数字，
- word embedding 在这个过程中需要更新
- PALM-E的词表里面就有0-9的数字，
- VLA+RL算法与实战课程（⼀年期）
- 随着⼤模型能⼒的不断提升，VLM赋予了VLA模型跨模态感知的能⼒，能够理解复杂的视觉与语⾔场景，泛化能⼒较
- 然⽽，通⽤理解之外，VLA的缺点也⽐较明显：在执⾏复杂、精细化的任务时，也⾮常依赖数据的质量和分布，模
- 型缺乏基于环境反馈的持续修正能⼒，这使得传统的模仿学习⽅法难以在现实世界中⾼效应⽤。
- 强化学习（RL）已经存在多年，算不上⼀个新学科，因其具备极强的动作适应性，在机器⼈领域应⽤较多。
- 理解复杂的⾃然语⾔指令和常识，导致其不能单独完成各类复杂的动作。
- 值得庆幸的是，RL的策略优化能⼒为VLA提供了从“理解”⾛向“执⾏优化”的关键机制。
- 可以在保持VLA感知与语⾔能⼒的同时，对动作进⾏闭环优化，弥补模仿学习在OOD（分布外状态）和误差累积上的
- 也正是基于这个原因，不少团队开始将重点转向“VLA和RL”的结合，这也被认为是“解决具身复杂任务的关键”。
- ⽆论是国内的团队（⽐如清华推出Rlinf）还是国外的团队（如physical intelligence的pi0.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
