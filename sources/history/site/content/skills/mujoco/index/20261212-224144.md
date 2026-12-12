+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MuJoCo"
skill_id = "mujoco"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "MJCF 建模、接触精度、MJX 并行、DM Control/RoboSuite/robomimic/MetaWorld 基准"
math = false
source = "sources/content/skills/mujoco.md"
+++

# MuJoCo

> **等级**：基础 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`mujoco`

## 技能概述

MJCF 建模、接触精度、MJX 并行、DM Control/RoboSuite/robomimic/MetaWorld 基准

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250715-MuJoCo实战：强化学习与Sim2Real（视频+答疑） | MuJoCo实战：强化学习与Sim2Real（视频+答疑）.pdf | PDF |
| PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑） | 机器人遥操作技术与实践_第二章.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 9实践1：宇树G1仿真环境（Isaac Sim_Lab_MuJoCo）搭建与基础功能验证.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| LLMs/LLMs | 45-图解分布式训练（一） —— 流水线并行（Pipeline Parallelism）.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 类ControlNet技术基础.md | MD |
| AI Basics/动手学强化学习 | control.pdf | PDF |
| AI Basics/动手学强化学习 | DeepMind Control Suite.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- MuJoCo实战：强化学习与Sim2Real（视频+答疑）
- 在近20年AI发展的路线上，我们正站在⼀个前所未有的转折点。
- 从早期的符号推理到深度学习的突破，再到如今⼤语⾔
- 模型的惊艳表现， AI 技术 的每⼀次⻜跃都在重新定义着⼈类与机器的关系。
- 想象⼀下这样的场景：⼀个机器⼈不仅能够理解你的语⾔指令，还能在复杂的现实环境中灵活移动，精确操作各种物
- 体，甚⾄在⾯对突发情况时做出智能决策。
- 这不再是科幻电影中的幻想，⽽是正在快速成为现实的技术⾰命。
- Optimus⼈形机器⼈到Boston Dynamics的Atlas，从OpenAI的机械⼿到Google的RT-X项⽬，全球顶尖的科技公司都在
- 具身智能的核⼼理念在于让AI系统不仅拥有"⼤脑"，更要拥有能够感知和改变物理世界的"身
- 这种AI不再局限于虚拟的数字空间，⽽是能够真正理解物理定律、掌握运动技能、适应复杂环境。
- 中进⾏精密装配，在医院⾥协助⼿术操作，在家庭中提供贴⼼服务，在危险环境中执⾏救援任务。
- ⼒是⾰命性的：它将彻底改变制造业、服务业、医疗健康、太空探索等⼏乎所有⾏业。
- 然⽽，要实现真正的具身智能，还⾯临着前所未有的技术挑战。
- 机器⼈需要在复杂的物理世界中学习和适应，这要求我
- 们不仅要掌握先进的具身算法，更要深⼊理解物理仿真、机器⼈控制、感知融合等多个技术领域。
- ⼼位置，有⼀个名字正在被越来越多的研究者和⼯程师所熟知：MuJoCo 。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
