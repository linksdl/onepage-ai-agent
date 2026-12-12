+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机械臂操作与抓取"
skill_id = "manipulation"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "力封闭/形封闭、抓取采样与深度学习抓取（AnyGrasp）、灵巧手与触觉、接触力学"
math = false
source = "sources/content/skills/manipulation.md"
+++

# 机械臂操作与抓取

> **等级**：进阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`manipulation`

## 技能概述

力封闭/形封闭、抓取采样与深度学习抓取（AnyGrasp）、灵巧手与触觉、接触力学

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | Dexterous Manipulation with Deep Reinforcement Learning.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | TLA_Tactile-language-action model for contact-rich manipulation.pdf | PDF |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 6D位姿估计.pdf | PDF |
| AI Basics/动手学强化学习 | 一种基于深度强化学习的固体放射性废物抓取方法研究_周祺杰.caj | CAJ |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 12.6D抓取位姿估计_20250116171038.pptx | PPTX |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7&8 sec4 LLM&VLM for planning.pdf | PDF |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L3 sec3 位姿估计.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- We deﬁne a trajectory as a success if at any point dθ> 30◦.
- Right: rigid valve, box, door.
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
- Multimodal Artificial Intelligence Systems.
- Internet-scale video dataset into the VLA.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
