+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PPO 与 TRPO"
skill_id = "rl-ppo"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "重要性采样、裁剪目标、信任域约束、Penalty 自适应 KL、多 epoch 复用"
math = false
source = "sources/content/skills/rl-ppo.md"
+++

# PPO 与 TRPO

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-ppo`

## 技能概述

重要性采样、裁剪目标、信任域约束、Penalty 自适应 KL、多 epoch 复用

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 38-大模型（LLMs）强化学习—— PPO 面.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 37 4.4_PPO.pdf | PDF |
| AI Basics/动手学强化学习 | 第12章-PPO算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 第11章-TRPO算法.ipynb | IPYNB |
| Learning/LLMs | 38-大模型（LLMs）强化学习—— PPO 面.pdf | PDF |
| PhyAI-shenlan/18-移动机器人运动规划新版 | 第三章作业讲评-Franklin同学.pdf | PDF |
| PhyAI-shenlan/15-工业机器人控制课程 | 第十三讲_自适应控制 (1).pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-1第4章 强化学习与运动控制-课件.pdf`（sha `17fee4ef4082`）· 第12页

PPO 截断目标 (Clipped Surrogate)
▶ 重要性采样比率
ρt (θ) = πθ (at | st ) πθold (at | st )
▶ 截断目标函数
LCLIP(θ) = Et [ min ( ρt (θ) At , clip(ρt (θ), 1 − ϵ, 1 + ϵ) At )]
ϵ = 0.2（典型值）
▶ 截断的物理含义
At > 0（好动作）ρt > 1+ϵ 时取 clip 值，防止过分相信
At < 0（差动作）ρt < 1−ϵ 时取 clip 值，防止过分远离
为何需要截断？
不截断时 ρt 远离 1 →
梯度估计方差爆炸 →
训练发散
min 操作保证最终目标是下界的悲观估计
——这是 PPO 名称中”Proximal” 的来源
重要性采样与替代目标
允许多次使用同一批轨迹（5 个 epoch），比 vanilla PG
高效数倍

