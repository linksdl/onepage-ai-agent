+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA 在线 RL 后训练"
skill_id = "vla-rl"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "SimpleVLA-RL（0/1 成功信号组内优势）、πRL（Flow-Noise/Flow-SDE）、专家干预 RL、HIL-SERL、数字孪生/生成式场景抗过拟合"
math = false
source = "sources/content/skills/vla-rl.md"
+++

# VLA 在线 RL 后训练

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla-rl`

## 技能概述

SimpleVLA-RL（0/1 成功信号组内优势）、πRL（Flow-Noise/Flow-SDE）、专家干预 RL、HIL-SERL、数字孪生/生成式场景抗过拟合

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 4.1.在线强化学习.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | VLA+RL算法与实战课程（一年期）.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | 3d-vla A 3d vision-language-action generative world model.pdf | PDF |
| RL Books/RLbook2020.pdf | RLbook2020.pdf | PDF |
| Interview/VLA算法工程师面试题库.pdf | VLA算法工程师面试题库.pdf | PDF |
| LLMs/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| LLMs/LLMs | 37-大模型（LLMs）强化学习——RLHF及其变种面.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- VLA-RL：通用机器人强化学习大班课
- 基础知识 OnlineRL训练依赖的环境（environment）是什么？
- 基础知识 OnlineRLpipeline有哪些？
- 概率比：新策略和旧策略对于同一个动作的输出概率之比
- PPO 的关键机制：Clipped Surrogate Objective（剪裁替代目标函数）
- A 优势函数（Advantage Function）：代表在状态s下，采取动作a相较于平均水平有多好。
- 来源有很多种，可以通过比如GAE（广义优势估计）
- 它将新旧策略的概率比率r强制限制在[1−ϵ,1+ϵ] 这个区间内。
- 这意味着我们只允许模型在旧策略的基础上进行小步调整，防止模型因为一次性更新幅度过大
- 核心目标：最大化累积回报的同时最大化策略的探索熵
- 分别对应价值网络（Critic）和策略网络（Actor）
- Qlearning：估计(s,a)的长期价值（Q 值）
- Qϕ(s,a)：当前Critic 网络预测的当前状态动作值。
- r(s,a) ：智能体执行动作a后获得的即时奖励。
- 里面两项：最大化奖励项（期望q越大越好，选择更高q的动作）
- ：Critic 网络估计下一状态sʹ的价值 如果训练收敛：

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
