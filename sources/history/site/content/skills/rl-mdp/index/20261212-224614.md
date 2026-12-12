+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MDP 与值函数"
skill_id = "rl-mdp"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "马尔可夫决策过程、Bellman 方程、值迭代/策略迭代"
math = false
source = "sources/content/skills/rl-mdp.md"
+++

# MDP 与值函数

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-mdp`

## 技能概述

马尔可夫决策过程、Bellman 方程、值迭代/策略迭代

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/18-移动机器人运动规划新版 | MDP-BasedV3.pdf | PDF |
| AI Basics/动手学强化学习 | 第3章-马尔可夫决策过程.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 02.马尔可夫决策过程.ipynb | IPYNB |
| PhyAI-shenlan/18-移动机器人运动规划新版 | 第七章作业思路提示-庆斌助教.pdf | PDF |
| LLMs/llm-cookbook | 6. 训练过程 Training process.ipynb | IPYNB |
| Learning/LLMs | 6. 训练过程 Training process.ipynb | IPYNB |
| Learning/LLMs-Interview | 6. 训练过程 Training process.ipynb | IPYNB |
| PhyAI-shenlan/40-人形机器人运动控制 | 21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Deterministic graph search (left) and planning with perfect map and poses (right).
- In real applications, both execution and state estimation are not perfect.
- Big dog with wheeled legs (left) and seek and hide game (right).
- What is the best decision for robot, given that it is engaged in a game with nature?
- Xk+1 (xk, uk) = {xk+1 ∈ X |∃θk ∈ Θ (xk, uk) s.
- Actually, (1-3) in Formalization-7.
- TIPS1：DP的g_value为默认0，RTDP的g_value需要初始化
- TIPS2：程序要跑两次，第一次在主函数运行build_up_graph，第二次屏蔽掉主函数的build_up_graph函数。
- TIPS1：DP更新graph上的所有节点，RTDP只更新已搜索到路径上的点。
- TIPS1：由于cost function是执行一个动作加1，所以用动作个数来判断是否达到最优，即路径段数
- TIPS2：最优路径的判断是路径的段数，基本是12段，和形状没有关系

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
