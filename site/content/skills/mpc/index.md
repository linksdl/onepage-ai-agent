+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MPC"
skill_id = "mpc"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
updated_at = "2026-12-13 13:42"
version = 1
description = "滚动时域优化、约束处理、OSQP/QP 求解器"
math = false
+++

# MPC

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`mpc`

## 技能概述

滚动时域优化、约束处理、OSQP/QP 求解器

## 学习路径

## 1. 打靶法

MPC 方法中的一个关键是如何生成一些候选动作序列，候选动作生成的好坏将直接影响到 MPC 方法得到的动作。生成候选动作序列的过程我们称为**打靶**（shooting）。

- **随机打靶法**（random shooting method）的做法便是随机生成条动作序列，即在生成每条动作序列的每一个动作时，都是从动作空间中随机采样一个动作，最终组合成N条长度为H的动作序列。

- **交叉熵方法**（cross entropy method，CEM）是一种进化策略方法，它的核心思想是维护一个带参数的分布，根据每次采样的结果来更新分布中的参数，使得分布中能获得较高累积奖励的动作序列的概率比较高。相比于随机打靶法，交叉熵方法能够利用之前采样到的比较好的结果，在一定程度上减少采样到一些较差动作的概率，从而使得算法更加高效。

### 来源：`AI Basics/动手学强化学习/learn-lr-master/3.前沿篇/15.模型预测控制.ipynb`（sha `44f3203fdc1a`）· 15.模型预测控制

## 2. PETS 算法

带有轨迹采样的概率集成（probabilistic ensembles with trajectory sampling，PETS）是一种使用 MPC 的基于模型的强化学习算法。在 PETS 中，环境模型采用了集成学习的方法，即会构建多个环境模型，然后用这多个环境模型来进行预测，最后使用 CEM 进行模型预测控制。

在强化学习中，与智能体交互的环境是一个动态系统，所以拟合它的环境模型也通常是一个动态模型。我们通常认为一个系统中有两种不确定性，分别是**偶然不确定性**（aleatoric uncertainty）和**认知不确定性**（epistemic uncertainty）。偶然不确定性是由于系统中本身存在的随机性引起的，而认知不确定性是由“见”过的数据较少导致的自身认知的不足而引起的。

我们定义环境模型的输出为一个高斯分布，用来捕捉偶然不确定性，用**集成**（ensemble）方法来捕捉认知不确定性。具体而言，我们构建若干个网络框架一样的神经网络，它们的输入都是状态动作对，输出都是下一个状态的高斯分布的均值向量和协方差矩阵。但是它们的参数采用不同的随机初始化方式，并且当每次训练时，会从真实数据中随机采样不同的数据来训练。有了环境模型的集成后，MPC 算法会用其来预测奖励和下一个状态。具体来说，每一次预测会从这些模型中挑选一个来进行预测，因此一条轨迹的采样会使用到多个环境模型。

### 来源：`AutoDrive/03-规划控制与预测/20230718-规划控制理论&实战课程-ok/6.规划控制理论&实战课程/第4章、常用控制算法/40_第四章课件 常用控制算法.pdf`（sha `826de245127d`）· 第2页

Outline
自动驾驶之心
• Geometric-based Path Tracking Methods
• Pure Pursuit
• Stanley
• PID (Proportional-Integral-Derivative)
• Linear Quadratic Regulator (LQR)
• Case Study : LQR-based Path Tracking
• Model Predictive Control (MPC)
• Case Study : MPC-based Trajectory Tracking

## 推荐学习资源

- [Modern Robotics 控制章节](https://modernrobotics.northwestern.edu/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)

## 关联技能点

→ `motion-control`、`ro-control`、`contact-mech`、`planning`、`retarget`
