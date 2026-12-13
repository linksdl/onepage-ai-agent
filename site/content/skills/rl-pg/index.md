+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "策略梯度"
skill_id = "rl-pg"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:47"
version = 2
description = "REINFORCE、基线与方差缩减、探索-利用（ε-greedy/熵正则/参数噪声）、GAE"
math = false
+++

# 策略梯度

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-pg`

## 技能概述

REINFORCE、基线与方差缩减、探索-利用（ε-greedy/熵正则/参数噪声）、GAE

## 学习路径

## 1. REINFORCE算法

REINFORCE 算法是策略梯度乃至强化学习的典型代表，智能体根据当前策略直接和环境交互，通过采样得到的轨迹数据直接计算出策略参数的梯度，进而更新当前策略，使其向最大化策略期望回报的目标靠近。

这种学习方式是典型的从交互中学习，并且其优化的目标（即策略期望回报）正是最终所使用策略的性能，这比基于价值的强化学习算法的优化目标（一般是时序差分误差的最小化）要更加直接。

REINFORCE 算法理论上是能保证局部最优的，它实际上是借助蒙特卡洛方法采样轨迹来估计动作价值，这种做法的一大优点是可以得到无偏的梯度。但是，正是因为使用了蒙特卡洛方法，REINFORCE 算法的梯度估计的方差很大，可能会造成一定程度上的不稳定，这也是 Actor-Critic 算法要解决的问题。

在计算策略梯度的公式中，我们需要用到Q值函数，可以用多种方式对它进行估计，REINFORCE 算法便是采用了蒙特卡洛方法来估计Q值函数。

## 推荐学习资源

- [PPO 论文 (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-mdp`、`dqn`、`rl-ppo`、`sac`
