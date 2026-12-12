+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GAIL"
skill_id = "gail"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "对抗模仿学习、判别器奖励引导"
math = false
+++

# GAIL

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`gail`

## 技能概述

对抗模仿学习、判别器奖励引导

## 关键要点（联网核实）

GAIL（Generative Adversarial Imitation Learning）用判别器区分专家轨迹与策略轨迹，把判别器输出当作奖励引导 RL，无需人工逐状态标注、也显式处理分布偏移。与 BC（仅离线监督）、DAgger（专家在线回标）形成三种模仿学习范式对比；当拿不到专家动作标注、只有专家状态-动作演示时尤为合适。

## 知识点拆解

- **对抗模仿学习**
- **判别器奖励引导**

## 资料说明

## 自测

- 能否说清「对抗模仿学习」的原理与适用场景？
- 能否说清「判别器奖励引导」的原理与适用场景？

## 推荐学习资源

- [DAgger 论文](https://www.ri.cmu.edu/pub_files/2011/4/Ross-Algorithms-Incurring-Expert-Annotations.pdf)
- [Behavior Cloning 综述](https://arxiv.org/abs/2306.09317)
