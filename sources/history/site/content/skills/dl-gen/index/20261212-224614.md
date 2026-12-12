+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "生成模型数学"
skill_id = "dl-gen"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "ELBO 推导、重参数化、GAN 博弈、Flow Matching、扩散过程与 Score Matching、自回归 vs 扩散生成范式对比"
math = false
source = "sources/content/skills/dl-gen.md"
+++

# 生成模型数学

> **等级**：高阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-gen`

## 技能概述

ELBO 推导、重参数化、GAN 博弈、Flow Matching、扩散过程与 Score Matching、自回归 vs 扩散生成范式对比

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | flow_sde_vs_flow_noise.md | MD |
| LLMs/LLMs | 72-LLMs 对比篇.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | GAN模型基础.md | MD |
| AI Basics/动手学计算机视觉 | 17-optical-flow.ipynb | IPYNB |
| AI Basics/动手学强化学习 | cyclegan.pdf | PDF |
| AI Basics/动手学强化学习 | GAN.pdf | PDF |
| AI Basics/动手学深度学习 | ch7.pdf | PDF |
| AI Basics/动手学深度学习 | ch7.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- > 本文基于 RLinf 代码库，对比分析 `flow_sde` 与 `flow_noise` 两种噪声注入策略的核心区别，涵盖数学原理、代码实现、模块结构与配置方法。
- 背景：Flow Matching 中的噪声策略
- RLinf 的具身策略（如 OpenPI、LingbotVLA、DexboticPi）采用 **Flow Matching** 进行动作去噪。
- 在强化学习训练中，为了让策略具备探索能力，需要在去噪过程中注入随机噪声。
- `noise_method` 参数决定了注入噪声的方式：
- | `flow_ode` | 确定性去噪，无随机噪声（基线） |
- | `flow_sde` | 基于时间步的**解析式**随机微分方程噪声 |
- | `flow_noise` | 基于**神经网络**的可学习探索噪声 |
- | `flow_cps` | 余弦相位偏移噪声（另一种变体） |
- 两种方法都在 Flow Matching 的 Euler 迭代步骤中计算 `x_t_mean`（均值）和 `x_t_std`（标准差），然后执行：
- 差别在于 **`x_t_std` 如何计算** 以及 **`x1_weight`（预测噪声端点的权重）是否受σ修正**。
- x_t_std = √δ × σ_i ← 由时间步解析计算
- - `x1_weight` 相比 ODE **多了一个负修正项** `- σ_i² δ / (2t)`，这是 SDE 离散化带来的偏差补偿。
- - `x_t_std` 完全由时间步 `t_i` 和超参数 `noise_level` 解析决定，**不依赖神经网络**。
- - `noise_level` 可以是固定值，也可以随训练步数退火（`noise_anneal: true`）。
- 3 flow_noise（可学习神经网络噪声）

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
