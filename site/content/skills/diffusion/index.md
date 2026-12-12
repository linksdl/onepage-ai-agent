+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "扩散模型"
skill_id = "diffusion"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "DDPM/DDIM/DiT、加噪去噪调度"
math = false
source = "sources/content/skills/diffusion.md"
+++

# 扩散模型

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`diffusion`

## 技能概述

DDPM/DDIM/DiT、加噪去噪调度

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| LLMs/llm-cookbook | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | 1.2 扩散模型走向具身（一).pdf | PDF |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | 1.2 扩散模型走向具身（二).pdf | PDF |
| Learning/LLMs | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| Learning/LLMs | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |
| Learning/LLMs-Interview | 3.通过W&B训练一个扩散模型 Training a Diffusion Model with Weights and Biases (W&B) copy.ipynb | IPYNB |
| Learning/LLMs-Interview | 4.评估一个扩散模型 Evaluating a Diffusion Model.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 2 状态扩散策略基石DIFFUSER概述
- 3 状态扩散策略 DIFFUSER 关键模块讲解
- 4 状态扩散策略 DIFFUSER性能效果
- 一个简单的强化学习和数据驱动控制的算法流程
- • 基于神经网络的reward model会在轨迹空间产生类似对抗的样本
- 1 动作扩散策略基石 DIFFUSION POLICY 概述
- 2 动作扩散策略 DIFFUSION POLICY 关键模块讲解
- 3 动作扩散策略 DIFFUSION POLICY性能效果
- Diffuser是对(s,a)的轨迹序列进行建模，而Diffusion Policy只建模action
- Why is Diffusion Policy?

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
