+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "剪枝"
skill_id = "prune"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "结构化/非结构化剪枝、稀疏训练"
math = false
source = "sources/content/skills/prune.md"
+++

# 剪枝

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`prune`

## 技能概述

结构化/非结构化剪枝、稀疏训练

## 知识点拆解

- **结构化/非结构化剪枝**
- **稀疏训练**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「结构化/非结构化剪枝」的原理与适用场景？
- 能否说清「稀疏训练」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230715-CUDA与TensorRT部署实战课程/9.CUDA与TensorRT部署实战课程（视频 答疑）/第1章、并行处理与GPU体系架构/1_第一章课件 并行处理、GPU体系架构与课程简介.pdf`（sha `181974884d54`）· 第9页

课程框架
Chapter 4: TensorRT模型部署优化
• 4.3 模型部署优化 – 量化
• 量化的基本概念以及优缺点
• 学习PTQ和QAT的区别
• 分析QDQ节点在TensorRT中的优化
• 学习Per-channel和Per-tensor量化
• 学习常见的量化技巧
• 浅谈TensorRT以外的量化方式
• 4.4 模型部署优化 – 剪枝
• 学习模型剪枝的基本概念
• 学习Channel pruning与Filter pruning
• 学习常见的剪枝技巧
• 分析剪枝过程所产生的额外的overhead，以及什么情况适用剪枝

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第五章/5.1 量化概念介绍.pdf`（sha `f45ba45ed8af`）· 第6页

自动驾驶之心
www.zdjszx.com
模型减枝
paper:
Accelerating Sparse Deep Neural Networks
code:
blog:
ampere-and-tensorrt/
tensor core:
为什么要剪枝：（1）为了减少实时任务中的延迟（2）为
了将大网络移植到计算能力较弱的终端设备
为什么可以剪枝：论文<<The Lottery Ticket Hypothesis:
Training Pruned Neural Networks>>提出成功训练的大网络
中存在子网络可以获得和大网络相媲美的性能

