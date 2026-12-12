+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "优化理论"
skill_id = "math-opt"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "凸函数/凸集、GD/SGD、牛顿法、拉格朗日对偶、L1/L2 正则化、近端梯度"
math = false
source = "sources/content/skills/math-opt.md"
+++

# 优化理论

> **等级**：基础 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-opt`

## 技能概述

凸函数/凸集、GD/SGD、牛顿法、拉格朗日对偶、L1/L2 正则化、近端梯度

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | minibatch-sgd_origin.md | MD |
| AI Basics/动手学深度学习 | minibatch-sgd.md | MD |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | ReCogDrive.pdf | PDF |
| AI Basics/DeepLearning-master | 7 深度学习中的正则化.pdf | PDF |
| AI Basics/动手学强化学习 | KakadeLangford-icml2002.pdf | PDF |
| AutoDrive/03-规划控制与预测 | L1 Introduction.pdf | PDF |
| AutoDrive/03-规划控制与预测 | L2 Vehicle Longitudinal Control.pdf | PDF |
| Learning/03-规划控制与预测 | L1 Introduction.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- So far we encountered two extremes in the approach to gradient-based learning: :numref:`sec_gd` uses the full dataset to compute gradients and to update parameters, one pass at a time.
- Conversely :numref:`sec_sgd` processes one training example at a time to make progress.
- Either of them has its own drawbacks.
- Gradient descent is not particularly *data efficient* whenever data is very similar.
- Stochastic gradient descent is not particularly *computationally efficient* since CPUs and GPUs cannot exploit the full power of vectorization.
- At the heart of the decision to use minibatches is computational efficiency.
- This is most easily understood when considering parallelization to multiple GPUs and multiple servers.
- In this case we need to send at least one image to each GPU.
- With 8 GPUs per server and 16 servers we already arrive at a minibatch size no smaller than 128.
- Things are a bit more subtle when it comes to single GPUs or even CPUs.
- These devices have multiple types of memory, often multiple types of computational units and different bandwidth constraints between them.
- For instance, a CPU has a small number of registers and then the L1, L2, and in some cases even L3 cache (which is shared among different processor cores).
- These caches are of increasing size and latency (and at the same time they are of decreasing bandwidth).
- Suffice to say, the processor is capable of performing many more operations than what the main memory interface is able to provide.
- First, a 2GHz CPU with 16 cores and AVX-512 vectorization can process up to $2 \cdot 10^9 \cdot 16 \cdot 32 = 10^{12}$ bytes per second.
- The capability of GPUs easily exceeds this number by a factor of 100.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
