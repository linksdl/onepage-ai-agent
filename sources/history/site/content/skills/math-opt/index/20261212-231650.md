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

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/深入浅出强化学习：原理入门.pdf`（sha `49c0643b1bdb`）· 第5页

推荐序⼆
强化学习⼜称为增强学习或再励学习（Reinforcement	 learning），是
AlphaGo、AlphaGo	Zero等⼈⼯智能软件的核⼼技术。近年来，随着⾼性能
计算、⼤数据和深度学习技术的突⻜猛进，强化学习算法及其应⽤也得到
更为⼴泛的关注和更加快速的发展。尤其是强化学习与深度学习相结合⽽
发展起来的深度强化学习技术已经取得若⼲突破性进展。AlphaGo与⼈类
顶级棋⼿之间的对弈，使得深度强化学习技术在学术界和⼯业界得到了更
为⼴泛的关注。强化学习不仅在计算机博弈中取得巨⼤成功，⽽且在机器
⼈控制、汽⻋智能驾驶、⼈机对话、过程优化决策与控制等领域，也被认
为是实现⾼级⼈⼯智能最有潜⼒的⽅法。
本⼈在多年从事强化学习与近似动态规划理论和应⽤的研究过程中，
⼒求不断提升强化学习算法的快速收敛性和泛化性能，并且将强化学习新
理论和新算法应⽤于移动机器⼈和⾃主驾驶⻋辆等领域，为智能移动机器
⼈和⾃主驾驶⻋辆在复杂、不确定条件下的⾃主优化决策和⾃学习控制提
供⾼效的技术⼿段。今后，随着相关理论和技术的不断进步，强化学习技
术在智能机器⼈和⾃主驾驶⻋辆、复杂⽣产过程的优化决策与控制、天空
与海洋⽆⼈系统等领域的应⽤将很快会有新的突破。
强化学习的思想从	 20	 世纪初便被提出来了，经过将近⼀个世纪的发
展，强化学习与⼼理学、运筹学、智能控制、优化理论、计算智能、认知
科学等学科有着密切的联系，是⼀个典型的多学科交叉领域。来⾃不同学
科的概念和思想使得初学者学习和了解强化学习存在较⼤的困难。郭宪博
⼠和⽅勇纯教授的这本《深⼊浅出强化学习：原理⼊门》⽤通俗的语⾔系
统地讲解了强化学习的基本概念以及它们之间的关联关系。从内容的⼴度
来看，这本书涵盖了强化学习领域的基本概念和基本⽅法（基于值函数的
⽅法和基于直接策略搜索的⽅法）；从内容的深度来看，这本书既有传统
的强化学习算法（基于表格的强化学习⽅法，如Qlearning，Sarsa算法
等），也有最近发展起来的深度强化学习算法（如DQN，TRPO，DDPG
等）。另外，该书还有两⼤特⾊：第⼀，在介绍强化学习算法的同时，相
应地介绍了算法设计和分析的数学基础；第⼆，相关算法配有代码实例。
这两个特⾊使得该书⾮常适合初学者、相关领域科研⼈员以及研究⽣学习
和研讨。鉴于此，强烈推荐该书作为⼴⼤读者学习强化学习技术的⼊门读

