+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "TensorFlow"
skill_id = "tensorflow"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Keras 建模、TFLite/TFServing 工业部署（遗留栈）"
math = false
source = "sources/content/skills/tensorflow.md"
+++

# TensorFlow

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`tensorflow`

## 技能概述

Keras 建模、TFLite/TFServing 工业部署（遗留栈）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | translate_Tensorflow+Tutorial.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Tensorflow+Tutorial.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 机械臂运动学建模及解算方法综述_冷舒.caj | CAJ |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 3.3 过度建模.pdf | PDF |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | 3.1 VLA动作建模与RL优化.pdf | PDF |
| PhyAI-shenlan/39-四足机器人从动力学建模到强化学习 | 四足机器人开班.pdf | PDF |
| PhyAI-shenlan/39-四足机器人从动力学建模到强化学习 | 21-2第4章 强化学习与运动控制-电子书.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第16页

9Why PyTorch?
ble than static graph libraries, just that it’s often easier to accomplish looping or condi-
tional behavior with dynamic graphs.
 Dynamic graphs can change during successive forward passes. Different nodes can
be invoked according to conditions on the outputs of the preceding nodes, for exam-
ple, without a need for such conditions to be represented in the graph itself—a dis-
tinct advantage over static graph approaches.
 The major frameworks are converging toward supporting both modes of opera-
tion. PyTorch 1.0 gained the ability to record the execution of a model in a static com-
putation graph or define it through a precompiled scripting language, with the goal
of improved performance and ease of putting the model into production. TensorFlow
has also gained “eager mode,” a new define-by-run API, increasing the library’s flexi-
bility as we have discussed.
1.3.3 The deep learning competitive landscape
Although all analogies are flawed, it seems that the release of PyTorch 0.1 in January
2017 marked the transition from a Cambrian Explosion–like proliferation of deep
learning libraries, wrappers, and data exchange formats to an era of consolidation
and unification.
NOTE The deep learning landscape has been moving so quickly lately that by
the time you read this book, some aspects may be out of date. If you’re unfa-
miliar with some of the libraries mentioned here, that’s fine.
At the time of PyTorch’s first beta release
Theano and TensorFlow were the premiere

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第15页

8 CHAPTER 1 Introducing deep learning and the PyTorch library
x, and b). The gradient of the output with respect to the weights is constructed sym-
bolically by automatic differentiation, which traverses the graph backward and multi-
plies the gradients at individual nodes (fourth row). The corresponding mathematical
expression is shown in the fifth row.
 One of the major competing deep learning frameworks is TensorFlow, which has a
graph mode that uses a similar kind of deferred execution. Graph mode is the default
mode of operation in TensorFlow 1.0. By contrast, PyTorch sports a define-by-run
dynamic graph engine in which the computation graph is built node by node as the
code is eagerly evaluated.
 The top half of figure 1.3 shows the same calculation running under a dynamic
graph engine.
Figure 1.3 Dynamic graph for a simple computation corresponding to a single neuron
The computation is broken into individual expressions, which are greed-
ily evaluated as they’re encountered. The program has no advance notion of the inter-
connection between computations. The bottom half of the figure shows the behind-the-
scenes construction of a dynamic computation graph for the same expression. The
expression is still broken into individual operations, but here those operations are
eagerly evaluated, and the graph is built incrementally. Automatic differentiation is
achieved by traversing the resulting graph backward, similar to static computation
graphs. Note that this does not mean

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/深入浅出强化学习：原理入门.pdf`（sha `49c0643b1bdb`）· 第14页

3.3	基于gym的编程实例
3.4	最优控制与强化学习⽐较
3.5	习题
第⼆篇	基于值函数的强化学习⽅法
4	基于蒙特卡罗的强化学习⽅法
4.1	基于蒙特卡罗⽅法的理论
4.2	统计学基础知识
4.3	基于Python的编程实例
4.4	习题
5	基于时间差分的强化学习⽅法
5.1	基于时间差分强化学习算法理论讲解
5.2	基于Python和gym的编程实例
5.3	习题
6	基于值函数逼近的强化学习⽅法
6.1	基于值函数逼近的理论讲解
6.2	DQN及其变种
6.2.1	DQN⽅法
6.2.2	Double	DQN
6.2.3	优先回放（Prioritized	Replay）
6.2.4	Dueling	DQN
6.3	函数逼近⽅法
6.3.1	基于⾮参数的函数逼近
6.3.2	基于参数的函数逼近
6.3.3	卷积神经⽹络
6.4	习题
第三篇	基于直接策略搜索的强化学习⽅法
7	基于策略梯度的强化学习⽅法
7.1	基于策略梯度的强化学习⽅法理论讲解
7.2	基于gym和TensorFlow的策略梯度算法实现

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/1806.10293.pdf`（sha `1482043a0e94`）· 第11页

[45] D. Horgan, J. Quan, D. Budden, G. Barth-Maron, M. Hessel, H. van Hasselt, and D. Silver.
Distributed Prioritized Experience Replay. In International Conference on Learning Repre-
sentations, 2018.
[46] J. Dean, G. S. Corrado, R. Monga, K. Chen, M. Devin, Q. V. Le, M. Z. Mao, M. Ranzato,
A. Senior, P. Tucker, K. Yang, and A. Y. Ng. Large scale distributed deep networks. In
Advances in Neural Information Processing Systems, 2012.
[47] M. Abadi et. al. TensorFlow: Large-scale machine learning on heterogeneous systems, 2015.
11

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/ppt汇总/L3-2神经网络，2D和3D图像处理.pdf`（sha `44655da7cfb1`）· 第13页

回顾：2D 图像
p 推理流程
p 训练流程
p 部署流程
• 平台选择
• 模型量化
• OpenVINO
• TensorRT
• Libtorch
• ONNX Runtime
• MediaPipe
• TensorFlow Lite

