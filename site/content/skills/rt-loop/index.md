+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时控制回路"
skill_id = "rt-loop"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "高频 controller + 低频 policy 分层架构、时间尺度分层（规划事件级/控制 20-100Hz/伺服 1000Hz+）、本地保护不等待上层、决策时延与保护时延分离"
math = false
source = "sources/content/skills/rt-loop.md"
+++

# 实时控制回路

> **等级**：高阶 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`rt-loop`

## 技能概述

高频 controller + 低频 policy 分层架构、时间尺度分层（规划事件级/控制 20-100Hz/伺服 1000Hz+）、本地保护不等待上层、决策时延与保护时延分离；观测-动作-反馈低延迟入环

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/40-人形机器人运动控制 | 16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署.pdf | PDF |
| PhyAI-shenlan/40-人形机器人运动控制 | 10深蓝学院-人形机器人运动控制-第2章-课件_学员版.pdf | PDF |
| AutoDrive/03-规划控制与预测 | L6.pdf | PDF |
| AutoDrive/03-规划控制与预测 | 第六章作业思路提示.pdf | PDF |
| Learning/03-规划控制与预测 | L6.pdf | PDF |
| Learning/03-规划控制与预测 | 第六章作业思路提示.pdf | PDF |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| LLMs/LLMs | 2021最新大厂AI面试题：Q3版107题（含答案及解析） (1).pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 实践3：⼈形机器⼈动作空间HoSTSim2Sim部
- 深蓝学院《⼈形机器⼈运动控制》课程第1章
- 已完成实践1中MuJoCo+PyTorch环境配置
- 本作业对应课程第2章第2节：⼈形机器⼈动作空间（ActionSpace）。
- 境中，为23⾃由度UnitreeG1⼈形机器⼈部署HoST预训练策略，完成Sim2Sim站起控制。
- 理解增量动作空间设计 掌握HoST增量动作空间与标准残差动作空间的设计差
- 组装76维单步观测 o_t ，并维护6步历史 O_t （共
- 部署预训练策略 在MuJoCo中运⾏TorchScript策略，实现G1从躺倒姿
- 录制仿真视频 通过配置⽂件开启视频保存，⽤于作业提交
- 你需要完成的代码： deploy_mujoco_host_student.
- py 中的4个TODO（其余框架代码已提
- 4个TODO分别对应下⽂中的四个理论环节——状态读取、观测构建、历史维护、
- 动作映射——将在后续展开具体实现要求。
- 本节完整介绍HoST⽅法的理论背景，内容对应课程讲义第2章第2节。
- 阅读后续的环境配置与代码实现部分——理论中的每个公式，都将在后续的TODO中有直接的代码对
- 符号说明：下⽂公式均⽤纯⽂本表⽰，变量与代码/config的对应关系⻅各节表格。

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Algorithms for Reinforcement Learning 书籍.pdf`（sha `3ed21cbcaa6b`）· 第3页

Figure 1: The basic reinforcement learning scenario
describe the core ideas together with a large number of state of the art algorithms,
followed by the discussion of their theoretical properties and limitations.
Keywords: reinforcement learning; Markov Decision Processes; temporal diﬀerence learn-
ing; stochastic approximation; two-timescale stochastic approximation; Monte-Carlo meth-
ods; simulation optimization; function approximation; stochastic gradient methods; least-
squares methods; overﬁtting; bias-variance tradeoﬀ; online learning; active learning; plan-
ning; simulation; PAC-learning; Q-learning; actor-critic methods; policy gradient; natural
gradient
1 Overview
Reinforcement learning (RL) refers to both a learning problem and a subﬁeld of machine
learning. As a learning problem, it refers to learning to control a system so as to maxi-
mize some numerical value which represents a long-term objective. A typical setting where
reinforcement learning operates is shown in Figure 1: A controller receives the controlled
system’s state and a reward associated with the last state transition. It then calculates an
action which is sent back to the system. In response, the system makes a transition to a
new state and the cycle is repeated. The problem is to learn a way of controlling the system
so as to maximize the total reward. The learning problems diﬀer in the details of how the
data is collected and how performance is measured.
In this book, we assume that the system that

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/10.1.1.80.7501.pdf`（sha `721de6a05a6b`）· 第2页

280 C. WATKINS AND P. DAYAN
2. The task for Q-learning
Consider a computational agent moving around some discrete, finite world, choosing one
from a finite collection of actions at every time step. The world constitutes a controlled
Markov process with the agent as a controller. At step n, the agent is equipped to register
the state xn (€ X) of the world, an can choose its action an (€ 2)1 accordingly. The agent
receives a probabilistic reward rn, whose mean value (RXn (an) depends only on the state
and action, and the state of the world changes probabilistically to yn according to the law:
The task facing the agent is that of determining an optimal policy, one that maximizes total
discounted expected reward. By discounted reward, we mean that rewards received s steps
hence are worth less than rewards received now, by a factor of ys (0 < y < 1). Under
a policy T, the value of state x is
because the agent expects to receive (Rx(r(x)) immediately for performing the action I
recommends, and then moves to a state that is 'worth' V*(y) to it, with probability
Pxy [>(*)]. The theory of DP (Bellman & Dreyfus, 1962; Ross, 1983) assures us that there
is at least one optimal stationary policy T* which is such that
is as well as an agent can do from state x. Although this might look circular, it is actually
well defined, and DP provides a number of methods for calculating V* and one T*( assum-
ing that (Rx(a) and Pxy[a] are known. The task facing a Q, learner is that of determining
a f*

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_robotics/drl_grasp/1701.08878.pdf`（sha `ea7527290ebc`）· 第11页

5 Continuous action space algorithms (CAS)
5.1 Normalized advantage functions (NAF)
Gu et al. proposed a model free approach that used Q-learning to plan in continuous
action spaces with deep neural networks, which they refer as Normalized advance
functions (NAF). The idea behind NAF is to describe Q function in a way such
that its maximum, argmaxaQ(st,at) can be obtained easily and analytically during
the Q-learning update. The inherent processes are equivalent to that of Duelling
networks as a separate value function V (s|θ) and advantage term are estimated.
But, the diﬀerence is that the advantage in this case is parametrized as a quadratic
function of non-linear features of the state:
Q(s,a|θ) = A(s,a|θ) + V (s|θ) (9)
A(s,a|θ) = −1 2(a−µ(s|θ)P (s|θ)(a−µ(s|θ) (10)
P (s|θ) is a state-dependent, positive deﬁnite square matrix that is parametrized
by L(s|θ)L(s|θ)T , where L is a lower triangular matrix whose entries come from
the linear activations of the neural network. The rest of the network architecture
is similar to that of DQN by Mnih et al. The paper also explored the use of a
hybrid model based method by generating imagination rollouts from ﬁtted dynamics
model. This incorporated the inclusion of synthetic experience data from the ﬁtted
local linear feedback controllers and including them in the replay buﬀer of on-policy
exploration of Q-learning.
The algorithms was tested in several robotic environments as shown in Fig.5. The
Figure 5: Robotic manipulation and locomo

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/1810.01940.pdf`（sha `ac70218a4f93`）· 第1页

Rashmi Ugarakhod
PES Center for Int. Sys.;
Dept of ECE, PES University
Bangalore, India.
rashmi.ugarakhod@gmail.co
m
Koshy George
PES Center for Int. Sys.;
Dept. of Tel. Engg.,
PESIT, Bangalore, India.
kgeorge@pes.edu
Abstract—Designing optimal controllers continues to be
challenging as systems are becoming complex and are inherently
nonlinear. The principal advantage of reinforcement learning
(RL) is its ability to learn from the interaction with the
environment and provide optimal control strategy. In this paper,
RL is explored in the context of control of the benchmark cart-
pole dynamical system with no prior knowledge of the dynamics.
RL algorithms such as temporal-difference, policy gradient
actor-critic, and value function approximation are compared in
this context with the standard LQR solution. Further, we propose
a novel approach to integrate RL and swing-up controllers.

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Deep RL/drl_theories/thesis.pdf`（sha `3916a06e2943`）· 第3页

abstract
This thesis is mostly focused on reinforcement learning, which is viewed as an opti-
mization problem: maximize the expected total reward with respect to the parameters
of the policy. The ﬁrst part of the thesis is concerned with making policy gradient meth-
ods more sample-efﬁcient and reliable, especially when used with expressive nonlinear
function approximators such as neural networks. Chapter 3 considers how to ensure
that policy updates lead to monotonic improvement, and how to optimally update a
policy given a batch of sampled trajectories. After providing a theoretical analysis, we
propose a practical method called trust region policy optimization (TRPO), which performs
well on two challenging tasks: simulated robotic locomotion, and playing Atari games
using screen images as input. Chapter 4 looks at improving sample complexity of pol-
icy gradient methods in a way that is complementary to TRPO: reducing the variance
of policy gradient estimates using a state-value function. Using this method, we obtain
state-of-the-art results for learning locomotion controllers for simulated 3D robots.
Reinforcement learning can be viewed as a special case of optimizing an expectation,
and similar optimization problems arise in other areas of machine learning; for exam-
ple, in variational inference, and when using architectures that include mechanisms for
memory and attention. Chapter 5 provides a unifying view of these problems, with a
general calculus for obtaining grad

