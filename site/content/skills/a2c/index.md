+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Actor-Critic"
skill_id = "a2c"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "A2C/A3C/IMPALA、并行采样与优势估计"
math = false
source = "sources/content/skills/a2c.md"
+++

# Actor-Critic

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`a2c`

## 技能概述

A2C/A3C/IMPALA、并行采样与优势估计

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | Interviewing 9e084758ad2a4922a2cbc86a6d01b3d4.md | MD |
| Learning/LLMs | Interviewing 9e084758ad2a4922a2cbc86a6d01b3d4.md | MD |
| Learning/LLMs-Interview | Interviewing 9e084758ad2a4922a2cbc86a6d01b3d4.md | MD |
| LLMs/llm-cookbook | How to lead at Blendle 08d66c91017c4a3c85da0601bf9fe150.md | MD |
| AI Basics/动手学强化学习 | 第10章-Actor-Critic算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 09.Actor-Critic 算法.ipynb | IPYNB |
| Learning/LLMs | How to lead at Blendle 08d66c91017c4a3c85da0601bf9fe150.md | MD |
| Learning/LLMs-Interview | How to lead at Blendle 08d66c91017c4a3c85da0601bf9fe150.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- This should scare the bejeezus out of you.
- Years of interviewing experience and research taught us a few things.
- Embed these pointers in your interviewing and you'll notice right away.
- No-good money back.
- An unstructured interview (winging it) is a very poor way of gathering information for a hiring decision.
- You should approach this talk with a strategy.
- What are you hoping to get out of the meeting and how are you going to get it?
- It starts at the moment you and your team decided to hire someone.
- That's the point you come up with a solid profile, with both hard, concrete as soft and abstract requirements.
- This profile should lead your questioning.
- Keep in mind that an interview is not the best predictor for future succes and not the best way to see if someone is actually good at their job.
- That's why we do assignments and pair sessions.
- With that knowledge you can focus on the more abstract and soft stuff which is impossible to measure with an assignment.
- Here's a basic structure that could help you and cover the basics, but make sure to actually prepare your interviews, don't wing it.
- You're wasting someone's time if you do.
- Here's an outline, you can shuffle the blocks of course.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Imitation Learning/1701.07274.pdf`（sha `b0bc463b9a90`）· 第13页

algorithm
TD(λ)
SARSA(λ) ADP
LSTD(λ)
LSPE(λ) Fitted-Q
Residual
Gradient
GTD(λ)
GQ(λ)
linear
computation ✓ ✓ ✓ ✓
issue
nonlinear
convergent ✓ ✓ ✓
off-policy
convergent ✓ ✓ ✓
model-free,
online ✓ ✓ ✓ ✓
converges to
PBE = 0 ✓ ✓ ✓ ✓ ✓
Table 1: RL Issues vs. Algorithms
tion A(at,st) = Q(at,st) −V (st), since Rt is an estimate of Q(at,st). Algorithm 5 presents the
pseudo code for REINFORCE algorithm in the episodic case.
Input: policy π(a|s,θ), ˆv(s,w)
Parameters: step sizes, α> 0, β > 0
Output: policy π(a|s,θ)
initialize policy parameter θ and state-value weights w
for true do
generate an episode s0, a0, r1, ··· , sT−1, aT−1, rT , following π(·|·,θ)
for each step t of episode 0, ··· , T − 1 do
Gt ← return from step t
δ←Gt − ˆv(st,w)
w←w + βδ∇w ˆv(st,w)
θ←θ + αγtδ∇θlogπ(at|st,θ)
end
end
Algorithm 5: REINFORCE with baseline (episodic), adapted from Sutton and Barto (2018)
In actor-critic algorithms, the critic updates action-value function parameters, and the actor updates
policy parameters, in the direction suggested by the critic. Algorithm 6 presents the pseudo code for
one-step actor-critic algorithm in the episodic case.
Input: policy π(a|s,θ), ˆv(s,w)
Parameters: step sizes, α> 0, β > 0
Output: policy π(a|s,θ)
initialize policy parameter θ and state-value weights w
for true do
initialize s, the ﬁrst state of the episode
I ← 1
for s is not terminal do
a∼π(·|s,θ)
take action a, observe s′, r
δ←r + γˆv(s′,w) − ˆv(s,w) (if s′ is terminal, ˆv(s′,w) .= 0)
w←w + βδ∇w ˆv(st,w)
θ←θ + α

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/基于层次深度强化学习的带电作业机械臂控制技术.pdf`（sha `6a4a6de0dafd`）· 第2页

460 高电压技术 2020, 46(2)
2016 年，随着“AlphaGo”打败李世石，人工
智能技术迎来新一轮发展热潮，深度强化学习是其
中最受期待的关键技术之一，利用具有强大拟合能
力的深度神经网络建立策略函数，将传统的值迭代
计算转化为对神经网络的训练，打破了经典强化学
习对于状态维度和离散动作的限制。虽然存在奖励
稀疏、样本采集困难、稳定性较差等问题，但已在
游戏、机器人控制、对话系统、自动驾驶、节能、电
力系统和复合能流优化等领域发挥了重要作用[7-10]。
研究人员开展了深度强化学习在工业机器人
抓取、定位和避障等领域的探索研究，并取得了一
定成效[11-14]。文献[15]基于深度强化学习，通过工
具在不同作业任务的表现效果，评估作业工具最优
抓取点和抓取稳定性，实现机械臂根据不同任务类
型，稳定抓取不同形状的工具完成无障碍地导航并
完成作业。文献[16]将强化学习方法用于机械臂的
避障导航任务，实现了机械臂无碰障路径规划。但
是模型仅针对单一目标点进行训练和测试，没有实
现全作业空间决策。文献[17]提出将机械臂 3 段臂
视为 3 个不同智能体，限制 3 段臂始终处于同平面
且分别设置策略，实现了机械臂在全作业空间决策。
通过降低自由度降低了探索复杂度，但固定的姿态
无法适应复杂环境带电作业对安全距离的要求[18]。
分析以上研究成果可以看出，机械臂的避障导航过
程存在不同状态—策略分布差异大和正向反馈奖励
稀疏两大核心问题。仅使用单一的强化学习模型不
能完整的探索空间，易造成策略陷入局部极小，且
不能通过长时间多轮次的训练得出全空间机械臂避
障导航控制策略。
本文通过深入分析机械臂的带电作业过程和
动作次序，提出采用层次强化学习模型，建立分段
决策并设置中间奖励，解决策略链过长及反馈奖励
稀疏导致的空间探索和策略学习困难的问题，实现
机械臂的避障导航，并保证足够的安全作业距离，
为进一步实现全自主带电作业奠定基础。
1  深度强化学习技术
假设在时间 t，环境的状态空间量为 st，智能体
获得来自环境的反馈奖励 rt，rt 是状态量 st 的函数，
可表示为 rt=g(st)。为了得到 t 时刻的动作，智能体
通过计算策略分布函数 π(·|s)计算或者采样得到 at
∈A，其中 A 是智能体可能动作的集合。智能体通
过执行 at，使环境状态量 st 转移到 st+1，其中 st+1=f(st,
at)。重复执行直到完成任务目标或者到达上限T ，
得到可应用于强化学习训练的策略轨迹，表示为 τ，
见式(1)。
 {( , , ) | 1 }ttts ar t T   (1)
为了评价各个状态 ts 的价值，强化学习定义了
状态价值函数 Vπ(st)及状态–动作价值函数 Qπ(s，a)，
用于评估处于各状态及执行相应动作时未来可能获
得的奖励期望，见式(2)和式(3)：
  
π
:()= | ,πttVsER s s   (2)
  
π
:(, )= | , ,πtt tQsaER s sa a   (3)
式中，Rt:∞为累积折扣奖励见式(4)。
 :
0
i
tti
i
Rr

 

  (4)
式中为奖励折扣因子。
由此可定义优势函数 Aπ(s，a)，用于表征状态
s 下，动作 a 相对于动作集合 A 中其他元素的优劣，
见式(5)。
 ππ π(, )= (, ) ()A sa Q sa V s  (5)
1.1  深度 Q 网络
深度 Q 网络(deep Q netwo

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/David Silver/pg.pdf`（sha `28105c485c64`）· 第2页

Lecture 7: Policy Gradient
Outline
1 Introduction
2 Finite Diﬀerence Policy Gradient
3 Monte-Carlo Policy Gradient
4 Actor-Critic Policy Gradient

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/David Silver/pg.pdf`（sha `28105c485c64`）· 第4页

Lecture 7: Policy Gradient
Introduction
Value-Based and Policy-Based RL
Value Based
Learnt Value Function
Implicit policy
(e.g. ϵ-greedy)
Policy Based
No Value Function
Learnt Policy
Actor-Critic
Learnt Value Function
Learnt Policy
Value Function Policy
Actor
CriticValue-Based Policy-Based

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Imitation Learning/1810.06339.pdf`（sha `e0a07e4b12db`）· 第2页

CONTENTS
1 Introduction 5
2 Background 8
2.1 Artiﬁcial Intelligence . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 8
2.2 Machine Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 10
2.3 Deep Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 11
2.4 Reinforcement Learning . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 12
2.4.1 Problem Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 13
2.4.2 Value Function . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 13
2.4.3 Exploration vs. Exploitation . . . . . . . . . . . . . . . . . . . . . . . . . 14
2.4.4 Dynamic Programming . . . . . . . . . . . . . . . . . . . . . . . . . . . . 14
2.4.5 Monte Carlo . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
2.4.6 Temporal Difference Learning . . . . . . . . . . . . . . . . . . . . . . . . 16
2.4.7 Multi-step Bootstrapping . . . . . . . . . . . . . . . . . . . . . . . . . . . 17
2.4.8 Model-based RL . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
2.4.9 Function Approximation . . . . . . . . . . . . . . . . . . . . . . . . . . . 18
2.4.10 Policy Optimization . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 20
2.4.11 Deep RL . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 21
2.4.12 Brief Summary . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 22
2.5 Resources . . . . . . . . . . . . . 

