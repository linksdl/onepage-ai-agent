+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MDP 与值函数"
skill_id = "rl-mdp"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 14
description = "多臂老虎机（ε-greedy/UCB/汤普森采样/累积懊悔）、马尔可夫决策过程、Bellman 方程、值函数与动作值函数、策略迭代与值迭代。以动手学强化学习多臂老虎机与 MDP 章节为主体。"
math = true
+++

# MDP 与值函数

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-mdp`

## 技能概述

马尔可夫决策过程（MDP）是强化学习最核心的数学抽象：智能体在状态 $s$ 中选择动作 $a$，环境按转移概率 $P(s'|s,a)$ 给出下一状态和奖励 $r$。目标不是拟合单步标签，而是最大化长期折扣回报。值函数把"未来期望回报"压缩成一个可递归求解的量，Bellman 方程则是所有 value-based 方法的地基。

主线：**MDP 建模 → 回报与折扣 → Bellman 期望方程 → Bellman 最优方程 → 值/策略迭代**。

```mermaid
flowchart TD
    A[状态 s] --> B[策略 π 选择动作 a]
    B --> C[环境转移 P s'|s,a]
    C --> D[奖励 r 与下一状态 s']
    D --> E[值函数 V(s) / Q(s,a)]
    E --> F[Bellman 递归]
    F --> G[值迭代 / 策略迭代]
    G --> H[最优策略 π*]
    H --> B
```

## 前置：多臂老虎机（动手学强化学习第2章）

多臂老虎机（Multi-Armed Bandit）是**没有状态转移**的简化 RL——K 根拉杆各有未知中奖概率，每步选一根得奖励，目标是最大化累计奖励（等价于最小化**累积懊悔** $\mathrm{Regret}_T=\sum_{t=1}^T(r^*-r_t)$，$r^*$ 为最优拉杆期望奖励）。它把**探索-利用权衡**剥离到最纯粹的形式：

| 策略 | 机制 | 特点 |
|---|---|---|
| **ε-greedy** | 以 ε 概率随机探索、否则选当前估值最大的拉杆 | 简单；固定 ε 懊悔线性增长 |
| **衰减 ε-greedy** | ε 随时间衰减（如 $\epsilon_t=1/t$） | 早期多探索、后期多利用 |
| **UCB（置信上界）** | 选 $\hat r_k+c\sqrt{\frac{\ln t}{2N_k}}$ 最大的拉杆，优先尝试次数少的 | 乐观面对不确定性，懊悔对数级；凭经验自信地探索 |
| **汤普森采样** | 每根拉杆维护 Beta 后验 $Beta(\alpha_k,\beta_k)$，采样后取最大者 | 贝叶斯式随机探索，实测常优于 UCB |

增量更新估值：$\hat r_k\leftarrow\hat r_k+\frac{1}{N_k}(r-\hat r_k)$。Bandit 与 MDP 的区别：**无状态、无转移、单步奖励**——是 MDP 在 $\mathcal{S}$ 退化为一个状态时的特例。

## 核心概念

### 1. MDP 五元组

$$
\mathcal{M}=(\mathcal{S},\mathcal{A},P,R,\gamma)
$$

- $\mathcal{S}$：状态集合，可离散也可连续。
- $\mathcal{A}$：动作集合。
- $P(s'|s,a)$：状态转移概率。
- $R(s,a,s')$：奖励函数。
- $\gamma\in[0,1]$：折扣因子，决定未来奖励权重。

折扣回报：
$$
G_t=\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}
$$

### 2. 值函数与 Bellman 方程

状态值函数：
$$
V^\pi(s)=\mathbb{E}_\pi\left[\sum_{k=0}^{\infty}\gamma^k R_{t+k+1}\mid S_t=s\right]
$$

动作值函数：
$$
Q^\pi(s,a)=\mathbb{E}_\pi[G_t\mid S_t=s,A_t=a]
$$

Bellman 期望方程：
$$
V^\pi(s)=\sum_a\pi(a|s)\sum_{s',r}P(s',r|s,a)\big[r+\gamma V^\pi(s')\big]
$$

Bellman 最优方程：
$$
V^*(s)=\max_a\sum_{s',r}P(s',r|s,a)\big[r+\gamma V^*(s')\big]
$$
$$
Q^*(s,a)=\sum_{s',r}P(s',r|s,a)\big[r+\gamma\max_{a'}Q^*(s',a')\big]
$$

### 3. 值迭代与策略迭代

- **策略迭代**：反复做策略评估与策略改进，通常迭代次数少但每轮计算重。
- **值迭代**：直接对 $V$ 做贝尔曼最优备份， simplicity 更高，但每轮隐含一次策略改进。
- **广义策略迭代（GPI）**：评估与改进不必完全收敛，实践中常交替进行。

## 代码骨架：网格世界值迭代

```python
def value_iteration(P, R, gamma=0.9, tol=1e-6):
    # P[s][a] = list of (prob, s_next, reward, done)
    V = {s: 0.0 for s in P}

    while True:
        delta = 0.0
        for s in P:
            best = -float("inf")
            for a in P[s]:
                q = sum(p * (r + gamma * (0.0 if done else V[s2]))
                        for p, s2, r, done in P[s][a])
                best = max(best, q)
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < tol:
            break

    pi = {s: max(P[s], key=lambda a: expected_q(P[s][a], V, gamma))
          for s in P}
    return V, pi
```

注意：
- Terminal state 的值通常固定为 0。
- 折扣因子过小会短视，过大则方差高、收敛慢。
- 连续状态/动作时无法精确枚举，需要函数逼近与采样方法。

## 对比表

| 概念 | 回答的问题 | 典型算法 |
|---|---|---|
| MDP | 环境如何建模 | 动态规划、model-based RL |
| POMDP | 状态不可完全观测怎么办 | 信念状态、滤波、记忆策略 |
| Bandit | 没有状态转移时如何选动作 | ε-greedy、UCB、Thompson Sampling |
| semi-MDP | 动作持续时间不固定 | 分层强化学习、option framework |
| Value-based | 学 Q/V 再取 argmax | Q-learning、DQN |
| Policy-based | 直接优化策略参数 | REINFORCE、PPO |

## 面试追问链

- **Q：马尔可夫性质是什么？** → 未来只依赖当前状态，与更早历史无关；若观测不完整，需要用 POMDP 或记忆机制补足。
- **Q：为什么需要折扣因子？** → 保证无限时域回报收敛，也表达"近期奖励更确定/更重要"的偏好。
- **Q：Bellman 方程为什么成立？** → 长期回报可拆成当前奖励加上下一状态的最优后续回报，这是动态规划的核心。
- **Q：值迭代和策略迭代差别？** → 值迭代直接逼近最优值；策略迭代在评估与改进之间交替，通常收敛更快但单步更贵。
- **Q：Q 和 V 的区别？** → V 评价状态，Q 评价状态-动作对；有模型时 Q 用于选动作，无模型时 Q-learning 直接学 Q。
- **Q：连续动作空间为什么不能直接 argmax Q？** → 动作无限多，需用策略梯度、确定性策略梯度或采样优化。
- **Q：ε-greedy 的累积懊悔为什么线性增长？** → 固定 ε 每步都以恒定概率选次优拉杆，错误次数随步数线性累积；衰减 ε（如 1/t）或 UCB 能把懊悔压到对数级。
- **Q：UCB 和汤普森采样的探索方式有何本质不同？** → UCB 是确定性的"乐观估计"——给尝试少的拉杆加置信上界后取最大；汤普森采样是贝叶斯随机化——从各拉杆的后验分布采样后取最大，用随机性实现探索。

<!-- course-full-migration:hrl:lesson3:start -->

## 动手学强化学习 · 第3章 马尔可夫决策过程

教程链接：[马尔可夫决策过程](https://github.com/boyu-ai/Hands-on-RL/blob/main/第3章-马尔可夫决策过程.ipynb)

### 1. 马尔可夫奖励过程

```python
import numpy as np
np.random.seed(0)
# 定义状态转移概率矩阵P
P = [
    [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.6, 0.0, 0.4],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.7],
    [0.0, 0.2, 0.3, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
]
P = np.array(P)

rewards = [-1, -2, -2, 10, 1, 0]  # 定义奖励函数
gamma = 0.5  # 定义折扣因子

# 给定一条序列,计算从某个索引（起始状态）开始到序列最后（终止状态）得到的回报
def compute_return(start_index:int, chain:list[int], gamma:float) -> float:
    G = 0
    for i in reversed(range(start_index, len(chain))):
        G = gamma * G + rewards[chain[i] - 1]
    return G

# 一个状态序列,s1-s2-s3-s6
chain = [1, 2, 3, 6]
start_index = 0
G = compute_return(start_index, chain, gamma)
print("根据本序列计算得到回报为：%s。" % G)
```

```python
def compute(P:np.ndarray, rewards:list[float], gamma:float, states_num:int) -> float:
    ''' 利用贝尔曼方程的矩阵形式计算解析解,states_num是MRP的状态数 '''
    rewards = np.array(rewards).reshape((-1, 1))  #将rewards写成列向量形式
    value = np.dot(np.linalg.inv(np.eye(states_num, states_num) - gamma * P),
                   rewards)
    return value

V = compute(P, rewards, gamma, 6)
print("MRP中每个状态价值分别为\n", V)
```

### 2. 马尔可夫决策过程

在马尔可夫奖励过程（MRP）的基础上加入动作，就得到了马尔可夫决策过程（MDP）。

```python
S = ["s1", "s2", "s3", "s4", "s5"]  # 状态集合
A = ["保持s1", "前往s1", "前往s2", "前往s3", "前往s4", "前往s5", "概率前往"]  # 动作集合
# 状态转移函数
P = {
    "s1-保持s1-s1": 1.0,
    "s1-前往s2-s2": 1.0,
    "s2-前往s1-s1": 1.0,
    "s2-前往s3-s3": 1.0,
    "s3-前往s4-s4": 1.0,
    "s3-前往s5-s5": 1.0,
    "s4-前往s5-s5": 1.0,
    "s4-概率前往-s2": 0.2,
    "s4-概率前往-s3": 0.4,
    "s4-概率前往-s4": 0.4,
}
# 奖励函数
R = {
    "s1-保持s1": -1,
    "s1-前往s2": 0,
    "s2-前往s1": -1,
    "s2-前往s3": -2,
    "s3-前往s4": -2,
    "s3-前往s5": 0,
    "s4-前往s5": 10,
    "s4-概率前往": 1,
}
gamma = 0.5  # 折扣因子
MDP = (S, A, P, R, gamma)

# 策略1,随机策略
Pi_1 = {
    "s1-保持s1": 0.5,
    "s1-前往s2": 0.5,
    "s2-前往s1": 0.5,
    "s2-前往s3": 0.5,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.5,
    "s4-概率前往": 0.5,
}
# 策略2
Pi_2 = {
    "s1-保持s1": 0.6,
    "s1-前往s2": 0.4,
    "s2-前往s1": 0.3,
    "s2-前往s3": 0.7,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.1,
    "s4-概率前往": 0.9,
}

# 把输入的两个字符串通过“-”连接,便于使用上述定义的P、R变量
def join(str1, str2):
    return str1 + '-' + str2
```

```python
gamma = 0.5
# 转化后的MRP的状态转移矩阵（Pi_1）
P_from_mdp_to_mrp = [
    [0.5, 0.5, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.5],
    [0.0, 0.1, 0.2, 0.2, 0.5],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]
P_from_mdp_to_mrp = np.array(P_from_mdp_to_mrp)
R_from_mdp_to_mrp = [-0.5, -1.5, -1.0, 5.5, 0]

V = compute(P_from_mdp_to_mrp, R_from_mdp_to_mrp, gamma, 5)
print("MDP中每个状态价值分别为\n", V)
```

### 3. 蒙特卡洛方法

用蒙特卡洛方法的好处在于我们不需要知道 MDP 的状态转移函数和奖励函数，它可以得到一个近似值，并且采样数越多越准确。

```python
def sample(MDP:tuple, Pi:dict, timestep_max:int, number:int) -> list[list]:
    ''' 采样函数,策略Pi,限制最长时间步timestep_max,总共采样序列数number '''
    S, A, P, R, gamma = MDP
    episodes = []
    for _ in range(number):
        episode = []
        timestep = 0
        s = S[np.random.randint(4)]  # 随机选择一个除s5以外的状态s作为起点
        # 当前状态为终止状态或者时间步太长时,一次采样结束
        while s != "s5" and timestep <= timestep_max:
            timestep += 1
            rand, temp = np.random.rand(), 0
            # 在状态s下根据策略选择动作
            for a_opt in A:
                temp += Pi.get(join(s, a_opt), 0)
                if temp > rand:
                    a = a_opt
                    r = R.get(join(s, a), 0)
                    break
            rand, temp = np.random.rand(), 0
            # 根据状态转移概率得到下一个状态s_next
            for s_opt in S:
                temp += P.get(join(join(s, a), s_opt), 0)
                if temp > rand:
                    s_next = s_opt
                    break
            episode.append((s, a, r, s_next))  # 把（s,a,r,s_next）元组放入序列中
            s = s_next  # s_next变成当前状态,开始接下来的循环
        episodes.append(episode)
    return episodes

# 采样5次,每个序列最长不超过20步
episodes = sample(MDP, Pi_1, 20, 5)
print('第一条序列\n', episodes[0])
print('第二条序列\n', episodes[1])
print('第五条序列\n', episodes[4])
```

```python
# 对所有采样序列计算所有状态的价值
def MC(episodes:list[list], V:dict, N:dict, gamma:float):
    for episode in episodes:
        G = 0
        for i in range(len(episode) - 1, -1, -1):  #一个序列从后往前计算
            (s, a, r, s_next) = episode[i]
            G = r + gamma * G
            N[s] = N[s] + 1
            V[s] = V[s] + (G - V[s]) / N[s]

timestep_max = 20
# 采样1000次,可以自行修改
episodes = sample(MDP, Pi_1, timestep_max, 1000)
gamma = 0.5
V = {"s1": 0, "s2": 0, "s3": 0, "s4": 0, "s5": 0}
N = {"s1": 0, "s2": 0, "s3": 0, "s4": 0, "s5": 0}
MC(episodes, V, N, gamma)
print("使用蒙特卡洛方法计算MDP的状态价值为\n", V)
```

### 4. 占用度量

占用度量（occupancy measure）表示动作状态对$(s,a)$被访问到的概率。

```python
def occupancy(episodes:list[list], s:str, a:str, timestep_max:int, gamma:float) -> float:
    ''' 计算状态动作对（s,a）出现的频率,以此来估算策略的占用度量 '''
    rho = 0
    total_times = np.zeros(timestep_max)  # 记录每个时间步t各被经历过几次
    occur_times = np.zeros(timestep_max)  # 记录(s_t,a_t)==(s,a)的次数
    for episode in episodes:
        for i in range(len(episode)):
            (s_opt, a_opt, r, s_next) = episode[i]
            total_times[i] += 1
            if s == s_opt and a == a_opt:
                occur_times[i] += 1
    for i in reversed(range(timestep_max)):
        if total_times[i]:
            rho += gamma**i * occur_times[i] / total_times[i]   # 采用近似估计
    return (1 - gamma) * rho

gamma = 0.5
timestep_max = 1000

episodes_1 = sample(MDP, Pi_1, timestep_max, 1000)
episodes_2 = sample(MDP, Pi_2, timestep_max, 1000)
rho_1 = occupancy(episodes_1, "s4", "概率前往", timestep_max, gamma)
rho_2 = occupancy(episodes_2, "s4", "概率前往", timestep_max, gamma)
print(rho_1, rho_2)
```

<!-- course-full-migration:hrl:lesson3:end -->

<!-- course-full-migration:hrl-code:lesson3:start -->

## 动手学强化学习 · 第3章 马尔可夫决策过程 · 代码

```python
import numpy as np
np.random.seed(0)
# 定义状态转移概率矩阵P
P = [
    [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.6, 0.0, 0.4],
    [0.0, 0.0, 0.0, 0.0, 0.3, 0.7],
    [0.0, 0.2, 0.3, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
]
P = np.array(P)

rewards = [-1, -2, -2, 10, 1, 0]  # 定义奖励函数
gamma = 0.5  # 定义折扣因子

# 给定一条序列,计算从某个索引（起始状态）开始到序列最后（终止状态）得到的回报
def compute_return(start_index, chain, gamma):
    G = 0
    for i in reversed(range(start_index, len(chain))):
        G = gamma * G + rewards[chain[i] - 1]
    return G

# 一个状态序列,s1-s2-s3-s6
chain = [1, 2, 3, 6]
start_index = 0
G = compute_return(start_index, chain, gamma)
print("根据本序列计算得到回报为：%s。" % G)

# 根据本序列计算得到回报为：-2.5。
```

```python
def compute(P, rewards, gamma, states_num):
    ''' 利用贝尔曼方程的矩阵形式计算解析解,states_num是MRP的状态数 '''
    rewards = np.array(rewards).reshape((-1, 1))  #将rewards写成列向量形式
    value = np.dot(np.linalg.inv(np.eye(states_num, states_num) - gamma * P),
                   rewards)
    return value

V = compute(P, rewards, gamma, 6)
print("MRP中每个状态价值分别为\n", V)

# MRP中每个状态价值分别为
#  [[-2.01950168]
#  [-2.21451846]
#  [ 1.16142785]
#  [10.53809283]
#  [ 3.58728554]
#  [ 0.        ]]
```

```python
S = ["s1", "s2", "s3", "s4", "s5"]  # 状态集合
A = ["保持s1", "前往s1", "前往s2", "前往s3", "前往s4", "前往s5", "概率前往"]  # 动作集合
# 状态转移函数
P = {
    "s1-保持s1-s1": 1.0,
    "s1-前往s2-s2": 1.0,
    "s2-前往s1-s1": 1.0,
    "s2-前往s3-s3": 1.0,
    "s3-前往s4-s4": 1.0,
    "s3-前往s5-s5": 1.0,
    "s4-前往s5-s5": 1.0,
    "s4-概率前往-s2": 0.2,
    "s4-概率前往-s3": 0.4,
    "s4-概率前往-s4": 0.4,
}
# 奖励函数
R = {
    "s1-保持s1": -1,
    "s1-前往s2": 0,
    "s2-前往s1": -1,
    "s2-前往s3": -2,
    "s3-前往s4": -2,
    "s3-前往s5": 0,
    "s4-前往s5": 10,
    "s4-概率前往": 1,
}
gamma = 0.5  # 折扣因子
MDP = (S, A, P, R, gamma)

# 策略1,随机策略
Pi_1 = {
    "s1-保持s1": 0.5,
    "s1-前往s2": 0.5,
    "s2-前往s1": 0.5,
    "s2-前往s3": 0.5,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.5,
    "s4-概率前往": 0.5,
}
# 策略2
Pi_2 = {
    "s1-保持s1": 0.6,
    "s1-前往s2": 0.4,
    "s2-前往s1": 0.3,
    "s2-前往s3": 0.7,
    "s3-前往s4": 0.5,
    "s3-前往s5": 0.5,
    "s4-前往s5": 0.1,
    "s4-概率前往": 0.9,
}

# 把输入的两个字符串通过“-”连接,便于使用上述定义的P、R变量
def join(str1, str2):
    return str1 + '-' + str2
```

```python
gamma = 0.5
# 转化后的MRP的状态转移矩阵
P_from_mdp_to_mrp = [
    [0.5, 0.5, 0.0, 0.0, 0.0],
    [0.5, 0.0, 0.5, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.5, 0.5],
    [0.0, 0.1, 0.2, 0.2, 0.5],
    [0.0, 0.0, 0.0, 0.0, 1.0],
]
P_from_mdp_to_mrp = np.array(P_from_mdp_to_mrp)
R_from_mdp_to_mrp = [-0.5, -1.5, -1.0, 5.5, 0]

V = compute(P_from_mdp_to_mrp, R_from_mdp_to_mrp, gamma, 5)
print("MDP中每个状态价值分别为\n", V)

# MDP中每个状态价值分别为
#  [[-1.22555411]
#  [-1.67666232]
#  [ 0.51890482]
#  [ 6.0756193 ]
#  [ 0.        ]]
```

```python
def sample(MDP, Pi, timestep_max, number):
    ''' 采样函数,策略Pi,限制最长时间步timestep_max,总共采样序列数number '''
    S, A, P, R, gamma = MDP
    episodes = []
    for _ in range(number):
        episode = []
        timestep = 0
        s = S[np.random.randint(4)]  # 随机选择一个除s5以外的状态s作为起点
        # 当前状态为终止状态或者时间步太长时,一次采样结束
        while s != "s5" and timestep <= timestep_max:
            timestep += 1
            rand, temp = np.random.rand(), 0
            # 在状态s下根据策略选择动作
            for a_opt in A:
                temp += Pi.get(join(s, a_opt), 0)
                if temp > rand:
                    a = a_opt
                    r = R.get(join(s, a), 0)
                    break
            rand, temp = np.random.rand(), 0
            # 根据状态转移概率得到下一个状态s_next
            for s_opt in S:
                temp += P.get(join(join(s, a), s_opt), 0)
                if temp > rand:
                    s_next = s_opt
                    break
            episode.append((s, a, r, s_next))  # 把（s,a,r,s_next）元组放入序列中
            s = s_next  # s_next变成当前状态,开始接下来的循环
        episodes.append(episode)
    return episodes

# 采样5次,每个序列最长不超过1000步
episodes = sample(MDP, Pi_1, 20, 5)
print('第一条序列\n', episodes[0])
print('第二条序列\n', episodes[1])
print('第五条序列\n', episodes[4])

# 第一条序列
#  [('s1', '前往s2', 0, 's2'), ('s2', '前往s3', -2, 's3'), ('s3', '前往s5', 0, 's5')]
# 第二条序列
#  [('s4', '概率前往', 1, 's4'), ('s4', '前往s5', 10, 's5')]
# 第五条序列
#  [('s2', '前往s3', -2, 's3'), ('s3', '前往s4', -2, 's4'), ('s4', '前往s5', 10, 's5')]
```

```python
# 对所有采样序列计算所有状态的价值
def MC(episodes, V, N, gamma):
    for episode in episodes:
        G = 0
        for i in range(len(episode) - 1, -1, -1):  #一个序列从后往前计算
            (s, a, r, s_next) = episode[i]
            G = r + gamma * G
            N[s] = N[s] + 1
            V[s] = V[s] + (G - V[s]) / N[s]

timestep_max = 20
# 采样1000次,可以自行修改
episodes = sample(MDP, Pi_1, timestep_max, 1000)
gamma = 0.5
V = {"s1": 0, "s2": 0, "s3": 0, "s4": 0, "s5": 0}
N = {"s1": 0, "s2": 0, "s3": 0, "s4": 0, "s5": 0}
MC(episodes, V, N, gamma)
print("使用蒙特卡洛方法计算MDP的状态价值为\n", V)

# 使用蒙特卡洛方法计算MDP的状态价值为
#  {'s1': -1.228923788722258, 's2': -1.6955696284402704, 's3': 0.4823809701532294,
# 's4': 5.967514743019431, 's5': 0}
```

```python
def occupancy(episodes, s, a, timestep_max, gamma):
    ''' 计算状态动作对（s,a）出现的频率,以此来估算策略的占用度量 '''
    rho = 0
    total_times = np.zeros(timestep_max)  # 记录每个时间步t各被经历过几次
    occur_times = np.zeros(timestep_max)  # 记录(s_t,a_t)=(s,a)的次数
    for episode in episodes:
        for i in range(len(episode)):
            (s_opt, a_opt, r, s_next) = episode[i]
            total_times[i] += 1
            if s == s_opt and a == a_opt:
                occur_times[i] += 1
    for i in reversed(range(timestep_max)):
        if total_times[i]:
            rho += gamma**i * occur_times[i] / total_times[i]
    return (1 - gamma) * rho

gamma = 0.5
timestep_max = 1000

episodes_1 = sample(MDP, Pi_1, timestep_max, 1000)
episodes_2 = sample(MDP, Pi_2, timestep_max, 1000)
rho_1 = occupancy(episodes_1, "s4", "概率前往", timestep_max, gamma)
rho_2 = occupancy(episodes_2, "s4", "概率前往", timestep_max, gamma)
print(rho_1, rho_2)

# 0.112567796310472 0.23199480615618912
```

<!-- course-full-migration:hrl-code:lesson3:end -->

<!-- course-full-migration:rl-book:ch1 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 1 Introduction

The idea that we learn by interacting with our environment is probably the first to occur
to us when we think about the nature of learning. When an infant plays, waves its arms,
or looks about, it has no explicit teacher, but it does have a direct sensorimotor connection
to its environment. Exercising this connection produces a wealth of information about
cause and effect, about the consequences of actions, and about what to do in order to
achieve goals. Throughout our lives, such interactions are undoubtedly a major source
of knowledge about our environment and ourselves. Whether we are learning to drive
a car or to hold a conversation, we are acutely aware of how our environment responds
to what we do, and we seek to influence what happens through our behavior. Learning
from interaction is a foundational idea underlying nearly all theories of learning and
intelligence.
In this book we explore a computational approach to learning from interaction. Rather
than directly theorizing about how people or animals learn, we primarily explore idealized
learning situations and evaluate the effectiveness of various learning methods. That
is, we adopt the perspective of an artificial intelligence researcher or engineer. We
explore designs for machines that are effective in solving learning problems of scientific or
economic interest, evaluating the designs through mathematical analysis or computational
experiments. The approach we explore, called reinforcement learning, is much more
focused on goal-directed learning from interaction than are other approaches to machine
learning.
#### 1.1 Reinforcement Learning

Reinforcement learning is learning what to do—how to map situations to actions—so
as to maximize a numerical reward signal. The learner is not told which actions to
take, but instead must discover which actions yield the most reward by trying them. In
the most interesting and challenging cases, actions may affect not only the immediate
reward but also the next situation and, through that, all subsequent rewards. These two
characteristics—trial-and-error search and delayed reward—are the two most important
distinguishing features of reinforcement learning.
2Chapter1:Introduction
Reinforcement learning, like many topics whose names end with “ing,” such as machine
learning and mountaineering, is simultaneously a problem, a class of solution methods
that work well on the problem, and the field that studies this problem and its solution
methods. It is convenient to use a single name for all three things, but at the same time
essential to keep the three conceptually separate. In particular, the distinction between
problems and solution methods is very important in reinforcement learning; failing to
make this distinction is the source of many confusions.
We formalize the problem of reinforcement learning using ideas from dynamical sys-
tems theory, specifically, as the optimal control of incompletely-known Markov decision
processes. The details of this formalization must wait until Chapter 3, but the basic idea
is simply to capture the most important aspects of the real problem facing a learning
agent interacting over time with its environment to achieve a goal. A learning agent
must be able to sense the state of its environment to some extent and must be able to
take actions that affect the state. The agent also must have a goal or goals relating to
the state of the environment. Markov decision processes are intended to include just
these three aspects—sensation, action, and goal—in their simplest possible forms without
trivializing any of them. Any method that is well suited to solving such problems we
consider to be a reinforcement learning method.
Reinforcement learning is different from supervised learning, the kind of learning studied
in most current research in the field of machine learning. Supervised learning is learning
from a training set of labeled examples provided by a knowledgable external supervisor.
Each example is a description of a situation together with a specification—the label—of
the correct action the system should take in that situation, which is often to identify a
category to which the situation belongs. The object of this kind of learning is for the
system to extrapolate, or generalize, its responses so that it acts correctly in situations
not present in the training set. This is an important kind of learning, but alone it is not
adequate for learning from interaction. In interactive problems it is often impractical to
obtain examples of desired behavior that are both correct and representative of all the
situations in which the agent has to act. In uncharted territory—where one would expect
learning to be most beneficial—an agent must be able to learn from its own experience.
Reinforcement learning is also different from what machine learning researchers call
unsupervised learning, which is typically about finding structure hidden in collections of
unlabeled data. The terms supervised learning and unsupervised learning would seem
to exhaustively classify machine learning paradigms, but they do not. Although one
might be tempted to think of reinforcement learning as a kind of unsupervised learning
because it does not rely on examples of correct behavior, reinforcement learning is trying
to maximize a reward signal instead of trying to find hidden structure. Uncovering
structure in an agent’s experience can certainly be useful in reinforcement learning, but by
itself does not address the reinforcement learning problem of maximizing a reward signal.
We therefore consider reinforcement learning to be a third machine learning paradigm,
alongside supervised learning and unsupervised learning and perhaps other paradigms.
One of the challenges that arise in reinforcement learning, and not in other kinds
of learning, is the trade-off between exploration and exploitation. To obtain a lot of
reward, a reinforcement learning agent must prefer actions that it has tried in the past
and found to be effective in producing reward. But to discover such actions, it has to
try actions that it has not selected before. The agent has to exploit what it has already
experienced in order to obtain reward, but it also has to explore in order to make better
action selections in the future. The dilemma is that neither exploration nor exploitation
can be pursued exclusively without failing at the task. The agent must try a variety of
actions and progressively favor those that appear to be best. On a stochastic task, each
action must be tried many times to gain a reliable estimate of its expected reward. The
exploration–exploitation dilemma has been intensively studied by mathematicians for
many decades, yet remains unresolved. For now, we simply note that the entire issue of
balancing exploration and exploitation does not even arise in supervised and unsupervised
learning, at least in the purest forms of these paradigms.
Another key feature of reinforcement learning is that it explicitly considers the whole
problem of a goal-directed agent interacting with an uncertain environment. This is in
contrast to many approaches that consider subproblems without addressing how they
might fit into a larger picture. For example, we have mentioned that many machine
learning researchers have studied supervised learning without specifying how such an
ability would ultimately be useful. Other researchers have developed theories of planning
with general goals, but without considering planning’s role in real-time decision making,
or the question of where the predictive models necessary for planning would come from.
Although these approaches have yielded many useful results, their focus on isolated
subproblems is a significant limitation.
Reinforcement learning takes the opposite tack, starting with a complete, interactive,
goal-seeking agent. All reinforcement learning agents have explicit goals, can sense
aspects of their environments, and can choose actions to influence their environments.
Moreover, it is usually assumed from the beginning that the agent has to operate despite
significant uncertainty about the environment it faces. When reinforcement learning
involves planning, it has to address the interplay between planning and real-time action
selection, as well as the question of how environment models are acquired and improved.
When reinforcement learning involves supervised learning, it does so for specific reasons
that determine which capabilities are critical and which are not. For learning research to
make progress, important subproblems have to be isolated and studied, but they should
be subproblems that play clear roles in complete, interactive, goal-seeking agents, even if
all the details of the complete agent cannot yet be filled in.
By a complete, interactive, goal-seeking agent we do not always mean something like
a complete organism or robot. These are clearly examples, but a complete, interactive,
goal-seeking agent can also be a component of a larger behaving system. In this case, the
agent directly interacts with the rest of the larger system and indirectly interacts with
the larger system’s environment. A simple example is an agent that monitors the charge
level of robot’s battery and sends commands to the robot’s control architecture. This
agent’s environment is the rest of the robot together with the robot’s environment. It is
4Chapter1:Introduction
important to look beyond the most obvious examples of agents and their environments
to appreciate the generality of the reinforcement learning framework.
One of the most exciting aspects of modern reinforcement learning is its substantive
and fruitful interactions with other engineering and scientific disciplines. Reinforcement
learning is part of a decades-long trend within artificial intelligence and machine learning
toward greater integration with statistics, optimization, and other mathematical subjects.
For example, the ability of some reinforcement learning methods to learn with parameter-
ized approximators addresses the classical “curse of dimensionality” in operations research
and control theory. More distinctively, reinforcement learning has also interacted strongly
with psychology and neuroscience, with substantial benefits going both ways. Of all the
forms of machine learning, reinforcement learning is the closest to the kind of learning
that humans and other animals do, and many of the core algorithms of reinforcement
learning were originally inspired by biological learning systems. Reinforcement learning
has also given back, both through a psychological model of animal learning that better
matches some of the empirical data, and through an influential model of parts of the
brain’s reward system. The body of this book develops the ideas of reinforcement learning
that pertain to engineering and artificial intelligence, with connections to psychology and
neuroscience summarized in Chapters 14 and 15.
Finally, reinforcement learning is also part of a larger trend in artificial intelligence
back toward simple general principles. Since the late 1960s, many artificial intelligence re-
searchers presumed that there are no general principles to be discovered, that intelligence is
instead due to the possession of a vast number of special purpose tricks, procedures, and
heuristics. It was sometimes said that if we could just get enough relevant facts into a
machine, say one million, or one billion, then it would become intelligent. Methods based
on general principles, such as search or learning, were characterized as “weak methods,”
whereas those based on specific knowledge were called “strong methods.” This view is
uncommon today. From our point of view, it was premature: too little effort had been
put into the search for general principles to conclude that there were none. Modern
artificial intelligence now includes much research looking for general principles of learning,
search, and decision making. It is not clear how far back the pendulum will swing, but
reinforcement learning research is certainly part of the swing back toward simpler and
fewer general principles of artificial intelligence.
#### 1.2 Examples

A good way to understand reinforcement learning is to consider some of the examples
and possible applications that have guided its development.
• A master chess player makes a move. The choice is informed both by planning—
anticipating possible replies and counterreplies—and by immediate, intuitive judg-
ments of the desirability of particular positions and moves.
• An adaptive controller adjusts parameters of a petroleum refinery’s operation in
real time. The controller optimizes the yield/cost/quality trade-off on the basis
of specified marginal costs without sticking strictly to the set points originally
suggested by engineers.
• A gazelle calf struggles to its feet minutes after being born. Half an hour later it is
running at 20 miles per hour.
• A mobile robot decides whether it should enter a new room in search of more trash
to collect or start trying to find its way back to its battery recharging station. It
makes its decision based on the current charge level of its battery and how quickly
and easily it has been able to find the recharger in the past.
• Phil prepares his breakfast. Closely examined, even this apparently mundane
activity reveals a complex web of conditional behavior and interlocking goal–subgoal
relationships: walking to the cupboard, opening it, selecting a cereal box, then
reaching for, grasping, and retrieving the box. Other complex, tuned, interactive
sequences of behavior are required to obtain a bowl, spoon, and milk carton. Each
step involves a series of eye movements to obtain information and to guide reaching
and locomotion. Rapid judgments are continually made about how to carry the
objects or whether it is better to ferry some of them to the dining table before
obtaining others. Each step is guided by goals, such as grasping a spoon or getting
to the refrigerator, and is in service of other goals, such as having the spoon to eat
with once the cereal is prepared and ultimately obtaining nourishment. Whether
he is aware of it or not, Phil is accessing information about the state of his body
that determines his nutritional needs, level of hunger, and food preferences.
These examples share features that are so basic that they are easy to overlook. All
involve interaction between an active decision-making agent and its environment, within
which the agent seeks to achieve a goal despite uncertainty about its environment. The
agent’s actions are permitted to affect the future state of the environment (e.g., the
next chess position, the level of reservoirs of the refinery, the robot’s next location and
the future charge level of its battery), thereby affecting the actions and opportunities
available to the agent at later times. Correct choice requires taking into account indirect,
delayed consequences of actions, and thus may require foresight or planning.
At the same time, in all of these examples the effects of actions cannot be fully predicted;
thus the agent must monitor its environment frequently and react appropriately. For
example, Phil must watch the milk he pours into his cereal bowl to keep it from overflowing.
All these examples involve goals that are explicit in the sense that the agent can judge
progress toward its goal based on what it can sense directly. The chess player knows
whether or not he wins, the refinery controller knows how much petroleum is being
produced, the gazelle calf knows when it falls, the mobile robot knows when its batteries
run down, and Phil knows whether or not he is enjoying his breakfast.
In all of these examples the agent can use its experience to improve its performance
over time. The chess player refines the intuition he uses to evaluate positions, thereby
improving his play; the gazelle calf improves the eγciency with which it can run; Phil
learns to streamline making his breakfast. The knowledge the agent brings to the task at
the start—either from previous experience with related tasks or built into it by design or
6Chapter1:Introduction
evolution—influences what is useful or easy to learn, but interaction with the environment
is essential for adjusting behavior to exploit specific features of the task.
#### 1.3 Elements of Reinforcement Learning

Beyond the agent and the environment, one can identify four main subelements of a
reinforcement learning system: a policy,areward signal ,avalue function, and, optionally,
a model of the environment.
A policy defines the learning agent’s way of behaving at a given time. Roughly speaking,
a policy is a mapping from perceived states of the environment to actions to be taken
when in those states. It corresponds to what in psychology would be called a set of
stimulus–response rules or associations. In some cases the policy may be a simple function
or lookup table, whereas in others it may involve extensive computation such as a search
process. The policy is the core of a reinforcement learning agent in the sense that it alone
is suγcient to determine behavior. In general, policies may be stochastic, specifying
probabilities for each action.
A reward signal defines the goal of a reinforcement learning problem. On each time
step, the environment sends to the reinforcement learning agent a single number called
the reward. The agent’s sole objective is to maximize the total reward it receives over
the long run. The reward signal thus defines what are the good and bad events for the
agent. In a biological system, we might think of rewards as analogous to the experiences
of pleasure or pain. They are the immediate and defining features of the problem faced
by the agent. The reward signal is the primary basis for altering the policy; if an action
selected by the policy is followed by low reward, then the policy may be changed to
select some other action in that situation in the future. In general, reward signals may
be stochastic functions of the state of the environment and the actions taken.
Whereas the reward signal indicates what is good in an immediate sense, a value
function specifies what is good in the long run. Roughly speaking, the value of a state is
the total amount of reward an agent can expect to accumulate over the future, starting
from that state. Whereas rewards determine the immediate, intrinsic desirability of
environmental states, values indicate the long-term desirability of states after taking into
account the states that are likely to follow and the rewards available in those states. For
example, a state might always yield a low immediate reward but still have a high value
because it is regularly followed by other states that yield high rewards. Or the reverse
could be true. To make a human analogy, rewards are somewhat like pleasure (if high)
and pain (if low), whereas values correspond to a more refined and farsighted judgment
of how pleased or displeased we are that our environment is in a particular state.
Rewards are in a sense primary, whereas values, as predictions of rewards, are secondary.
Without rewards there could be no values, and the only purpose of estimating values is to
achieve more reward. Nevertheless, it is values with which we are most concerned when
making and evaluating decisions. Action choices are made based on value judgments. We
seek actions that bring about states of highest value, not highest reward, because these
actions obtain the greatest amount of reward for us over the long run. Unfortunately, it
is much harder to determine values than it is to determine rewards. Rewards are basically
given directly by the environment, but values must be estimated and re-estimated from
the sequences of observations an agent makes over its entire lifetime. In fact, the most
important component of almost all reinforcement learning algorithms we consider is a
method for eγciently estimating values. The central role of value estimation is arguably
the most important thing that has been learned about reinforcement learning over the
last six decades.
The fourth and final element of some reinforcement learning systems is a model of
the environment. This is something that mimics the behavior of the environment, or
more generally, that allows inferences to be made about how the environment will behave.
For example, given a state and action, the model might predict the resultant next state
and next reward. Models are used for planning, by which we mean any way of deciding
on a course of action by considering possible future situations before they are actually
experienced. Methods for solving reinforcement learning problems that use models and
planning are called model-based methods, as opposed to simpler model-free methods that
are explicitly trial-and-error learners—viewed as almost the opposite of planning. In
Chapter 8 we explore reinforcement learning systems that simultaneously learn by trial
and error, learn a model of the environment, and use the model for planning. Modern
reinforcement learning spans the spectrum from low-level, trial-and-error learning to
high-level, deliberative planning.
#### 1.4 Limitations and Scope

Reinforcement learning relies heavily on the concept of state—as input to the policy and
value function, and as both input to and output from the model. Informally, we can
think of the state as a signal conveying to the agent some sense of “how the environment
is” at a particular time. The formal definition of state as we use it here is given by
the framework of Markov decision processes presented in Chapter 3. More generally,
however, we encourage the reader to follow the informal meaning and think of the state
as whatever information is available to the agent about its environment. In effect, we
assume that the state signal is produced by some preprocessing system that is nominally
part of the agent’s environment. We do not address the issues of constructing, changing,
or learning the state signal in this book (other than briefly in Section 17.3). We take this
approach not because we consider state representation to be unimportant, but in order
to focus fully on the decision-making issues. In other words, our concern in this book is
not with designing the state signal, but with deciding what action to take as a function
of whatever state signal is available.
Most of the reinforcement learning methods we consider in this book are structured
around estimating value functions, but it is not strictly necessary to do this to solve
reinforcement learning problems. For example, solution methods such as genetic algo-
rithms, genetic programming, simulated annealing, and other optimization methods never
estimate value functions. These methods apply multiple static policies each interacting
over an extended period of time with a separate instance of the environment. The policies
that obtain the most reward, and random variations of them, are carried over to the
next generation of policies, and the process repeats. We call these evolutionary methods
because their operation is analogous to the way biological evolution produces organisms
8Chapter1:Introduction
with skilled behavior even if they do not learn during their individual lifetimes. If the
space of policies is suγciently small, or can be structured so that good policies are
common or easy to find—or if a lot of time is available for the search—then evolutionary
methods can be effective. In addition, evolutionary methods have advantages on problems
in which the learning agent cannot sense the complete state of its environment.
Our focus is on reinforcement learning methods that learn while interacting with the
environment, which evolutionary methods do not do. Methods able to take advantage
of the details of individual behavioral interactions can be much more eγcient than
evolutionary methods in many cases. Evolutionary methods ignore much of the useful
structure of the reinforcement learning problem: they do not use the fact that the policy
they are searching for is a function from states to actions; they do not notice which states
an individual passes through during its lifetime, or which actions it selects. In some cases
such information can be misleading (e.g., when states are misperceived), but more often it
should enable more eγcient search. Although evolution and learning share many features
and naturally work together, we do not consider evolutionary methods by themselves to
be especially well suited to reinforcement learning problems and, accordingly, we do not
cover them in this book.
#### 1.5 An Extended Example: Tic-Tac-Toe

To illustrate the general idea of reinforcement learning and contrast it with other ap-
proaches, we next consider a single example in more detail.
X
X
X
OO
XO
Consider the familiar child’s game of tic-tac-toe. Two players
take turns playing on a three-by-three board. One player plays
Xs and the other Os until one player wins by placing three marks
in a row, horizontally, vertically, or diagonally, as the X player
has in the game shown to the right. If the board fills up with
neither player getting three in a row, then the game is a draw.
Because a skilled player can play so as never to lose, let us assume
that we are playing against an imperfect player, one whose play
is sometimes incorrect and allows us to win. For the moment, in
fact, let us consider draws and losses to be equally bad for us. How might we construct a
player that will find the imperfections in its opponent’s play and learn to maximize its
chances of winning?
Although this is a simple problem, it cannot readily be solved in a satisfactory way
through classical techniques. For example, the classical “minimax” solution from game
theory is not correct here because it assumes a particular way of playing by the opponent.
For example, a minimax player would never reach a game state from which it could
lose, even if in fact it always won from that state because of incorrect play by the
opponent. Classical optimization methods for sequential decision problems, such as
dynamic programming, can compute an optimal solution for any opponent, but require
as input a complete specification of that opponent, including the probabilities with which
the opponent makes each move in each board state. Let us assume that this information
is not available a priori for this problem, as it is not for the vast majority of problems of
practical interest. On the other hand, such information can be estimated from experience,
in this case by playing many games against the opponent. About the best one can do
on this problem is first to learn a model of the opponent’s behavior, up to some level of
confidence, and then apply dynamic programming to compute an optimal solution given
the approximate opponent model. In the end, this is not that different from some of the
reinforcement learning methods we examine later in this book.
An evolutionary method applied to this problem would directly search the space
of possible policies for one with a high probability of winning against the opponent.
Here, a policy is a rule that tells the player what move to make for every state of the
game—every possible configuration of Xs and Os on the three-by-three board. For each
policy considered, an estimate of its winning probability would be obtained by playing
some number of games against the opponent. This evaluation would then direct which
policy or policies were considered next. A typical evolutionary method would hill-climb
in policy space, successively generating and evaluating policies in an attempt to obtain
incremental improvements. Or, perhaps, a genetic-style algorithm could be used that
would maintain and evaluate a population of policies. Literally hundreds of different
optimization methods could be applied.
Here is how the tic-tac-toe problem would be approached with a method making use
of a value function. First we would set up a table of numbers, one for each possible state
of the game. Each number will be the latest estimate of the probability of our winning
from that state. We treat this estimate as the state’s value, and the whole table is the
learned value function. State A has higher value than state B, or is considered “better”
than state B, if the current estimate of the probability of our winning from A is higher
than it is from B. Assuming we always play Xs, then for all states with three Xs in a row
the probability of winning is 1, because we have already won. Similarly, for all states
with three Os in a row, or that are filled up, the correct probability is 0, as we cannot
win from them. We set the initial values of all the other states to 0.5, representing a
guess that we have a 50% chance of winning.
We then play many games against the opponent. To select our moves we examine the
states that would result from each of our possible moves (one for each blank space on the
board) and look up their current values in the table. Most of the time we move greedily,
selecting the move that leads to the state with greatest value, that is, with the highest
estimated probability of winning. Occasionally, however, we select randomly from among
the other moves instead. These are called exploratory moves because they cause us to
experience states that we might otherwise never see. A sequence of moves made and
considered during a game can be diagrammed as in Figure 1.1.
While we are playing, we change the values of the states in which we find ourselves
during the game. We attempt to make them more accurate estimates of the probabilities
of winning. To do this, we “back up” the value of the state after each greedy move to
the state before the move, as suggested by the arrows in Figure 1.1. More precisely, the
current value of the earlier state is updated to be closer to the value of the later state.
This can be done by moving the earlier state’s value a fraction of the way toward the
value of the later state. If we let St denote the state before the greedy move, and St+1
the state after that move, then the update to the estimated value of St, denoted V (St),
..
•
our move{
opponent's move{
our move{
starting position
•
•
•
a
b
c*
d
ee*
opponent's move{
c
•f
•g*g
opponent's move{
our move{
.
•
a
g*
c
starting position
b
c*
d
e* e
f
g
...
Figure 1.1: A sequence of tic-tac-toe moves. The solid black lines represent the moves taken
during a game; the dashed lines represent moves that we (our reinforcement learning player)
considered but did not make. The * indicates the move currently estimated to be the best. Our
second move was an exploratory move, meaning that it was taken even though another sibling
move, the one leading to e∗, was ranked higher. Exploratory moves do not result in any learning,
but each of our other moves does, causing updates as suggested by the red arrows in which
estimated values are moved up the tree from later nodes to earlier nodes as detailed in the text.
can be written as
V (St)  V (St)+ff
h
V (St+1) γV (St)
i
,
where ff is a small positive fraction called the step-size parameter,whichinfluences
the rate of learning. This update rule is an example of a temporal-difference learning
method, so called because its changes are based on a difference, V (St+1) γV (St), between
estimates at two successive times.
The method described above performs quite well on this task. For example, if the
step-size parameter is reduced properly over time, then this method converges, for any
fixed opponent, to the true probabilities of winning from each state given optimal play
by our player. Furthermore, the moves then taken (except on exploratory moves) are in
fact the optimal moves against this (imperfect) opponent. In other words, the method
converges to an optimal policy for playing the game against this opponent. If the step-size
parameter is not reduced all the way to zero over time, then this player also plays well
against opponents that slowly change their way of playing.
This example illustrates the differences between evolutionary methods and methods
that learn value functions. To evaluate a policy, an evolutionary method holds the policy
fixed and plays many games against the opponent or simulates many games using a model
of the opponent. The frequency of wins gives an unbiased estimate of the probability
of winning with that policy, and can be used to direct the next policy selection. But
each policy change is made only after many games, and only the final outcome of each
game is used: what happens during the games is ignored. For example, if the player wins,
then all of its behavior in the game is given credit, independently of how specific moves
might have been critical to the win. Credit is even given to moves that never occurred!
Value function methods, in contrast, allow individual states to be evaluated. In the end,
evolutionary and value function methods both search the space of policies, but learning a
value function takes advantage of information available during the course of play.
This simple example illustrates some of the key features of reinforcement learning
methods. First, there is the emphasis on learning while interacting with an environment,
in this case with an opponent player. Second, there is a clear goal, and correct behavior
requires planning or foresight that takes into account delayed effects of one’s choices. For
example, the simple reinforcement learning player would learn to set up multi-move traps
for a shortsighted opponent. It is a striking feature of the reinforcement learning solution
that it can achieve the effects of planning and lookahead without using a model of the
opponent and without conducting an explicit search over possible sequences of future
states and actions.
While this example illustrates some of the key features of reinforcement learning, it is
so simple that it might give the impression that reinforcement learning is more limited
than it really is. Although tic-tac-toe is a two-person game, reinforcement learning
also applies in the case in which there is no external adversary, that is, in the case of
a “game against nature.” Reinforcement learning also is not restricted to problems in
which behavior breaks down into separate episodes, like the separate games of tic-tac-toe,
with reward only at the end of each episode. It is just as applicable when behavior
continues indefinitely and when rewards of various magnitudes can be received at any
time. Reinforcement learning is also applicable to problems that do not even break down
into discrete time steps like the plays of tic-tac-toe. The general principles apply to
continuous-time problems as well, although the theory gets more complicated and we
omit it from this introductory treatment.
Tic-tac-toe has a relatively small, finite state set, whereas reinforcement learning can
be used when the state set is very large, or even infinite. For example, Gerry Tesauro
(1992, 1995) combined the algorithm described above with an artificial neural network to
learn to play backgammon, which has approximately 1020 states. With this many states
it is impossible ever to experience more than a small fraction of them. Tesauro’s program
learned to play far better than any previous program and eventually better than the
world’s best human players (see Section 16.1). The artificial neural network provides the
program with the ability to generalize from its experience, so that in new states it selects
moves based on information saved from similar states faced in the past, as determined
by the network. How well a reinforcement learning system can work in problems with
such large state sets is intimately tied to how appropriately it can generalize from past
experience. It is in this role that we have the greatest need for supervised learning
methods within reinforcement learning. Artificial neural networks and deep learning
(Section 9.7) are not the only, or necessarily the best, way to do this.
In this tic-tac-toe example, learning started with no prior knowledge beyond the
rules of the game, but reinforcement learning by no means entails a tabula rasa view of
learning and intelligence. On the contrary, prior information can be incorporated into
reinforcement learning in a variety of ways that can be critical for eγcient learning (e.g.,
see Sections 9.5, 17.4, and 13.1). We also have access to the true state in the tic-tac-toe
example, whereas reinforcement learning can also be applied when part of the state is
hidden, or when different states appear to the learner to be the same.
Finally, the tic-tac-toe player was able to look ahead and know the states that would
result from each of its possible moves. To do this, it had to have a model of the game
that allowed it to foresee how its environment would change in response to moves that it
might never make. Many problems are like this, but in others even a short-term model
of the effects of actions is lacking. Reinforcement learning can be applied in either case.
A model is not required, but models can easily be used if they are available or can be
learned (Chapter 8).
On the other hand, there are reinforcement learning methods that do not need any
kind of environment model at all. Model-free systems cannot even think about how
their environments will change in response to a single action. The tic-tac-toe player is
model-free in this sense with respect to its opponent: it has no model of its opponent
of any kind. Because models have to be reasonably accurate to be useful, model-free
methods can have advantages over more complex methods when the real bottleneck in
solving a problem is the diγculty of constructing a suγciently accurate environment
model. Model-free methods are also important building blocks for model-based methods.
In this book we devote several chapters to model-free methods before we discuss how
they can be used as components of more complex model-based methods.
Reinforcement learning can be used at both high and low levels in a system. Although
the tic-tac-toe player learned only about the basic moves of the game, nothing prevents
reinforcement learning from working at higher levels where each of the “actions” may
itself be the application of a possibly elaborate problem-solving method. In hierarchical
learning systems, reinforcement learning can work simultaneously on several levels.
Exercise 1.1: Self-Play Suppose, instead of playing against a random opponent, the
reinforcement learning algorithm described above played against itself, with both sides
learning. What do you think would happen in this case? Would it learn a different policy
for selecting moves? ∗
Exercise 1.2: Symmetries Many tic-tac-toe positions appear different but are really
the same because of symmetries. How might we amend the learning process described
above to take advantage of this? In what ways would this change improve the learning
process? Now think again. Suppose the opponent did not take advantage of symmetries.
In that case, should we? Is it true, then, that symmetrically equivalent positions should
necessarily have the same value? ∗
Exercise 1.3: Greedy Play Suppose the reinforcement learning player was greedy, that is,
it always played the move that brought it to the position that it rated the best. Might it
learn to play better, or worse, than a nongreedy player? What problems might occur? ∗
Exercise 1.4: Learning from Exploration Suppose learning updates occurred after all
moves, including exploratory moves. If the step-size parameter is appropriately reduced
over time (but not the tendency to explore), then the state values would converge to
a different set of probabilities. What (conceptually) are the two sets of probabilities
computed when we do, and when we do not, learn from exploratory moves? Assuming
that we do continue to make exploratory moves, which set of probabilities might be better
to learn? Which would result in more wins? ∗
Exercise 1.5: Other Improvements Can you think of other ways to improve the reinforce-
ment learning player? Can you think of any better way to solve the tic-tac-toe problem
as posed? ∗
#### 1.6 Summary

Reinforcement learning is a computational approach to understanding and automating
goal-directed learning and decision making. It is distinguished from other computational
approaches by its emphasis on learning by an agent from direct interaction with its
environment, without requiring exemplary supervision or complete models of the envi-
ronment. In our opinion, reinforcement learning is the first field to seriously address the
computational issues that arise when learning from interaction with an environment in
order to achieve long-term goals.
Reinforcement learning uses the formal framework of Markov decision processes to
define the interaction between a learning agent and its environment in terms of states,
actions, and rewards. This framework is intended to be a simple way of representing
essential features of the artificial intelligence problem. These features include a sense of
cause and effect, a sense of uncertainty and nondeterminism, and the existence of explicit
goals.
The concepts of value and value function are key to most of the reinforcement learning
methods that we consider in this book. We take the position that value functions
are important for eγcient search in the space of policies. The use of value functions
distinguishes reinforcement learning methods from evolutionary methods that search
directly in policy space guided by evaluations of entire policies.
#### 1.7 Early History of Reinforcement Learning

The early history of reinforcement learning has two main threads, both long and rich, that
were pursued independently before intertwining in modern reinforcement learning. One
thread concerns learning by trial and error, and originated in the psychology of animal
learning. This thread runs through some of the earliest work in artificial intelligence
and led to the revival of reinforcement learning in the early 1980s. The second thread
concerns the problem of optimal control and its solution using value functions and
dynamic programming. For the most part, this thread did not involve learning. The
two threads were mostly independent, but became interrelated to some extent around a
third, less distinct thread concerning temporal-difference methods such as that used in
the tic-tac-toe example in this chapter. All three threads came together in the late 1980s
to produce the modern field of reinforcement learning as we present it in this book.
The thread focusing on trial-and-error learning is the one with which we are most
familiar and about which we have the most to say in this brief history. Before doing that,
however, we briefly discuss the optimal control thread.
The term “optimal control” came into use in the late 1950s to describe the problem of
designing a controller to minimize or maximize a measure of a dynamical system’s behavior
over time. One of the approaches to this problem was developed in the mid-1950s by
Richard Bellman and others through extending a nineteenth century theory of Hamilton
and Jacobi. This approach uses the concepts of a dynamical system’s state and of a
value function, or “optimal return function,” to define a functional equation, now often
called the Bellman equation. The class of methods for solving optimal control problems
by solving this equation came to be known as dynamic programming (Bellman, 1957a).
Bellman (1957b) also introduced the discrete stochastic version of the optimal control
problem known as Markov decision processes (MDPs). Ronald Howard (1960) devised
the policy iteration method for MDPs. All of these are essential elements underlying the
theory and algorithms of modern reinforcement learning.
Dynamic programming is widely considered the only feasible way of solving general
stochastic optimal control problems. It suffers from what Bellman called “the curse of
dimensionality,” meaning that its computational requirements grow exponentially with
the number of state variables, but it is still far more eγcient and more widely applicable
than any other general method. Dynamic programming has been extensively developed
since the late 1950s, including extensions to partially observable MDPs (surveyed by
Lovejoy, 1991), many applications (surveyed by White, 1985, 1988, 1993), approximation
methods (surveyed by Rust, 1996), and asynchronous methods (Bertsekas, 1982, 1983).
Many excellent modern treatments of dynamic programming are available (e.g., Bertsekas,
2005, 2012; Puterman, 1994; Ross, 1983; Whittle, 1982, 1983). Bryson (1996) provides
an authoritative history of optimal control.
Connections between optimal control and dynamic programming, on the one hand,
and learning, on the other, were slow to be recognized. We cannot be sure about what
accounted for this separation, but its main cause was likely the separation between
the disciplines involved and their different goals. Also contributing may have been the
prevalent view of dynamic programming as an off-line computation depending essentially
on accurate system models and analytic solutions to the Bellman equation. Further,
the simplest form of dynamic programming is a computation that proceeds backwards
in time, making it diγcult to see how it could be involved in a learning process that
must proceed in a forward direction. Some of the earliest work in dynamic programming,
such as that by Bellman and Dreyfus (1959), might now be classified as following
a learning approach. Witten’s (1977) work (discussed below) certainly qualifies as a
combination of learning and dynamic-programming ideas. Werbos (1987) argued explicitly
for greater interrelation of dynamic programming and learning methods and for dynamic
programming’s relevance to understanding neural and cognitive mechanisms. For us the
full integration of dynamic programming methods with online learning did not occur
until the work of Chris Watkins in 1989, whose treatment of reinforcement learning using
the MDP formalism has been widely adopted. Since then these relationships have been
extensively developed by many researchers, most particularly by Dimitri Bertsekas and
John Tsitsiklis (1996), who coined the term “neurodynamic programming” to refer to
the combination of dynamic programming and artificial neural networks. Another term
currently in use is “approximate dynamic programming.” These various approaches
emphasize different aspects of the subject, but they all share with reinforcement learning
an interest in circumventing the classical shortcomings of dynamic programming.
We consider all of the work in optimal control also to be, in a sense, work in reinforce-
ment learning. We define a reinforcement learning method as any effective way of solving
reinforcement learning problems, and it is now clear that these problems are closely
related to optimal control problems, particularly stochastic optimal control problems
such as those formulated as MDPs. Accordingly, we must consider the solution methods
of optimal control, such as dynamic programming, also to be reinforcement learning
methods. Because almost all of the conventional methods require complete knowledge
of the system to be controlled, it feels a little unnatural to say that they are part of
reinforcement learning. On the other hand, many dynamic programming algorithms are
incremental and iterative. Like learning methods, they gradually reach the correct answer
through successive approximations. As we show in the rest of this book, these similarities
are far more than superficial. The theories and solution methods for the cases of complete
and incomplete knowledge are so closely related that we feel they must be considered
together as part of the same subject matter.
Let us return now to the other major thread leading to the modern field of reinforcement
learning, the thread centered on the idea of trial-and-error learning. We only touch on
the major points of contact here, taking up this topic in more detail in Section 14.3.
According to American psychologist R. S. Woodworth (1938) the idea of trial-and-error
learning goes as far back as the 1850s to Alexander Bain’s discussion of learning by
“groping and experiment” and more explicitly to the British ethologist and psychologist
Conway Lloyd Morgan’s 1894 use of the term to describe his observations of animal
behavior. Perhaps the first to succinctly express the essence of trial-and-error learning as
a principle of learning was Edward Thorndike:
Of several responses made to the same situation, those which are accompanied
or closely followed by satisfaction to the animal will, other things being
equal, be more firmly connected with the situation, so that, when it recurs,
they will be more likely to recur; those which are accompanied or closely
followed by discomfort to the animal will, other things being equal, have their
connections with that situation weakened, so that, when it recurs, they will
be less likely to occur. The greater the satisfaction or discomfort, the greater
the strengthening or weakening of the bond. (Thorndike, 1911, p. 244)
Thorndike called this the “Law of Effect” because it describes the effect of reinforcing
events on the tendency to select actions. Thorndike later modified the law to better
account for subsequent data on animal learning (such as differences between the effects
of reward and punishment), and the law in its various forms has generated considerable
controversy among learning theorists (e.g., see Gallistel, 2005; Herrnstein, 1970; Kimble,
1961, 1967; Mazur, 1994). Despite this, the Law of Effect—in one form or another—is
widely regarded as a basic principle underlying much behavior (e.g., Hilgard and Bower,
1975; Dennett, 1978; Campbell, 1960; Cziko, 1995). It is the basis of the influential
learning theories of Clark Hull (1943, 1952) and the influential experimental methods of
B. F. Skinner (1938).
The term “reinforcement” in the context of animal learning came into use well after
Thorndike’s expression of the Law of Effect, first appearing in this context (to the best of
our knowledge) in the 1927 English translation of Pavlov’s monograph on conditioned
reflexes. Pavlov described reinforcement as the strengthening of a pattern of behavior due
to an animal receiving a stimulus—a reinforcer—in an appropriate temporal relationship
with another stimulus or with a response. Some psychologists extended the idea of
reinforcement to include weakening as well as strengthening of behavior, and extended
the idea of a reinforcer to include possibly the omission or termination of stimulus. To be
considered a reinforcer, the strengthening or weakening must persist after the reinforcer
is withdrawn; a stimulus that merely attracts an animal’s attention or that energizes its
behavior without producing lasting changes would not be considered a reinforcer.
The idea of implementing trial-and-error learning in a computer appeared among the
earliest thoughts about the possibility of artificial intelligence. In a 1948 report, Alan
Turing described a design for a “pleasure-pain system” that worked along the lines of the
Law of Effect:
When a configuration is reached for which the action is undetermined, a
random choice for the missing data is made and the appropriate entry is made
in the description, tentatively, and is applied. When a pain stimulus occurs
all tentative entries are cancelled, and when a pleasure stimulus occurs they
are all made permanent. (Turing, 1948)
Many ingenious electro-mechanical machines were constructed that demonstrated trial-
and-error learning. The earliest may have been a machine built by Thomas Ross (1933)
that was able to find its way through a simple maze and remember the path through
the settings of switches. In 1951 W. Grey Walter built a version of his “mechanical
tortoise” (Walter, 1950) capable of a simple form of learning. In 1952 Claude Shannon
demonstrated a maze-running mouse named Theseus that used trial and error to find
its way through a maze, with the maze itself remembering the successful directions
via magnets and relays under its floor (see also Shannon, 1951). J. A. Deutsch (1954)
described a maze-solving machine based on his behavior theory (Deutsch, 1953) that
has some properties in common with model-based reinforcement learning (Chapter 8).
In his PhD dissertation, Marvin Minsky (1954) discussed computational models of
reinforcement learning and described his construction of an analog machine composed of
components he called SNARCs (Stochastic Neural-Analog Reinforcement Calculators)
meant to resemble modifiable synaptic connections in the brain (Chapter 15). The
web site cyberneticzoo.com contains a wealth of information on these and many other
electro-mechanical learning machines.
Building electro-mechanical learning machines gave way to programming digital com-
puters to perform various types of learning, some of which implemented trial-and-error
learning. Farley and Clark (1954) described a digital simulation of a neural-network
learning machine that learned by trial and error. But their interests soon shifted from
trial-and-error learning to generalization and pattern recognition, that is, from reinforce-
ment learning to supervised learning (Clark and Farley, 1955). This began a pattern
of confusion about the relationship between these types of learning. Many researchers
seemed to believe that they were studying reinforcement learning when they were actually
studying supervised learning. For example, artificial neural network pioneers such as
Rosenblatt (1962) and Widrow and Hoff (1960) were clearly motivated by reinforcement
learning—they used the language of rewards and punishments—but the systems they
studied were supervised learning systems suitable for pattern recognition and perceptual
learning. Even today, some researchers and textbooks minimize or blur the distinction
between these types of learning. For example, some textbooks have used the term “trial-
and-error” to describe artificial neural networks that learn from training examples. This
is an understandable confusion because these networks use error information to update
connection weights, but this misses the essential character of trial-and-error learning as
selecting actions on the basis of evaluative feedback that does not rely on knowledge of
what the correct action should be.
Partly as a result of these confusions, research into genuine trial-and-error learning
became rare in the 1960s and 1970s, although there were notable exceptions. In the 1960s
the terms “reinforcement” and “reinforcement learning” were used in the engineering
literature for the first time to describe engineering uses of trial-and-error learning (e.g.,
Waltz and Fu, 1965; Mendel, 1966; Fu, 1970; Mendel and McClaren, 1970). Particularly
influential was Minsky’s paper “Steps Toward Artificial Intelligence” (Minsky, 1961),
which discussed several issues relevant to trial-and-error learning, including prediction,
expectation, and what he called the basic credit-assignment problem for complex rein-
forcement learning systems: How do you distribute credit for success among the many
decisions that may have been involved in producing it? All of the methods we discuss in
this book are, in a sense, directed toward solving this problem. Minsky’s paper is well
worth reading today.
In the next few paragraphs we discuss some of the other exceptions and partial
exceptions to the relative neglect of computational and theoretical study of genuine
trial-and-error learning in the 1960s and 1970s.
One exception was the work of the New Zealand researcher John Andreae, who
developed a system called STeLLA that learned by trial and error in interaction with
its environment. This system included an internal model of the world and, later, an
“internal monologue” to deal with problems of hidden state (Andreae, 1963, 1969; Andreae
and Cashin, 1969). Andreae’s later work (1977) placed more emphasis on learning
from a teacher, but still included learning by trial and error, with the generation of
novel events being one of the system’s goals. A feature of this work was a “leakback
process,” elaborated more fully in Andreae (1998), that implemented a credit-assignment
mechanism similar to the backing-up update operations that we describe. Unfortunately,
his pioneering research was not well known and did not greatly impact subsequent
reinforcement learning research. Recent summaries are available (Andreae, 2017a,b).
More influential was the work of Donald Michie. In 1961 and 1963 he described a
simple trial-and-error learning system for learning how to play tic-tac-toe (or naughts
and crosses) called MENACE (for Matchbox Educable Naughts and Crosses Engine). It
consisted of a matchbox for each possible game position, each matchbox containing a
number of colored beads, a different color for each possible move from that position. By
drawing a bead at random from the matchbox corresponding to the current game position,
one could determine MENACE’s move. When a game was over, beads were added to
or removed from the boxes used during play to reward or punish MENACE’s decisions.
Michie and Chambers (1968) described another tic-tac-toe reinforcement learner called
GLEE (Game Learning Expectimaxing Engine) and a reinforcement learning controller
called BOXES. They applied BOXES to the task of learning to balance a pole hinged to
a movable cart on the basis of a failure signal occurring only when the pole fell or the
cart reached the end of a track. This task was adapted from the earlier work of Widrow
and Smith (1964), who used supervised learning methods, assuming instruction from a
teacher already able to balance the pole. Michie and Chambers’s version of pole-balancing
is one of the best early examples of a reinforcement learning task under conditions of
incomplete knowledge. It influenced much later work in reinforcement learning, beginning
with some of our own studies (Barto, Sutton, and Anderson, 1983; Sutton, 1984). Michie
(1974) consistently emphasized trial and error and learning as essential aspects of artificial
intelligence.
Widrow, Gupta, and Maitra (1973) modified the Least-Mean-Square (LMS) algorithm
of Widrow and Hoff (1960) to produce a reinforcement learning rule that could learn
from success and failure signals instead of from training examples. They called this form
of learning “selective bootstrap adaptation” and described it as “learning with a critic”
instead of “learning with a teacher.” They analyzed this rule and showed how it could
learn to play blackjack. This was an isolated foray into reinforcement learning by Widrow,
whose contributions to supervised learning were much more influential. Our use of the
term “critic” is derived from Widrow, Gupta, and Maitra’s paper. Buchanan, Mitchell,
Smith, and Johnson (1978) independently used the term critic in the context of machine
learning (see also Dietterich and Buchanan, 1984), but for them a critic was an expert
system able to do more than evaluate performance.
Research on learning automata had a more direct influence on the trial-and-error
thread leading to modern reinforcement learning research. These are methods for solving
a nonassociative, purely selectional learning problem known as the k-armed bandit by
analogy to a slot machine, or “one-armed bandit,” except with k levers (see Chapter 2).
Learning automata are simple, low-memory machines for improving the probability
of reward in these problems. Learning automata originated with work in the 1960s
of the Russian mathematician and physicist M. L. Tsetlin and colleagues (published
posthumously in Tsetlin, 1973) and has been extensively developed since then within
engineering (see Narendra and Thathachar, 1974, 1989). These developments included the
study of stochastic learning automata, which are methods for updating action probabilities
on the basis of reward signals. Although not developed in the tradition of stochastic
learning automata, Harth and Tzanakou’s (1974) Alopex algorithm (for Algorithm of
pattern extraction) is a stochastic method for detecting correlations between actions and
reinforcement that influenced some of our early research (Barto, Sutton, and Brouwer,
1981). Stochastic learning automata were foreshadowed by earlier work in psychology,
beginning with William Estes’ (1950) effort toward a statistical theory of learning and
further developed by others (e.g., Bush and Mosteller, 1955; Sternberg, 1963).
The statistical learning theories developed in psychology were adopted by researchers in
economics, leading to a thread of research in that field devoted to reinforcement learning.
This work began in 1973 with the application of Bush and Mosteller’s learning theory to
a collection of classical economic models (Cross, 1973). One goal of this research was to
study artificial agents that act more like real people than do traditional idealized economic
agents (Arthur, 1991). This approach expanded to the study of reinforcement learning
in the context of game theory. Reinforcement learning in economics developed largely
independently of the early work in reinforcement learning in artificial intelligence, though
game theory remains a topic of interest in both fields (beyond the scope of this book).
Camerer (2011) discusses the reinforcement learning tradition in economics, and Now ́e,
Vrancx, and De Hauwere (2012) provide an overview of the subject from the point of view
of multi-agent extensions to the approach that we introduce in this book. Reinforcement
learning in the context of game theory is a much different subject than reinforcement
learning used in programs to play tic-tac-toe, checkers, and other recreational games. See,
for example, Szita (2012) for an overview of this aspect of reinforcement learning and
games.
John Holland (1975) outlined a general theory of adaptive systems based on selectional
principles. His early work concerned trial and error primarily in its nonassociative
form, as in evolutionary methods and the k -armed bandit. In 1976 and more fully in
1986, he introduced classifier systems, true reinforcement learning systems including
association and value functions. A key component of Holland’s classifier systems was
the “bucket-brigade algorithm” for credit assignment, which is closely related to the
temporal difference algorithm used in our tic-tac-toe example and discussed in Chapter 6.
Another key component was a genetic algorithm, an evolutionary method whose role was
to evolve useful representations. Classifier systems have been extensively developed by
many researchers to form a major branch of reinforcement learning research (reviewed by
Urbanowicz and Moore, 2009), but genetic algorithms—which we do not consider to be
reinforcement learning systems by themselves—have received much more attention, as
have other approaches to evolutionary computation (e.g., Fogel, Owens and Walsh, 1966;
Koza, 1992).
The individual most responsible for reviving the trial-and-error thread of reinforcement
learning within artificial intelligence was Harry Klopf (1972, 1975, 1982). Klopf recognized
that essential aspects of adaptive behavior were being lost as learning researchers came
to focus almost exclusively on supervised learning. What was missing, according to
Klopf, were the hedonic aspects of behavior: the drive to achieve some result from the
environment, to control the environment toward desired ends and away from undesired
ends (see Section 15.9). This is the essential idea of trial-and-error learning. Klopf’s
ideas were especially influential on the authors because our assessment of them (Barto
and Sutton, 1981a) led to our appreciation of the distinction between supervised and
reinforcement learning, and to our eventual focus on reinforcement learning. Much of
the early work that we and colleagues accomplished was directed toward showing that
reinforcement learning and supervised learning were indeed different (Barto, Sutton, and
Brouwer, 1981; Barto and Sutton, 1981b; Barto and Anandan, 1985). Other studies
showed how reinforcement learning could address important problems in artificial neural
network learning, in particular, how it could produce learning algorithms for multilayer
networks (Barto, Anderson, and Sutton, 1982; Barto and Anderson, 1985; Barto, 1985,
1986; Barto and Jordan, 1987; see Section 15.10).
We turn now to the third thread to the history of reinforcement learning, that concerning
temporal-difference learning. Temporal-difference learning methods are distinctive in
being driven by the difference between temporally successive estimates of the same
quantity—for example, of the probability of winning in the tic-tac-toe example. This
thread is smaller and less distinct than the other two, but it has played a particularly
important role in the field, in part because temporal-difference methods seem to be new
and unique to reinforcement learning.
The origins of temporal-difference learning are in part in animal learning psychology,
in particular, in the notion of secondary reinforcers. A secondary reinforcer is a stimulus
that has been paired with a primary reinforcer such as food or pain and, as a result, has
come to take on similar reinforcing properties. Minsky (1954) may have been the first to
realize that this psychological principle could be important for artificial learning systems.
Arthur Samuel (1959) was the first to propose and implement a learning method that
included temporal-difference ideas, as part of his celebrated checkers-playing program
(Section 16.2).
Samuel made no reference to Minsky’s work or to possible connections to animal
learning. His inspiration apparently came from Claude Shannon’s (1950) suggestion that
a computer could be programmed to use an evaluation function to play chess, and that it
might be able to improve its play by modifying this function online. (It is possible that
these ideas of Shannon’s also influenced Bellman, but we know of no evidence for this.)
Minsky (1961) extensively discussed Samuel’s work in his “Steps” paper, suggesting the
connection to secondary reinforcement theories, both natural and artificial.
As we have discussed, in the decade following the work of Minsky and Samuel, little
computational work was done on trial-and-error learning, and apparently no computational
work at all was done on temporal-difference learning. In 1972, Klopf brought trial-and-
error learning together with an important component of temporal-difference learning.
Klopf was interested in principles that would scale to learning in large systems, and thus
was intrigued by notions of local reinforcement, whereby subcomponents of an overall
learning system could reinforce one another. He developed the idea of “generalized
reinforcement,” whereby every component (nominally, every neuron) views all of its
inputs in reinforcement terms: excitatory inputs as rewards and inhibitory inputs as
punishments. This is not the same idea as what we now know as temporal-difference
learning, and in retrospect it is farther from it than was Samuel’s work. On the other
hand, Klopf linked the idea with trial-and-error learning and related it to the massive
empirical database of animal learning psychology.
Sutton (1978a,b,c) developed Klopf’s ideas further, particularly the links to animal
learning theories, describing learning rules driven by changes in temporally successive
predictions. He and Barto refined these ideas and developed a psychological model of
classical conditioning based on temporal-difference learning (Sutton and Barto, 1981a;
Barto and Sutton, 1982). There followed several other influential psychological models of
classical conditioning based on temporal-difference learning (e.g., Klopf, 1988; Moore et al.,
1986; Sutton and Barto, 1987, 1990). Some neuroscience models developed at this time
are well interpreted in terms of temporal-difference learning (Hawkins and Kandel, 1984;
Byrne, Gingrich, and Baxter, 1990; Gelperin, Hopfield, and Tank, 1985; Tesauro, 1986;
Friston et al., 1994), although in most cases there was no historical connection.
Our early work on temporal-difference learning was strongly influenced by animal
learning theories and by Klopf’s work. Relationships to Minsky’s “Steps” paper and to
Samuel’s checkers players were recognized only afterward. By 1981, however, we were
fully aware of all the prior work mentioned above as part of the temporal-difference and
trial-and-error threads. At this time we developed a method for using temporal-difference
learning combined with trial-and-error learning, known as the actor–critic architecture,
and applied this method to Michie and Chambers’s pole-balancing problem (Barto,
Sutton, and Anderson, 1983). This method was extensively studied in Sutton’s (1984)
PhD dissertation and extended to use backpropagation neural networks in Anderson’s
(1986) PhD dissertation. Around this time, Holland (1986) incorporated temporal-
difference ideas explicitly into his classifier systems in the form of his bucket-brigade
algorithm. A key step was taken by Sutton (1988) by separating temporal-difference
learning from control, treating it as a general prediction method. That paper also
introduced the TD(γ) algorithm and proved some of its convergence properties.
As we were finalizing our work on the actor–critic architecture in 1981, we discovered
a paper by Ian Witten (1977, 1976a) which appears to be the earliest publication of a
temporal-difference learning rule. He proposed the method that we now call tabular TD(0)
for use as part of an adaptive controller for solving MDPs. This work was first submitted
for journal publication in 1974 and also appeared in Witten’s 1976 PhD dissertation.
Witten’s work was a descendant of Andreae’s early experiments with STeLLA and other
trial-and-error learning systems. Thus, Witten’s 1977 paper spanned both major threads
of reinforcement learning research—trial-and-error learning and optimal control—while
making a distinct early contribution to temporal-difference learning.
The temporal-difference and optimal control threads were fully brought together
in 1989 with Chris Watkins’s development of Q-learning. This work extended and
integrated prior work in all three threads of reinforcement learning research. Paul Werbos
(1987) contributed to this integration by arguing for the convergence of trial-and-error
learning and dynamic programming since 1977. By the time of Watkins’s work there had
been tremendous growth in reinforcement learning research, primarily in the machine
learning subfield of artificial intelligence, but also in artificial neural networks and artificial
intelligence more broadly. In 1992, the remarkable success of Gerry Tesauro’s backgammon
playing program, TD-Gammon, brought additional attention to the field.
In the time since publication of the first edition of this book, a flourishing subfield of
neuroscience developed that focuses on the relationship between reinforcement learning
algorithms and reinforcement learning in the nervous system. Most responsible for this is
an uncanny similarity between the behavior of temporal-difference algorithms and the
activity of dopamine producing neurons in the brain, as pointed out by a number of
researchers (Friston et al., 1994; Barto, 1995a; Houk, Adams, and Barto, 1995; Montague,
Dayan, and Sejnowski, 1996; and Schultz, Dayan, and Montague, 1997). Chapter 15
provides an introduction to this exciting aspect of reinforcement learning. Other important
contributions made in the recent history of reinforcement learning are too numerous to
mention in this brief account; we cite many of these at the end of the individual chapters
in which they arise.
Bibliographical Remarks
For additional general coverage of reinforcement learning, we refer the reader to the
books by Szepesv ́ari (2010), Bertsekas and Tsitsiklis (1996), Kaelbling (1993a), and
Sugiyama, Hachiya, and Morimura (2013). Books that take a control or operations research
perspective include those of Si, Barto, Powell, and Wunsch (2004), Powell (2011), Lewis
and Liu (2012), and Bertsekas (2012). Cao’s (2009) review places reinforcement learning
in the context of other approaches to learning and optimization of stochastic dynamic
systems. Three special issues of the journal Machine Learning focus on reinforcement
learning: Sutton (1992a), Kaelbling (1996), and Singh (2002). Useful surveys are provided
by Barto (1995b); Kaelbling, Littman, and Moore (1996); and Keerthi and Ravindran
(1997). The volume edited by Weiring and van Otterlo (2012) provides an excellent
overview of recent developments.
1.2 The example of Phil’s breakfast in this chapter was inspired by Agre (1988).
1.5 The temporal-difference method used in the tic-tac-toe example is developed in
Chapter 6.
Part I: Tabular Solution Methods
In this part of the book we describe almost all the core ideas of reinforcement learning
algorithms in their simplest forms: that in which the state and action spaces are small
enough for the approximate value functions to be represented as arrays, or tables.In
this case, the methods can often find exact solutions, that is, they can often find exactly
the optimal value function and the optimal policy. This contrasts with the approximate
methods described in the next part of the book, which only find approximate solutions,
but which in return can be applied effectively to much larger problems.
The first chapter of this part of the book describes solution methods for the special
case of the reinforcement learning problem in which there is only a single state, called
bandit problems. The second chapter describes the general problem formulation that we
treat throughout the rest of the book—finite Markov decision processes—and its main
ideas including Bellman equations and value functions.
The next three chapters describe three fundamental classes of methods for solving finite
Markov decision problems: dynamic programming, Monte Carlo methods, and temporal-
difference learning. Each class of methods has its strengths and weaknesses. Dynamic
programming methods are well developed mathematically, but require a complete and
accurate model of the environment. Monte Carlo methods don’t require a model and are
conceptually simple, but are not well suited for step-by-step incremental computation.
Finally, temporal-difference methods require no model and are fully incremental, but are
more complex to analyze. The methods also differ in several ways with respect to their
eγciency and speed of convergence.
The remaining two chapters describe how these three classes of methods can be
combined to obtain the best features of each of them. In one chapter we describe how
the strengths of Monte Carlo methods can be combined with the strengths of temporal-
difference methods via multi-step bootstrapping methods. In the final chapter of this part
of the book we show how temporal-difference learning methods can be combined with
model learning and planning methods (such as dynamic programming) for a complete
and unified solution to the tabular reinforcement learning problem.

<!-- course-full-migration:rl-book:ch3 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 3 Finite Markov Decision Processes

Processes
In this chapter we introduce the formal problem of finite Markov decision processes, or
finite MDPs, which we try to solve in the rest of the book. This problem involves evaluative
feedback, as in bandits, but also an associative aspect—choosing different actions in
different situations. MDPs are a classical formalization of sequential decision making,
where actions influence not just immediate rewards, but also subsequent situations,
or states, and through those future rewards. Thus MDPs involve delayed reward and
the need to trade off immediate and delayed reward. Whereas in bandit problems we
estimated the value q∗(a) of each action a, in MDPs we estimate the value q∗(s, a) of
each action a in each state s, or we estimate the value v∗(s) of each state given optimal
action selections. These state-dependent quantities are essential to accurately assigning
credit for long-term consequences to individual action selections.
MDPs are a mathematically idealized form of the reinforcement learning problem
for which precise theoretical statements can be made. We introduce key elements of
the problem’s mathematical structure, such as returns, value functions, and Bellman
equations. We try to convey the wide range of applications that can be formulated as
finite MDPs. As in all of artificial intelligence, there is a tension between breadth of
applicability and mathematical tractability. In this chapter we introduce this tension
and discuss some of the trade-offs and challenges that it implies. Some ways in which
reinforcement learning can be taken beyond MDPs are treated in Chapter 17.
#### 3.1 The Agent–Environment Interface

MDPs are meant to be a straightforward framing of the problem of learning from
interaction to achieve a goal. The learner and decision maker is called the agent.The
thing it interacts with, comprising everything outside the agent, is called the environment.
These interact continually, the agent selecting actions and the environment responding to
these actions and presenting new situations to the agent.1 The environment also gives
rise to rewards, special numerical values that the agent seeks to maximize over time
through its choice of actions.
Agent
Environment
action
At
reward
Rt
state
St
Rt+1
St+1
Figure 3.1: The agent–environment interaction in a Markov decision process.
More specifically, the agent and environment interact at each of a sequence of discrete
time steps, t =0, 1, 2, 3,....2 At each time step t, the agent receives some representation
of the environment’s state, St 2S, and on that basis selects an action, At 2A(s).3 One
time step later, in part as a consequence of its action, the agent receives a numerical
reward , Rt+1 2R ⊂R, and finds itself in a new state, St+1.4 The MDP and agent
together thereby give rise to a sequence or trajectory that begins like this:
S0,A0,R1,S1,A1,R2,S2,A2,R3,... (3.1)
In a finite MDP, the sets of states, actions, and rewards (S, A, and R) all have a finite
number of elements. In this case, the random variables Rt and St have well defined
discrete probability distributions dependent only on the preceding state and action. That
is, for particular values of these random variables, s0 2S and r 2R, there is a probability
of those values occurring at time t, given particular values of the preceding state and
action:
p(s0,r|s, a) .=Pr{St = s0,Rt = r | Stγ1 = s, Atγ1 = a}, (3.2)
for all s0,s 2S, r 2R, and a 2A(s). The function p defines the dynamics of the MDP.
The dot over the equals sign in the equation reminds us that it is a definition (in this
case of the function p) rather than a fact that follows from previous definitions. The
dynamics function p : S ×R ×S ×A ![0, 1] is an ordinary deterministic function of four
arguments. The ‘|’ in the middle of it comes from the notation for conditional probability,
1We use the terms agent, environment,andaction instead of the engineers’ terms control ler, control led
system (or plant), and control signal because they are meaningful to a wider audience.
2We restrict attention to discrete time to keep things as simple as p ossible, even though many of the
ideas can be extended to the continuous-time case (e.g., see Bertsekas and Tsitsiklis, 1996; Doya, 1996).
3To simplify notation, we sometimes assume the sp ecial case in which the action set is the same in all
states and write it simply as A.
4We use Rt+1 instead of Rt to denote the reward due to At because it emphasizes that the next
reward and next state, Rt+1 and St+1,arejointlydetermined. Unfortunately,bothconventionsare
widely used in the literature.
but here it just reminds us that p specifies a probability distribution for each choice of s
and a, that is, that
X
s0 2S
X
r2R
p(s0,r|s, a)=1, for all s 2S,a 2A(s). (3.3)
In a Markov decision process, the probabilities given by p completely characterize the
environment’s dynamics. That is, the probability of each possible value for St and Rt
depends on the immediately preceding state and action, Stγ1 and Atγ1, and, given them,
not at all on earlier states and actions. This is best viewed as a restriction not on the
decision process, but on the state. The state must include information about all aspects
of the past agent–environment interaction that make a difference for the future. If it
does, then the state is said to have the Markov property. We will assume the Markov
property throughout this book, though starting in Part II we will consider approximation
methods that do not rely on it, and in Chapter 17 we consider how a Markov state can
be eγciently learned and constructed from non-Markov observations.
From the four-argument dynamics function, p, one can compute anything else one might
want to know about the environment, such as the state-transition probabilities (which we
denote, with a slight abuse of notation, as a three-argument function p : S×S×A ![0, 1]),
p(s0 |s, a) .=Pr{St = s0 | Stγ1 = s, Atγ1 = a} = X
r2R
p(s0,r|s, a). (3.4)
We can also compute the expected rewards for state–action pairs as a two-argument
function r : S ×A !R:
r(s, a) .= E[Rt | Stγ1 = s, Atγ1 = a]= X
r2R
r
X
s0 2S
p(s0,r|s, a), (3.5)
and the expected rewards for state–action–next-state triples as a three-argument function
r : S ×A ×S !R,
r(s, a, s0) .= E[Rt | Stγ1 = s, Atγ1 = a, St = s0]= X
r2R
r p(s0,r|s, a) p(s0 |s, a) . (3.6)
In this book, we usually use the four-argument p function (3.2), but each of these other
notations are also occasionally convenient.
The MDP framework is abstract and flexible and can be applied to many different
problems in many different ways. For example, the time steps need not refer to fixed
intervals of real time; they can refer to arbitrary successive stages of decision making
and acting. The actions can be low-level controls, such as the voltages applied to the
motors of a robot arm, or high-level decisions, such as whether or not to have lunch or
to go to graduate school. Similarly, the states can take a wide variety of forms. They
can be completely determined by low-level sensations, such as direct sensor readings, or
they can be more high-level and abstract, such as symbolic descriptions of objects in a
room. Some of what makes up a state could be based on memory of past sensations or
even be entirely mental or subjective. For example, an agent could be in the state of not
being sure where an object is, or of having just been surprised in some clearly defined
sense. Similarly, some actions might be totally mental or computational. For example,
some actions might control what an agent chooses to think about, or where it focuses its
attention. In general, actions can be any decisions we want to learn how to make, and
states can be anything we can know that might be useful in making them.
In particular, the boundary between agent and environment is typically not the same
as the physical boundary of a robot’s or an animal’s body. Usually, the boundary is
drawn closer to the agent than that. For example, the motors and mechanical linkages of
a robot and its sensing hardware should usually be considered parts of the environment
rather than parts of the agent. Similarly, if we apply the MDP framework to a person
or animal, the muscles, skeleton, and sensory organs should be considered part of the
environment. Rewards, too, presumably are computed inside the physical bodies of
natural and artificial learning systems, but are considered external to the agent.
The general rule we follow is that anything that cannot be changed arbitrarily by
the agent is considered to be outside of it and thus part of its environment. We do
not assume that everything in the environment is unknown to the agent. For example,
the agent often knows quite a bit about how its rewards are computed as a function of
its actions and the states in which they are taken. But we always consider the reward
computation to be external to the agent because it defines the task facing the agent and
thus must be beyond its ability to change arbitrarily. In fact, in some cases the agent may
know everything about how its environment works and still face a diγcult reinforcement
learning task, just as we may know exactly how a puzzle like Rubik’s cube works, but
still be unable to solve it. The agent–environment boundary represents the limit of the
agent’s absolute control, not of its knowledge.
The agent–environment boundary can be located at different places for different
purposes. In a complicated robot, many different agents may be operating at once, each
with its own boundary. For example, one agent may make high-level decisions which form
part of the states faced by a lower-level agent that implements the high-level decisions. In
practice, the agent–environment boundary is determined once one has selected particular
states, actions, and rewards, and thus has identified a specific decision-making task of
interest.
The MDP framework is a considerable abstraction of the problem of goal-directed
learning from interaction. It proposes that whatever the details of the sensory, memory,
and control apparatus, and whatever objective one is trying to achieve, any problem of
learning goal-directed behavior can be reduced to three signals passing back and forth
between an agent and its environment: one signal to represent the choices made by the
agent (the actions), one signal to represent the basis on which the choices are made (the
states), and one signal to define the agent’s goal (the rewards). This framework may not
be suγcient to represent all decision-learning problems usefully, but it has proved to be
widely useful and applicable.
Of course, the particular states and actions vary greatly from task to task, and how
they are represented can strongly affect performance. In reinforcement learning, as in
other kinds of learning, such representational choices are at present more art than science.
In this book we offer some advice and examples regarding good ways of representing
states and actions, but our primary focus is on general principles for learning how to
behave once the representations have been selected.
Example 3.1: Bioreactor Suppose reinforcement learning is being applied to determine
moment-by-moment temperatures and stirring rates for a bioreactor (a large vat of
nutrients and bacteria used to produce useful chemicals). The actions in such an
application might be target temperatures and target stirring rates that are passed to
lower-level control systems that, in turn, directly activate heating elements and motors to
attain the targets. The states are likely to be thermocouple and other sensory readings,
perhaps filtered and delayed, plus symbolic inputs representing the ingredients in the
vat and the target chemical. The rewards might be moment-by-moment measures of the
rate at which the useful chemical is produced by the bioreactor. Notice that here each
state is a list, or vector, of sensor readings and symbolic inputs, and each action is a
vector consisting of a target temperature and a stirring rate. It is typical of reinforcement
learning tasks to have states and actions with such structured representations. Rewards,
on the other hand, are always single numbers.
Example 3.2: Pick-and-Place Robot Consider using reinforcement learning to
control the motion of a robot arm in a repetitive pick-and-place task. If we want to learn
movements that are fast and smooth, the learning agent will have to control the motors
directly and have low-latency information about the current positions and velocities
of the mechanical linkages. The actions in this case might be the voltages applied to
each motor at each joint, and the states might be the latest readings of joint angles and
velocities. The reward might be +1 for each object successfully picked up and placed. To
encourage smooth movements, on each time step a small, negative reward could be given
as a function of the moment-to-moment jerkiness of the motion.
Exercise 3.1 Devise three example tasks of your own that fit into the MDP framework,
identifying for each its states, actions, and rewards. Make the three examples as different
from each other as possible. The framework is abstract and flexible and can be applied in
many different ways. Stretch its limits in some way in at least one of your examples. ∗
Exercise 3.2 Is the MDP framework adequate to usefully represent all goal-directed
learning tasks? Can you think of any clear exceptions? ∗
Exercise 3.3 Consider the problem of driving. You could define the actions in terms of
the accelerator, steering wheel, and brake, that is, where your body meets the machine.
Or you could define them farther out—say, where the rubber meets the road, considering
your actions to be tire torques. Or you could define them farther in—say, where your
brain meets your body, the actions being muscle twitches to control your limbs. Or you
could go to a really high level and say that your actions are your choices of where to drive.
What is the right level, the right place to draw the line between agent and environment?
On what basis is one location of the line to be preferred over another? Is there any
fundamental reason for preferring one location over another, or is it a free choice? ∗
Example 3.3 Recycling Robot
A mobile robot has the job of collecting empty soda cans in an oγce environment. It
has sensors for detecting cans, and an arm and gripper that can pick them up and place
them in an onboard bin; it runs on a rechargeable battery. The robot’s control system
has components for interpreting sensory information, for navigating, and for controlling
the arm and gripper. High-level decisions about how to search for cans are made by a
reinforcement learning agent based on the current charge level of the battery. To make a
simple example, we assume that only two charge levels can be distinguished, comprising
asmallstatesetS = {high, low}.Ineachstate,theagentcandecidewhetherto(1)
actively search for a can for a certain period of time, (2) remain stationary and wait
for someone to bring it a can, or (3) head back to its home base to recharge its battery.
When the energy level is high, recharging would always be foolish, so we do not include it
in the action set for this state. The action sets are then A(high)={search, wait} and
A(low)={search, wait, recharge}.
The rewards are zero most of the time, but become positive when the robot secures an
empty can, or large and negative if the battery runs all the way down. The best way to
find cans is to actively search for them, but this runs down the robot’s battery, whereas
waiting does not. Whenever the robot is searching, the possibility exists that its battery
will become depleted. In this case the robot must shut down and wait to be rescued
(producing a low reward). If the energy level is high, then a period of active search can
always be completed without risk of depleting the battery. A period of searching that
begins with a high energy level leaves the energy level high with probability ff and reduces
it to low with probability 1 γff. On the other hand, a period of searching undertaken
when the energy level is low leaves it low with probability γ and depletes the battery with
probability 1 γγ. In the latter case, the robot must be rescued, and the battery is then
recharged back to high. Each can collected by the robot counts as a unit reward, whereas
a reward of γ3 results whenever the robot has to be rescued. Let rsearch and rwait,with
rsearch >rwait,denotetheexpectednumberofcanstherobotwillcollect(andhencethe
expected reward) while searching and while waiting respectively. Finally, suppose that no
cans can be collected during a run home for recharging, and that no cans can be collected
on a step in which the battery is depleted. This system is then a finite MDP, and we
can write down the transition probabilities and the expected rewards, with dynamics as
indicated in the table on the left:
sa s0 p(s0 |s, a) r(s, a, s0 )
high search high ff rsearch
high search low 1 γ ff rsearch
low search high 1 γ γ γ3
low search low γ rsearch
high wait high 1 rwait
high wait low 0 -
low wait high 0 -
low wait low 1 rwait
low recharge high 1 0
low recharge low 0 -
search
high low1,  0
search
recharge
wait
wait
γ,rsearch
ff,rsearch 1γff,rsearch
1γγ,γ3
1,rwait
1,rwait
Note that there is a row in the table for each possible combination of current state, s,
action, a 2A(s), and next state, s0. Some transitions have zero probability of occurring,
so no expected reward is specified for them. Shown on the right is another useful way of
summarizing the dynamics of a finite MDP, as a transition graph. There are two kinds of
nodes: state nodes and action nodes. There is a state node for each possible state (a large
open circle labeled by the name of the state), and an action node for each state–action
pair (a small solid circle labeled by the name of the action and connected by a line to the
state node). Starting in state s and taking action a moves you along the line from state
node s to action node (s, a). Then the environment responds with a transition to the next
state’s node via one of the arrows leaving action node (s, a). Each arrow corresponds to
a triple (s, s0,a), where s0 is the next state, and we label the arrow with the transition
probability, p(s0 |s, a), and the expected reward for that transition, r(s, a, s0). Note that
the transition probabilities labeling the arrows leaving an action node always sum to 1.
Exercise 3.4 Give a table analogous to that in Example 3.3, but for p(s0,r|s, a). It
should have columns for s, a, s0, r, and p(s0,r|s, a), and a row for every 4-tuple for which
p(s0,r|s, a) > 0. ∗
#### 3.2 Goals and Rewards

In reinforcement learning, the purpose or goal of the agent is formalized in terms of a
special signal, called the reward, passing from the environment to the agent. At each time
step, the reward is a simple number, Rt 2R. Informally, the agent’s goal is to maximize
the total amount of reward it receives. This means maximizing not immediate reward,
but cumulative reward in the long run. We can clearly state this informal idea as the
reward hypothesis:
That all of what we mean by goals and purposes can be well thought of as
the maximization of the expected value of the cumulative sum of a received
scalar signal (called reward).
The use of a reward signal to formalize the idea of a goal is one of the most distinctive
features of reinforcement learning.
Although formulating goals in terms of reward signals might at first appear limiting,
in practice it has proved to be flexible and widely applicable. The best way to see this is
to consider examples of how it has been, or could be, used. For example, to make a robot
learn to walk, researchers have provided reward on each time step proportional to the
robot’s forward motion. In making a robot learn how to escape from a maze, the reward
is often γ1 for every time step that passes prior to escape; this encourages the agent to
escape as quickly as possible. To make a robot learn to find and collect empty soda cans
for recycling, one might give it a reward of zero most of the time, and then a reward of
+1 for each can collected. One might also want to give the robot negative rewards when
it bumps into things or when somebody yells at it. For an agent to learn to play checkers
or chess, the natural rewards are +1 for winning, γ1 for losing, and 0 for drawing and
for all nonterminal positions.
You can see what is happening in all of these examples. The agent always learns to
maximize its reward. If we want it to do something for us, we must provide rewards
to it in such a way that in maximizing them the agent will also achieve our goals. It
is thus critical that the rewards we set up truly indicate what we want accomplished.
In particular, the reward signal is not the place to impart to the agent prior knowledge
about how to achieve what we want it to do.5 For example, a chess-playing agent should
be rewarded only for actually winning, not for achieving subgoals such as taking its
opponent’s pieces or aining control of the center of the board. If achieving these sorts
of subgoals were rewarded, then the agent might find a way to achieve them without
achieving the real goal. For example, it might find a way to take the opponent’s pieces
even at the cost of losing the game. The reward signal is your way of communicating to
the agent what you want achieved, not how you want it achieved.6
#### 3.3 Returns and Episodes

So far we have discussed informally the objective of learning. We have said that the
agent’s goal is to maximize the cumulative reward it receives in the long run. How might
this be defined formally? If the sequence of rewards received after time step t is denoted
Rt+1,Rt+2,Rt+3,..., then what precise aspect of this sequence do we wish to maximize?
In general, we seek to maximize the expected return, where the return, denoted Gt,is
defined as some specific function of the reward sequence. In the simplest case the return
is the sum of the rewards:
Gt
.= Rt+1 + Rt+2 + Rt+3 + ···+ RT , (3.7)
where T is a final time step. This approach makes sense in applications in which there
is a natural notion of final time step, that is, when the agent–environment interaction
breaks naturally into subsequences, which we call episodes,7 such as plays of a game,
trips through a maze, or any sort of repeated interaction. Each episode ends in a special
state called the terminal state, followed by a reset to a standard starting state or to a
sample from a standard distribution of starting states. Even if you think of episodes as
ending in different ways, such as winning and losing a game, the next episode begins
independently of how the previous one ended. Thus the episodes can all be considered to
end in the same terminal state, with different rewards for the different outcomes. Tasks
with episodes of this kind are called episodic tasks. In episodic tasks we sometimes need
to distinguish the set of all nonterminal states, denoted S, from the set of all states plus
the terminal state, denoted S+. The time of termination, T , is a random variable that
normally varies from episode to episode.
On the other hand, in many cases the agent–environment interaction does not break
naturally into identifiable episodes, but goes on continually without limit. For example,
this would be the natural way to formulate an on-going process-control task, or an
application to a robot with a long life span. We call these continuing tasks.Thereturn
formulation (3.7) is problematic for continuing tasks because the final time step would be
T = 1, and the return, which is what we are trying to maximize, could easily be infinite.
5Better places for imparting this kind of prior knowledge are the initial policy or initial value function.
6Section 17.4 delves further into the issue of designing effective reward signals.
7Episodes are sometimes called “trials” in the literature.
(For example, suppose the agent receives a reward of +1 at each time step.) Thus, in this
book we usually use a definition of return that is slightly more complex conceptually but
much simpler mathematically.
The additional concept that we need is that of discounting. According to this approach,
the agent tries to select actions so that the sum of the discounted rewards it receives over
the future is maximized. In particular, it chooses At to maximize the expected discounted
return:
Gt
.= Rt+1 + γRt+2 + γ2Rt+3 + ··· =
1X
k=0
γkRt+k+1, (3.8)
where γ is a parameter, 0 [γ [1, called the discount rate.
The discount rate determines the present value of future rewards: a reward received
k time steps in the future is worth only γkγ1 times what it would be worth if it were
received immediately. If γ<1, the infinite sum in (3.8) has a finite value as long as the
reward sequence {Rk} is bounded. If γ = 0, the agent is “myopic” in being concerned
only with maximizing immediate rewards: its objective in this case is to learn how to
choose At so as to maximize only Rt+1. If each of the agent’s actions happened to
influence only the immediate reward, not future rewards as well, then a myopic agent
could maximize (3.8) by separately maximizing each immediate reward. But in general,
acting to maximize immediate reward can reduce access to future rewards so that the
return is reduced. As γ approaches 1, the return objective takes future rewards into
account more strongly; the agent becomes more farsighted.
Returns at successive time steps are related to each other in a way that is important
for the theory and algorithms of reinforcement learning:
Gt
.= Rt+1 + γRt+2 + γ2Rt+3 + γ3Rt+4 + ···
= Rt+1 + γ
γ
Rt+2 + γRt+3 + γ2Rt+4 + ··· γ
= Rt+1 + γGt+1 (3.9)
Note that this works for all time steps t<T, even if termination occurs at t + 1, provided
we define GT = 0. This often makes it easy to compute returns from reward sequences.
Note that although the return (3.8) is a sum of an infinite number of terms, it is still
finite if the reward is nonzero and constant—if γ<1. For example, if the reward is a
constant +1, then the return is
Gt =
1X
k=0
γk = 1 1 γγ . (3.10)
Exercise 3.5 The equations in Section 3.1 are for the continuing case and need to be
modified (very slightly) to apply to episodic tasks. Show that you know the modifications
needed by giving the modified version of (3.3). ∗
Example 3.4: Pole-Balancing
The objective in this task is to apply
forces to a cart moving along a track
so as to keep a pole hinged to the cart
from falling over: A failure is said to
occur if the pole falls past a given angle
from vertical or if the cart runs off the
track. The pole is reset to vertical
after each failure. This task could be
treated as episodic, where the natural
episodes are the repeated attempts to balance the pole. The reward in this case could be
+1 for every time step on which failure did not occur, so that the return at each time
would be the number of steps until failure. In this case, successful balancing forever would
mean a return of infinity. Alternatively, we could treat pole-balancing as a continuing
task, using discounting. In this case the reward would be γ1 on each failure and zero at
all other times. The return at each time would then be related to γγKγ1,whereK is
the number of time steps before failure (as well as to the times of later failures). In either
case, the return is maximized by keeping the pole balanced for as long as possible.
Exercise 3.6 Suppose you treated pole-balancing as an episodic task but also used
discounting, with all rewards zero except for γ1 upon failure. What then would the
return be at each time? How does this return differ from that in the discounted, continuing
formulation of this task? ∗
Exercise 3.7 Imagine that you are designing a robot to run a maze. You decide to give it a
reward of +1 for escaping from the maze and a reward of zero at all other times. The task
seems to break down naturally into episodes—the successive runs through the maze—so
you decide to treat it as an episodic task, where the goal is to maximize expected total
reward (3.7). After running the learning agent for a while, you find that it is showing
no improvement in escaping from the maze. What is going wrong? Have you effectively
communicated to the agent what you want it to achieve? ∗
Exercise 3.8 Suppose γ =0.5 and the following sequence of rewards is received R1 = γ1,
R2 = 2, R3 = 6, R4 = 3, and R5 = 2, with T = 5. What are G0, G1, ..., G5? Hint:
Work backwards. ∗
Exercise 3.9 Suppose γ =0.9 and the reward sequence is R1 = 2 followed by an infinite
sequence of 7s. What are G1 and G0? ∗
Exercise 3.10 Prove the second equality in (3.10). ∗
#### 3.4 Unified Notation for Episodic and Continuing Tasks

In the preceding section we described two kinds of reinforcement learning tasks, one
in which the agent–environment interaction naturally breaks down into a sequence of
separate episodes (episodic tasks), and one in which it does not (continuing tasks). The
former case is mathematically easier because each action affects only the finite number of
rewards subsequently received during the episode. In this book we consider sometimes
one kind of problem and sometimes the other, but often both. It is therefore useful to
establish one notation that enables us to talk precisely about both cases simultaneously.
To be precise about episodic tasks requires some additional notation. Rather than one
long sequence of time steps, we need to consider a series of episodes, each of which consists
of a finite sequence of time steps. We number the time steps of each episode starting
anew from zero. Therefore, we have to refer not just to St, the state representation at
time t,buttoSt,i, the state representation at time t of episode i (and similarly for At,i,
Rt,i, πt,i, Ti, etc.). However, it turns out that when we discuss episodic tasks we almost
never have to distinguish between different episodes. We are almost always considering
a particular episode, or stating something that is true for all episodes. Accordingly, in
practice we almost always abuse notation slightly by dropping the explicit reference to
episode number. That is, we write St to refer to St,i, and so on.
We need one other convention to obtain a single notation that covers both episodic
and continuing tasks. We have defined the return as a sum over a finite number of terms
in one case (3.7) and as a sum over an infinite number of terms in the other (3.8). These
two can be unified by considering episode termination to be the entering of a special
absorbing state that transitions only to itself and that generates only rewards of zero. For
example, consider the state transition diagram:
R1 = +1S0 S1 R2 = +1S2 R3 = +1 R4 = 0 R5 = 0. . .
Here the solid square represents the special absorbing state corresponding to the end of an
episode. Starting from S0, we get the reward sequence +1, +1, +1, 0, 0, 0,....Summing
these, we get the same return whether we sum over the first T rewards (here T = 3) or
over the full infinite sequence. This remains true even if we introduce discounting. Thus,
we can define the return, in general, according to (3.8), using the convention of omitting
episode numbers when they are not needed, and including the possibility that γ =1ifthe
sum remains defined (e.g., because all episodes terminate). Alternatively, we can write
Gt
.=
TX
k=t+1
γkγtγ1Rk, (3.11)
including the possibility that T = 1or γ = 1 (but not both). We use these conventions
throughout the rest of the book to simplify notation and to express the close parallels
between episodic and continuing tasks. (Later, in Chapter 10, we will introduce a
formulation that is both continuing and undiscounted.)
#### 3.5 Policies and Value Functions

Almost all reinforcement learning algorithms involve estimating value functions—functions
of states (or of state–action pairs) that estimate how good it is for the agent to be in a
given state (or how good it is to perform a given action in a given state). The notion
of “how good” here is defined in terms of future rewards that can be expected, or, to
be precise, in terms of expected return. Of course the rewards the agent can expect to
receive in the future depend on what actions it will take. Accordingly, value functions
are defined with respect to particular ways of acting, called policies.
Formally, a policy is a mapping from states to probabilities of selecting each possible
action. If the agent is following policy π at time t,thenπ(a|s) is the probability that
At = a if St = s. Like p, π is an ordinary function; the “|” in the middle of π(a|s)
merely reminds us that it defines a probability distribution over a 2A(s) for each s 2S.
Reinforcement learning methods specify how the agent’s policy is changed as a result of
its experience.
Exercise 3.11 If the current state is St, and actions are selected according to a stochastic
policy π, then what is the expectation of Rt+1 in terms of π and the four-argument
function p (3.2)? ∗
The value function of a state s under a policy π, denoted vπ (s), is the expected return
when starting in s and following π thereafter. For MDPs, we can define vπ formally by
vπ (s) .= Eπ[Gt | St = s]=Eπ
"1X
k=0
γkRt+k+1
γγγγγSt = s # , for all s 2S, (3.12)
where Eπ[·] denotes the expected value of a random variable given that the agent follows
policy π, and t is any time step. Note that the value of the terminal state, if any, is
always zero. We call the function vπ the state-value function for policy π.
Similarly, we define the value of taking action a in state s under a policy π, denoted
qπ (s, a), as the expected return starting from s, taking the action a, and thereafter
following policy π:
qπ (s, a) .= Eπ[Gt | St = s, At = a]=Eπ
"1X
k=0
γkRt+k+1
γγγγγSt = s, At = a # . (3.13)
We call qπ the action-value function for policy π.
Exercise 3.12 Give an equation for vπ in terms of qπ and π. ∗
Exercise 3.13 Give an equation for qπ in terms of vπ and the four-argument p. ∗
The value functions vπ and qπ can be estimated from experience. For example, if an
agent follows policy π and maintains an average, for each state encountered, of the actual
returns that have followed that state, then the average will converge to the state’s value,
vπ (s), as the number of times that state is encountered approaches infinity. If separate
averages are kept for each action taken in each state, then these averages will similarly
converge to the action values, qπ (s, a). We call estimation methods of this kind Monte
Carlo methods because they involve averaging over many random samples of actual returns.
These kinds of methods are presented in Chapter 5. Of course, if there are very many
states, then it may not be practical to keep separate averages for each state individually.
Instead, the agent would have to maintain vπ and qπ as parameterized functions (with
fewer parameters than states) and adjust the parameters to better match the observed
returns. This can also produce accurate estimates, although much depends on the nature
of the parameterized function approximator. These possibilities are discussed in Part II
of the book.
A fundamental property of value functions used throughout reinforcement learning and
dynamic programming is that they satisfy recursive relationships similar to that which
we have already established for the return (3.9). For any policy π and any state s,the
following consistency condition holds between the value of s and the value of its possible
successor states:
vπ (s) .= Eπ[Gt | St = s]
= Eπ[Rt+1 + γGt+1 | St = s] (by (3.9))
=
X
a
π(a|s)
X
s0
X
r
p(s0,r|s, a) h r + γEπ[Gt+1|St+1 = s0] i
=
X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a) h r + γvπ (s0) i , for all s 2S, (3.14)
where it is implicit that the actions, a, are taken from the set A(s), that the next states,
s0, are taken from the set S (or from S+ in the case of an episodic problem), and that
the rewards, r, are taken from the set R. Note also how in the last equation we have
merged the two sums, one over all the values of s0 and the other over all the values of r,
into one sum over all the possible values of both. We use this kind of merged sum often
to simplify formulas. Note how the final expression can be read easily as an expected
value. It is really a sum over all values of the three variables, a, s0, and r. For each triple,
we compute its probability, π(a|s)p(s0,r|s, a), weight the quantity in brackets by that
probability, then sum over all possibilities to get an expected value.
π
s
s0
π
rp
a
Backup diagram for vπ
Equation (3.14) is the Bellman equation for vπ .Itexpresses
a relationship between the value of a state and the values of
its successor states. Think of looking ahead from a state to its
possible successor states, as suggested by the diagram to the
right. Each open circle represents a state and each solid circle
represents a state–action pair. Starting from state s, the root
node at the top, the agent could take any of some set of actions—
three are shown in the diagram—based on its policy π. From
each of these, the environment could respond with one of several next states, s0 (two are
shown in the figure), along with a reward, r, depending on its dynamics given by the
function p. The Bellman equation (3.14) averages over all the possibilities, weighting each
by its probability of occurring. It states that the value of the start state must equal the
(discounted) value of the expected next state, plus the reward expected along the way.
The value function vπ is the unique solution to its Bellman equation. We show in
subsequent chapters how this Bellman equation forms the basis of a number of ways to
compute, approximate, and learn vπ . We call diagrams like that above backup diagrams
because they diagram relationships that form the basis of the update or backup operations
that are at the heart of reinforcement learning methods. These operations transfer
value information back to a state (or a state–action pair) from its successor states (or
state–action pairs). We use backup diagrams throughout the book to provide graphical
summaries of the algorithms we discuss. (Note that, unlike transition graphs, the state
nodes of backup diagrams do not necessarily represent distinct states; for example, a
state might be its own successor.)
Example 3.5: Gridworld Figure 3.2 (left) shows a rectangular gridworld representation
of a simple finite MDP. The cells of the grid correspond to the states of the environment. At
each cell, four actions are possible: north, south, east, and west, which deterministically
cause the agent to move one cell in the respective direction on the grid. Actions that
would take the agent off the grid leave its location unchanged, but also result in a reward
of γ1. Other actions result in a reward of 0, except those that move the agent out of the
special states A and B. From state A, all four actions yield a reward of +10 and take the
agent to A0. From state B, all actions yield a reward of +5 and take the agent to B0.
3.7. VALUE FUNCTIONS 63
s,as
a
s'
r
a'
s'
r
(b)(a)
Figure 3.4: Backup diagrams for (a)vπand (b)qπ.
the states of the environment. At each cell, four actions are possible:north,
south,east,andwest, which deterministically cause the agent to move one
cell in the respective direction on the grid. Actions that would take the agent
oγthe grid leave its location unchanged, but also result in a reward ofγ1.
Other actions result in a reward of 0, except those that move the agent out
of the special states A and B. From state A, all four actions yield a reward of
+10 and take the agent to Aγ. From state B, all actions yield a reward of +5
and take the agent to Bγ.
Suppose the agent selects all four actions with equal probability in all
states. Figure 3.5b shows the value function,vπ, for this policy, for the dis-
counted reward case withγ=0.9. This value function was computed by solv-
ing the system of equations (3.10). Notice the negative values near the lower
edge; these are the result of the high probability of hitting the edge of the grid
there under the random policy. State A is the best state to be in under this pol-
icy, but its expected return is less than 10, its immediate reward, because from
A the agent is taken to Aγ, from which it is likely to run into the edge of the
grid. State B, on the other hand, is valued more than 5, its immediate reward,
because from B the agent is taken to Bγ, which has a positive value. From Bγthe
expected penalty (negative reward) for possibly running into an edge is more
3.38.84.45.31.5
1.53.02.31.90.5
0.10.70.70.4-0.4
-1.0-0.4-0.4-0.6-1.2
-1.9-1.3-1.2-1.4-2.0
A B
A'
B'+10
+5
Actions
(a) (b)
Figure 3.5: Grid example: (a) exceptional reward dynamics; (b) state-value
function for the equiprobable random policy.
Figure 3.2: Gridworld example: exceptional reward dynamics (left) and state-value function
for the equiprobable random policy (right).
Suppose the agent selects all four actions with equal probability in all states. Figure 3.2
(right) shows the value function, vπ , for this policy, for the discounted reward case with
γ =0.9. This value function was computed by solving the system of linear equations
(3.14). Notice the negative values near the lower edge; these are the result of the high
probability of hitting the edge of the grid there under the random policy. State A is
the best state to be in under this policy. Note that A’s expected return is less than its
immediate reward of 10, because from A the agent is taken to state A0 from which it is
likely to run into the edge of the grid. State B, on the other hand, is valued more than
its immediate reward of 5, because from B the agent is taken to B0 which has a positive
value. From B0 the expected penalty (negative reward) for possibly running into an edge
is more than compensated for by the expected gain for possibly stumbling onto A or B.
Exercise 3.14 The Bellman equation (3.14) must hold for each state for the value function
vπ shown in Figure 3.2 (right) of Example 3.5. Show numerically that this equation holds
for the center state, valued at +0.7, with respect to its four neighboring states, valued at
+2.3, +0.4, γ0.4, and +0.7. (These numbers are accurate only to one decimal place.) ∗
Exercise 3.15 In the gridworld example, rewards are positive for goals, negative for
running into the edge of the world, and zero the rest of the time. Are the signs of these
rewards important, or only the intervals between them? Prove, using (3.8), that adding a
constant c to all the rewards adds a constant, vc, to the values of all states, and thus
does not affect the relative values of any states under any policies. What is vc in terms
of c and γ? ∗
Exercise 3.16 Now consider adding a constant c to all the rewards in an episodic task,
such as maze running. Would this have any effect, or would it leave the task unchanged
as in the continuing task above? Why or why not? Give an example. ∗
Example 3.6: Golf To formulate playing a hole of golf as a reinforcement learning
task, we count a penalty (negative reward) of γ1 for each stroke until we hit the ball
into the hole. The state is the location of the ball. The value of a state is the negative of
the number of strokes to the hole from that location. Our actions are how we aim and
swing at the ball, of course, and which club we select. Let us take the former as given
and consider just the choice of club, which we assume is either a putter or a driver. The
upper part of Figure 3.3 shows a possible state-value function, vputt(s), for the policy that
Q*(s,driver)
Vputt
sand
green
!1
sa
n
d
!2!2
!3
!4
!1
!5
!6
!4
!3
!3 !2
!4
sand
green
!1
sa
n
d
!2
!3
!2
0
0
!"
!"
vputt
q∗(s,driver)
Figure 3.3: A golf example: the state-value func-
tion for putting (upper) and the optimal action-
value function for using the driver (lower).
always uses the putter. The terminal
state in-the-hole has a value of 0. From
anywhere on the green we assume we can
make a putt; these states have value γ1.
Off the green we cannot reach the hole by
putting, and the value is lower. If we can
reach the green from a state by putting,
then that state must have value one less
than the green’s value, that is, γ2. For
simplicity, let us assume we can putt very
precisely and deterministically, but with
a limited range. This gives us the sharp
contour line labeled γ2 in the figure; all
locations between that line and the green
require exactly two strokes to complete
the hole. Similarly, any location within
putting range of the γ2 contour line must
have a value of γ3, and so on to get all the
contour lines shown in the figure. Putting
doesn’t get us out of sand traps, so they
have a value of γ1. Overall, it takes us
six strokes to get from the tee to the hole
by putting.
r
s0
s, a
a0
π
p
qπbackup diagram
Exercise 3.17 What is the Bellman equation for action values, that
is, for qπ ? It must give the action value qπ (s, a) in terms of the action
values, qπ (s0,a0), of possible successors to the state–action pair (s, a).
Hint: The backup diagram to the right corresponds to this equation.
Show the sequence of equations analogous to (3.14), but for action
values. ∗
Exercise 3.18 The value of a state depends on the values of the actions possible in that
state and on how likely each action is to be taken under the current policy. We can
think of this in terms of a small backup diagram rooted at the state and considering each
possible action:
staken with
probabilityπ(a|s)
vπ(s)
qπ(s, a)
a1 a2 a3
Give the equation corresponding to this intuition and diagram for the value at the root
node, vπ (s), in terms of the value at the expected leaf node, qπ (s, a), given St = s.This
equation should include an expectation conditioned on following the policy, π. Then give
a second equation in which the expected value is written out explicitly in terms of π(a|s)
such that no expected value notation appears in the equation. ∗
Exercise 3.19 The value of an action, qπ (s, a), depends on the expected next reward and
the expected sum of the remaining rewards. Again we can think of this in terms of a
small backup diagram, this one rooted at an action (state–action pair) and branching to
the possible next states:
s, a qπ(s, a)
s0 3s0 2s0 1
r1 r2 r3
vπ(s0)
expected
rewards
Give the equation corresponding to this intuition and diagram for the action value,
qπ (s, a), in terms of the expected next reward, Rt+1, and the expected next state value,
vπ (St+1), given that St = s and At = a. This equation should include an expectation but
not one conditioned on following the policy. Then give a second equation, writing out the
expected value explicitly in terms of p(s0,r|s, a)definedby(3.2), such that no expected
value notation appears in the equation. ∗
#### 3.6 Optimal Policies and Optimal Value Functions

Solving a reinforcement learning task means, roughly, finding a policy that achieves a lot
of reward over the long run. For finite MDPs, we can precisely define an optimal policy
in the following way. Value functions define a partial ordering over policies. A policy π is
defined to be better than or equal to a policy π0 if its expected return is greater than
or equal to that of π0 for all states. In other words, π γπ0 if and only if vπ (s) γvπ0 (s)
for all s 2S. There is always at least one policy that is better than or equal to all other
policies. This is an optimal policy. Although there may be more than one, we denote all
the optimal policies by π∗. They share the same state-value function, called the optimal
state-value function, denoted v∗, and defined as
v∗(s) .= max π vπ (s), (3.15)
for all s 2S.
Optimal policies also share the same optimal action-value function, denoted q∗, and
defined as
q∗(s, a) .= max π qπ (s, a), (3.16)
for all s 2S and a 2A(s). For the state–action pair (s, a), this function gives the
expected return for taking action a in state s and thereafter following an optimal policy.
Thus, we can write q∗ in terms of v∗ as follows:
q∗(s, a)=E[Rt+1 + γv∗(St+1) | St = s, At = a] . (3.17)
Example 3.7: Optimal Value Functions for Golf The lower part of Figure 3.3
shows the contours of a possible optimal action-value function q∗(s, driver). These are
the values of each state if we first play a stroke with the driver and afterward select either
the driver or the putter, whichever is better. The driver enables us to hit the ball farther,
but with less accuracy. We can reach the hole in one shot using the driver only if we
are already very close; thus the γ1 contour for q∗(s, driver) covers only a small portion
of the green. If we have two strokes, however, then we can reach the hole from much
farther away, as shown by the γ2 contour. In this case we don’t have to drive all the way
to within the small γ1 contour, but only to anywhere on the green; from there we can
use the putter. The optimal action-value function gives the values after committing to a
particular first action, in this case, to the driver, but afterward using whichever actions
are best. The γ3 contour is still farther out and includes the starting tee. From the tee,
the best sequence of actions is two drives and one putt, sinking the ball in three strokes.
Because v∗ is the value function for a policy, it must satisfy the self-consistency
condition given by the Bellman equation for state values (3.14). Because it is the optimal
value function, however, v∗’s consistency condition can be written in a special form
without reference to any specific policy. This is the Bellman equation for v∗, or the
Bellman optimality equation. Intuitively, the Bellman optimality equation expresses the
fact that the value of a state under an optimal policy must equal the expected return for
the best action from that state:
v∗(s) = max a2A(s) qπ∗ (s, a)
= max
a
Eπ∗[Gt | St = s, At = a]
= max
a
Eπ∗[Rt+1 + γGt+1 | St = s, At = a] (by (3.9))
= max
a
E[Rt+1 + γv∗(St+1) | St = s, At = a] (3.18)
= max
a
X
s0 ,r
p(s0,r|s, a) × r + γv∗(s0) ∗ . (3.19)
The last two equations are two forms of the Bellman optimality equation for v∗.The
Bellman optimality equation for q∗ is
q∗(s, a)=E
h
Rt+1 + γ max a0 q∗(St+1,a0) γγγSt = s, At = a i
=
X
s0 ,r
p(s0,r|s, a) h r + γ max
a0
q∗(s0,a0) i . (3.20)
The backup diagrams in the figure below show graphically the spans of future states
and actions considered in the Bellman optimality equations for v∗ and q∗. These are the
same as the backup diagrams for vπ and qπ presented earlier except that arcs have been
added at the agent’s choice points to represent that the maximum over that choice is
taken rather than the expected value given some policy. The backup diagram on the left
graphically represents the Bellman optimality equation (3.19) and the backup diagram
on the right graphically represents (3.20).
s
s0
a
r
r
s0
s, a
a0
max
max
(v∗) (q∗)
Figure 3.4: Backup diagrams for v∗ and q∗
For finite MDPs, the Bellman optimality equation for v∗ (3.19) has a unique solution.
The Bellman optimality equation is actually a system of equations, one for each state, so
if there are n states, then there are n equations in n unknowns. If the dynamics p of the
environment are known, then in principle one can solve this system of equations for v∗
using any one of a variety of methods for solving systems of nonlinear equations. One
can solve a related set of equations for q∗.
Once one has v∗, it is relatively easy to determine an optimal policy. For each state
s, there will be one or more actions at which the maximum is obtained in the Bellman
optimality equation. Any policy that assigns nonzero probability only to these actions is
an optimal policy. You can think of this as a one-step search. If you have the optimal
value function, v∗, then the actions that appear best after a one-step search will be optimal
actions. Another way of saying this is that any policy that is greedy with respect to the
optimal evaluation function v∗ is an optimal policy. The term greedy is used in computer
science to describe any search or decision procedure that selects alternatives based only
on local or immediate considerations, without considering the possibility that such a
selection may prevent future access to even better alternatives. Consequently, it describes
policies that select actions based only on their short-term consequences. The beauty of v∗
is that if one uses it to evaluate the short-term consequences of actions—specifically, the
one-step consequences—then a greedy policy is actually optimal in the long-term sense in
which we are interested because v∗ already takes into account the reward consequences of
all possible future behavior. By means of v∗, the optimal expected long-term return is
turned into a quantity that is locally and immediately available for each state. Hence, a
one-step-ahead search yields the long-term optimal actions.
Having q∗ makes choosing optimal actions even easier. With q∗, the agent does not
even have to do a one-step-ahead search: for any state s, it can simply find any action
that maximizes q∗(s, a). The action-value function effectively caches the results of all
one-step-ahead searches. It provides the optimal expected long-term return as a value
that is locally and immediately available for each state–action pair. Hence, at the cost of
representing a function of state–action pairs, instead of just of states, the optimal action-
value function allows optimal actions to be selected without having to know anything
about possible successor states and their values, that is, without having to know anything
about the environment’s dynamics.
Example 3.8: Solving the Gridworld Suppose we solve the Bellman equation for v∗
for the simple grid task introduced in Example 3.5 and shown again in Figure 3.5 (left).
Recall that state A is followed by a reward of +10 and transition to state A0, while state
B is followed by a reward of +5 and transition to state B0. Figure 3.5 (middle) shows the
optimal value function, and Figure 3.5 (right) shows the corresponding optimal policies.
Where there are multiple arrows in a cell, all of the corresponding actions are optimal.
a) gridworld b) V* c) !*
22.024.422.019.417.5
19.822.019.817.816.0
17.819.817.816.014.4
16.017.816.014.413.0
14.416.014.413.011.7
A B
A'
B'+10
+5
v* π*Gridworld v∗ π∗
Figure 3.5: Optimal solutions to the gridworld example.
Example 3.9: Bellman Optimality Equations for the Recycling Robot Using
(3.19), we can explicitly give the Bellman optimality equation for the recycling robot
example. To make things more compact, we abbreviate the states high and low, and the
actions search, wait, and recharge respectively by h, l, s, w, and re. Because there are
only two states, the Bellman optimality equation consists of two equations. The equation
for v∗(h) can be written as follows:
v∗(h) = max
⊂ p(h|h, s)[r(h, s, h)+γv∗(h)] + p(l|h, s)[r(h, s, l)+γv∗(l)],
p(h|h, w)[r(h, w, h)+γv∗(h)] + p(l|h, w)[r(h, w, l)+γv∗(l)]
γ
= max
⊂
ff[rs + γv∗(h)] + (1 γff)[rs + γv∗(l)],
1[rw + γv∗(h)] + 0[rw + γv∗(l)]
γ
= max
⊂ rs + γ[ffv∗(h)+(1γff)v∗(l)],
rw + γv∗(h)
γ
.
Following the same procedure for v∗(l) yields the equation
v∗(l) = max
8
<
:
γrs γ3(1 γγ)+γ[(1 γγ)v∗(h)+γv∗(l)],
rw + γv∗(l),
γv∗(h)
9
=
;.
For any choice of rs, rw, ff, γ, and γ,with0[γ<1, 0 [ff, γ [1, there is exactly
one pair of numbers, v∗(h) and v∗(l), that simultaneously satisfy these two nonlinear
equations.
Explicitly solving the Bellman optimality equation provides one route to finding an
optimal policy, and thus to solving the reinforcement learning problem. However, this
solution is rarely directly useful. It is akin to an exhaustive search, looking ahead at
all possibilities, computing their probabilities of occurrence and their desirabilities in
terms of expected rewards. This solution relies on at least three assumptions that are
rarely true in practice: (1) the dynamics of the environment are accurately known; (2)
computational resources are suγcient to complete the calculation; and (3) the states
have the Markov property. For the kinds of tasks in which we are interested, one is
generally not able to implement this solution exactly because various combinations of
these assumptions are violated. For example, although the first and third assumptions
present no problems for the game of backgammon, the second is a major impediment.
Because the game has about 1020 states, it would take thousands of years on today’s
fastest computers to solve the Bellman equation for v∗, and the same is true for finding
q∗. In reinforcement learning one typically has to settle for approximate solutions.
Many different decision-making methods can be viewed as ways of approximately
solving the Bellman optimality equation. For example, heuristic search methods can be
viewed as expanding the right-hand side of (3.19) several times, up to some depth, forming
a “tree” of possibilities, and then using a heuristic evaluation function to approximate
v∗ at the “leaf” nodes. (Heuristic search methods such as A∗ are almost always based
on the episodic case.) The methods of dynamic programming can be related even more
closely to the Bellman optimality equation. Many reinforcement learning methods can
be clearly understood as approximately solving the Bellman optimality equation, using
actual experienced transitions in place of knowledge of the expected transitions. We
consider a variety of such methods in the following chapters.
Exercise 3.20 Draw or describe the optimal state-value function for the golf example. ∗
Exercise 3.21 Draw or describe the contours of the optimal action-value function for
putting, q∗(s, putter), for the golf example. ∗
+20 0+1
left right
Exercise 3.22 Consider the continuing MDP shown to the
right. The only decision to be made is that in the top state,
where two actions are available, left and right.Thenumbers
show the rewards that are received deterministically after
each action. There are exactly two deterministic policies,
πleft and πright. What policy is optimal if γ = 0? If γ =0.9?
If γ =0.5? ∗
Exercise 3.23 Give the Bellman equation for q∗ for the recycling robot. ∗
Exercise 3.24 Figure 3.5 gives the optimal value of the best state of the gridworld as
24.4, to one decimal place. Use your knowledge of the optimal policy and (3.8) to express
this value symbolically, and then to compute it to three decimal places. ∗
Exercise 3.25 Give an equation for v∗ in terms of q∗. ∗
Exercise 3.26 Give an equation for q∗ in terms of v∗ and the four-argument p. ∗
Exercise 3.27 Give an equation for π∗ in terms of q∗. ∗
Exercise 3.28 Give an equation for π∗ in terms of v∗ and the four-argument p. ∗
Exercise 3.29 Rewrite the four Bellman equations for the four value functions (vπ , v∗, qπ ,
and q∗) in terms of the three argument function p (3.4) and the two-argument function r
(3.5). ∗
#### 3.7 Optimality and Approximation

We have defined optimal value functions and optimal policies. Clearly, an agent that
learns an optimal policy has done very well, but in practice this rarely happens. For
the kinds of tasks in which we are interested, optimal policies can be generated only
with extreme computational cost. A well-defined notion of optimality organizes the
approach to learning we describe in this book and provides a way to understand the
theoretical properties of various learning algorithms, but it is an ideal that agents can
only approximate. As we discussed above, even if we have a complete and accurate model
of the environment’s dynamics, it is usually not possible to simply compute an optimal
policy by solving the Bellman optimality equation. For example, board games such as
chess are a tiny fraction of human experience, yet large, custom-designed computers still
cannot compute the optimal moves. A critical aspect of the problem facing the agent is
always the computational power available to it, in particular, the amount of computation
it can perform in a single time step.
The memory available is also an important constraint. A large amount of memory
is often required to build up approximations of value functions, policies, and models.
In tasks with small, finite state sets, it is possible to form these approximations using
arrays or tables with one entry for each state (or state–action pair). This we call the
tabular case, and the corresponding methods we call tabular methods. In many cases
of practical interest, however, there are far more states than could possibly be entries
in a table. In these cases the functions must be approximated, using some sort of more
compact parameterized function representation.
Our framing of the reinforcement learning problem forces us to settle for approxi-
mations. However, it also presents us with some unique opportunities for achieving
useful approximations. For example, in approximating optimal behavior, there may be
many states that the agent faces with such a low probability that selecting suboptimal
actions for them has little impact on the amount of reward the agent receives. Tesauro’s
backgammon player, for example, plays with exceptional skill even though it might make
very bad decisions on board configurations that never occur in games against experts. In
fact, it is possible that TD-Gammon makes bad decisions for a large fraction of the game’s
state set. The online nature of reinforcement learning makes it possible to approximate
optimal policies in ways that put more effort into learning to make good decisions for
frequently encountered states, at the expense of less effort for infrequently encountered
states. This is one key property that distinguishes reinforcement learning from other
approaches to approximately solving MDPs.
#### 3.8 Summary

Let us summarize the elements of the reinforcement learning problem that we have
presented in this chapter. Reinforcement learning is about learning from interaction
how to behave in order to achieve a goal. The reinforcement learning agent and its
environment interact over a sequence of discrete time steps. The specification of their
interface defines a particular task: the actions are the choices made by the agent; the
states are the basis for making the choices; and the rewards are the basis for evaluating
the choices. Everything inside the agent is known and controllable. Its environment, on
the other hand, is incompletely controllable and may or may not be completely known.
A policy is a stochastic rule by which the agent selects actions as a function of states.
The agent’s objective is to maximize the amount of reward it receives over time.
When the reinforcement learning setup described above is formulated with well defined
transition probabilities it constitutes a Markov decision process (MDP). A finite MDP is
an MDP with finite state, action, and (as we formulate it here) reward sets. Much of the
current theory of reinforcement learning is restricted to finite MDPs, but the methods
and ideas apply more generally.
The return is the function of future rewards that the agent seeks to maximize (in
expected value). It has several different definitions depending upon the nature of the
task and whether one wishes to discount delayed reward. The undiscounted formulation
is appropriate for episodic tasks, in which the agent–environment interaction breaks
naturally into episodes; the discounted formulation is appropriate for tabular continuing
tasks, in which the interaction does not naturally break into episodes but continues
without limit (but see Sections 10.3–4). We try to define the returns for the two kinds of
tasks such that one set of equations can apply to both the episodic and continuing cases.
A policy’s value functions (vπ and qπ ) assign to each state, or state–action pair, the
expected return from that state, or state–action pair, given that the agent uses the
policy. The optimal value functions (v∗ and q∗) assign to each state, or state–action pair,
the largest expected return achievable by any policy. A policy whose value functions
are optimal is an optimal policy. Whereas the optimal value functions for states and
state–action pairs are unique for a given MDP, there can be many optimal policies. Any
policy that is greedy with respect to the optimal value functions must be an optimal
policy. The Bellman optimality equations are special consistency conditions that the
optimal value functions must satisfy and that can, in principle, be solved for the optimal
value functions, from which an optimal policy can be determined with relative ease.
A reinforcement learning problem can be posed in a variety of different ways depending
on assumptions about the level of knowledge initially available to the agent. In problems
of complete knowledge, the agent has a complete and accurate model of the environment’s
dynamics. If the environment is an MDP, then such a model consists of the complete four-
argument dynamics function p (3.2). In problems of incomplete knowledge, a complete
and perfect model of the environment is not available.
Even if the agent had a complete and accurate environment model, the agent would
typically be unable to fully use it because of limitations on its memory and computation
per time step. In particular, extensive memory may be required to build up accurate
approximations of value functions, policies, and models. In most cases of practical interest
there are far more states than could possibly be entries in a table, and approximations
must be made.
A well-defined notion of optimality organizes the approach to learning we describe in
this book and provides a way to understand the theoretical properties of various learning
algorithms, but it is an ideal that reinforcement learning agents can only approximate
to varying degrees. In reinforcement learning we are very much concerned with cases in
which optimal solutions cannot be found but must be approximated in some way.
Bibliographical and Historical Remarks
The reinforcement learning problem is deeply indebted to the idea of Markov decision
processes (MDPs) from the field of optimal control. These historical influences and other
major influences from psychology are described in the brief history given in Chapter 1.
Reinforcement learning adds to MDPs a focus on approximation and incomplete infor-
mation for realistically large problems. MDPs and the reinforcement learning problem
are only weakly linked to traditional learning and decision-making problems in artificial
intelligence. However, artificial intelligence is now vigorously exploring MDP formulations
for planning and decision making from a variety of perspectives. MDPs are more general
than previous formulations used in artificial intelligence in that they permit more general
kinds of goals and uncertainty.
The theory of MDPs is treated by, for example, Bertsekas (2005), White (1969), Whittle
(1982, 1983), and Puterman (1994). A particularly compact treatment of the finite case
is given by Ross (1983). MDPs are also studied under the heading of stochastic optimal
control, where adaptive optimal control methods are most closely related to reinforcement
learning (e.g., Kumar, 1985; Kumar and Varaiya, 1986).
The theory of MDPs evolved from efforts to understand the problem of making sequences
of decisions under uncertainty, where each decision can depend on the previous decisions
and their outcomes. It is sometimes called the theory of multistage decision processes,
or sequential decision processes, and has roots in the statistical literature on sequential
sampling beginning with the papers by Thompson (1933, 1934) and Robbins (1952) that
we cited in Chapter 2 in connection with bandit problems (which are prototypical MDPs
if formulated as multiple-situation problems).
The earliest instance (that we are aware of) in which reinforcement learning was
discussed using the MDP formalism is Andreae’s (1969) description of a unified view of
learning machines. Witten and Corbin (1973) experimented with a reinforcement learning
system later analyzed by Witten (1977, 1976a) using the MDP formalism. Although
he did not explicitly mention MDPs, Werbos (1977) suggested approximate solution
methods for stochastic optimal control problems that are related to modern reinforcement
learning methods (see also Werbos, 1982, 1987, 1988, 1989, 1992). Although Werbos’s
ideas were not widely recognized at the time, they were prescient in emphasizing the
importance of approximately solving optimal control problems in a variety of domains,
including artificial intelligence. The most influential integration of reinforcement learning
and MDPs is due to Watkins (1989).
3.1 Our characterization of the dynamics of an MDP in terms of p(s0,r|s, a)is
slightly unusual. It is more common in the MDP literature to describe the
dynamics in terms of the state transition probabilities p(s0 |s, a) and expected
next rewards r(s, a). In reinforcement learning, however, we more often have
to refer to individual actual or sample rewards (rather than just their expected
values). Our notation also makes it plainer that St and Rt are in general jointly
determined, and thus must have the same time index. In teaching reinforcement
learning, we have found our notation to be more straightforward conceptually
and easier to understand.
For a good intuitive discussion of the system-theoretic concept of state, see
Minsky (1967).
The bioreactor example is based on the work of Ungar (1990) and Miller and
Williams (1992). The recycling robot example was inspired by the can-collecting
robot built by Jonathan Connell (1989). Kober and Peters (2012) present a
collection of robotics applications of reinforcement learning.
3.2 An explicit statement of the reward hypothesis was suggested by Michael Littman
(personal communication).
3.3–4 The terminology of episodic and continuing tasks is different from that usually
used in the MDP literature. In that literature it is common to distinguish
three types of tasks: (1) finite-horizon tasks, in which interaction terminates
after a particular fixed number of time steps; (2) indefinite-horizon tasks, in
which interaction can last arbitrarily long but must eventually terminate; and
(3) infinite-horizon tasks, in which interaction does not terminate. Our episodic
and continuing tasks are similar to indefinite-horizon and infinite-horizon tasks,
respectively, but we prefer to emphasize the difference in the nature of the
interaction. This difference seems more fundamental than the difference in the
objective functions emphasized by the usual terms. Often episodic tasks use
an indefinite-horizon objective function and continuing tasks an infinite-horizon
objective function, but we see this as a common coincidence rather than a
fundamental difference.
The pole-balancing example is from Michie and Chambers (1968) and Barto,
Sutton, and Anderson (1983).
3.5–6 Assigning value on the basis of what is good or bad in the long run has ancient
roots. In control theory, mapping states to numerical values representing the
long-term consequences of control decisions is a key part of optimal control theory,
which was developed in the 1950s by extending nineteenth century state-function
theories of classical mechanics (see, for example, Schultz and Melsa, 1967). In
describing how a computer could be programmed to play chess, Shannon (1950)
suggested using an evaluation function that took into account the long-term
advantages and disadvantages of chess positions.
Watkins’s (1989) Q-learning algorithm for estimating q∗ (Chapter 6) made action-
value functions an important part of reinforcement learning, and consequently
these functions are often called “Q-functions.” But the idea of an action-value
function is much older than this. Shannon (1950) suggested that a function
h(P, M) could be used by a chess-playing program to decide whether a move M
in position P is worth exploring. Michie’s (1961, 1963) MENACE system and
Michie and Chambers’s (1968) BOXES system can be understood as estimating
action-value functions. In classical physics, Hamilton’s principal function is
an action-value function; Newtonian dynamics are greedy with respect to this
function (e.g., Goldstein, 1957). Action-value functions also played a central role
in Denardo’s (1967) theoretical treatment of dynamic programming in terms of
contraction mappings.
The Bellman optimality equation (for v∗) was popularized by Richard Bellman
(1957a), who called it the “basic functional equation.” The counterpart of the
Bellman optimality equation for continuous time and state problems is known
as the Hamilton–Jacobi–Bellman equation (or often just the Hamilton–Jacobi
equation), indicating its roots in classical physics (e.g., Schultz and Melsa, 1967).
The golf example was suggested by Chris Watkins.

<!-- course-full-migration:rl-book:ch14 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 14 Psychology

In previous chapters we developed ideas for algorithms based on computational con-
siderations alone. In this chapter we look at some of these algorithms from another
perspective: the perspective of psychology and its study of how animals learn. The goals
of this chapter are, first, to discuss ways that reinforcement learning ideas and algorithms
correspond to what psychologists have discovered about animal learning, and second, to
explain the influence reinforcement learning is having on the study of animal learning.
The clear formalism provided by reinforcement learning that systemizes tasks, returns,
and algorithms is proving to be enormously useful in making sense of experimental data,
in suggesting new kinds of experiments, and in pointing to factors that may be critical to
manipulate and to measure. The idea of optimizing return over the long term that is
at the core of reinforcement learning is contributing to our understanding of otherwise
puzzling features of animal learning and behavior.
Some of the correspondences between reinforcement learning and psychological theories
are not surprising because the development of reinforcement learning drew inspiration
from psychological learning theories. However, as developed in this book, reinforcement
learning explores idealized situations from the perspective of an artificial intelligence
researcher or engineer, with the goal of solving computational problems with eγcient
algorithms, rather than to replicate or explain in detail how animals learn. As a result,
some of the correspondences we describe connect ideas that arose independently in their
respective fields. We believe these points of contact are specially meaningful because they
expose computational principles important to learning, whether it is learning by artificial
or by natural systems.
For the most part, we describe correspondences between reinforcement learning and
learning theories developed to explain how animals like rats, pigeons, and rabbits learn
in controlled laboratory experiments. Thousands of these experiments were conducted
throughout the 20th century, and many are still being conducted today. Although
sometimes dismissed as irrelevant to wider issues in psychology, these experiments probe
subtle properties of animal learning, often motivated by precise theoretical questions.
As psychology shifted its focus to more cognitive aspects of behavior, that is, to mental
processes such as thought and reasoning, animal learning experiments came to play
less of a role in psychology than they once did. But this experimentation led to the
discovery of learning principles that are elemental and widespread throughout the animal
kingdom, principles that should not be neglected in designing artificial learning systems.
In addition, as we shall see, some aspects of cognitive processing connect naturally to the
computational perspective provided by reinforcement learning.
This chapter’s final section includes references relevant to the connections we discuss as
well as to connections we neglect. We hope this chapter encourages readers to probe all
of these connections more deeply. Also included in this final section is a discussion of how
the terminology used in reinforcement learning relates to that of psychology. Many of
the terms and phrases used in reinforcement learning are borrowed from animal learning
theories, but the computational/engineering meanings of these terms and phrases do not
always coincide with their meanings in psychology.
#### 14.1 Prediction and Control

The algorithms we describe in this book fall into two broad categories: algorithms
for prediction and algorithms for control.1 These categories arise naturally in solution
methods for the reinforcement learning problem presented in Chapter 3. In many ways
these categories respectively correspond to categories of learning extensively studied
by psychologists: classical, or Pavlovian, conditioning and instrumental, or operant,
conditioning. These correspondences are not completely accidental because of psychology’s
influence on reinforcement learning, but they are nevertheless striking because they connect
ideas arising from different objectives.
The prediction algorithms presented in this book estimate quantities that depend
on how features of an agent’s environment are expected to unfold over the future. We
specifically focus on estimating the amount of reward an agent can expect to receive over
the future while it interacts with its environment. In this role, prediction algorithms are
policy evaluation algorithms, which are integral components of algorithms for improving
policies. But prediction algorithms are not limited to predicting future reward; they can
predict any feature of the environment (see, for example, Modayil, White, and Sutton,
2014). The correspondence between prediction algorithms and classical conditioning rests
on their common property of predicting upcoming stimuli, whether or not those stimuli
are rewarding (or punishing).
The situation in an instrumental, or operant, conditioning experiment is different.
Here, the experimental apparatus is set up so that an animal is given something it likes
(a reward) or something it dislikes (a penalty) depending on what the animal did. The
animal learns to increase its tendency to produce rewarded behavior and to decrease its
tendency to produce penalized behavior. The reinforcing stimulus is said to be contingent
on the animal’s behavior, whereas in classical conditioning it is not (although it is diγcult
to remove all behavior contingencies in a classical conditioning experiment). Instrumental
1What control means for us is different from what it typically means in animal learning theories; there
the environment controls the agent instead of the other way around. See our comments on terminology
at the end of this chapter.
conditioning experiments are like those that inspired Thorndike’s Law of Effect that
we briefly discuss in Chapter 1. Control is at the core of this form of learning, which
corresponds to the operation of reinforcement learning’s policy-improvement algorithms.
Thinking of classical conditioning in terms of prediction, and instrumental conditioning
in terms of control, is a starting point for connecting our computational view of rein-
forcement learning to animal learning, but in reality, the situation is more complicated
than this. There is more to classical conditioning than prediction; it also involves action,
and so is a mode of control, sometimes called Pavlovian control. Further, classical and
instrumental conditioning interact in interesting ways, with both sorts of learning likely
being engaged in most experimental situations. Despite these complications, aligning the
classical/instrumental distinction with the prediction/control distinction is a convenient
first approximation in connecting reinforcement learning to animal learning.
In psychology, the term reinforcement is used to describe learning in both classical and
instrumental conditioning. Originally referring only to the strengthening of a pattern of
behavior, it is frequently also used for the weakening of a pattern of behavior. A stimulus
considered to be the cause of the change in behavior is called a reinforcer, whether or
not it is contingent on the animal’s previous behavior. At the end of this chapter we
discuss this terminology in more detail and how it relates to terminology used in machine
learning.
#### 14.2 Classical Conditioning

While studying the activity of the digestive system, the celebrated Russian physiologist
Ivan Pavlov found that an animal’s innate responses to certain triggering stimuli can
come to be triggered by other stimuli that are quite unrelated to the inborn triggers. His
experimental subjects were dogs that had undergone minor surgery to allow the intensity
of their salivary reflex to be accurately measured. In one case he describes, the dog did
not salivate under most circumstances, but about 5 seconds after being presented with
food it produced about six drops of saliva over the next several seconds. After several
repetitions of presenting another stimulus, one not related to food, in this case the sound
of a metronome, shortly before the introduction of food, the dog salivated in response to
the sound of the metronome in the same way it did to the food. “The activity of the
salivary gland has thus been called into play by impulses of sound—a stimulus quite
alien to food” (Pavlov, 1927, p. 22). Summarizing the significance of this finding, Pavlov
wrote:
It is pretty evident that under natural conditions the normal animal must
respond not only to stimuli which themselves bring immediate benefit or
harm, but also to other physical or chemical agencies—waves of sound, light,
and the like—which in themselves only signal the approach of these stimuli;
though it is not the sight and sound of the beast of prey which is in itself
harmful to the smaller animal, but its teeth and claws. (Pavlov, 1927, p. 14)
Connecting new stimuli to innate reflexes in this way is now called classical, or Pavlovian,
conditioning. Pavlov (or more exactly, his translators) called inborn responses (e.g.,
salivation in his demonstration described above) “unconditioned responses” (URs), their
natural triggering stimuli (e.g., food) “unconditioned stimuli” (USs), and new responses
triggered by predictive stimuli (e.g., here also salivation) “conditioned responses” (CRs).
A stimulus that is initially neutral, meaning that it does not normally elicit strong
responses (e.g., the metronome sound), becomes a “conditioned stimulus” (CS) as the
animal learns that it predicts the US and so comes to produce a CR in response to the CS.
These terms are still used in describing classical conditioning experiments (though better
translations would have been “conditional” and “unconditional” instead of conditioned
and unconditioned). The US is called a reinforcer because it reinforces producing a CR
in response to the CS.
t
Trace Conditioning
Delay Conditioning
CS
US
CS
US
ISI
The arrangement of stimuli in two
common types of classical condition-
ing experiments is shown to the right.
In delay conditioning,theCSextends
throughout the interstimulus interval, or
ISI, which is the time interval between
the CS onset and the US onset (with
the CS ending when the US ends in a
common version shown here). In trace
conditioning, the US begins after the CS
ends, and the time interval between CS
offset and US onset is called the trace
interval.
The salivation of Pavlov’s dogs to the
sound of a metronome is just one exam-
ple of classical conditioning, which has
been intensively studied across many response systems of many species of animals. URs
are often preparatory in some way, like the salivation of Pavlov’s dog, or protective in
some way, like an eye blink in response to something irritating to the eye, or freezing
in response to seeing a predator. Experiencing the CS-US predictive relationship over
a series of trials causes the animal to learn that the CS predicts the US so that the
animal can respond to the CS with a CR that prepares the animal for, or protects it
from, the predicted US. Some CRs are similar to the UR but begin earlier and differ in
ways that increase their effectiveness. In one intensively studied type of experiment, for
example, a tone CS reliably predicts a puff of air (the US) to a rabbit’s eye, triggering a
UR consisting of the closure of a protective inner eyelid called the nictitating membrane.
After one or more trials, the tone comes to trigger a CR consisting of membrane closure
that begins before the air puff and eventually becomes timed so that peak closure occurs
just when the air puff is likely to occur. This CR, being initiated in anticipation of the
air puff and appropriately timed, offers better protection than simply initiating closure
as a reaction to the irritating US. The ability to act in anticipation of important events
by learning about predictive relationships among stimuli is so beneficial that it is widely
present across the animal kingdom.
##### 14.2.1 Blocking and Higher-order Conditioning

Many interesting properties of classical conditioning have been observed in experiments.
Beyond the anticipatory nature of CRs, two widely observed properties figured prominently
in the development of classical conditioning models: blocking and higher-order conditioning.
Blocking occurs when an animal fails to learn a CR when a potential CS is presented along
with another CS that had been used previously to condition the animal to produce that
CR. For example, in the first stage of a blocking experiment involving rabbit nictitating
membrane conditioning, a rabbit is first conditioned with a tone CS and an air puff US
to produce the CR of closing its nictitating membrane in anticipation of the air puff. The
experiment’s second stage consists of additional trials in which a second stimulus, say
a light, is added to the tone to form a compound tone/light CS followed by the same
air puff US. In the experiment’s third phase, the second stimulus alone—the light—is
presented to the rabbit to see if the rabbit has learned to respond to it with a CR. It
turns out that the rabbit produces very few, or no, CRs in response to the light: learning
to the light had been blocked by the previous learning to the tone.2 Blocking results like
this challenged the idea that conditioning depends only on simple temporal contiguity,
that is, that a necessary and suγcient condition for conditioning is that a US frequently
follows a CS closely in time. In the next section we describe the Rescorla–Wagner model
(Rescorla and Wagner, 1972) that offered an influential explanation for blocking.
Higher-order conditioning occurs when a previously-conditioned CS acts as a US
in conditioning another initially neutral stimulus. Pavlov described an experiment in
which his assistant first conditioned a dog to salivate to the sound of a metronome that
predicted a food US, as described above. After this stage of conditioning, a number of
trials were conducted in which a black square, to which the dog was initially indifferent,
was placed in the dog’s line of vision followed by the sound of the metronome—and
this was not followed by food. In just ten trials, the dog began to salivate merely upon
seeing the black square, despite the fact that the sight of it had never been followed by
food. The sound of the metronome itself acted as a US in conditioning a salivation CR
to the black square CS. This was second-order conditioning. If the black square had
been used as a US to establish salivation CRs to another otherwise neutral CS, it would
have been third-order conditioning, and so on. Higher-order conditioning is diγcult to
demonstrate, especially above the second order, in part because a higher-order reinforcer
loses its reinforcing value due to not being repeatedly followed by the original US during
higher-order conditioning trials. But under the right conditions, such as intermixing
first-order trials with higher-order trials or by providing a general energizing stimulus,
higher-order conditioning beyond the second order can be demonstrated. As we describe
below, the TD model of classical conditioning uses the bootstrapping idea that is central
to our approach to extend the Rescorla–Wagner model’s account of blocking to include
both the anticipatory nature of CRs and higher-order conditioning.
2Comparison with a control group is necessary to show that the previous conditioning to the tone is
responsible for blocking learning to the light. This is done by trials with the tone/light CS but with no
prior conditioning to the tone. Learning to the light in this case is unimpaired. Moore and Schmajuk
(2008) give a full account of this procedure.
Higher-order instrumental conditioning occurs as well. In this case, a stimulus that
consistently predicts primary reinforcement becomes a reinforcer itself, where reinforce-
ment is primary if its rewarding or penalizing quality has been built into the animal by
evolution. The predicting stimulus becomes a secondary reinforcer, or more generally, a
higher-order or conditioned reinforcer —the latter being a better term when the predicted
reinforcing stimulus is itself a secondary, or an even higher-order, reinforcer. A condi-
tioned reinforcer delivers conditioned reinforcement: conditioned reward or conditioned
penalty. Conditioned reinforcement acts like primary reinforcement in increasing an
animal’s tendency to produce behavior that leads to conditioned reward, and to decrease
an animal’s tendency to produce behavior that leads to conditioned penalty. (See our
comments at the end of this chapter that explain how our terminology sometimes differs,
as it does here, from terminology used in psychology.)
Conditioned reinforcement is a key phenomenon that explains, for instance, why we
work for the conditioned reinforcer money, whose worth derives solely from what is
predicted by having it. In actor–critic methods described in Section 13.5 (and discussed
in the context of neuroscience in Sections 15.7 and 15.8), the critic uses a TD method
to evaluate the actor’s policy, and its value estimates provide conditioned reinforcement
to the actor, allowing the actor to improve its policy. This analog of higher-order
instrumental conditioning helps address the credit-assignment problem mentioned in
Section 1.7 because the critic gives moment-by-moment reinforcement to the actor when
the primary reward signal is delayed. We discuss this more below in Section 14.4.
##### 14.2.2 The Rescorla–Wagner Model

Rescorla and Wagner created their model mainly to account for blocking. The core
idea of the Rescorla–Wagner model is that an animal only learns when events violate
its expectations, in other words, only when the animal is surprised (although without
necessarily implying any conscious expectation or emotion). We first present Rescorla and
Wagner’s model using their terminology and notation before shifting to the terminology
and notation we use to describe the TD model.
Here is how Rescorla and Wagner described their model. The model adjusts the
“associative strength” of each component stimulus of a compound CS, which is a number
representing how strongly or reliably that component is predictive of a US. When
a compound CS consisting of several component stimuli is presented in a classical
conditioning trial, the associative strength of each component stimulus changes in a way
that depends on an associative strength associated with the entire stimulus compound,
called the “aggregate associative strength,” and not just on the associative strength of
each component itself.
Rescorla and Wagner considered a compound CS AX, consisting of component stimuli
A and X, where the animal may have already experienced stimulus A, and stimulus X
might be new to the animal. Let VA, VX, and VAX respectively denote the associative
strengths of stimuli A, X, and the compound AX. Suppose that on a trial the compound
CS AX is followed by a US, which we label stimulus Y. Then the associative strengths of
the stimulus components change according to these expressions:
γVA = ffAγY(RY γVAX)
γVX = ffXγY(RY γVAX),
where ffAγY and ffXγY are the step-size parameters, which depend on the identities of
the CS components and the US, and RY is the asymptotic level of associative strength
that the US Y can support. (Rescorla and Wagner used γ here instead of R,butwe
use R to avoid confusion with our use of γ and because we usually think of this as the
magnitude of a reward signal, with the caveat that the US in classical conditioning is not
necessarily rewarding or penalizing.) A key assumption of the model is that the aggregate
associative strength VAX is equal to VA + VX. The associative strengths as changed by
these γs become the associative strengths at the beginning of the next trial.
To be complete, the model needs a response-generation mechanism, which is a way
of mapping values of V s to CRs. Because this mapping would depend on details of
the experimental situation, Rescorla and Wagner did not specify a mapping but simply
assumed that larger V s would produce stronger or more likely CRs, and that negative
V s would mean that there would be no CRs.
The Rescorla–Wagner model accounts for the acquisition of CRs in a way that explains
blocking. As long as the aggregate associative strength, VAX, of the stimulus compound
is below the asymptotic level of associative strength, RY, that the US Y can support, the
prediction error RY γVAX is positive. This means that over successive trials the associative
strengths VA and VX of the component stimuli increase until the aggregate associative
strength VAX equals RY, at which point the associative strengths stop changing (unless the
US changes). When a new component is added to a compound CS to which the animal has
already been conditioned, further conditioning with the augmented compound produces
little or no increase in the associative strength of the added CS component because the
error has already been reduced to zero, or to a low value. The occurrence of the US is
already predicted nearly perfectly, so little or no error—or surprise—is introduced by the
new CS component. Prior learning blocks learning to the new component.
To transition from Rescorla and Wagner’s model to the TD model of classical condi-
tioning (which we just call the TD model), we first recast their model in terms of the
concepts that we are using throughout this book. Specifically, we match the notation
we use for learning with linear function approximation (Section 9.4), and we think of
the conditioning process as one of learning to predict the “magnitude of the US” on a
trial on the basis of the compound CS presented on that trial, where the magnitude of
a US Y is the RY of the Rescorla–Wagner model as given above. We also introduce
states. Because the Rescorla–Wagner model is a trial-level model, meaning that it deals
with how associative strengths change from trial to trial without considering any details
about what happens within and between trials, we do not have to consider how states
change during a trial until we present the full TD model in the following section. Instead,
here we simply think of a state as a way of labeling a trial in terms of the collection of
component CSs that are present on the trial.
Therefore, assume that trial-type, or state, s is described by a real-valued vector of
features x(s)=(x1(s),x2(s),...,xd(s))> where xi(s)=1ifCSi,theith component of a
compound CS, is present on the trial and 0 otherwise. Then if the d-dimensional vector
of associative strengths is w, the aggregate associative strength for trial-type s is
^v(s,w)=w>x(s). (14.1)
This corresponds to a value estimate in reinforcement learning, and we think of it as the
US prediction.
Now temporally let t denote the number of a complete trial and not its usual meaning
as a time step (we revert to t’s usual meaning when we extend this to the TD model
below), and assume that St is the state corresponding to trial t. Conditioning trial t
updates the associative strength vector wt to wt+1 as follows:
wt+1 = wt + ffγt x(St), (14.2)
where ff is the step-size parameter, and—because here we are describing the Rescorla–
Wagner model—γt is the prediction error
γt = Rt γ^v(St,wt). (14.3)
Rt is the target of the prediction on trial t, that is, the magnitude of the US, or in Rescorla
and Wagner’s terms, the associative strength that the US on the trial can support. Note
that because of the factor x(St) in (14.2), only the associative strengths of CS components
present on a trial are adjusted as a result of that trial. You can think of the prediction
error as a measure of surprise, and the aggregate associative strength as the animal’s
expectation that is violated when it does not match the target US magnitude.
From the perspective of machine learning, the Rescorla–Wagner model is an error-
correction supervised learning rule. It is essentially the same as the Least Mean Square
(LMS), or Widrow-Hoff, learning rule (Widrow and Hoff, 1960) that finds the weights—
here the associative strengths—that make the average of the squares of all the errors as
close to zero as possible. It is a “curve-fitting,” or regression, algorithm that is widely
used in engineering and scientific applications (see Section 9.4).3
The Rescorla–Wagner model was very influential in the history of animal learning
theory because it showed that a “mechanistic” theory could account for the main facts
about blocking without resorting to more complex cognitive theories involving, for
example, an animal’s explicit recognition that another stimulus component had been
added and then scanning its short-term memory backward to reassess the predictive
relationships involving the US. The Rescorla–Wagner model showed how traditional
contiguity theories of conditioning—that temporal contiguity of stimuli was a necessary
and suγcient condition for learning—could be adjusted in a simple way to account for
blocking (Moore and Schmajuk, 2008).
The Rescorla–Wagner model provides a simple account of blocking and some other
features of classical conditioning, but it is not a complete or perfect model of classical
3The only differences between the LMS rule and the Rescorla–Wagner model are that for LMS the
input vectors xt can have any real numbers as components, and—at least in the simplest version of the
LMS rule—the step-size parameter ff does not depend on the input vector or the identity of the stimulus
setting the prediction target.
conditioning. Different ideas account for a variety of other observed effects, and progress
is still being made toward understanding the many subtleties of classical conditioning.
The TD model, which we describe next, though also not a complete or perfect model
model of classical conditioning, extends the Rescorla–Wagner model to address how
within-trial and between-trial timing relationships among stimuli can influence learning
and how higher-order conditioning might arise.
##### 14.2.3 The TD Model

The TD model is a real-time model, as opposed to a trial-level model like the Rescorla–
Wagner model. A single step t in the Rescorla–Wagner model represents an entire
conditioning trial. The model does not apply to details about what happens during the
time a trial is taking place, or what might happen between trials. Within each trial an
animal might experience various stimuli whose onsets occur at particular times and that
have particular durations. These timing relationships strongly influence learning. The
Rescorla–Wagner model also does not include a mechanism for higher-order conditioning,
whereas for the TD model, higher-order conditioning is a natural consequence of the
bootstrapping idea that is at the base of TD algorithms.
To describe the TD model we begin with the formulation of the Rescorla–Wagner
model above, but t now labels time steps within or between trials instead of complete
trials. Think of the time between t and t + 1 as a small time interval, say .01 second, and
think of a trial as a sequences of states, one associated with each time step, where the
state at step t now represents details of how stimuli are represented at t instead of just
a label for the CS components present on a trial. In fact, we can completely abandon
the idea of trials. From the point of view of the animal, a trial is just a fragment of its
continuing experience interacting with its world. Following our usual view of an agent
interacting with its environment, imagine that the animal is experiencing an endless
sequence of states s, each represented by a feature vector x(s). That said, it is still often
convenient to refer to trials as fragments of time during which patterns of stimuli repeat
in an experiment.
State features are not restricted to describing the external stimuli that an animal
experiences; they can describe neural activity patterns that external stimuli produce in
an animal’s brain, and these patterns can be history-dependent, meaning that they can
be persistent patterns produced by sequences of external stimuli. Of course, we do not
know exactly what these neural activity patterns are, but a real-time model like the TD
model allows one to explore the consequences on learning of different hypotheses about
the internal representations of external stimuli. For these reasons, the TD model does
not commit to any particular state representation. In addition, because the TD model
includes discounting and eligibility traces that span time intervals between stimuli, the
model also makes it possible to explore how discounting and eligibility traces interact with
stimulus representations in making predictions about the results of classical conditioning
experiments.
Below we describe some of the state representations that have been used with the
TD model and some of their implications, but for the moment we stay agnostic about
the representation and just assume that each state s is represented by a feature vector
x(s)=(x1(s),x2(s),...,xn(s))>. Then the aggregate associative strength corresponding
to a state s is given by (14.1), the same as for the Rescorla-Wagner model, but the TD
model updates the associative strength vector, w,differently. Witht now labeling a time
step instead of a complete trial, the TD model governs learning according to this update:
wt+1 = wt + ffγt zt, (14.4)
which replaces xt(St) in the Rescorla–Wagner update (14.2) with zt, a vector of eligibility
traces, and instead of the γt of (14.3), here γt is a TD error:
γt = Rt+1 + γ^v(St+1,wt) γ^v(St,wt), (14.5)
where γ is a discount factor (between 0 and 1), Rt is the prediction target at time t, and
^v(St+1,wt) and ^v(St,wt) are aggregate associative strengths at t + 1 and t as defined by
(14.1).
Each component i of the eligibility-trace vector zt increments or decrements according
to the component xi(St) of the feature vector x(St), and otherwise decays with a rate
determined by γγ:
zt = γγztγ1 + x(St). (14.6)
Here γ is the usual eligibility trace decay parameter.
Note that if γ = 0, the TD model reduces to the Rescorla–Wagner model with the
exceptions that: the meaning of t is different in each case (a trial number for the
Rescorla–Wagner model and a time step for the TD model), and in the TD model there
is a one-time-step lead in the prediction target R. The TD model is equivalent to the
backward view of the semi-gradient TD(γ) algorithm with linear function approximation
(Chapter 12), except that Rt in the model does not have to be a reward signal as it does
when the TD algorithm is used to learn a value function for policy-improvement.
##### 14.2.4 TD Model Simulations

Real-time conditioning models like the TD model are interesting primarily because they
make predictions for a wide range of situations that cannot be represented by trial-level
models. These situations involve the timing and durations of conditionable stimuli, the
timing of these stimuli in relation to the timing of the US, and the timing and shapes
of CRs. For example, the US generally must begin after the onset of a neutral stimulus
for conditioning to occur, with the rate and effectiveness of learning depending on the
inter-stimulus interval, or ISI, the interval between the onsets of the CS and the US. When
CRs appear, they generally begin before the appearance of the US and their temporal
profiles change during learning. In conditioning with compound CSs, the component
stimuli of the compound CSs may not all begin and end at the same time, sometimes
forming what is called a serial compound in which the component stimuli occur in a
sequence over time. Timing considerations like these make it important to consider how
PresenceComplete Serial Compound
Stimulus 
Representation
Microstimuli
CS
US
Figure 14.1: Three stimulus representations (in columns) sometimes used with the TD model.
Each row represents one element of the stimulus representation. The three representations vary
along a temporal generalization gradient, with no generalization between nearby time points in
the complete serial compound (left column) and complete generalization between nearby time
points in the presence representation (right column). The microstimulus representation occupies
a middle ground. The degree of temporal generalization determines the temporal granularity
with which US predictions are learned. Adapted with minor changes from Learning & Behavior,
Evaluating the TD Model of Classical Conditioning, volume 40, 2012, p. 311, E. A. Ludvig, R. S.
Sutton, E. J. Kehoe. With permission of Springer.
stimuli are represented, how these representations unfold over time during and between
trials, and how they interact with discounting and eligibility traces.
Figure 14.1 shows three of the stimulus representations that have been used in exploring
the behavior of the TD model: the complete serial compound (CSC), the microstimulus
(MS), and the presence representations (Ludvig, Sutton, and Kehoe, 2012). These
representations differ in the degree to which they force generalization among nearby time
points during which a stimulus is present.
The simplest of the representations shown in Figure 14.1 is the presence representation
in the figure’s right column. This representation has a single feature for each component
CS present on a trial, where the feature has value 1 whenever that component is present,
and 0 otherwise.4 The presence representation is not a realistic hypothesis about how
stimuli are represented in an animal’s brain, but as we describe below, the TD model
with this representation can produce many of the timing phenomena seen in classical
conditioning.
4In our formalism, there is a different state, St,foreachtimestept during a trial, and for a trial
in which a compound CS consists of n component CSs of various durations occurring at various times
throughout the trial, there is a feature, xi,foreachcomponentCSi, i =1,...,n,wherexi(St)=1for
all times t when the CSi is present, and equals zero otherwise.
For the CSC representation (left column of Figure 14.1), the onset of each external
stimulus initiates a sequence of precisely-timed short-duration internal signals that
continues until the external stimulus ends.5 This is like assuming the animal’s nervous
system has a clock that keeps precise track of time during stimulus presentations; it is
what engineers call a “tapped delay line.” Like the presence representation, the CSC
representation is unrealistic as a hypothesis about how the brain internally represents
stimuli, but Ludvig et al. (2012) call it a “useful fiction” because it can reveal details of
how the TD model works when relatively unconstrained by the stimulus representation.
The CSC representation is also used in most TD models of dopamine-producing neurons
in the brain, a topic we take up in Chapter 15. The CSC representation is often viewed
as an essential part of the TD model, although this view is mistaken.
The MS representation (center column of Figure 14.1) is like the CSC representation
in that each external stimulus initiates a cascade of internal stimuli, but in this case the
internal stimuli—the microstimuli—are not of such limited and non-overlapping form;
they are extended over time and overlap. As time elapses from stimulus onset, different
sets of microstimuli become more or less active, and each subsequent microstimulus
becomes progressively wider in time and reaches a lower maximal level. Of course, there
are many MS representations depending on the nature of the microstimuli, and a number
of examples of MS representations have been studied in the literature, in some cases along
with proposals for how an animal’s brain might generate them (see the Bibliographic and
Historical Comments at the end of this chapter). MS representations are more realistic
than the presence or CSC representations as hypotheses about neural representations of
stimuli, and they allow the behavior of the TD model to be related to a broader collection
of phenomena observed in animal experiments. In particular, by assuming that cascades
of microstimuli are initiated by USs as well as by CSs, and by studying the significant
effects on learning of interactions between microstimuli, eligibility traces, and discounting,
the TD model is helping to frame hypotheses to account for many of the subtle phenomena
of classical conditioning and how an animal’s brain might produce them. We say more
about this below, particularly in Chapter 15 where we discuss reinforcement learning and
neuroscience.
Even with the simple presence representation, however, the TD model produces all the
basic properties of classical conditioning that are accounted for by the Rescorla–Wagner
model, plus features of conditioning that are beyond the scope of trial-level models. For
example, as we have already mentioned, a conspicuous feature of classical conditioning is
that the US generally must begin after the onset of a neutral stimulus for conditioning
to occur, and that after conditioning, the CR begins before the appearance of the US.
In other words, conditioning generally requires a positive ISI, and the CR generally
anticipates the US. How the strength of conditioning (e.g., the percentage of CRs elicited
by a CS) depends on the ISI varies substantially across species and response systems, but
it typically has the following properties: it is negligible for a zero or negative ISI, i.e., when
5In our formalism, for each CS component CSi present on a trial, and for each time step t during a
trial, there is a separate feature xt i ,wherext i (St0 )=1ift = t0 for any t0 at which CSi is present, and
equals 0 otherwise. This is different from the CSC representation in Sutton and Barto (1990) in which
there are the same distinct features for each time step but no reference to external stimuli; hence the
name complete serial compound.
the US onset occurs simultaneously with, or earlier than, the CS onset (although research
has found that associative strengths sometimes increase slightly or become negative with
negative ISIs); it increases to a maximum at a positive ISI where conditioning is most
effective; and it then decreases to zero after an interval that varies widely with response
systems. The precise shape of this dependency for the TD model depends on the values
of its parameters and details of the stimulus representation, but these basic features of
ISI-dependency are core properties of the TD model.
Facilitation of remote associations in the TD model
One of the theoretical issues arising
with serial-compound conditioning, that
is, conditioning with a compound CS
whose components occur in a sequence,
concerns the facilitation of remote asso-
ciations. It has been found that if the
empty trace interval between a first CS
(CSA) and the US is filled with a second
CS (CSB) to form a serial-compound
stimulus, then conditioning to CSA is
facilitated. Shown to the right is the
behavior of the TD model with the pres-
ence representation in a simulation of
such an experiment whose timing details
are shown above. Consistent with the
experimental results (Kehoe, 1982), the
model shows facilitation of both the rate
of conditioning and the asymptotic level
of conditioning of the first CS due to the
presence of the second CS.
wCSB
The Egger-Miller effect in the TD model
A well-known demonstration of the
effects on conditioning of temporal re-
lationships among stimuli within a trial
is an experiment by Egger and Miller
(1962) that involved two overlapping
CSs in a delay configuration as shown
to the right (top). Although CSB was
in a better temporal relationship with
the US, the presence of CSA substan-
tially reduced conditioning to CSB as
compared to controls in which CSA was
absent. Directly to the right is shown
the same result being generated by the
TD model in a simulation of this exper-
iment with the presence representation.
The TD model accounts for blocking
because it is an error-correcting learning
rule like the Rescorla–Wagner model. Beyond accounting for basic blocking results,
however, the TD model predicts (with the presence representation and more complex
representations as well) that blocking is reversed if the blocked stimulus is moved earlier
wCSB
Figure 14.2: Temporal primacy overriding
blocking in the TD model.
in time (like CSA in the diagram to the
right) so that its onset occurs before the
onset of the blocking stimulus. This feature
of the TD model’s behavior deserves atten-
tion because it had not been observed at
the time of the model’s introduction. Recall
that in blocking, if an animal has already
learned that one CS predicts a US, then
learning that a newly-added second CS also
predicts the US is much reduced, i.e., is
blocked. But if the newly-added second CS
begins earlier than the pretrained CS, then—
according to the TD model—learning to the
newly-added CS is not blocked. In fact, as
training continues and the newly-added CS
gains associative strength, the pretrained
CS loses associative strength. The behavior
of the TD model under these conditions
is shown in the lower part of Figure 14.2.
This simulation experiment differed from the Egger-Miller experiment (bottom of the
preceding page) in that the shorter CS with the later onset was given prior training
until it was fully associated with the US. This surprising prediction led Kehoe, Schreurs,
and Graham (1987) to conduct the experiment using the well-studied rabbit nictitating
membrane preparation. Their results confirmed the model’s prediction, and they noted
that non-TD models have considerable diγculty explaining their data.
With the TD model, an earlier predictive stimulus takes precedence over a later
predictive stimulus because, like all the prediction methods described in this book, the
TD model is based on the backing-up or bootstrapping idea: updates to associative
strengths shift the strengths at a particular state toward the strength at later states.
Another consequence of bootstrapping is that the TD model provides an account of higher-
order conditioning, a feature of classical conditioning that is beyond the scope of the
Rescorla-Wagner and similar models. As we described above, higher-order conditioning
is the phenomenon in which a previously-conditioned CS can act as a US in conditioning
another initially neutral stimulus. Figure 14.3 shows the behavior of the TD model (again
with the presence representation) in a higher-order conditioning experiment—in this case
it is second-order conditioning. In the first phase (not shown in the figure), CSB is trained
to predict a US so that its associative strength increases, here to 1.65. In the second
phase, CSA is paired with CSB in the absence of the US, in the sequential arrangement
shown at the top of the figure. CSA acquires associative strength even though it is never
paired with the US. With continued training, CSA’s associative strength reaches a peak
and then decreases because the associative strength of CSB, the secondary reinforcer,
decreases so that it loses its ability to provide secondary reinforcement. CSB’s associative
w
w
Figure 14.3: Second-order conditioning with
the TD model.
strength decreases because the US does not
occur in these higher-order conditioning tri-
als. These are extinction trials for CSB
because its predictive relationship to the
US is disrupted so that its ability to act as
a reinforcer decreases. This same pattern
is seen in animal experiments. This extinc-
tion of conditioned reinforcement in higher-
order conditioning trials makes it diγcult
to demonstrate higher-order conditioning
unless the original predictive relationships
are periodically refreshed by occasionally
inserting first-order trials.
The TD model produces an analog of
second- and higher-order conditioning be-
cause γ^v(St+1,wt) γ^v(St,wt) appears in
the TD error γt (14.5). Due to the first
phase of learning, γ^v(St+1,wt)maydiffer
from ^v(St,wt), making γt non-zero (a temporal difference). This difference has the same
status as Rt+1 in (14.5), implying that as far as learning is concerned there is no difference
between a temporal difference and the occurrence of a US. In fact, this feature of the
TD algorithm is one of the major reasons for its development, which we now understand
through its connection to dynamic programming as described in Chapter 6. Bootstrapping
values is intimately related to second-order, and higher-order, conditioning.
In the examples of the TD model’s behavior described above, we examined only the
changes in the associative strengths of the CS components; we did not look at what
the model predicts about properties of an animal’s conditioned responses (CRs): their
timing, shape, and how they develop over conditioning trials. These properties depend
on the species, the response system being observed, and parameters of the conditioning
trials, but in many experiments with different animals and different response systems, the
magnitude of the CR, or the probability of a CR, increases as the expected time of the
US approaches. For example, in classical conditioning of a rabbit’s nictitating membrane
response that we mentioned above, over conditioning trials the delay from CS onset to
when the nictitating membrane begins to move across the eye decreases over trials, and
the amplitude of this anticipatory closure gradually increases over the interval between
the CS and the US until the membrane reaches maximal closure at the expected time of
the US. The timing and shape of this CR is critical to its adaptive significance—covering
the eye too early reduces vision (even though the nictitating membrane is translucent),
while covering it too late is of little protective value. Capturing CR features like these is
challenging for models of classical conditioning.
The TD model does not include as part of its definition any mechanism for translat-
ing the time course of the US prediction, ^v(St,wt), into a profile that can be compared
with the properties of an animal’s CR. The simplest choice is to let the time course of
a simulated CR equal the time course of the US prediction. In this case, features of
simulated CRs and how they change over trials depend only on the stimulus representation
chosen and the values of the model’s parameters ff, γ, and γ.
Figure 14.4 shows the time courses of US predictions at different points during learning
with the three representations shown in Figure 14.1. For these simulations the US
occurred 25 time steps after the onset of the CS, and ff = .05, γ = .95 and γ = .97.
With the CSC representation (Figure 14.4 left), the curve of the US prediction formed
by the TD model increases exponentially throughout the interval between the CS and
the US until it reaches a maximum exactly when the US occurs (at time step 25). This
exponential increase is the result of discounting in the TD model learning rule. With the
presence representation (Figure 14.4 middle), the US prediction is nearly constant while
the stimulus is present because there is only one weight, or associative strength, to be
learned for each stimulus. Consequently, the TD model with the presence representation
cannot recreate many features of CR timing. With an MS representation (Figure 14.4
right), the development of the TD model’s US prediction is more complicated. After 200
trials the prediction’s profile is a reasonable approximation of the US prediction curve
produced with the CSC representation.
^v ^v ^v
Figure 14.4: Time course of US prediction over the course of acquisition for the TD model
with three different stimulus representations. Left: With the complete serial compound (CSC),
the US prediction increases exponentially through the interval, peaking at the time of the US.
At asymptote (trial 200), the US prediction peaks at the US intensity (1 in these simulations).
Middle: With the presence representation, the US prediction converges to an almost constant
level. This constant level is determined by the US intensity and the length of the CS–US interval.
Right: With the microstimulus representation, at asymptote, the TD model approximates the
exponentially increasing time course depicted with the CSC through a linear combination of the
different microstimuli. Adapted with minor changes from Learning & Behavior,Evaluatingthe
TD Model of Classical Conditioning, volume 40, 2012, E. A. Ludvig, R. S. Sutton, E. J. Kehoe.
With permission of Springer.
The US prediction curves shown in Figure 14.4 were not intended to precisely match
profiles of CRs as they develop during conditioning in any particular animal experiment,
but they illustrate the strong influence that the stimulus representation has on predictions
derived from the TD model. Further, although we can only mention it here, how the
stimulus representation interacts with discounting and eligibility traces is important
in determining properties of the US prediction profiles produced by the TD model.
Another dimension beyond what we can discuss here is the influence of different response-
generation mechanisms that translate US predictions into CR profiles; the profiles shown
in Figure 14.4 are “raw” US prediction profiles. Even without any special assumption
about how an animal’s brain might produce overt responses from US predictions, however,
the profiles in Figure 14.4 for the CSC and MS representations increase as the time of the
US approaches and reach a maximum at the time of the US, as is seen in many animal
conditioning experiments.
The TD model, when combined with particular stimulus representations and response-
generation mechanisms, is able to account for a surprisingly wide range of phenomena
observed in animal classical conditioning experiments, but it is far from being a perfect
model. To generate other details of classical conditioning the model needs to be extended,
perhaps by adding model-based elements and mechanisms for adaptively altering some of
its parameters. Other approaches to modeling classical conditioning depart significantly
from the Rescorla–Wagner-style error-correction process. Bayesian models, for example,
work within a probabilistic framework in which experience revises probability estimates.
All of these models usefully contribute to our understanding of classical conditioning.
Perhaps the most notable feature of the TD model is that it is based on a theory—the
theory we have described in this book—that suggests an account of what an animal’s
nervous system is trying to do while undergoing conditioning: it is trying to form accurate
long-term predictions, consistent with the limitations imposed by the way stimuli are
represented and how the nervous system works. In other words, it suggests a normative
account of classical conditioning in which long-term, instead of immediate, prediction is a
key feature.
The development of the TD model of classical conditioning is one instance in which the
explicit goal was to model some of the details of animal learning behavior. In addition to
its standing as an algorithm, then, TD learning is also the basis of this model of aspects
of biological learning. As we discuss in Chapter 15, TD learning has also turned out
to underlie an influential model of the activity of neurons that produce dopamine, a
chemical in the brain of mammals that is deeply involved in reward processing. These
are instances in which reinforcement learning theory makes detailed contact with animal
behavioral and neural data.
We now turn to considering correspondences between reinforcement learning and animal
behavior in instrumental conditioning experiments, the other major type of laboratory
experiment studied by animal learning psychologists.
#### 14.3 Instrumental Conditioning

In instrumental conditioning experiments learning depends on the consequences of be-
havior: the delivery of a reinforcing stimulus is contingent on what the animal does.
In classical conditioning experiments, in contrast, the reinforcing stimulus—the US—is
delivered independently of the animal’s behavior. Instrumental conditioning is usually
considered to be the same as operant conditioning, the term B. F. Skinner (1938, 1963)
introduced for experiments with behavior-contingent reinforcement, though the experi-
ments and theories of those who use these two terms differ in a number of ways, some of
which we touch on below. We will exclusively use the term instrumental conditioning for
experiments in which reinforcement is contingent upon behavior. The roots of instrumen-
tal conditioning go back to experiments performed by the American psychologist Edward
Thorndike one hundred years before publication of the first edition of this book.
One of Thorndike’s puzzle boxes.
Reprinted from Thorndike, Animal Intelligence: An
Experimental Study of the Associative Processes in
Animals, The Psychological Review, Series of Mono-
graph Supplements II(4), Macmillan, New York, 1898.
Thorndike observed the behavior of cats
when they were placed in “puzzle boxes,”
such as the one at the right, from which
they could escape by appropriate actions.
For example, a cat could open the door
of one box by performing a sequence of
three separate actions: depressing a plat-
form at the back of the box, pulling a string
by clawing at it, and pushing a bar up or
down. When first placed in a puzzle box,
with food visible outside, all but a few of
Thorndike’s cats displayed “evident signs
of discomfort” and extraordinarily vigorous
activity “to strive instinctively to escape
from confinement” (Thorndike, 1898).
In experiments with different cats and
boxes with different escape mechanisms, Thorndike recorded the amounts of time each
cat took to escape over multiple experiences in each box. He observed that the time
almost invariably decreased with successive experiences, for example, from 300 seconds
to 6 or 7 seconds. He described cats’ behavior in a puzzle box like this:
The cat that is clawing all over the box in her impulsive struggle will probably
claw the string or loop or button so as to open the door. And gradually all the
other non-successful impulses will be stamped out and the particular impulse
leading to the successful act will be stamped in by the resulting pleasure,
until, after many trials, the cat will, when put in the box, immediately claw
the button or loop in a definite way. (Thorndike 1898, p. 13)
These and other experiments (some with dogs, chicks, monkeys, and even fish) led
Thorndike to formulate a number of “laws” of learning, the most influential being the
Law of Effect. This law describes what is generally known as learning by trial and
error. As we mentioned in Chapter 1, many aspects of the Law of Effect have generated
controversy, and its details have been modified over the years. Still the law—in one form
or another—expresses an enduring principle of learning.
Essential features of reinforcement learning algorithms correspond to features of animal
learning described by the Law of Effect. First, reinforcement learning algorithms are
selectional, meaning that they try alternatives and select among them by comparing their
consequences. Second, reinforcement learning algorithms are associative, meaning that
the alternatives found by selection are associated with particular situations, or states,
to form the agent’s policy. Like learning described by the Law of Effect, reinforcement
learning is not just the process of finding actions that produce a lot of reward, but also
of connecting these actions to situations or states. Thorndike used the phrase learning
by “selecting and connecting” (Hilgard, 1956). Natural selection in evolution is a prime
example of a selectional process, but it is not associative (at least as it is commonly
understood); supervised learning is associative, but it is not selectional because it relies
on instructions that directly tell the agent how to change its behavior.
In computational terms, the Law of Effect describes an elementary way of combining
search and memory: search in the form of trying and selecting among many actions
in each situation, and memory in the form of associations linking situations with the
actions found—so far—to work best in those situations. Search and memory are essential
components of all reinforcement learning algorithms, whether memory takes the form of
an agent’s policy, value function, or environment model.
A reinforcement learning algorithm’s need to search means that it has to explore in
some way. Animals clearly explore as well, and early animal learning researchers disagreed
about the degree of guidance an animal uses in selecting its actions in situations like
Thorndike’s puzzle boxes. Are actions the result of “absolutely random, blind groping”
(Woodworth, 1938, p. 777), or is there some degree of guidance, either from prior learning,
reasoning, or other means? Although some thinkers, including Thorndike, seem to have
taken the former position, others favored more deliberate exploration. Reinforcement
learning algorithms allow wide latitude for how much guidance an agent can employ in
selecting actions. The forms of exploration we have used in the algorithms presented
in this book, such as "-greedy and upper-confidence-bound action selection, are merely
among the simplest. More sophisticated methods are possible, with the only stipulation
being that there has to be some form of exploration for the algorithms to work effectively.
The feature of our treatment of reinforcement learning allowing the set of actions
available at any time to depend on the environment’s current state echoes something
Thorndike observed in his cats’ puzzle-box behaviors. The cats selected actions from
those that they instinctively perform in their current situation, which Thorndike called
their “instinctual impulses.” First placed in a puzzle box, a cat instinctively scratches,
claws, and bites with great energy: a cat’s instinctual responses to finding itself in a
confined space. Successful actions are selected from these and not from every possible
action or activity. This is like the feature of our formalism where the action selected
from a state s belongs to a set of admissible actions, A(s). Specifying these sets is an
important aspect of reinforcement learning because it can radically simplify learning.
They are like an animal’s instinctual impulses. On the other hand, Thorndike’s cats might
have been exploring according to an instinctual context-specific ordering over actions
rather than by just selecting from a set of instinctual impulses. This is another way to
make reinforcement learning easier.
Among the most prominent animal learning researchers influenced by the Law of Effect
were Clark Hull (e.g., Hull, 1943) and B. F. Skinner (e.g., Skinner, 1938). At the center
of their research was the idea of selecting behavior on the basis of its consequences.
Reinforcement learning has features in common with Hull’s theory, which included
eligibility-like mechanisms and secondary reinforcement to account for the ability to learn
when there is a significant time interval between an action and the consequent reinforcing
stimulus (see Section 14.4). Randomness also played a role in Hull’s theory through what
he called “behavioral oscillation” to introduce exploratory behavior.
Skinner did not fully subscribe to the memory aspect of the Law of Effect. Being averse
to the idea of associative linkages, he instead emphasized selection from spontaneously-
emitted behavior. He introduced the term “operant” to emphasize the key role of an
action’s effects on an animal’s environment. Unlike the experiments of Thorndike and
others, which consisted of sequences of separate trials, Skinner’s operant conditioning
experiments allowed animal subjects to behave for extended periods of time without
interruption. He invented the operant conditioning chamber, now called a “Skinner box,”
the most basic version of which contains a lever or key that an animal can press to obtain
a reward, such as food or water, which would be delivered according to a well-defined rule,
called a reinforcement schedule. By recording the cumulative number of lever presses
as a function of time, Skinner and his followers could investigate the effect of different
reinforcement schedules on the animal’s rate of lever-pressing. Modeling results from
experiments likes these using the reinforcement learning principles we present in this
book is not well developed, but we mention some exceptions in the Bibliographic and
Historical Remarks section at the end of this chapter.
Another of Skinner’s contributions resulted from his recognition of the effectiveness of
training an animal by reinforcing successive approximations of the desired behavior, a
process he called shaping. Although this technique had been used by others, including
Skinner himself, its significance was impressed upon him when he and colleagues were
attempting to train a pigeon to bowl by swiping a wooden ball with its beak. After
waiting for a long time without seeing any swipe that they could reinforce, they
... decided to reinforce any response that had the slightest resemblance to
a swipe—perhaps, at first, merely the behavior of looking at the ball—and
then to select responses which more closely approximated the final form. The
result amazed us. In a few minutes, the ball was caroming off the walls of
the box as if the pigeon had been a champion squash player. (Skinner, 1958,
p. 94)
Not only did the pigeon learn a behavior that is unusual for pigeons, it learned quickly
through an interactive process in which its behavior and the reinforcement contingencies
changed in response to each other. Skinner compared the process of altering reinforcement
contingencies to the work of a sculptor shaping clay into a desired form. Shaping is a
powerful technique for computational reinforcement learning systems as well. When it is
diγcult for an agent to receive any non-zero reward signal at all, either due to sparseness
of rewarding situations or their inaccessibility given initial behavior, starting with an
easier problem and incrementally increasing its diγculty as the agent learns can be an
effective, and sometimes indispensable, strategy.
A concept from psychology that is especially relevant in the context of instrumental
conditioning is motivation, which refers to processes that influence the direction and
strength, or vigor, of behavior. Thorndike’s cats, for example, were motivated to escape
from puzzle boxes because they wanted the food that was sitting just outside. Obtaining
this goal was rewarding to them and reinforced the actions allowing them to escape. It
is diγcult to link the concept of motivation, which has many dimensions, in a precise
way to reinforcement learning’s computational perspective, but there are clear links with
some of its dimensions.
In one sense, a reinforcement learning agent’s reward signal is at the base of its
motivation: the agent is motivated to maximize the total reward it receives over the long
run. A key facet of motivation, then, is what makes an agent’s experience rewarding. In
reinforcement learning, reward signals depend on the state of the reinforcement learning
agent’s environment and the agent’s actions. Further, as pointed out in Chapter 1, the
state of the agent’s environment not only includes information about what is external to
the machine, like an organism or a robot, that houses the agent, but also what is internal
to this machine. Some internal state components correspond to what psychologists call
an animal’s motivational state, which influences what is rewarding to the animal. For
example, an animal will be more rewarded by eating when it is hungry than when it has
just finished a satisfying meal. The concept of state dependence is broad enough to allow
for many types of modulating influences on the generation of reward signals.
Value functions provide a further link to psychologists’ concept of motivation. If the
most basic motive for selecting an action is to obtain as much reward as possible, for a
reinforcement learning agent that selects actions using a value function, a more proximal
motive is to ascend the gradient of its value function, that is, to select actions expected
to lead to the most highly-valued next states (or what is essentially the same thing, to
select actions with the greatest action-values). For these agents, value functions are the
main driving force determining the direction of their behavior.
Another dimension of motivation is that an animal’s motivational state not only
influences learning, but also influences the strength, or vigor, of the animal’s behavior
after learning. For example, after learning to find food in the goal box of a maze, a hungry
rat will run faster to the goal box than one that is not hungry. This aspect of motivation
does not link so cleanly to the reinforcement learning framework we present here, but
in the Bibliographical and Historical Remarks section at the end of this chapter we cite
several publications that propose theories of behavioral vigor based on reinforcement
learning.
We turn now to the subject of learning when reinforcing stimuli occur well after the
events they reinforce. The mechanisms used by reinforcement learning algorithms to
enable learning with delayed reinforcement—eligibility traces and TD learning—closely
correspond to psychologists’ hypotheses about how animals can learn under these condi-
tions.
#### 14.4 Delayed Reinforcement

The Law of Effect requires a backward effect on connections, and some early critics of the
law could not conceive of how the present could affect something that was in the past. This
concern was amplified by the fact that learning can even occur when there is a considerable
delay between an action and the consequent reward or penalty. Similarly, in classical
conditioning, learning can occur when US onset follows CS offset by a non-negligible time
interval. We call this the problem of delayed reinforcement, which is related to what
Minsky (1961) called the “credit-assignment problem for learning systems”: how do you
distribute credit for success among the many decisions that may have been involved in
producing it? The reinforcement learning algorithms presented in this book include two
basic mechanisms for addressing this problem. The first is the use of eligibility traces,
and the second is the use of TD methods to learn value functions that provide nearly
immediate evaluations of actions (in tasks like instrumental conditioning experiments) or
that provide immediate prediction targets (in tasks like classical conditioning experiments).
Both of these methods correspond to similar mechanisms proposed in theories of animal
learning.
Pavlov (1927) pointed out that every stimulus must leave a trace in the nervous system
that persists for some time after the stimulus ends, and he proposed that stimulus traces
make learning possible when there is a temporal gap between the CS offset and the
US onset. To this day, conditioning under these conditions is called trace conditioning
(page 344). Assuming a trace of the CS remains when the US arrives, learning occurs
through the simultaneous presence of the trace and the US. We discuss some proposals
for trace mechanisms in the nervous system in Chapter 15.
Stimulus traces were also proposed as a means for bridging the time interval between
actions and consequent rewards or penalties in instrumental conditioning. In Hull’s
influential learning theory, for example, “molar stimulus traces” accounted for what
he called an animal’s goal gradient, a description of how the maximum strength of an
instrumentally-conditioned response decreases with increasing delay of reinforcement
(Hull, 1932, 1943). Hull hypothesized that an animal’s actions leave internal stimuli whose
traces decay exponentially as functions of time since an action was taken. Looking at the
animal learning data available at the time, he hypothesized that the traces effectively
reach zero after 30 to 40 seconds.
The eligibility traces used in the algorithms described in this book are like Hull’s
traces: they are decaying traces of past state visitations, or of past state–action pairs.
Eligibility traces were introduced by Klopf (1972) in his neuronal theory in which they
are temporally-extended traces of past activity at synapses, the connections between
neurons. Klopf’s traces are more complex than the exponentially-decaying traces our
algorithms use, and we discuss this more when we take up his theory in Section 15.9.
To account for goal gradients that extend over longer time periods than spanned
by stimulus traces, Hull (1943) proposed that longer gradients result from conditioned
reinforcement passing backwards from the goal, a process acting in conjunction with
his molar stimulus traces. Animal experiments showed that if conditions favor the
development of conditioned reinforcement during a delay period, learning does not
decrease with increased delay as much as it does under conditions that obstruct secondary
reinforcement. Conditioned reinforcement is favored if there are stimuli that regularly
occur during the delay interval. Then it is as if reward is not actually delayed because
there is more immediate conditioned reinforcement. Hull therefore envisioned that there
is a primary gradient based on the delay of the primary reinforcement mediated by
stimulus traces, and that this is progressively modified, and lengthened, by conditioned
reinforcement.
Algorithms presented in this book that use both eligibility traces and value functions
to enable learning with delayed reinforcement correspond to Hull’s hypothesis about how
animals are able to learn under these conditions. The actor–critic architecture discussed
in Sections 13.5, 15.7, and 15.8 illustrates this correspondence most clearly. The critic uses
a TD algorithm to learn a value function associated with the system’s current behavior,
that is, to predict the current policy’s return. The actor updates the current policy based
on the critic’s predictions, or more exactly, on changes in the critic’s predictions. The
TD error produced by the critic acts as a conditioned reinforcement signal for the actor,
providing an immediate evaluation of performance even when the primary reward signal
itself is considerably delayed. Algorithms that estimate action-value functions, such as
Q-learning and Sarsa, similarly use TD learning principles to enable learning with delayed
reinforcement by means of conditioned reinforcement. The close parallel between TD
learning and the activity of dopamine producing neurons that we discuss in Chapter 15
lends additional support to links between reinforcement learning algorithms and this
aspect of Hull’s learning theory.
#### 14.5 Cognitive Maps

Model-based reinforcement learning algorithms use environment models that have elements
in common with what psychologists call cognitive maps. Recall from our discussion of
planning and learning in Chapter 8 that by an environment model we mean anything
an agent can use to predict how its environment will respond to its actions in terms of
state transitions and rewards, and by planning we mean any process that computes a
policy from such a model. Environment models consist of two parts: the state-transition
part encodes knowledge about the effect of actions on state changes, and the reward-
model part encodes knowledge about the reward signals expected for each state or each
state–action pair. A model-based algorithm selects actions by using a model to predict
the consequences of possible courses of action in terms of future states and the reward
signals expected to arise from those states. The simplest kind of planning is to compare
the predicted consequences of collections of “imagined” sequences of decisions.
Questions about whether or not animals use environment models, and if so, what are the
models like and how are they learned, have played influential roles in the history of animal
learning research. Some researchers challenged the then-prevailing stimulus-response
(S–R) view of learning and behavior, which corresponds to the simplest model-free way
of learning policies, by demonstrating latent learning. In the earliest latent learning
experiment, two groups of rats were run in a maze. For the experimental group, there
was no reward during the first stage of the experiment, but food was suddenly introduced
into the goal box of the maze at the start of the second stage. For the control group, food
was in the goal box throughout both stages. The question was whether or not rats in the
experimental group would have learned anything during the first stage in the absence
of food reward. Although the experimental rats did not appear to learn much during
the first, unrewarded, stage, as soon as they discovered the food that was introduced
in the second stage, they rapidly caught up with the rats in the control group. It was
concluded that “during the non-reward period, the rats [in the experimental group] were
developing a latent learning of the maze which they were able to utilize as soon as reward
was introduced” (Blodgett, 1929).
Latent learning is most closely associated with the psychologist Edward Tolman, who
interpreted this result, and others like it, as showing that animals could learn a “cognitive
map of the environment” in the absence of rewards or penalties, and that they could use
the map later when they were motivated to reach a goal (Tolman, 1948). A cognitive map
could also allow a rat to plan a route to the goal that was different from the route the rat
had used in its initial exploration. Explanations of results like these led to the enduring
controversy lying at the heart of the behaviorist/cognitive dichotomy in psychology. In
modern terms, cognitive maps are not restricted to models of spatial layouts but are
more generally environment models, or models of an animal’s “task space” (e.g., Wilson,
Takahashi, Schoenbaum, and Niv, 2014). The cognitive map explanation of latent learning
experiments is analogous to the claim that animals use model-based algorithms, and that
environment models can be learned even without explicit rewards or penalties. Models
are then used for planning when the animal is motivated by the appearance of rewards or
penalties.
Tolman’s account of how animals learn cognitive maps was that they learn stimulus-
stimulus, or S–S, associations by experiencing successions of stimuli as they explore an
environment. In psychology this is called expectancy theory: given S–S associations, the
occurrence of a stimulus generates an expectation about the stimulus to come next. This
is much like what control engineers call system identification, in which a model of a
system with unknown dynamics is learned from labeled training examples. In the simplest
discrete-time versions, training examples are S–S0 pairs, where S is a state and S0,the
subsequent state, is the label. When S is observed, the model creates the “expectation”
that S0 will be observed next. Models more useful for planning involve actions as well,
so that examples look like SA–S0,whereS0 is expected when action A is executed in
state S. It is also useful to learn how the environment generates rewards. In this case,
examples are of the form S–R or SA–R,whereR is a reward signal associated with S or
the SA pair. These are all forms of supervised learning by which an agent can acquire
cognitive-like maps whether or not it receives any non-zero reward signals while exploring
its environment.
#### 14.6 Habitual and Goal-directed Behavior

The distinction between model-free and model-based reinforcement learning algorithms
corresponds to the distinction psychologists make between habitual and goal-directed
control of learned behavioral patterns. Habits are behavior patterns triggered by appro-
priate stimuli and then performed more-or-less automatically. Goal-directed behavior,
according to how psychologists use the phrase, is purposeful in the sense that it is con-
trolled by knowledge of the value of goals and the relationship between actions and their
consequences. Habits are sometimes said to be controlled by antecedent stimuli, whereas
goal-directed behavior is said to be controlled by its consequences (Dickinson, 1980,
1985). Goal-directed control has the advantage that it can rapidly change an animal’s
behavior when the environment changes its way of reacting to the animal’s actions. While
habitual behavior responds quickly to input from an accustomed environment, it is unable
to quickly adjust to changes in the environment. The development of goal-directed
behavioral control was likely a major advance in the evolution of animal intelligence.
Figure 14.5 illustrates the difference between model-free and model-based decision
strategies in a hypothetical task in which a rat has to navigate a maze that has distinctive
goal boxes, each delivering an associated reward of the magnitude shown (Figure 14.5
top). Starting at S1, the rat has to first select left (L) or right (R) and then has to select
L or R again at S2 or S3 to reach one of the goal boxes. The goal boxes are the terminal
states of each episode of the rat’s episodic task. A model-free strategy (Figure 14.5 lower
left) relies on stored values for state–action pairs. These action values are estimates of
the highest return the rat can expect for each action taken from each (nonterminal) state.
They are obtained over many trials of running the maze from start to finish. When the
action values have become good enough estimates of the optimal returns, the rat just has
S1, L
S2, L
S2, R
S3, L
S3, R
S1, R
4
3
0
4
3
2
Model-Free
= 4
= 0
= 2
= 3
Reward
Model-Based
S1
L
R
S2
S3 L
R
L
R
(4)
S2 S3
S1
40 2 3
Figure 14.5: Model-based and model-free strategies to solve a hypothetical sequential action-
selection problem. Top: a rat navigates a maze with distinctive goal boxes, each associated
with a reward having the value shown. Lower left: a model-free strategy relies on stored action
values for all the state–action pairs obtained over many learning trials. To make decisions the
rat just has to select at each state the action with the largest action value for that state. Lower
right: in a model-based strategy, the rat learns an environment model, consisting of knowledge
of state–action-next-state transitions and a reward model consisting of knowledge of the reward
associated with each distinctive goal box. The rat can decide which way to turn at each state
by using the model to simulate sequences of action choices to find a path yielding the highest
return. Adapted from Trends in Cognitive Science, volume 10, number 8, Y. Niv, D. Joel, and P.
Dayan, A Normative Perspective on Motivation, p. 376, 2006, with permission from Elsevier.
to select at each state the action with the largest action value in order to make optimal
decisions. In this case, when the action-value estimates become accurate enough, the
rat selects L from S1 and R from S2 to obtain the maximum return of 4. A different
model-free strategy might simply rely on a cached policy instead of action values, making
direct links from S1 to L and from S2 to R. In neither of these strategies do decisions
rely on an environment model. There is no need to consult a state-transition model, and
no connection is required between the features of the goal boxes and the rewards they
deliver.
Figure 14.5 (lower right) illustrates a model-based strategy. It uses an environment
model consisting of a state-transition model and a reward model. The state-transition
model is shown as a decision tree, and the reward model associates the distinctive features
of the goal boxes with the rewards to be found in each. (The rewards associated with
states S1,S2, and S3 are also part of the reward model, but here they are zero and are
not shown.) A model-based agent can decide which way to turn at each state by using
the model to simulate sequences of action choices to find a path yielding the highest
return. In this case the return is the reward obtained from the outcome at the end of
the path. Here, with a suγciently accurate model, the rat would select L and then R
to obtain a return of 4. Comparing the predicted returns of simulated paths is a simple
form of planning, which can be done in a variety of ways as discussed in Chapter 8.
When the environment of a model-free agent changes the way it reacts to the agent’s
actions, the agent has to acquire new experience in the changed environment during
which it can update its policy and/or value function. In the model-free strategy shown
in Figure 14.5 (lower left), for example, if one of the goal boxes were to somehow shift
to delivering a different reward, the rat would have to traverse the maze, possibly many
times, to experience the new reward upon reaching that goal box, all the while updating
either its policy or its action-value function (or both) based on this experience. The key
point is that for a model-free agent to change the action its policy specifies for a state, or
to change an action value associated with a state, it has to move to that state, act from
it, possibly many times, and experience the consequences of its actions.
A model-based agent can accommodate changes in its environment without this kind
of ‘personal experience’ with the states and actions affected by the change. A change in
its model automatically (through planning) changes its policy. Planning can determine
the consequences of changes in the environment that have never been linked together in
the agent’s own experience. For example, again referring to the maze task of Figure 14.5,
imagine that a rat with a previously learned transition and reward model is placed directly
in the goal box to the right of S2 to find that the reward available there now has value 1
instead of 4. The rat’s reward model will change even though the action choices required
to find that goal box in the maze were not involved. The planning process will bring
knowledge of the new reward to bear on maze running without the need for additional
experience in the maze; in this case changing the policy to right turns at both S1 and S3
to obtain a return of 3.
Exactly this logic is the basis of outcome-devaluation experiments with animals. Results
from these experiments provide insight into whether an animal has learned a habit or if
its behavior is under goal-directed control. Outcome-devaluation experiments are like
latent-learning experiments in that the reward changes from one stage to the next. After
an initial rewarded stage of learning, the reward value of an outcome is changed, including
being shifted to zero or even to a negative value.
An early important experiment of this type was conducted by Adams and Dickinson
(1981). They trained rats via instrumental conditioning until the rats energetically pressed
a lever for sucrose pellets in a training chamber. The rats were then placed in the same
chamber with the lever retracted and allowed non-contingent food, meaning that pellets
were made available to them independently of their actions. After 15-minutes of this
free-access to the pellets, rats in one group were injected with the nausea-inducing poison
lithium chloride. This was repeated for three sessions, in the last of which none of the
injected rats consumed any of the non-contingent pellets, indicating that the reward
value of the pellets had been decreased—the pellets had been devalued. In the next stage
taking place a day later, the rats were again placed in the chamber and given a session of
extinction training, meaning that the response lever was back in place but disconnected
from the pellet dispenser so that pressing it did not release pellets. The question was
whether the rats that had the reward value of the pellets decreased would lever-press
less than rats that did not have the reward value of the pellets decreased, even without
experiencing the devalued reward as a result of lever-pressing. It turned out that the
injected rats had significantly lower response rates than the non-injected rats right from
the start of the extinction trials.
Adams and Dickinson concluded that the injected rats associated lever pressing with
consequent nausea by means of a cognitive map linking lever pressing to pellets, and
pellets to nausea. Hence, in the extinction trials, the rats “knew” that the consequences
of pressing the lever would be something they did not want, and so they reduced their
lever-pressing right from the start. The important point is that they reduced lever-pressing
without ever having experienced lever-pressing directly followed by being sick: no lever
was present when they were made sick. They seemed able to combine knowledge of the
outcome of a behavioral choice (pressing the lever will be followed by getting a pellet)
with the reward value of the outcome (pellets are to be avoided) and hence could alter
their behavior accordingly. Not every psychologist agrees with this “cognitive” account
of this kind of experiment, and it is not the only possible way to explain these results,
but the model-based planning explanation is widely accepted.
Nothing prevents an agent from using both model-free and model-based algorithms, and
there are good reasons for using both. We know from our own experience that with enough
repetition, goal-directed behavior tends to turn into habitual behavior. Experiments show
that this happens for rats too. Adams (1982) conducted an experiment to see if extended
training would convert goal-directed behavior into habitual behavior. He did this by
comparing the effect of outcome devaluation on rats that experienced different amounts
of training. If extended training made the rats less sensitive to devaluation compared to
rats that received less training, this would be evidence that extended training made the
behavior more habitual. Adams’ experiment closely followed the Adams and Dickinson
(1981) experiment just described. Simplifying a bit, rats in one group were trained until
they made 100 rewarded lever-presses, and rats in the other group—the overtrained
group—were trained until they made 500 rewarded lever-presses. After this training,
the reward value of the pellets was decreased (using lithium chloride injections) for rats
in both groups. Then both groups of rats were given a session of extinction training.
Adams’ question was whether devaluation would effect the rate of lever-pressing for the
overtrained rats less than it would for the non-overtrained rats, which would be evidence
that extended training reduces sensitivity to outcome devaluation. It turned out that
devaluation strongly decreased the lever-pressing rate of the non-overtrained rats. For
the overtrained rats, in contrast, devaluation had little effect on their lever-pressing; in
fact, if anything, it made it more vigorous. (The full experiment included control groups
showing that the different amounts of training did not by themselves significantly effect
lever-pressing rates after learning.) This result suggested that while the non-overtrained
rats were acting in a goal-directed manner sensitive to their knowledge of the outcome of
their actions, the overtrained rats had developed a lever-pressing habit.
Viewing this and other results like it from a computational perspective provides insight
as to why one might expect animals to behave habitually in some circumstances but in a
goal-directed way in others, and why they shift from one mode of control to another as
they continue to learn. While animals undoubtedly use algorithms that do not exactly
match those we have presented in this book, one can gain insight into animal behavior by
considering the tradeoffs that various reinforcement learning algorithms imply. An idea
developed by computational neuroscientists Daw, Niv, and Dayan (2005) is that animals
use both model-free and model-based processes. Each process proposes an action, and
the action chosen for execution is the one proposed by the process judged to be the more
trustworthy of the two as determined by measures of confidence that are maintained
throughout learning. Early in learning the planning process of a model-based system is
more trustworthy because it chains together short-term predictions which can become
accurate with less experience than long-term predictions of the model-free process. But
with continued experience, the model-free process becomes more trustworthy because
planning is prone to making mistakes due to model inaccuracies and short-cuts necessary
to make planning feasible, such as various forms of “tree-pruning”: the removal of
unpromising search tree branches. According to this idea one would expect a shift from
goal-directed behavior to habitual behavior as more experience accumulates. Other ideas
have been proposed for how animals arbitrate between goal-directed and habitual control,
and both behavioral and neuroscience research continues to examine this and related
questions.
The distinction between model-free and model-based algorithms is proving to be useful
for this research. One can examine the computational implications of these types of
algorithms in abstract settings that expose basic advantages and limitations of each
type. This serves both to suggest and to sharpen questions that guide the design
of experiments necessary for increasing psychologists’ understanding of habitual and
goal-directed behavioral control.
#### 14.7 Summary

Our goal in this chapter has been to discuss correspondences between reinforcement
learning and the experimental study of animal learning in psychology. We emphasized
at the outset that reinforcement learning as described in this book is not intended
to model details of animal behavior. It is an abstract computational framework that
explores idealized situations from the perspective of artificial intelligence and engineering.
But many of the basic reinforcement learning algorithms were inspired by psychological
theories, and in some cases, these algorithms have contributed to the development of
new animal learning models. This chapter described the most conspicuous of these
correspondences.
The distinction in reinforcement learning between algorithms for prediction and al-
gorithms for control parallels animal learning theory’s distinction between classical, or
Pavlovian, conditioning and instrumental conditioning. The key difference between
instrumental and classical conditioning experiments is that in the former the reinforcing
stimulus is contingent upon the animal’s behavior, whereas in the latter it is not. Learning
to predict via a TD algorithm corresponds to classical conditioning, and we described
the TD model of classical conditioning as one instance in which reinforcement learning
principles account for some details of animal learning behavior. This model generalizes
the influential Rescorla–Wagner model by including the temporal dimension where events
within individual trials influence learning, and it provides an account of second-order
conditioning, where predictors of reinforcing stimuli become reinforcing themselves. It
also is the basis of an influential view of the activity of dopamine neurons in the brain,
something we take up in Chapter 15.
Learning by trial and error is at the base of the control aspect of reinforcement learning.
We presented some details about Thorndike’s experiments with cats and other animals that
led to his Law of Effect, which we discussed here and in Chapter 1 (page 15). We pointed
out that in reinforcement learning, exploration does not have to be limited to “blind
groping”; trials can be generated by sophisticated methods using innate and previously
learned knowledge as long as there is some exploration. We discussed the training method
B. F. Skinner called shaping in which reward contingencies are progressively altered to
train an animal to successively approximate a desired behavior. Shaping is not only
indispensable for animal training, it is also an effective tool for training reinforcement
learning agents. There is also a connection to the idea of an animal’s motivational state,
which influences what an animal will approach or avoid and what events are rewarding
or punishing for the animal.
The reinforcement learning algorithms presented in this book include two basic mecha-
nisms for addressing the problem of delayed reinforcement: eligibility traces and value
functions learned via TD algorithms. Both mechanisms have antecedents in theories of
animal learning. Eligibility traces are similar to stimulus traces of early theories, and
value functions correspond to the role of secondary reinforcement in providing nearly
immediate evaluative feedback.
The next correspondence the chapter addressed is that between reinforcement learning’s
environment models and what psychologists call cognitive maps. Experiments conducted
in the mid 20th century purported to demonstrate the ability of animals to learn cognitive
maps as alternatives to, or as additions to, state–action associations, and later use them
to guide behavior, especially when the environment changes unexpectedly. Environment
models in reinforcement learning are like cognitive maps in that they can be learned by
supervised learning methods without relying on reward signals, and then they can be
used later to plan behavior.
Reinforcement learning’s distinction between model-free and model-based algorithms
corresponds to the distinction in psychology between habitual and goal-directed behavior.
Model-free algorithms make decisions by accessing information that has been stored in a
policy or an action-value function, whereas model-based methods select actions as the
result of planning ahead using a model of the agent’s environment. Outcome-devaluation
experiments provide information about whether an animal’s behavior is habitual or under
goal-directed control. Reinforcement learning theory has helped clarify thinking about
these issues.
Animal learning clearly informs reinforcement learning, but as a type of machine
learning, reinforcement learning is directed toward designing and understanding effective
learning algorithms, not toward replicating or explaining details of animal behavior.
We focused on aspects of animal learning that relate in clear ways to methods for
solving prediction and control problems, highlighting the fruitful two-way flow of ideas
between reinforcement learning and psychology without venturing deeply into many of the
behavioral details and controversies that have occupied the attention of animal learning
researchers. Future development of reinforcement learning theory and algorithms will
likely exploit links to many other features of animal learning as the computational utility
of these features becomes better appreciated. We expect that a flow of ideas between
reinforcement learning and psychology will continue to bear fruit for both disciplines.
Many connections between reinforcement learning and areas of psychology and other
behavioral sciences are beyond the scope of this chapter. We largely omit discussing
links to the psychology of decision making, which focuses on how actions are selected,
or how decisions are made, after learning has taken place. We also do not discuss links
to ecological and evolutionary aspects of behavior studied by ethologists and behavioral
ecologists: how animals relate to one another and to their physical surroundings, and how
their behavior contributes to evolutionary fitness. Optimization, MDPs, and dynamic
programming figure prominently in these fields, and our emphasis on agent interaction
with dynamic environments connects to the study of agent behavior in complex “ecologies.”
Multi-agent reinforcement learning, omitted in this book, has connections to social aspects
of behavior. Despite the lack of treatment here, reinforcement learning should by no means
be interpreted as dismissing evolutionary perspectives. Nothing about reinforcement
learning implies a tabula rasa view of learning and behavior. Indeed, experience with
engineering applications has highlighted the importance of building into reinforcement
learning systems knowledge that is analogous to what evolution provides to animals.
Bibliographical and Historical Remarks
Ludvig, Bellemare, and Pearson (2011) and Shah (2012) review reinforcement learning in
the contexts of psychology and neuroscience. These publications are useful companions
to this chapter and the following chapter on reinforcement learning and neuroscience.
14.1 Dayan, Niv, Seymour, and Daw (2006) focused on interactions between clas-
sical and instrumental conditioning, particularly situations where classically-
conditioned and instrumental responses are in conflict. They proposed a Q-
learning framework for modeling aspects of this interaction. Modayil and Sutton
(2014) used a mobile robot to demonstrate the effectiveness of a control method
combining a fixed response with online prediction learning. Calling this Pavlo-
vian control , they emphasized that it differs from the usual control methods of
reinforcement learning, being based on predictively executing fixed responses
and not on reward maximization. The electro-mechanical machine of Ross (1933)
and especially the learning version of Walter’s turtle (Walter, 1951) were very
early illustrations of Pavlovian control.
14.2.1 Kamin (1968) first reported blocking, now commonly known as Kamin blocking,
in classical conditioning. Moore and Schmajuk (2008) provide an excellent
summary of the blocking phenomenon, the research it stimulated, and its lasting
influence on animal learning theory. Gibbs, Cool, Land, Kehoe, and Gormezano
(1991) describe second-order conditioning of the rabbit’s nictitating membrane
response and its relationship to conditioning with serial-compound stimuli. Finch
and Culler (1934) reported obtaining fifth-order conditioning of a dog’s foreleg
withdrawal “when the motivation of the animal is maintained through the various
orders.”
14.2.2 The idea built into the Rescorla–Wagner model that learning occurs when animals
are surprised is derived from Kamin (1969). Models of classical conditioning
other than Rescorla and Wagner’s include the models of Klopf (1988), Grossberg
(1975), Mackintosh (1975), Moore and Stickney (1980), Pearce and Hall (1980),
and Courville, Daw, and Touretzky (2006). Schmajuk (2008) reviews models of
classical conditioning. Wagner (2008) provides a modern psychological perspective
on the Rescorla-Wagner model and similar elemental theories of learning.
14.2.3 An early version of the TD model of classical conditioning appeared in Sutton and
Barto (1981a), which also included the early model’s prediction that temporal
primacy overrides blocking, later shown by Kehoe, Schreurs, and Graham (1987)
to occur in the rabbit nictitating membrane preparation. Sutton and Barto
(1981a) contains the earliest recognition of the near identity between the Rescorla–
Wagner model and the Least-Mean-Square (LMS), or Widrow-Hoff, learning
rule (Widrow and Hoff, 1960). This early model was revised following Sutton’s
development of the TD algorithm (Sutton, 1984, 1988) and was first presented as
the TD model in Sutton and Barto (1987) and more completely in Sutton and
Barto (1990), upon which this section is largely based. Additional exploration
of the TD model and its possible neural implementation was conducted by
Moore and colleagues (Moore, Desmond, Berthier, Blazis, Sutton, and Barto,
1986; Moore and Blazis, 1989; Moore, Choi, and Brunzell, 1998; Moore, Marks,
Castagna, and Polewan, 2001). Klopf’s (1988) drive-reinforcement theory of
classical conditioning extends the TD model to address additional experimental
details, such as the S-shape of acquisition curves. In some of these publications
TD is taken to mean Time Derivative instead of Temporal Difference.
14.2.4 Ludvig, Sutton, and Kehoe (2012) evaluated the performance of the TD model
in previously unexplored tasks involving classical conditioning and examined
the influence of various stimulus representations, including the microstimulus
representation that they introduced earlier (Ludvig, Sutton, and Kehoe, 2008).
Earlier investigations of the influence of various stimulus representations and their
possible neural implementations on response timing and topography in the context
of the TD model are those of Moore and colleagues cited above. Although not in
the context of the TD model, representations like the microstimulus representation
of Ludvig et al. (2012) have been proposed and studied by Grossberg and
Schmajuk (1989), Brown, Bullock, and Grossberg (1999), Buhusi and Schmajuk
(1999), and Machado (1997). The figures on pages 353–355 are adapted from
Sutton and Barto (1990).
14.3 Section 1.7 includes comments on the history of trial-and-error learning and
the Law of Effect. The idea that Thorndike’s cats might have been exploring
according to an instinctual context-specific ordering over actions rather than by
just selecting from a set of instinctual impulses was suggested by Peter Dayan
(personal communication). Selfridge, Sutton, and Barto (1985) illustrated the
effectiveness of shaping in a pole-balancing reinforcement learning task. Other
examples of shaping in reinforcement learning are Gullapalli and Barto (1992),
Mahadevan and Connell (1992), Mataric (1994), Dorigo and Colombette (1994),
Saksida, Raymond, and Touretzky (1997), and Randløv and Alstrøm (1998). Ng
(2003) and Ng, Harada, and Russell (1999) used the term shaping in a sense
somewhat different from Skinner’s, focusing on the problem of how to alter the
reward signal without altering the set of optimal policies.
Dickinson and Balleine (2002) discuss the complexity of the interaction between
learning and motivation. Wise (2004) provides an overview of reinforcement
learning and its relation to motivation. Daw and Shohamy (2008) link motivation
and learning to aspects of reinforcement learning theory. See also McClure,
Daw, and Montague (2003), Niv, Joel, and Dayan (2006), Rangel, Camerer, and
Montague (2008), and Dayan and Berridge (2014). McClure et al. (2003), Niv,
Daw, and Dayan (2006), and Niv, Daw, Joel, and Dayan (2007) present theories
of behavioral vigor related to the reinforcement learning framework.
14.4 Spence, Hull’s student and collaborator at Yale, elaborated the role of higher-
order reinforcement in addressing the problem of delayed reinforcement (Spence,
1947). Learning over very long delays, as in taste-aversion conditioning with
delays up to several hours, led to interference theories as alternatives to decaying-
trace theories (e.g., Revusky and Garcia, 1970; Boakes and Costa, 2014). Other
views of learning under delayed reinforcement invoke roles for awareness and
working memory (e.g., Clark and Squire, 1998; Seo, Barraclough, and Lee, 2007).
14.5 Thistlethwaite (1951) provides an extensive review of latent learning experiments
up to the time of its publication. Ljung (1998) provides an overview of model
learning, or system identification, techniques in engineering. Gopnik, Glymour,
Sobel, Schulz, Kushnir, and Danks (2004) present a Bayesian theory about how
children learn models.
14.6 Connections between habitual and goal-directed behavior and model-free and
model-based reinforcement learning were first proposed by Daw, Niv, and Dayan
(2005). The hypothetical maze task used to explain habitual and goal-directed
behavioral control is based on the explanation of Niv, Joel, and Dayan (2006).
Dolan and Dayan (2013) review four generations of experimental research related
to this issue and discuss how it can move forward on the basis of reinforcement
learning’s model-free/model-based distinction. Dickinson (1980, 1985) and Dick-
inson and Balleine (2002) discuss experimental evidence related to this distinction.
Donahoe and Burgos (2000) alternatively argue that model-free processes can
account for the results of outcome-devaluation experiments. Dayan and Berridge
(2014) argue that classical conditioning involves model-based processes. Rangel,
Camerer, and Montague (2008) review many of the outstanding issues involving
habitual, goal-directed, and Pavlovian modes of control.
Comments on Terminology— The traditional meaning of reinforcement in psychol-
ogy is the strengthening of a pattern of behavior (by increasing either its intensity or
frequency) as a result of an animal receiving a stimulus (or experiencing the omission
of a stimulus) in an appropriate temporal relationship with another stimulus or with a
response. Reinforcement produces changes that remain in future behavior. Sometimes in
psychology reinforcement refers to the process of producing lasting changes in behavior,
whether the changes strengthen or weaken a behavior pattern (Mackintosh, 1983). Letting
reinforcement refer to weakening in addition to strengthening is at odds with the everyday
meaning of reinforce, and its traditional use in psychology, but it is a useful extension
that we have adopted here. In either case, a stimulus considered to be the cause of the
behavioral change is called a reinforcer.
Psychologists do not generally use the specific phrase reinforcement learning as we
do. Animal learning pioneers probably regarded reinforcement and learning as being
synonymous, so it would be redundant to use both words. Our use of the phrase follows
its use in computational and engineering research, influenced mostly by Minsky (1961).
But the phrase is lately gaining currency in psychology and neuroscience, likely because
strong parallels have surfaced between reinforcement learning algorithms and animal
learning—parallels described in this chapter and the next.
According to common usage, a reward is an object or event that an animal will
approach and work for. A reward may be given to an animal in recognition of its ‘good’
behavior, or given in order to make the animal’s behavior ‘better.’ Similarly, a penalty is
an object or event that the animal usually avoids and that is given as a consequence of
‘bad’ behavior, usually in order to change that behavior. Primary reward is reward due
to machinery built into an animal’s nervous system by evolution to improve its chances
of survival and reproduction, for example, reward produced by the taste of nourishing
food, sexual contact, successful escape, and many other stimuli and events that predicted
reproductive success over the animal’s ancestral history. As explained in Section 14.2.1,
higher-order reward is reward delivered by stimuli that predict primary reward, either
directly or indirectly by predicting other stimuli that predict primary reward. Reward is
secondary if its rewarding quality is the result of directly predicting primary reward.
In this book we call Rt the ‘reward signal at time t,’ or sometimes just the ‘reward
at time t,’ but we do not think of it as an object or event in the agent’s environment.
Because Rt is a number—not an object or an event—it is more like a reward signal in
neuroscience, which is a signal internal to the brain, like the activity of neurons, that
influences decision making and learning. This signal might be triggered when the animal
perceives an attractive (or an aversive) object, but it can also be triggered by things that
do not physically exist in the animal’s external environment, such as memories, ideas, or
hallucinations. Because our Rt can be positive, negative, or zero, it might be better to
call a negative Rt a penalty, and an Rt equal to zero a neutral signal, but for simplicity
we generally avoid these terms.
In reinforcement learning, the process that generates all the Rts defines the problem
the agent is trying to solve. The agent’s objective is to keep the magnitude of Rt as large
as possible over time. In this respect, Rt is like primary reward for an animal if we think
of the problem the animal faces as the problem of obtaining as much primary reward as
possible over its lifetime (and thereby, through the prospective “wisdom” of evolution,
improve its chances of solving its real problem, which is to pass its genes on to future
generations). However, as we suggest in Chapter 15, it is unlikely that there is a single
“master” reward signal like Rt in an animal’s brain.
Not all reinforcers are rewards or penalties. Sometimes reinforcement is not the result
of an animal receiving a stimulus that evaluates its behavior by labeling the behavior
good or bad. A behavior pattern can be reinforced by a stimulus that arrives to an animal
no matter how the animal behaved. As described in Section 14.1, whether the delivery of
reinforcement depends, or does not depend, on preceding behavior is the defining difference
between instrumental, or operant, conditioning experiments and classical, or Pavlovian,
conditioning experiments. Reinforcement is at work in both types of experiments, but
only in the former is it feedback that evaluates past behavior. (Though it has often been
pointed out that even when the reinforcing US in a classical conditioning experiment is
not contingent on the subject’s preceding behavior, its reinforcing value can be influenced
by this behavior, an example being that a closed eye makes an air puff to the eye less
aversive.)
The distinction between reward signals and reinforcement signals is a crucial point
when we discuss neural correlates of these signals in the next chapter. Like a reward signal,
for us, the reinforcement signal at any specific time is a positive or negative number, or
zero. A reinforcement signal is the major factor directing changes a learning algorithm
makes in an agent’s policy, value estimates, or environment models. The definition that
makes the most sense to us is that a reinforcement signal at any time is a number that
multiplies (possibly along with some constants) a vector to determine parameter updates
in some learning algorithm.
For some algorithms, the reward signal alone is the critical multiplier in the parameter-
update equation. For these algorithms the reinforcement signal is the same as the
reward signal. But for most of the algorithms we discuss in this book, reinforcement
signals include terms in addition to the reward signal, an example being a TD error
γt = Rt+1 + γV (St+1) γV (St), which is the reinforcement signal for TD state-value
learning (and analogous TD errors for action-value learning). In this reinforcement signal,
Rt+1 is the primary reinforcement contribution, and the temporal difference in predicted
values, γV (St+1) γV (St) (or an analogous temporal difference for action values), is
the conditioned reinforcement contribution. Thus, whenever γV (St+1) γV (St) = 0, γt
signals ‘pure’ primary reinforcement; and whenever Rt+1 = 0, it signals ‘pure’ conditioned
reinforcement, but it often signals a mixture of these. Note as we mentioned in Section 6.1,
this γt is not available until time t + 1. We therefore think of γt as the reinforcement
signal at time t + 1, which is fitting because it reinforces predictions and/or actions made
earlier at step t.
A possible source of confusion is the terminology used by the famous psychologist
B. F. Skinner and his followers. For Skinner, positive reinforcement occurs when the
consequences of an animal’s behavior increase the frequency of that behavior; punishment
occurs when the behavior’s consequences decrease that behavior’s frequency. Negative
reinforcement occurs when behavior leads to the removal of an aversive stimulus (that is,
a stimulus the animal does not like), thereby increasing the frequency of that behavior.
Negative punishment, on the other hand, occurs when behavior leads to the removal of an
appetitive stimulus (that is, a stimulus the animal likes), thereby decreasing the frequency
of that behavior. We find no critical need for these distinctions because our approach
is more abstract than this, with both reward and reinforcement signals allowed to take
on both positive and negative values. (But note especially that when our reinforcement
signal is negative, it is not the same as Skinner’s negative reinforcement.)
On the other hand, it has often been pointed out that using a single number as a
reward or a penalty signal, depending only on its sign, is at odds with the fact that
animals’ appetitive and aversive systems have qualitatively different properties and
involve different brain mechanisms. This points to a direction in which the reinforcement
learning framework might be developed in the future to exploit computational advantages
of separate appetitive and aversive systems, but for now we are passing over these
possibilities.
Another discrepancy in terminology is how we use the word action. To many cognitive
scientists, an action is purposeful in the sense of being the result of an animal’s knowledge
about the relationship between the behavior in question and the consequences of that
behavior. An action is goal-directed and the result of a decision, whereas a response
is triggered by a stimulus and is the result of a reflex or a habit. We use the word
action without differentiating among what others call actions, decisions, and responses.
These are important distinctions, but for us they are encompassed by differences between
model-free and model-based reinforcement learning algorithms, which we discussed above
in relation to habitual and goal-directed behavior in Section 14.6. Dickinson (1985)
discusses the distinction between responses and actions.
A term used a lot in this book is control. What we mean by control is entirely different
from what it means to animal learning psychologists. By control we mean that an agent
influences its environment to bring about states or events that the agent prefers: the agent
exerts control over its environment. This is the sense of control used by control engineers.
In psychology, on the other hand, control typically means that an animal’s behavior is
influenced by—is controlled by—the stimuli the animal receives (stimulus control) or
the reinforcement schedule it experiences. Here the environment is controlling the agent.
Control in this sense is the basis of behavior modification therapy. Of course, both of
these directions of control are at play when an agent interacts with its environment,
but our focus is on the agent as controller, not the environment as controller. A view
equivalent to ours, and perhaps more illuminating, is that the agent is actually controlling
the input it receives from its environment (Powers, 1973). This is not what psychologists
mean by stimulus control.
Sometimes reinforcement learning is understood to refer solely to learning policies
directly from rewards (and penalties) without the involvement of value functions or
environment models. This is what psychologists call stimulus-response, or S-R, learning.
But for us, along with most of today’s psychologists, reinforcement learning is much
broader than this, including in addition to S-R learning, methods involving value functions,
environment models, planning, and other processes that are commonly thought to belong
to the more cognitive side of mental functioning.

<!-- course-full-migration:rl-book:ch15 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 15 Neuroscience

Neuroscience is the multidisciplinary study of nervous systems: how they regulate bodily
functions; control behavior; change over time as a result of development, learning, and
aging; and how cellular and molecular mechanisms make these functions possible. One
of the most exciting aspects of reinforcement learning is the mounting evidence from
neuroscience that the nervous systems of humans and many other animals implement
algorithms that correspond in striking ways to reinforcement learning algorithms. The
main objective of this chapter is to explain these parallels and what they suggest about
the neural basis of reward-related learning in animals.
The most remarkable point of contact between reinforcement learning and neuroscience
involves dopamine, a chemical deeply involved in reward processing in the brains of mam-
mals. Dopamine appears to convey temporal-difference (TD) errors to brain structures
where learning and decision making take place. This parallel is expressed by the reward
prediction error hypothesis of dopamine neuron activity, a hypothesis that resulted from
the convergence of computational reinforcement learning and results of neuroscience
experiments. In this chapter we discuss this hypothesis, the neuroscience findings that
led to it, and why it is a significant contribution to understanding brain reward systems.
We also discuss parallels between reinforcement learning and neuroscience that are less
striking than this dopamine/TD-error parallel but that provide useful conceptual tools
for thinking about reward-based learning in animals. Other elements of reinforcement
learning have the potential to impact the study of nervous systems, but their connections
to neuroscience are still relatively undeveloped. We discuss several of these evolving
connections that we think will grow in importance over time.
As we outlined in the history section of this book’s introductory chapter (Section 1.7),
many aspects of reinforcement learning were influenced by neuroscience. A second
objective of this chapter is to acquaint readers with ideas about brain function that have
contributed to our approach to reinforcement learning. Some elements of reinforcement
learning are easier to understand when seen in light of theories of brain function. This
is particularly true for the idea of the eligibility trace, one of the basic mechanisms
of reinforcement learning, that originated as a conjectured property of synapses, the
structures by which nerve cells—neurons—communicate with one another.
In this chapter we do not delve very deeply into the enormous complexity of the neural
systems underlying reward-based learning in animals: this chapter is too short, and we are
not neuroscientists. We do not try to describe—or even to name—the very many brain
structures and pathways, or any of the molecular mechanisms, believed to be involved in
these processes. We also do not do justice to hypotheses and models that are alternatives
to those that align so well with reinforcement learning. It should not be surprising that
there are differing views among experts in the field. We can only provide a glimpse into
this fascinating and developing story. We hope, though, that this chapter convinces
you that a very fruitful channel has emerged connecting reinforcement learning and its
theoretical underpinnings to the neuroscience of reward-based learning in animals.
Many excellent publications cover links between reinforcement learning and neuro-
science, some of which we cite in this chapter’s final section. Our treatment differs from
most of these because we assume familiarity with reinforcement learning as presented
in the earlier chapters of this book, but we do not assume knowledge of neuroscience.
We begin with a brief introduction to the neuroscience concepts needed for a basic
understanding of what is to follow.
#### 15.1 Neuroscience Basics

Some basic information about nervous systems is helpful for following what we cover in
this chapter. Terms that we refer to later are italicized. Skipping this section will not be
a problem if you already have an elementary knowledge of neuroscience.
Neurons, the main components of nervous systems, are cells specialized for processing
and transmitting information using electrical and chemical signals. They come in many
forms, but a neuron typically has a cell body, dendrites, and a single axon.Dendrites
are structures that branch from the cell body to receive input from other neurons (or to
also receive external signals in the case of sensory neurons). A neuron’s axon is a fiber
that carries the neuron’s output to other neurons (or to muscles or glands). A neuron’s
output consists of sequences of electrical pulses called action potentials that travel along
the axon. Action potentials are also called spikes, and a neuron is said to fire when it
generates a spike. In models of neural networks it is common to use real numbers to
represent a neuron’s firing rate, the average number of spikes per some unit of time.
A neuron’s axon can branch widely so that the neuron’s action potentials reach
many targets. The branching structure of a neuron’s axon is called the neuron’s axonal
arbor. Because the conduction of an action potential is an active process, not unlike the
burning of a fuse, when an action potential reaches an axonal branch point it “lights
up” action potentials on all of the outgoing branches (although propagation to a branch
can sometimes fail). As a result, the activity of a neuron with a large axonal arbor can
influence many target sites.
A synapse is a structure generally at the termination of an axon branch that mediates
the communication of one neuron to another. A synapse transmits information from
the presynaptic neuron’s axon to a dendrite or cell body of the postsynaptic neuron.
With a few exceptions, synapses release a chemical neurotransmitter upon the arrival
of an action potential from the presynaptic neuron. (The exceptions are cases of direct
electric coupling between neurons, but these will not concern us here.) Neurotransmitter
molecules released from the presynaptic side of the synapse diffuse across the synaptic
cleft, the very small space between the presynaptic ending and the postsynaptic neuron,
and then bind to receptors on the surface of the postsynaptic neuron to excite or inhibit
its spike-generating activity, or to modulate its behavior in other ways. A particular
neurotransmitter may bind to several different types of receptors, with each producing a
different effect on the postsynaptic neuron. For example, there are at least five different
receptor types by which the neurotransmitter dopamine can affect a postsynaptic neuron.
Many different chemicals have been identified as neurotransmitters in animal nervous
systems.
A neuron’s background activity is its level of activity, usually its firing rate, when the
neuron does not appear to be driven by synaptic input related to the task of interest
to the experimenter, for example, when the neuron’s activity is not correlated with a
stimulus delivered to a subject as part of an experiment. Background activity can be
irregular due to input from the wider network, or due to noise within the neuron or its
synapses. Sometimes background activity is the result of dynamic processes intrinsic to
the neuron. A neuron’s phasic activity, in contrast to its background activity, consists of
bursts of spiking activity usually caused by synaptic input. Activity that varies slowly
and often in a graded manner, whether as background activity or not, is called a neuron’s
tonic activity.
The strength or effectiveness by which the neurotransmitter released at a synapse
influences the postsynaptic neuron is the synapse’s eγcacy. One way a nervous system
can change through experience is through changes in synaptic eγcacies as a result of
combinations of the activities of the presynaptic and postsynaptic neurons, and sometimes
by the presence of a neuromodulator, which is a neurotransmitter having effects other
than, or in addition to, direct fast excitation or inhibition.
Brains contain several different neuromodulation systems consisting of clusters of
neurons with widely branching axonal arbors, with each system using a different neuro-
transmitter. Neuromodulation can alter the function of neural circuits, mediate motivation,
arousal, attention, memory, mood, emotion, sleep, and body temperature. Important
here is that a neuromodulatory system can distribute something like a scalar signal, such
as a reinforcement signal, to alter the operation of synapses in widely distributed sites
critical for learning.
The ability of synaptic eγcacies to change is called synaptic plasticity. It is one of the
primary mechanisms responsible for learning. The parameters, or weights, adjusted by
learning algorithms correspond to synaptic eγcacies. As we detail below, modulation of
synaptic plasticity via the neuromodulator dopamine is a plausible mechanism for how
the brain might implement learning algorithms like many of those described in this book.
#### 15.2 Reward Signals, Reinforcement Signals, Values,

and Prediction Errors
Links between neuroscience and computational reinforcement learning begin as parallels
between signals in the brain and signals playing prominent roles in reinforcement learning
theory and algorithms. In Chapter 3 we said that any problem of learning goal-directed
behavior can be reduced to the three signals representing actions, states, and rewards.
However, to explain links that have been made between neuroscience and reinforcement
learning, we have to be less abstract than this and consider other reinforcement learning
signals that correspond, in certain ways, to signals in the brain. In addition to reward
signals, these include reinforcement signals (which we argue are different from reward
signals), value signals, and signals conveying prediction errors. When we label a signal by
its function in this way, we are doing it in the context of reinforcement learning theory
in which the signal corresponds to a term in an equation or an algorithm. On the other
hand, when we refer to a signal in the brain, we mean a physiological event such as
a burst of action potentials or the secretion of a neurotransmitter. Labeling a neural
signal by its function, for example calling the phasic activity of a dopamine neuron a
reinforcement signal, means that the neural signal behaves like, and is conjectured to
function like, the corresponding theoretical signal.
Uncovering evidence for these correspondences involves many challenges. Neural
activity related to reward processing can be found in nearly every part of the brain,
and it is diγcult to interpret results unambiguously because representations of different
reward-related signals tend to be highly correlated with one another. Experiments need to
be carefully designed to allow one type of reward-related signal to be distinguished with
any degree of certainty from others—or from an abundance of other signals not related to
reward processing. Despite these diγculties, many experiments have been conducted with
the aim of reconciling aspects of reinforcement learning theory and algorithms with neural
signals, and some compelling links have been established. To prepare for examining these
links, in the rest of this section we remind the reader of what various reward-related
signals mean according to reinforcement learning theory.
In our Comments on Terminology at the end of the previous chapter, we said that
Rt is like a reward signal in an animal’s brain and not an object or event in the
animal’s environment. In reinforcement learning, the reward signal (along with an agent’s
environment) defines the problem a reinforcement learning agent is trying to solve. In
this respect, Rt is like a signal in an animal’s brain that distributes primary reward to
sites throughout the brain. But it is unlikely that a unitary master reward signal like Rt
exists in an animal’s brain. It is best to think of Rt as an abstraction summarizing the
overall effect of a multitude of neural signals generated by many systems in the brain
that assess the rewarding or punishing qualities of sensations and states.
Reinforcement signals in reinforcement learning are different from reward signals. The
function of a reinforcement signal is to direct the changes a learning algorithm makes in
an agent’s policy, value estimates, or environment models. For a TD method, for instance,
the reinforcement signal at time t is the TD error γtγ1 = Rt + γV (St) γV (Stγ1).1 The
1As we mentioned in Section 6.1, γt in our notation is defined to be Rt+1 + γV (St+1) γ V (St), so γt
reinforcement signal for some algorithms could be just the reward signal, but for most
of the algorithms we consider the reinforcement signal is the reward signal adjusted by
other information, such as the value estimates in TD errors.
Estimates of state values or of action values, that is, V or Q, specify what is good or
bad for the agent over the long run. They are predictions of the total reward an agent can
expect to accumulate over the future. Agents make good decisions by selecting actions
leading to states with the largest estimated state values, or by selecting actions with the
largest estimated action values.
Prediction errors measure discrepancies between expected and actual signals or sensa-
tions. Reward prediction errors (RPEs) specifically measure discrepancies between the
expected and the received reward signal, being positive when the reward signal is greater
than expected, and negative otherwise. TD errors like (6.5) are special kinds of RPEs
that signal discrepancies between current and earlier expectations of reward over the
long-term. When neuroscientists refer to RPEs they generally (though not always) mean
TD RPEs, which we simply call TD errors throughout this chapter. Also in this chapter,
a TD error is generally one that does not depend on actions, as opposed to TD errors
used in learning action-values by algorithms like Sarsa and Q-learning. This is because
the most well-known links to neuroscience are stated in terms of action-free TD errors,
but we do not mean to rule out possible similar links involving action-dependent TD
errors. (TD errors for predicting signals other than rewards are useful too, but that case
will not concern us here. See, for example, Modayil, White, and Sutton, 2014.)
One can ask many questions about links between neuroscience data and these theoretically-
defined signals. Is an observed signal more like a reward signal, a value signal, a prediction
error, a reinforcement signal, or something altogether different? And if it is an error
signal, is it an RPE, a TD error, or a simpler error like the Rescorla–Wagner error (14.3)?
And if it is a TD error, does it depend on actions like the TD error of Q-learning or
Sarsa? As indicated above, probing the brain to answer questions like these is extremely
diγcult. But experimental evidence suggests that one neurotransmitter, specifically
the neurotransmitter dopamine, signals RPEs, and further, that the phasic activity of
dopamine-producing neurons in fact conveys TD errors (see Section 15.1 for a definition of
phasic activity). This evidence led to the reward prediction error hypothesis of dopamine
neuron activity,whichwedescribenext.
#### 15.3 The Reward Prediction Error Hypothesis

The reward prediction error hypothesis of dopamine neuron activity proposes that one
of the functions of the phasic activity of dopamine-producing neurons in mammals is to
deliver an error between an old and a new estimate of expected future reward to target
areas throughout the brain. This hypothesis (though not in these exact words) was
first explicitly stated by Montague, Dayan, and Sejnowski (1996), who showed how the
TD error concept from reinforcement learning accounts for many features of the phasic
is not available until time t +1. The TD error available at t is actually γtγ1 = Rt + γV (St) γ V (Stγ1).
Because we are thinking of time steps as very small, or even infinitesimal, time intervals, one should not
attribute undue importance to this one-step time shift.
activity of dopamine neurons in mammals. The experiments that led to this hypothesis
were performed in the 1980s and early 1990s in the laboratory of neuroscientist Wolfram
Schultz. Section 15.5 describes these influential experiments, Section 15.6 explains how the
results of these experiments align with TD errors, and the Bibliographical and Historical
Remarks section at the end of this chapter includes a guide to the literature surrounding
the development of this influential hypothesis.
Montague et al. (1996) compared the TD errors of the TD model of classical conditioning
with the phasic activity of dopamine-producing neurons during classical conditioning
experiments. Recall from Section 14.2 that the TD model of classical conditioning is
basically the semi-gradient-descent TD(γ) algorithm with linear function approximation.
Montague et al. made several assumptions to set up this comparison. First, because a
TD error can be negative but neurons cannot have a negative firing rate, they assumed
that the quantity corresponding to dopamine neuron activity is γtγ1 + bt,wherebt is the
background firing rate of the neuron. A negative TD error corresponds to a drop in a
dopamine neuron’s firing rate below its background rate.2
A second assumption was needed about the states visited in each classical conditioning
trial and how they are represented as inputs to the learning algorithm. This is the same
issue we discussed in Section 14.2.4 for the TD model. Montague et al. chose a complete
serial compound (CSC) representation as shown in the left column of Figure 14.1, but
where the sequence of short-duration internal signals continues until the onset of the US,
which here is the arrival of a non-zero reward signal. This representation allows the TD
error to mimic the fact that dopamine neuron activity not only predicts a future reward,
but that it is also sensitive to when after a predictive cue that reward is expected to
arrive. There has to be some way to keep track of the time between sensory cues and
the arrival of reward. If a stimulus initiates a sequence of internal signals that continues
after the stimulus ends, and if there is a different signal for each time step following the
stimulus, then each time step after the stimulus is represented by a distinct state. Thus,
the TD error, being state-dependent, can be sensitive to the timing of events within a
trial.
In simulated trials with these assumptions about background firing rate and input
representation, TD errors of the TD model are remarkably similar to dopamine neuron
phasic activity. Previewing our description of details about these similarities in Section 15.5
below, the TD errors parallel the following features of dopamine neuron activity: (1) the
phasic response of a dopamine neuron only occurs when a rewarding event is unpredicted;
(2) early in learning, neutral cues that precede a reward do not cause substantial phasic
dopamine responses, but with continued learning these cues gain predictive value and
come to elicit phasic dopamine responses; (3) if an even earlier cue reliably precedes a
cue that has already acquired predictive value, the phasic dopamine response shifts to
the earlier cue, ceasing for the later cue; and (4) if after learning, the predicted rewarding
event is omitted, a dopamine neuron’s response decreases below its baseline level shortly
after the expected time of the rewarding event.
2In the literature relating TD errors to the activity of dopamine neurons, their γt is the same as our
γtγ1 = Rt + γV (St) γ V (Stγ1).
Although not every dopamine neuron monitored in the experiments of Schultz and
colleagues behaved in all of these ways, the striking correspondence between the ac-
tivities of most of the monitored neurons and TD errors lends strong support to the
reward prediction error hypothesis. There are situations, however, in which predictions
based on the hypothesis do not match what is observed in experiments. The choice
of input representation is critical to how closely TD errors match some of the details
of dopamine neuron activity, particularly details about the timing of dopamine neuron
responses. Different ideas, some of which we discuss below, have been proposed about
input representations and other features of TD learning to make the TD errors fit the data
better, though the main parallels appear with the CSC representation that Montague et
al. used. Overall, the reward prediction error hypothesis has received wide acceptance
among neuroscientists studying reward-based learning, and it has proven to be remarkably
resilient in the face of accumulating results from neuroscience experiments.
To prepare for our description of the neuroscience experiments supporting the reward
prediction error hypothesis, and to provide some context so that the significance of the
hypothesis can be appreciated, we next present some of what is known about dopamine,
the brain structures it influences, and how it is involved in reward-based learning.
#### 15.4 Dopamine

Dopamine is produced as a neurotransmitter by neurons whose cell bodies lie mainly
in two clusters of neurons in the midbrain of mammals: the substantia nigra pars
compacta (SNpc) and the ventral tegmental area (VTA). Dopamine plays essential roles
in many processes in the mammalian brain. Prominent among these are motivation,
learning, action-selection, most forms of addiction, and the disorders schizophrenia and
Parkinson’s disease. Dopamine is called a neuromodulator because it performs many
functions other than direct fast excitation or inhibition of targeted neurons. Although
much remains unknown about dopamine’s functions and details of its cellular effects, it is
clear that it is fundamental to reward processing in the mammalian brain. Dopamine
is not the only neuromodulator involved in reward processing, and its role in aversive
situations—punishment—remains controversial. Dopamine also can function differently in
non-mammals. But no one doubts that dopamine is essential for reward-related processes
in mammals, including humans.
An early, traditional view is that dopamine neurons broadcast a reward signal to
multiple brain regions implicated in learning and motivation. This view followed from a
famous 1954 paper by James Olds and Peter Milner that described the effects of electrical
stimulation on certain areas of a rat’s brain. They found that electrical stimulation to
particular regions acted as a very powerful reward in controlling the rat’s behavior: “...the
control exercised over the animal’s behavior by means of this reward is extreme, possibly
exceeding that exercised by any other reward previously used in animal experimentation”
(Olds and Milner, 1954). Later research revealed that the sites at which stimulation
was most effective in producing this rewarding effect excited dopamine pathways, either
directly or indirectly, that ordinarily are excited by natural rewarding stimuli. Effects
similar to these were also observed with human subjects. These observations strongly
suggested that dopamine neuron activity signals reward.
But if the reward prediction error hypothesis is correct—even if it accounts for only
some features of a dopamine neuron’s activity—this traditional view of dopamine neuron
activity is not entirely correct: phasic responses of dopamine neurons signal reward
prediction errors, not reward itself. In reinforcement learning’s terms, a dopamine
neuron’s phasic response at a time t corresponds to γtγ1 = Rt + γV (St) γV (Stγ1), not
to Rt.
Reinforcement learning theory and algorithms help reconcile the reward-prediction-
error view with the conventional notion that dopamine signals reward. In many of the
algorithms we discuss in this book, γ functions as a reinforcement signal, meaning that it
is the main driver of learning. For example, γ is the critical factor in the TD model of
classical conditioning, and γ is the reinforcement signal for learning both a value function
and a policy in an actor–critic architecture (Sections 13.5 and 15.7). Action-dependent
forms of γ are reinforcement signals for Q-learning and Sarsa. The reward signal Rt is
a crucial component of γtγ1, but it is not the complete determinant of its reinforcing
effect in these algorithms. The additional term γV (St) γV (Stγ1) is the higher-order
reinforcement part of γtγ1, and even if reward occurs (Rt 6= 0), the TD error can be silent
if the reward is fully predicted (which is fully explained in Section 15.6 below).
A closer look at Olds’ and Milner’s 1954 paper, in fact, reveals that it is mainly
about the reinforcing effect of electrical stimulation in an instrumental conditioning task.
Electrical stimulation not only energized the rats’ behavior—through dopamine’s effect on
motivation—it also led to the rats quickly learning to stimulate themselves by pressing a
lever, which they would do frequently for long periods of time. The activity of dopamine
neurons triggered by electrical stimulation reinforced the rats’ lever pressing.
More recent experiments using optogenetic methods clinch the role of phasic responses
of dopamine neurons as reinforcement signals. These methods allow neuroscientists to
precisely control the activity of selected neuron types at a millisecond timescale in awake
behaving animals. Optogenetic methods introduce light-sensitive proteins into selected
neuron types so that these neurons can be activated or silenced by means of flashes of
laser light. The first experiment using optogenetic methods to study dopamine neurons
showed that optogenetic stimulation producing phasic activation of dopamine neurons
in mice was enough to condition the mice to prefer the side of a chamber where they
received this stimulation as compared to the chamber’s other side where they received
no, or lower-frequency, stimulation (Tsai et al. 2009). In another example, Steinberg
et al. (2013) used optogenetic activation of dopamine neurons to create artificial bursts
of dopamine neuron activity in rats at the times when rewarding stimuli were expected
but omitted—times when dopamine neuron activity normally pauses. With these pauses
replaced by artificial bursts, responding was sustained when it would ordinarily decrease
due to lack of reinforcement (in extinction trials), and learning was enabled when it would
ordinarily be blocked due to the reward being already predicted (the blocking paradigm;
Section 14.2.1).
Additional evidence for the reinforcing function of dopamine comes from optogenetic
experiments with fruit flies, except in these animals dopamine’s effect is the opposite of
its effect in mammals: optically triggered bursts of dopamine neuron activity act just
like electric foot shock in reinforcing avoidance behavior, at least for the population
of dopamine neurons activated (Claridge-Chang et al. 2009). Although none of these
optogenetic experiments showed that phasic dopamine neuron activity is specifically
like a TD error, they convincingly demonstrated that phasic dopamine neuron activity
acts just like γ acts (or perhaps like minus γ acts in fruit flies) as the reinforcement
signal in algorithms for both prediction (classical conditioning) and control (instrumental
conditioning).
Axonal arbor of a single neuron producing
dopamine as a neurotransmitter. These
axons make synaptic contacts with a huge
number of dendrites of neurons in targeted
brain areas.
Adapted from The Journal of Neuroscience,
Matsuda, Furuta, Nakamura, Hioki, Fujiyama,
Arai, and Kaneko, volume 29, 2009, page 451.
Dopamine neurons are particularly well suited
to broadcasting a reinforcement signal to many
areas of the brain. These neurons have huge
axonal arbors, each releasing dopamine at 100 to
1,000 times more synaptic sites than reached by
the axons of typical neurons. Shown to the right
is the axonal arbor of a single dopamine neuron
whose cell body is in the SNpc of a rat’s brain.
Each axon of a SNpc or VTA dopamine neuron
makes roughly 500,000 synaptic contacts on the
dendrites of neurons in targeted brain areas.
If dopamine neurons broadcast a reinforce-
ment signal like reinforcement learning’s γ,then
because this is a scalar signal, i.e., a single num-
ber, all dopamine neurons in both the SNpc
and VTA would be expected to activate more-
or-less identically so that they would act in near
synchrony to send the same signal to all of the
sites their axons target. Although it has been
a common belief that dopamine neurons do act
together like this, modern evidence is pointing
to the more complicated picture that different
subpopulations of dopamine neurons respond to
input differently depending on the structures to
which they send their signals and the different
ways these signals act on their target structures. Dopamine has functions other than
signaling RPEs, and even for dopamine neurons that do signal RPEs, it can make sense
to send different RPEs to different structures depending on the roles these structures
play in producing reinforced behavior. This is beyond what we treat in any detail in this
book, but vector-valued RPE signals make sense from the perspective of reinforcement
learning when decisions can be decomposed into separate sub-decisions, or more generally,
as a way to address the structural version of the credit assignment problem: How do
you distribute credit for success (or blame for failure) of a decision among the many
component structures that could have been involved in producing it? We say a bit more
about this in Section 15.10 below.
The axons of most dopamine neurons make synaptic contact with neurons in the frontal
cortex and the basal ganglia, areas of the brain involved in voluntary movement, decision
making, learning, and cognitive functions such as planning. Because most ideas relating
dopamine to reinforcement learning focus on the basal ganglia, and the connections from
dopamine neurons are particularly dense there, we focus on the basal ganglia here. The
basal ganglia are a collection of neuron groups, or nuclei, lying at the base of the forebrain.
The main input structure of the basal ganglia is called the striatum. Essentially all of the
cerebral cortex, among other structures, provides input to the striatum. The activity of
cortical neurons conveys a wealth of information about sensory input, internal states, and
motor activity. The axons of cortical neurons make synaptic contacts on the dendrites of
the main input/output neurons of the striatum, called medium spiny neurons. Output
from the striatum loops back via other basal ganglia nuclei and the thalamus to frontal
areas of cortex, and to motor areas, making it possible for the striatum to influence
movement, abstract decision processes, and reward processing. Two main subdivisions
of the striatum are important for reinforcement learning: the dorsal striatum, primarily
implicated in influencing action selection, and the ventral striatum, thought to be critical
for different aspects of reward processing, including the assignment of affective value to
sensations.
The dendrites of medium spiny neurons are covered with spines on whose tips the
axons of neurons in the cortex make synaptic contact. Also making synaptic contact with
these spines—in this case contacting the spine stems—are axons of dopamine neurons
(Figure 15.1). This arrangement brings together presynaptic activity of cortical neurons,
Figure 15.1: Spine of a striatal neuron showing input from both cortical and dopamine neurons.
Axons of cortical neurons influence striatal neurons via corticostriatal synapses releasing the
neurotransmitter glutamate at the tips of spines covering the dendrites of striatal neurons.
An axon of a VTA or SNpc dopamine neuron is shown passing by the spine (from the lower
right). “Dopamine varicosities” on this axon release dopamine at or near the spine stem, in an
arrangement that brings together presynaptic input from cortex, postsynaptic activity of the
striatal neuron, and dopamine, making it possible that several types of learning rules govern the
plasticity of corticostriatal synapses. Each axon of a dopamine neuron makes synaptic contact
with the stems of roughly 500,000 spines. Some of the complexity omitted from our discussion
is shown here by other neurotransmitter pathways and multiple receptor types, such as D1 an
D2 dopamine receptors by which dopamine can produce different effects at spines and other
postsynaptic sites. From Journal of Neurophysiology,W.Schultz,vol.80,1998,page10.
postsynaptic activity of medium spiny neurons, and input from dopamine neurons. What
actually occurs at these spines is complex and not completely understood. Figure 15.1
hints at the complexity by showing two types of receptors for dopamine, receptors for
glutamate—the neurotransmitter of the cortical inputs—and multiple ways that the
various signals can interact. But evidence is mounting that changes in the eγcacies of
the synapses on the pathway from the cortex to the striatum, which neuroscientists call
corticostriatal synapses, depend critically on appropriately-timed dopamine signals.
#### 15.5 Experimental Support

for the Reward Prediction Error Hypothesis
Dopamine neurons respond with bursts of activity to intense, novel, or unexpected visual
and auditory stimuli that trigger eye and body movements, but very little of their activity is
related to the movements themselves. This is surprising because degeneration of dopamine
neurons is a cause of Parkinson’s disease, whose symptoms include motor disorders,
particularly deficits in self-initiated movement. Motivated by the weak relationship
between dopamine neuron activity and stimulus-triggered eye and body movements,
Romo and Schultz (1990) and Schultz and Romo (1990) took the first steps toward the
reward prediction error hypothesis by recording the activity of dopamine neurons and
muscle activity while monkeys moved their arms.
They trained two monkeys to reach from a resting hand position into a bin containing
a bit of apple, a piece of cookie, or a raisin, when the monkey saw and heard the bin’s
door open. The monkey could then grab and bring the food to its mouth. After a monkey
became good at this, it was trained on two additional tasks. The purpose of the first
task was to see what dopamine neurons do when movements are self-initiated. The bin
was left open but covered from above so that the monkey could not see inside but could
reach in from below. No triggering stimuli were presented, and after the monkey reached
for and ate the food morsel, the experimenter usually (though not always), silently and
unseen by the monkey, replaced food in the bin by sticking it onto a rigid wire. Here too,
the activity of the dopamine neurons Romo and Schultz monitored was not related to the
monkey’s movements, but a large percentage of these neurons produced phasic responses
whenever the monkey first touched a food morsel. These neurons did not respond when
the monkey touched just the wire or explored the bin when no food was there. This was
good evidence that the neurons were responding to the food and not to other aspects of
the task.
The purpose of Romo and Schultz’s second task was to see what happens when
movements are triggered by stimuli. This task used a different bin with a movable cover.
The sight and sound of the bin opening triggered reaching movements to the bin. In this
case, Romo and Schultz found that after some period of training, the dopamine neurons
no longer responded to the touch of the food but instead responded to the sight and sound
of the opening cover of the food bin. The phasic responses of these neurons had shifted
from the reward itself to stimuli predicting the availability of the reward. In a followup
study, Romo and Schultz found that most of the dopamine neurons whose activity they
monitored did not respond to the sight and sound of the bin opening outside the context
of the behavioral task. These observations suggested that the dopamine neurons were
responding neither to the initiation of a movement nor to the sensory properties of the
stimuli, but were rather signaling an expectation of reward.
Schultz’s group conducted many additional studies involving both SNpc and VTA
dopamine neurons. A particular series of experiments was influential in suggesting that
the phasic responses of dopamine neurons correspond to TD errors and not to simpler
errors like those in the Rescorla–Wagner model (14.3). In the first of these experiments
(Ljungberg, Apicella, and Schultz, 1992), monkeys were trained to depress a lever after
a light was illuminated as a ‘trigger cue’ to obtain a drop of apple juice. As Romo
and Schultz had observed earlier, many dopamine neurons initially responded to the
reward—the drop of juice (Figure 15.2, top panel). But many of these neurons lost that
reward response as training continued and developed responses instead to the illumination
of the light that predicted the reward (Figure 15.2, middle panel). With continued
training, lever pressing became faster while the number of dopamine neurons responding
to the trigger cue decreased.
Following this study, the same monkeys were trained on a new task (Schultz, Apicella,
and Ljungberg, 1993). Here the monkeys faced two levers, each with a light above it.
Illuminating one of these lights was an ‘instruction cue’ indicating which of the two levers
Figure 15.2: The response of dopamine neurons shifts from initial responses to primary reward
to earlier predictive stimuli. These are plots of the number of action potentials produced
by monitored dopamine neurons within small time intervals, averaged over all the monitored
dopamine neurons (ranging from 23 to 44 neurons for these data). Top: dopamine neurons are
activated by the unpredicted delivery of drop of apple juice. Middle: with learning, dopamine
neurons developed responses to the reward-predicting trigger cue and lost responsiveness to the
delivery of reward. Bottom: with the addition of an instruction cue preceding the trigger cue by
1 second, dopamine neurons shifted their responses from the trigger cue to the earlier instruction
cue. From Schultz et al. (1995), MIT Press.
Figure 15.3: The response of dopamine neurons drops
below baseline shortly after the time when an expected
reward fails to occur. Top: dopamine neurons are
activated by the unpredicted delivery of a drop of
apple juice. Middle: dopamine neurons respond to a
conditioned stimulus (CS) that predicts reward and
do not respond to the reward itself. Bottom: when
the reward predicted by the CS fails to occur, the
activity of dopamine neurons drops below baseline
shortly after the time the reward is expected to occur.
At the top of each of these panels is shown the average
number of action potentials produced by monitored
dopamine neurons within small time intervals around
the indicated times. The raster plots below show the
activity patterns of the individual dopamine neurons
that were monitored; each dot represents an action
potential. From Schultz, Dayan, and Montague, A
Neural Substrate of Prediction and Reward, Science,
vol. 275, issue 5306, pages 1593-1598, March 14, 1997.
Reprinted with permission from AAAS.
would produce a drop of apple juice.
In this task, the instruction cue pre-
ceded the trigger cue of the previ-
ous task by a fixed interval of 1 sec-
ond. The monkeys learned to with-
hold reaching until seeing the trig-
ger cue, and dopamine neuron activ-
ity increased, but now the responses
of the monitored dopamine neurons
occurred almost exclusively to the
earlier instruction cue and not to
the trigger cue (Figure 15.2, bot-
tom panel). Here again the num-
ber of dopamine neurons responding
to the instruction cue was much re-
duced when the task was well learned.
During learning across these tasks,
dopamine neuron activity shifted
from initially responding to the re-
ward to responding to the earlier
predictive stimuli, first progressing
to the trigger stimulus then to the
still earlier instruction cue. As re-
sponding moved earlier in time it
disappeared from the later stimuli.
This shifting of responses to earlier
reward predictors, while losing re-
sponses to later predictors is a hall-
mark of TD learning (see, for exam-
ple, Figure 14.2).
The task just described revealed
another property of dopamine neu-
ron activity shared with TD learn-
ing. The monkeys sometimes pressed
the wrong key, that is, the key other
than the instructed one, and conse-
quently received no reward. In these
trials, many of the dopamine neu-
rons showed a sharp decrease in their
firing rates below baseline shortly af-
ter the reward’s usual time of deliv-
ery, and this happened without the
availability of any external cue to
mark the usual time of reward de-
livery (Figure 15.3). Somehow the
monkeys were internally keeping track of the timing of the reward. (Response timing is
one area where the simplest version of TD learning needs to be modified to account for
some of the details of the timing of dopamine neuron responses. We consider this issue in
the following section.)
The observations from the studies described above led Schultz and his group to conclude
that dopamine neurons respond to unpredicted rewards, to the earliest predictors of
reward, and that dopamine neuron activity decreases below baseline if a reward, or a
predictor of reward, does not occur at its expected time. Researchers familiar with
reinforcement learning were quick to recognize that these results are strikingly similar
to how the TD error behaves as the reinforcement signal in a TD algorithm. The next
section explores this similarity by working through a specific example in detail.
#### 15.6 TD Error/Dopamine Correspondence

This section explains the correspondence between the TD error γ and the phasic responses
of dopamine neurons observed in the experiments just described. We examine how γ
changes over the course of learning in a task something like the one described above
where a monkey first sees an instruction cue and then a fixed time later has to respond
correctly to a trigger cue in order to obtain reward. We use a simple idealized version of
this task, but we go into a lot more detail than is usual because we want to emphasize
the theoretical basis of the parallel between TD errors and dopamine neuron activity.
The first simplifying assumption is that the agent has already learned the actions
required to obtain reward. Then its task is just to learn accurate predictions of future
reward for the sequence of states it experiences. This is then a prediction task, or
more technically, a policy-evaluation task: learning the value function for a fixed policy
(Sections 4.1 and 6.1). The value function to be learned assigns to each state a value that
predicts the return that will follow that state if the agent selects actions according to the
given policy, where the return is the (possibly discounted) sum of all the future rewards.
This is unrealistic as a model of the monkey’s situation because the monkey would likely
learn these predictions at the same time that it is learning to act correctly (as would a
reinforcement learning algorithm that learns policies as well as value functions, such as
an actor–critic algorithm), but this scenario is simpler to describe than one in which a
policy and a value function are learned simultaneously.
Now imagine that the agent’s experience divides into multiple trials, in each of which
the same sequence of states repeats, with a distinct state occurring on each time step
during the trial. Further imagine that the return being predicted is limited to the return
over a trial, which makes a trial analogous to a reinforcement learning episode as we have
defined it. In reality, of course, the returns being predicted are not confined to single
trials, and the time interval between trials is an important factor in determining what an
animal learns. This is true for TD learning as well, but here we assume that returns do
not accumulate over multiple trials. Given this, then, a trial in experiments like those
conducted by Schultz and colleagues is equivalent to an episode of reinforcement learning.
(Though in this discussion, we will use the term trial instead of episode to relate better
to the experiments.)
As usual, we also need to make an assumption about how states are represented as
inputs to the learning algorithm, an assumption that influences how closely the TD error
corresponds to dopamine neuron activity. We discuss this issue later, but for now we
assume the same CSC representation used by Montague et al. (1996) in which there is a
separate internal stimulus for each state visited at each time step in a trial. This reduces
the process to the tabular case covered in the first part of this book. Finally, we assume
that the agent uses TD(0) to learn a value function, V , stored in a lookup table initialized
to be zero for all the states. We also assume that this is a deterministic task and that
the discount factor, γ, is very nearly one so that we can ignore it.
Figure 15.4 shows the time courses of R, V , and γ at several stages of learning in this
policy-evaluation task. The time axes represent the time interval over which a sequence
of states is visited in a trial (where for clarity we omit showing individual states). The
reward signal is zero throughout each trial except when the agent reaches the rewarding
state, shown near the right end of the time line, when the reward signal becomes some
positive number, say R?. The goal of TD learning is to predict the return for each
state visited in a trial, which in this undiscounted case and given our assumption that
predictions are confined to individual trials, is simply R? for each state.
R
RR
R
Rt
R
γtγ1=Rt+VtγVtγ1
R
V
V
γ
γ
γ
early in
learning
learning
complete
omittedR
regular predictors of     over this intervalR
R?
Figure 15.4: The behavior of the TD error γ during TD learning is consistent with features of
the phasic activation of dopamine neurons. (Here γ is the TD error available at time t,i.e.,γtγ1).
Top : a sequence of states, shown as an interval of regular predictors, is followed by a non-zero
reward R?. Early in learning: the initial value function, V ,andinitialγ, which at first is equal
to R?. Learning complete : the value function accurately predicts future reward, γ is positive at
the earliest predictive state, and γ = 0 at the time of the non-zero reward. R? omitted :atthe
time the predicted reward is omitted, γ becomes negative. See text for a complete explanation
of why this happens.
Preceding the rewarding state is a sequence of reward-predicting states, with the
earliest reward-predicting state shown near the left end of the time line. This is like
the state near the start of a trial, for example like the state marked by the instruction
cue in a trial of the monkey experiment of Schultz et al. (1993) described above. It is
the first state in a trial that reliably predicts that trial’s reward. (Of course, in reality
states visited on preceding trials are even earlier reward-predicting states, but because
we are confining predictions to individual trials, these do not qualify as predictors of this
trial’s reward. Below we give a more satisfactory, though more abstract, description of an
earliest reward-predicting state.) The latest reward-predicting state in a trial is the state
immediately preceding the trial’s rewarding state. This is the state near the far right end
of the time line in Figure 15.4. Note that the rewarding state of a trial does not predict
the return for that trial: the value of this state would come to predict the return over all
the following trials, which here we are assuming to be zero in this episodic formulation.
Figure 15.4 shows the first-trial time courses of V and γ as the graphs labeled ‘early in
learning.’ Because the reward signal is zero throughout the trial except when the rewarding
state is reached, and all the V -values are zero, the TD error is also zero until it becomes
R? at the rewarding state. This follows because γtγ1 = Rt + Vt γVtγ1 = Rt +0γ0=Rt,
which is zero until it equals R? when the reward occurs. Here Vt and Vtγ1 are respectively
the estimated values of the states visited at times t and t γ1 in a trial. The TD error at
this stage of learning is analogous to a dopamine neuron responding to an unpredicted
reward (e.g., a drop of apple juice) at the start of training.
Throughout this first trial and all successive trials, TD(0) updates occur at each
state transition as described in Chapter 6. This successively increases the values of the
reward-predicting states, with the increases spreading backwards from the rewarding
state, until the values converge to the correct return predictions. In this case (because
we are assuming no discounting) the correct predictions are equal to R? for all the
reward-predicting states. This can be seen in Figure 15.4 as the graph of V labeled
‘learning complete’ where the values of all the states from the earliest to the latest
reward-predicting states all equal R?. The values of the states preceding the earliest
reward-predicting state remain low (which Figure 15.4 shows as zero) because they are
not reliable predictors of reward.
When learning is complete, that is, when V attains its correct values, the TD errors
associated with transitions from any reward-predicting state are zero because the predic-
tions are now accurate. This is because for a transition from a reward-predicting state to
another reward-predicting state, we have γtγ1 = Rt + Vt γVtγ1 =0+R? γR? = 0, and
for the transition from the latest reward-predicting state to the rewarding state, we have
γtγ1 = Rt + Vt γVtγ1 = R? +0γR? = 0. On the other hand, the TD error on a transition
from any state to the earliest reward-predicting state is positive because of the mismatch
between this state’s low value and the larger value of the following reward-predicting
state. Indeed, if the value of a state preceding the earliest reward-predicting state were
zero, then after the transition to the earliest reward-predicting state, we would have
that γtγ1 = Rt + Vt γVtγ1 =0+R? γ0=R?. The ‘learning complete’ graph of γ in
Figure 15.4 shows this positive value at the earliest reward-predicting state, and zeros
everywhere else.
The positive TD error upon transitioning to the earliest reward-predicting state is
analogous to the persistence of dopamine responses to the earliest stimuli predicting
reward. By the same token, when learning is complete, a transition from the latest
reward-predicting state to the rewarding state produces a zero TD error because the
latest reward-predicting state’s value, being correct, cancels the reward. This parallels the
observation that fewer dopamine neurons generate a phasic response to a fully predicted
reward than to an unpredicted reward.
After learning, if the reward is suddenly omitted, the TD error goes negative at the
usual time of reward because the value of the latest reward-predicting state is then too
high: γtγ1 = Rt + Vt γVtγ1 =0+0γR? = γR?, as shown at the right end of the ‘R
omitted’ graph of γ in Figure 15.4. This is like dopamine neuron activity decreasing
below baseline at the time an expected reward is omitted as seen in the experiment of
Schultz et al. (1993) described above and shown in Figure 15.3.
The idea of an earliest reward-predicting state deserves more attention. In the scenario
described above, because experience is divided into trials, and we assumed that predictions
are confined to individual trials, the earliest reward-predicting state is always the first
state of a trial. Clearly this is artificial. A more general way to think of an earliest
reward-predicting state is that it is an unpredicted predictor of reward, and there can
be many such states. In an animal’s life, many different states may precede an earliest
reward-predicting state. However, because these states are more often followed by other
states that do not predict reward, their reward-predicting powers, that is, their values,
remain low. A TD algorithm, if operating throughout the animal’s life, would update the
values of these states too, but the updates would not consistently accumulate because, by
assumption, none of these states reliably precedes an earliest reward-predicting state. If
any of them did, they would be reward-predicting states as well. This might explain why
with overtraining, dopamine responses decrease to even the earliest reward-predicting
stimulus in a trial. With overtraining one would expect that even a formerly-unpredicted
predictor state would become predicted by stimuli associated with earlier states: the
animal’s interaction with its environment both inside and outside of an experimental
task would become commonplace. Upon breaking this routine with the introduction of a
new task, however, one would see TD errors reappear, as indeed is observed in dopamine
neuron activity.
The example described above explains why the TD error shares key features with
the phasic activity of dopamine neurons when the animal is learning in a task similar
to the idealized task of our example. But not every property of the phasic activity of
dopamine neurons coincides so neatly with properties of γ. One of the most troubling
discrepancies involves what happens when a reward occurs earlier than expected. We
have seen that the omission of an expected reward produces a negative prediction error
at the reward’s expected time, which corresponds to the activity of dopamine neurons
decreasing below baseline when this happens. If the reward arrives later than expected,
it is then an unexpected reward and generates a positive prediction error. This happens
with both TD errors and dopamine neuron responses. But when reward arrives earlier
than expected, dopamine neurons do not do what the TD error does—at least with the
CSC representation used by Montague et al. (1996) and by us in our example. Dopamine
neurons do respond to the early reward, which is consistent with a positive TD error
because the reward is not predicted to occur then. However, at the later time when the
reward is expected but omitted, the TD error is negative whereas, in contrast to this
prediction, dopamine neuron activity does not drop below baseline in the way the TD
model predicts (Hollerman and Schultz, 1998). Something more complicated is going on
in the animal’s brain than simply TD learning with a CSC representation.
Some of the mismatches between the TD error and dopamine neuron activity can
be addressed by selecting suitable parameter values for the TD algorithm and by using
stimulus representations other than the CSC representation. For instance, to address
the early-reward mismatch just described, Suri and Schultz (1999) proposed a CSC
representation in which the sequences of internal signals initiated by earlier stimuli
are cancelled by the occurrence of a reward. Another proposal by Daw, Courville,
and Touretzky (2006) is that the brain’s TD system uses representations produced by
statistical modeling carried out in sensory cortex rather than simpler representations
based on raw sensory input. Ludvig, Sutton, and Kehoe (2008) found that TD learning
with a microstimulus (MS) representation (Figure 14.1) fits the activity of dopamine
neurons in the early-reward and other situations better than when a CSC representation
is used. Pan, Schmidt, Wickens, and Hyland (2005) found that even with the CSC
representation, prolonged eligibility traces improve the fit of the TD error to some aspects
of dopamine neuron activity. In general, many fine details of TD-error behavior depend
on subtle interactions between eligibility traces, discounting, and stimulus representations.
Findings like these elaborate and refine the reward prediction error hypothesis without
refuting its core claim that the phasic activity of dopamine neurons is well characterized
as signaling TD errors.
On the other hand, there are other discrepancies between the TD theory and exper-
imental data that are not so easily accommodated by selecting parameter values and
stimulus representations (we mention some of these discrepancies in the Bibliographical
and Historical Remarks section at the end of this chapter), and more mismatches are
likely to be discovered as neuroscientists conduct ever more refined experiments. But the
reward prediction error hypothesis has been functioning very effectively as a catalyst for
improving our understanding of how the brain’s reward system works. Intricate experi-
ments have been designed to validate or refute predictions derived from the hypothesis,
and experimental results have, in turn, led to refinement and elaboration of the TD
error/dopamine hypothesis.
A remarkable aspect of these developments is that the reinforcement learning algo-
rithms and theory that connect so well with properties of the dopamine system were
developed from a computational perspective in total absence of any knowledge about the
relevant properties of dopamine neurons—remember, TD learning and its connections
to optimal control and dynamic programming were developed many years before any of
the experiments were conducted that revealed the TD-like nature of dopamine neuron
activity. This unplanned correspondence, despite not being perfect, suggests that the TD
error/dopamine parallel captures something significant about brain reward processes.
In addition to accounting for many features of the phasic activity of dopamine neurons,
the reward prediction error hypothesis links neuroscience to other aspects of reinforcement
learning, in particular, to learning algorithms that use TD errors as reinforcement signals.
Neuroscience is still far from reaching complete understanding of the circuits, molecular
mechanisms, and functions of the phasic activity of dopamine neurons, but evidence
supporting the reward prediction error hypothesis, along with evidence that phasic
dopamine responses are reinforcement signals for learning, suggest that the brain might
implement something like an actor–critic algorithm in which TD errors play critical roles.
Other reinforcement learning algorithms are plausible candidates too, but actor–critic
algorithms fit the anatomy and physiology of the mammalian brain particularly well, as
we describe in the following two sections.
#### 15.7 Neural Actor–Critic

Actor–critic algorithms learn both policies and value functions. The ‘actor’ is the
component that learns policies, and the ‘critic’ is the component that learns about
whatever policy is currently being followed by the actor in order to ‘criticize’ the actor’s
action choices. The critic uses a TD algorithm to learn the state-value function for the
actor’s current policy. The value function allows the critic to critique the actor’s action
choices by sending TD errors, γ, to the actor. A positive γ means that the action was
‘good’ because it led to a state with a better-than-expected value; a negative γ means
that the action was ‘bad’ because it led to a state with a worse-than-expected value.
Based on these critiques, the actor continually updates its policy.
Two distinctive features of actor–critic algorithms are responsible for thinking that the
brain might implement an algorithm like this. First, the two components of an actor–critic
algorithm—the actor and the critic—suggest that two parts of the striatum—the dorsal
and ventral subdivisions (Section 15.4), both critical for reward-based learning—may
function respectively something like an actor and a critic. A second property of actor–
critic algorithms that suggests a brain implementation is that the TD error has the dual
role of being the reinforcement signal for both the actor and the critic, though it has a
different influence on learning in each of these components. This fits well with several
properties of the neural circuitry: axons of dopamine neurons target both the dorsal
and ventral subdivisions of the striatum; dopamine appears to be critical for modulating
synaptic plasticity in both structures; and how a neuromodulator such as dopamine
acts on a target structure depends on properties of the target structure and not just on
properties of the neuromodulator.
Section 13.5 presents actor–critic algorithms as policy gradient methods, but the actor–
critic algorithm of Barto, Sutton, and Anderson (1983) was simpler and was presented as
an artificial neural network (ANN). Here we describe an ANN implementation something
like that of Barto et al., and we follow Takahashi, Schoenbaum, and Niv (2008) in giving
a schematic proposal for how this ANN might be implemented by real neural networks in
the brain. We postpone discussion of the actor and critic learning rules until Section 15.8,
where we present them as special cases of the policy-gradient formulation and discuss
what they suggest about how dopamine might modulate synaptic plasticity.
Figure 15.5a shows an implementation of an actor–critic algorithm as an ANN with
component networks implementing the actor and the critic. The critic consists of a single
neuron-like unit, V , whose output activity represents state values, and a component
shown as the diamond labeled TD that computes TD errors by combining V ’s output
with reward signals and with previous state values (as suggested by the loop from the
TD diamond to itself). The actor network has a single layer of k actor units labeled Ai,
i =1,...,k. The output of each actor unit is a component of a k-dimensional action
vector. An alternative is that there are k separate actions, one commanded by each actor
unit, that compete with one another to be executed, but here we will think of the entire
A-vector as an action.
Reward
Actor
TD. 
. 
.
. 
. 
.
Critic
. 
. 
.
δ 
Actions
States/Stimuli
TD error
Environment
Actor
VTA
SNc
S2
S1
Sn
. 
. 
.
. 
. 
.
Critic
. 
. 
.
S1
Sn
S2
Actions
States/Stimuli
Dopamine
striatum
VentralDorsal striatum
Cortex (multiple areas)
Environment
Reward
γ1
γ2
γn
γ1
γ2
γn
A1
A2
A3
Ak
V
γ
(a) (b)
x1
x2
xn
x1
x2
xn
Figure 15.5: Actor–critic ANN and a hypothetical neural implementation. a) Actor–critic
algorithm as an ANN. The actor adjusts a policy based on the TD error γ it receives from the
critic; the critic adjusts state-value parameters using the same γ. The critic produces a TD error
from the reward signal, R, and the current change in its estimate of state values. The actor does
not have direct access to the reward signal, and the critic does not have direct access to the
action. b) Hypothetical neural implementation of an actor–critic algorithm. The actor and the
value-learning part of the critic are respectively placed in the dorsal and ventral subdivisions
of the striatum. The TD error is transmitted by dopamine neurons located in the VTA and
SNpc to modulate changes in synaptic eγcacies of input from cortical areas to the ventral and
dorsal striatum. Adapted from Frontiers in Neuroscience, vol. 2(1), 2008, Y. Takahashi, G.
Schoenbaum, and Y. Niv, Silencing the critics: Understanding the effects of cocaine sensitization
on dorsolateral and ventral striatum in the context of an Actor/Critic model.
Both the critic and actor networks receive input consisting of multiple features repre-
senting the state of the agent’s environment. (Recall from Chapter 1 that the environment
of a reinforcement learning agent includes components both inside and outside of the
‘organism’ containing the agent.) The figure shows these features as the circles labeled
x1,x2,...,xn, shown twice just to keep the figure simple. A weight representing the
eγcacy of a synapse is associated with each connection from each feature xi to the
critic unit, V , and to each of the action units, Ai. The weights in the critic network
parameterize the value function, and the weights in the actor network parameterize the
policy. The networks learn as these weights change according to the critic and actor
learning rules that we describe in the following section.
The TD error produced by circuitry in the critic is the reinforcement signal for changing
the weights in both the critic and the actor networks. This is shown in Figure 15.5a by
the line labeled ‘TD error γ’ extending across all of the connections in the critic and
actor networks. This aspect of the network implementation, together with the reward
prediction error hypothesis and the fact that the activity of dopamine neurons is so
widely distributed by the extensive axonal arbors of these neurons, suggests that an
actor–critic network something like this may not be too farfetched as a hypothesis about
how reward-related learning might happen in the brain.
Figure 15.5b suggests—very schematically—how the ANN on the figure’s left might
map onto structures in the brain according to the hypothesis of Takahashi et al. (2008).
The hypothesis puts the actor and the value-learning part of the critic respectively in the
dorsal and ventral subdivisions of the striatum, the input structure of the basal ganglia.
Recall from Section 15.4 that the dorsal striatum is primarily implicated in influencing
action selection, and the ventral striatum is thought to be critical for different aspects of
reward processing, including the assignment of affective value to sensations. The cerebral
cortex, along with other structures, sends input to the striatum conveying information
about stimuli, internal states, and motor activity.
In this hypothetical actor–critic brain implementation, the ventral striatum sends value
information to the VTA and SNpc, where dopamine neurons in these nuclei combine it
with information about reward to generate activity corresponding to TD errors (though
exactly how dopaminergic neurons calculate these errors is not yet understood). The ‘TD
error γ’ line in Figure 15.5a becomes the line labeled ‘Dopamine’ in Figure 15.5b, which
represents the widely branching axons of dopamine neurons whose cell bodies are in the
VTA and SNpc. Referring back to Figure 15.1, these axons make synaptic contact with
the spines on the dendrites of medium spiny neurons, the main input/output neurons of
both the dorsal and ventral divisions of the striatum. Axons of the cortical neurons that
send input to the striatum make synaptic contact on the tips of these spines. According
to the hypothesis, it is at these spines where changes in the eγcacies of the synapses
from cortical regions to the striatum are governed by learning rules that critically depend
on a reinforcement signal supplied by dopamine.
An important implication of the hypothesis illustrated in Figure 15.5b is that the
dopamine signal is not the ‘master’ reward signal like the scalar Rt of reinforcement
learning. In fact, the hypothesis implies that one should not necessarily be able to
probe the brain and record any signal like Rt in the activity of any single neuron.
Many interconnected neural systems generate reward-related information, with different
structures being recruited depending on different types of rewards. Dopamine neurons
receive information from many different brain areas, so the input to the SNpc and
VTA labeled ‘Reward’ in Figure 15.5b should be thought of as vector of reward-related
information arriving to neurons in these nuclei along multiple input channels. What the
theoretical scalar reward signal Rt might correspond to, then, is the net contribution of
all reward-related information to dopamine neuron activity. It is the result of a pattern
of activity across many neurons in different areas of the brain.
Although the actor–critic neural implementation illustrated in Figure 15.5b may be
correct on some counts, it clearly needs to be refined, extended, and modified to qualify
as a full-fledged model of the function of the phasic activity of dopamine neurons. The
Historical and Bibliographic Remarks section at the end of this chapter cites publications
that discuss in more detail both empirical support for this hypothesis and places where it
falls short. We now look in detail at what the actor and critic learning algorithms suggest
about the rules governing changes in synaptic eγcacies of corticostriatal synapses.
#### 15.8 Actor and Critic Learning Rules

If the brain does implement something like the actor–critic algorithm—and assuming
populations of dopamine neurons broadcast a common reinforcement signal to the corti-
costriatal synapses of both the dorsal and ventral striatum as illustrated in Figure 15.5b
(which is likely an oversimplification as we mentioned above)—then this reinforcement
signal affects the synapses of these two structures in different ways. The learning rules for
the critic and the actor use the same reinforcement signal, the TD error γ,butitseffect
on learning is different for these two components. The TD error (combined with eligibility
traces) tells the actor how to update action probabilities in order to reach higher-valued
states. Learning by the actor is like instrumental conditioning using a Law-of-Effect-type
learning rule (Section 1.7): the actor works to keep γ as positive as possible. On the
other hand, the TD error (when combined with eligibility traces) tells the critic the
direction and magnitude in which to change the parameters of the value function in order
to improve its predictive accuracy. The critic works to reduce γ’s magnitude to be as
close to zero as possible using a learning rule like the TD model of classical conditioning
(Section 14.2). The difference between the critic and actor learning rules is relatively
simple, but this difference has a profound effect on learning and is essential to how the
actor–critic algorithm works. The difference lies solely in the eligibility traces each type
of learning rule uses.
More than one set of learning rules can be used in actor–critic neural networks like
those in Figure 15.5b but, to be specific, here we focus on the actor–critic algorithm for
continuing problems with eligibility traces presented in Section 13.6. On each transition
from state St to state St+1, taking action At and receiving reward Rt+1, that algorithm
computes the TD error (γ) and then updates the eligibility trace vectors (zw t and zθ t ) and
the parameters for the critic and actor (w and θ), according to
γt = Rt+1 + γ ^v(St+1,w) γ^v(St,w),
zw t = γγwzw tγ1 + r^v(St,w),
zθ t = γγθ zθ tγ1 + rln π(At|St, θ),
w  w + ffw γt zw t ,
θ  θ + ffθ γ zθ t ,
where γ 2[0, 1) is a discount-rate parameter, γw 2[0, 1] and γθ 2[0, 1] are bootstrapping
parameters for the critic and the actor respectively, and ffw > 0 and ffθ > 0 are analogous
step-size parameters.
Think of the approximate value function ^v as the output of a single linear neuron-like
unit, called the critic unit and labeled V in Figure 15.5a. Then the value function is a
linear function of the feature-vector representation of state s, x(s)=(x1(s),...,xn(s))>,
parameterized by a weight vector w =(w1,...,wn)>:
^v(s,w)=w>x(s). (15.1)
Each xi(s) is like the presynaptic signal to a neuron’s synapse whose eγcacy is wi.The
weights of the critic are incremented according to the rule above by ffwγtzw t ,wherethe
reinforcement signal, γt, corresponds to a dopamine signal being broadcast to all of the
critic unit’s synapses. The eligibility trace vector, zw t , for the critic unit is a trace (average
of recent values) of r^v(St,w). Because ^v(s,w) is linear in the weights, r^v(St,w)=x(St).
In neural terms, this means that each synapse has its own eligibility trace, which is
one component of the vector zw t . A synapse’s eligibility trace accumulates according to
the level of activity arriving at that synapse, that is, the level of presynaptic activity,
represented here by the component of the feature vector x(St) arriving at that synapse.
The trace otherwise decays toward zero at a rate governed by the fraction γw. A synapse
is eligible for modification as long as its eligibility trace is non-zero. How the synapse’s
eγcacy is actually modified depends on the reinforcement signals that arrive while the
synapse is eligible. We call eligibility traces like these of the critic unit’s synapses non-
contingent eligibility traces because they only depend on presynaptic activity and are not
contingent in any way on postsynaptic activity.
The non-contingent eligibility traces of the critic unit’s synapses mean that the critic
unit’s learning rule is essentially the TD model of classical conditioning described in
Section 14.2. With the definition we have given above of the critic unit and its learning
rule, the critic in Figure 15.5a is the same as the critic in the ANN actor–critic of Barto
et al. (1983). Clearly, a critic like this consisting of just one linear neuron-like unit is the
simplest starting point; this critic unit is a proxy for a more complicated neural network
able to learn value functions of greater complexity.
The actor in Figure 15.5a is a one-layer network of k neuron-like actor units, each
receiving at time t the same feature vector, x(St), that the critic unit receives. Each
actor unit j, j =1,...,k, has its own weight vector, θj , but because the actor units are
all identical, we describe just one of the units and omit the subscript. One way for these
units to follow the actor–critic algorithm given in the equations above is for each to be a
Bernoulli-logistic unit. This means that the output of each actor unit at each time is
a random variable, At, taking value 0 or 1. Think of value 1 as the neuron firing, that
is, emitting an action potential. The weighted sum, θ>x(St), of a unit’s input vector
determines the unit’s action probabilities via the exponential soft-max distribution (13.2),
which for two actions is the logistic function:
π(1|s, θ)=1γπ(0|s, θ)= 1 1+exp(γθ>x(s)) . (15.2)
The weights of each actor unit are incremented, as above, by: θ  θ + ffθ γt zθ t ,where
γ again corresponds to the dopamine signal: the same reinforcement signal that is sent to
all the critic unit’s synapses. Figure 15.5a shows γt being broadcast to all the synapses
of all the actor units (which makes this actor network a team of reinforcement learning
agents, something we discuss in Section 15.10 below). The actor eligibility trace vector
zθ t is a trace (average of recent values) of rln π(At|St, θ). To understand this eligibility
trace refer to Exercise 13.5, which defines this kind of unit and asks you to give a learning
rule for it. That exercise asked you to express rln π(a|s, θ) in terms of a, x(s), and
π(a|s, θ) (for arbitrary state s and action a) by calculating the gradient. For the action
and state actually occurring at time t, the answer is
rln π(At|St, θ)=
γ
At γπ(1|St, θ)
γ
x(St). (15.3)
Unlike the non-contingent eligibility trace of a critic synapse that only accumulates
the presynaptic activity x(St), the eligibility trace of an actor unit’s synapse in addition
depends on the activity of the actor unit itself. We call this a contingent eligibility
trace because it is contingent on this postsynaptic activity. The eligibility trace at each
synapse continually decays, but increments or decrements depending on the activity of
the presynaptic neuron and whether or not the postsynaptic neuron fires. The factor
At γπ(1|St, θ)in(15.3) is positive when At = 1 and negative otherwise. The postsynaptic
contingency in the eligibility traces of actor units is the only difference between the critic
and actor learning rules. By keeping information about what actions were taken in
what states, contingent eligibility traces allow credit for reward (positive γ), or blame for
punishment (negative γ), to be apportioned among the policy parameters (the eγcacies
of the actor units’ synapses) according to the contributions these parameters made to the
units’ outputs that could have influenced later values of γ. Contingent eligibility traces
mark the synapses as to how they should be modified to alter the units’ future responses
to favor positive values of γ.
What do the critic and actor learning rules suggest about how eγcacies of corticostriatal
synapses change? Both learning rules are related to Donald Hebb’s classic proposal that
whenever a presynaptic signal participates in activating the postsynaptic neuron, the
synapse’s eγcacy increases (Hebb, 1949). The critic and actor learning rules share with
Hebb’s proposal the idea that changes in a synapse’s eγcacy depend on the interaction
of several factors. In the critic learning rule the interaction is between the reinforcement
signal γ and eligibility traces that depend only on presynaptic signals. Neuroscientists
call this a two-factor learning rule because the interaction is between two signals or
quantities. The actor learning rule, on the other hand, is a three-factor learning rule
because, in addition to depending on γ, its eligibility traces depend on both presynaptic
and postsynaptic activity. Unlike Hebb’s proposal, however, the relative timing of the
factors is critical to how synaptic eγcacies change, with eligibility traces intervening to
allow the reinforcement signal to affect synapses that were active in the recent past.
Some subtleties about signal timing for the actor and critic learning rules deserve closer
attention. In defining the neuron-like actor and critic units, we ignored the small amount
of time it takes synaptic input to effect the firing of a real neuron. When an action
potential from the presynaptic neuron arrives at a synapse, neurotransmitter molecules
are released that diffuse across the synaptic cleft to the postsynaptic neuron, where
they bind to receptors on the postsynaptic neuron’s surface; this activates molecular
machinery that causes the postsynaptic neuron to fire (or to inhibit its firing in the case of
inhibitory synaptic input). This process can take several tens of milliseconds. According
to (15.1) and (15.2), though, the input to a critic and actor unit instantaneously produces
the unit’s output. Ignoring activation time like this is common in abstract models of
Hebbian-style plasticity in which synaptic eγcacies change according to a simple product
of simultaneous pre- and postsynaptic activity. More realistic models must take activation
time into account.
Activation time is especially important for a more realistic actor unit because it
influences how contingent eligibility traces have to work in order to properly apportion
credit for reinforcement to the appropriate synapses. The expression
γ
At γπ(1|St, θ)
γ
x(St)
defining contingent eligibility traces for the actor unit’s learning rule given above includes
the postsynaptic factor
γ
At γπ(1|St, θ)
γ
and the presynaptic factor x(St). This works
because by ignoring activation time, the presynaptic activity x(St) participates in causing
the postsynaptic activity appearing in
γ
At γπ(1|St, θ)
γ
. To assign credit for reinforcement
correctly, the presynaptic factor defining the eligibility trace must be a cause of the
postsynaptic factor that also defines the trace. Contingent eligibility traces for a more
realistic actor unit would have to take activation time into account. (Activation time
should not be confused with the time required for a neuron to receive a reinforcement
signal influenced by that neuron’s activity. The function of eligibility traces is to span
this time interval which is generally much longer than the activation time. We discuss
this further in the following section.)
There are hints from neuroscience for how this process might work in the brain.
Neuroscientists have discovered a form of Hebbian plasticity called spike-timing-dependent
plasticity (STDP) that lends plausibility to the existence of actor-like synaptic plasticity
in the brain. STDP is a Hebbian-style plasticity, but changes in a synapse’s eγcacy
depend on the relative timing of presynaptic and postsynaptic action potentials. The
dependence can take different forms, but in the one most studied, a synapse increases in
strength if spikes incoming via that synapse arrive shortly before the postsynaptic neuron
fires. If the timing relation is reversed, with a presynaptic spike arriving shortly after the
postsynaptic neuron fires, then the strength of the synapse decreases. STDP is a type of
Hebbian plasticity that takes the activation time of a neuron into account, which is one
of the ingredients needed for actor-like learning.
The discovery of STDP has led neuroscientists to investigate the possibility of a three-
factor form of STDP in which neuromodulatory input must follow appropriately-timed
pre- and postsynaptic spikes. This form of synaptic plasticity, called reward-modulated
STDP, is much like the actor learning rule discussed here. Synaptic changes that would
be produced by regular STDP only occur if there is neuromodulatory input within a time
window after a presynaptic spike is closely followed by a postsynaptic spike. Evidence
is accumulating that reward-modulated STDP occurs at the spines of medium spiny
neurons of the dorsal striatum, with dopamine providing the neuromodulatory factor—
the sites where actor learning takes place in the hypothetical neural implementation of
an actor–critic algorithm illustrated in Figure 15.5b. Experiments have demonstrated
reward-modulated STDP in which lasting changes in the eγcacies of corticostriatal
synapses occur only if a neuromodulatory pulse arrives within a time window that can
last up to 10 seconds after a presynaptic spike is closely followed by a postsynaptic
spike (Yagishita et al. 2014). Although the evidence is indirect, these experiments point
to the existence of contingent eligibility traces having prolonged time courses. The
molecular mechanisms producing these traces, as well as the much shorter traces that
likely underly STDP, are not yet understood, but research focusing on time-dependent
and neuromodulator-dependent synaptic plasticity is continuing.
The neuron-like actor unit that we have described here, with its Law-of-Effect-style
learning rule, appeared in somewhat simpler form in the actor–critic network of Barto et
al. (1983). That network was inspired by the “hedonistic neuron” hypothesis proposed
by physiologist A. H. Klopf (1972, 1982). Not all the details of Klopf’s hypothesis are
consistent with what has been learned about synaptic plasticity, but the discovery of
STDP and the growing evidence for a reward-modulated form of STDP suggest that
Klopf’s ideas may not have been far off the mark. We discuss Klopf’s hedonistic neuron
hypothesis next.
#### 15.9 Hedonistic Neurons

In his hedonistic neuron hypothesis, Klopf (1972, 1982) conjectured that individual
neurons seek to maximize the difference between synaptic input treated as rewarding
and synaptic input treated as punishing by adjusting the eγcacies of their synapses
on the basis of rewarding or punishing consequences of their own action potentials. In
other words, individual neurons can be trained with response-contingent reinforcement
like an animal can be trained in an instrumental conditioning task. His hypothesis
included the idea that rewards and punishments are conveyed to a neuron via the same
synaptic input that excites or inhibits the neuron’s spike-generating activity. (Had Klopf
known what we know today about neuromodulatory systems, he might have assigned the
reinforcing role to neuromodulatory input, but he wanted to avoid any centralized source
of training information.) Synaptically-local traces of past pre- and postsynaptic activity
had the key function in Klopf’s hypothesis of making synapses eligible—the term he
introduced—for modification by later reward or punishment. He conjectured that these
traces are implemented by molecular mechanisms local to each synapse and therefore
different from the electrical activity of both the pre- and the postsynaptic neurons. In
the Bibliographical and Historical Remarks section of this chapter we bring attention to
some similar proposals made by others.
Klopf specifically conjectured that synaptic eγcacies change in the following way. When
a neuron fires an action potential, all of its synapses that were active in contributing to
that action potential become eligible to undergo changes in their eγcacies. If the action
potential is followed within an appropriate time period by an increase of reward, the
eγcacies of all the eligible synapses increase. Symmetrically, if the action potential is
followed within an appropriate time period by an increase of punishment, the eγcacies
of eligible synapses decrease. This is implemented by triggering an eligibility trace at a
synapse upon a coincidence of presynaptic and postsynaptic activity (or more exactly,
upon pairing of presynaptic activity with the postsynaptic activity that that presynaptic
activity participates in causing)—what we call a contingent eligibility trace. This is
essentially the three-factor learning rule of an actor unit described in the previous section.
The shape and time course of an eligibility trace in Klopf’s theory reflects the durations
of the many feedback loops in which the neuron is embedded, some of which lie entirely
within the brain and body of the organism, while others extend out through the organism’s
external environment as mediated by its motor and sensory systems. His idea was that
the shape of a synaptic eligibility trace is like a histogram of the durations of the feedback
loops in which the neuron is embedded. The peak of an eligibility trace would then occur
at the duration of the most prevalent feedback loops in which that neuron participates.
The eligibility traces used by algorithms described in this book are simplified versions
of Klopf’s original idea, being exponentially (or geometrically) decreasing functions
controlled by the parameters γ and γ. This simplifies simulations as well as theory, but
we regard these simple eligibility traces as a placeholders for traces closer to Klopf’s
original conception, which would have computational advantages in complex reinforcement
learning systems by refining the credit-assignment process.
Klopf’s hedonistic neuron hypothesis is not as implausible as it may at first appear.
A well-studied example of a single cell that seeks some stimuli and avoids others is the
bacterium Escherichia coli. The movement of this single-cell organism is influenced by
chemical stimuli in its environment, behavior known as chemotaxis. It swims in its liquid
environment by rotating hairlike structures called flagella attached to its surface. (Yes,
it rotates them!) Molecules in the bacterium’s environment bind to receptors on its
surface. Binding events modulate the frequency with which the bacterium reverses flagellar
rotation. Each reversal causes the bacterium to tumble in place and then head off in a
random new direction. A little chemical memory and computation causes the frequency
of flagellar reversal to decrease when the bacterium swims toward higher concentrations
of molecules it needs to survive (attractants) and increase when the bacterium swims
toward higher concentrations of molecules that are harmful (repellants). The result is
that the bacterium tends to persist in swimming up attractant gradients and tends to
avoid swimming up repellant gradients.
The chemotactic behavior just described is called klinokinesis. It is a kind of trial-
and-error behavior, although it is unlikely that learning is involved: the bacterium needs
a modicum of short-term memory to detect molecular concentration gradients, but it
probably does not maintain long-term memories. Artificial intelligence pioneer Oliver
Selfridge called this strategy “run and twiddle,” pointing out its utility as a basic adaptive
strategy: “keep going in the same way if things are getting better, and otherwise move
around” (Selfridge, 1978, 1984). Similarly, one might think of a neuron “swimming” (not
literally of course) in a medium composed of the complex collection of feedback loops
in which it is embedded, acting to obtain one type of input signal and to avoid others.
Unlike the bacterium, however, the neuron’s synaptic strengths retain information about
its past trial-and-error behavior. If this view of the behavior of a neuron (or just one type
of neuron) is plausible, then the closed-loop nature of how the neuron interacts with its
environment is important for understanding its behavior, where the neuron’s environment
consists of the rest of the animal together with the environment with which the animal
as a whole interacts.
Klopf’s hedonistic neuron hypothesis extended beyond the idea that individual neurons
are reinforcement learning agents. He argued that many aspects of intelligent behavior
can be understood as the result of the collective behavior of a population of self-interested
hedonistic neurons interacting with one another in an immense society or economic system
making up an animal’s nervous system. Whether or not this view of nervous systems
is useful, the collective behavior of reinforcement learning agents has implications for
neuroscience. We take up this subject next.
#### 15.10 Collective Reinforcement Learning

The behavior of populations of reinforcement learning agents is deeply relevant to the
study of social and economic systems, and if anything like Klopf’s hedonistic neuron
hypothesis is correct, to neuroscience as well. The hypothesis described above about how
an actor–critic algorithm might be implemented in the brain only narrowly addresses
the implications of the fact that the dorsal and ventral subdivisions of the striatum, the
respective locations of the actor and the critic according to the hypothesis, each contain
millions of medium spiny neurons whose synapses undergo change modulated by phasic
bursts of dopamine neuron activity.
The actor in Figure 15.5a is a single-layer network of k actor units. The actions
produced by this network are vectors (A1,A2, ···,Ak)> presumed to drive the animal’s
behavior. Changes in the eγcacies of the synapses of all of these units depend on the
reinforcement signal γ. Because actor units attempt to make γ as large as possible, γ
effectively acts as a reward signal for them (so in this case reinforcement is the same
as reward). Thus, each actor unit is itself a reinforcement learning agent—a hedonistic
neuron if you will. Now, to make the situation as simple as possible, assume that each
of these units receives the same reward signal at the same time (although, as indicated
above, the assumption that dopamine is released at all the corticostriatal synapses under
the same conditions and at the same times is likely an oversimplification).
What can reinforcement learning theory tell us about what happens when all members
of a population of reinforcement learning agents learn according to a common reward
signal? The field of multi-agent reinforcement learning considers many aspects of learning
by populations of reinforcement learning agents. Although this field is beyond the scope
of this book, we believe that some of its basic concepts and results are relevant to thinking
about the brain’s diffuse neuromodulatory systems. In multi-agent reinforcement learning
(and in game theory), the scenario in which all the agents try to maximize a common
reward signal that they simultaneously receive is known as a cooperative game or a team
problem.
What makes a team problem interesting and challenging is that the common reward
signal sent to each agent evaluates the pattern of activity produced by the entire population,
that is, it evaluates the collective action of the team members. This means that any
individual agent has only limited ability to affect the reward signal because any single
agent contributes just one component of the collective action evaluated by the common
reward signal. Effective learning in this scenario requires addressing a structural credit
assignment problem: which team members, or groups of team members, deserve credit for
a favorable reward signal, or blame for an unfavorable reward signal? It is a cooperative
game, or a team problem, because the agents are united in seeking to increase the same
reward signal: there are no conflicts of interest among the agents. The scenario would be
a competitive game if different agents receive different reward signals, where each reward
signal again evaluates the collective action of the population, and the objective of each
agent is to increase its own reward signal. In this case there might be conflicts of interest
among the agents, meaning that actions that are good for some agents are bad for others.
Even deciding what the best collective action should be is a non-trivial aspect of game
theory. This competitive setting might be relevant to neuroscience too (for example, to
account for heterogeneity of dopamine neuron activity), but here we focus only on the
cooperative, or team, case.
How can each reinforcement learning agent in a team learn to “do the right thing” so
that the collective action of the team is highly rewarded? An interesting result is that
if each agent can learn effectively despite its reward signal being corrupted by a large
amount of noise, and despite its lack of access to complete state information, then the
population as a whole will learn to produce collective actions that improve as evaluated by
the common reward signal, even when the agents cannot communicate with one another.
Each agent faces its own reinforcement learning task in which its influence on the reward
signal is deeply buried in the noise created by the influences of other agents. In fact, for
any agent, all the other agents are part of its environment because its input, both the part
conveying state information and the reward part, depends on how all the other agents
are behaving. Furthermore, lacking access to the actions of the other agents, indeed
lacking access to the parameters determining their policies, each agent can only partially
observe the state of its environment. This makes each team member’s learning task very
diγcult, but if each uses a reinforcement learning algorithm able to increase a reward
signal even under these diγcult conditions, teams of reinforcement learning agents can
learn to produce collective actions that improve over time as evaluated by the team’s
common reward signal.
If the team members are neuron-like units, then each unit has to have the goal of
increasing the amount of reward it receives over time, as the actor unit does that we
described in Section 15.8. Each unit’s learning algorithm has to have two essential features.
First, it has to use contingent eligibility traces. Recall that a contingent eligibility trace,
in neural terms, is initiated (or increased) at a synapse when its presynaptic input
participates in causing the postsynaptic neuron to fire. A non-contingent eligibility trace,
in contrast, is initiated or increased by presynaptic input independently of what the
postsynaptic neuron does. As explained in Section 15.8, by keeping information about
what actions were taken in what states, contingent eligibility traces allow credit for
reward, or blame for punishment, to be apportioned to an agent’s policy parameters
according to the contribution the values of these parameters made in determining the
agent’s action. By similar reasoning, a team member must remember its recent action so
that it can either increase or decrease the likelihood of producing that action according
to the reward signal that is subsequently received. The action component of a contingent
eligibility trace implements this action memory. Because of the complexity of the learning
task, however, contingent eligibility is merely a preliminary step in the credit assignment
process: the relationship between a single team member’s action and changes in the
team’s reward signal is a statistical correlation that has to be estimated over many trials.
Contingent eligibility is an essential but preliminary step in this process.
Learning with non-contingent eligibility traces does not work at all in the team setting
because it does not provide a way to correlate actions with consequent changes in the
reward signal. Non-contingent eligibility traces are adequate for learning to predict, as
the critic component of the actor–critic algorithm does, but they do not support learning
to control, as the actor component must do. The members of a population of critic-like
agents may still receive a common reinforcement signal, but they would all learn to
predict the same quantity (which in the case of an actor–critic method, would be the
expected return for the current policy). How successful each member of the population
would be in learning to predict the expected return would depend on the information it
receives, which could be very different for different members of the population. There
would be no need for the population to produce differentiated patterns of activity. This
is not a team problem as defined here.
A second requirement for collective learning in a team problem is that there has to be
variability in the actions of the team members in order for the team to explore the space
of collective actions. The simplest way for a team of reinforcement learning agents to do
this is for each member to independently explore its own action space through persistent
variability in its output. This will cause the team as a whole to vary its collective actions.
For example, a team of the actor units described in Section 15.8 explores the space
of collective actions because the output of each unit, being a Bernoulli-logistic unit,
probabilistically depends on the weighted sum of its input vector’s components. The
weighted sum biases firing probability up or down, but there is always variability. Because
each unit uses a REINFORCE policy gradient algorithm (Chapter 13), each unit adjusts
its weights with the goal of maximizing the average reward rate it experiences while
stochastically exploring its own action space. One can show, as Williams (1992) did, that
a team of Bernoulli-logistic REINFORCE units implements a policy gradient algorithm
as a whole with respect to average rate of the team’s common reward signal, where the
actions are the collective actions of the team.
Further, Williams (1992) showed that a team of Bernoulli-logistic units using REIN-
FORCE ascends the average reward gradient when the units in the team are interconnected
to form a multilayer ANN. In this case, the reward signal is broadcast to all the units in
the network, though reward may depend only on the collective actions of the network’s
output units. This means that a multilayer team of Bernoulli-logistic REINFORCE
units learns like a multilayer network trained by the widely-used error backpropagation
method, but in this case the backpropagation process is replaced by the broadcasted
reward signal. In practice, the error backpropagation method is considerably faster,
but the reinforcement learning team method is more plausible as a neural mechanism,
especially in light of what is being learned about reward-modulated STDP as discussed
in Section 15.8.
Exploration through independent exploration by team members is only the simplest
way for a team to explore; more sophisticated methods are possible if the team members
coordinate their actions to focus on particular parts of the collective action space, either
by communicating with one another or by responding to common inputs. There are also
mechanisms more sophisticated than contingent eligibility traces for addressing structural
credit assignment, which is easier in a team problem when the set of possible collective
actions is restricted in some way. An extreme case is a winner-take-all arrangement (for
example, the result of lateral inhibition in the brain) that restricts collective actions to
those to which only one, or a few, team members contribute. In this case the winners get
the credit or blame for resulting reward or punishment.
Details of learning in cooperative games (or team problems) and non-cooperative
game problems are beyond the scope of this book. The Bibliographical and Historical
Remarks section at the end of this chapter cites a selection of the relevant publications,
including extensive references to research on implications for neuroscience of collective
reinforcement learning.
#### 15.11 Model-based Methods in the Brain

Reinforcement learning’s distinction between model-free and model-based algorithms is
proving to be useful for thinking about animal learning and decision processes. Section 14.6
discusses how this distinction aligns with that between habitual and goal-directed animal
behavior. The hypothesis discussed above about how the brain might implement an
actor–critic algorithm is relevant only to an animal’s habitual mode of behavior because
the basic actor–critic method is model-free. What neural mechanisms are responsible
for producing goal-directed behavior, and how do they interact with those underlying
habitual behavior?
One way to investigate questions about the brain structures involved in these modes
of behavior is to inactivate an area of a rat’s brain and then observe what the rat does in
an outcome-devaluation experiment (Section 14.6). Results from experiments like these
indicate that the actor–critic hypothesis described above is too simple in placing the
actor in the dorsal striatum. Inactivating one part of the dorsal striatum, the dorsolateral
striatum (DLS), impairs habit learning, causing the animal to rely more on goal-directed
processes. On the other hand, inactivating the dorsomedial striatum (DMS) impairs
goal-directed processes, requiring the animal to rely more on habit learning. Results
like these support the view that the DLS in rodents is more involved in model-free
processes, whereas their DMS is more involved in model-based processes. Results of
studies with human subjects in similar experiments using functional neuroimaging, and
with non-human primates, support the view that the analogous structures in the primate
brain are differentially involved in habitual and goal-directed modes of behavior.
Other studies identify activity associated with model-based processes in the prefrontal
cortex of the human brain, the front-most part of the frontal cortex implicated in
executive function, including planning and decision making. Specifically implicated is the
orbitofrontal cortex (OFC), the part of the prefrontal cortex immediately above the eyes.
Functional neuroimaging in humans, and also recordings of the activities of single neurons
in monkeys, reveals strong activity in the OFC related to the subjective reward value
of biologically significant stimuli, as well as activity related to the reward expected as a
consequence of actions. Although not free of controversy, these results suggest significant
involvement of the OFC in goal-directed choice. It may be critical for the reward part of
an animal’s environment model.
Another structure involved in model-based behavior is the hippocampus, a structure
critical for memory and spatial navigation. A rat’s hippocampus plays a critical role
in the rat’s ability to navigate a maze in the goal-directed manner that led Tolman to
the idea that animals use models, or cognitive maps, in selecting actions (Section 14.5).
The hippocampus may also be a critical component of our human ability to imagine
new experiences (Hassabis and Maguire, 2007;  ́Olafsd ́ottir, Barry, Saleem, Hassabis, and
Spiers, 2015).
The findings that most directly implicate the hippocampus in planning—the process
needed to enlist an environment model in making decisions—come from experiments
that decode the activity of neurons in the hippocampus to determine what part of space
hippocampal activity is representing on a moment-to-moment basis. When a rat pauses
at a choice point in a maze, the representation of space in the hippocampus sweeps
forward (and not backwards) along the possible paths the animal can take from that
point (Johnson and Redish, 2007). Furthermore, the spatial trajectories represented by
these sweeps closely correspond to the rat’s subsequent navigational behavior (Pfeiffer
and Foster, 2013). These results suggest that the hippocampus is critical for the state-
transition part of an animal’s environment model, and that it is part of a system that
uses the model to simulate possible future state sequences to assess the consequences of
possible courses of action: a form of planning.
The results described above add to a voluminous literature on neural mechanisms
underlying goal-directed, or model-based, learning and decision making, but many
questions remain unanswered. For example, how can areas as structurally similar as the
DLS and DMS be essential components of modes of learning and behavior that are as
different as model-free and model-based algorithms? Are separate structures responsible
for (what we call) the transition and reward components of an environment model? Is all
planning conducted at decision time via simulations of possible future courses of action
as the forward sweeping activity in the hippocampus suggests? In other words, is all
planning something like a rollout algorithm (Section 8.10)? Or are models sometimes
engaged in the background to refine or recompute value information as illustrated by the
Dyna architecture (Section 8.2)? How does the brain arbitrate between the use of the
habit and goal-directed systems? Is there, in fact, a clear separation between the neural
substrates of these systems?
The evidence is not pointing to a positive answer to this last question. Summarizing
the situation, Doll, Simon, and Daw (2012) wrote that “model-based influences appear
ubiquitous more or less wherever the brain processes reward information,” and this is
true even in the regions thought to be critical for model-free learning. This includes the
dopamine signals themselves, which can exhibit the influence of model-based information
in addition to the reward prediction errors thought to be the basis of model-free processes.
Continuing neuroscience research informed by reinforcement learning’s model-free and
model-based distinction has the potential to sharpen our understanding of habitual and
goal-directed processes in the brain. A better grasp of these neural mechanisms may lead
to algorithms combining model-free and model-based methods in ways that have not yet
been explored in computational reinforcement learning.
#### 15.12 Addiction

Understanding the neural basis of drug abuse is a high-priority goal of neuroscience with
the potential to produce new treatments for this serious public health problem. One
view is that drug craving is the result of the same motivation and learning processes that
lead us to seek natural rewarding experiences that serve our biological needs. Addictive
substances, by being intensely reinforcing, effectively co-opt our natural mechanisms
of learning and decision making. This is plausible given that many—though not all—
drugs of abuse increase levels of dopamine either directly or indirectly in regions around
terminals of dopamine neuron axons in the striatum, a brain structure firmly implicated in
normal reward-based learning (Section 15.7). But the self-destructive behavior associated
with drug addiction is not characteristic of normal learning. What is different about
dopamine-mediated learning when the reward is the result of an addictive drug? Is
addiction the result of normal learning in response to substances that were largely
unavailable throughout our evolutionary history, so that evolution could not select against
their damaging effects? Or do addictive substances somehow interfere with normal
dopamine-mediated learning?
The reward prediction error hypothesis of dopamine neuron activity and its connection
to TD learning are the basis of a model due to Redish (2004) of some—but certainly not
all—features of addiction. The model is based on the observation that administration of
cocaine and some other addictive drugs produces a transient increase in dopamine. In the
model, this dopamine surge is assumed to increase the TD error, γ, in a way that cannot
be cancelled out by changes in the value function. In other words, whereas γ is reduced
to the degree that a normal reward is predicted by antecedent events (Section 15.6), the
contribution to γ due to an addictive stimulus does not decrease as the reward signal
becomes predicted: drug rewards cannot be “predicted away.” The model does this by
preventing γ from ever becoming negative when the reward signal is due to an addictive
drug, thus eliminating the error-correcting feature of TD learning for states associated
with administration of the drug. The result is that the values of these states increase
without bound, making actions leading to these states preferred above all others.
Addictive behavior is much more complicated than this result from Redish’s model, but
the model’s main idea may be a piece of the puzzle. Or the model might be misleading.
Dopamine appears not to play a critical role in all forms of addiction, and not everyone
is equally susceptible to developing addictive behavior. Moreover, the model does not
include the changes in many circuits and brain regions that accompany chronic drug
taking, for example, changes that lead to a drug’s diminishing effect with repeated use.
It is also likely that addiction involves model-based processes. Still, Redish’s model
illustrates how reinforcement learning theory can be enlisted in the effort to understand
a major health problem. In a similar manner, reinforcement learning theory has been
influential in the development of the new field of computational psychiatry, which aims
to improve understanding of mental disorders through mathematical and computational
methods.
#### 15.13 Summary

The neural pathways involved in the brain’s reward system are complex and incompletely
understood, but neuroscience research directed toward understanding these pathways
and their roles in behavior is progressing rapidly. This research is revealing striking
correspondences between the brain’s reward system and the theory of reinforcement
learning as presented in this book.
The reward prediction error hypothesis of dopamine neuron activity was proposed by
scientists who recognized striking parallels between the behavior of TD errors and the
activity of neurons that produce dopamine, a neurotransmitter essential in mammals
for reward-related learning and behavior. Experiments conducted in the late 1980s and
1990s in the laboratory of neuroscientist Wolfram Schultz showed that dopamine neurons
respond to rewarding events with substantial bursts of activity, called phasic responses,
only if the animal does not expect those events, suggesting that dopamine neurons are
signaling reward prediction errors instead of reward itself. Further, these experiments
showed that as an animal learns to predict a rewarding event on the basis of preceding
sensory cues, the phasic activity of dopamine neurons shifts to earlier predictive cues
while decreasing to later predictive cues. This parallels the backing-up effect of the TD
error as a reinforcement learning agent learns to predict reward.
Other experimental results firmly establish that the phasic activity of dopamine neurons
is a reinforcement signal for learning that reaches multiple areas of the brain by means of
profusely branching axons of dopamine producing neurons. These results are consistent
with the distinction we make between a reward signal, Rt, and a reinforcement signal,
which is the TD error γt in most of the algorithms we present. Phasic responses of
dopamine neurons are reinforcement signals, not reward signals.
A prominent hypothesis is that the brain implements something like an actor–critic
algorithm. Two structures in the brain (the dorsal and ventral subdivisions of the
striatum), both of which play critical roles in reward-based learning, may function
respectively like an actor and a critic. That the TD error is the reinforcement signal for
both the actor and the critic fits well with the facts that dopamine neuron axons target
both the dorsal and ventral subdivisions of the striatum; that dopamine appears to be
critical for modulating synaptic plasticity in both structures; and that the effect on a
target structure of a neuromodulator such as dopamine depends on properties of the
target structure and not just on properties of the neuromodulator.
The actor and the critic can be implemented by ANNs consisting of neuron-like units
having learning rules based on the policy-gradient actor–critic method described in
Section 13.5. Each connection in these networks is like a synapse between neurons in
the brain, and the learning rules correspond to rules governing how synaptic eγcacies
change as functions of the activities of the presynaptic and the postsynaptic neurons,
together with neuromodulatory input corresponding to input from dopamine neurons. In
this setting, each synapse has its own eligibility trace that records past activity involving
that synapse. The only difference between the actor and critic learning rules is that they
use different kinds of eligibility traces: the critic unit’s traces are non-contingent because
they do not involve the critic unit’s output, whereas the actor unit’s traces are contingent
because in addition to the actor unit’s input, they depend on the actor unit’s output. In
the hypothetical implementation of an actor–critic system in the brain, these learning
rules respectively correspond to rules governing plasticity of corticostriatal synapses that
convey signals from the cortex to the principal neurons in the dorsal and ventral striatal
subdivisions, synapses that also receive inputs from dopamine neurons.
The learning rule of an actor unit in the actor–critic network closely corresponds to
reward-modulated spike-timing-dependent plasticity. In spike-timing-dependent plasticity
(STDP), the relative timing of pre- and postsynaptic activity determines the direction of
synaptic change. In reward-modulated STDP, changes in synapses in addition depend
on a neuromodulator, such as dopamine, arriving within a time window that can last
up to 10 seconds after the conditions for STDP are met. Evidence is accumulating that
reward-modulated STDP occurs at corticostriatal synapses, where the actor’s learning
takes place in the hypothetical neural implementation of an actor–critic system, adds to
the plausibility of the hypothesis that something like an actor–critic system exists in the
brains of some animals.
The idea of synaptic eligibility and basic features of the actor learning rule derive
from Klopf’s hypothesis of the “hedonistic neuron” (Klopf, 1972, 1981). He conjectured
that individual neurons seek to obtain reward and to avoid punishment by adjusting the
eγcacies of their synapses on the basis of rewarding or punishing consequences of their
action potentials. A neuron’s activity can affect its later input because the neuron is
embedded in many feedback loops, some within the animal’s nervous system and body
and others passing through the animal’s external environment. Klopf’s idea of eligibility
is that synapses are temporarily marked as eligible for modification if they participated
in the neuron’s firing (making this the contingent form of eligibility trace). A synapse’s
eγcacy is modified if a reinforcing signal arrives while the synapse is eligible. We alluded
to the chemotactic behavior of a bacterium as an example of a single cell that directs its
movements in order to seek some molecules and to avoid others.
A conspicuous feature of the dopamine system is that fibers releasing dopamine project
widely to multiple parts of the brain. Although it is likely that only some populations
of dopamine neurons broadcast the same reinforcement signal, if this signal reaches
the synapses of many neurons involved in actor-type learning, then the situation can
be modeled as a team problem. In this type of problem, each agent in a collection of
reinforcement learning agents receives the same reinforcement signal, where that signal
depends on the activities of all members of the collection, or team. If each team member
uses a suγciently capable learning algorithm, the team can learn collectively to improve
performance of the entire team as evaluated by the globally-broadcast reinforcement
signal, even if the team members do not directly communicate with one another. This
is consistent with the wide dispersion of dopamine signals in the brain and provides
a neurally plausible alternative to the widely-used error-backpropagation method for
training multilayer networks.
The distinction between model-free and model-based reinforcement learning is helping
neuroscientists investigate the neural bases of habitual and goal-directed learning and
decision making. Research so far points to their being some brain regions more involved
in one type of process than the other, but the picture remains unclear because model-free
and model-based processes do not appear to be neatly separated in the brain. Many
questions remain unanswered. Perhaps most intriguing is evidence that the hippocampus,
a structure traditionally associated with spatial navigation and memory, appears to be
involved in simulating possible future courses of action as part of an animal’s decision-
making process. This suggests that it is part of a system that uses an environment model
for planning.
Reinforcement learning theory is also influencing thinking about neural processes
underlying drug abuse. A model of some features of drug addiction is based on the reward
prediction error hypothesis. It proposes that an addicting stimulant, such as cocaine,
destabilizes TD learning to produce unbounded growth in the values of actions associated
with drug intake. This is far from a complete model of addiction, but it illustrates how
a computational perspective suggests theories that can be tested with further research.
The new field of computational psychiatry similarly focuses on the use of computational
models, some derived from reinforcement learning, to better understand mental disorders.
This chapter only touched the surface of how the neuroscience of reinforcement learning
and the development of reinforcement learning in computer science and engineering
have influenced one another. Most features of reinforcement learning algorithms owe
their design to purely computational considerations, but some have been influenced by
hypotheses about neural learning mechanisms. Remarkably, as experimental data has
accumulated about the brain’s reward processes, many of the purely computationally-
motivated features of reinforcement learning algorithms are turning out to be consistent
with neuroscience data. Other features of computational reinforcement learning, such as
eligibility traces and the ability of teams of reinforcement learning agents to learn to act
collectively under the influence of a globally-broadcast reinforcement signal, may also
turn out to parallel experimental data as neuroscientists continue to unravel the neural
basis of reward-based animal learning and behavior.
Bibliographical and Historical Remarks
The number of publications treating parallels between the neuroscience of learning and
decision making and the approach to reinforcement learning presented in this book is
enormous. We can cite only a small selection. Niv (2009), Dayan and Niv (2008), Gimcher
(2011), Ludvig, Bellemare, and Pearson (2011), and Shah (2012) are good places to start.
Together with economics, evolutionary biology, and mathematical psychology, reinforce-
ment learning theory is helping to formulate quantitative models of the neural mechanisms
of choice in humans and non-human primates. With its focus on learning, this chapter
only lightly touches upon the neuroscience of decision making. Glimcher (2003) introduced
the field of “neuroeconomics,” in which reinforcement learning contributes to the study
of the neural basis of decision making from an economics perspective. See also Glimcher
and Fehr (2013). The text on computational and mathematical modeling in neuroscience
by Dayan and Abbott (2001) includes reinforcement learning’s role in these approaches.
Sterling and Laughlin (2015) examined the neural basis of learning in terms of general
design principles that enable eγcient adaptive behavior.
15.1 There are many good expositions of basic neuroscience. Kandel, Schwartz, Jessell,
Siegelbaum, and Hudspeth (2013) is an authoritative and very comprehensive
source.
15.2 Berridge and Kringelbach (2008) reviewed the neural basis of reward and pleasure,
pointing out that reward processing has many dimensions and involves many
neural systems. Space prevents discussion of the influential research of Berridge
and Robinson (1998), who distinguish between the hedonic impact of a stimulus,
which they call “liking,” and the motivational effect, which they call “wanting.”
Hare, O’Doherty, Camerer, Schultz, and Rangel (2008) examined the neural basis
of value-related signals from an economic perspective, distinguishing between
goal values, decision values, and prediction errors. Decision value is goal value
minus action cost. See also Rangel, Camerer, and Montague (2008), Rangel and
Hare (2010), and Peters and B ̈uchel (2010).
15.3 The reward prediction error hypothesis of dopamine neuron activity is most
prominently discussed by Schultz, Dayan, and Montague (1997). The hypothesis
was first explicitly put forward by Montague, Dayan, and Sejnowski (1996). As
they stated the hypothesis, it referred to reward prediction errors (RPEs) but
not specifically to TD errors; however, their development of the hypothesis made
it clear that they were referring to TD errors. The earliest recognition of the
TD-error/dopamine connection of which we are aware is that of Montague, Dayan,
Nowlan, Pouget, and Sejnowski (1993), who proposed a TD-error-modulated
Hebbian learning rule motivated by results on dopamine signaling from Schultz’s
group. The connection was also pointed out in an abstract by Quartz, Dayan,
Montague, and Sejnowski (1992). Montague and Sejnowski (1994) emphasized
the importance of prediction in the brain and outlined how predictive Hebbian
learning modulated by TD errors could be implemented via a diffuse neuromod-
ulatory system, such as the dopamine system. Friston, Tononi, Reeke, Sporns,
and Edelman (1994) presented a model of value-dependent learning in the brain
in which synaptic changes are mediated by a TD-like error provided by a global
neuromodulatory signal (although they did not single out dopamine). Mon-
tague, Dayan, Person, and Sejnowski (1995) presented a model of honeybee
foraging using the TD error. The model is based on research by Hammer, Men-
zel, and colleagues (Hammer and Menzel, 1995; Hammer, 1997) showing that
the neuromodulator octopamine acts as a reinforcement signal in the honeybee.
Montague et al. (1995) pointed out that dopamine likely plays a similar role
in the vertebrate brain. Barto (1995a) related the actor–critic architecture to
basal-ganglionic circuits and discussed the relationship between TD learning
and the main results from Schultz’s group. Houk, Adams, and Barto (1995)
suggested how TD learning and the actor–critic architecture might map onto the
anatomy, physiology, and molecular mechanism of the basal ganglia. Doya and
Sejnowski (1998) extended their earlier paper on a model of birdsong learning
(Doya and Sejnowski, 1995) by including a TD-like error identified with dopamine
to reinforce the selection of auditory input to be memorized. O’Reilly and Frank
(2006) and O’Reilly, Frank, Hazy, and Watz (2007) argued that phasic dopamine
signals are RPEs but not TD errors. In support of their theory they cited results
with variable interstimulus intervals that do not match predictions of a simple
TD model, as well as the observation that higher-order conditioning beyond
second-order conditioning is rarely observed, while TD learning is not so limited.
Dayan and Niv (2008) discussed “the good, the bad, and the ugly” of how
reinforcement learning theory and the reward prediction error hypothesis align
with experimental data. Glimcher (2011) reviewed the empirical findings that
support the reward prediction error hypothesis and emphasized the significance
of the hypothesis for contemporary neuroscience.
15.4 Graybiel (2000) is a brief primer on the basal ganglia. The experiments mentioned
that involve optogenetic activation of dopamine neurons were conducted by Tsai,
Zhang, Adamantidis, Stuber, Bonci, de Lecea, and Deisseroth (2009), Steinberg,
Keiflin, Boivin, Witten, Deisseroth, and Janak (2013), and Claridge-Chang,
Roorda, Vrontou, Sjulson, Li, Hirsh, and Miesenb ̈ock (2009). Fiorillo, Yun, and
Song (2013), Lammel, Lim, and Malenka (2014), and Saddoris, Cacciapaglia,
Wightmman, and Carelli (2015) are among studies showing that the signaling
properties of dopamine neurons are specialized for different target regions. RPE-
signaling neurons may belong to one among multiple populations of dopamine
neurons having different targets and subserving different functions. Eshel, Tian,
Bukwich, and Uchida (2016) found homogeneity of reward prediction error
responses of dopamine neurons in the lateral VTA during classical conditioning
in mice, though their results do not rule out response diversity across wider areas.
Gershman, Pesaran, and Daw (2009) studied reinforcement learning tasks that
can be decomposed into independent components with separate reward signals,
finding evidence in human neuroimaging data suggesting that the brain exploits
this kind of structure.
15.5 Schultz’s 1998 survey article is a good entr ́ee into the very extensive literature
on reward predicting signaling of dopamine neurons. Berns, McClure, Pagnoni,
and Montague (2001), Breiter, Aharon, Kahneman, Dale, and Shizgal (2001),
Pagnoni, Zink, Montague, and Berns (2002), and O’Doherty, Dayan, Friston,
Critchley, and Dolan (2003) described functional brain imaging studies supporting
the existence of signals like TD errors in the human brain.
15.6 This section roughly follows Barto (1995a) in explaining how TD errors mimic the
main results from Schultz’s group on the phasic responses of dopamine neurons.
15.7 This section is largely based on Takahashi, Schoenbaum, and Niv (2008) and Niv
(2009). To the best of our knowledge, Barto (1995a) and Houk, Adams, and Barto
(1995) first speculated about possible implementations of actor–critic algorithms
in the basal ganglia. On the basis of functional magnetic resonance imaging of
human subjects while engaged in instrumental conditioning, O’Doherty, Dayan,
Schultz, Deichmann, Friston, and Dolan (2004) suggested that the actor and
the critic are most likely located respectively in the dorsal and ventral striatum.
Gershman, Moustafa, and Ludvig (2014) focused on how time is represented in
reinforcement learning models of the basal ganglia, discussing evidence for, and
implications of, various computational approaches to time representation.
The hypothetical neural implementation of the actor–critic architecture described
in this section includes very little detail about known basal ganglia anatomy and
physiology. In addition to the more detailed hypothesis of Houk, Adams, and
Barto (1995), a number of other hypotheses include more specific connections to
anatomy and physiology and are claimed to explain additional data. These include
hypotheses proposed by Suri and Schultz (1998, 1999), Brown, Bullock, and
Grossberg (1999), Contreras-Vidal and Schultz (1999), Suri, Bargas, and Arbib
(2001), O’Reilly and Frank (2006), and O’Reilly, Frank, Hazy, and Watz (2007).
Joel, Niv, and Ruppin (2002) critically evaluated the anatomical plausibility of
several of these models and present an alternative intended to accommodate
some neglected features of basal ganglionic circuitry.
15.8 The actor learning rule discussed here is more complicated than the one in the
early actor–critic network of Barto et al. (1983). Actor-unit eligibility traces in
that network were traces of just At ×x(St) instead of the full (At γπ(1|St, θ))x(St).
That work did not benefit from the policy-gradient theory presented in Chapter 13
or the contributions of Williams (1986, 1992), who showed how an ANN of
Bernoulli-logistic units could implement a policy-gradient method.
Reynolds and Wickens (2002) proposed a three-factor rule for synaptic plasticity
in the corticostriatal pathway in which dopamine modulates changes in corti-
costriatal synaptic eγcacy. They discussed the experimental support for this
kind of learning rule and its possible molecular basis. The definitive demon-
stration of spike-timing-dependent plasticity (STDP) is attributed to Markram,
L ̈ubke, Frotscher, and Sakmann (1997), with evidence from earlier experiments
by Levy and Steward (1983) and others that the relative timing of pre- and
postsynaptic spikes is critical for inducing changes in synaptic eγcacy. Rao and
Sejnowski (2001) suggested how STDP could be the result of a TD-like mechanism
at synapses with non-contingent eligibility traces lasting about 10 milliseconds.
Dayan (2002) commented that this would require an error as in Sutton and
Barto’s (1981a) early model of classical conditioning and not a true TD error.
Representative publications from the extensive literature on reward-modulated
STDP are Wickens (1990), Reynolds and Wickens (2002), and Calabresi, Picconi,
Tozzi and Di Filippo (2007). Pawlak and Kerr (2008) showed that dopamine is
necessary to induce STDP at the corticostriatal synapses of medium spiny neurons.
See also Pawlak, Wickens, Kirkwood, and Kerr (2010). Yagishita, Hayashi-Takagi,
Ellis-Davies, Urakubo, Ishii, and Kasai (2014) found that dopamine promotes
spine enlargement of the medium spiny neurons of mice only during a time window
of from 0.3 to 2 seconds after STDP stimulation. Izhikevich (2007) proposed
and explored the idea of using STDP timing conditions to trigger contingent
eligibility traces. Fr ́emaux, Sprekeler, and Gerstner (2010) proposed theoretical
conditions for successful learning by rules based on reward-modulated STDP.
15.9 Klopf’s hedonistic neuron hypothesis (Klopf 1972, 1982) inspired our actor–critic
algorithm implemented as an ANN with a single neuron-like unit, called the
actor unit, implementing a Law-of-Effect-like learning rule (Barto, Sutton, and
Anderson, 1983). Ideas related to Klopf’s synaptically-local eligibility have been
proposed by others. Crow (1968) proposed that changes in the synapses of
cortical neurons are sensitive to the consequences of neural activity. Emphasizing
the need to address the time delay between neural activity and its consequences
in a reward-modulated form of synaptic plasticity, he proposed a contingent form
of eligibility, but associated with entire neurons instead of individual synapses.
According to his hypothesis, a wave of neuronal activity
leads to a short-term change in the cells involved in the wave such that they
are picked out from a background of cells not so activated. ... such cells are
rendered sensitive by the short-term change to a reward signal ... in such
a way that if such a signal occurs before the end of the decay time of the
change the synaptic connexions between the cells are made more effective.
(Crow, 1968)
Crow argued against previous proposals that reverberating neural circuits play
this role by pointing out that the effect of a reward signal on such a circuit would
“...establish the synaptic connexions leading to the reverberation (that is to say,
those involved in activity at the time of the reward signal) and not those on the
path which led to the adaptive motor output.” Crow further postulated that
reward signals are delivered via a “distinct neural fiber system,” presumably the
one into which Olds and Milner (1954) tapped, that would transform synaptic
connections “from a short into a long-term form.”
In another farsighted hypothesis, Miller proposed a Law-of-Effect-like learning
rule that includes synaptically-local contingent eligibility traces:
... it is envisaged that in a particular sensory situation neurone B, by chance,
fires a ‘meaningful burst’ of activity, which is then translated into motor acts,
which then change the situation. It must be supposed that the meaningful
burst has an influence, at the neuronal level, on all of its own synapses which
are active at the time ... thereby making a preliminary selection of the
synapses to be strengthened, though not yet actually strengthening them.
...The strengthening signal ... makes the final selection ... and accomplishes
the definitive change in the appropriate synapses. (Miller, 1981, p. 81)
Miller’s hypothesis also included a critic-like mechanism, which he called a “sen-
sory analyzer unit,” that worked according to classical conditioning principles to
provide reinforcement signals to neurons so that they would learn to move from
lower- to higher-valued states, thus anticipating the use of the TD error as a rein-
forcement signal in the actor–critic architecture. Miller’s idea not only parallels
Klopf’s (with the exception of its explicit invocation of a distinct “strengthening
signal”), it also anticipated the general features of reward-modulated STDP.
A related though different idea, which Seung (2003) called the “hedonistic
synapse,” is that synapses individually adjust the probability that they release
neurotransmitter in the manner of the Law of Effect: if reward follows release,
the release probability increases, and decreases if reward follows failure to release.
This is essentially the same as the learning scheme Minsky used in his 1954
Princeton PhD dissertation, where he called the synapse-like learning element
a SNARC (Stochastic Neural-Analog Reinforcement Calculator). Contingent
eligibility is involved in these ideas too, although it is contingent on the activity
of an individual synapse instead of the postsynaptic neuron. Also related is the
proposal of Unnikrishnan and Venugopal (1994) that uses the correlation-based
method of Harth and Tzanakou (1974) to adjust ANN weights.
Frey and Morris (1997) proposed the idea of a “synaptic tag” for the induction
of long-lasting strengthening of synaptic eγcacy. Though not unlike Klopf’s
eligibility, their tag was hypothesized to consist of a temporary strengthening of a
synapse that could be transformed into a long-lasting strengthening by subsequent
neuron activation. The model of O’Reilly and Frank (2006) and O’Reilly, Frank,
Hazy, and Watz (2007) uses working memory to bridge temporal intervals instead
of eligibility traces. Wickens and Kotter (1995) discuss possible mechanisms
for synaptic eligibility. He, Huertas, Hong, Tie, Hell, Shouval, Kirkwood (2015)
provide evidence supporting the existence of contingent eligibility traces in
synapses of cortical neurons with time courses like those of the eligibility traces
Klopf postulated.
The metaphor of a neuron using a learning rule related to bacterial chemotaxis was
discussed by Barto (1989). Koshland’s extensive study of bacterial chemotaxis
was in part motivated by similarities between features of bacteria and features of
neurons (Koshland, 1980). See also Berg (1975). Shimansky (2009) proposed a
synaptic learning rule somewhat similar to Seung’s mentioned above in which
each synapse individually acts like a chemotactic bacterium. In this case a
collection of synapses “swims” toward attractants in the high-dimensional space
of synaptic weight values. Montague, Dayan, Person, and Sejnowski (1995)
proposed a chemotactic-like model of the bee’s foraging behavior involving the
neuromodulator octopamine.
15.10 Research on the behavior of reinforcement learning agents in team and game
problems has a long history roughly occurring in three phases. To the best
of our knowledge, the first phase began with investigations by the Russian
mathematician and physicist M. L. Tsetlin. A collection of his work was published
as Tsetlin (1973) after his death in 1966. Our Sections 1.7 and 4.8 refer to his
study of learning automata in connection to bandit problems. The Tsetlin
collection also includes studies of learning automata in team and game problems,
which led to later work in this area using stochastic learning automata as
described by Narendra and Thathachar (1974, 1989), Viswanathan and Narendra
(1974), Lakshmivarahan and Narendra (1982), Narendra and Wheeler (1983), and
Thathachar and Sastry (2002). Thathachar and Sastry (2011) is a more recent
comprehensive account. These studies were mostly restricted to non-associative
learning automata, meaning that they did not address associative, or contextual,
bandit problems (Section 2.9).
The second phase began with the extension of learning automata to the associative,
or contextual, case. Barto, Sutton, and Brouwer (1981) and Barto and Sutton
(1981b) experimented with associative stochastic learning automata in single-
layer ANNs to which a global reinforcement signal was broadcast. The learning
algorithm was an associative extension of the Alopex algorithm of Harth and
Tzanakou (1974). Barto et al. called neuron-like elements implementing this
kind of learning associative search elements (ASEs). Barto and Anandan (1985)
introduced an associative reinforcement learning algorithm called the associative
reward-penalty (ARγP) algorithm. They proved a convergence result by combining
theory of stochastic learning automata with theory of pattern classification. Barto
(1985, 1986) and Barto and Jordan (1987) described results with teams of ARγP
units connected into multi-layer ANNs, showing that they could learn nonlinear
functions, such as XOR and others, with a globally-broadcast reinforcement signal.
Barto (1985) extensively discussed this approach to ANNs and how this type of
learning rule is related to others in the literature at that time. Williams (1992)
mathematically analyzed and broadened this class of learning rules and related
their use to the error backpropagation method for training multilayer ANNs.
Williams (1988) described several ways that backpropagation and reinforcement
learning can be combined for training ANNs. Williams (1992) showed that a
special case of the ARγP algorithm is a REINFORCE algorithm, although better
results were obtained with the general ARγP algorithm (Barto, 1985).
The third phase of interest in teams of reinforcement learning agents was influ-
enced by increased understanding of the role of dopamine as a widely broadcast
neuromodulator and speculation about the existence of reward-modulated STDP.
Much more so than earlier research, this research considers details of synaptic
plasticity and other constraints from neuroscience. Publications include the
following (chronologically and alphabetically): Bartlett and Baxter (1999, 2000),
Xie and Seung (2004), Baras and Meir (2007), Farries and Fairhall (2007), Florian
(2007), Izhikevich (2007), Pecevski, Maass, and Legenstein (2008), Legenstein,
Pecevski, and Maass (2008), Kolodziejski, Porr, and W ̈org ̈otter (2009), Urbanczik
and Senn (2009), and Vasilaki, Fr ́emaux, Urbanczik, Senn, and Gerstner (2009).
Now ́e, Vrancx, and De Hauwere (2012) reviewed more recent developments in
the wider field of multi-agent reinforcement learning
15.11 Yin and Knowlton (2006) reviewed findings from outcome-devaluation experi-
ments with rodents supporting the view that habitual and goal-directed behavior
(as psychologists use the phrase) are respectively most associated with process-
ing in the dorsolateral striatum (DLS) and the dorsomedial striatum (DMS).
Results of functional imaging experiments with human subjects in the outcome-
devaluation setting by Valentin, Dickinson, and O’Doherty (2007) suggest that
the orbitofrontal cortex (OFC) is an important component of goal-directed choice.
Single unit recordings in monkeys by Padoa-Schioppa and Assad (2006) support
the role of the OFC in encoding values guiding choice behavior. Rangel, Camerer,
and Montague (2008) and Rangel and Hare (2010) reviewed findings from the
perspective of neuroeconomics about how the brain makes goal-directed decisions.
Pezzulo, van der Meer, Lansink, and Pennartz (2014) reviewed the neuroscience
of internally generated sequences and presented a model of how these mecha-
nisms might be components of model-based planning. Daw and Shohamy (2008)
proposed that while dopamine signaling connects well to habitual, or model-free,
behavior, other processes are involved in goal-directed, or model-based, behavior.
Data from experiments by Bromberg-Martin, Matsumoto, Hong, and Hikosaka
(2010) indicate that dopamine signals contain information pertinent to both
habitual and goal-directed behavior. Doll, Simon, and Daw (2012) argued that
there may not a clear separation in the brain between mechanisms that subserve
habitual and goal-directed learning and choice.
15.12 Keiflin and Janak (2015) reviewed connections between TD errors and addiction.
Nutt, Lingford-Hughes, Erritzoe, and Stokes (2015) critically evaluated the
hypothesis that addiction is due to a disorder of the dopamine system. Montague,
Dolan, Friston, and Dayan (2012) outlined the goals and early efforts in the field
of computational psychiatry, and Adams, Huys, and Roiser (2015) reviewed more
recent progress.

## 推荐学习资源

- [Sutton & Barto: Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Part 1 Key Concepts](https://spinningup.openai.com/en/latest/)
- [David Silver RL Course: Markov Decision Processes](https://www.davidsilver.uk/teaching/)
- [Gymnasium 官方文档](https://gymnasium.farama.org/)

## 关联技能点

→ `rl-pg`、`dqn`、`a2c`、`rl-ppo`、`offline-rl`、`sparse-reward`

