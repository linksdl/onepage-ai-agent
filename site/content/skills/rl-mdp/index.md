+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MDP 与值函数"
skill_id = "rl-mdp"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:24"
version = 9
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

## 推荐学习资源

- [Sutton & Barto: Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Part 1 Key Concepts](https://spinningup.openai.com/en/latest/)
- [David Silver RL Course: Markov Decision Processes](https://www.davidsilver.uk/teaching/)
- [Gymnasium 官方文档](https://gymnasium.farama.org/)

## 关联技能点

→ `rl-pg`、`dqn`、`a2c`、`rl-ppo`、`offline-rl`、`sparse-reward`

