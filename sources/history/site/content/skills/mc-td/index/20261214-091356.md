+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "蒙特卡洛与时序差分"
skill_id = "mc-td"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 11
description = "蒙特卡洛与时序差分：MC 预测/控制、TD(0)/TD(λ)、Sarsa vs Q-learning、Dyna-Q（模型规划与真实经验结合）、自举与采样、偏差-方差权衡与收敛性，含公式、对比表、代码与面试追问链。"
math = true
+++

# 蒙特卡洛与时序差分

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`mc-td`

## 技能概述

蒙特卡洛（MC）和时序差分（TD）是无模型强化学习估计价值函数的两大基石。MC 用完整回合的真实回报估计价值——"采样到底"，无偏但方差大；TD 用下一步的估计值自举更新——"边走边学"，有偏但方差小、可在线学习。理解二者的偏差-方差权衡，就理解了从 Sarsa/Q-learning 到 GAE 的整条脉络。

主线：**MC（完整回报）→ TD（一步自举）→ TD(λ)（多步折中）→ 控制（Sarsa/Q-learning）**。

```mermaid
flowchart TD
    A[经验采样] --> B[MC: 等回合结束<br/>G_t = Σγ^k r_{t+k}]
    A --> C[TD: 一步自举<br/>V(s_t)←V(s_t)+α[r+γV(s_{t+1})-V(s_t)]]
    B --> D[无偏 / 高方差 / 需完整回合]
    C --> E[有偏 / 低方差 / 在线学习]
    D & E --> F[TD λ: 多步回报折中<br/> eligibility traces]
    C --> G[控制: Sarsa 同策略 / Q-learning 异策略]
```

## 蒙特卡洛方法

用完整回合的回报 $G_t=\sum_{k=0}^{T-t-1}\gamma^k r_{t+k}$ 估计 $V(s)$：
$$V(s_t)\leftarrow V(s_t)+\alpha\,[G_t - V(s_t)]$$

- 必须等回合结束才能更新（episodic 任务）。
- 无偏（用真实回报），但方差高（回报受后续随机性影响大）。
- 首次访问（first-visit）与每次访问（every-visit）两种更新方式。

## 时序差分（TD）

TD 用下一步的价值估计代替完整回报：
$$V(s_t)\leftarrow V(s_t)+\alpha\,[r_{t+1}+\gamma V(s_{t+1}) - V(s_t)]$$

其中 $r_{t+1}+\gamma V(s_{t+1})$ 是 **TD 目标**，与当前估计之差是 **TD 误差** $\delta_t$。TD 引入了"自举"（bootstrapping）——用估计更新估计，因此有偏，但方差低、可每一步在线更新、不依赖完整回合。

## 方法对比

| 方法 | 更新目标 | 偏差 | 方差 | 是否需完整回合 | 策略 |
|---|---|---|---|---|---|
| MC | 完整回报 $G_t$ | 无偏 | 高 | 是 | 同/异策略 |
| TD(0) | $r+\gamma V(s')$ | 有偏 | 低 | 否 | 同/异策略 |
| TD(λ) | λ-回报（多步加权） | 折中 | 折中 | 否 | 同/异策略 |
| Sarsa | $r+\gamma Q(s',a')$ | 有偏 | 低 | 否 | 同策略 |
| Q-learning | $r+\gamma\max_a Q(s',a)$ | 有偏 | 低 | 否 | 异策略 |

## Sarsa 与 Q-learning

- **Sarsa（同策略）**：更新用实际执行的下一动作 $a'$，学习的是"包含自身探索"的策略价值，更保守（会绕开危险区域）。
- **Q-learning（异策略）**：更新用 $\max_a Q(s',a)$，学习的是最优策略价值，与探索行为解耦，更激进。

## Dyna-Q：无模型学习与规划的桥（动手学强化学习第6章）

前面方法都是**从真实经验学习**（model-free）。**Dyna-Q** 在此基础上引入**学到的环境模型**：用真实交互更新 Q 的同时，把经历过的 $(s,a,r,s')$ 存入模型，再做若干步 **Q-planning**——从模型中随机采样过去的转移来额外更新 Q。

```
每步循环：
  ① 真实交互 s,a,r,s' → Q-learning 更新 Q(s,a)
  ② 模型更新：记录 (s,a) → (r,s')
  ③ 重复 n 次：随机取已访问过的 (s,a) → 用模型预测 (r,s') 再做一次 Q 更新
```

- **价值**：用模型"虚构"经验加速利用已有数据，样本效率显著高于纯 Q-learning——planning 步数 $n$ 越多收敛越快（但受模型准确性上限约束）；
- **前提与局限**：需离散、可枚举的表格型环境，模型误差会误导策略（模型不准时反而变差）；Dyna 系列是 model-based RL 的雏形，连到 `model-rl`、`mpc`。

## TD(λ) 与资格迹

λ-回报把 1 步到多步的回报按 $\lambda^k$ 加权，$G_t^\lambda=(1-\lambda)\sum_{n=1}^{\infty}\lambda^{n-1}G_t^{(n)}$：
- $\lambda=0$ 退化为 TD(0)，$\lambda=1$ 等价于 MC。
- 资格迹（eligibility traces）实现在线的 TD(λ)，在偏差-方差间连续插值。

## 代码：TD(0) 与 Q-learning 更新

```python
# TD(0) 价值估计
def td0_update(V, s, r, s_next, alpha=0.1, gamma=0.99):
    td_error = r + gamma * V[s_next] - V[s]
    V[s] += alpha * td_error
    return td_error

# Q-learning 控制（异策略）
def q_learning_update(Q, s, a, r, s_next, alpha=0.1, gamma=0.99):
    target = r + gamma * max(Q[s_next])
    Q[s, a] += alpha * (target - Q[s, a])

# Sarsa 控制（同策略）
def sarsa_update(Q, s, a, r, s_next, a_next, alpha=0.1, gamma=0.99):
    target = r + gamma * Q[s_next, a_next]
    Q[s, a] += alpha * (target - Q[s, a])
```

## 面试追问链

- **Q：MC 和 TD 的核心区别？** → MC 用完整真实回报（无偏高方差、需完整回合）；TD 用下一步估计自举（有偏低方差、在线更新）。
- **Q：什么是自举（bootstrapping）？** → 用已有的价值估计去更新价值估计，而非依赖真实完整回报；带来偏差但提升效率。
- **Q：Sarsa 和 Q-learning 的区别？** → Sarsa 同策略、更新用实际下一动作，行为更保守；Q-learning 异策略、用下一状态最大 Q 值，学最优策略。
- **Q：Dyna-Q 为什么比 Q-learning 快？** → 它用学到的模型虚构额外经验做 Q-planning，同一份真实交互被反复利用，样本效率更高；但受模型准确性上限约束，模型错时反而误导。
- **Q：为什么 Q-learning 能学最优策略即使探索策略是随机的？** → 更新目标用 $\max Q$ 而非实际动作，与行为策略解耦（异策略），只要充分探索状态动作对即可收敛到最优。
- **Q：TD(λ) 的意义？** → 用 λ 在多步回报间插值，连接 TD(0) 与 MC，在偏差与方差间取得折中；资格迹让它在在线场景可用。
- **Q：TD 误差和 GAE 的关系？** → GAE 是 TD 误差的多步指数加权和（$\lambda$ 类似），本质是把 TD(λ) 思想用于优势估计，控制策略梯度的偏差-方差。

<!-- course-full-migration:hrl:lesson5:start -->

## 动手学强化学习 · 第5章 时序差分算法

教程链接：[时序差分算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第5章-时序差分算法.ipynb)

对于大部分强化学习现实场景（例如电子游戏或者一些复杂物理环境），其马尔可夫决策过程的状态转移概率是无法写出来的，也就无法直接进行动态规划。在这种情况下，智能体只能和环境进行交互，通过采样到的数据来学习，这类学习方法统称为**无模型的强化学习**（model-free reinforcement learning）。

不同于动态规划算法，无模型的强化学习算法不需要事先知道环境的奖励函数和状态转移函数，而是直接使用和环境交互的过程中采样到的数据来学习，这使得它可以被应用到一些简单的实际场景中。

本章还会引入一组概念：在线策略学习和离线策略学习。通常来说，**在线策略学习**要求使用在当前策略下采样得到的样本进行学习，一旦策略被更新，当前的样本就被放弃了，就好像在水龙头下用自来水洗手；而离线策略学习使用经验回放池将之前采样得到的样本收集起来再次利用，就好像使用脸盆接水后洗手。因此，**离线策略学习**往往能够更好地利用历史数据，并具有更小的样本复杂度（算法达到收敛结果需要在环境中采样的样本数量），这使其被更广泛地应用。

### 1. Sarsa算法

仍然在悬崖漫步环境下尝试 Sarsa 算法，与之前不同，此时环境不需要提供奖励函数和状态转移函数，而需要提供一个和智能体进行交互的函数step()，该函数将智能体的动作作为输入，输出奖励和下一个状态给智能体。

```python
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm  # tqdm是显示循环进度条的库
from typing import Tuple

class CliffWalkingEnv:
    def __init__(self, ncol:int, nrow:int):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action:int) -> Tuple[int, int, bool]:  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self) -> int:  # 回归初始状态,坐标轴原点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x
```

```python
class Policy:
    """算法基类"""
    def __init__(self, ncol:int, nrow:int, epsilon:float, alpha:float, gamma:float, n_action:int=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

    def take_action(self, state:int) -> int:  # 选取下一步的操作,具体实现为epsilon-贪婪
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state:int) -> int:  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):  # 若两个动作的价值一样,都会记录下来
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, *args, **argv):
        raise NotImplementedError
```

```python
class Sarsa(Policy):
    """ Sarsa算法 """
    def __init__(self, ncol:int, nrow:int, epsilon:float, alpha:float, gamma:float, n_action:int=4):
        super().__init__(ncol, nrow, epsilon, alpha, gamma, n_action)

    def update(self, s0:int, a0:int, r:float, s1:int, a1:int):
        td_error = r + self.gamma * self.Q_table[s1, a1] - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error
```

```python
ncol = 12
nrow = 4
env = CliffWalkingEnv(ncol, nrow)
np.random.seed(0)
epsilon = 0.1
alpha = 0.1
gamma = 0.9
agent = Sarsa(ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    # tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            action = agent.take_action(state)
            done = False
            while not done:
                next_state, reward, done = env.step(action)
                next_action = agent.take_action(next_state)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state, next_action)
                state = next_state
                action = next_action
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Sarsa on {}'.format('Cliff Walking'))
plt.show()
```

```python
def print_agent(agent:Policy, env:CliffWalkingEnv, action_meaning:list[str], disaster:list=[], end:list=[]):
    for i in range(env.nrow):
        for j in range(env.ncol):
            if (i * env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * env.ncol + j) in end:
                print('EEEE', end=' ')
            else:
                a = agent.best_action(i * env.ncol + j)
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()

action_meaning = ['^', 'v', '<', '>']
print('Sarsa算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])
```

### 2. 多步Sarsa算法

总的来说，蒙特卡洛方法是无偏（unbiased）的，但是具有比较大的方差。时序差分算法具有非常小的方差，因为只关注了一步状态转移，用到了一步的奖励，但是它是有偏的，因为用到了下一个状态的价值估计而不是其真实的价值。那有没有什么方法可以结合二者的优势呢？答案是**多步时序差分**！

```python
class nstep_Sarsa(Policy):
    """ n步Sarsa算法 """
    def __init__(self, n:int, ncol:int, nrow:int, epsilon:float, alpha:float, gamma:float, n_action:int=4):
        super().__init__(ncol, nrow, epsilon, alpha, gamma, n_action)

        self.n = n  # 采用n步Sarsa算法
        self.state_list = []  # 保存之前的状态
        self.action_list = []  # 保存之前的动作
        self.reward_list = []  # 保存之前的奖励

    def update(self, s0:int, a0:int, r:float, s1:int, a1:int, done:bool):
        self.state_list.append(s0)
        self.action_list.append(a0)
        self.reward_list.append(r)
        if len(self.state_list) == self.n:  # 若保存的数据可以进行n步更新
            G = self.Q_table[s1, a1]  # 得到Q(s_{t+n}, a_{t+n})
            for i in reversed(range(self.n)):
                G = self.gamma * G + self.reward_list[i]  # 不断向前计算每一步的回报
                # 如果到达终止状态,最后几步虽然长度不够n步,也将其进行更新
                if done and i > 0:
                    s = self.state_list[i]
                    a = self.action_list[i]
                    self.Q_table[s, a] += self.alpha * (G - self.Q_table[s, a])
            s = self.state_list.pop(0)  # 将需要更新的状态动作从列表中删除,下次不必更新
            a = self.action_list.pop(0)
            self.reward_list.pop(0)
            # n步Sarsa的主要更新步骤
            self.Q_table[s, a] += self.alpha * (G - self.Q_table[s, a])
        if done:  # 如果到达终止状态,即将开始下一条序列,则将列表全清空
            self.state_list = []
            self.action_list = []
            self.reward_list = []
```

```python
np.random.seed(0)
n_step = 5  # 5步Sarsa算法
alpha = 0.1
epsilon = 0.1
gamma = 0.9
agent = nstep_Sarsa(n_step, ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    #tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            action = agent.take_action(state)
            done = False
            while not done:
                next_state, reward, done = env.step(action)
                next_action = agent.take_action(next_state)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state, next_action,
                             done)
                state = next_state
                action = next_action
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('5-step Sarsa on {}'.format('Cliff Walking'))
plt.show()
```

```python
action_meaning = ['^', 'v', '<', '>']
print('5步Sarsa算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])
```

### 3. Q-learning 算法

我们称采样数据的策略为行为策略（behavior policy），称用这些数据来更新的策略为目标策略（target policy）。在线策略（on-policy）算法表示行为策略和目标策略是同一个策略；而离线策略（off-policy）算法表示行为策略和目标策略不是同一个策略。Sarsa 是典型的在线策略算法，而 Q-learning 是典型的离线策略算法。判断二者类别的一个重要手段是看计算时序差分的价值目标的数据是否来自当前的策略。
- 对于 Sarsa，它的更新公式必须使用来自当前策略采样得到的五元组$(s,a,r,s^\prime,a^\prime)$，因此它是在线策略学习方法；
- 对于 Q-learning，它的更新公式使用的是四元组$(s,a,r,s^\prime)$来更新当前状态动作对的价值$Q(s,a)$，数据中的$s$和$a$是给定的条件，$r$和$s^\prime$皆由环境采样得到，该四元组并不需要一定是当前策略采样得到的数据，也可以来自行为策略，因此它是离线策略算法。

```python
class QLearning(Policy):
    """ Q-learning算法 """
    def __init__(self, ncol:int, nrow:int, epsilon:float, alpha:float, gamma:float, n_action:int=4):
        super().__init__(ncol, nrow, epsilon, alpha, gamma, n_action)

    def update(self, s0:int, a0:int, r:float, s1:int):
        td_error = r + self.gamma * self.Q_table[s1].max(
        ) - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error
```

```python
np.random.seed(0)
epsilon = 0.1
alpha = 0.1
gamma = 0.9
agent = QLearning(ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    # tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done = env.step(action)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state)
                state = next_state
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Q-learning on {}'.format('Cliff Walking'))
plt.show()

action_meaning = ['^', 'v', '<', '>']
print('Q-learning算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])
```

仔细观察 Sarsa 和 Q-learning 在训练过程中的回报曲线图，我们可以发现，在一个序列中 Sarsa 获得的期望回报是高于 Q-learning 的。这是因为在训练过程中智能体采取基于当前$Q(s,a)$函数的$\epsilon$-贪婪策略来平衡探索与利用，Q-learning 算法由于沿着悬崖边走，会以一定概率探索“掉入悬崖”这一动作，而 Sarsa 相对保守的路线使智能体几乎不可能掉入悬崖。

<!-- course-full-migration:hrl:lesson5:end -->

<!-- course-full-migration:hrl-code:lesson5:start -->

## 动手学强化学习 · 第5章 时序差分算法 · 代码

```python
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm  # tqdm是显示循环进度条的库

class CliffWalkingEnv:
    def __init__(self, ncol, nrow):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action):  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self):  # 回归初始状态,坐标轴原点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x
```

```python
class Sarsa:
    """ Sarsa算法 """
    def __init__(self, ncol, nrow, epsilon, alpha, gamma, n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

    def take_action(self, state):  # 选取下一步的操作,具体实现为epsilon-贪婪
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):  # 若两个动作的价值一样,都会记录下来
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, s0, a0, r, s1, a1):
        td_error = r + self.gamma * self.Q_table[s1, a1] - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error
```

```python
ncol = 12
nrow = 4
env = CliffWalkingEnv(ncol, nrow)
np.random.seed(0)
epsilon = 0.1
alpha = 0.1
gamma = 0.9
agent = Sarsa(ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    # tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            action = agent.take_action(state)
            done = False
            while not done:
                next_state, reward, done = env.step(action)
                next_action = agent.take_action(next_state)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state, next_action)
                state = next_state
                action = next_action
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Sarsa on {}'.format('Cliff Walking'))
plt.show()

# Iteration 0: 100%|██████████| 50/50 [00:00<00:00, 1206.19it/s, episode=50,
# return=-119.400]
# Iteration 1: 100%|██████████| 50/50 [00:00<00:00, 1379.84it/s, episode=100,
# return=-63.000]
# Iteration 2: 100%|██████████| 50/50 [00:00<00:00, 2225.14it/s, episode=150,
# return=-51.200]
# Iteration 3: 100%|██████████| 50/50 [00:00<00:00, 2786.80it/s, episode=200,
# return=-48.100]
# Iteration 4: 100%|██████████| 50/50 [00:00<00:00, 1705.21it/s, episode=250,
# return=-35.700]
# Iteration 5: 100%|██████████| 50/50 [00:00<00:00, 3393.12it/s, episode=300,
# return=-29.900]
# Iteration 6: 100%|██████████| 50/50 [00:00<00:00, 3694.32it/s, episode=350,
# return=-28.300]
# Iteration 7: 100%|██████████| 50/50 [00:00<00:00, 3705.87it/s, episode=400,
# return=-27.700]
# Iteration 8: 100%|██████████| 50/50 [00:00<00:00, 4115.61it/s, episode=450,
# return=-28.500]
# Iteration 9: 100%|██████████| 50/50 [00:00<00:00, 3423.20it/s, episode=500,
# return=-18.900]
```

```python
def print_agent(agent, env, action_meaning, disaster=[], end=[]):
    for i in range(env.nrow):
        for j in range(env.ncol):
            if (i * env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * env.ncol + j) in end:
                print('EEEE', end=' ')
            else:
                a = agent.best_action(i * env.ncol + j)
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()

action_meaning = ['^', 'v', '<', '>']
print('Sarsa算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])

# Sarsa算法最终收敛得到的策略为：
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ^ooo ooo> ^ooo ooo> ooo> ooo> ooo> ^ooo ^ooo ooo> ooo> ovoo
# ^ooo **** **** **** **** **** **** **** **** **** **** EEEE
```

```python
class nstep_Sarsa:
    """ n步Sarsa算法 """
    def __init__(self, n, ncol, nrow, epsilon, alpha, gamma, n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])
        self.n_action = n_action
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.n = n  # 采用n步Sarsa算法
        self.state_list = []  # 保存之前的状态
        self.action_list = []  # 保存之前的动作
        self.reward_list = []  # 保存之前的奖励

    def take_action(self, state):
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, s0, a0, r, s1, a1, done):
        self.state_list.append(s0)
        self.action_list.append(a0)
        self.reward_list.append(r)
        if len(self.state_list) == self.n:  # 若保存的数据可以进行n步更新
            G = self.Q_table[s1, a1]  # 得到Q(s_{t+n}, a_{t+n})
            for i in reversed(range(self.n)):
                G = self.gamma * G + self.reward_list[i]  # 不断向前计算每一步的回报
                # 如果到达终止状态,最后几步虽然长度不够n步,也将其进行更新
                if done and i > 0:
                    s = self.state_list[i]
                    a = self.action_list[i]
                    self.Q_table[s, a] += self.alpha * (G - self.Q_table[s, a])
            s = self.state_list.pop(0)  # 将需要更新的状态动作从列表中删除,下次不必更新
            a = self.action_list.pop(0)
            self.reward_list.pop(0)
            # n步Sarsa的主要更新步骤
            self.Q_table[s, a] += self.alpha * (G - self.Q_table[s, a])
        if done:  # 如果到达终止状态,即将开始下一条序列,则将列表全清空
            self.state_list = []
            self.action_list = []
            self.reward_list = []

np.random.seed(0)
n_step = 5  # 5步Sarsa算法
alpha = 0.1
epsilon = 0.1
gamma = 0.9
agent = nstep_Sarsa(n_step, ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    #tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            action = agent.take_action(state)
            done = False
            while not done:
                next_state, reward, done = env.step(action)
                next_action = agent.take_action(next_state)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state, next_action,
                             done)
                state = next_state
                action = next_action
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('5-step Sarsa on {}'.format('Cliff Walking'))
plt.show()

# Iteration 0: 100%|██████████| 50/50 [00:00<00:00, 937.03it/s, episode=50,
# return=-26.500]
# Iteration 1: 100%|██████████| 50/50 [00:00<00:00, 2955.94it/s, episode=100,
# return=-35.200]
# Iteration 2: 100%|██████████| 50/50 [00:00<00:00, 2978.95it/s, episode=150,
# return=-20.100]
# Iteration 3: 100%|██████████| 50/50 [00:00<00:00, 3062.61it/s, episode=200,
# return=-27.200]
# Iteration 4: 100%|██████████| 50/50 [00:00<00:00, 3172.36it/s, episode=250,
# return=-19.300]
# Iteration 5: 100%|██████████| 50/50 [00:00<00:00, 3123.41it/s, episode=300,
# return=-27.400]
# Iteration 6: 100%|██████████| 50/50 [00:00<00:00, 2875.33it/s, episode=350,
# return=-28.000]
# Iteration 7: 100%|██████████| 50/50 [00:00<00:00, 2262.18it/s, episode=400,
# return=-36.500]
# Iteration 8: 100%|██████████| 50/50 [00:00<00:00, 3100.00it/s, episode=450,
# return=-27.000]
# Iteration 9: 100%|██████████| 50/50 [00:00<00:00, 3107.54it/s, episode=500,
# return=-19.100]
```

```python
action_meaning = ['^', 'v', '<', '>']
print('5步Sarsa算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])

# 5步Sarsa算法最终收敛得到的策略为：
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ^ooo ^ooo ^ooo oo<o ^ooo ^ooo ^ooo ^ooo ooo> ooo> ^ooo ovoo
# ooo> ^ooo ^ooo ^ooo ^ooo ^ooo ^ooo ooo> ooo> ^ooo ooo> ovoo
# ^ooo **** **** **** **** **** **** **** **** **** **** EEEE
```

```python
class QLearning:
    """ Q-learning算法 """
    def __init__(self, ncol, nrow, epsilon, alpha, gamma, n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

    def take_action(self, state):  #选取下一步的操作
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state):  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, s0, a0, r, s1):
        td_error = r + self.gamma * self.Q_table[s1].max(
        ) - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error

np.random.seed(0)
epsilon = 0.1
alpha = 0.1
gamma = 0.9
agent = QLearning(ncol, nrow, epsilon, alpha, gamma)
num_episodes = 500  # 智能体在环境中运行的序列的数量

return_list = []  # 记录每一条序列的回报
for i in range(10):  # 显示10个进度条
    # tqdm的进度条功能
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
            episode_return = 0
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done = env.step(action)
                episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                agent.update(state, action, reward, next_state)
                state = next_state
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Q-learning on {}'.format('Cliff Walking'))
plt.show()

action_meaning = ['^', 'v', '<', '>']
print('Q-learning算法最终收敛得到的策略为：')
print_agent(agent, env, action_meaning, list(range(37, 47)), [47])

# Iteration 0: 100%|██████████| 50/50 [00:00<00:00, 1183.69it/s, episode=50,
# return=-105.700]
# Iteration 1: 100%|██████████| 50/50 [00:00<00:00, 1358.13it/s, episode=100,
# return=-70.900]
# Iteration 2: 100%|██████████| 50/50 [00:00<00:00, 1433.72it/s, episode=150,
# return=-56.500]
# Iteration 3: 100%|██████████| 50/50 [00:00<00:00, 2607.78it/s, episode=200,
# return=-46.500]
# Iteration 4: 100%|██████████| 50/50 [00:00<00:00, 3007.19it/s, episode=250,
# return=-40.800]
# Iteration 5: 100%|██████████| 50/50 [00:00<00:00, 2005.77it/s, episode=300,
# return=-20.400]
# Iteration 6: 100%|██████████| 50/50 [00:00<00:00, 2072.14it/s, episode=350,
# return=-45.700]
# Iteration 7: 100%|██████████| 50/50 [00:00<00:00, 4244.04it/s, episode=400,
# return=-32.800]
# Iteration 8: 100%|██████████| 50/50 [00:00<00:00, 4670.82it/s, episode=450,
# return=-22.700]
# Iteration 9: 100%|██████████| 50/50 [00:00<00:00, 4705.19it/s, episode=500,
# return=-61.700]

# Q-learning算法最终收敛得到的策略为：
# ^ooo ovoo ovoo ^ooo ^ooo ovoo ooo> ^ooo ^ooo ooo> ooo> ovoo
# ooo> ooo> ooo> ooo> ooo> ooo> ^ooo ooo> ooo> ooo> ooo> ovoo
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ^ooo **** **** **** **** **** **** **** **** **** **** EEEE
```

<!-- course-full-migration:hrl-code:lesson5:end -->

<!-- course-full-migration:hrl:lesson6:start -->

## 动手学强化学习 · 第6章 Dyna-Q 算法

教程链接：[Dyna-Q 算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第6章-Dyna-Q算法.ipynb)

在强化学习中，“模型”通常指与智能体交互的环境模型，即对环境的状态转移概率和奖励函数进行建模。根据是否具有环境模型，强化学习算法分为两种：基于模型的强化学习（model-based reinforcement learning）和无模型的强化学习（model-free reinforcement learning）。
- 无模型的强化学习根据智能体与环境交互采样到的数据直接进行策略提升或者价值估计，如两种时序差分算法，即 Sarsa 和 Q-learning 算法，便是两种无模型的强化学习方法。
- 在基于模型的强化学习中，模型可以是事先知道的，也可以是根据智能体与环境交互采样到的数据学习得到的，然后用这个模型帮助策略提升或者价值估计。两种动态规划算法，即策略迭代和价值迭代，则是基于模型的强化学习方法，在这两种算法中环境模型是事先已知的。 Dyna-Q 算法也是非常基础的基于模型的强化学习算法，不过它的环境模型是通过采样数据估计得到的。

Dyna-Q 使用一种叫做 Q-planning 的方法来基于模型生成一些模拟数据，然后用模拟数据和真实数据一起改进策略。Q-planning 每次选取一个曾经访问过的状态$s$，采取一个曾经在该状态下执行过的动作$a$，通过模型得到转移后的状态$s^\prime$以及奖励$r$，并根据这个模拟数据$(s,a,r,s^\prime)$，用 Q-learning 的更新方式来更新动作价值函数。

```python
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import random
import time
from typing import Tuple

class CliffWalkingEnv:
    def __init__(self, ncol:int, nrow:int):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action:int) -> Tuple[int, int, bool]:  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self) -> int:  # 回归初始状态,起点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x
```

```python
class Policy:
    """算法基类"""
    def __init__(self, ncol:int, nrow:int, epsilon:float, alpha:float, gamma:float, n_action:int=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

    def take_action(self, state:int) -> int:  # 选取下一步的操作,具体实现为epsilon-贪婪
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def best_action(self, state:int) -> int:  # 用于打印策略
        Q_max = np.max(self.Q_table[state])
        a = [0 for _ in range(self.n_action)]
        for i in range(self.n_action):  # 若两个动作的价值一样,都会记录下来
            if self.Q_table[state, i] == Q_max:
                a[i] = 1
        return a

    def update(self, *args, **argv):
        raise NotImplementedError
```

```python
class DynaQ(Policy):
    """ Dyna-Q算法 """
    def __init__(self, 
                 ncol:int,
                 nrow:int,
                 epsilon:float,
                 alpha:float,
                 gamma:float,
                 n_planning:int,
                 n_action:int=4):
        super().__init__(ncol, nrow, epsilon, alpha, gamma, n_action)

        self.n_planning = n_planning  #执行Q-planning的次数, 对应1次Q-learning
        self.model = dict()  # 环境模型

    def q_learning(self, s0:int, a0:int, r:float, s1:int):
        td_error = r + self.gamma * self.Q_table[s1].max(
        ) - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error

    def update(self, s0:int, a0:int, r:float, s1:int):
        self.q_learning(s0, a0, r, s1)
        self.model[(s0, a0)] = r, s1  # 将数据添加到模型中
        for _ in range(self.n_planning):  # Q-planning循环
            # 随机选择曾经遇到过的状态动作对
            (s, a), (r, s_) = random.choice(list(self.model.items()))
            self.q_learning(s, a, r, s_)
```

```python
def DynaQ_CliffWalking(n_planning:int) -> list:
    ncol = 12
    nrow = 4
    env = CliffWalkingEnv(ncol, nrow)
    epsilon = 0.01
    alpha = 0.1
    gamma = 0.9
    agent = DynaQ(ncol, nrow, epsilon, alpha, gamma, n_planning)
    num_episodes = 300  # 智能体在环境中运行多少条序列

    return_list = []  # 记录每一条序列的回报
    for i in range(10):  # 显示10个进度条
        # tqdm的进度条功能
        with tqdm(total=int(num_episodes / 10),
                  desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, done = env.step(action)
                    episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                    agent.update(state, action, reward, next_state)
                    state = next_state
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                    pbar.set_postfix({
                        'episode':
                        '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return':
                        '%.3f' % np.mean(return_list[-10:])
                    })
                pbar.update(1)
    return return_list
```

```python
np.random.seed(0)
random.seed(0)
n_planning_list = [0, 2, 20]
for n_planning in n_planning_list:
    print('Q-planning步数为：%d' % n_planning)
    time.sleep(0.5)
    return_list = DynaQ_CliffWalking(n_planning)
    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list,
             return_list,
             label=str(n_planning) + ' planning steps')
plt.legend()
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Dyna-Q on {}'.format('Cliff Walking'))
plt.show()
```

随着 Q-planning 步数的增多，Dyna-Q 算法的收敛速度也随之变快。当然，并不是在所有的环境中，都是 Q-planning 步数越大则算法收敛越快，这取决于环境是否是确定性的，以及环境模型的精度。在上述悬崖漫步环境中，状态的转移是完全确定性的，构建的环境模型的精度是最高的，所以可以通过增加 Q-planning 步数来直接降低算法的样本复杂度。

<!-- course-full-migration:hrl:lesson6:end -->

<!-- course-full-migration:hrl-code:lesson6:start -->

## 动手学强化学习 · 第6章 Dyna-Q 算法 · 代码

```python
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import random
import time

class CliffWalkingEnv:
    def __init__(self, ncol, nrow):
        self.nrow = nrow
        self.ncol = ncol
        self.x = 0  # 记录当前智能体位置的横坐标
        self.y = self.nrow - 1  # 记录当前智能体位置的纵坐标

    def step(self, action):  # 外部调用这个函数来改变当前位置
        # 4种动作, change[0]:上, change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        self.x = min(self.ncol - 1, max(0, self.x + change[action][0]))
        self.y = min(self.nrow - 1, max(0, self.y + change[action][1]))
        next_state = self.y * self.ncol + self.x
        reward = -1
        done = False
        if self.y == self.nrow - 1 and self.x > 0:  # 下一个位置在悬崖或者目标
            done = True
            if self.x != self.ncol - 1:
                reward = -100
        return next_state, reward, done

    def reset(self):  # 回归初始状态,起点在左上角
        self.x = 0
        self.y = self.nrow - 1
        return self.y * self.ncol + self.x
```

```python
class DynaQ:
    """ Dyna-Q算法 """
    def __init__(self,
                 ncol,
                 nrow,
                 epsilon,
                 alpha,
                 gamma,
                 n_planning,
                 n_action=4):
        self.Q_table = np.zeros([nrow * ncol, n_action])  # 初始化Q(s,a)表格
        self.n_action = n_action  # 动作个数
        self.alpha = alpha  # 学习率
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略中的参数

        self.n_planning = n_planning  #执行Q-planning的次数, 对应1次Q-learning
        self.model = dict()  # 环境模型

    def take_action(self, state):  # 选取下一步的操作
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.n_action)
        else:
            action = np.argmax(self.Q_table[state])
        return action

    def q_learning(self, s0, a0, r, s1):
        td_error = r + self.gamma * self.Q_table[s1].max(
        ) - self.Q_table[s0, a0]
        self.Q_table[s0, a0] += self.alpha * td_error

    def update(self, s0, a0, r, s1):
        self.q_learning(s0, a0, r, s1)
        self.model[(s0, a0)] = r, s1  # 将数据添加到模型中
        for _ in range(self.n_planning):  # Q-planning循环
            # 随机选择曾经遇到过的状态动作对
            (s, a), (r, s_) = random.choice(list(self.model.items()))
            self.q_learning(s, a, r, s_)
```

```python
def DynaQ_CliffWalking(n_planning):
    ncol = 12
    nrow = 4
    env = CliffWalkingEnv(ncol, nrow)
    epsilon = 0.01
    alpha = 0.1
    gamma = 0.9
    agent = DynaQ(ncol, nrow, epsilon, alpha, gamma, n_planning)
    num_episodes = 300  # 智能体在环境中运行多少条序列

    return_list = []  # 记录每一条序列的回报
    for i in range(10):  # 显示10个进度条
        # tqdm的进度条功能
        with tqdm(total=int(num_episodes / 10),
                  desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):  # 每个进度条的序列数
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    next_state, reward, done = env.step(action)
                    episode_return += reward  # 这里回报的计算不进行折扣因子衰减
                    agent.update(state, action, reward, next_state)
                    state = next_state
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:  # 每10条序列打印一下这10条序列的平均回报
                    pbar.set_postfix({
                        'episode':
                        '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return':
                        '%.3f' % np.mean(return_list[-10:])
                    })
                pbar.update(1)
    return return_list
```

```python
np.random.seed(0)
random.seed(0)
n_planning_list = [0, 2, 20]
for n_planning in n_planning_list:
    print('Q-planning步数为：%d' % n_planning)
    time.sleep(0.5)
    return_list = DynaQ_CliffWalking(n_planning)
    episodes_list = list(range(len(return_list)))
    plt.plot(episodes_list,
             return_list,
             label=str(n_planning) + ' planning steps')
plt.legend()
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Dyna-Q on {}'.format('Cliff Walking'))
plt.show()

# Q-planning步数为：0

# Iteration 0: 100%|██████████| 30/30 [00:00<00:00, 615.42it/s, episode=30,
# return=-138.400]
# Iteration 1: 100%|██████████| 30/30 [00:00<00:00, 1079.50it/s, episode=60,
# return=-64.100]
# Iteration 2: 100%|██████████| 30/30 [00:00<00:00, 1303.35it/s, episode=90,
# return=-46.000]
# Iteration 3: 100%|██████████| 30/30 [00:00<00:00, 1169.51it/s, episode=120,
# return=-38.000]
# Iteration 4: 100%|██████████| 30/30 [00:00<00:00, 1806.96it/s, episode=150,
# return=-28.600]
# Iteration 5: 100%|██████████| 30/30 [00:00<00:00, 2303.21it/s, episode=180,
# return=-25.300]
# Iteration 6: 100%|██████████| 30/30 [00:00<00:00, 2473.64it/s, episode=210,
# return=-23.600]
# Iteration 7: 100%|██████████| 30/30 [00:00<00:00, 2344.37it/s, episode=240,
# return=-20.100]
# Iteration 8: 100%|██████████| 30/30 [00:00<00:00, 1735.84it/s, episode=270,
# return=-17.100]
# Iteration 9: 100%|██████████| 30/30 [00:00<00:00, 2827.94it/s, episode=300,
# return=-16.500]

# Q-planning步数为：2

# Iteration 0: 100%|██████████| 30/30 [00:00<00:00, 425.09it/s, episode=30,
# return=-53.800]
# Iteration 1: 100%|██████████| 30/30 [00:00<00:00, 655.71it/s, episode=60,
# return=-37.100]
# Iteration 2: 100%|██████████| 30/30 [00:00<00:00, 799.69it/s, episode=90,
# return=-23.600]
# Iteration 3: 100%|██████████| 30/30 [00:00<00:00, 915.34it/s, episode=120,
# return=-18.500]
# Iteration 4: 100%|██████████| 30/30 [00:00<00:00, 1120.39it/s, episode=150,
# return=-16.400]
# Iteration 5: 100%|██████████| 30/30 [00:00<00:00, 1437.24it/s, episode=180,
# return=-16.400]
# Iteration 6: 100%|██████████| 30/30 [00:00<00:00, 1366.79it/s, episode=210,
# return=-13.400]
# Iteration 7: 100%|██████████| 30/30 [00:00<00:00, 1457.62it/s, episode=240,
# return=-13.200]
# Iteration 8: 100%|██████████| 30/30 [00:00<00:00, 1743.68it/s, episode=270,
# return=-13.200]
# Iteration 9: 100%|██████████| 30/30 [00:00<00:00, 1699.59it/s, episode=300,
# return=-13.500]

# Q-planning步数为：20

# Iteration 0: 100%|██████████| 30/30 [00:00<00:00, 143.91it/s, episode=30,
# return=-18.500]
# Iteration 1: 100%|██████████| 30/30 [00:00<00:00, 268.53it/s, episode=60,
# return=-13.600]
# Iteration 2: 100%|██████████| 30/30 [00:00<00:00, 274.53it/s, episode=90,
# return=-13.000]
# Iteration 3: 100%|██████████| 30/30 [00:00<00:00, 264.25it/s, episode=120,
# return=-13.500]
# Iteration 4: 100%|██████████| 30/30 [00:00<00:00, 263.58it/s, episode=150,
# return=-13.500]
# Iteration 5: 100%|██████████| 30/30 [00:00<00:00, 245.27it/s, episode=180,
# return=-13.000]
# Iteration 6: 100%|██████████| 30/30 [00:00<00:00, 257.16it/s, episode=210,
# return=-22.000]
# Iteration 7: 100%|██████████| 30/30 [00:00<00:00, 257.08it/s, episode=240,
# return=-23.200]
# Iteration 8: 100%|██████████| 30/30 [00:00<00:00, 261.12it/s, episode=270,
# return=-13.000]
# Iteration 9: 100%|██████████| 30/30 [00:00<00:00, 213.01it/s, episode=300,
# return=-13.400]
```

<!-- course-full-migration:hrl-code:lesson6:end -->

<!-- course-full-migration:rl-book:ch5 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 5 Monte Carlo Methods

In this chapter we consider our first learning methods for estimating value functions and
discovering optimal policies. Unlike the previous chapter, here we do not assume complete
knowledge of the environment. Monte Carlo methods require only experience—sample
sequences of states, actions, and rewards from actual or simulated interaction with an
environment. Learning from actual experience is striking because it requires no prior
knowledge of the environment’s dynamics, yet can still attain optimal behavior. Learning
from simulated experience is also powerful. Although a model is required, the model need
only generate sample transitions, not the complete probability distributions of all possible
transitions that is required for dynamic programming (DP). In surprisingly many cases it
is easy to generate experience sampled according to the desired probability distributions,
but infeasible to obtain the distributions in explicit form.
Monte Carlo methods are ways of solving the reinforcement learning problem based on
averaging sample returns. To ensure that well-defined returns are available, here we define
Monte Carlo methods only for episodic tasks. That is, we assume experience is divided
into episodes, and that all episodes eventually terminate no matter what actions are
selected. Only on the completion of an episode are value estimates and policies changed.
Monte Carlo methods can thus be incremental in an episode-by-episode sense, but not in
a step-by-step (online) sense. The term “Monte Carlo” is often used more broadly for
any estimation method whose operation involves a significant random component. Here
we use it specifically for methods based on averaging complete returns (as opposed to
methods that learn from partial returns, considered in the next chapter).
Monte Carlo methods sample and average returns for each state–action pair much like
the bandit methods we explored in Chapter 2 sample and average rewards for each action.
The main difference is that now there are multiple states, each acting like a different
bandit problem (like an associative-search or contextual bandit) and the different bandit
problems are interrelated. That is, the return after taking an action in one state depends
on the actions taken in later states in the same episode. Because all the action selections
are undergoing learning, the problem becomes nonstationary from the point of view of
the earlier state.
To handle the nonstationarity, we adapt the idea of general policy iteration (GPI)
developed in Chapter 4 for DP. Whereas there we computed value functions from knowledge
of the MDP, here we learn value functions from sample returns with the MDP. The value
functions and corresponding policies still interact to attain optimality in essentially the
same way (GPI). As in the DP chapter, first we consider the prediction problem (the
computation of vπ and qπ for a fixed arbitrary policy π) then policy improvement, and,
finally, the control problem and its solution by GPI. Each of these ideas taken from DP
is extended to the Monte Carlo case in which only sample experience is available.
#### 5.1 Monte Carlo Prediction

We begin by considering Monte Carlo methods for learning the state-value function for a
given policy. Recall that the value of a state is the expected return—expected cumulative
future discounted reward—starting from that state. An obvious way to estimate it from
experience, then, is simply to average the returns observed after visits to that state. As
more returns are observed, the average should converge to the expected value. This idea
underlies all Monte Carlo methods.
In particular, suppose we wish to estimate vπ (s), the value of a state s under policy π,
given a set of episodes obtained by following π and passing through s. Each occurrence
of state s in an episode is called a visit to s. Of course, s may be visited multiple times
in the same episode; let us call the first time it is visited in an episode the first visit
to s.Thefirst-visit MC method estimates vπ (s) as the average of the returns following
first visits to s, whereas the every-visit MC method averages the returns following all
visits to s. These two Monte Carlo (MC) methods are very similar but have slightly
different theoretical properties. First-visit MC has been most widely studied, dating back
to the 1940s, and is the one we focus on in this chapter. Every-visit MC extends more
naturally to function approximation and eligibility traces, as discussed in Chapters 9 and
12. First-visit MC is shown in procedural form in the box. Every-visit MC would be the
same except without the check for St having occurred earlier in the episode.
First-visit MC prediction, for estimating V πvπ
Input: a policy π to be evaluated
Initialize:
V (s) 2R, arbitrarily, for all s 2S
Returns(s)  an empty list, for all s 2S
Loop forever (for each episode):
Generate an episode following π: S0,A0,R1,S1,A1,R2,...,ST γ1,AT γ1,RT
G  0
Loop for each step of episode, t = T γ1,Tγ2,...,0:
G  γG + Rt+1
Unless St appears in S0,S1,...,Stγ1:
Append G to Returns(St)
V (St)  average(Returns(St))
Both first-visit MC and every-visit MC converge to vπ (s) as the number of visits (or
first visits) to s goes to infinity. This is easy to see for the case of first-visit MC. In
this case each return is an independent, identically distributed estimate of vπ (s)with
finite variance. By the law of large numbers the sequence of averages of these estimates
converges to their expected value. Each average is itself an unbiased estimate, and the
standard deviation of its error falls as 1/pn,wheren is the number of returns averaged.
Every-visit MC is less straightforward, but its estimates also converge quadratically to
vπ (s) (Singh and Sutton, 1996).
The use of Monte Carlo methods is best illustrated through an example.
Example 5.1: Blackjack The object of the popular casino card game of blackjack is to
obtain cards the sum of whose numerical values is as great as possible without exceeding
21. All face cards count as 10, and an ace can count either as 1 or as 11. We consider
the version in which each player competes independently against the dealer. The game
begins with two cards dealt to both dealer and player. One of the dealer’s cards is face
up and the other is face down. If the player has 21 immediately (an ace and a 10-card),
it is called a natural. He then wins unless the dealer also has a natural, in which case the
game is a draw. If the player does not have a natural, then he can request additional
cards, one by one (hits), until he either stops (sticks) or exceeds 21 (goes bust). If he goes
bust, he loses; if he sticks, then it becomes the dealer’s turn. The dealer hits or sticks
according to a fixed strategy without choice: he sticks on any sum of 17 or greater, and
hits otherwise. If the dealer goes bust, then the player wins; otherwise, the outcome—win,
lose, or draw—is determined by whose final sum is closer to 21.
Playing blackjack is naturally formulated as an episodic finite MDP. Each game of
blackjack is an episode. Rewards of +1, γ1, and 0 are given for winning, losing, and
drawing, respectively. All rewards within a game are zero, and we do not discount (γ = 1);
therefore these terminal rewards are also the returns. The player’s actions are to hit or
to stick. The states depend on the player’s cards and the dealer’s showing card. We
assume that cards are dealt from an infinite deck (i.e., with replacement) so that there is
no advantage to keeping track of the cards already dealt. If the player holds an ace that
he could count as 11 without going bust, then the ace is said to be usable. In this case
it is always counted as 11 because counting it as 1 would make the sum 11 or less, in
which case there is no decision to be made because, obviously, the player should always
hit. Thus, the player makes decisions on the basis of three variables: his current sum
(12–21), the dealer’s one showing card (ace–10), and whether or not he holds a usable
ace. This makes for a total of 200 states.
Consider the policy that sticks if the player’s sum is 20 or 21, and otherwise hits. To
find the state-value function for this policy by a Monte Carlo approach, one simulates
many blackjack games using the policy and averages the returns following each state.
In this way, we obtained the estimates of the state-value function shown in Figure 5.1.
The estimates for states with a usable ace are less certain and less regular because these
states are less common. In any event, after 500,000 games the value function is very well
approximated.
+1
!1
A
Dealer showing1012Player sum
21
After 500,000 episodesAfter 10,000 episodes
Usable
ace
No
usable
ace
Figure 5.1: Approximate state-value functions for the blackjack policy that sticks only on 20
or 21, computed by Monte Carlo policy evaluation.
Exercise 5.1 Consider the diagrams on the right in Figure 5.1. Why does the estimated
value function jump up for the last two rows in the rear? Why does it drop off for the
whole last row on the left? Why are the frontmost values higher in the upper diagrams
than in the lower? ∗
Exercise 5.2 Suppose every-visit MC was used instead of first-visit MC on the blackjack
task. Would you expect the results to be very different? Why or why not? ∗
Although we have complete knowledge of the environment in the blackjack task, it
would not be easy to apply DP methods to compute the value function. DP methods
require the distribution of next events—in particular, they require the environments
dynamics as given by the four-argument function p—and it is not easy to determine
this for blackjack. For example, suppose the player’s sum is 14 and he chooses to stick.
What is his probability of terminating with a reward of +1 as a function of the dealer’s
showing card? All of the probabilities must be computed before DP can be applied, and
such computations are often complex and error-prone. In contrast, generating the sample
games required by Monte Carlo methods is easy. This is the case surprisingly often; the
ability of Monte Carlo methods to work with sample episodes alone can be a significant
advantage even when one has complete knowledge of the environment’s dynamics.
Can we generalize the idea of backup diagrams to Monte Carlo algorithms? The
general idea of a backup diagram is to show at the top the root node to be updated and
to show below all the transitions and leaf nodes whose rewards and estimated values
contribute to the update. For Monte Carlo estimation of vπ , the root is a state node, and
below it is the entire trajectory of transitions along a particular single episode, ending
at the terminal state, as shown to the right. Whereas the DP diagram (page 59)
shows all possible transitions, the Monte Carlo diagram shows only those sampled
on the one episode. Whereas the DP diagram includes only one-step transitions,
the Monte Carlo diagram goes all the way to the end of the episode. These
differences in the diagrams accurately reflect the fundamental differences between
the algorithms.
An important fact about Monte Carlo methods is that the estimates for each
state are independent. The estimate for one state does not build upon the estimate
of any other state, as is the case in DP. In other words, Monte Carlo methods do
not bootstrap as we defined it in the previous chapter.
In particular, note that the computational expense of estimating the value of
a single state is independent of the number of states. This can make Monte Carlo
methods particularly attractive when one requires the value of only one or a subset
of states. One can generate many sample episodes starting from the states of interest,
averaging returns from only these states, ignoring all others. This is a third advantage
Monte Carlo methods can have over DP methods (after the ability to learn from actual
experience and from simulated experience).
A bubble on a wire loop.
From Hersh and Griego (1969). Reproduced with
permission. ©1969 Scientific American, a divi-
sion of Nature America, Inc. All rights reserved.
Example 5.2: Soap Bubble Suppose a wire
frame forming a closed loop is dunked in soapy
water to form a soap surface or bubble conform-
ing at its edges to the wire frame. If the geom-
etry of the wire frame is irregular but known,
how can you compute the shape of the surface?
The shape has the property that the total force
on each point exerted by neighboring points is
zero (or else the shape would change). This
means that the surface’s height at any point is
the average of its heights at points in a small
circle around that point. In addition, the sur-
face must meet at its boundaries with the wire
frame. The usual approach to problems of this
kind is to put a grid over the area covered by
the surface and solve for its height at the grid points by an iterative computation. Grid
points at the boundary are forced to the wire frame, and all others are adjusted toward
the average of the heights of their four nearest neighbors. This process then iterates, much
like DP’s iterative policy evaluation, and ultimately converges to a close approximation
to the desired surface.
This is similar to the kind of problem for which Monte Carlo methods were originally
designed. Instead of the iterative computation described above, imagine standing on the
surface and taking a random walk, stepping randomly from grid point to neighboring
grid point, with equal probability, until you reach the boundary. It turns out that the
expected value of the height at the boundary is a close approximation to the height of
the desired surface at the starting point (in fact, it is exactly the value computed by the
iterative method described above). Thus, one can closely approximate the height of the
surface at a point by simply averaging the boundary heights of many walks started at
the point. If one is interested in only the value at one point, or any fixed small set of
points, then this Monte Carlo method can be far more eγcient than the iterative method
based on local consistency.
#### 5.2 Monte Carlo Estimation of Action Values

If a model is not available, then it is particularly useful to estimate action values (the
values of state–action pairs) rather than state values. With a model, state values alone are
suγcient to determine a policy; one simply looks ahead one step and chooses whichever
action leads to the best combination of reward and next state, as we did in the chapter on
DP. Without a model, however, state values alone are not suγcient. One must explicitly
estimate the value of each action in order for the values to be useful in suggesting a policy.
Thus, one of our primary goals for Monte Carlo methods is to estimate q∗. To achieve
this, we first consider the policy evaluation problem for action values.
The policy evaluation problem for action values is to estimate qπ (s, a), the expected
return when starting in state s, taking action a, and thereafter following policy π.The
Monte Carlo methods for this are essentially the same as just presented for state values,
except now we talk about visits to a state–action pair rather than to a state. A state–
action pair s, a is said to be visited in an episode if ever the state s is visited and action
a is taken in it. The every-visit MC method estimates the value of a state–action pair
as the average of the returns that have followed all the visits to it. The first-visit MC
method averages the returns following the first time in each episode that the state was
visited and the action was selected. These methods converge quadratically, as before, to
the true expected values as the number of visits to each state–action pair approaches
infinity.
The only complication is that many state–action pairs may never be visited. If π is
a deterministic policy, then in following π one will observe returns only for one of the
actions from each state. With no returns to average, the Monte Carlo estimates of the
other actions will not improve with experience. This is a serious problem because the
purpose of learning action values is to help in choosing among the actions available in
each state. To compare alternatives we need to estimate the value of all the actions from
each state, not just the one we currently favor.
This is the general problem of maintaining exploration, as discussed in the context
of the k -armed bandit problem in Chapter 2. For policy evaluation to work for action
values, we must assure continual exploration. One way to do this is by specifying that
the episodes start in a state–action pair, and that every pair has a nonzero probability of
being selected as the start. This guarantees that all state–action pairs will be visited an
infinite number of times in the limit of an infinite number of episodes. We call this the
assumption of exploring starts.
The assumption of exploring starts is sometimes useful, but of course it cannot be
relied upon in general, particularly when learning directly from actual interaction with an
environment. In that case the starting conditions are unlikely to be so helpful. The most
common alternative approach to assuring that all state–action pairs are encountered is
to consider only policies that are stochastic with a nonzero probability of selecting all
actions in each state. We discuss two important variants of this approach in later sections.
For now, we retain the assumption of exploring starts and complete the presentation of a
full Monte Carlo control method.
Exercise 5.3 What is the backup diagram for Monte Carlo estimation of qπ ? ∗
#### 5.3 Monte Carlo Control

We are now ready to consider how Monte Carlo estimation can be used in control, that
is, to approximate optimal policies. The overall idea is to proceed according to the same
pattern as in the DP chapter, that is, according to the idea of generalized policy iteration
evaluation
improvement
π Q
πγgreedy(Q)
Qγqπ
(GPI). In GPI one maintains both an approximate policy and
an approximate value function. The value function is repeatedly
altered to more closely approximate the value function for the
current policy, and the policy is repeatedly improved with respect
to the current value function, as suggested by the diagram to
the right. These two kinds of changes work against each other to
some extent, as each creates a moving target for the other, but
together they cause both policy and value function to approach
optimality.
To begin, let us consider a Monte Carlo version of classical policy iteration. In
this method, we perform alternating complete steps of policy evaluation and policy
improvement, beginning with an arbitrary policy π0 and ending with the optimal policy
and optimal action-value function:
π0
E
γ!qπ0
I
γ!π1
E
γ!qπ1
I
γ!π2
E
γ! · · ·
I
γ!π∗
E
γ!q∗,
where
E
γ! denotes a complete policy evaluation and
I
γ! denotes a complete policy
improvement. Policy evaluation is done exactly as described in the preceding section.
Many episodes are experienced, with the approximate action-value function approaching
the true function asymptotically. For the moment, let us assume that we do indeed
observe an infinite number of episodes and that, in addition, the episodes are generated
with exploring starts. Under these assumptions, the Monte Carlo methods will compute
each qπk exactly, for arbitrary πk.
Policy improvement is done by making the policy greedy with respect to the current
value function. In this case we have an action-value function, and therefore no model is
needed to construct the greedy policy. For any action-value function q, the corresponding
greedy policy is the one that, for each s 2S, deterministically chooses an action with
maximal action-value:
π(s) .= arg max
a
q(s, a). (5.1)
Policy improvement then can be done by constructing each πk+1 as the greedy policy
with respect to qπk . The policy improvement theorem (Section 4.2) then applies to πk
and πk+1 because, for all s 2S,
qπk (s, πk+1(s)) = qπk (s, arg max a qπk (s, a))
= max
a
qπk (s, a)
γ qπk (s, πk(s))
γ vπk (s).
As we discussed in the previous chapter, the theorem assures us that each πk+1 is uniformly
better than πk, or just as good as πk, in which case they are both optimal policies. This
in turn assures us that the overall process converges to the optimal policy and optimal
value function. In this way Monte Carlo methods can be used to find optimal policies
given only sample episodes and no other knowledge of the environment’s dynamics.
We made two unlikely assumptions above in order to easily obtain this guarantee of
convergence for the Monte Carlo method. One was that the episodes have exploring
starts, and the other was that policy evaluation could be done with an infinite number of
episodes. To obtain a practical algorithm we will have to remove both assumptions. We
postpone consideration of the first assumption until later in this chapter.
For now we focus on the assumption that policy evaluation operates on an infinite
number of episodes. This assumption is relatively easy to remove. In fact, the same issue
arises even in classical DP methods such as iterative policy evaluation, which also converge
only asymptotically to the true value function. In both DP and Monte Carlo cases there
are two ways to solve the problem. One is to hold firm to the idea of approximating qπk
in each policy evaluation. Measurements and assumptions are made to obtain bounds
on the magnitude and probability of error in the estimates, and then suγcient steps are
taken during each policy evaluation to assure that these bounds are suγciently small.
This approach can probably be made completely satisfactory in the sense of guaranteeing
correct convergence up to some level of approximation. However, it is also likely to require
far too many episodes to be useful in practice on any but the smallest problems.
There is a second approach to avoiding the infinite number of episodes nominally
required for policy evaluation, in which we give up trying to complete policy evaluation
before returning to policy improvement. On each evaluation step we move the value
function toward qπk , but we do not expect to actually get close except over many steps.
We used this idea when we first introduced the idea of GPI in Section 4.6. One extreme
form of the idea is value iteration, in which only one iteration of iterative policy evaluation
is performed between each step of policy improvement. The in-place version of value
iteration is even more extreme; there we alternate between improvement and evaluation
steps for single states.
For Monte Carlo policy iteration it is natural to alternate between evaluation and
improvement on an episode-by-episode basis. After each episode, the observed returns
are used for policy evaluation, and then the policy is improved at all the states visited in
the episode. A complete simple algorithm along these lines, which we call Monte Carlo
ES, for Monte Carlo with Exploring Starts, is given in pseudocode in the box on the next
page.
Monte Carlo ES (Exploring Starts), for estimating π ππ∗
Initialize:
π(s) 2A(s) (arbitrarily), for all s 2S
Q(s, a) 2R (arbitrarily), for all s 2S, a 2A(s)
Returns(s, a)  empty list, for all s 2S, a 2A(s)
Loop forever (for each episode):
Choose S0 2S, A0 2A(S0) randomly such that all pairs have probability > 0
Generate an episode from S0,A0, following π: S0,A0,R1,...,ST γ1,AT γ1,RT
G  0
Loop for each step of episode, t = T γ1,Tγ2,...,0:
G  γG + Rt+1
Unless the pair St,At appears in S0,A0,S1,A1 ...,Stγ1,Atγ1:
Append G to Returns(St,At)
Q(St,At)  average(Returns(St,At))
π(St)  arg maxa Q(St,a)
Exercise 5.4 The pseudocode for Monte Carlo ES is ineγcient because, for each state–
action pair, it maintains a list of all returns and repeatedly calculates their mean. It would
be more eγcient to use techniques similar to those explained in Section 2.4 to maintain
just the mean and a count (for each state–action pair) and update them incrementally.
Describe how the pseudocode would be altered to achieve this. ∗
In Monte Carlo ES, all the returns for each state–action pair are accumulated and
averaged, irrespective of what policy was in force when they were observed. It is easy
to see that Monte Carlo ES cannot converge to any suboptimal policy. If it did, then
the value function would eventually converge to the value function for that policy, and
that in turn would cause the policy to change. Stability is achieved only when both
the policy and the value function are optimal. Convergence to this optimal fixed point
seems inevitable as the changes to the action-value function decrease over time, but has
not yet been formally proved. In our opinion, this is one of the most fundamental open
theoretical questions in reinforcement learning (for a partial solution, see Tsitsiklis, 2002).
Example 5.3: Solving Blackjack It is straightforward to apply Monte Carlo ES to
blackjack. Because the episodes are all simulated games, it is easy to arrange for exploring
starts that include all possibilities. In this case one simply picks the dealer’s cards, the
player’s sum, and whether or not the player has a usable ace, all at random with equal
probability. As the initial policy we use the policy evaluated in the previous blackjack
example, that which sticks only on 20 or 21. The initial action-value function can be zero
for all state–action pairs. Figure 5.2 shows the optimal policy for blackjack found by
Monte Carlo ES. This policy is the same as the “basic” strategy of Thorp (1966) with the
sole exception of the leftmost notch in the policy for a usable ace, which is not present
in Thorp’s strategy. We are uncertain of the reason for this discrepancy, but confident
that what is shown here is indeed the optimal policy for the version of blackjack we have
described.
Usable
ace
No
usable
ace
20
10A23456789
Dealer showing
Player sum
HIT
STICK 19
21
11
12
13
14
15
16
17
18
!*
10A23456789
HIT
STICK 20 19
21
11
12
13
14
15
16
17
18
V*
21
1012
A
Dealer showing Player sum 10 A 12
21
+1
"1
v*
Usable
ace
No
usable
ace
20
10A23456789
Dealer showing
Player sum
HIT
STICK 19
21
11
12
13
14
15
16
17
18
!*
10A23456789
HIT
STICK 20 19
21
11
12
13
14
15
16
17
18
V*
21
1012
A
Dealer showing Player sum 10 A 12
21
+1
"1
v*
Usable
ace
No
usable
ace
20
10A23456789
Dealer showing
Player sum
HIT
STICK 19
21
11
12
13
14
15
16
17
18
!*
10A23456789
HIT
STICK 20 19
21
11
12
13
14
15
16
17
18
V*
21
1012
A
Dealer showing Player sum 10 A 12
21
+1
"1
v*
Dealer showing
Player sum
* *
Figure 5.2: The optimal policy and state-value function for blackjack, found by Monte Carlo
ES. The state-value function shown was computed from the action-value function found by
Monte Carlo ES.
#### 5.4 Monte Carlo Control without Exploring Starts

How can we avoid the unlikely assumption of exploring starts? The only general way to
ensure that all actions are selected infinitely often is for the agent to continue to select
them. There are two approaches to ensuring this, resulting in what we call on-policy
methods and off-policy methods. On-policy methods attempt to evaluate or improve the
policy that is used to make decisions, whereas off-policy methods evaluate or improve
a policy different from that used to generate the data. The Monte Carlo ES method
developed above is an example of an on-policy method. In this section we show how an
on-policy Monte Carlo control method can be designed that does not use the unrealistic
assumption of exploring starts. Off-policy methods are considered in the next section.
In on-policy control methods the policy is generally soft, meaning that π(a|s) > 0
for all s 2S and all a 2A(s), but gradually shifted closer and closer to a deterministic
optimal policy. Many of the methods discussed in Chapter 2 provide mechanisms for
this. The on-policy method we present in this section uses "-greedy policies, meaning
that most of the time they choose an action that has maximal estimated action value,
but with probability " they instead select an action at random. That is, all nongreedy
actions are given the minimal probability of selection, " |A(s)| , and the remaining bulk of
the probability, 1 γ" + " |A(s)| , is given to the greedy action. The "-greedy policies are
examples of "-soft policies, defined as policies for which π(a|s) γ " |A(s)| for all states and
actions, for some ">0. Among "-soft policies, "-greedy policies are in some sense those
that are closest to greedy.
The overall idea of on-policy Monte Carlo control is still that of GPI. As in Monte
Carlo ES, we use first-visit MC methods to estimate the action-value function for the
current policy. Without the assumption of exploring starts, however, we cannot simply
improve the policy by making it greedy with respect to the current value function, because
that would prevent further exploration of nongreedy actions. Fortunately, GPI does not
require that the policy be taken all the way to a greedy policy, only that it be moved
toward a greedy policy. In our on-policy method we will move it only to an "-greedy
policy. For any "-soft policy, π, any "-greedy policy with respect to qπ is guaranteed to
be better than or equal to π. The complete algorithm is given in the box below.
On-policy first-visit MC control (for "-soft policies), estimates π ππ∗
Algorithm parameter: small ">0
Initialize:
π  an arbitrary "-soft policy
Q(s, a) 2R (arbitrarily), for all s 2S, a 2A(s)
Returns(s, a)  empty list, for all s 2S, a 2A(s)
Repeat forever (for each episode):
Generate an episode following π: S0,A0,R1,...,ST γ1,AT γ1,RT
G  0
Loop for each step of episode, t = T γ1,Tγ2,...,0:
G  γG + Rt+1
Unless the pair St,At appears in S0,A0,S1,A1 ...,Stγ1,Atγ1:
Append G to Returns(St,At)
Q(St,At)  average(Returns(St,At))
A∗  arg maxa Q(St,a) (with ties broken arbitrarily)
For all a 2A(St):
π(a|St)  
⊂
1 γ" + "/|A(St)| if a = A∗
"/|A(St)| if a 6= A∗
That any "-greedy policy with respect to qπ is an improvement over any "-soft policy
π is assured by the policy improvement theorem. Let π0 be the "-greedy policy. The
conditions of the policy improvement theorem apply because for any s 2S:
qπ (s, π0(s)) = X
a
π0(a|s)qπ (s, a)
= " |A(s)| X a qπ (s, a)+(1γ") max a qπ (s, a) (5.2)
γ " |A(s)| X a qπ (s, a)+(1γ") X a π(a|s) γ " |A(s)| 1 γ" qπ (s, a)
(the sum is a weighted average with nonnegative weights summing to 1, and as such it
must be less than or equal to the largest number averaged)
= " |A(s)| X a qπ (s, a) γ " |A(s)| X a qπ (s, a)+ X a π(a|s)qπ (s, a)
= vπ (s).
Thus, by the policy improvement theorem, π0 γπ (i.e., vπ0 (s) γvπ (s), for all s 2S). We
now prove that equality can hold only when both π0 and π are optimal among the "-soft
policies, that is, when they are better than or equal to all other "-soft policies.
Consider a new environment that is just like the original environment, except with the
requirement that policies be "-soft “moved inside” the environment. The new environment
has the same action and state set as the original and behaves as follows. If in state s
and taking action a, then with probability 1 γ" the new environment behaves exactly
like the old environment. With probability " it repicks the action at random, with equal
probabilities, and then behaves like the old environment with the new, random action.
The best one can do in this new environment with general policies is the same as the
best one could do in the original environment with "-soft policies. Let ev∗ and eq∗ denote
the optimal value functions for the new environment. Then a policy π is optimal among
"-soft policies if and only if vπ = ev∗. We know that ev∗ is the unique solution to the
Bellman optimality equation (3.19) with altered transition probabilities:
ev∗(s) = max a
X
s0 ,r
h
(1 γ")p(s0,r|s, a)+ X
a0
"
|A(s)| p(s0,r|s, a0) ih r + γev∗(s0) i
=(1γ") max
a
X
s0 ,r
p(s0,r|s, a) h r + γev∗(s0) i
+ " |A(s)| X a X s0 ,r p(s0,r|s, a) h r + γev∗(s0) i .
When equality holds and the "-soft policy π is no longer improved, then we also know,
from (5.2), that
vπ (s)=(1γ") max a qπ (s, a)+ " |A(s)| X a qπ (s, a)
=(1γ") max
a
X
s0 ,r
p(s0,r|s, a) h r + γvπ (s0) i
+ " |A(s)| X a X s0 ,r p(s0,r|s, a) h r + γvπ (s0) i .
However, this equation is the same as the previous one, except for the substitution of vπ
for ev∗. Because ev∗ is the unique solution, it must be that vπ = ev∗.
In essence, we have shown in the last few pages that policy iteration works for "-soft
policies. Using the natural notion of greedy policy for "-soft policies, one is assured of
improvement on every step, except when the best policy has been found among the "-soft
policies. This analysis is independent of how the action-value functions are determined
at each stage, but it does assume that they are computed exactly. This brings us to
roughly the same point as in the previous section. Now we only achieve the best policy
among the "-soft policies, but on the other hand, we have eliminated the assumption of
exploring starts.
#### 5.5 Off-policy Prediction via Importance Sampling

All learning control methods face a dilemma: They seek to learn action values conditional
on subsequent optimal behavior, but they need to behave non-optimally in order to
explore all actions (to find the optimal actions). How can they learn about the optimal
policy while behaving according to an exploratory policy? The on-policy approach in the
preceding section is actually a compromise—it learns action values not for the optimal
policy, but for a near-optimal policy that still explores. A more straightforward approach
is to use two policies, one that is learned about and that becomes the optimal policy, and
one that is more exploratory and is used to generate behavior. The policy being learned
about is called the target policy, and the policy used to generate behavior is called the
behavior policy. In this case we say that learning is from data “off” the target policy, and
the overall process is termed off-policy learning.
Throughout the rest of this book we consider both on-policy and off-policy methods.
On-policy methods are generally simpler and are considered first. Off-policy methods
require additional concepts and notation, and because the data is due to a different policy,
off-policy methods are often of greater variance and are slower to converge. On the other
hand, off-policy methods are more powerful and general. They include on-policy methods
as the special case in which the target and behavior policies are the same. Off-policy
methods also have a variety of additional uses in applications. For example, they can
often be applied to learn from data generated by a conventional non-learning controller,
or from a human expert. Off-policy learning is also seen by some as key to learning
multi-step predictive models of the world’s dynamics (see Section 17.2; Sutton, 2009;
Sutton et al., 2011).
In this section we begin the study of off-policy methods by considering the prediction
problem, in which both target and behavior policies are fixed. That is, suppose we wish
to estimate vπ or qπ , but all we have are episodes following another policy b,where
b 6= π. In this case, π is the target policy, b is the behavior policy, and both policies are
considered fixed and given.
In order to use episodes from b to estimate values for π, we require that every action
taken under π is also taken, at least occasionally, under b. That is, we require that
π(a|s) > 0impliesb(a|s) > 0. This is called the assumption of coverage. It follows
from coverage that b must be stochastic in states where it is not identical to π.The
target policy π, on the other hand, may be deterministic, and, in fact, this is a case
of particular interest in control applications. In control, the target policy is typically
the deterministic greedy policy with respect to the current estimate of the action-value
function. This policy becomes a deterministic optimal policy while the behavior policy
remains stochastic and more exploratory, for example, an "-greedy policy. In this section,
however, we consider the prediction problem, in which π is unchanging and given.
Almost all off-policy methods utilize importance sampling, a general technique for
estimating expected values under one distribution given samples from another. We apply
importance sampling to off-policy learning by weighting returns according to the relative
probability of their trajectories occurring under the target and behavior policies, called
the importance-sampling ratio. Given a starting state St, the probability of the subsequent
state–action trajectory, At,St+1,At+1,...,ST , occurring under any policy π is
Pr{At,St+1,At+1,...,ST | St,At:T γ1 ∼π}
= π(At|St)p(St+1 |St,At)π(At+1|St+1) ···p(ST |ST γ1,AT γ1)
=
T γ1Y
k=t
π(Ak|Sk)p(Sk+1 |Sk,Ak),
where p here is the state-transition probability function defined by (3.4). Thus, the relative
probability of the trajectory under the target and behavior policies (the importance-
sampling ratio) is
⊂t:T γ1
.=
QT γ1
k=t π(Ak|Sk)p(Sk+1 |Sk,Ak) QT γ1
k=t b(Ak|Sk)p(Sk+1 |Sk,Ak)
=
T γ1Y
k=t
π(Ak|Sk)
b(Ak|Sk) . (5.3)
Although the trajectory probabilities depend on the MDP’s transition probabilities, which
are generally unknown, they appear identically in both the numerator and denominator,
and thus cancel. The importance sampling ratio ends up depending only on the two
policies and the sequence, not on the MDP.
Recall that we wish to estimate the expected returns (values) under the target policy,
but all we have are returns Gt due to the behavior policy. These returns have the wrong
expectation E[Gt|St = s] = vb(s) and so cannot be averaged to obtain vπ .Thisiswhere
importance sampling comes in. The ratio ⊂t:T γ1 transforms the returns to have the right
expected value:
E[⊂t:T γ1Gt | St = s]=vπ (s). (5.4)
Now we are ready to give a Monte Carlo algorithm that averages returns from a batch
of observed episodes following policy b to estimate vπ (s). It is convenient here to number
time steps in a way that increases across episode boundaries. That is, if the first episode
of the batch ends in a terminal state at time 100, then the next episode begins at time
t = 101. This enables us to use time-step numbers to refer to particular steps in particular
episodes. In particular, we can define the set of all time steps in which state s is visited,
denoted T(s). This is for an every-visit method; for a first-visit method, T(s) would only
include time steps that were first visits to s within their episodes. Also, let T (t) denote
the first time of termination following time t, and Gt denote the return after t up through
T (t). Then {Gt}t2T(s) are the returns that pertain to state s, and
γ
⊂t:T (t)γ1
 
t2T(s) are
the corresponding importance-sampling ratios. To estimate vπ (s), we simply scale the
returns by the ratios and average the results:
V (s) .=
P
t2T(s) ⊂t:T (t)γ1Gt
|T(s)| . (5.5)
When importance sampling is done as a simple average in this way it is called ordinary
importance sampling.
An important alternative is weighted importance sampling,whichusesaweighted
average, defined as
V (s) .=
P
t2T(s) ⊂t:T (t)γ1Gt P
t2T(s) ⊂t:T (t)γ1
, (5.6)
or zero if the denominator is zero. To understand these two varieties of importance
sampling, consider the estimates of their first-visit methods after observing a single return
from state s. In the weighted-average estimate, the ratio ⊂t:T (t)γ1 for the single return
cancels in the numerator and denominator, so that the estimate is equal to the observed
return independent of the ratio (assuming the ratio is nonzero). Given that this return
was the only one observed, this is a reasonable estimate, but its expectation is vb(s) rather
than vπ (s), and in this statistical sense it is biased. In contrast, the first-visit version
of the ordinary importance-sampling estimator (5.5) is always vπ (s) in expectation (it
is unbiased), but it can be extreme. Suppose the ratio were ten, indicating that the
trajectory observed is ten times as likely under the target policy as under the behavior
policy. In this case the ordinary importance-sampling estimate would be ten times the
observed return. That is, it would be quite far from the observed return even though the
episode’s trajectory is considered very representative of the target policy.
Formally, the difference between the first-visit methods of the two kinds of importance
sampling is expressed in their biases and variances. Ordinary importance sampling is
unbiased whereas weighted importance sampling is biased (though the bias converges
asymptotically to zero). On the other hand, the variance of ordinary importance sampling
is in general unbounded because the variance of the ratios can be unbounded, whereas in
the weighted estimator the largest weight on any single return is one. In fact, assuming
bounded returns, the variance of the weighted importance-sampling estimator converges
to zero even if the variance of the ratios themselves is infinite (Precup, Sutton, and
Dasgupta 2001). In practice, the weighted estimator usually has dramatically lower
variance and is strongly preferred. Nevertheless, we will not totally abandon ordinary
importance sampling as it is easier to extend to the approximate methods using function
approximation that we explore in the second part of this book.
The every-visit methods for ordinary and weighed importance sampling are both biased,
though, again, the bias falls asymptotically to zero as the number of samples increases.
In practice, every-visit methods are often preferred because they remove the need to keep
track of which states have been visited and because they are much easier to extend to
approximations. A complete every-visit MC algorithm for off-policy policy evaluation
using weighted importance sampling is given in the next section on page 110.
Exercise 5.5 Consider an MDP with a single nonterminal state and a single action
that transitions back to the nonterminal state with probability p and transitions to the
terminal state with probability 1γp. Let the reward be +1 on all transitions, and let
γ = 1. Suppose you observe one episode that lasts 10 steps, with a return of 10. What
are the first-visit and every-visit estimators of the value of the nonterminal state? ∗
Example 5.4: Off-policy Estimation of a Blackjack State Value We applied
both ordinary and weighted importance-sampling methods to estimate the value of a single
blackjack state (Example 5.1) from off-policy data. Recall that one of the advantages of
Monte Carlo methods is that they can be used to evaluate a single state without forming
estimates for any other states. In this example, we evaluated the state in which the dealer
is showing a deuce, the sum of the player’s cards is 13, and the player has a usable ace (that
is, the player holds an ace and a deuce, or equivalently three aces). The data was generated
by starting in this state then choosing to hit or stick at random with equal probability
(the behavior policy). The target policy was to stick only on a sum of 20 or 21, as in
Example 5.1. The value of this state under the target policy is approximately γ0.27726
(this was determined by separately generating one-hundred million episodes using the
target policy and averaging their returns). Both off-policy methods closely approximated
this value after 1000 off-policy episodes using the random policy. To make sure they did
this reliably, we performed 100 independent runs, each starting from estimates of zero
and learning for 10,000 episodes. Figure 5.3 shows the resultant learning curves—the
squared error of the estimates of each method as a function of number of episodes,
averaged over the 100 runs. The error approaches zero for both algorithms, but the
weighted importance-sampling method has much lower error at the beginning, as is typical
in practice.
Ordinary 
importance 
sampling
Weighted importance sampling
Episodes (log scale)
0 10 100 1000 10,000
Mean
square
error
(average over
100 runs)
0
5
Figure 5.3: Weighted importance sampling produces lower error estimates of the value of a
single blackjack state from off-policy episodes.
Example 5.5: Infinite Variance The estimates of ordinary importance sampling will
typically have infinite variance, and thus unsatisfactory convergence properties, whenever
the scaled returns have infinite variance—and this can easily happen in off-policy learning
when trajectories contain loops. A simple example is shown inset in Figure 5.4. There is
only one nonterminal state s and two actions, right and left.Theright action causes a
deterministic transition to termination, whereas the left action transitions, with probability
0.9, back to s or, with probability 0.1, on to termination. The rewards are +1 on the
latter transition and otherwise zero. Consider the target policy that always selects left.
All episodes under this policy consist of some number (possibly zero) of transitions back
to s followed by termination with a reward and return of +1. Thus the value of s under
the target policy is 1 (γ = 1). Suppose we are estimating this value from off-policy data
using the behavior policy that selects right and left with equal probability.
1
100,000 1,000,000 10,000,000 100,000,000
2
0.1
0.9
R=+1
s
π(left|s)=1
left right R=0
R=0
b(left|s)=1 2
vπ(s)
Monte-Carlo 
estimate of 
          with 
ordinary
importance 
sampling
(ten runs)
Episodes (log scale)
1 10 100 1000 10,000
0
Figure 5.4: Ordinary importance sampling produces surprisingly unstable estimates on the
one-state MDP shown inset (Example 5.5). The correct estimate here is 1 (γ =1),and,even
though this is the expected value of a sample return (after importance sampling), the variance
of the samples is infinite, and the estimates do not converge to this value. These results are for
off-policy first-visit MC.
The lower part of Figure 5.4 shows ten independent runs of the first-visit MC algorithm
using ordinary importance sampling. Even after millions of episodes, the estimates fail
to converge to the correct value of 1. In contrast, the weighted importance-sampling
algorithm would give an estimate of exactly 1 forever after the first episode that ended
with the left action. All returns not equal to 1 (that is, ending with the right action)
would be inconsistent with the target policy and thus would have a ⊂t:T (t)γ1 of zero and
contribute neither to the numerator nor denominator of (5.6). The weighted importance-
sampling algorithm produces a weighted average of only the returns consistent with the
target policy, and all of these would be exactly 1.
We can verify that the variance of the importance-sampling-scaled returns is infinite
in this example by a simple calculation. The variance of any random variable X is the
expected value of the deviation from its mean  ̄X, which can be written
Var[X] .= E hγ X γ  ̄X γ2i = E × X2 γ2X  ̄X +  ̄X2∗ = E × X2∗ γ  ̄X2.
Thus, if the mean is finite, as it is in our case, the variance is infinite if and only if the
expectation of the square of the random variable is infinite. Thus, we need only show
that the expected square of the importance-sampling-scaled return is infinite:
E
2
4
 T γ1Y
t=0
π(At|St)
b(At|St) G0
!23
5.
To compute this expectation, we break it down into cases based on episode length and
termination. First note that, for any episode ending with the right action, the importance
sampling ratio is zero, because the target policy would never take this action; these
episodes thus contribute nothing to the expectation (the quantity in parenthesis will be
zero) and can be ignored. We need only consider episodes that involve some number
(possibly zero) of left actions that transition back to the nonterminal state, followed by a
left action transitioning to termination. All of these episodes have a return of 1, so the
G0 factor can be ignored. To get the expected square we need only consider each length
of episode, multiplying the probability of the episode’s occurrence by the square of its
importance-sampling ratio, and add these up:
= 1 2 · 0.1 θ 1 0.5 ◆2 (the length 1 episode)
+ 1 2 · 0.9 · 1 2 · 0.1 θ 1 0.5 1 0.5 ◆2 (the length 2 episode)
+ 1 2 · 0.9 · 1 2 · 0.9 · 1 2 · 0.1 θ 1 0.5 1 0.5 1 0.5 ◆2 (the length 3 episode)
+ ···
=0.1
1X
k=0
0.9k · 2k · 2= 0.2
1X
k=0
1.8k = 1.
Exercise 5.6 What is the equation analogous to (5.6) for action values Q(s, a) instead of
state values V (s), again given returns generated using b? ∗
Exercise 5.7 In learning curves such as those shown in Figure 5.3 error generally decreases
with training, as indeed happened for the ordinary importance-sampling method. But for
the weighted importance-sampling method error first increased and then decreased. Why
do you think this happened? ∗
Exercise 5.8 The results with Example 5.5 and shown in Figure 5.4 used a first-visit MC
method. Suppose that instead an every-visit MC method was used on the same problem.
Would the variance of the estimator still be infinite? Why or why not? ∗
#### 5.6 Incremental Implementation

Monte Carlo prediction methods can be implemented incrementally, on an episode-by-
episode basis, using extensions of the techniques described in Chapter 2 (Section 2.4).
Whereas in Chapter 2 we averaged rewards, in Monte Carlo methods we average returns.
In all other respects exactly the same methods as used in Chapter 2 can be used for on-
policy Monte Carlo methods. For off-policy Monte Carlo methods, we need to separately
consider those that use ordinary importance sampling and those that use weighted
importance sampling.
In ordinary importance sampling, the returns are scaled by the importance sampling
ratio ⊂t:T (t)γ1 (5.3), then simply averaged, as in (5.5). For these methods we can again
use the incremental methods of Chapter 2, but using the scaled returns in place of
the rewards of that chapter. This leaves the case of off-policy methods using weighted
importance sampling. Here we have to form a weighted average of the returns, and a
slightly different incremental algorithm is required.
Suppose we have a sequence of returns G1,G2,...,Gnγ1, all starting in the same state
and each with a corresponding random weight Wi (e.g., Wi = ⊂ti :T (ti )γ1). We wish to
form the estimate
Vn
.=
Pnγ1
k=1 WkGk Pnγ1
k=1 Wk
,nγ2, (5.7)
and keep it up-to-date as we obtain a single additional return Gn. In addition to keeping
track of Vn, we must maintain for each state the cumulative sum Cn of the weights given
to the first n returns. The update rule for Vn is
Vn+1
.= Vn + Wn Cn h Gn γVn i ,nγ1, (5.8)
and
Cn+1
.= Cn + Wn+1,
where C0
.= 0 (and V1 is arbitrary and thus need not be specified). The box on the
next page contains a complete episode-by-episode incremental algorithm for Monte Carlo
policy evaluation. The algorithm is nominally for the off-policy case, using weighted
importance sampling, but applies as well to the on-policy case just by choosing the
target and behavior policies as the same (in which case (π = b), W is always 1). The
approximation Q converges to qπ (for all encountered state–action pairs) while actions
are selected according to a potentially different policy, b.
Exercise 5.9 Modify the algorithm for first-visit MC policy evaluation (Section 5.1) to
use the incremental implementation for sample averages described in Section 2.4. ∗
Exercise 5.10 Derive the weighted-average update rule (5.8) from (5.7). Follow the
pattern of the derivation of the unweighted rule (2.3). ∗
Off-policy MC prediction (policy evaluation) for estimating Q πqπ
Input: an arbitrary target policy π
Initialize, for all s 2S, a 2A(s):
Q(s, a) 2R (arbitrarily)
C(s, a)  0
Loop forever (for each episode):
b  any policy with coverage of π
Generate an episode following b: S0,A0,R1,...,ST γ1,AT γ1,RT
G  0
W  1
Loop for each step of episode, t = T γ1,Tγ2,...,0, while W 6= 0:
G  γG + Rt+1
C(St,At)  C(St,At)+W
Q(St,At)  Q(St,At)+ W C(St ,At ) [G γQ(St,At)]
W  W π(At |St ) b(At |St )
#### 5.7 Off-policy Monte Carlo Control

We are now ready to present an example of the second class of learning control methods
we consider in this book: off-policy methods. Recall that the distinguishing feature of
on-policy methods is that they estimate the value of a policy while using it for control.
In off-policy methods these two functions are separated. The policy used to generate
behavior, called the behavior policy, may in fact be unrelated to the policy that is
evaluated and improved, called the target policy. An advantage of this separation is
that the target policy may be deterministic (e.g., greedy), while the behavior policy can
continue to sample all possible actions.
Off-policy Monte Carlo control methods use one of the techniques presented in the
preceding two sections. They follow the behavior policy while learning about and
improving the target policy. These techniques require that the behavior policy has a
nonzero probability of selecting all actions that might be selected by the target policy
(coverage). To explore all possibilities, we require that the behavior policy be soft (i.e.,
that it select all actions in all states with nonzero probability).
The box on the next page shows an off-policy Monte Carlo control method, based on
GPI and weighted importance sampling, for estimating π∗ and q∗. The target policy
π ππ∗ is the greedy policy with respect to Q, which is an estimate of qπ . The behavior
policy b can be anything, but in order to assure convergence of π to the optimal policy, an
infinite number of returns must be obtained for each pair of state and action. This can be
assured by choosing b to be "-soft. The policy π converges to optimal at all encountered
states even though actions are selected according to a different soft policy b,whichmay
change between or even within episodes.
Off-policy MC control, for estimating π ππ∗
Initialize, for all s 2S, a 2A(s):
Q(s, a) 2R (arbitrarily)
C(s, a)  0
π(s)  arg maxa Q(s, a) (with ties broken consistently)
Loop forever (for each episode):
b  any soft policy
Generate an episode using b: S0,A0,R1,...,ST γ1,AT γ1,RT
G  0
W  1
Loop for each step of episode, t = T γ1,Tγ2,...,0:
G  γG + Rt+1
C(St,At)  C(St,At)+W
Q(St,At)  Q(St,At)+ W C(St ,At ) [G γQ(St,At)]
π(St)  arg maxa Q(St,a) (with ties broken consistently)
If At 6= π(St) then exit inner Loop (proceed to next episode)
W  W 1 b(At |St )
A potential problem is that this method learns only from the tails of episodes, when
all of the remaining actions in the episode are greedy. If nongreedy actions are common,
then learning will be slow, particularly for states appearing in the early portions of
long episodes. Potentially, this could greatly slow learning. There has been insuγcient
experience with off-policy Monte Carlo methods to assess how serious this problem is. If
it is serious, the most important way to address it is probably by incorporating temporal-
difference learning, the algorithmic idea developed in the next chapter. Alternatively, if γ
is less than 1, then the idea developed in the next section may also help significantly.
Exercise 5.11 In the boxed algorithm for off-policy MC control, you may have been
expecting the W update to have involved the importance-sampling ratio π(At |St ) b(At |St ) ,but
instead it involves 1 b(At |St ) . Why is this nevertheless correct? ∗
Exercise 5.12: Racetrack (programming) Consider driving a race car around a turn
like those shown in Figure 5.5. You want to go as fast as possible, but not so fast as
to run off the track. In our simplified racetrack, the car is at one of a discrete set of
grid positions, the cells in the diagram. The velocity is also discrete, a number of grid
cells moved horizontally and vertically per time step. The actions are increments to the
velocity components. Each may be changed by +1, γ1, or 0 in each step, for a total of
nine (3 ×3) actions. Both velocity components are restricted to be nonnegative and less
than 5, and they cannot both be zero except at the starting line. Each episode begins
in one of the randomly selected start states with both velocity components zero and
ends when the car crosses the finish line. The rewards are γ1 for each step until the car
crosses the finish line. If the car hits the track boundary, it is moved back to a random
position on the starting line, both velocity components are reduced to zero, and the
Starting line
Finish
line
Starting line
Finish
line
Figure 5.5: A couple of right turns for the racetrack task.
episode continues. Before updating the car’s location at each time step, check to see if
the projected path of the car intersects the track boundary. If it intersects the finish line,
the episode ends; if it intersects anywhere else, the car is considered to have hit the track
boundary and is sent back to the starting line. To make the task more challenging, with
probability 0.1 at each time step the velocity increments are both zero, independently of
the intended increments. Apply a Monte Carlo control method to this task to compute
the optimal policy from each starting state. Exhibit several trajectories following the
optimal policy (but turn the noise off for these trajectories). ∗
#### 5.8 *Discounting-aware Importance Sampling

The off-policy methods that we have considered so far are based on forming importance-
sampling weights for returns considered as unitary wholes, without taking into account
the returns’ internal structures as sums of discounted rewards. We now briefly consider
cutting-edge research ideas for using this structure to significantly reduce the variance of
off-policy estimators.
For example, consider the case where episodes are long and γ is significantly less than
1. For concreteness, say that episodes last 100 steps and that γ = 0. The return from
time 0 will then be just G0 = R1, but its importance sampling ratio will be a product of
100 factors, π(A0 |S0 ) b(A0 |S0 ) π(A1 |S1 ) b(A1 |S1 ) ··· π(A99|S99 ) b(A99|S99) . In ordinary importance sampling, the return
will be scaled by the entire product, but it is really only necessary to scale by the first
factor, by π(A0 |S0 ) b(A0 |S0 ) . The other 99 factors π(A1 |S1 ) b(A1 |S1 ) ··· π(A99 |S99) b(A99|S99 ) are irrelevant because
after the first reward the return has already been determined. These later factors are
all independent of the return and of expected value 1; they do not change the expected
update, but they add enormously to its variance. In some cases they could even make the
variance infinite. Let us now consider an idea for avoiding this large extraneous variance.
The essence of the idea is to think of discounting as determining a probability of
termination or, equivalently, a degree of partial termination. For any γ 2[0, 1), we can
think of the return G0 as partly terminating in one step, to the degree 1 γγ,producing
a return of just the first reward, R1, and as partly terminating after two steps, to the
degree (1 γγ)γ, producing a return of R1 + R2, and so on. The latter degree corresponds
to terminating on the second step, 1 γγ, and not having already terminated on the
first step, γ. The degree of termination on the third step is thus (1 γγ)γ2,withtheγ2
reflecting that termination did not occur on either of the first two steps. The partial
returns here are called flat partial returns:
 ̄Gt:h .= Rt+1 + Rt+2 + ···+ Rh, 0 [t<h[T,
where “flat” denotes the absence of discounting, and “partial” denotes that these returns
do not extend all the way to termination but instead stop at h, called the horizon (and T
is the time of termination of the episode). The conventional full return Gt can be viewed
as a sum of flat partial returns as suggested above as follows:
Gt
.= Rt+1 + γRt+2 + γ2Rt+3 + ···+ γT γtγ1RT
=(1γγ)Rt+1
+(1γγ)γ (Rt+1 + Rt+2)
+(1γγ)γ2 (Rt+1 + Rt+2 + Rt+3)
...
+(1γγ)γT γtγ2 (Rt+1 + Rt+2 + ···+ RT γ1)
+ γT γtγ1 (Rt+1 + Rt+2 + ···+ RT )
=(1γγ)
T γ1X
h=t+1
γhγtγ1  ̄Gt:h + γT γtγ1  ̄Gt:T .
Now we need to scale the flat partial returns by an importance sampling ratio that
is similarly truncated. As  ̄Gt:h only involves rewards up to a horizon h, we only need
the ratio of the probabilities up to h γ1. We define an ordinary importance-sampling
estimator, analogous to (5.5), as
V (s) .=
P
t2T(s)
(
(1 γγ) PT (t)γ1 h=t+1 γhγtγ1⊂t:hγ1  ̄Gt:h + γT (t)γtγ1⊂t:T (t)γ1  ̄Gt:T (t) )
|T(s)| , (5.9)
and a weighted importance-sampling estimator, analogous to (5.6), as
V (s) .=
P
t2T(s)
(
(1 γγ) PT (t)γ1 h=t+1 γhγtγ1⊂t:hγ1  ̄Gt:h + γT (t)γtγ1⊂t:T (t)γ1  ̄Gt:T (t) )
P
t2T(s)
(
(1 γγ) PT (t)γ1 h=t+1 γhγtγ1⊂t:hγ1 + γT (t)γtγ1⊂t:T (t)γ1 ) . (5.10)
We call these two estimators discounting-aware importance sampling estimators. They
take into account the discount rate but have no effect (are the same as the off-policy
estimators from Section 5.5) if γ = 1.
#### 5.9 *Per-decision Importance Sampling

There is one more way in which the structure of the return as a sum of rewards can be
taken into account in off-policy importance sampling, a way that may be able to reduce
variance even in the absence of discounting (that is, even if γ = 1). In the off-policy
estimators (5.5) and (5.6), each term of the sum in the numerator is itself a sum:
⊂t:T γ1Gt = ⊂t:T γ1
γ
Rt+1 + γRt+2 + ···+ γT γtγ1RT γ
= ⊂t:T γ1Rt+1 + γ⊂t:T γ1Rt+2 + ···+ γT γtγ1⊂t:T γ1RT . (5.11)
The off-policy estimators rely on the expected values of these terms, which can be written
in a simpler way. Note that each sub-term of (5.11) is a product of a random reward and
a random importance-sampling ratio. For example, the first sub-term can be written,
using (5.3), as
⊂t:T γ1Rt+1 = π(At|St) b(At|St) π(At+1|St+1) b(At+1|St+1) π(At+2|St+2) b(At+2|St+2) ··· π(AT γ1|ST γ1) b(AT γ1|ST γ1) Rt+1. (5.12)
Of all these factors, one might suspect that only the first and the last (the reward)
are related; all the others are for events that occurred after the reward. Moreover, the
expected value of all these other factors is one:
E
[π(Ak|Sk)
b(Ak|Sk)
γ
.= X
a
b(a|Sk) π(a|Sk) b(a|Sk) = X a π(a|Sk)=1. (5.13)
With a few more steps, one can show that, as suspected, all of these other factors have
no effect in expectation, in other words, that
E[⊂t:T γ1Rt+1]=E[⊂t:tRt+1] . (5.14)
If we repeat this process for the kth sub-term of (5.11), we get
E[⊂t:T γ1Rt+k]=E[⊂t:t+kγ1Rt+k] .
It follows then that the expectation of our original term (5.11) can be written
E[⊂t:T γ1Gt]=E
h
 ̃Gt
i
,
where
 ̃Gt = ⊂t:tRt+1 + γ⊂t:t+1Rt+2 + γ2⊂t:t+2Rt+3 + ···+ γT γtγ1⊂t:T γ1RT .
We call this idea per-decision importance sampling.
It follows immediately that there is an alternate importance-sampling estimator, with
the same unbiased expectation (in the first-visit case) as the ordinary-importance-sampling
estimator (5.5), using  ̃Gt:
V (s) .=
P
t2T(s)  ̃Gt
|T(s)| , (5.15)
which we might expect to sometimes be of lower variance.
Is there a per-decision version of weighted importance sampling? This is less clear. So
far, all the estimators that have been proposed for this that we know of are not consistent
(that is, they do not converge to the true value with infinite data).
∗Exercise 5.13 Show the steps to derive (5.14) from (5.12). ∗
∗Exercise 5.14 Modify the algorithm for off-policy Monte Carlo control (page 111) to use
the idea of the truncated weighted-average estimator (5.10). Note that you will first need
to convert this equation to action values. ∗
#### 5.10 Summary

The Monte Carlo methods presented in this chapter learn value functions and optimal
policies from experience in the form of sample episodes. This gives them at least three
kinds of advantages over DP methods. First, they can be used to learn optimal behavior
directly from interaction with the environment, with no model of the environment’s
dynamics. Second, they can be used with simulation or sample models. For surprisingly
many applications it is easy to simulate sample episodes even though it is diγcult to
construct the kind of explicit model of transition probabilities required by DP methods.
Third, it is easy and eγcient to focus Monte Carlo methods on a small subset of the states.
A region of special interest can be accurately evaluated without going to the expense of
accurately evaluating the rest of the state set (we explore this further in Chapter 8).
A fourth advantage of Monte Carlo methods, which we discuss later in the book, is
that they may be less harmed by violations of the Markov property. This is because they
do not update their value estimates on the basis of the value estimates of successor states.
In other words, it is because they do not bootstrap.
In designing Monte Carlo control methods we have followed the overall schema of
generalized policy iteration (GPI) introduced in Chapter 4. GPI involves interacting
processes of policy evaluation and policy improvement. Monte Carlo methods provide an
alternative policy evaluation process. Rather than use a model to compute the value of
each state, they simply average many returns that start in the state. Because a state’s
value is the expected return, this average can become a good approximation to the
value. In control methods we are particularly interested in approximating action-value
functions, because these can be used to improve the policy without requiring a model of
the environment’s transition dynamics. Monte Carlo methods intermix policy evaluation
and policy improvement steps on an episode-by-episode basis, and can be incrementally
implemented on an episode-by-episode basis.
Maintaining suγcient exploration is an issue in Monte Carlo control methods. It is
not enough just to select the actions currently estimated to be best, because then no
returns will be obtained for alternative actions, and it may never be learned that they
are actually better. One approach is to ignore this problem by assuming that episodes
begin with state–action pairs randomly selected to cover all possibilities. Such exploring
starts can sometimes be arranged in applications with simulated episodes, but are unlikely
in learning from real experience. In on-policy methods, the agent commits to always
exploring and tries to find the best policy that still explores. In off-policy methods, the
agent also explores, but learns a deterministic optimal policy that may be unrelated to
the policy followed.
Off-policy prediction refers to learning the value function of a target policy from data
generated by a different behavior policy. Such learning methods are based on some form
of importance sampling, that is, on weighting returns by the ratio of the probabilities of
taking the observed actions under the two policies, thereby transforming their expectations
from the behavior policy to the target policy. Ordinary importance sampling uses a
simple average of the weighted returns, whereas weighted importance sampling uses a
weighted average. Ordinary importance sampling produces unbiased estimates, but has
larger, possibly infinite, variance, whereas weighted importance sampling always has
finite variance and is preferred in practice. Despite their conceptual simplicity, off-policy
Monte Carlo methods for both prediction and control remain unsettled and are a subject
of ongoing research.
The Monte Carlo methods treated in this chapter differ from the DP methods treated
in the previous chapter in two major ways. First, they operate on sample experience,
and thus can be used for direct learning without a model. Second, they do not bootstrap.
That is, they do not update their value estimates on the basis of other value estimates.
These two differences are not tightly linked, and can be separated. In the next chapter
we consider methods that learn from experience, like Monte Carlo methods, but also
bootstrap, like DP methods.
Bibliographical and Historical Remarks
The term “Monte Carlo” dates from the 1940s, when physicists at Los Alamos devised
games of chance that they could study to help understand complex physical phenomena
relating to the atom bomb. Coverage of Monte Carlo methods in this sense can be found
in several textbooks (e.g., Kalos and Whitlock, 1986; Rubinstein, 1981).
5.1–2 Singh and Sutton (1996) distinguished between every-visit and first-visit MC
methods and proved results relating these methods to reinforcement learning
algorithms. The blackjack example is based on an example used by Widrow,
Gupta, and Maitra (1973). The soap bubble example is a classical Dirichlet
problem whose Monte Carlo solution was first proposed by Kakutani (1945; see
Hersh and Griego, 1969; Doyle and Snell, 1984).
Barto and Duff (1994) discussed policy evaluation in the context of classical
Monte Carlo algorithms for solving systems of linear equations. They used the
analysis of Curtiss (1954) to point out the computational advantages of Monte
Carlo policy evaluation for large problems.
5.3–4 Monte Carlo ES was introduced in the 1998 edition of this book. That may have
been the first explicit connection between Monte Carlo estimation and control
methods based on policy iteration. An early use of Monte Carlo methods to
estimate action values in a reinforcement learning context was by Michie and
Chambers (1968). In pole balancing (page 56), they used averages of episode
durations to assess the worth (expected balancing “life”) of each possible action
in each state, and then used these assessments to control action selections. Their
method is similar in spirit to Monte Carlo ES with every-visit MC estimates.
Narendra and Wheeler (1986) studied a Monte Carlo method for ergodic finite
Markov chains that used the return accumulated between successive visits to the
same state as a reward for adjusting a learning automaton’s action probabilities.
5.5 Eγcient off-policy learning has become recognized as an important challenge
that arises in several fields. For example, it is closely related to the idea of
“interventions” and “counterfactuals” in probabilistic graphical (Bayesian) models
(e.g., Pearl, 1995; Balke and Pearl, 1994). Off-policy methods using importance
sampling have a long history and yet still are not well understood. Weighted
importance sampling, which is also sometimes called normalized importance
sampling (e.g., Koller and Friedman, 2009), is discussed by Rubinstein (1981),
Hesterberg (1988), Shelton (2001), and Liu (2001) among others.
The target policy in off-policy learning is sometimes referred to in the literature
as the “estimation” policy, as it was in the first edition of this book.
5.7 The racetrack exercise is adapted from Barto, Bradtke, and Singh (1995), and
from Gardner (1973).
5.8 Our treatment of the idea of discounting-aware importance sampling is based on
the analysis of Sutton, Mahmood, Precup, and van Hasselt (2014). It has been
worked out most fully to date by Mahmood (2017; Mahmood, van Hasselt, and
Sutton, 2014).
5.9 Per-decision importance sampling was introduced by Precup, Sutton, and Singh
(2000). They also combined off-policy learning with temporal-difference learning,
eligibility traces, and approximation methods, introducing subtle issues that we
consider in later chapters.
Exercise 5.15 Make new equations analogous to the importance-sampling Monte Carlo
estimates (5.5) and (5.6), but for action value estimates Q(s, a). You will need new
notation T(s, a) for the time steps on which the state–action pair s, a is visited on the
episode. Do these estimates involve more or less importance-sampling correction?

<!-- course-full-migration:rl-book:ch6 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 6 Temporal-Difference Learning

If one had to identify one idea as central and novel to reinforcement learning, it would
undoubtedly be temporal-difference (TD) learning. TD learning is a combination of
Monte Carlo ideas and dynamic programming (DP) ideas. Like Monte Carlo methods,
TD methods can learn directly from raw experience without a model of the environment’s
dynamics. Like DP, TD methods update estimates based in part on other learned
estimates, without waiting for a final outcome (they bootstrap). The relationship between
TD, DP, and Monte Carlo methods is a recurring theme in the theory of reinforcement
learning; this chapter is the beginning of our exploration of it. Before we are done, we
will see that these ideas and methods blend into each other and can be combined in many
ways. In particular, in Chapter 7 we introduce n-step algorithms, which provide a bridge
from TD to Monte Carlo methods, and in Chapter 12 we introduce the TD(γ) algorithm,
which seamlessly unifies them.
As usual, we start by focusing on the policy evaluation or prediction problem, the
problem of estimating the value function vπ for a given policy π. For the control problem
(finding an optimal policy), DP, TD, and Monte Carlo methods all use some variation of
generalized policy iteration (GPI). The differences in the methods are primarily differences
in their approaches to the prediction problem.
#### 6.1 TD Prediction

Both TD and Monte Carlo methods use experience to solve the prediction problem. Given
some experience following a policy π, both methods update their estimate V of vπ for
the nonterminal states St occurring in that experience. Roughly speaking, Monte Carlo
methods wait until the return following the visit is known, then use that return as a
target for V (St). A simple every-visit Monte Carlo method suitable for nonstationary
environments is
V (St)  V (St)+ff
h
Gt γV (St)
i
, (6.1)
where Gt is the actual return following time t, and ff is a constant step-size parameter (c.f.,
Equation 2.4). Let us call this method constant-ff MC. Whereas Monte Carlo methods
must wait until the end of the episode to determine the increment to V (St) (only then is
Gt known), TD methods need to wait only until the next time step. At time t +1 they
immediately form a target and make a useful update using the observed reward Rt+1 and
the estimate V (St+1). The simplest TD method makes the update
V (St)  V (St)+ff
h
Rt+1 + γV (St+1) γV (St)
i
(6.2)
immediately on transition to St+1 and receiving Rt+1. In effect, the target for the Monte
Carlo update is Gt, whereas the target for the TD update is Rt+1 + γV (St+1). This TD
method is called TD(0), or one-step TD, because it is a special case of the TD(γ) and
n-step TD methods developed in Chapter 12 and Chapter 7. The box below specifies
TD(0) completely in procedural form.
Tabular TD(0) for estimating vπ
Input: the policy π to be evaluated
Algorithm parameter: step size ff 2(0, 1]
Initialize V (s), for all s 2S+, arbitrarily except that V (terminal )=0
Loop for each episode:
Initialize S
Loop for each step of episode:
A  action given by π for S
Take action A, observe R, S0
V (S)  V (S)+ff
×
R + γV (S0) γV (S) ∗
S  S0
until S is terminal
Because TD(0) bases its update in part on an existing estimate, we say that it is a
bootstrapping method, like DP. We know from Chapter 3 that
vπ (s) .= Eπ[Gt | St = s] (6.3)
= Eπ[Rt+1 + γGt+1 | St = s] (from (3.9))
= Eπ[Rt+1 + γvπ (St+1) | St = s] . (6.4)
Roughly speaking, Monte Carlo methods use an estimate of (6.3) as a target, whereas
DP methods use an estimate of (6.4) as a target. The Monte Carlo target is an estimate
because the expected value in (6.3) is not known; a sample return is used in place of the
real expected return. The DP target is an estimate not because of the expected values,
which are assumed to be completely provided by a model of the environment, but because
vπ (St+1) is not known and the current estimate, V (St+1), is used instead. The TD target
is an estimate for both reasons: it samples the expected values in (6.4) and it uses the
current estimate V instead of the true vπ . Thus, TD methods combine the sampling of
Monte Carlo with the bootstrapping of DP. As we shall see, with care and imagination
this can take us a long way toward obtaining the advantages of both Monte Carlo and
DP methods.
TD(0)
Shown to the right is the backup diagram for tabular TD(0). The value
estimate for the state node at the top of the backup diagram is updated on
the basis of the one sample transition from it to the immediately following
state. We refer to TD and Monte Carlo updates as sample updates because
they involve looking ahead to a sample successor state (or state–action pair),
using the value of the successor and the reward along the way to compute a
backed-up value, and then updating the value of the original state (or state–
action pair) accordingly. Sample updates differ from the expected updates
of DP methods in that they are based on a single sample successor rather than on a
complete distribution of all possible successors.
Finally, note that the quantity in brackets in the TD(0) update is a sort of error,
measuring the difference between the estimated value of St and the better estimate
Rt+1 + γV (St+1). This quantity, called the TD error, arises in various forms throughout
reinforcement learning:
γt
.= Rt+1 + γV (St+1) γV (St). (6.5)
Notice that the TD error at each time is the error in the estimate made at that time.
Because the TD error depends on the next state and next reward, it is not actually
available until one time step later. That is, γt is the error in V (St), available at time
t + 1. Also note that if the array V does not change during the episode (as it does not in
Monte Carlo methods), then the Monte Carlo error can be written as a sum of TD errors:
Gt γV (St)=Rt+1 + γGt+1 γV (St)+γV (St+1) γγV (St+1) (from (3.9))
= γt + γ
γ
Gt+1 γV (St+1)
γ
= γt + γγt+1 + γ2γ Gt+2 γV (St+2) γ
= γt + γγt+1 + γ2γt+2 + ···+ γT γtγ1γT γ1 + γT γtγ GT γV (ST ) γ
= γt + γγt+1 + γ2γt+2 + ···+ γT γtγ1γT γ1 + γT γtγ 0 γ0 γ
=
T γ1X
k=t
γkγtγk. (6.6)
This identity is not exact if V is updated during the episode (as it is in TD(0)), but if the
step size is small then it may still hold approximately. Generalizations of this identity
play an important role in the theory and algorithms of temporal-difference learning.
Exercise 6.1 If V changes during the episode, then (6.6) only holds approximately; what
would the difference be between the two sides? Let Vt denote the array of state values
used at time t in the TD error (6.5) and in the TD update (6.2). Redo the derivation
above to determine the additional amount that must be added to the sum of TD errors
in order to equal the Monte Carlo error. ∗
Example 6.1: Driving Home Each day as you drive home from work, you try to
predict how long it will take to get home. When you leave your oγce, you note the time,
the day of week, the weather, and anything else that might be relevant. Say on this
Friday you are leaving at exactly 6 o’clock, and you estimate that it will take 30 minutes
to get home. As you reach your car it is 6:05, and you notice it is starting to rain. Traγc
is often slower in the rain, so you reestimate that it will take 35 minutes from then, or a
total of 40 minutes. Fifteen minutes later you have completed the highway portion of
your journey in good time. As you exit onto a secondary road you cut your estimate of
total travel time to 35 minutes. Unfortunately, at this point you get stuck behind a slow
truck, and the road is too narrow to pass. You end up having to follow the truck until
you turn onto the side street where you live at 6:40. Three minutes later you are home.
The sequence of states, times, and predictions is thus as follows:
Elapsed Time Predicted Predicted
State (minutes) Time to Go Total Time
leaving oγce, friday at 6 0 30 30
reach car, raining 5 35 40
exiting highway 20 15 35
2ndary road, behind truck 30 10 40
entering home street 40 3 43
arrive home 43 0 43
The rewards in this example are the elapsed times on each leg of the journey.1 We are
not discounting (γ = 1), and thus the return for each state is the actual time to go from
that state. The value of each state is the expected time to go. The second column of
numbers gives the current estimated value for each state encountered.
A simple way to view the operation of Monte Carlo methods is to plot the predicted
total time (the last column) over the sequence, as in Figure 6.1 (left). The red arrows
show the changes in predictions recommended by the constant-ff MC method (6.1), for
ff = 1. These are exactly the errors between the estimated value (predicted time to go)
in each state and the actual return (actual time to go). For example, when you exited
the highway you thought it would take only 15 minutes more to get home, but in fact it
took 23 minutes. Equation 6.1 applies at this point and determines an increment in the
estimate of time to go after exiting the highway. The error, Gt γV (St), at this time is
eight minutes. Suppose the step-size parameter, ff,is1/2. Then the predicted time to go
after exiting the highway would be revised upward by four minutes as a result of this
experience. This is probably too large a change in this case; the truck was probably just
an unlucky break. In any event, the change can only be made off-line, that is, after you
have reached home. Only at this point do you know any of the actual returns.
Is it necessary to wait until the final outcome is known before learning can begin?
Suppose on another day you again estimate when leaving your oγce that it will take 30
minutes to drive home, but then you become stuck in a massive traγc jam. Twenty-five
minutes after leaving the oγce you are still bumper-to-bumper on the highway. You now
1If this were a control problem with the objective of minimizing travel time, then we would of course
make the rewards the negative of the elapsed time. But because we are concerned here only with
prediction (policy evaluation), we can keep things simple by using positive numbers.
road
30
35
40
45
Predicted
total
travel
time
leaving
office
exiting
highway
2ndary home arrive
Situation
actual outcome
reach
car street home
actual
outcome
Situation
30
35
40
45
Predicted
total
travel
time
road
leaving
office
exiting
highway
2ndary home arrivereach
car street home
Figure 6.1: Changes recommended in the driving home example by Monte Carlo methods (left)
and TD methods (right).
estimate that it will take another 25 minutes to get home, for a total of 50 minutes. As
you wait in traγc, you already know that your initial estimate of 30 minutes was too
optimistic. Must you wait until you get home before increasing your estimate for the
initial state? According to the Monte Carlo approach you must, because you don’t yet
know the true return.
According to a TD approach, on the other hand, you would learn immediately, shifting
your initial estimate from 30 minutes toward 50. In fact, each estimate would be shifted
toward the estimate that immediately follows it. Returning to our first day of driving,
Figure 6.1 (right) shows the changes in the predictions recommended by the TD rule
(6.2) (these are the changes made by the rule if ff = 1). Each error is proportional to the
change over time of the prediction, that is, to the temporal differences in predictions.
Besides giving you something to do while waiting in traγc, there are several computa-
tional reasons why it is advantageous to learn based on your current predictions rather
than waiting until termination when you know the actual return. We briefly discuss some
of these in the next section.
Exercise 6.2 This is an exercise to help develop your intuition about why TD methods
are often more eγcient than Monte Carlo methods. Consider the driving home example
and how it is addressed by TD and Monte Carlo methods. Can you imagine a scenario
in which a TD update would be better on average than a Monte Carlo update? Give
an example scenario—a description of past experience and a current state—in which
you would expect the TD update to be better. Here’s a hint: Suppose you have lots
of experience driving home from work. Then you move to a new building and a new
parking lot (but you still enter the highway at the same place). Now you are starting
to learn predictions for the new building. Can you see why TD updates are likely to be
much better, at least initially, in this case? Might the same sort of thing happen in the
original scenario? ∗
#### 6.2 Advantages of TD Prediction Methods

TD methods update their estimates based in part on other estimates. They learn a
guess from a guess—they bootstrap. Is this a good thing to do? What advantages do
TD methods have over Monte Carlo and DP methods? Developing and answering such
questions will take the rest of this book and more. In this section we briefly anticipate
some of the answers.
Obviously, TD methods have an advantage over DP methods in that they do not
require a model of the environment, of its reward and next-state probability distributions.
The next most obvious advantage of TD methods over Monte Carlo methods is that
they are naturally implemented in an online, fully incremental fashion. With Monte
Carlo methods one must wait until the end of an episode, because only then is the return
known, whereas with TD methods one need wait only one time step. Surprisingly often
this turns out to be a critical consideration. Some applications have very long episodes, so
that delaying all learning until the end of the episode is too slow. Other applications are
continuing tasks and have no episodes at all. Finally, as we noted in the previous chapter,
some Monte Carlo methods must ignore or discount episodes on which experimental
actions are taken, which can greatly slow learning. TD methods are much less susceptible
to these problems because they learn from each transition regardless of what subsequent
actions are taken.
But are TD methods sound? Certainly it is convenient to learn one guess from the
next, without waiting for an actual outcome, but can we still guarantee convergence
to the correct answer? Happily, the answer is yes. For any fixed policy π, TD(0) has
been proved to converge to vπ , in the mean for a constant step-size parameter if it is
suγciently small, and with probability 1 if the step-size parameter decreases according to
the usual stochastic approximation conditions (2.7). Most convergence proofs apply only
to the table-based case of the algorithm presented above (6.2), but some also apply to
the case of general linear function approximation. These results are discussed in a more
general setting in Section 9.4.
If both TD and Monte Carlo methods converge asymptotically to the correct predictions,
then a natural next question is “Which gets there first?” In other words, which method
learns faster? Which makes the more eγcient use of limited data? At the current time
this is an open question in the sense that no one has been able to prove mathematically
that one method converges faster than the other. In fact, it is not even clear what is the
most appropriate formal way to phrase this question! In practice, however, TD methods
have usually been found to converge faster than constant-ff MC methods on stochastic
tasks, as illustrated in Example 6.2.
Example 6.2 Random Walk
In this example we empirically compare the prediction abilities of TD(0) and
constant-ff MC when applied to the following Markov reward process:
ABCDE100000
start
A Markov reward process, or MRP, is a Markov decision process without actions.
We will often use MRPs when focusing on the prediction problem, in which there is
no need to distinguish the dynamics due to the environment from those due to the
agent. In this MRP, all episodes start in the center state, C,thenproceedeitherleft
or right by one state on each step, with equal probability. Episodes terminate either
on the extreme left or the extreme right. When an episode terminates on the right,
a reward of +1 occurs; all other rewards are zero. For example, a typical episode
might consist of the following state-and-reward sequence: C, 0, B, 0, C, 0, D, 0, E, 1.
Because this task is undiscounted, the true value of each state is the probability of
terminating on the right if starting from that state. Thus, the true value of the
center state is vπ (C)=0.5. The true values of all the states, A through E, are
1
6 , 2 6 , 3 6 , 4 6 , and 5 6 .
0.8
0
0.2
0.4
0.6
A B C D E
0
10
1
100
State
Estimated
value
True 
values
Estimated
value
0
0.05
0.1
0.15
0.2
0.25
0 25 50 75 100
Walks / Episodes
TD
MC
RMS error,
averaged
over states
Empirical RMS error, 
averaged over states
The left graph above shows the values learned after various numbers of episodes on
a single run of TD(0). The estimates after 100 episodes are about as close as they
ever come to the true values—with a constant step-size parameter (ff =0.1inthis
example), the values fluctuate indefinitely in response to the outcomes of the most
recent episodes. The right graph shows learning curves for the two methods for
various values of ff. The performance measure shown is the root mean square (RMS)
error between the value function learned and the true value function, averaged over
the five states, then averaged over 100 runs. In all cases the approximate value
function was initialized to the intermediate value V (s)=0.5, for all s.TheTD
method was consistently better than the MC method on this task.
Exercise 6.3 From the results shown in the left graph of the random walk example it
appears that the first episode results in a change in only V (A). What does this tell you
about what happened on the first episode? Why was only the estimate for this one state
changed? By exactly how much was it changed? ∗
Exercise 6.4 The specific results shown in the right graph of the random walk example
are dependent on the value of the step-size parameter, ff. Do you think the conclusions
about which algorithm is better would be affected if a wider range of ff values were used?
Is there a different, fixed value of ff at which either algorithm would have performed
significantly better than shown? Why or why not? ∗
∗Exercise 6.5 In the right graph of the random walk example, the RMS error of the
TD method seems to go down and then up again, particularly at high ff’s. What could
have caused this? Do you think this always occurs, or might it be a function of how the
approximate value function was initialized? ∗
Exercise 6.6 In Example 6.2 we stated that the true values for the random walk example
are 1 6 , 2 6 , 3 6 , 4 6 , and 5 6 , for states A through E. Describe at least two different ways that
these could have been computed. Which would you guess we actually used? Why? ∗
#### 6.3 Optimality of TD(0)

Suppose there is available only a finite amount of experience, say 10 episodes or 100
time steps. In this case, a common approach with incremental learning methods is to
present the experience repeatedly until the method converges upon an answer. Given an
approximate value function, V , the increments specified by (6.1) or (6.2) are computed
for every time step t at which a nonterminal state is visited, but the value function is
changed only once, by the sum of all the increments. Then all the available experience is
processed again with the new value function to produce a new overall increment, and so
on, until the value function converges. We call this batch updating because updates are
made only after processing each complete batch of training data.
Under batch updating, TD(0) converges deterministically to a single answer independent
of the step-size parameter, ff, as long as ff is chosen to be suγciently small. The constant-
ff MC method also converges deterministically under the same conditions, but to a
different answer. Understanding these two answers will help us understand the difference
between the two methods. Under normal updating the methods do not move all the way
to their respective batch answers, but in some sense they take steps in these directions.
Before trying to understand the two answers in general, for all possible tasks, we first
look at a few examples.
Example 6.3: Random walk under batch updating Batch-updating versions of
TD(0) and constant-ff MC were applied as follows to the random walk prediction example
(Example 6.2). After each new episode, all episodes seen so far were treated as a batch.
They were repeatedly presented to the algorithm, either TD(0) or constant-ff MC, with
ff suγciently small that the value function converged. The resulting value function was
then compared with vπ , and the average root mean square error across the five states
(and across 100 independent repetitions of the whole experiment) was plotted to obtain
the learning curves shown in Figure 6.2. Note that the batch TD method was consistently
better than the batch Monte Carlo method.
.0
.05
.1
.15
.2
.25
0 25 50 75 100
TD
MC
BATCH TRAINING
Walks / Episodes
RMS error,
averaged
over states
Figure 6.2: Performance of TD(0) and constant-ff
MC under batch training on the random walk task.
Under batch training, constant-ff
MC converges to values, V (s), that
are sample averages of the actual re-
turns experienced after visiting each
state s. These are optimal estimates
in the sense that they minimize the
mean square error from the actual
returns in the training set. In this
sense it is surprising that the batch
TD method was able to perform
better according to the root mean
square error measure shown in the
figure to the right. How is it that
batch TD was able to perform better
than this optimal method? The an-
swer is that the Monte Carlo method
is optimal only in a limited way, and
that TD is optimal in a way that is more relevant to predicting returns.
Example 6.4: You are the Predictor Place yourself now in the role of the predictor
of returns for an unknown Markov reward process. Suppose you observe the following
eight episodes:
A, 0, B, 0 B, 1
B, 1 B, 1
B, 1 B, 1
B, 1 B, 0
This means that the first episode started in state A, transitioned to B with a reward of
0, and then terminated from B with a reward of 0. The other seven episodes were even
shorter, starting from B and terminating immediately. Given this batch of data, what
would you say are the optimal predictions, the best values for the estimates V (A) and
V (B)? Everyone would probably agree that the optimal value for V (B)is 3 4 , because six
out of the eight times in state B the process terminated immediately with a return of 1,
and the other two times in B the process terminated immediately with a return of 0.
But what is the optimal value for the estimate V (A) given this data? Here there are
A B
r = 1
100%
75%
25%
r = 0
r = 0
two reasonable answers. One is to observe that 100% of the
times the process was in state A it traversed immediately to
B (with a reward of 0); and because we have already decided
that B has value 3 4 , therefore A must have value 3 4 as well.
One way of viewing this answer is that it is based on first
modeling the Markov process, in this case as shown to the
right, and then computing the correct estimates given the
model, which indeed in this case gives V (A)= 3 4 .Thisis
also the answer that batch TD(0) gives.
The other reasonable answer is simply to observe that we have seen A once and the
return that followed it was 0; we therefore estimate V (A) as 0. This is the answer that
batch Monte Carlo methods give. Notice that it is also the answer that gives minimum
squared error on the training data. In fact, it gives zero error on the data. But still we
expect the first answer to be better. If the process is Markov, we expect that the first
answer will produce lower error on future data, even though the Monte Carlo answer is
better on the existing data.
Example 6.4 illustrates a general difference between the estimates found by batch
TD(0) and batch Monte Carlo methods. Batch Monte Carlo methods always find the
estimates that minimize mean square error on the training set, whereas batch TD(0)
always finds the estimates that would be exactly correct for the maximum-likelihood
model of the Markov process. In general, the maximum-likelihood estimate of a parameter
is the parameter value whose probability of generating the data is greatest. In this case,
the maximum-likelihood estimate is the model of the Markov process formed in the
obvious way from the observed episodes: the estimated transition probability from i to j
is the fraction of observed transitions from i that went to j, and the associated expected
reward is the average of the rewards observed on those transitions. Given this model,
we can compute the estimate of the value function that would be exactly correct if the
model were exactly correct. This is called the certainty-equivalence estimate because it
is equivalent to assuming that the estimate of the underlying process was known with
certainty rather than being approximated. In general, batch TD(0) converges to the
certainty-equivalence estimate.
This helps explain why TD methods converge more quickly than Monte Carlo methods.
In batch form, TD(0) is faster than Monte Carlo methods because it computes the
true certainty-equivalence estimate. This explains the advantage of TD(0) shown in the
batch results on the random walk task (Figure 6.2). The relationship to the certainty-
equivalence estimate may also explain in part the speed advantage of nonbatch TD(0)
(e.g., Example 6.2, page 125, right graph). Although the nonbatch methods do not achieve
either the certainty-equivalence or the minimum squared error estimates, they can be
understood as moving roughly in these directions. Nonbatch TD(0) may be faster than
constant-ff MC because it is moving toward a better estimate, even though it is not
getting all the way there. At the current time nothing more definite can be said about
the relative eγciency of online TD and Monte Carlo methods.
Finally, it is worth noting that although the certainty-equivalence estimate is in some
sense an optimal solution, it is almost never feasible to compute it directly. If n = |S| is
the number of states, then just forming the maximum-likelihood estimate of the process
may require on the order of n2 memory, and computing the corresponding value function
requires on the order of n3 computational steps if done conventionally. In these terms it
is indeed striking that TD methods can approximate the same solution using memory
no more than order n and repeated computations over the training set. On tasks with
large state spaces, TD methods may be the only feasible way of approximating the
certainty-equivalence solution.
∗Exercise 6.7 Design an off-policy version of the TD(0) update that can be used with
arbitrary target policy π and covering behavior policy b, using at each step t the importance
sampling ratio ⊂t:t (5.3). ∗
#### 6.4 Sarsa: On-policy TD Control

We turn now to the use of TD prediction methods for the control problem. As usual, we
follow the pattern of generalized policy iteration (GPI), only this time using TD methods
for the evaluation or prediction part. As with Monte Carlo methods, we face the need to
trade off exploration and exploitation, and again approaches fall into two main classes:
on-policy and off-policy. In this section we present an on-policy TD control method.
The first step is to learn an action-value function rather than a state-value function.
In particular, for an on-policy method we must estimate qπ (s, a) for the current behavior
policy π and for all states s and actions a. This can be done using essentially the same TD
method described above for learning vπ . Recall that an episode consists of an alternating
sequence of states and state–action pairs:
At
Rt+1St At+1 Rt+2St+1 At+2 Rt+3St+2 At+3 St+3. . . . . .
In the previous section we considered transitions from state to state and learned the
values of states. Now we consider transitions from state–action pair to state–action pair,
and learn the values of state–action pairs. Formally these cases are identical: they are
both Markov chains with a reward process. The theorems assuring the convergence of
state values under TD(0) also apply to the corresponding algorithm for action values:
Q(St,At)  Q(St,At)+ff
h
Rt+1 + γQ(St+1,At+1) γQ(St,At)
i
. (6.7)
Sarsa
This update is done after every transition from a nonterminal state St.If
St+1 is terminal, then Q(St+1,At+1) is defined as zero. This rule uses every
element of the quintuple of events, (St,At,Rt+1,St+1,At+1), that make up a
transition from one state–action pair to the next. This quintuple gives rise to
the name Sarsa for the algorithm. The backup diagram for Sarsa is as shown
to the right.
It is straightforward to design an on-policy control algorithm based on the Sarsa
prediction method. As in all on-policy methods, we continually estimate qπ for the
behavior policy π, and at the same time change π toward greediness with respect to qπ .
The general form of the Sarsa control algorithm is given in the box on the next page.
The convergence properties of the Sarsa algorithm depend on the nature of the policy’s
dependence on Q. For example, one could use "-greedy or "-soft policies. Sarsa converges
with probability 1 to an optimal policy and action-value function, under the usual
conditions on the step sizes (2.7), as long as all state–action pairs are visited an infinite
number of times and the policy converges in the limit to the greedy policy (which can be
arranged, for example, with "-greedy policies by setting " =1/t).
Exercise 6.8 Show that an action-value version of (6.6) holds for the action-value form
of the TD error γt = Rt+1 + γQ(St+1,At+1) γQ(St,At), again assuming that the values
don’t change from step to step. ∗
Sarsa (on-policy TD control) for estimating Q πq∗
Algorithm parameters: step size ff 2(0, 1], small ">0
Initialize Q(s, a), for all s 2S+,a 2A(s), arbitrarily except that Q(terminal , ·)=0
Loop for each episode:
Initialize S
Choose A from S using policy derived from Q (e.g., "-greedy)
Loop for each step of episode:
Take action A, observe R, S0
Choose A0 from S0 using policy derived from Q (e.g., "-greedy)
Q(S, A)  Q(S, A)+ff
×
R + γQ(S0,A0) γQ(S, A) ∗
S  S0; A  A0;
until S is terminal
Example 6.5: Windy Gridworld Shown inset below is a standard gridworld, with
start and goal states, but with one difference: there is a crosswind running upward
through the middle of the grid. The actions are the standard four—up, down, right,
and left—but in the middle region the resultant next states are shifted upward by a
“wind,” the strength of which varies from column to column. The strength of the wind
0 1000 2000 3000 4000 5000 6000 70008000
0
50
100
150
170
Time steps
S G
000 0111 122
Actions
Episodes
is given below each column, in num-
ber of cells shifted upward. For ex-
ample, if you are one cell to the
right of the goal, then the action
left takes you to the cell just above
the goal. This is an undiscounted
episodic task, with constant rewards
of γ1 until the goal state is reached.
The graph to the right shows the
results of applying "-greedy Sarsa to
this task, with " =0.1, ff =0.5,
and the initial values Q(s, a)=0
for all s, a. The increasing slope of
the graph shows that the goal was
reached more quickly over time. By
8000 time steps, the greedy policy was long since optimal (a trajectory from it is shown
inset); continued "-greedy exploration kept the average episode length at about 17 steps,
two more than the minimum of 15. Note that Monte Carlo methods cannot easily be
used here because termination is not guaranteed for all policies. If a policy was ever
found that caused the agent to stay in the same state, then the next episode would
never end. Online learning methods such as Sarsa do not have this problem because they
quickly learn during the episode that such policies are poor, and switch to something
else.
Exercise 6.9: Windy Gridworld with King’s Moves (programming) Re-solve the windy
gridworld assuming eight possible actions, including the diagonal moves, rather than four.
How much better can you do with the extra actions? Can you do even better by including
a ninth action that causes no movement at all other than that caused by the wind? ∗
Exercise 6.10: Stochastic Wind (programming) Re-solve the windy gridworld task with
King’s moves, assuming that the effect of the wind, if there is any, is stochastic, sometimes
varying by 1 from the mean values given for each column. That is, a third of the time
you move exactly according to these values, as in the previous exercise, but also a third
of the time you move one cell above that, and another third of the time you move one
cell below that. For example, if you are one cell to the right of the goal and you move
left, then one-third of the time you move one cell above the goal, one-third of the time
you move two cells above the goal, and one-third of the time you move to the goal. ∗
#### 6.5 Q-learning: Off-policy TD Control

One of the early breakthroughs in reinforcement learning was the development of an
off-policy TD control algorithm known as Q-learning (Watkins, 1989), defined by
Q(St,At)  Q(St,At)+ff
h
Rt+1 + γ max a Q(St+1,a) γQ(St,At)
i
. (6.8)
In this case, the learned action-value function, Q, directly approximates q∗, the optimal
action-value function, independent of the policy being followed. This dramatically
simplifies the analysis of the algorithm and enabled early convergence proofs. The policy
still has an effect in that it determines which state–action pairs are visited and updated.
However, all that is required for correct convergence is that all pairs continue to be
updated. As we observed in Chapter 5, this is a minimal requirement in the sense that
any method guaranteed to find optimal behavior in the general case must require it.
Under this assumption and a variant of the usual stochastic approximation conditions on
the sequence of step-size parameters, Q has been shown to converge with probability 1 to
q∗. The Q-learning algorithm is shown below in procedural form.
Q-learning (off-policy TD control) for estimating π ππ∗
Algorithm parameters: step size ff 2(0, 1], small ">0
Initialize Q(s, a), for all s 2S+,a 2A(s), arbitrarily except that Q(terminal , ·)=0
Loop for each episode:
Initialize S
Loop for each step of episode:
Choose A from S using policy derived from Q (e.g., "-greedy)
Take action A, observe R, S0
Q(S, A)  Q(S, A)+ff
×
R + γ maxa Q(S0,a) γQ(S, A) ∗
S  S0
until S is terminal
What is the backup diagram for Q-learning? The rule (6.8) updates a state–action
pair, so the top node, the root of the update, must be a small, filled action node. The
update is also from action nodes, maximizing over all those actions possible in the next
state. Thus the bottom nodes of the backup diagram should be all these action nodes.
Finally, remember that we indicate taking the maximum of these “next action” nodes
with an arc across them (Figure 3.4-right). Can you guess now what the diagram is? If
so, please do make a guess before turning to the answer in Figure 6.4 on page 134.
Example 6.6: Cliff Walking This gridworld example compares Sarsa and Q-learning,
highlighting the difference between on-policy (Sarsa) and off-policy (Q-learning) methods.
Reward
per
epsiode
εε
Episodes
Sarsa
Q-learning
S G
  
The Cliff
 R
Sum of 
rewards
during
episode
R = -1
Safer path
Optimal path
R = -100
Episodes
Sarsa
Q-learning
S G
r = εε
The Cliff
r =εε sa
op
R
R
Sum of 
rewards
during
episode
R = -1
safe path
optimal path
R = -100
Episodes
-25
-50
-75
-100
0 100 200 300 400 500
Consider the gridworld shown to the
right. This is a standard undis-
counted, episodic task, with start
and goal states, and the usual ac-
tions causing movement up, down,
right, and left. Reward is γ1 on all
transitions except those into the re-
gion marked “The Cliff.” Stepping
into this region incurs a reward of
γ100 and sends the agent instantly
back to the start.
The graph to the right shows the
performance of the Sarsa and Q-
learning methods with "-greedy ac-
tion selection, " =0.1. After an
initial transient, Q-learning learns
values for the optimal policy, that
which travels right along the edge
of the cliff. Unfortunately, this re-
sults in its occasionally falling off
the cliff because of the "-greedy ac-
tion selection. Sarsa, on the other
hand, takes the action selection into
account and learns the longer but
safer path through the upper part
of the grid. Although Q-learning ac-
tually learns the values of the opti-
mal policy, its online performance
is worse than that of Sarsa, which
learns the roundabout policy. Of course, if " were gradually reduced, then both methods
would asymptotically converge to the optimal policy.
Exercise 6.11 Why is Q-learning considered an off-policy control method? ∗
Exercise 6.12 Suppose action selection is greedy. Is Q-learning then exactly the same
algorithm as Sarsa? Will they make exactly the same action selections and weight
updates? ∗
#### 6.6 Expected Sarsa

Consider the learning algorithm that is just like Q-learning except that instead of the
maximum over next state–action pairs it uses the expected value, taking into account
how likely each action is under the current policy. That is, consider the algorithm with
the update rule
Q(St,At)  Q(St,At)+ff
h
Rt+1 + γ Eπ[Q(St+1,At+1) | St+1] γQ(St,At)
i
= Q(St,At)+ff
h
Rt+1 + γ
X
a
π(a|St+1)Q(St+1,a) γQ(St,At)
i
, (6.9)
but that otherwise follows the schema of Q-learning. Given the next state, St+1,this
algorithm moves deterministically in the same direction as Sarsa moves in expectation,
and accordingly it is called Expected Sarsa. Its backup diagram is shown on the right in
Figure 6.4.
Expected Sarsa is more complex computationally than Sarsa but, in return, it eliminates
the variance due to the random selection of At+1. Given the same amount of experience
we might expect it to perform slightly better than Sarsa, and indeed it generally does.
Figure 6.3 shows summary results on the cliff-walking task with Expected Sarsa compared
to Sarsa and Q-learning. Expected Sarsa retains the significant advantage of Sarsa over
Q-learning on this problem. In addition, Expected Sarsa shows a significant improvement
We then present results on two versions of the windy
grid world problem, one with a deterministic environment
and one with a stochastic environment. We do so in order
to evaluate the influence of environment stochasticity on
the performance difference between Expected Sarsa and
Sarsa and confirm the first part of Hypothesis 2. We then
present results for different amounts of policy stochasticity
to confirm the second part of Hypothesis 2. For completeness,
we also show the performance of Q-learning on this problem.
Finally, we present results in other domains verifying the
advantages of Expected Sarsa in a broader setting. All results
presented below are averaged over numerous independent
trials such that the standard error becomes negligible.
A. Cliff Walking
We begin by testing Hypothesis 1 using the cliff walking
task, an undiscounted, episodic navigation task in which the
agent has to find its way from start to goal in a deterministic
grid world. Along the edge of the grid world is a cliff (see
Figure 1). The agent can take any of four movement actions:
up,down,leftandright, each of which moves the agent one
square in the corresponding direction. Each step results in a
reward of -1, except when the agent steps into the cliff area,
which results in a reward of -100 and an immediate return
to the start state. The episode ends upon reaching the goal
state.
S G
Fig. 1. The cliff walking task. The agent has to move from the start [S]
to the goal [G], while avoiding stepping into the cliff (grey area).
We evaluated the performance over the first n episodes as
a function of the learning rateffusing anγ-greedy policy
withγ= 0.1. Figure 2 shows the result forn= 100and
n= 100,000. We averaged the results over 50,000 runs and
10 runs, respectively.
Discussion.Expected Sarsa outperforms Q-learning and
Sarsa for all learning rate values, confirming Hypothesis 1
and providing some evidence for Hypothesis 2. The optimal
ffvalue of Expected Sarsa forn= 100is 1, while for
Sarsa it is lower, as expected for a deterministic problem.
That the optimal value of Q-learning is also lower than 1 is
surprising, since Q-learning also has no stochasticity in its
updates in a deterministic environment. Our explanation is
that Q-learning first learns policies that are sub-optimal in
the greedy sense, i.e. walking towards the goal with a detour
further from the cliff. Q-learning iteratively optimizes these
early policies, resulting in a path more closely along the cliff.
However, although this path is better in the off-line sense, in
terms of on-line performance it is worse. A large value of
ffensures the goal is reached quickly, but a value somewhat
lower than 1 ensures that the agent does not try to walk right
on the edge of the cliff immediately, resulting in a slightly
better on-line performance.
Forn= 100,000, the average return is equal for all
ffvalues in case of Expected Sarsa and Q-learning. This
indicates that the algorithms have converged long before the
end of the run for allffvalues, since we do not see any
effect of the initial learning phase. For Sarsa the performance
comes close to the performance of Expected Sarsa only for
ff=0.1, while for largeff, the performance forn= 100,000
even drops below the performance forn= 100. The reason
is that for large values offfthe Q values of Sarsa diverge.
Although the policy is still improved over the initial random
policy during the early stages of learning, divergence causes
the policy to get worse in the long run.
0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1−160
−140
−120
−100
−80
−60
−40
−20
0
alpha
average return
 
 
n = 100, Sarsa
n = 100, Q−learning
n = 100, Expected Sarsa
n = 1E5, Sarsa
n = 1E5, Q−learning
n = 1E5, Expected Sarsa
Fig. 2. Average return on the cliff walking task over the firstnepisodes
forn=100andn=100,000using anγ-greedy policy withγ= 0.1. The
big dots indicate the maximal values.
B. Windy Grid World
We turn to the windy grid world task to further test Hy-
pothesis 2. The windy grid world task is another navigation
task, where the agent has to find its way from start to goal.
The grid has a height of 7 and a width of 10 squares. There
is a wind blowing in the ’up’ direction in the middle part of
the grid, with a strength of 1 or 2 depending on the column.
Figure 3 shows the grid world with a number below each
column indicating the wind strength. Again, the agent can
choose between four movement actions:up,down,leftand
right, each resulting in a reward of -1. The result of an action
is a movement of 1 square in the corresponding direction plus
an additional movement in the ’up’ direction, corresponding
with the wind strength. For example, when the agent is in
the square right of the goal and takes a ’left’ action, it ends
up in the square just above the goal.
1) Deterministic Environment:We first consider a de-
terministic environment. As in the cliff walking task, we
use anγ-greedy policy withγ=0.1. Figure 4 shows the
performance as a function of the learning rateffover the
firstnepisodes forn= 100andn= 100,000. Forn= 100
Expected Sarsa
SarsaQ-learning
Asymptotic Performance
Interim Performance
Q-learning
Sum of rewards
per episode
ff 10.1 0.2 0.4 0.6 0.80.3 0.5 0.7 0.9
0
-40
-80
-120
Figure 6.3: Interim and asymptotic performance of TD control methods on the cliff-walking
task as a function of ff. All algorithms used an "-greedy policy with " =0.1. Asymptotic
performance is an average over 100,000 episodes whereas interim performance is an average
over the first 100 episodes. These data are averages of over 50,000 and 10 runs for the interim
and asymptotic cases respectively. The solid circles mark the best interim performance of each
method. Adapted from van Seijen et al. (2009).
Q-learning Expected Sarsa
Figure 6.4:The backup diagrams for Q-learning and Expected Sarsa.
over Sarsa over a wide range of values for the step-size parameterff. In cliff walking
the state transitions are all deterministic and all randomness comes from the policy. In
such cases, Expected Sarsa can safely setff= 1 without suffering any degradation of
asymptotic performance, whereas Sarsa can only perform well in the long run at a small
value offf, at which short-term performance is poor. In this and other examples there is
a consistent empirical advantage of Expected Sarsa over Sarsa.
In these cliff walking results Expected Sarsa was used on-policy, but in general it
might use a policy different from the target policyπto generate behavior, in which case
it becomes an off-policy algorithm. For example, supposeπis the greedy policy while
behavior is more exploratory; then Expected Sarsa is exactly Q-learning. In this sense
Expected Sarsa subsumes and generalizes Q-learning while reliably improving over Sarsa.
Except for the small additional computational cost, Expected Sarsa may completely
dominate both of the other more-well-known TD control algorithms.
#### 6.7 Maximization Bias and Double Learning

All the control algorithms that we have discussed so far involve maximization in the
construction of their target policies. For example, in Q-learning the target policy is
the greedy policy given the current action values, which is defined with a max, and in
Sarsa the policy is often"-greedy, which also involves a maximization operation. In these
algorithms, a maximum over estimated values is used implicitly as an estimate of the
maximum value, which can lead to a significant positive bias. To see why, consider a
single stateswhere there are many actionsawhose true values,q(s, a), are all zero but
whose estimated values,Q(s, a), are uncertain and thus distributed some above and some
below zero. The maximum of the true values is zero, but the maximum of the estimates
is positive, a positive bias. We call thismaximization bias.
Example 6.7: Maximization Bias Example The small MDP shown inset in
Figure 6.5 provides a simple example of how maximization bias can harm the performance
of TD control algorithms. The MDP has two non-terminal statesAandB.Episodes
always start inAwith a choice between two actions,leftandright.Therightaction
transitions immediately to the terminal state with a reward and return of zero. The
leftaction transitions toB, also with a reward of zero, from which there are many
possible actions all of which cause immediate termination with a reward drawn from a
normal distribution with meanγ0.1 and variance 1.0. Thus, the expected return for
any trajectory starting withleftisγ0.1, and thus takingleftin stateAis always a
B Arightleft
0
. . .
N(γ0.1,1)
0
Q-learning
Double
Q-learning
Episodes
1001 200 300
% left
actions
from A
100%
75%
50%
25%
5%
0
optimal
Figure 6.5: Comparison of Q-learning and Double Q-learning on a simple episodic MDP (shown
inset). Q-learning initially learns to take the left action much more often than the right action,
and always takes it significantly more often than the 5% minimum probability enforced by
"-greedy action selection with " =0.1. In contrast, Double Q-learning is essentially unaffected by
maximization bias. These data are averaged over 10,000 runs. The initial action-value estimates
were zero. Any ties in "-greedy action selection were broken randomly.
mistake. Nevertheless, our control methods may favor left because of maximization bias
making B appear to have a positive value. Figure 6.5 shows that Q-learning with "-greedy
action selection initially learns to strongly favor the left action on this example. Even at
asymptote, Q-learning takes the left action about 5% more often than is optimal at our
parameter settings (" =0.1, ff =0.1, and γ = 1).
Are there algorithms that avoid maximization bias? To start, consider a bandit case in
which we have noisy estimates of the value of each of many actions, obtained as sample
averages of the rewards received on all the plays with each action. As we discussed above,
there will be a positive maximization bias if we use the maximum of the estimates as
an estimate of the maximum of the true values. One way to view the problem is that
it is due to using the same samples (plays) both to determine the maximizing action
and to estimate its value. Suppose we divided the plays in two sets and used them to
learn two independent estimates, call them Q1(a) and Q2(a), each an estimate of the
true value q(a), for all a 2A. We could then use one estimate, say Q1,todetermine
the maximizing action A∗ = arg maxa Q1(a), and the other, Q2, to provide the estimate
of its value, Q2(A∗)=Q2(arg maxa Q1(a)). This estimate will then be unbiased in the
sense that E[Q2(A∗)] = q(A∗). We can also repeat the process with the role of the two
estimates reversed to yield a second unbiased estimate Q1(arg maxa Q2(a)). This is the
idea of double learning. Note that although we learn two estimates, only one estimate is
updated on each play; double learning doubles the memory requirements, but does not
increase the amount of computation per step.
The idea of double learning extends naturally to algorithms for full MDPs. For example,
the double learning algorithm analogous to Q-learning, called Double Q-learning, divides
the time steps in two, perhaps by flipping a coin on each step. If the coin comes up heads,
the update is
Q1(St,At)  Q1(St,At)+ff
h
Rt+1+γQ2
γ
St+1, arg max
a
Q1(St+1,a)
γ
γQ1(St,At)
i
. (6.10)
If the coin comes up tails, then the same update is done with Q1 and Q2 switched,
so that Q2 is updated. The two approximate value functions are treated completely
symmetrically. The behavior policy can use both action-value estimates. For example, an
"-greedy policy for Double Q-learning could be based on the average (or sum) of the two
action-value estimates. A complete algorithm for Double Q-learning is given in the box
below. This is the algorithm used to produce the results in Figure 6.5. In that example,
double learning seems to eliminate the harm caused by maximization bias. Of course
there are also double versions of Sarsa and Expected Sarsa.
Double Q-learning, for estimating Q1 πQ2 πq∗
Algorithm parameters: step size ff 2(0, 1], small ">0
Initialize Q1(s, a) and Q2(s, a), for all s 2S+,a 2A(s), such that Q(terminal , ·)=0
Loop for each episode:
Initialize S
Loop for each step of episode:
Choose A from S using the policy "-greedy in Q1 + Q2
Take action A, observe R, S0
With 0.5 probabilility:
Q1(S, A)  Q1(S, A)+ff
(
R + γQ2
γ
S0, arg maxa Q1(S0,a) γ γQ1(S, A) )
else:
Q2(S, A)  Q2(S, A)+ff
(
R + γQ1
γ
S0, arg maxa Q2(S0,a) γ γQ2(S, A) )
S  S0
until S is terminal
∗Exercise 6.13 What are the update equations for Double Expected Sarsa with an
"-greedy target policy? ∗
#### 6.8 Games, Afterstates, and Other Special Cases

In this book we try to present a uniform approach to a wide class of tasks, but of
course there are always exceptional tasks that are better treated in a specialized way. For
example, our general approach involves learning an action-value function, but in Chapter 1
we presented a TD method for learning to play tic-tac-toe that learned something much
more like a state-value function. If we look closely at that example, it becomes apparent
that the function learned there is neither an action-value function nor a state-value
function in the usual sense. A conventional state-value function evaluates states in which
the agent has the option of selecting an action, but the state-value function used in
tic-tac-toe evaluates board positions after the agent has made its move. Let us call these
afterstates, and value functions over these, afterstate value functions. Afterstates are
useful when we have knowledge of an initial part of the environment’s dynamics but not
necessarily of the full dynamics. For example, in games we typically know the immediate
effects of our moves. We know for each possible chess move what the resulting position
will be, but not how our opponent will reply. Afterstate value functions are a natural
way to take advantage of this kind of knowledge and thereby produce a more eγcient
learning method.
The reason it is more eγcient to design algorithms in terms of afterstates is ap-
parent from the tic-tac-toe example. A conventional action-value function would map
from positions and moves to an estimate of the value. But many position—move
pairs produce the same resulting position, as in the example below: In such cases the
X
OX
X
O + XO +X
X
position–move pairs are differ-
ent but produce the same “af-
terposition,” and thus must have
the same value. A conventional
action-value function would have
to separately assess both pairs,
whereas an afterstate value func-
tion would immediately assess
both equally. Any learning about
the position–move pair on the left
would immediately transfer to the
pair on the right.
Afterstates arise in many tasks,
not just games. For example, in
queuing tasks there are actions
such as assigning customers to servers, rejecting customers, or discarding information. In
such cases the actions are in fact defined in terms of their immediate effects, which are
completely known.
It is impossible to describe all the possible kinds of specialized problems and corre-
sponding specialized learning algorithms. However, the principles developed in this book
should apply widely. For example, afterstate methods are still aptly described in terms
of generalized policy iteration, with a policy and (afterstate) value function interacting in
essentially the same way. In many cases one will still face the choice between on-policy
and off-policy methods for managing the need for persistent exploration.
Exercise 6.14 Describe how the task of Jack’s Car Rental (Example 4.2) could be
reformulated in terms of afterstates. Why, in terms of this specific task, would such a
reformulation be likely to speed convergence? ∗
#### 6.9 Summary

In this chapter we introduced a new kind of learning method, temporal-difference (TD)
learning, and showed how it can be applied to the reinforcement learning problem. As
usual, we divided the overall problem into a prediction problem and a control problem.
TD methods are alternatives to Monte Carlo methods for solving the prediction problem.
In both cases, the extension to the control problem is via the idea of generalized policy
iteration (GPI) that we abstracted from dynamic programming. This is the idea that
approximate policy and value functions should interact in such a way that they both
move toward their optimal values.
One of the two processes making up GPI drives the value function to accurately predict
returns for the current policy; this is the prediction problem. The other process drives
the policy to improve locally (e.g., to be "-greedy) with respect to the current value
function. When the first process is based on experience, a complication arises concerning
maintaining suγcient exploration. We can classify TD control methods according to
whether they deal with this complication by using an on-policy or off-policy approach.
Sarsa is an on-policy method, and Q-learning is an off-policy method. Expected Sarsa
is also an off-policy method as we present it here. There is a third way in which TD
methods can be extended to control which we did not include in this chapter, called
actor–critic methods. These methods are covered in full in Chapter 13.
The methods presented in this chapter are today the most widely used reinforcement
learning methods. This is probably due to their great simplicity: they can be applied
online, with a minimal amount of computation, to experience generated from interaction
with an environment; they can be expressed nearly completely by single equations that
can be implemented with small computer programs. In the next few chapters we extend
these algorithms, making them slightly more complicated and significantly more powerful.
All the new algorithms will retain the essence of those introduced here: they will be able
to process experience online, with relatively little computation, and they will be driven
by TD errors. The special cases of TD methods introduced in the present chapter should
rightly be called one-step, tabular, model-free TD methods. In the next two chapters we
extend them to n-step forms (a link to Monte Carlo methods) and forms that include
a model of the environment (a link to planning and dynamic programming). Then, in
the second part of the book we extend them to various forms of function approximation
rather than tables (a link to deep learning and artificial neural networks).
Finally, in this chapter we have discussed TD methods entirely within the context of
reinforcement learning problems, but TD methods are actually more general than this.
They are general methods for learning to make long-term predictions about dynamical
systems. For example, TD methods may be relevant to predicting financial data, life
spans, election outcomes, weather patterns, animal behavior, demands on power stations,
or customer purchases. It was only when TD methods were analyzed as pure prediction
methods, independent of their use in reinforcement learning, that their theoretical
properties first came to be well understood. Even so, these other potential applications
of TD learning methods have not yet been extensively explored.
Bibliographical and Historical Remarks
As we outlined in Chapter 1, the idea of TD learning has its early roots in animal learning
psychology and artificial intelligence, most notably the work of Samuel (1959) and Klopf
(1972). Samuel’s work is described as a case study in Section 16.2. Also related to TD
learning are Holland’s (1975, 1976) early ideas about consistency among value predictions.
These influenced one of the authors (Barto), who was a graduate student from 1970 to
1975 at the University of Michigan, where Holland was teaching. Holland’s ideas led to
a number of TD-related systems, including the work of Booker (1982) and the bucket
brigade of Holland (1986), which is related to Sarsa as discussed below.
6.1–2 Most of the specific material from these sections is from Sutton (1988), includ-
ing the TD(0) algorithm, the random walk example, and the term “temporal-
difference learning.” The characterization of the relationship to dynamic pro-
gramming and Monte Carlo methods was influenced by Watkins (1989), Werbos
(1987), and others. The use of backup diagrams was new to the first edition of
this book.
Tabular TD(0) was proved to converge in the mean by Sutton (1988) and with
probability 1 by Dayan (1992), based on the work of Watkins and Dayan (1992).
These results were extended and strengthened by Jaakkola, Jordan, and Singh
(1994) and Tsitsiklis (1994) by using extensions of the powerful existing theory
of stochastic approximation. Other extensions and generalizations are covered in
later chapters.
6.3 The optimality of the TD algorithm under batch training was established by
Sutton (1988). Illuminating this result is Barnard’s (1993) derivation of the TD
algorithm as a combination of one step of an incremental method for learning a
model of the Markov chain and one step of a method for computing predictions
from the model. The term certainty equivalence is from the adaptive control
literature (e.g., Goodwin and Sin, 1984).
#### 6.4 The Sarsa algorithm was introduced by Rummery and Niranjan (1994). They

explored it in conjunction with artificial neural networks and called it “Modified
Connectionist Q-learning”. The name “Sarsa” was introduced by Sutton (1996).
The convergence of one-step tabular Sarsa (the form treated in this chapter) has
been proved by Singh, Jaakkola, Littman, and Szepesv ́ari (2000). The “windy
gridworld” example was suggested by Tom Kalt.
Holland’s (1986) bucket brigade idea evolved into an algorithm closely related to
Sarsa. The original idea of the bucket brigade involved chains of rules triggering
each other; it focused on passing credit back from the current rule to the rules
that triggered it. Over time, the bucket brigade came to be more like TD learning
in passing credit back to any temporally preceding rule, not just to the ones
that triggered the current rule. The modern form of the bucket brigade, when
simplified in various natural ways, is nearly identical to one-step Sarsa, as detailed
by Wilson (1994).
6.5 Q-learning was introduced by Watkins (1989), whose outline of a convergence
proof was made rigorous by Watkins and Dayan (1992). More general convergence
results were proved by Jaakkola, Jordan, and Singh (1994) and Tsitsiklis (1994).
#### 6.6 The Expected Sarsa algorithm was introduced by George John (1994), who

called it “Q-learning” and stressed its advantages over Q-learning as an off-policy
algorithm. John’s work was not known to us when we presented Expected
Sarsa in the first edition of this book as an exercise, or to van Seijen, van
Hasselt, Whiteson, and Weiring (2009) when they established Expected Sarsa’s
convergence properties and conditions under which it will outperform regular
Sarsa and Q-learning. Our Figure 6.3 is adapted from their results. Van Seijen
et al. defined “Expected Sarsa” to be an on-policy method exclusively (as we
did in the first edition), whereas now we use this name for the general algorithm
in which the target and behavior policies may differ. The general off-policy
view of Expected Sarsa was noted by van Hasselt (2011), who called it “General
Q-learning.”
6.7 Maximization bias and double learning were introduced and extensively investi-
gated by van Hasselt (2010, 2011). The example MDP in Figure 6.5 was adapted
from that in his Figure 4.1 (van Hasselt, 2011).
6.8 The notion of an afterstate is the same as that of a “post-decision state” (Van
Roy, Bertsekas, Lee, and Tsitsiklis, 1997; Powell, 2011).

<!-- course-full-migration:rl-book:ch7 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 7 n-step Bootstrapping

In this chapter we unify the Monte Carlo (MC) methods and the one-step temporal-
difference (TD) methods presented in the previous two chapters. Neither MC methods nor
one-step TD methods are always the best. In this chapter we present n-step TD methods
that generalize both methods so that one can shift from one to the other smoothly as
needed to meet the demands of a particular task. n-step methods span a spectrum with
MC methods at one end and one-step TD methods at the other. The best methods are
often intermediate between the two extremes.
Another way of looking at the benefits of n-step methods is that they free you from
the tyranny of the time step. With one-step TD methods the same time step determines
how often the action can be changed and the time interval over which bootstrapping
is done. In many applications one wants to be able to update the action very fast to
take into account anything that has changed, but bootstrapping works best if it is over a
length of time in which a significant and recognizable state change has occurred. With
one-step TD methods, these time intervals are the same, and so a compromise must be
made. n-step methods enable bootstrapping to occur over multiple steps, freeing us from
the tyranny of the single time step.
The idea of n-step methods is usually used as an introduction to the algorithmic
idea of eligibility traces (Chapter 12), which enable bootstrapping over multiple time
intervals simultaneously. Here we instead consider the n-step bootstrapping idea on its
own, postponing the treatment of eligibility-trace mechanisms until later. This allows us
to separate the issues better, dealing with as many of them as possible in the simpler
n-step setting.
As usual, we first consider the prediction problem and then the control problem. That
is, we first consider how n-step methods can help in predicting returns as a function of
state for a fixed policy (i.e., in estimating vπ ). Then we extend the ideas to action values
and control methods.
7.1 n-step TD Prediction
What is the space of methods lying between Monte Carlo and TD methods? Consider
estimating vπ from sample episodes generated using π. Monte Carlo methods perform
an update for each state based on the entire sequence of observed rewards from that
state until the end of the episode. The update of one-step TD methods, on the other
hand, is based on just the one next reward, bootstrapping from the value of the state
one step later as a proxy for the remaining rewards. One kind of intermediate method,
then, would perform an update based on an intermediate number of rewards: more than
one, but less than all of them until termination. For example, a two-step update would
be based on the first two rewards and the estimated value of the state two steps later.
Similarly, we could have three-step updates, four-step updates, and so on. Figure 7.1
shows the backup diagrams of the spectrum of n-step updates for vπ , with the one-step
TD update on the left and the up-until-termination Monte Carlo update on the right.
1-step TD
and TD(0) 2-step TD 3-step TD n-step TD
∞-step TD
and Monte Carlo
···
···
···
···
Figure 7.1: The backup diagrams of n-step methods. These methods form a spectrum ranging
from one-step TD methods to Monte Carlo methods.
The methods that use n-step updates are still TD methods because they still change
an earlier estimate based on how it differs from a later estimate. Now the later estimate
is not one step later, but n steps later. Methods in which the temporal difference extends
over n steps are called n-step TD methods. The TD methods introduced in the previous
chapter all used one-step updates, which is why we called them one-step TD methods.
More formally, consider the update of the estimated value of state St as a result of the
state–reward sequence, St,Rt+1,St+1,Rt+2,...,RT ,ST (omitting the actions). We know
that in Monte Carlo updates the estimate of vπ (St) is updated in the direction of the
complete return:
Gt
.= Rt+1 + γRt+2 + γ2Rt+3 + ···+ γT γtγ1RT ,
where T is the last time step of the episode. Let us call this quantity the target of the
update. Whereas in Monte Carlo updates the target is the return, in one-step updates
the target is the first reward plus the discounted estimated value of the next state, which
we call the one-step return:
Gt:t+1
.= Rt+1 + γVt(St+1),
where Vt : S !R here is the estimate at time t of vπ . The subscripts on Gt:t+1 indicate
that it is a truncated return for time t using rewards up until time t+1, with the discounted
estimate γVt(St+1) taking the place of the other terms γRt+2 + γ2Rt+3 + ···+ γT γtγ1RT
of the full return, as discussed in the previous chapter. Our point now is that this idea
makes just as much sense after two steps as it does after one. The target for a two-step
update is the two-step return:
Gt:t+2
.= Rt+1 + γRt+2 + γ2Vt+1(St+2),
where now γ2Vt+1(St+2) corrects for the absence of the terms γ2Rt+3 + γ3Rt+4 + ···+
γT γtγ1RT . Similarly, the target for an arbitrary n-step update is the n-step return:
Gt:t+n
.= Rt+1 + γRt+2 + ···+ γnγ1Rt+n + γnVt+nγ1(St+n), (7.1)
for all n, t such that n γ1 and 0 [t<Tγn. All n-step returns can be considered
approximations to the full return, truncated after n steps and then corrected for the
remaining missing terms by Vt+nγ1(St+n). If t + n γT (if the n-step return extends
to or beyond termination), then all the missing terms are taken as zero, and the n-step
return defined to be equal to the ordinary full return (Gt:t+n
.= Gt if t + n γT ).
Note that n-step returns for n>1 involve future rewards and states that are not
available at the time of transition from t to t + 1. No real algorithm can use the n-step
return until after it has seen Rt+n and computed Vt+nγ1. The first time these are
available is t + n. The natural state-value learning algorithm for using n-step returns is
thus
Vt+n(St) .= Vt+nγ1(St)+ff × Gt:t+n γVt+nγ1(St) ∗ , 0 [t<T, (7.2)
while the values of all other states remain unchanged: Vt+n(s)=Vt+nγ1(s), for all s 6= St.
We call this algorithm n-step TD. Note that no changes at all are made during the first
n γ1 steps of each episode. To make up for that, an equal number of additional updates
are made at the end of the episode, after termination and before starting the next episode.
Complete pseudocode is given in the box on the next page.
Exercise 7.1 In Chapter 6 we noted that the Monte Carlo error can be written as the
sum of TD errors (6.6) if the value estimates don’t change from step to step. Show that
the n-step error used in (7.2) can also be written as a sum of TD errors (again if the
value estimates don’t change) generalizing the earlier result. ∗
Exercise 7.2 (programming) With an n-step method, the value estimates do change from
step to step, so an algorithm that used the sum of TD errors (see previous exercise) in
n-step TD for estimating V πvπ
Input: a policy π
Algorithm parameters: step size ff 2(0, 1], a positive integer n
Initialize V (s) arbitrarily, for all s 2S
All store and access operations (for St and Rt) can take their index mod n +1
Loop for each episode:
Initialize and store S0 6= terminal
T  1
Loop for t =0, 1, 2,... :
| If t<T,then:
| Take an action according to π(·|St)
| Observe and store the next reward as Rt+1 and the next state as St+1
| If St+1 is terminal, then T  t +1
| τ  t γn +1 (τ is the time whose state’s estimate is being updated)
| If τ γ0:
| G  Pmin(τ +n,T ) i=τ +1 γiγτ γ1Ri
| If τ + n<T,then: G  G + γnV (Sτ +n)(Gτ :τ +n)
| V (Sτ )  V (Sτ )+ff [G γV (Sτ )]
Until τ = T γ1
place of the error in (7.2) would actually be a slightly different algorithm. Would it be a
better algorithm or a worse one? Devise and program a small experiment to answer this
question empirically. ∗
The n-step return uses the value function Vt+nγ1 to correct for the missing rewards
beyond Rt+n. An important property of n-step returns is that their expectation is
guaranteed to be a better estimate of vπ than Vt+nγ1 is, in a worst-state sense. That is,
the worst error of the expected n-step return is guaranteed to be less than or equal to γn
times the worst error under Vt+nγ1:
max
s
γγγEπ[Gt:t+n|St = s] γvπ (s) γγγ [ γn max s γγγVt+nγ1(s) γvπ (s) γγγ, (7.3)
for all n γ1. This is called the error reduction property of n-step returns. Because of the
error reduction property, one can show formally that all n-step TD methods converge to
the correct predictions under appropriate technical conditions. The n-step TD methods
thus form a family of sound methods, with one-step TD methods and Monte Carlo
methods as extreme members.
Example 7.1: n-step TD Methods on the Random Walk Consider using n-step
TD methods on the 5-state random walk task described in Example 6.2 (page 125).
Suppose the first episode progressed directly from the center state, C, to the right,
through D and E, and then terminated on the right with a return of 1. Recall that the
estimated values of all the states started at an intermediate value, V (s)=0.5. As a result
of this experience, a one-step method would change only the estimate for the last state,
V (E), which would be incremented toward 1, the observed return. A two-step method,
on the other hand, would increment the values of the two states preceding termination:
V (D) and V (E) both would be incremented toward 1. A three-step method, or any n-step
method for n>2, would increment the values of all three of the visited states toward 1,
all by the same amount.
Which value of n is better? Figure 7.2 shows the results of a simple empirical test for
a larger random walk process, with 19 states instead of 5 (and with a γ1 outcome on the
left, all values initialized to 0), which we use as a running example in this chapter. Results
are shown for n-step TD methods with a range of values for n and ff. The performance
measure for each parameter setting, shown on the vertical axis, is the square-root of
the average squared error between the predictions at the end of the episode for the 19
states and their true values, then averaged over the first 10 episodes and 100 repetitions
of the whole experiment (the same sets of walks were used for all parameter settings).
Note that methods with an intermediate value of n worked best. This illustrates how
the generalization of TD and Monte Carlo methods to n-step methods can potentially
perform better than either of the two extreme methods.
ff
Average
RMS error
over 19 states
and first 10 
episodes n=1
n=2
n=4n=8
n=16
n=32
n=32n=64128512
2560.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
Figure 7.2: Performance of n-step TD methods as a function of ff, for various values of n,on
a 19-state random walk task (Example 7.1).
Exercise 7.3 Why do you think a larger random walk task (19 states instead of 5) was
used in the examples of this chapter? Would a smaller walk have shifted the advantage
to a different value of n? How about the change in left-side outcome from 0 to γ1 made
in the larger walk? Do you think that made any difference in the best value of n? ∗
7.2 n-step Sarsa
How can n-step methods be used not just for prediction, but for control? In this section
we show how n-step methods can be combined with Sarsa in a straightforward way to
produce an on-policy TD control method. The n-step version of Sarsa we call n-step
Sarsa, and the original version presented in the previous chapter we henceforth call
one-step Sarsa, or Sarsa(0).
The main idea is to simply switch states for actions (state–action pairs) and then use
an "-greedy policy. The backup diagrams for n-step Sarsa (shown in Figure 7.3), like
those of n-step TD (Figure 7.1), are strings of alternating states and actions, except that
the Sarsa ones all start and end with an action rather a state. We redefine n-step returns
(update targets) in terms of estimated action values:
Gt:t+n
.= Rt+1 +γRt+2 +···+γnγ1Rt+n +γnQt+nγ1(St+n,At+n),nγ1, 0 [t<Tγn,
(7.4)
with Gt:t+n
.= Gt if t + n γT . The natural algorithm is then
Qt+n(St,At) .= Qt+nγ1(St,At)+ff [Gt:t+n γQt+nγ1(St,At)] , 0 [t<T, (7.5)
while the values of all other states remain unchanged: Qt+n(s, a)=Qt+nγ1(s, a), for all
s, a such that s 6= St or a 6= At. This is the algorithm we call n-step Sarsa.Pseudocode
is shown in the box on the next page, and an example of why it can speed up learning
compared to one-step methods is given in Figure 7.4.
1-step Sarsa
aka Sarsa(0) 2-step Sarsa 3-step Sarsa n-step Sarsa
∞-step Sarsa
aka Monte Carlo
n-step 
Expected Sarsa
Figure 7.3: The backup diagrams for the spectrum of n-step methods for state–action values.
They range from the one-step update of Sarsa(0) to the up-until-termination update of the
Monte Carlo method. In between are the n-step updates, based on n steps of real rewards and
the estimated value of the nth next state–action pair, all appropriately discounted. On the far
right is the backup diagram for n-step Expected Sarsa.
n-step Sarsa for estimating Q πq∗ or qπ
Initialize Q(s, a) arbitrarily, for all s 2S,a 2A
Initialize π to be "-greedy with respect to Q, or to a fixed given policy
Algorithm parameters: step size ff 2(0, 1], small ">0, a positive integer n
All store and access operations (for St, At, and Rt) can take their index mod n +1
Loop for each episode:
Initialize and store S0 6= terminal
Select and store an action A0 ∼π(·|S0)
T  1
Loop for t =0, 1, 2,... :
| If t<T,then:
| Take action At
| Observe and store the next reward as Rt+1 and the next state as St+1
| If St+1 is terminal, then:
| T  t +1
| else:
| Select and store an action At+1 ∼π(·|St+1)
| τ  t γn +1 (τ is the time whose estimate is being updated)
| If τ γ0:
| G  Pmin(τ +n,T ) i=τ +1 γiγτ γ1Ri
| If τ + n<T,thenG  G + γnQ(Sτ +n,Aτ +n)(Gτ :τ +n)
| Q(Sτ ,Aτ )  Q(Sτ ,Aτ )+ff [G γQ(Sτ ,Aτ )]
| If π is being learned, then ensure that π(·|Sτ )is"-greedy wrt Q
Until τ = T γ1
Path taken
Action values increased
by one-step Sarsa
Action values increased
 by 10-step Sarsa
G G G
Figure 7.4: Gridworld example of the speedup of policy learning due to the use of n-step
methods. The first panel shows the path taken by an agent in a single episode, ending at a
location of high reward, marked by the G. In this example the values were all initially 0, and all
rewards were zero except for a positive reward at G. The arrows in the other two panels show
which action values were strengthened as a result of this path by one-step and n-step Sarsa
methods. The one-step method strengthens only the last action of the sequence of actions that
led to the high reward, whereas the n-step method strengthens the last n actions of the sequence,
so that much more is learned from the one episode.
Exercise 7.4 Prove that the n-step return of Sarsa (7.4) can be written exactly in terms
of a novel TD error, as
Gt:t+n = Qtγ1(St,At)+
min(t+n,T )γ1X
k=t
γkγt [Rk+1 + γQk(Sk+1,Ak+1) γQkγ1(Sk,Ak)] .
(7.6)
∗
What about Expected Sarsa? The backup diagram for the n-step version of Expected
Sarsa is shown on the far right in Figure 7.3. It consists of a linear string of sample
actions and states, just as in n-step Sarsa, except that its last element is a branch over
all action possibilities weighted, as always, by their probability under π. This algorithm
can be described by the same equation as n-step Sarsa (above) except with the n-step
return redefined as
Gt:t+n
.= Rt+1 + ···+ γnγ1Rt+n + γn  ̄Vt+nγ1(St+n),t+ n<T, (7.7)
(with Gt:t+n
.= Gt for t + n γT )where  ̄Vt(s)istheexpected approximate value of state s,
using the estimated action values at time t, under the target policy:
 ̄Vt(s) .= X
a
π(a|s)Qt(s, a), for all s 2S. (7.8)
Expected approximate values are used in developing many of the action-value methods
in the rest of this book. If s is terminal, then its expected approximate value is defined
to be 0.
7.3 n-step Off-policy Learning
Recall that off-policy learning is learning the value function for one policy, π,while
following another policy, b.Often,π is the greedy policy for the current action-value-
function estimate, and b is a more exploratory policy, perhaps "-greedy. In order to
use the data from b we must take into account the difference between the two policies,
using their relative probability of taking the actions that were taken (see Section 5.5). In
n-step methods, returns are constructed over n steps, so we are interested in the relative
probability of just those n actions. For example, to make a simple off-policy version of
n-step TD, the update for time t (actually made at time t + n) can simply be weighted
by ⊂t:t+nγ1:
Vt+n(St) .= Vt+nγ1(St)+ff⊂t:t+nγ1 [Gt:t+n γVt+nγ1(St)] , 0 [t<T, (7.9)
where ⊂t:t+nγ1, called the importance sampling ratio, is the relative probability under
the two policies of taking the n actions from At to At+nγ1 (cf. Eq. 5.3):
⊂t:h
.=
min(h,T γ1)Y
k=t
π(Ak|Sk)
b(Ak|Sk) . (7.10)
For example, if any one of the actions would never be taken by π (i.e., π(Ak|Sk) = 0) then
the n-step return should be given zero weight and be totally ignored. On the other hand,
if by chance an action is taken that π would take with much greater probability than b
does, then this will increase the weight that would otherwise be given to the return. This
makes sense because that action is characteristic of π (and therefore we want to learn
about it) but is selected only rarely by b and thus rarely appears in the data. To make
up for this we have to over-weight it when it does occur. Note that if the two policies
are actually the same (the on-policy case) then the importance sampling ratio is always
1. Thus our new update (7.9) generalizes and can completely replace our earlier n-step
TD update. Similarly, our previous n-step Sarsa update can be completely replaced by a
simple off-policy form:
Qt+n(St,At) .= Qt+nγ1(St,At)+ff⊂t+1:t+n [Gt:t+n γQt+nγ1(St,At)] , (7.11)
for 0 [t<T. Note that the importance sampling ratio here starts and ends one step
later than for n-step TD (7.9). This is because here we are updating a state–action
pair. We do not have to care how likely we were to select the action; now that we have
selected it we want to learn fully from what happens, with importance sampling only for
subsequent actions. Pseudocode for the full algorithm is shown in the box below.
Off-policy n-step Sarsa for estimating Q πq∗ or qπ
Input: an arbitrary behavior policy b such that b(a|s) > 0, for all s 2S,a 2A
Initialize Q(s, a) arbitrarily, for all s 2S,a 2A
Initialize π to be greedy with respect to Q,orasafixedgivenpolicy
Algorithm parameters: step size ff 2(0, 1], a positive integer n
All store and access operations (for St, At,andRt)cantaketheirindexmodn +1
Loop for each episode:
Initialize and store S0 6= terminal
Select and store an action A0 ∼b(·|S0)
T  1
Loop for t =0, 1, 2,... :
| If t<T,then:
| Take action At
| Observe and store the next reward as Rt+1 and the next state as St+1
| If St+1 is terminal, then:
| T  t +1
| else:
| Select and store an action At+1 ∼b(·|St+1)
| τ  t γn +1 (τ is the time whose estimate is being updated)
| If τ γ0:
| ⊂  Qmin(τ +n,T γ1) i=τ +1 π(Ai |Si ) b(Ai |Si ) (⊂τ +1:τ +n)
| G  Pmin(τ +n,T ) i=τ +1 γiγτ γ1Ri
| If τ + n<T,then: G  G + γnQ(Sτ +n,Aτ +n)(Gτ :τ +n)
| Q(Sτ ,Aτ )  Q(Sτ ,Aτ )+ff⊂ [G γQ(Sτ ,Aτ )]
| If π is being learned, then ensure that π(·|Sτ ) is greedy wrt Q
Until τ = T γ1
The off-policy version of n-step Expected Sarsa would use the same update as above
for n-step Sarsa except that the importance sampling ratio would have one less factor in
it. That is, the above equation would use ⊂t+1:t+nγ1 instead of ⊂t+1:t+n, and of course
it would use the Expected Sarsa version of the n-step return (7.7). This is because in
Expected Sarsa all possible actions are taken into account in the last state; the one
actually taken has no effect and does not have to be corrected for.
#### 7.4 *Per-decision Methods with Control Variates

The multi-step off-policy methods presented in the previous section are simple and
conceptually clear, but are probably not the most eγcient. A more sophisticated approach
would use per-decision importance sampling ideas such as were introduced in Section 5.9.
To understand this approach, first note that the ordinary n-step return (7.1), like all
returns, can be written recursively. For the n steps ending at horizon h,then-step return
can be written
Gt:h = Rt+1 + γGt+1:h,t<h<T, (7.12)
where Gh:h
.= Vhγ1(Sh). (Recall that this return is used at time h, previously denoted
t + n.) Now consider the effect of following a behavior policy b that is not the same
as the target policy π. All of the resulting experience, including the first reward Rt+1
and the next state St+1, must be weighted by the importance sampling ratio for time t,
⊂t = π(At |St ) b(At |St ) . One might be tempted to simply weight the righthand side of the above
equation, but one can do better. Suppose the action at time t would never be selected by
π, so that ⊂t is zero. Then a simple weighting would result in the n-step return being
zero, which could result in high variance when it was used as a target. Instead, in this
more sophisticated approach, one uses an alternate, off-policy definition of the n-step
return ending at horizon h, as
Gt:h
.= ⊂t (Rt+1 + γGt+1:h)+(1γ⊂t)Vhγ1(St),t<h<T, (7.13)
where again Gh:h
.= Vhγ1(Sh). In this approach, if ⊂t is zero, then instead of the target
being zero and causing the estimate to shrink, the target is the same as the estimate and
causes no change. The importance sampling ratio being zero means we should ignore the
sample, so leaving the estimate unchanged seems appropriate. The second, additional
term in (7.13) is called a control variate (for obscure reasons). Notice that the control
variate does not change the expected update; the importance sampling ratio has expected
value one (Section 5.9) and is uncorrelated with the estimate, so the expected value
of the control variate is zero. Also note that the off-policy definition (7.13) is a strict
generalization of the earlier on-policy definition of the n-step return (7.1), as the two are
identical in the on-policy case, in which ⊂t is always 1.
For a conventional n-step method, the learning rule to use in conjunction with (7.13)
is the n-step TD update (7.2), which has no explicit importance sampling ratios other
than those embedded in the return.
Exercise 7.5 Write the pseudocode for the off-policy state-value prediction algorithm
described above. ∗
For action values, the off-policy definition of the n-step return is a little different
because the first action does not play a role in the importance sampling. That first action
is the one being learned; it does not matter if it was unlikely or even impossible under the
target policy—it has been taken and now full unit weight must be given to the reward
and state that follows it. Importance sampling will apply only to the actions that follow
it.
First note that for action values the n-step on-policy return ending at horizon h,
expectation form (7.7), can be written recursively just as in (7.12), except that for action
values the recursion ends with Gh:h
.=  ̄Vhγ1(Sh) as in (7.8). An off-policy form with
control variates is
Gt:h
.= Rt+1 + γ ( ⊂t+1Gt+1:h +  ̄Vhγ1(St+1) γ⊂t+1Qhγ1(St+1,At+1) ) ,
= Rt+1 + γ⊂t+1
(
Gt+1:h γQhγ1(St+1,At+1)
)
+ γ  ̄Vhγ1(St+1),t<h[T.
(7.14)
If h<T, then the recursion ends with Gh:h
.= Qhγ1(Sh,Ah), whereas, if h γ T ,
the recursion ends with and GT γ1:h
.= RT . The resultant prediction algorithm (after
combining with (7.5)) is analogous to Expected Sarsa.
Exercise 7.6 Prove that the control variate in the above equations does not change the
expected value of the return. ∗
∗Exercise 7.7 Write the pseudocode for the off-policy action-value prediction algorithm
described immediately above. Pay particular attention to the termination conditions for
the recursion upon hitting the horizon or the end of episode. ∗
Exercise 7.8 Show that the general (off-policy) version of the n-step return (7.13) can
still be written exactly and compactly as the sum of state-based TD errors (6.5) if the
approximate state value function does not change. ∗
Exercise 7.9 Repeat the above exercise for the action version of the off-policy n-step
return (7.14) and the Expected Sarsa TD error (the quantity in brackets in Equation 6.9).
∗
Exercise 7.10 (programming) Devise a small off-policy prediction problem and use it to
show that the off-policy learning algorithm using (7.13) and (7.2) is more data eγcient
than the simpler algorithm using (7.1) and (7.9). ∗
The importance sampling that we have used in this section, the previous section, and
in Chapter 5, enables sound off-policy learning, but also results in high variance updates,
forcing the use of a small step-size parameter and thereby causing learning to be slow. It
is probably inevitable that off-policy training is slower than on-policy training—after all,
the data is less relevant to what is being learned. However, it is probably also true that
these methods can be improved on. The control variates are one way of reducing the
variance. Another is to rapidly adapt the step sizes to the observed variance, as in the
Autostep method (Mahmood, Sutton, Degris and Pilarski, 2012). Yet another promising
approach is the invariant updates of Karampatziakis and Langford (2010) as extended
to TD by Tian (in preparation). The usage technique of Mahmood (2017; Mahmood
and Sutton, 2015) may also be part of the solution. In the next section we consider an
off-policy learning method that does not use importance sampling.
#### 7.5 Off-policy Learning Without Importance Sampling:

The n-step Tree Backup Algorithm
Is off-policy learning possible without importance sampling? Q-learning and Expected
Sarsa from Chapter 6 do this for the one-step case, but is there a corresponding multi-step
algorithm? In this section we present just such an n-step method, called the tree-backup
algorithm.
St,At
At+1
Rt+1
St+1
St+2
Rt+2
At+2
Rt+3
St+3
the 3-step
tree-backup
update
The idea of the algorithm is suggested by the 3-step tree-backup backup
diagram shown to the right. Down the central spine and labeled in the
diagram are three sample states and rewards, and two sample actions.
These are the random variables representing the events occurring after the
initial state–action pair St,At. Hanging off to the sides of each state are
the actions that were not selected. (For the last state, all the actions are
considered to have not (yet) been selected.) Because we have no sample
data for the unselected actions, we bootstrap and use the estimates of
their values in forming the target for the update. This slightly extends the
idea of a backup diagram. So far we have always updated the estimated
value of the node at the top of the diagram toward a target combining
the rewards along the way (appropriately discounted) and the estimated
values of the nodes at the bottom. In the tree-backup update, the target
includes all these things plus the estimated values of the dangling action
nodes hanging off the sides, at all levels. This is why it is called a tree-
backup update; it is an update from the entire tree of estimated action
values.
More precisely, the update is from the estimated action values of the
leaf nodes of the tree. The action nodes in the interior, corresponding to
the actual actions taken, do not participate. Each leaf node contributes to the target
with a weight proportional to its probability of occurring under the target policy π.Thus
each first-level action a contributes with a weight of π(a|St+1), except that the action
actually taken, At+1, does not contribute at all. Its probability, π(At+1|St+1), is used
to weight all the second-level action values. Thus, each non-selected second-level action
a0 contributes with weight π(At+1|St+1)π(a0|St+2). Each third-level action contributes
with weight π(At+1|St+1)π(At+2|St+2)π(a00|St+3), and so on. It is as if each arrow to an
action node in the diagram is weighted by the action’s probability of being selected under
the target policy and, if there is a tree below the action, then that weight applies to all
the leaf nodes in the tree.
We can think of the 3-step tree-backup update as consisting of 6 half-steps, alternating
between sample half-steps from an action to a subsequent state, and expected half-steps
considering from that state all possible actions with their probabilities of occurring under
the policy.
Now let us develop the detailed equations for the n-step tree-backup algorithm. The
one-step return (target) is the same as that of Expected Sarsa,
Gt:t+1
.= Rt+1 + γ X
a
π(a|St+1)Qt(St+1,a), (7.15)
for t<Tγ1, and the two-step tree-backup return is
Gt:t+2
.= Rt+1 + γ X
a6=At+1
π(a|St+1)Qt+1(St+1,a)
+ γπ(At+1|St+1)
(
Rt+2 + γ
X
a
π(a|St+2)Qt+1(St+2,a)
)
= Rt+1 + γ
X
a6=At+1
π(a|St+1)Qt+1(St+1,a)+γπ(At+1|St+1)Gt+1:t+2,
for t<Tγ2. The latter form suggests the general recursive definition of the tree-backup
n-step return:
Gt:t+n
.= Rt+1 + γ X
a6=At+1
π(a|St+1)Qt+nγ1(St+1,a)+γπ(At+1|St+1)Gt+1:t+n, (7.16)
for t<Tγ1,n γ2, with the n = 1 case handled by (7.15) except for GT γ1:t+n
.= RT .
This target is then used with the usual action-value update rule from n-step Sarsa:
Qt+n(St,At) .= Qt+nγ1(St,At)+ff [Gt:t+n γQt+nγ1(St,At)] ,
for 0 [ t<T, while the values of all other state–action pairs remain unchanged:
Qt+n(s, a)=Qt+nγ1(s, a), for all s, a such that s 6= St or a 6= At. Pseudocode for this
algorithm is shown in the box on the next page.
Exercise 7.11 Show that if the approximate action values are unchanging, then the
tree-backup return (7.16) can be written as a sum of expectation-based TD errors:
Gt:t+n = Q(St,At)+
min(t+nγ1,T γ1)X
k=t
γk
kY
i=t+1
γπ(Ai|Si),
where γt
.= Rt+1 + γ  ̄Vt(St+1) γQ(St,At) and  ̄Vt is given by (7.8). ∗
n-step Tree Backup for estimating Q πq∗ or qπ
Initialize Q(s, a) arbitrarily, for all s 2S,a 2A
Initialize π to be greedy with respect to Q, or as a fixed given policy
Algorithm parameters: step size ff 2(0, 1], a positive integer n
All store and access operations can take their index mod n +1
Loop for each episode:
Initialize and store S0 6= terminal
Choose an action A0 arbitrarily as a function of S0; Store A0
T  1
Loop for t =0, 1, 2,... :
| If t<T:
| Take action At; observe and store the next reward and state as Rt+1,St+1
| If St+1 is terminal:
| T  t +1
| else:
| Choose an action At+1 arbitrarily as a function of St+1; Store At+1
| τ  t +1γn (τ is the time whose estimate is being updated)
| If τ γ0:
| If t +1γT :
| G  RT
| else
| G  Rt+1 + γ P a π(a|St+1)Q(St+1,a)
| Loop for k =min(t, T γ1) down through τ + 1:
| G  Rk + γ P a6=Ak π(a|Sk)Q(Sk,a)+γπ(Ak|Sk)G
| Q(Sτ ,Aτ )  Q(Sτ ,Aτ )+ff [G γQ(Sτ ,Aτ )]
| If π is being learned, then ensure that π(·|Sτ ) is greedy wrt Q
Until τ = T γ1
#### 7.6 *A Unifying Algorithm: n-step Q(γ)

So far in this chapter we have considered three different kinds of action-value algorithms,
corresponding to the first three backup diagrams shown in Figure 7.5. n-step Sarsa has
all sample transitions, the tree-backup algorithm has all state-to-action transitions fully
branched without sampling, and n-step Expected Sarsa has all sample transitions except
for the last state-to-action one, which is fully branched with an expected value. To what
extent can these algorithms be unified?
One idea for unification is suggested by the fourth backup diagram in Figure 7.5. This
is the idea that one might decide on a step-by-step basis whether one wanted to take the
action as a sample, as in Sarsa, or consider the expectation over all actions instead, as in
the tree-backup update. Then, if one chose always to sample, one would obtain Sarsa,
whereas if one chose never to sample, one would get the tree-backup algorithm. Expected
Sarsa would be the case where one chose to sample for all steps except for the last one.
⊂
⊂
⊂
⊂
⊂
⊂
⊂
⊂
⊂
γ=1
γ=0
γ=1
γ=0
4-step
Sarsa
4-step
Tree backup
4-step
Expected Sarsa
4-step
 Q(γ)
Figure 7.5: The backup diagrams of the three kinds of n-step action-value updates considered
so far in this chapter (4-step case) plus the backup diagram of a fourth kind of update that unifies
them all. The label ‘⊂’ indicates half transitions on which importance sampling is required in the
off-policy case. The fourth kind of update unifies all the others by choosing on a state-by-state
basis whether to sample (γt =1)ornot(γt =0).
And of course there would be many other possibilities, as suggested by the last diagram
in the figure. To increase the possibilities even further we can consider a continuous
variation between sampling and expectation. Let γt 2[0, 1] denote the degree of sampling
on step t,withγ = 1 denoting full sampling and γ = 0 denoting a pure expectation with
no sampling. The random variable γt might be set as a function of the state, action, or
state–action pair at time t. We call this proposed new algorithm n-step Q(γ).
Now let us develop the equations of n-step Q(γ). First we write the tree-backup
n-step return (7.16) in terms of the horizon h = t + n and then in terms of the expected
approximate value  ̄V (7.8):
Gt:h = Rt+1 + γ
X
a6=At+1
π(a|St+1)Qhγ1(St+1,a)+γπ(At+1|St+1)Gt+1:h
= Rt+1 + γ  ̄Vhγ1(St+1) γγπ(At+1|St+1)Qhγ1(St+1,At+1)+γπ(At+1|St+1)Gt+1:h
= Rt+1 + γπ(At+1|St+1)
(
Gt+1:h γQhγ1(St+1,At+1)
)
+ γ  ̄Vhγ1(St+1),
after which it is exactly like the n-step return for Sarsa with control variates (7.14) except
with the action probability π(At+1|St+1) substituted for the importance-sampling ratio
⊂t+1. For Q(γ), we slide linearly between these two cases:
Gt:h
.= Rt+1 + γ ( γt+1⊂t+1 +(1γγt+1)π(At+1|St+1) )( Gt+1:h γQhγ1(St+1,At+1) )
+ γ  ̄Vhγ1(St+1), (7.17)
for t<h[ T . The recursion ends with Gh:h
.= Qhγ1(Sh,Ah)ifh<T, or with
GT γ1:T
.= RT if h = T . Then we use the earlier update for n-step Sarsa without
importance-sampling ratios (7.5) instead of (7.11), because now the ratios are incorporated
in the n-step return. A complete algorithm is given in the box.
Off-policy n-step Q(γ) for estimating Q πq∗ or qπ
Input: an arbitrary behavior policy b such that b(a|s) > 0, for all s 2S,a 2A
Initialize Q(s, a) arbitrarily, for all s 2S,a 2A
Initialize π to be greedy with respect to Q, or else it is a fixed given policy
Algorithm parameters: step size ff 2(0, 1], a positive integer n
All store and access operations can take their index mod n +1
Loop for each episode:
Initialize and store S0 6= terminal
Choose and store an action A0 ∼b(·|S0)
T  1
Loop for t =0, 1, 2,... :
| If t<T:
| Take action At; observe and store the next reward and state as Rt+1,St+1
| If St+1 is terminal:
| T  t +1
| else:
| Choose and store an action At+1 ∼b(·|St+1)
| Select and store γt+1
| Store π(At+1|St+1) b(At+1|St+1) as ⊂t+1
| τ  t γn +1 (τ is the time whose estimate is being updated)
| If τ γ0:
| If t +1<T:
| G  Q(St+1,At+1)
| Loop for k =min(t +1,T) down through τ + 1:
| if k = T :
| G  RT
| else:
|  ̄V  P a π(a|Sk)Q(Sk,a)
| G  Rk + γ
γ
γk⊂k +(1γγk)π(Ak|Sk)
γγ
G γQ(Sk,Ak)
γ
+ γ  ̄V
| Q(Sτ ,Aτ )  Q(Sτ ,Aτ )+ff [G γQ(Sτ ,Aτ )]
| If π is being learned, then ensure that π(·|Sτ ) is greedy wrt Q
Until τ = T γ1
#### 7.7 Summary

In this chapter we have developed a range of temporal-difference learning methods that lie
in between the one-step TD methods of the previous chapter and the Monte Carlo methods
of the chapter before. Methods that involve an intermediate amount of bootstrapping
are important because they will typically perform better than either extreme.
⊂
⊂
γ=1
γ=0
γ=1
γ=0
4-step
 Q(γ)
⊂
⊂
⊂
⊂
4-step
TD
Our focus in this chapter has been on n-step methods, which
look ahead to the next n rewards, states, and actions. The two
4-step backup diagrams to the right together summarize most of the
methods introduced. The state-value update shown is for n-step
TD with importance sampling, and the action-value update is for
n-step Q(γ), which generalizes Expected Sarsa and Q-learning. All
n-step methods involve a delay of n time steps before updating,
as only then are all the required future events known. A further
drawback is that they involve more computation per time step
than previous methods. Compared to one-step methods, n-step
methods also require more memory to record the states, actions,
rewards, and sometimes other variables over the last n time steps.
Eventually, in Chapter 12, we will see how multi-step TD methods
can be implemented with minimal memory and computational
complexity using eligibility traces, but there will always be some
additional computation beyond one-step methods. Such costs can
be well worth paying to escape the tyranny of the single time step.
Although n-step methods are more complex than those using
eligibility traces, they have the great benefit of being conceptually
clear. We have sought to take advantage of this by developing two
approaches to off-policy learning in the n-step case. One, based on
importance sampling is conceptually simple but can be of high variance. If the target and
behavior policies are very different it probably needs some new algorithmic ideas before
it can be eγcient and practical. The other, based on tree-backup updates, is the natural
extension of Q-learning to the multi-step case with stochastic target policies. It involves
no importance sampling but, again if the target and behavior policies are substantially
different, the bootstrapping may span only a few steps even if n is large.
Bibliographical and Historical Remarks
The notion of n-step returns is due to Watkins (1989), who also first discussed their error
reduction property. n-step algorithms were explored in the first edition of this book,
in which they were treated as of conceptual interest, but not feasible in practice. The
work of Cichosz (1995) and particularly van Seijen (2016) showed that they are actually
completely practical algorithms. Given this, and their conceptual clarity and simplicity,
we have chosen to highlight them here in the second edition. In particular, we now
postpone all discussion of the backward view and of eligibility traces until Chapter 12.
7.1–2 The results in the random walk examples were made for this text based on work
of Sutton (1988) and Singh and Sutton (1996). The use of backup diagrams to
describe these and other algorithms in this chapter is new.
7.3–5 The developments in these sections are based on the work of Precup, Sutton,
and Singh (2000), Precup, Sutton, and Dasgupta (2001), and Sutton, Mahmood,
Precup, and van Hasselt (2014).
The tree-backup algorithm is due to Precup, Sutton, and Singh (2000), but the
presentation of it here is new.
7.6 The Q(γ) algorithm is new to this text, but closely related algorithms have been
explored further by De Asis, Hernandez-Garcia, Holland, and Sutton (2017).

<!-- course-full-migration:rl-book:ch12 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 12 Eligibility Traces

Eligibility traces are one of the basic mechanisms of reinforcement learning. For example,
in the popular TD(γ) algorithm, the γ refers to the use of an eligibility trace. Almost any
temporal-difference (TD) method, such as Q-learning or Sarsa, can be combined with
eligibility traces to obtain a more general method that may learn more eγciently.
Eligibility traces unify and generalize TD and Monte Carlo methods. When TD
methods are augmented with eligibility traces, they produce a family of methods spanning
a spectrum that has Monte Carlo methods at one end (γ = 1) and one-step TD methods
at the other (γ = 0). In between are intermediate methods that are often better than
either extreme method. Eligibility traces also provide a way of implementing Monte Carlo
methods online and on continuing problems without episodes.
Of course, we have already seen one way of unifying TD and Monte Carlo methods: the
n-step TD methods of Chapter 7. What eligibility traces offer beyond these is an elegant
algorithmic mechanism with significant computational advantages. The mechanism is
a short-term memory vector, the eligibility trace zt 2Rd, that parallels the long-term
weight vector wt 2Rd. The rough idea is that when a component of wt participates in
producing an estimated value, then the corresponding component of zt is bumped up and
then begins to fade away. Learning will then occur in that component of wt if a nonzero
TD error occurs before the trace falls back to zero. The trace-decay parameter γ 2[0, 1]
determines the rate at which the trace falls.
The primary computational advantage of eligibility traces over n-step methods is that
only a single trace vector is required rather than a store of the last n feature vectors.
Learning also occurs continually and uniformly in time rather than being delayed and
then catching up at the end of the episode. In addition learning can occur and affect
behavior immediately after a state is encountered rather than being delayed n steps.
Eligibility traces illustrate that a learning algorithm can sometimes be implemented in
a different way to obtain computational advantages. Many algorithms are most naturally
formulated and understood as an update of a state’s value based on events that follow
that state over multiple future time steps. For example, Monte Carlo methods (Chapter 5)
update a state based on all the future rewards, and n-step TD methods (Chapter 7)
update based on the next n rewards and state n steps in the future. Such formulations,
based on looking forward from the updated state, are called forward views. Forward views
are always somewhat complex to implement because the update depends on later things
that are not available at the time. However, as we show in this chapter it is often possible
to achieve nearly the same updates—and sometimes exactly the same updates—with an
algorithm that uses the current TD error, looking backward to recently visited states
using an eligibility trace. These alternate ways of looking at and implementing learning
algorithms are called backward views. Backward views, transformations between forward
views and backward views, and equivalences between them, date back to the introduction
of temporal difference learning but have become much more powerful and sophisticated
since 2014. Here we present the basics of the modern view.
As usual, first we fully develop the ideas for state values and prediction, then extend
them to action values and control. We develop them first for the on-policy case then
extend them to off-policy learning. Our treatment pays special attention to the case of
linear function approximation, for which the results with eligibility traces are stronger.
All these results apply also to the tabular and state aggregation cases because these are
special cases of linear function approximation.
#### 12.1 The γ-return

In Chapter 7 we defined an n-step return as the sum of the first n rewards plus the
estimated value of the state reached in n steps, each appropriately discounted (7.1).The
general form of that equation, for any parameterized function approximator, is
Gt:t+n
.= Rt+1 + γRt+2 + ···+ γnγ1Rt+n + γn ^v(St+n,wt+nγ1), 0 [t [T γn, (12.1)
where ^v(s,w) is the approximate value of state s given weight vector w (Chapter 9), and
T is the time of episode termination, if any. We noted in Chapter 7 that each n-step
return, for n γ1, is a valid update target for a tabular learning update, just as it is for
an approximate SGD learning update such as (9.7).
Now we note that a valid update can be done not just toward any n-step return, but
toward any average of n-step returns for different ns. For example, an update can be
done toward a target that is half of a two-step return and half of a four-step return:
1
2 Gt:t+2 + 1 2 Gt:t+4. Any set of n-step returns can be averaged in this way, even an infinite
set, as long as the weights on the component returns are positive and sum to 1. The
composite return possesses an error reduction property similar to that of individual n-step
returns (7.3) and thus can be used to construct updates with guaranteed convergence
properties. Averaging produces a substantial new range of algorithms. For example, one
could average one-step and infinite-step returns to obtain another way of interrelating TD
and Monte Carlo methods. In principle, one could even average experience-based updates
with DP updates to get a simple combination of experience-based and model-based
methods (cf. Chapter 8).
An update that averages simpler component updates is called a compound update.The
backup diagram for a compound update consists of the backup diagrams for each of the
component updates with a horizontal line above them and the weighting fractions below.
1
2
1
2
For example, the compound update for the case mentioned at the start of
this section, mixing half of a two-step return and half of a four-step return,
has the diagram shown to the right. A compound update can only be done
when the longest of its component updates is complete. The update at the
right, for example, could only be done at time t + 4 for the estimate formed at
time t. In general one would like to limit the length of the longest component
update because of the corresponding delay in the updates.
The TD(γ) algorithm can be understood as one particular way of averaging
n-step updates. This average contains all the n-step updates, each weighted
proportionally to γnγ1 (where γ 2[0, 1)), and is normalized by a factor of
1 γγ to ensure that the weights sum to 1 (Figure 12.1). The resulting update
is toward a return, called the γ-return, defined in its state-based form by
Gγ t .=(1γγ)
1X
n=1
γnγ1Gt:t+n. (12.2)
Figure 12.2 further illustrates the weighting on the sequence of n-step returns in the
γ-return. The one-step return is given the largest weight, 1 γγ; the two-step return is
given the next largest weight, (1 γγ)γ; the three-step return is given the weight (1 γγ)γ2;
and so on. The weight fades by γ with each additional step. After a terminal state has
been reached, all subsequent n-step returns are equal to the conventional return, Gt.If
1γγ
(1γγ)γ
(1γγ)γ2
γTγtγ1
···
···
St
At
At+1
ATγ1
St+1Rt+1
STRT
···
St+2Rt+2
At+2
TD(γ)
X
=1
Figure 12.1: The backup diagram for TD(γ). If γ = 0, then the overall update reduces to its
first component, the one-step TD update, whereas if γ = 1, then the overall update reduces to
its last component, the Monte Carlo update.
1!"
weight given to
the 3-step return
decay by "
weight given to
actual, final return
t T
Time
Weight
total area = 1
is(1γγ)γ2
isγTγtγ1
Weighting
Figure 12.2: Weighting given in the γ-return to each of the n-step returns.
we want, we can separate these post-termination terms from the main sum, yielding
Gγ t =(1γγ)
T γtγ1X
n=1
γnγ1Gt:t+n + γT γtγ1Gt, (12.3)
as indicated in the figures. This equation makes it clearer what happens when γ = 1. In
this case the main sum goes to zero, and the remaining term reduces to the conventional
return. Thus, for γ = 1, updating according to the γ-return is a Monte Carlo algorithm.
On the other hand, if γ = 0, then the γ-return reduces to Gt:t+1, the one-step return.
Thus, for γ = 0, updating according to the γ-return is a one-step TD method.
Exercise 12.1 Just as the return can be written recursively in terms of the first reward and
itself one-step later (3.9), so can the γ-return. Derive the analogous recursive relationship
from (12.2) and (12.1). ∗
Exercise 12.2 The parameter γ characterizes how fast the exponential weighting in
Figure 12.2 falls off, and thus how far into the future the γ-return algorithm looks in
determining its update. But a rate factor such as γ is sometimes an awkward way of
characterizing the speed of the decay. For some purposes it is better to specify a time
constant, or half-life. What is the equation relating γ and the half-life, τγ,thetimeby
which the weighting sequence will have fallen to half of its initial value? ∗
We are now ready to define our first learning algorithm based on the γ-return: the
off-line γ-return algorithm. As an off-line algorithm, it makes no changes to the weight
vector during the episode. Then, at the end of the episode, a whole sequence of off-line
updates are made according to our usual semi-gradient rule, using the γ-return as the
target:
wt+1
.= wt + ff h Gγ t γ^v(St,wt) i r^v(St,wt),t=0,...,T γ1. (12.4)
The γ-return gives us an alternative way of moving smoothly between Monte Carlo
and one-step TD methods that can be compared with the n-step bootstrapping way
developed in Chapter 7. There we assessed effectiveness on a 19-state random walk task
(Example 7.1, page 144). Figure 12.3 shows the performance of the off-line γ-return
algorithm on this task alongside that of the n-step methods (repeated from Figure 7.2).
The experiment was just as described earlier except that for the γ-return algorithm we
varied γ instead of n. The performance measure used is the estimated root-mean-square
error between the correct and estimated values of each state measured at the end of
the episode, averaged over the first 10 episodes and the 19 states. Note that overall
performance of the off-line γ-return algorithms is comparable to that of the n-step
algorithms. In both cases we get best performance with an intermediate value of the
bootstrapping parameter, n for n-step methods and γ for the off-line γ-return algorithm.
n-step TD methods(from Chapter 7)
ff
Average
RMS error
over 19 states
and first 10 
episodes n=1
n=2
n=4n=8
n=16
n=32
n=32n=64128512
2560.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
0.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
Offline λ-return algorithm
ff
RMS error
at the end 
of the episode
over the first
10 episodes λ=0
λ=.4λ=.8 λ=.9
λ=.95
λ=.975
λ=.99
λ=1
λ=.95
-
Figure 12.3: 19-state Random walk results (Example 7.1): Performance of the off-line γ-return
algorithm alongside that of the n-step TD methods. In both case, intermediate values of the
bootstrapping parameter (γ or n) performed best. The results with the off-line γ-return algorithm
are slightly better at the best values of ff and γ,andathighff.
The approach that we have been taking so far is what we call the theoretical, or
forward, view of a learning algorithm. For each state visited, we look forward in time to
all the future rewards and decide how best to combine them. We might imagine ourselves
riding the stream of states, looking forward from each state to determine its update, as
suggested by Figure 12.4. After looking forward from and updating one state, we move
on to the next and never have to work with the preceding state again. Future states,
on the other hand, are viewed and processed repeatedly, once from each vantage point
preceding them.
Time
rt+3
rt+2
rt+1
rT
st+1
st+2
st+3
st
St+1
St
St+2
St+3Rt+3
Rt+2
Rt+1
RT
Figure 12.4: The forward view. We decide how to update each state by looking forward to
future rewards and states.
#### 12.2 TD(γ)

TD(γ) is one of the oldest and most widely used algorithms in reinforcement learning.
It was the first algorithm for which a formal relationship was shown between a more
theoretical forward view and a more computationally-congenial backward view using
eligibility traces. Here we will show empirically that it approximates the off-line γ-return
algorithm presented in the previous section.
TD(γ) improves over the off-line γ-return algorithm in three ways. First it updates
the weight vector on every step of an episode rather than only at the end, and thus
its estimates may be better sooner. Second, its computations are equally distributed
in time rather than all at the end of the episode. And third, it can be applied to
continuing problems rather than just to episodic problems. In this section we present the
semi-gradient version of TD(γ) with function approximation.
With function approximation, the eligibility trace is a vector zt 2Rd with the same
number of components as the weight vector wt. Whereas the weight vector is a long-term
memory, accumulating over the lifetime of the system, the eligibility trace is a short-term
memory, typically lasting less time than the length of an episode. Eligibility traces assist
in the learning process; their only consequence is that they affect the weight vector, and
then the weight vector determines the estimated value.
In TD(γ), the eligibility trace vector is initialized to zero at the beginning of the
episode, is incremented on each time step by the value gradient, and then fades away by
γγ:
zγ1
.= 0,
zt
.= γγztγ1 + r^v(St,wt), 0 [t [T, (12.5)
where γ is the discount rate and γ is the parameter introduced in the previous section,
which we henceforth call the trace-decay parameter. The eligibility trace keeps track
of which components of the weight vector have contributed, positively or negatively, to
recent state valuations, where “recent” is defined in terms of γγ. (Recall that in linear
function approximation, r^v(St,wt) is the feature vector, xt, in which case the eligibility
trace vector is just a sum of past, fading, input vectors.) The trace is said to indicate
the eligibility of each component of the weight vector for undergoing learning changes
should a reinforcing event occur. The reinforcing events we are concerned with are the
moment-by-moment one-step TD errors. The TD error for state-value prediction is
γt
.= Rt+1 + γ^v(St+1,wt) γ^v(St,wt). (12.6)
In TD(γ), the weight vector is updated on each step proportional to the scalar TD error
and the vector eligibility trace:
wt+1
.= wt + ffγt zt. (12.7)
Semi-gradient TD(γ) for estimating ^v πvπ
Input: the policy π to be evaluated
Input: a differentiable function ^v : S+ ×Rd !R such that ^v(terminal,·)=0
Algorithm parameters: step size ff>0, trace decay rate γ 2[0, 1]
Initialize value-function weights w arbitrarily (e.g., w = 0)
Loop for each episode:
Initialize S
z  0 (a d-dimensional vector)
Loop for each step of episode:
| Choose A ∼π(·|S)
| Take action A, observe R, S0
| z  γγz + r^v(S,w)
| γ  R + γ^v(S0,w) γ^v(S,w)
| w  w + ffγz
| S  S0
until S0 is terminal
!tet et et
et
Time
st
st+1
st-1
st-2
st-3
St
St+1
St-1
St-2
St-3
γtzt
zt
zt
zt
Figure 12.5: The backward or mechanistic view of TD(γ). Each update depends on the current
TD error combined with the current eligibility traces of past events.
TD(γ) is oriented backward in time. At each moment we look at the current TD error
and assign it backward to each prior state according to how much that state contributed
to the current eligibility trace at that time. We might imagine ourselves riding along the
stream of states, computing TD errors, and shouting them back to the previously visited
states, as suggested by Figure 12.5. Where the TD error and traces come together, we
get the update given by (12.7), changing the values of those past states for when they
occur again in the future.
To better understand the backward view of TD(γ), consider what happens at various
values of γ.Ifγ = 0, then by (12.5) the trace at t is exactly the value gradient
corresponding to St.ThustheTD(γ) update (12.7) reduces to the one-step semi-gradient
TD update treated in Chapter 9 (and, in the tabular case, to the simple TD rule (6.2)).
This is why that algorithm was called TD(0). In terms of Figure 12.5, TD(0) is the
case in which only the one state preceding the current one is updated by the TD error
(other states may have their value estimates changed by generalization due to function
approximation). For larger values of γ,butstillγ<1, more of the preceding states are
updated, but each more temporally distant state is updated less because the corresponding
eligibility trace is smaller, as suggested by the figure. We say that the earlier states are
given less credit for the TD error.
If γ = 1, then the credit given to earlier states falls only by γ per step. This turns out
to be just the right thing to do to achieve Monte Carlo behavior. For example, remember
that the TD error, γt, includes an undiscounted term of Rt+1. In passing this back k
steps it needs to be discounted, like any reward in a return, by γk, which is just what
the falling eligibility trace achieves. If γ = 1 and γ = 1, then the eligibility traces do not
decay at all with time. In this case the method behaves like a Monte Carlo method for
an undiscounted, episodic task. If γ = 1, the algorithm is also known as TD(1).
TD(1) is a way of implementing Monte Carlo algorithms that is more general than those
presented earlier and that significantly increases their range of applicability. Whereas
the earlier Monte Carlo methods were limited to episodic tasks, TD(1) can be applied to
discounted continuing tasks as well. Moreover, TD(1) can be performed incrementally
and online. One disadvantage of Monte Carlo methods is that they learn nothing from
an episode until it is over. For example, if a Monte Carlo control method takes an action
that produces a very poor reward but does not end the episode, then the agent’s tendency
to repeat the action will be undiminished during the episode. Online TD(1), on the other
hand, learns in an n-step TD way from the incomplete ongoing episode, where the n
steps are all the way up to the current step. If something unusually good or bad happens
during an episode, control methods based on TD(1) can learn immediately and alter their
behavior on that same episode.
It is revealing to revisit the 19-state random walk example (Example 7.1) to see how
well TD(γ) does in approximating the off-line γ-return algorithm. The results for both
algorithms are shown in Figure 12.6. For each γ value, if ff is selected optimally for it (or
smaller), then the two algorithms perform virtually identically. If ff is chosen larger than
is optimal, however, then the γ-return algorithm is only a little worse whereas TD(γ)
is much worse and may even be unstable. This is not catastrophic for TD(γ) on this
problem, as these higher parameter values are not what one would want to use anyway,
but for other problems it can be a significant weakness.
Offline λ-return algorithm(from the previous section)
ff
λ=0
λ=.4
λ=.8
λ=.9
λ=.95.975.991
TD(λ)
ff
λ=.8
λ=.9
RMS error
at the end 
of the episode
over the first
10 episodes
0.40.20 0.80.6 1
λ=0
λ=.4λ=.8 λ=.9
λ=.95
λ=.975
λ=.99
λ=1
λ=.95
0.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
-
Figure 12.6: 19-state Random walk results (Example 7.1): Performance of TD(γ)alongside
that of the off-line γ-return algorithm. The two algorithms performed virtually identically at
low (less than optimal) ff values, but TD(γ) was worse at high ff values.
Linear TD(γ) has been proved to converge in the on-policy case if the step-size
parameter is reduced over time according to the usual conditions (2.7). Just as discussed
in Section 9.4, convergence is not to the minimum-error weight vector, but to a nearby
weight vector that depends on γ. The bound on solution quality presented in that section
(9.14) can now be generalized to apply for any γ. For the continuing discounted case,
VE(w1) [ 1 γγγ 1 γγ min w VE(w). (12.8)
That is, the asymptotic error is no more than 1γγγ 1γγ times the smallest possible error. As
γ approaches 1, the bound approaches the minimum error (and it is loosest at γ = 0).
In practice, however, γ = 1 is often the poorest choice, as will be illustrated later in
Figure 12.14.
Exercise 12.3 Some insight into how TD(γ) can closely approximate the off-line γ-return
algorithm can be gained by seeing that the latter’s error term (in brackets in (12.4)) can
be written as the sum of TD errors (12.6) for a single fixed w. Show this, following the
pattern of (6.6), and using the recursive relationship for the γ-return you obtained in
Exercise 12.1. ∗
Exercise 12.4 Use your result from the preceding exercise to show that, if the weight
updates over an episode were computed on each step but not actually used to change the
weights (w remained fixed), then the sum of TD(γ)’s weight updates would be the same
as the sum of the off-line γ-return algorithm’s updates. ∗
12.3 n-step Truncated γ-return Methods
The off-line γ-return algorithm is an important ideal, but it is of limited utility because
it uses the γ-return (12.2), which is not known until the end of the episode. In the
continuing case, the γ-return is technically never known, as it depends on n-step returns
for arbitrarily large n, and thus on rewards arbitrarily far in the future. However, the
dependence becomes weaker for longer-delayed rewards, falling by γγ for each step of
delay. A natural approximation, then, would be to truncate the sequence after some
number of steps. Our existing notion of n-step returns provides a natural way to do this
in which the missing rewards are replaced with estimated values.
In general, we define the truncated γ-return for time t, given data only up to some
later horizon, h, as
Gγ t:h .=(1γγ)
hγtγ1X
n=1
γnγ1Gt:t+n + γhγtγ1Gt:h, 0 [t<h[T. (12.9)
If you compare this equation with the γ-return (12.3), it is clear that the horizon h is
playing the same role as was previously played by T , the time of termination. Whereas
in the γ-return there is a residual weight given to the conventional return Gt,hereitis
given to the longest available n-step return, Gt:h (Figure 12.2).
The truncated γ-return immediately gives rise to a family of n-step γ-return algorithms
similar to the n-step methods of Chapter 7. In all of these algorithms, updates are
delayed by n steps and only take into account the first n rewards, but now all the k-step
returns are included for 1 [k [n (whereas the earlier n-step algorithms used only the
n-step return), weighted geometrically as in Figure 12.2. In the state-value case, this
family of algorithms is known as Truncated TD(γ), or TTD(γ). The compound backup
diagram, shown in Figure 12.7, is similar to that for TD(γ) (Figure 12.1) except that the
longest component update is at most n steps rather than always going all the way to the
1γγ
(1γγ)γ
(1γγ)γ2 γTγtγ1
or,
if t + nγT···
···
···
γnγ1
St
At
At+1
ATγ1
St+nRt+n
St+1Rt+1
STRT
At+nγ1
n-step truncated TD(γ)
Figure 12.7: The backup diagram for Truncated TD(γ).
end of the episode. TTD(γ) is defined by (cf. (9.15)):
wt+n
.= wt+nγ1 + ff × Gγ t:t+n γ^v(St,wt+nγ1) ∗ r^v(St,wt+nγ1), 0 [t<T.
This algorithm can be implemented eγciently so that per-step computation does not scale
with n (though of course memory must). Much as in n-step TD methods, no updates are
made on the first n γ1 time steps of each episode, and n γ1 additional updates are made
upon termination. Eγcient implementation relies on the fact that the k-step γ-return
can be written exactly as
Gγ t:t+k =^v(St,wtγ1)+
t+kγ1X
i=t
(γγ)iγtγ0 i, (12.10)
where
γ0 t .= Rt+1 + γ^v(St+1,wt) γ^v(St,wtγ1).
Exercise 12.5 Several times in this book (often in exercises) we have established that
returns can be written as sums of TD errors if the value function is held constant. Why
is (12.10) another instance of this? Prove (12.10). ∗
#### 12.4 Redoing Updates: Online γ-return Algorithm

Choosing the truncation parameter n in Truncated TD(γ) involves a tradeoff. n should
be large so that the method closely approximates the off-line γ-return algorithm, but it
should also be small so that the updates can be made sooner and can influence behavior
sooner. Can we get the best of both? Well, yes, in principle we can, albeit at the cost of
computational complexity.
The idea is that, on each time step as you gather a new increment of data, you go back
and redo all the updates since the beginning of the current episode. The new updates
will be better than the ones you previously made because now they can take into account
the time step’s new data. That is, the updates are always towards an n-step truncated
γ-return target, but they always use the latest horizon. In each pass over that episode
you can use a slightly longer horizon and obtain slightly better results. Recall that the
truncated γ-return is defined in (12.9) as
Gγ t:h .=(1γγ)
hγtγ1X
n=1
γnγ1Gt:t+n + γhγtγ1Gt:h.
Let us step through how this target could ideally be used if computational complexity was
not an issue. The episode begins with an estimate at time 0 using the weights w0 from
the end of the previous episode. Learning begins when the data horizon is extended to
time step 1. The target for the estimate at step 0, given the data up to horizon 1, could
only be the one-step return G0:1,whichincludesR1 and bootstraps from the estimate
^v(S1,w0). Note that this is exactly what Gγ 0:1 is, with the sum in the first term of the
equation degenerating to zero. Using this update target, we construct w1. Then, after
advancing the data horizon to step 2, what do we do? We have new data in the form of
R2 and S2, as well as the new w1, so now we can construct a better update target Gγ 0:2
for the first update from S0 as well as a better update target Gγ 1:2 for the second update
from S1. Using these improved targets, we redo the updates at S1 and S2, starting again
from w0,toproducew2. Now we advance the horizon to step 3 and repeat, going all the
way back to produce three new targets, redoing all updates starting from the original w0
to produce w3, and so on. Each time the horizon is advanced, all the updates are redone
starting from w0 using the weight vector from the preceding horizon.
This conceptual algorithm involves multiple passes over the episode, one at each
horizon, each generating a different sequence of weight vectors. To describe it clearly we
have to distinguish between the weight vectors computed at the different horizons. Let us
use wh t to denote the weights used to generate the value at time t in the sequence up to
horizon h. The first weight vector wh 0 in each sequence is that inherited from the previous
episode (so they are the same for all h), and the last weight vector wh h in each sequence
defines the ultimate weight-vector sequence of the algorithm. At the final horizon h = T
we obtain the final weights wT T which will be passed on to form the initial weights of the
next episode. With these conventions, the three first sequences described in the previous
paragraph can be given explicitly:
h =1: w1 1 .= w1 0 + ff × Gγ 0:1 γ^v(S0,w1 0) ∗ r^v(S0,w1 0),
h =2: w2 1 .= w2 0 + ff × Gγ 0:2 γ^v(S0,w2 0) ∗ r^v(S0,w2 0),
w2 2 .= w2 1 + ff × Gγ 1:2 γ^v(S1,w2 1) ∗ r^v(S1,w2 1),
h =3: w3 1 .= w3 0 + ff × Gγ 0:3 γ^v(S0,w3 0) ∗ r^v(S0,w3 0),
w3 2 .= w3 1 + ff × Gγ 1:3 γ^v(S1,w3 1) ∗ r^v(S1,w3 1),
w3 3 .= w3 2 + ff × Gγ 2:3 γ^v(S2,w3 2) ∗ r^v(S2,w3 2).
The general form for the update is
wh t+1 .= wh t + ff × Gγ t:h γ^v(St,wh t ) ∗ r^v(St,wh t ), 0 [t<h[T.
This update, together with wt
.= wt t defines the online γ-return algorithm.
The online γ-return algorithm is fully online, determining a new weight vector wt
at each step t during an episode, using only information available at time t. Its main
drawback is that it is computationally complex, passing over the portion of the episode
experienced so far on every step. Note that it is strictly more complex than the off-line
γ-return algorithm, which passes through all the steps at the time of termination but does
not make any updates during the episode. In return, the online algorithm can be expected
to perform better than the off-line one, not only during the episode when it makes an
update while the off-line algorithm makes none, but also at the end of the episode because
the weight vector used in bootstrapping (in Gγ t:h) has had a larger number of informative
12.5. True Online TD(γ)299
updates. This effect can be seen if one looks carefully at Figure 12.8, which compares the
two algorithms on the 19-state random walk task.
Offline λ-return algorithm
(from Section 12.1)
ffff
RMS error
at the end 
of the episode
over the first
10 episodes
0.40.20 0.80.6 1
λ=0
λ=.4λ=.8 λ=.9
λ=.95
λ=.975
λ=.99
λ=1
λ=.95
0.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
On-line λ-return algorithm= true online TD(λ)
λ=0
λ=.4
λ=.8
λ=.9
λ=.95
λ=.975
λ=.99
λ=1
λ=.95
-
Figure 12.8: 19-state Random walk results (Example 7.1): Performance of online and off-line
γ-return algorithms. The performance measure here is the VE at the end of the episode, which
should be the best case for the off-line algorithm. Nevertheless, the online algorithm performs
subtly better. For comparison, the γ = 0 line is the same for both methods.
#### 12.5 True Online TD(γ)

The online γ-return algorithm just presented is currently the best performing temporal-
difference algorithm. It is an ideal which online TD(γ) only approximates. As presented,
however, the online γ-return algorithm is very complex. Is there a way to invert this
forward-view algorithm to produce an eγcient backward-view algorithm using eligibility
traces? It turns out that there is indeed an exact computationally congenial implementa-
tion of the online γ-return algorithm for the case of linear function approximation. This
implementation is known as the true online TD(γ) algorithm because it is “truer” to the
ideal of the online γ-return algorithm than the TD(γ) algorithm is.
The derivation of true online TD(γ) is a little too complex to present here (see the
next section and the appendix to the paper by van Seijen et al., 2016) but its strategy is
simple. The sequence of weight vectors produced by the online γ-return algorithm can
be arranged in a triangle:
w0 0
w1 0 w1 1
w2 0 w2 1 w2 2
w3 0 w3 1 w3 2 w3 3
... ... ... ... . . .
wT 0 wT 1 wT 2 wT 3 ··· wT T
One row of this triangle is produced on each time step. It turns out that the weight vectors
on the diagonal, the wt t, are the only ones really needed. The first, w0 0, is the initial weight
vector of the episode, the last, wT T , is the final weight vector, and each weight vector
along the way, wt t, plays a role in bootstrapping in the n-step returns of the updates.
In the final algorithm the diagonal weight vectors are renamed without a superscript,
wt
.= wt t. The strategy then is to find a compact, eγcient way of computing each wt t
from the one before. If this is done, for the linear case in which ^v(s,w)=w>x(s), then
we arrive at the true online TD(γ) algorithm:
wt+1
.= wt + ffγt zt + ff γ w> t xt γw> tγ1xt γ (zt γxt),
where we have used the shorthand xt
.= x(St), γt is defined as in TD(γ) (12.6), and zt is
defined by
zt
.= γγztγ1 + γ 1 γffγγz> tγ1xt γ xt. (12.11)
This algorithm has been proven to produce exactly the same sequence of weight vectors,
wt, 0 [t [T , as the online γ-return algorithm (van Seijen et al. 2016). Thus the results
on the random walk task on the left of Figure 12.8 are also its results on that task. Now,
however, the algorithm is much less expensive. The memory requirements of true online
TD(γ) are identical to those of conventional TD(γ), while the per-step computation is
increased by about 50% (there is one more inner product in the eligibility-trace update).
Overall, the per-step computational complexity remains of O(d), the same as TD(γ).
Pseudocode for the complete algorithm is given in the box.
True online TD(γ) for estimating w>x πvπ
Input: the policy π to be evaluated
Input: a feature function x : S+ !Rd such that x(terminal, ·)=0
Algorithm parameters: step size ff>0, trace decay rate γ 2[0, 1]
Initialize value-function weights w 2Rd (e.g., w = 0)
Loop for each episode:
Initialize state and obtain initial feature vector x
z  0 (a d-dimensional vector)
Vold  0 (a temporary scalar variable)
Loop for each step of episode:
| Choose A ∼π
| Take action A, observe R, x0 (feature vector of the next state)
| V  w>x
| V 0  w>x0
| γ  R + γV 0 γV
| z  γγz +
γ
1 γffγγz>x γ x
| w  w + ff(γ + V γVold)z γff(V γVold)x
| Vold  V 0
| x  x0
until x0 = 0 (signaling arrival at a terminal state)
The eligibility trace (12.11) used in true online TD(γ) is called a dutch trace to
distinguish it from the trace (12.5) used in TD(γ), which is called an accumulating trace.
Earlier work often used a third kind of trace called the replacing trace, defined only for
the tabular case or for binary feature vectors such as those produced by tile coding. The
replacing trace is defined on a component-by-component basis depending on whether the
component of the feature vector was 1 or 0:
zi,t
.=
⊂ 1ifxi,t =1
γγzi,tγ1 otherwise. (12.12)
Nowadays, we see replacing traces as crude approximations to dutch traces, which largely
supersede them. Dutch traces usually perform better than replacing traces and have a
clearer theoretical basis. Accumulating traces remain of interest for nonlinear function
approximations where dutch traces are not available.
#### 12.6 *Dutch Traces in Monte Carlo Learning

Although eligibility traces are closely associated historically with TD learning, in fact
they have nothing to do with it. In fact, eligibility traces arise even in Monte Carlo
learning, as we show in this section. We show that the linear MC algorithm (Chapter 9),
taken as a forward view, can be used to derive an equivalent yet computationally cheaper
backward-view algorithm using dutch traces. This is the only equivalence of forward- and
backward-views that we explicitly demonstrate in this book. It gives some of the flavor
of the proof of equivalence of true online TD(γ) and the online γ-return algorithm, but is
much simpler.
The linear version of the gradient Monte Carlo prediction algorithm (page 202) makes
the following sequence of updates, one for each time step of the episode:
wt+1
.= wt + ff × G γw> t xt ∗ xt, 0 [t<T. (12.13)
To simplify the example, we assume here that the return G is a single reward received at
the end of the episode (this is why G is not subscripted by time) and that there is no
discounting. In this case the update is also known as the Least Mean Square (LMS) rule.
As a Monte Carlo algorithm, all the updates depend on the final reward/return, so none
can be made until the end of the episode. The MC algorithm is an off-line algorithm and
we do not seek to improve this aspect of it. Rather we seek merely an implementation of
this algorithm with computational advantages. We will still update the weight vector
only at the end of the episode, but we will do some computation during each step of the
episode and less at its end. This will give a more equal distribution of computation—O(d)
per step—and also remove the need to store the feature vectors at each step for use later
at the end of each episode. Instead, we will introduce an additional vector memory, the
eligibility trace, keeping in it a summary of all the feature vectors seen so far. This will
be suγcient to eγciently recreate exactly the same overall update as the sequence of MC
updates (12.13), by the end of the episode:
wT = wT γ1 + ff
γ
G γw> T γ1xT γ1 γ xT γ1
= wT γ1 + ffxT γ1
γ
γx> T γ1wT γ1 γ + ffGxT γ1
=
γ
I γffxT γ1x> T γ1 γ wT γ1 + ffGxT γ1
= FT γ1wT γ1 + ffGxT γ1
where Ft
.= I γffxtx> t is a forgetting, or fading, matrix. Now, recursing,
= FT γ1 (FT γ2wT γ2 + ffGxT γ2)+ffGxT γ1
= FT γ1FT γ2wT γ2 + ffG (FT γ1xT γ2 + xT γ1)
= FT γ1FT γ2 (FT γ3wT γ3 + ffGxT γ3)+ffG (FT γ1xT γ2 + xT γ1)
= FT γ1FT γ2FT γ3wT γ3 + ffG (FT γ1FT γ2xT γ3 + FT γ1xT γ2 + xT γ1)
...
= FT γ1FT γ2 ···F0w0| {z }
aT γ1
+ ffG
T γ1X
k=0
FT γ1FT γ2 ···Fk+1xk
| {z }
zT γ1
= aT γ1 + ffGzT γ1 , (12.14)
where aT γ1 and zT γ1 are the values at time T γ1 of two auxiliary memory vectors that
can be updated incrementally without knowledge of G and with O(d) complexity per time
step. The zt vector is in fact a dutch-style eligibility trace. It is initialized to z0 = x0
and then updated according to
zt
.=
tX
k=0
FtFtγ1 ···Fk+1xk, 1 [t<T
=
tγ1X
k=0
FtFtγ1 ···Fk+1xk + xt
= Ft
tγ1X
k=0
Ftγ1Ftγ2 ···Fk+1xk + xt
= Ftztγ1 + xt
=
γ
I γffxtx> t γ ztγ1 + xt
= ztγ1 γffxtx> t ztγ1 + xt
= ztγ1 γff
γ
z> tγ1xt γ xt + xt
= ztγ1 +
γ
1 γffz> tγ1xt γ xt,
which is the dutch trace for the case of γγ= 1 (cf. Eq. 12.11). The at auxiliary vector is
initialized to a0 = w0 and then updated according to
at
.= FtFtγ1 ···F0w0 = Ftatγ1 = atγ1 γffxtx> t atγ1, 1 [t<T.
The auxiliary vectors, at and zt, are updated on each time step t<T and then, at time
T when G is observed, they are used in (12.14) to compute wT . In this way we achieve
exactly the same final result as the MC/LMS algorithm that has poor computational
properties (12.13), but now with an incremental algorithm whose time and memory
complexity per step is O(d). This is surprising and intriguing because the notion of
an eligibility trace (and the dutch trace in particular) has arisen in a setting without
temporal-difference (TD) learning (in contrast to van Seijen and Sutton, 2014). It seems
eligibility traces are not specific to TD learning at all; they are more fundamental than
that. The need for eligibility traces seems to arise whenever one tries to learn long-term
predictions in an eγcient manner.
#### 12.7 Sarsa(γ)

Very few changes in the ideas already presented in this chapter are required in order to
extend eligibility-traces to action-value methods. To learn approximate action values,
^q(s, a, w), rather than approximate state values, ^v(s,w), we need to use the action-value
form of the n-step return, from Chapter 10:
Gt:t+n
.= Rt+1 + ···+ γnγ1Rt+n + γn ^q(St+n,At+n, wt+nγ1),t+ n<T,
with Gt:t+n
.= Gt if t + n γT . Using this, we can form the action-value form of the
γ-return, which is otherwise identical to the state-value form (12.3). The action-value
form of the off-line γ-return algorithm (12.4) simply uses ^q rather than ^v:
wt+1
.= wt + ff h Gγ t γ^q(St,At, wt) i r^q(St,At, wt),t=0,...,T γ1, (12.15)
where Gγ t .= Gγ t:1. The compound backup diagram for this forward view is shown in
Figure 12.9. Notice the similarity to the diagram of the TD(γ) algorithm (Figure 12.1).
The first update looks ahead one full step, to the next state–action pair, the second looks
ahead two steps, to the second state–action pair, and so on. A final update is based on
the complete return. The weighting of each n-step update in the γ-return is just as in
TD(γ) and the γ-return algorithm (12.3).
The temporal-difference method for action values, known as Sarsa(γ), approximates
this forward view. It has the same update rule as given earlier for TD(γ):
wt+1
.= wt + ffγt zt,
except, naturally, using the action-value form of the TD error:
γt
.= Rt+1 + γ ^q(St+1,At+1, wt) γ^q(St,At, wt), (12.16)
and the action-value form of the eligibility trace:
zγ1
.= 0,
zt
.= γγztγ1 + r^q(St,At, wt), 0 [t [T.
1γγ
(1γγ)γ
(1γγ)γ2
γTγtγ1
···
···
StAt
At+1
ATγ1
St+1Rt+1
STRT
···
St+2Rt+2
At+2
X
=1
Sarsa(γ)
Figure 12.9: Sarsa(γ)’s backup diagram. Compare with Figure 12.1.
Complete pseudocode for Sarsa(γ) with linear function approximation, binary features,
and either accumulating or replacing traces is given in the box on the next page. This
pseudocode highlights a few optimizations possible in the special case of binary features
(features are either active (=1) or inactive (=0)).
Example 12.1: Traces in Gridworld The use of eligibility traces can substantially
increase the eγciency of control algorithms over one-step methods and even over n-step
methods. The reason for this is illustrated by the gridworld example below.
Path taken
Action values increased
by one-step Sarsa
Action values increased
by Sarsa( ) with =0.9
G
G
G
Path taken
Action values increased
by one-step Sarsa
Action values increased
by Sarsa(ε) with ε=0.9by 10-step Sarsa
G G G
Path taken
Action values increased
by one-step Sarsa
Action values increased
 by 10-step Sarsa
G G G
hh
The first panel shows the path taken by an agent in a single episode. The initial estimated
values were zero, and all rewards were zero except for a positive reward at the goal
location marked by G. The arrows in the other panels show, for various algorithms, which
action-values would be increased, and by how much, upon reaching the goal. A one-step
method would increment only the last action value, whereas an n-step method would
equally increment the last n actions’ values (assuming γ = 1), and an eligibility trace
method would update all the action values up to the beginning of the episode, to different
degrees, fading with recency. The fading strategy is often the best.
Sarsa(γ) with binary features and linear function approximation
for estimating w>x πqπ or q∗
Input: a function F(s, a) returning the set of (indices of) active features for s, a
Input: a policy π
Algorithm parameters: step size ff>0, trace decay rate γ 2[0, 1], small ">0
Initialize: w =(w1,...,wd)> 2Rd (e.g., w = 0), z =(z1,...,zd)> 2Rd
Loop for each episode:
Initialize S
Choose A ∼π(·|S) or "-greedy according to ^q(S, ·, w)
z  0
Loop for each step of episode:
Take action A, observe R, S0
γ  R
Loop for i in F(S, A):
γ  γ γwi
zi  zi + 1 (accumulating traces)
or zi  1 (replacing traces)
If S0 is terminal then:
w  w + ffγz
Go to next episode
Choose A0 ∼π(·|S0) or "-greedy according to ^q(S0, ·, w)
Loop for i in F(S0,A0): γ  γ + γwi
w  w + ffγz
z  γγz
S  S0; A  A0
Exercise 12.6 Modify the pseudocode for Sarsa(γ) to use dutch traces (12.11) without the
other distinctive features of a true online algorithm. Assume linear function approximation
and binary features. ∗
Example 12.2: Sarsa(γ) on Mountain Car Figure 12.10 (left) on the next page
shows results with Sarsa(γ) on the Mountain Car task introduced in Example 10.1. The
function approximation, action selection, and environmental details were exactly as in
Chapter 10, and thus it is appropriate to numerically compare these results with the
Chapter 10 results for n-step Sarsa (right side of the figure). The earlier results varied the
update length n whereas here for Sarsa(γ) we vary the trace parameter γ,whichplays
a similar role. The fading-trace bootstrapping strategy of Sarsa(γ) appears to result in
more eγcient learning on this problem.
There is also an action-value version of our ideal TD method, the online γ-return algo-
rithm (Section 12.4) and its eγcient implementation as true online TD(γ) (Section 12.5).
Everything in Section 12.4 goes through without change other than to use the action-value
form of the n-step return given at the beginning of the current section. The analyses in
Sections 12.5 and 12.6 also carry through for action values, the only change being the use
220
240
260
300
0 0.5 1 1.5
Mountain Car
Steps per episode
averaged over
first 50 episodes
and 100 runs
280
200
180
×  number of tilings (8)ff
λ=.96
λ=.92
λ=.99
λ=.84
λ=.68
λ=0
220
240
260
300
0 0.5 1 1.5
280
0 0.5 1 1.5
n=1n=2
n=4
n=8
n=16
n=8
n=4
n=2
n=16
n=1
λ=.98
×  number of tilings (8)ff
Sarsa(λ) with replacing traces n-step Sarsa
λ=.92
λ=.84
Figure 12.10: Early performance on the Mountain Car task of Sarsa(γ) with replacing traces
and n-step Sarsa (copied from Figure 10.4) as a function of the step size, ff.
of state–action feature vectors xt = x(St,At) instead of state feature vectors xt = x(St).
Pseudocode for the resulting eγcient algorithm, called true online Sarsa(γ) is given in
the box on the next page. The figure below compares the performance of various versions
of Sarsa(γ) on the Mountain Car example.
True Online TD(γ)
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS           
error         
TD(λ), accumulating traces − Task 1
λ = 0
λ = 0.975
λ = 1
λ = 0.95
λ = 0.2
λ = 0.1
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS           
error         
TD(λ), replacing traces − Task 1
λ = 0
λ = 1
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS           
error         
true online TD(λ) − Task 1
λ = 0
λ = 1
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS           
error         
TD(λ), accumulating traces − Task 2
λ = 1
λ = 0
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS          
error         
TD(λ), replacing traces − Task 2
0 0.5 1 1.50
0.2
0.4
0.6
0.8
1
step−size
RMS           
error         
true online TD(λ) − Task 2
λ = 1
λ = 0
Figure 2.RMS error of state values at the end of each episode, averaged over the first 10 episodes, as well as 100 independent runs, for
different values offfandγ.
Figure 4 compares true online Sarsa(γ) with the traditional
Sarsa(γ) implementation on the standard mountain car task
(Sutton & Barto, 1998) using 10 tilings of each10×10tiles.
Results are plotted forγ=0.9andff=ff0/10, forff0from
0.2 to 2.0 with steps of 0.2. Clearing/no clearing refers
to whether the trace values of non-selected actions are set
to 0 (clearing) or not (no clearing), in case of replacing
traces. The results suggest that the true online principle is
also effective in a control setting.
6. Conclusion
We presented for the first time an online version of the for-
ward view which forms the theoretical and intuitive foun-
dation for the TD(γ) algorithm. In addition, we have pre-
sented a new variant of TD(γ), with the same compu-
tational complexity as the classical algorithm, which we
call true online TD(γ). We proved that true online TD(γ)
matches the new online forward view exactly, in contrast
to classical online TD(γ), which only approximates its
forward view. In addition, we demonstrated empirically
that true online TD(γ) outperforms conventional TD(γ) on
three benchmark problems. It seems, by adhering more
truly to the original goal of TD(γ)—matching an intuitively
clear forward view even in the online case—that we have
found a new algorithm that simply improves on TD(γ).
0.2 0.4 0.6 0.8 1 1.2 1.4 1.6 1.8 2−550
−500
−450
−400
−350
−300
−250
−200
−150
α0
return
Sarsa(λ), replacing, clearing
Sarsa(λ), replacing, no clearing
Sarsa(λ), accumulating
Figure 4.Average return over first 20 episodes on mountain car
task forγ=0.9and differentff0. Results are averaged over 100
independent runs.
Acknowledgements
The authors thank Hado van Hasselt and Rupam Mahmood
for extensive discussions leading to the refinement of these
ideas. This work was supported by grants from Alberta
Innovates – Technology Futures and the National Science
and Engineering Research Council of Canada.
Mountain Car
Reward per episode
averaged over
first 20 episodes
and 100 runs
×  number of tilings (8)ff
7UXHRQOLQH6DUVDλ
Sarsa(λ) with replacing traces
Sarsa(λ) with replacing traces
and clearing the traces of other actions
Sarsa(λ) with accumulating traces
Figure 12.11: Summary comparison of Sarsa(γ) algorithms on the Mountain Car task. True
online Sarsa(γ) performed better than regular Sarsa(γ) with both accumulating and replacing
traces. Also included is a version of Sarsa(γ) with replacing traces in which, on each time step,
the traces for the state and the actions not selected were set to zero.
True online Sarsa(γ) for estimating w>x πqπ or q∗
Input: a feature function x : S+ ×A !Rd such that x(terminal, ·)=0
Input: a policy π (if estimating qπ )
Algorithm parameters: step size ff>0, trace decay rate γ 2[0, 1], small ">0
Initialize: w 2Rd (e.g., w = 0)
Loop for each episode:
Initialize S
Choose A ∼π(·|S) or "-greedy according to ^q(S, ·, w)
x  x(S, A)
z  0
Qold  0
Loop for each step of episode:
| Take action A, observe R, S0
| Choose A0 ∼π(·|S0) or "-greedy according to ^q(S0, ·, w)
| x0  x(S0,A0)
| Q  w>x
| Q0  w>x0
| γ  R + γQ0 γQ
| z  γγz +
γ
1 γffγγz>x γ x
| w  w + ff(γ + Q γQold)z γff(Q γQold)x
| Qold  Q0
| x  x0
| A  A0
until S0 is terminal
Finally, there is also a truncated version of Sarsa(γ), called forward Sarsa(γ) (van
Seijen, 2016), which appears to be a particularly effective model-free control method for
use in conjunction with multi-layer artificial neural networks.
#### 12.8 Variable γ and γ

We are starting now to reach the end of our development of fundamental TD learning
algorithms. To present the final algorithms in their most general forms, it is useful to
generalize the degree of bootstrapping and discounting beyond constant parameters to
functions potentially dependent on the state and action. That is, each time step will have
adifferentγ and γ, denoted γt and γt. We change notation now so that γ : S ×A ![0, 1]
is now a function from states and actions to the unit interval such that γt
.= γ(St,At), and
similarly, γ : S ![0, 1] is a function from states to the unit interval such that γt
.= γ(St).
Introducing the function γ,thetermination function, is particularly significant because
it changes the return, the fundamental random variable whose expectation we seek to
estimate. Now the return is defined more generally as
Gt
.= Rt+1 + γt+1Gt+1
= Rt+1 + γt+1Rt+2 + γt+1γt+2Rt+3 + γt+1γt+2γt+3Rt+4 + ···
=
1X
k=t
 kY
i=t+1
γi
!
Rk+1, (12.17)
where, to assure the sums are finite, we require that Q1 k=t γk = 0 with probability one for
all t. One convenient aspect of this definition is that it enables the episodic setting and
its algorithms to be presented in terms of a single stream of experience, without special
terminal states, start distributions, or termination times. An erstwhile terminal state
becomes a state at which γ(s) = 0 and which transitions to the start distribution. In that
way (and by choosing γ(·) as a constant in all other states) we can recover the classical
episodic setting as a special case. State dependent termination includes other prediction
cases such as pseudo termination, in which we seek to predict a quantity without altering
the flow of the Markov process. Discounted returns can be thought of as such a quantity,
in which case state-dependent termination unifies the episodic and discounted-continuing
cases. (The undiscounted-continuing case still needs some special treatment.)
The generalization to variable bootstrapping is not a change in the problem, like
discounting, but a change in the solution strategy. The generalization affects the γ-
returns for states and actions. The new state-based γ-return can be written recursively
as
Gγs t .= Rt+1 + γt+1 γ (1 γγt+1)^v(St+1,wt)+γt+1Gγs t+1 γ , (12.18)
where now we have added the “s”tothesuperscriptγ to remind us that this is a return
that bootstraps from state values, distinguishing it from returns that bootstrap from
action values, which we present below with “a” in the superscript. This equation says
that the γ-return is the first reward, undiscounted and unaffected by bootstrapping, plus
possibly a second term to the extent that we are not discounting at the next state (that
is, according to γt+1; recall that this is zero if the next state is terminal). To the extent
that we aren’t terminating at the next state, we have a second term which is itself divided
into two cases depending on the degree of bootstrapping in the state. To the extent we
are bootstrapping, this term is the estimated value at the state, whereas, to the extent
that we are not bootstrapping, the term is the γ-return for the next time step. The
action-based γ-return is either the Sarsa form
Gγa t .= Rt+1 + γt+1 ( (1 γγt+1)^q(St+1,At+1, wt)+γt+1Gγa t+1 ) , (12.19)
or the Expected Sarsa form,
Gγa t .= Rt+1 + γt+1 ( (1 γγt+1)  ̄Vt(St+1)+γt+1Gγa t+1 ) , (12.20)
where (7.8) is generalized to function approximation as
 ̄Vt(s) .= X
a
π(a|s)^q(s, a, wt). (12.21)
Exercise 12.7 Generalize the three recursive equations above to their truncated versions,
defining Gγs t:h and Gγa t:h. ∗
#### 12.9 Off-policy Traces with Control Variates

The final step is to incorporate importance sampling. For methods using non-truncated
γ-returns, there is not a practical option in which the importance-sampling weighting is
applied to the target return (as there is for n-step methods as explained in Section 7.3).
Instead, we move directly to the bootstrapping generalization of per-decision importance
sampling with control variates (Section 7.4).
In the state case, our final definition of the γ-return generalizes (12.18), after the model
of (7.13), to
Gγs t .= ⊂t ( Rt+1 + γt+1 γ (1 γγt+1)^v(St+1,wt)+γt+1Gγs t+1 γ) +(1γ⊂t)^v(St,wt), (12.22)
where ⊂t = π(At |St ) b(At |St ) is the usual single-step importance sampling ratio. Much like the
other returns we have seen in this book, this final γ-return can be approximated simply
in terms of sums of the state-based TD error,
γs t .= Rt+1 + γt+1 ^v(St+1,wt) γ^v(St,wt), (12.23)
as
Gγs t π^v(St,wt)+⊂t
1X
k=t
γs k
kY
i=t+1
γiγi⊂i, (12.24)
with the approximation becoming exact if the approximate value function does not change.
Exercise 12.8 Prove that (12.24) becomes exact if the value function does not change.
To save writing, consider the case of t = 0, and use the notation Vk
.=^v(Sk,w). ∗
Exercise 12.9 The truncated version of the general off-policy return is denoted Gγs t:h.
Guess the correct equation, based on (12.24). ∗
The above form of the γ-return (12.24) is convenient to use in a forward-view update,
wt+1 = wt + ff
γ
Gγs t γ^v(St,wt) γ r^v(St,wt)
πwt + ff⊂t
 1X
k=t
γs k
kY
i=t+1
γiγi⊂i
!
r^v(St,wt),
which to the experienced eye looks like an eligibility-based TD update—the product is
like an eligibility trace and it is multiplied by TD errors. But this is just one time step of
a forward view. The relationship that we are looking for is that the forward-view update,
summed over time, is approximately equal to a backward-view update, summed over
time (this relationship is only approximate because again we ignore changes in the value
function). The sum of the forward-view update over time is
1X
t=0
(wt+1 γwt) π
1X
t=0
1X
k=t
ff⊂tγs kr^v(St,wt)
kY
i=t+1
γiγi⊂i
=
1X
k=0
kX
t=0
ff⊂tr^v(St,wt)γs k
kY
i=t+1
γiγi⊂i
(using the summation rule: Py t=x Py k=t = Py k=x Pk t=x)
=
1X
k=0
ffγs k
kX
t=0
⊂tr^v(St,wt)
kY
i=t+1
γiγi⊂i,
which would be in the form of the sum of a backward-view TD update if the entire
expression from the second sum on could be written and updated incrementally as an
eligibility trace, which we now show can be done. That is, we show that if this expression
was the trace at time k, then we could update it from its value at time k γ1by:
zk =
kX
t=0
⊂tr^v(St,wt)
kY
i=t+1
γiγi⊂i
=
kγ1X
t=0
⊂tr^v(St,wt)
kY
i=t+1
γiγi⊂i + ⊂kr^v(Sk,wk)
= γkγk⊂k
kγ1X
t=0
⊂tr^v(St,wt)
kγ1Y
i=t+1
γiγi⊂i
| {z }
zkγ1
+ ⊂kr^v(Sk,wk)
= ⊂k
γ
γkγkzkγ1 + r^v(Sk,wk)
γ
,
which, changing the index from k to t, is the general accumulating trace update for state
values:
zt
.= ⊂t γ γtγtztγ1 + r^v(St,wt) γ , (12.25)
This eligibility trace, together with the usual semi-gradient parameter-update rule for
TD(γ) (12.7), forms a general TD(γ) algorithm that can be applied to either on-policy or
off-policy data. In the on-policy case, the algorithm is exactly TD(γ) because ⊂t is alway
1 and (12.25) becomes the usual accumulating trace (12.5) (extended to variable γ and
γ). In the off-policy case, the algorithm often works well but, as a semi-gradient method,
is not guaranteed to be stable. In the next few sections we will consider extensions of it
that do guarantee stability.
A very similar series of steps can be followed to derive the off-policy eligibility traces
for action-value methods and corresponding general Sarsa(γ) algorithms. One could start
with either recursive form for the general action-based γ-return, (12.19) or (12.20),but
the latter (the Expected Sarsa form) works out to be simpler. We extend (12.20) to the
off-policy case after the model of (7.14) to produce
Gγa t .= Rt+1+γt+1 ( (1γγt+1)  ̄Vt(St+1)+γt+1 × ⊂t+1Gγa t+1 +  ̄Vt(St+1)γ⊂t+1 ^q(St+1,At+1, wt) ∗)
= Rt+1 + γt+1
(
 ̄Vt(St+1)+γt+1⊂t+1 × Gγa t+1 γ^q(St+1,At+1, wt) ∗) (12.26)
where  ̄Vt(St+1) is as given by (12.21). Again the γ-return can be written approximately
as the sum of TD errors,
Gγa t π^q(St,At, wt)+
1X
k=t
γa k
kY
i=t+1
γiγi⊂i, (12.27)
using the expectation form of the action-based TD error:
γa t = Rt+1 + γt+1  ̄Vt(St+1) γ^q(St,At, wt). (12.28)
As before, the approximation becomes exact if the approximate value function does not
change.
Exercise 12.10 Prove that (12.27) becomes exact if the value function does not change.
To save writing, consider the case of t = 0, and use the notation Qk = ^q(Sk,Ak, w). Hint:
Start by writing out γa 0 and Gγa 0 ,thenGγa 0 γQ0. ∗
Exercise 12.11 The truncated version of the general off-policy return is denoted Gγa t:h.
Guess the correct equation for it, based on (12.27). ∗
Using steps entirely analogous to those for the state case, one can write a forward-view
update based on (12.27), transform the sum of the updates using the summation rule,
and finally derive the following form for the eligibility trace for action values:
zt
.= γtγt⊂tztγ1 + r^q(St,At, wt). (12.29)
This eligibility trace, together with the expectation-based TD error (12.28) and the usual
semi-gradient parameter-update rule (12.7), forms an elegant, eγcient Expected Sarsa(γ)
algorithm that can be applied to either on-policy or off-policy data. It is probably the
best algorithm of this type at the current time (though of course it is not guaranteed to
be stable until combined in some way with one of the methods presented in the following
sections). In the on-policy case with constant γ and γ, and the usual state–action TD
error (12.16), the algorithm would be identical to the Sarsa(γ) algorithm presented in
Section 12.7.
Exercise 12.12 Show in detail the steps outlined above for deriving (12.29) from (12.27).
Start with the update (12.15),substituteGγa t from (12.26) for Gγ t , then follow similar
steps as led to (12.25). ∗
At γ = 1, these algorithms become closely related to corresponding Monte Carlo
algorithms. One might expect that an exact equivalence would hold for episodic problems
and off-line updating, but in fact the relationship is subtler and slightly weaker than that.
Under these most favorable conditions still there is not an episode by episode equiva-
lence of updates, only of their expectations. This should not be surprising as these methods
make irrevocable updates as a trajectory unfolds, whereas true Monte Carlo methods
would make no update for a trajectory if any action within it has zero probability under
the target policy. In particular, all of these methods, even at γ = 1, still bootstrap in
the sense that their targets depend on the current value estimates—it’s just that the
dependence cancels out in expected value. Whether this is a good or bad property in
practice is another question. Recently, methods have been proposed that do achieve an
exact equivalence (Sutton, Mahmood, Precup and van Hasselt, 2014). These methods
require an additional vector of “provisional weights” that keep track of updates which
have been made but may need to be retracted (or emphasized) depending on the actions
taken later. The state and state–action versions of these methods are called PTD(γ) and
PQ(γ) respectively, where the ‘P’ stands for Provisional.
The practical consequences of all these new off-policy methods have not yet been
established. Undoubtedly, issues of high variance will arise as they do in all off-policy
methods using importance sampling (Section 11.9).
If γ<1, then all these off-policy algorithms involve bootstrapping and the deadly
triad applies (Section 11.3), meaning that they can be guaranteed stable only for the
tabular case, for state aggregation, and for other limited forms of function approximation.
For linear and more-general forms of function approximation the parameter vector may
diverge to infinity as in the examples in Chapter 11. As we discussed there, the challenge
of off-policy learning has two parts. Off-policy eligibility traces deal effectively with the
first part of the challenge, correcting for the expected value of the targets, but not at
all with the second part of the challenge, having to do with the distribution of updates.
Algorithmic strategies for meeting the second part of the challenge of off-policy learning
with eligibility traces are summarized in Section 12.11.
Exercise 12.13 What are the dutch-trace and replacing-trace versions of off-policy
eligibility traces for state-value and action-value methods? ∗
#### 12.10 Watkins’s Q(γ) to Tree-Backup(γ)

Several methods have been proposed over the years to extend Q-learning to eligibility
traces. The original is Watkins’s Q(γ), which decays its eligibility traces in the usual way
as long as a greedy action was taken, then cuts the traces to zero after the first non-greedy
action. The backup diagram for Watkins’s Q(γ) is shown in Figure 12.12. In Chapter 6,
we unified Q-learning and Expected Sarsa in the off-policy version of the latter, which
includes Q-learning as a special case, and generalizes it to arbitrary target policies, and
in the previous section of this chapter we completed our treatment of Expected Sarsa by
generalizing it to off-policy eligibility traces. In Chapter 7, however, we distinguished
n-step Expected Sarsa from n-step Tree Backup, where the latter retained the property
of not using importance sampling. It remains then to present the eligibility trace version
of Tree Backup, which we will call Tree-Backup(γ), or TB(γ) for short. This is arguably
the true successor to Q-learning because it retains its appealing absence of importance
sampling even though it can be applied to off-policy data.
12.10. Watkins’s Q(γ)toTree-Backup(γ)313
1γγ
(1γγ)γ
(1γγ)γ2
γTγtγ1
···
StAt
At+1
St+1Rt+1
STRT
···
St+2Rt+2
At+2
X
=1
OR
···
···
St+nRt+n
First non-greedy action
γnγ1
Watkins’s Q(γ)
Figure 12.12: The backup diagram for Watkins’s Q(γ). The series of component updates ends
either with the end of the episode or with the first nongreedy action, whichever comes first.
The concept of TB(γ) is straightforward. As shown in its backup diagram in Fig-
ure 12.13, the tree-backup updates of each length (from Section 7.5) are weighted in the
usual way dependent on the bootstrapping parameter γ. To get the detailed equations,
with the right indices on the general bootstrapping and discounting parameters, it is
best to start with a recursive form (12.20) for the γ-return using action values, and then
expand the bootstrapping case of the target after the model of (7.16):
Gγa t .= Rt+1+γt+1
θ
(1γγt+1)  ̄Vt(St+1)+γt+1
hX
a6=At+1
π(a|St+1)^q(St+1,a,wt)+π(At+1|St+1)Gγa t+1
i◆
= Rt+1 + γt+1
θ
 ̄Vt(St+1)+γt+1π(At+1|St+1)
(
Gγa t+1 γ^q(St+1,At+1, wt) )◆
As per the usual pattern, it can also be written approximately (ignoring changes in the
approximate value function) as a sum of TD errors,
Gγa t π^q(St,At, wt)+
1X
k=t
γa k
kY
i=t+1
γiγiπ(Ai|Si),
using the expectation form of the action-based TD error (12.28).
Following the same steps as in the previous section, we arrive at a special eligibility
trace update involving the target-policy probabilities of the selected actions,
zt
.= γtγtπ(At|St)ztγ1 + r^q(St,At, wt).
1γγ
(1γγ)γ
(1γγ)γ2
γTγtγ1
···
StAt
At+1
ATγ1
St+1Rt+1
STRT
···
St+2Rt+2
At+2
X
=1
···
Tree Backup(γ)
STγ1
Figure 12.13: The backup diagram for the γ version of the Tree Backup algorithm.
This, together with the usual parameter-update rule (12.7),definestheTB(γ) algorithm.
Like all semi-gradient algorithms, TB(γ) is not guaranteed to be stable when used with
off-policy data and with a powerful function approximator. To obtain those assurances,
TB(γ) would have to be combined with one of the methods presented in the next section.
∗Exercise 12.14 How might Double Expected Sarsa be extended to eligibility traces? ∗
#### 12.11 Stable Off-policy Methods with Traces

Several methods using eligibility traces have been proposed that achieve guarantees
of stability under off-policy training, and here we present four of the most important
using this book’s standard notation, including general bootstrapping and discounting
functions. All are based on either the Gradient-TD or the Emphatic-TD ideas presented
in Sections 11.7 and 11.8. All the algorithms assume linear function approximation,
though extensions to nonlinear function approximation can also be found in the literature.
GTD(γ) is the eligibility-trace algorithm analogous to TDC, the better of the two
state-value Gradient-TD prediction algorithms discussed in Section 11.7. Its goal is to
learn a parameter wt such that ^v(s,w) .= w> t x(s) πvπ (s), even from data that is due to
following another policy b. Its update is
wt+1
.= wt + ffγs t zt γffγt+1(1 γγt+1) γ z> t vt γ xt+1,
with γs t , zt, and ⊂t defined in the usual ways for state values (12.23) (12.25) (11.1), and
vt+1
.= vt + γγs t zt γγ γ v> t xt γ xt, (12.30)
where, as in Section 11.7, v 2Rd is a vector of the same dimension as w, initialized to
v0 = 0, and γ>0 is a second step-size parameter.
GQ(γ) is the Gradient-TD algorithm for action values with eligibility traces. Its goal
is to learn a parameter wt such that ^q(s, a, wt) .= w> t x(s, a) πqπ (s, a) from off-policy
data. If the target policy is "-greedy, or otherwise biased toward the greedy policy for ^q,
then GQ(γ) can be used as a control algorithm. Its update is
wt+1
.= wt + ffγa t zt γffγt+1(1 γγt+1) γ z> t vt γ ̄xt+1,
where  ̄xt is the average feature vector for St under the target policy,
 ̄xt .= X
a
π(a|St)x(St,a),
γa t is the expectation form of the TD error, which can be written
γa t .= Rt+1 + γt+1w> t  ̄xt+1 γw> t xt,
zt is defined in the usual way for action values (12.29), and the rest is as in GTD(γ),
including the update for vt (12.30).
HTD(γ) is a hybrid state-value algorithm combining aspects of GTD(γ) and TD(γ). Its
most appealing feature is that it is a strict generalization of TD(γ) to off-policy learning,
meaning that if the behavior policy happens to be the same as the target policy, then
HTD(γ) becomes the same as TD(γ), which is not true for GTD(γ). This is appealing
because TD(γ) is often faster than GTD(γ) when both algorithms converge, and TD(γ)
requires setting only a single step size. HTD(γ)isdefinedby
wt+1
.= wt + ffγs t zt + ff γ (zt γzb t )>vt γ (xt γγt+1xt+1),
vt+1
.= vt + γγs t zt γγ ( zb t > vt ) (xt γγt+1xt+1), with v0 .= 0,
zt
.= ⊂t γ γtγtztγ1 + xt γ , with zγ1 .= 0,
zb t .= γtγtzb tγ1 + xt, with zb γ1 .= 0,
where γ>0 again is a second step-size parameter. In addition to the second set of
weights, vt, HTD(γ) also has a second set of eligibility traces, zb t . These are conventional
accumulating eligibility traces for the behavior policy and become equal to zt if all the ⊂t
are 1, which causes the last term in the wt update to be zero and the overall update to
reduce to TD(γ).
Emphatic TD(γ) is the extension of the one-step Emphatic-TD algorithm (Sections
9.11 and 11.8) to eligibility traces. The resultant algorithm retains strong off-policy
convergence guarantees while enabling any degree of bootstrapping, albeit at the cost of
high variance and potentially slow convergence. Emphatic TD(γ)isdefinedby
wt+1
.= wt + ffγtzt
γt
.= Rt+1 + γt+1w> t xt+1 γw> t xt
zt
.= ⊂t γ γtγtztγ1 + Mtxt γ , with zγ1 .= 0,
Mt
.= γt It +(1γγt)Ft
Ft
.= ⊂tγ1γtFtγ1 + It, with F0 .= i(S0),
where Mt γ0 is the general form of emphasis, Ft γ0istermedthefollowon trace, and
It γ0istheinterest, as described in Section 11.8. Note that Mt,likeγt, is not really an
additional memory variable. It can be removed from the algorithm by substituting its
definition into the eligibility-trace equation. Pseudocode and software for the true online
version of Emphatic-TD(γ) are available on the web (Sutton, 2015b).
In the on-policy case (⊂t = 1, for all t), Emphatic-TD(γ) is similar to conventional
TD(γ), but still significantly different. In fact, whereas Emphatic-TD(γ) is guaranteed
to converge for all state-dependent γ functions, TD(γ) is not. TD(γ) is guaranteed
convergent only for all constant γ. See Yu’s counterexample (Ghiassian, Rafiee, and
Sutton, 2016).
#### 12.12 Implementation Issues

It might at first appear that tabular methods using eligibility traces are much more
complex than one-step methods. A naive implementation would require every state (or
state–action pair) to update both its value estimate and its eligibility trace on every time
step. This would not be a problem for implementations on single-instruction, multiple-
data, parallel computers or in plausible artificial neural network (ANN) implementations,
but it is a problem for implementations on conventional serial computers. Fortunately,
for typical values of γ and γ the eligibility traces of almost all states are almost always
nearly zero; only those states that have recently been visited will have traces significantly
greater than zero and only these few states need to be updated to closely approximate
these algorithms.
In practice, then, implementations on conventional computers may keep track of and
update only the few traces that are significantly greater than zero. Using this trick, the
computational expense of using traces in tabular methods is typically just a few times
that of a one-step method. The exact multiple of course depends on γ and γ and on the
expense of the other computations. Note that the tabular case is in some sense the worst
case for the computational complexity of eligibility traces. When function approximation
is used, the computational advantages of not using traces generally decrease. For example,
if ANNs and backpropagation are used, then eligibility traces generally cause only a
doubling of the required memory and computation per step. Truncated γ-return methods
(Section 12.3) can be computationally eγcient on conventional computers though they
always require some additional memory.
#### 12.13 Conclusions

Eligibility traces in conjunction with TD errors provide an eγcient, incremental way of
shifting and choosing between Monte Carlo and TD methods. The n-step methods of
Chapter 7 also enabled this, but eligibility trace methods are more general, often faster to
learn, and offer different computational complexity tradeoffs. This chapter has offered an
introduction to the elegant, emerging theoretical understanding of eligibility traces for on-
and off-policy learning and for variable bootstrapping and discounting. One aspect of this
elegant theory is true online methods, which exactly reproduce the behavior of expensive
ideal methods while retaining the computational congeniality of conventional TD methods.
Another aspect is the possibility of derivations that automatically convert from intuitive
forward-view methods to more eγcient incremental backward-view algorithms. We
illustrated this general idea in a derivation that started with a classical, expensive Monte
Carlo algorithm and ended with a cheap incremental non-TD implementation using the
same novel eligibility trace used in true online TD methods.
As we mentioned in Chapter 5, Monte Carlo methods may have advantages in non-
Markov tasks because they do not bootstrap. Because eligibility traces make TD methods
more like Monte Carlo methods, they also can have advantages in these cases. If one
wants to use TD methods because of their other advantages, but the task is at least
partially non-Markov, then the use of an eligibility trace method is indicated. Eligibility
traces are the first line of defense against both long-delayed rewards and non-Markov
tasks.
By adjusting γ, we can place eligibility trace methods anywhere along a continuum
from Monte Carlo to one-step TD methods. Where shall we place them? We do not yet
have a good theoretical answer to this question, but a clear empirical answer appears to
be emerging. On tasks with many steps per episode, or many steps within the half-life of
discounting, it appears significantly better to use eligibility traces than not to (e.g., see
Figure 12.14). On the other hand, if the traces are so long as to produce a pure Monte
Carlo method, or nearly so, then performance degrades sharply. An intermediate mixture
appears to be the best choice. Eligibility traces should be used to bring us toward Monte
Carlo methods, but not all the way there. In the future it may be possible to more finely
vary the trade-off between TD and Monte Carlo methods by using variable γ, but at
present it is not clear how this can be done reliably and usefully.
Methods using eligibility traces require more computation than one-step methods, but
in return they offer significantly faster learning, particularly when rewards are delayed by
many steps. Thus it often makes sense to use eligibility traces when data are scarce and
cannot be repeatedly processed, as is often the case in online applications. On the other
hand, in off-line applications in which data can be generated cheaply, perhaps from an
inexpensive simulation, then it often does not pay to use eligibility traces. In these cases
the objective is not to get more out of a limited amount of data, but simply to process as
much data as possible as quickly as possible. In these cases the speedup per datum due to
traces is typically not worth their computational cost, and one-step methods are favored.
accumulating
traces  
0.2
0.3
0.4
0.5
0 0.2 0.4 0.6 0.8 1
!
RANDOM WALK
50
100
150
200
250
300
Failures per
100,000 steps
0 0.2 0.4 0.6 0.8 1
!
CART AND POLE
400
450
500
550
600
650
700
 Steps per
episode
0 0.2 0.4 0.6 0.8 1
!
MOUNTAIN CAR
replacing
traces
150
160
170
180
190
200
210
220
230
240
Cost per
episode
0 0.2 0.4 0.6 0.8 1
!
PUDDLE WORLD
replacing
traces
accumulating
traces 
replacing
traces
accumulating
traces
RMS error
Figure 12.14: The effect of γ on reinforcement learning performance in four different test
problems. In all cases, performance is generally best (a lower number in the graph) at an
intermediate value of γ. The two left panels are applications to simple continuous-state control
tasks using the Sarsa(γ) algorithm and tile coding, with either replacing or accumulating traces
(Sutton, 1996). The upper-right panel is for policy evaluation on a random walk task using TD(γ)
(Singh and Sutton, 1996). The lower right panel is unpublished data for the pole-balancing task
(Example 3.4) from an earlier study (Sutton, 1984).
Bibliographical and Historical Remarks
Eligibility traces came into reinforcement learning via the fecund ideas of Klopf (1972).
Our use of eligibility traces is based on Klopf’s work (Sutton, 1978a, 1978b, 1978c; Barto
and Sutton, 1981a, 1981b; Sutton and Barto, 1981a; Barto, Sutton, and Anderson, 1983;
Sutton, 1984). We may have been the first to use the term “eligibility trace” (Sutton
and Barto, 1981a). The idea that stimuli produce after effects in the nervous system
that are important for learning is very old (see Chapter 14). Some of the earliest uses of
eligibility traces were in the actor–critic methods discussed in Chapter 13 (Barto, Sutton,
and Anderson, 1983; Sutton, 1984).
12.1 Compound updates were called “complex backups” in the first edition of this
book.
The γ-return and its error-reduction properties were introduced by Watkins (1989)
and further developed by Jaakkola, Jordan, and Singh (1994). The random walk
results in this and subsequent sections are new to this text, as are the terms
“forward view” and “backward view.” The notion of a γ-return algorithm was
introduced in the first edition of this text. The more refined treatment presented
here was developed in conjunction with Harm van Seijen (e.g., van Seijen and
Sutton, 2014).
12.2 TD(γ) with accumulating traces was introduced by Sutton (1988, 1984). Con-
vergence in the mean was proved by Dayan (1992), and with probability 1 by
many researchers, including Peng (1993), Dayan and Sejnowski (1994), Tsitsiklis
(1994), and Gurvits, Lin, and Hanson (1994). The bound on the error of the
asymptotic γ-dependent solution of linear TD(γ) is due to Tsitsiklis and Van
Roy (1997).
12.3 Truncated TD methods were developed by Cichosz (1995) and van Seijen (2016).
12.4 The idea of redoing updates was extensively developed by van Seijen, originally
under the name “best-match learning” (van Seijen, 2011; van Seijen, Whiteson,
van Hasselt, and Weiring, 2011).
12.5 True online TD(γ) is primarily due to Harm van Seijen (van Seijen and Sutton,
2014; van Seijen et al., 2016) though some of its key ideas were discovered
independently by Hado van Hasselt (personal communication). The name “dutch
traces” is in recognition of the contributions of both scientists. Replacing traces
are due to Singh and Sutton (1996).
#### 12.6 The material in this section is from van Hasselt and Sutton (2015).

12.7 Sarsa(γ) with accumulating traces was first explored as a control method by
Rummery and Niranjan (1994; Rummery, 1995). True Online Sarsa(γ) was
introduced by van Seijen and Sutton (2014). The algorithm on page 307 was
adapted from van Seijen et al. (2016). The Mountain Car results were made for
this text, except for Figure 12.11 which is adapted from van Seijen and Sutton
(2014).
12.8 Perhaps the first published discussion of variable γ was by Watkins (1989), who
pointed out that the cutting off of the update sequence (Figure 12.12) in his
Q(γ) when a nongreedy action was selected could be implemented by temporarily
setting γ to 0.
Variable γ was introduced in the first edition of this text. The roots of variable γ
are in the work on options (Sutton, Precup, and Singh, 1999) and its precursors
(Sutton, 1995a), becoming explicit in the GQ(γ) paper (Maei and Sutton, 2010),
which also introduced some of these recursive forms for the γ-returns.
A different notion of variable γ has been developed by Yu (2012).
12.9 Off-policy eligibility traces were introduced by Precup et al. (2000, 2001), then
further developed by Bertsekas and Yu (2009), Maei (2011; Maei and Sutton,
2010), Yu (2012), and by Sutton, Mahmood, Precup, and van Hasselt (2014).
The last reference in particular gives a powerful forward view for off-policy TD
methods with general state-dependent γ and γ. The presentation here seems to
be new.
This section ends with an elegant Expected Sarsa(γ) algorithm. Although it is
a natural algorithm, to our knowledge it has not previously been described or
tested in the literature.
12.10 Watkins’s Q(γ) is due to Watkins (1989). The tabular, episodic, off-line version
has been proven convergent by Munos, Stepleton, Harutyunyan, and Bellemare
(2016). Alternative Q(γ) algorithms were proposed by Peng and Williams (1994,
1996) and by Sutton, Mahmood, Precup, and van Hasselt (2014). Tree Backup(γ)
is due to Precup, Sutton, and Singh (2000).
#### 12.11 GTD(γ) is due to Maei (2011). GQ(γ) is due to Maei and Sutton (2010).

HTD(γ) is due to White and White (2016) based on the one-step HTD algorithm
introduced by Hackman (2012). The latest developments in the theory of
Gradient-TD methods are by Yu (2017). Emphatic TD(γ) was introduced by
Sutton, Mahmood, and White (2016), who proved its stability. Yu (2015, 2016)
proved its convergence, and the algorithm was developed further by Hallak et
al. (2015, 2016).

## 推荐学习资源

- [Sutton & Barto《Reinforcement Learning: An Introduction》第 5、6 章](https://incompleteideas.net/book/the-book-2nd.html)
- [David Silver RL 课程：Lecture 4 Model-Free Prediction](https://www.davidsilver.uk/teaching/)
- [TD(λ) 与资格迹讲解](https://www.youtube.com/watch?v=asrL5V6vK3s)

## 关联技能点

→ `rl-mdp`、`rl-pg`、`dqn`、`rl-ppo`、`ad-filter`

