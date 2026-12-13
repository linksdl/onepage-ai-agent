+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "动态规划求解 MDP"
skill_id = "dp-rl"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 3
description = "动态规划求解 MDP：贝尔曼期望方程与最优方程做策略评估，策略迭代与值迭代求最优策略，基于压缩映射的收敛性。"
math = true
+++

# 动态规划求解 MDP

> **等级**：入门 ｜ **子领域**：强化学习 ｜ **技能 ID**：`dp-rl`

## 技能概述

动态规划（Dynamic Programming）在**已知环境模型**（转移概率 $P$ 与奖励 $R$）的前提下精确求解有限 MDP 的最优策略。两个要素是**策略评估**（算出给定策略的价值函数）与**策略改进**（对价值贪心得到更好的策略）；交替执行即**策略迭代**，把评估压到一步并直接对最优贝尔曼算子迭代即**值迭代**。它给无方法（蒙特卡洛、TD）提供了理论参照。

```mermaid
flowchart TD
  A[已知模型的 MDP] --> B{求解算法}
  B -->|策略迭代| C[策略评估: 迭代贝尔曼期望方程到收敛]
  C --> D[策略改进: 对 V 贪心]
  D --> E{策略是否变化}
  E -->|是| C
  E -->|否| F[最优策略]
  B -->|值迭代| G[直接迭代贝尔曼最优方程]
  G --> H{‖V_k+1 − V_k‖ < ε}
  H -->|否| G
  H -->|是| F
```

## 关键公式

- **贝尔曼期望方程**：$v_\pi(s)=\sum_a \pi(a|s)\sum_{s'}P(s'|s,a)\left[R(s,a,s')+\gamma v_\pi(s')\right]$。
- **贝尔曼最优方程**：$v_*(s)=\max_a\sum_{s'}P(s'|s,a)\left[R(s,a,s')+\gamma v_*(s')\right]$。
- **值迭代**：$V_{k+1}(s)=\max_a\sum_{s'}P(s'|s,a)\left[R+\gamma V_k(s')\right]$，贝尔曼最优算子 $\mathcal{T}^*$ 是模 $\gamma$ 的压缩映射，故必收敛且误差 $\|V_k-v_*\|\le \gamma^k\|V_0-v_*\|$。
- **截断值迭代误差界**：若 $\|V_k-V_{k+1}\|<\epsilon$ 则 $\|V_k-v_*\|\le \frac{\epsilon\gamma}{1-\gamma}$。

## 算法对比

| 算法 | 每轮做什么 | 收敛 | 适用 |
|---|---|---|---|
| 策略评估 | 迭代期望方程 | 线性收敛 | 评估给定策略 |
| 策略迭代 | 完整评估 + 贪心改进 | 有限步收敛 | 状态较少 |
| 值迭代 | 单步最优算子 | 渐近收敛 | 最常用 |
| 广义策略迭代 | 评估与改进任意交错 | 收敛 | 统一视角 |

## 关联技能点

→ `rl-mdp`、`mc-td`、`dqn`、`bandit`

<!-- course-full-migration:hrl:lesson4:start -->

## 动手学强化学习 · 第4章 动态规划算法

教程链接：[动态规划算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第4章-动态规划算法.ipynb)

基于动态规划的强化学习算法主要有两种：一是**策略迭代**（policy iteration），二是**价值迭代**（value iteration）。其中，策略迭代由两部分组成：**策略评估**（policy evaluation）和**策略提升**（policy improvement）。具体来说，策略迭代中的策略评估使用贝尔曼期望方程来得到一个策略的状态价值函数，这是一个动态规划的过程；而价值迭代直接使用贝尔曼最优方程来进行动态规划，得到最终的最优状态价值。

基于动态规划的这两种强化学习算法要求事先知道环境的状态转移函数和奖励函数，也就是需要知道整个马尔可夫决策过程。在这样一个白盒环境中，不需要通过智能体和环境的大量交互来学习，可以直接用动态规划求解状态价值函数。但是，现实中的白盒环境很少，这也是动态规划算法的局限之处，我们无法将其运用到很多实际场景中。另外，策略迭代和价值迭代通常只适用于有限马尔可夫决策过程，即状态空间和动作空间是离散且有限的。

### 1. 悬崖漫步环境

将使用策略迭代和价值迭代来求解悬崖漫步（Cliff Walking）这个环境中的最优策略。

它要求一个智能体从起点出发，避开悬崖行走，最终到达目标位置。有一个 4×12 的网格世界，每一个网格表示一个状态。智能体的起点是左下角的状态，目标是右下角的状态，智能体在每一个状态都可以采取 4 种动作：上、下、左、右。如果智能体采取动作后触碰到边界墙壁则状态不发生改变，否则就会相应到达下一个状态。环境中有一段悬崖，智能体掉入悬崖或到达目标状态都会结束动作并回到起点，也就是说掉入悬崖或者达到目标状态是终止状态。智能体每走一步的奖励是 −1，掉入悬崖的奖励是 −100。

```python
import copy

class CliffWalkingEnv:
    """ 悬崖漫步环境"""
    def __init__(self, ncol:int=12, nrow:int=4):
        self.ncol = ncol  # 定义网格世界的列
        self.nrow = nrow  # 定义网格世界的行
        # 转移矩阵P[state][action] = [(p, next_state, reward, done)]包含下一个状态和奖励
        self.P = self.createP()

    def createP(self) -> list:
        # 初始化
        P = [[[] for j in range(4)] for i in range(self.nrow * self.ncol)]
        # 4种动作, change[0]:上,change[1]:下, change[2]:左, change[3]:右。
        # 坐标系原点(0,0)定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        for i in range(self.nrow):
            for j in range(self.ncol):
                for a in range(4):
                    # 位置在悬崖或者目标状态,因为无法继续交互,任何动作奖励都为0
                    if i == self.nrow - 1 and j > 0:
                        P[i * self.ncol + j][a] = [(1, i * self.ncol + j, 0, True)]
                        continue
                    # 其他位置
                    next_x = min(self.ncol - 1, max(0, j + change[a][0]))
                    next_y = min(self.nrow - 1, max(0, i + change[a][1]))
                    next_state = next_y * self.ncol + next_x
                    reward = -1
                    done = False
                    # 下一个位置在悬崖或者终点
                    if next_y == self.nrow - 1 and next_x > 0:
                        done = True
                        if next_x != self.ncol - 1:  # 下一个位置在悬崖
                            reward = -100
                    P[i * self.ncol + j][a] = [(1, next_state, reward, done)]
        return P
```

### 2. 策略迭代算法

```python
class PolicyIteration:
    """ 策略迭代算法 """
    def __init__(self, env:CliffWalkingEnv, theta:float, gamma:float):
        self.env = env
        self.v = [0] * self.env.ncol * self.env.nrow  # 初始化价值为0
        self.pi = [[0.25, 0.25, 0.25, 0.25]
                   for i in range(self.env.ncol * self.env.nrow)]  # 初始化为均匀随机策略
        self.theta = theta  # 策略评估收敛阈值
        self.gamma = gamma  # 折扣因子

    def policy_evaluation(self):  # 策略评估
        cnt = 1  # 计数器
        while 1:
            max_diff = 0
            new_v = [0] * self.env.ncol * self.env.nrow
            for s in range(self.env.ncol * self.env.nrow):
                qsa_list = []  # 开始计算状态s下的所有Q(s,a)价值
                for a in range(4):
                    qsa = 0
                    for res in self.env.P[s][a]:
                        p, next_state, r, done = res
                        qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                        # 本章环境比较特殊,奖励和下一个状态有关,所以需要和状态转移概率相乘
                    qsa_list.append(self.pi[s][a] * qsa)
                new_v[s] = sum(qsa_list)  # 状态价值函数和动作价值函数之间的关系
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            if max_diff < self.theta: break  # 满足收敛条件,退出评估迭代
            cnt += 1
        print("策略评估进行%d轮后完成" % cnt)

    def policy_improvement(self) -> list:  # 策略提升
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = []
            for a in range(4):
                qsa = 0
                for res in self.env.P[s][a]:
                    p, next_state, r, done = res
                    qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                qsa_list.append(qsa)
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)  # 计算有几个动作得到了最大的Q值
            # 让这些动作均分概率
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]
        print("策略提升完成")
        return self.pi

    def policy_iteration(self):  # 策略迭代
        while 1:
            self.policy_evaluation()
            old_pi = copy.deepcopy(self.pi)  # 将列表进行深拷贝,方便接下来进行比较
            new_pi = self.policy_improvement()
            if old_pi == new_pi: break
```

```python
def print_agent(agent:PolicyIteration, action_meaning:list[str], disaster:list=[], end:list =[]):
    print("状态价值：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 为了输出美观,保持输出6个字符
            print('%6.6s' % ('%.3f' % agent.v[i * agent.env.ncol + j]), end=' ')
        print()

    print("策略：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 一些特殊的状态,例如悬崖漫步中的悬崖
            if (i * agent.env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * agent.env.ncol + j) in end:  # 目标状态
                print('EEEE', end=' ')
            else:
                a = agent.pi[i * agent.env.ncol + j]
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()

env = CliffWalkingEnv()
action_meaning = ['^', 'v', '<', '>']
theta = 0.001
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, list(range(37, 47)), [47])
```

### 3. 价值迭代算法

价值迭代可以看成一种动态规划过程，它利用的是贝尔曼最优方程，它可以被认为是一种策略评估只进行了一轮更新的策略迭代算法。需要注意的是，价值迭代中不存在显式的策略，我们只维护一个状态价值函数。

```python
class ValueIteration:
    """ 价值迭代算法 """
    def __init__(self, env:CliffWalkingEnv, theta:float, gamma:float):
        self.env = env
        self.v = [0] * self.env.ncol * self.env.nrow  # 初始化价值为0
        self.theta = theta  # 价值收敛阈值
        self.gamma = gamma
        # 价值迭代结束后得到的策略
        self.pi = [None for i in range(self.env.ncol * self.env.nrow)]

    def value_iteration(self):
        cnt = 0
        while 1:
            max_diff = 0
            new_v = [0] * self.env.ncol * self.env.nrow
            for s in range(self.env.ncol * self.env.nrow):
                qsa_list = []  # 开始计算状态s下的所有Q(s,a)价值
                for a in range(4):
                    qsa = 0
                    for res in self.env.P[s][a]:
                        p, next_state, r, done = res
                        qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                    qsa_list.append(qsa)  
                new_v[s] = max(qsa_list)    # 这一行和下一行代码是价值迭代和策略迭代的主要区别
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            if max_diff < self.theta: break  # 满足收敛条件,退出评估迭代
            cnt += 1
        print("价值迭代一共进行%d轮" % cnt)
        self.get_policy()

    def get_policy(self):  # 根据价值函数导出一个贪婪策略
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = []
            for a in range(4):
                qsa = 0
                for res in self.env.P[s][a]:
                    p, next_state, r, done = res
                    qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                qsa_list.append(qsa)
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)  # 计算有几个动作得到了最大的Q值
            # 让这些动作均分概率
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]

env = CliffWalkingEnv()
action_meaning = ['^', 'v', '<', '>']
theta = 0.001
gamma = 0.9
agent = ValueIteration(env, theta, gamma)
agent.value_iteration()
print_agent(agent, action_meaning, list(range(37, 47)), [47])
```

### 4. 冰湖环境

冰湖是 OpenAI Gym 库中的一个环境。冰湖环境和悬崖漫步环境相似，也是一个网格世界，大小为$4 \times 4$。每一个方格是一个状态，智能体起点状态$S$在左上角，目标状态$G$在右下角，中间还有若干冰洞$H$。在每一个状态都可以采取上、下、左、右 4 个动作。由于智能体在冰面行走，因此每次行走都有一定的概率滑行到附近的其它状态，并且到达冰洞或目标状态时行走会提前结束。每一步行走的奖励是 0，到达目标的奖励是 1。

```python
import gym
env = gym.make("FrozenLake-v1")  # 创建环境
env = env.unwrapped  # 解封装才能访问状态转移矩阵P
env.render()  # 环境渲染,通常是弹窗显示或打印出可视化的环境

holes = set()
ends = set()
for s in env.P:
    for a in env.P[s]:
        for s_ in env.P[s][a]:
            if s_[2] == 1.0:  # 获得奖励为1,代表是目标
                ends.add(s_[1])
            if s_[3] == True:
                holes.add(s_[1])
holes = holes - ends
print("冰洞的索引:", holes)
print("目标的索引:", ends)

for a in env.P[14]:  # 查看目标左边一格的状态转移信息
    print(env.P[14][a])
```

根据第 15 个状态（即目标左边一格，数组下标索引为 14）的信息，我们可以看到每个动作都会等概率“滑行”到 3 种可能的结果，这一点和悬崖漫步环境是不一样的。

```python
# 这个动作意义是Gym库针对冰湖环境事先规定好的
action_meaning = ['<', 'v', '>', '^']
theta = 1e-5
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])
```

```python
action_meaning = ['<', 'v', '>', '^']
theta = 1e-5
gamma = 0.9
agent = ValueIteration(env, theta, gamma)
agent.value_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])
```

<!-- course-full-migration:hrl:lesson4:end -->

<!-- course-full-migration:hrl-code:lesson4:start -->

## 动手学强化学习 · 第4章 动态规划算法 · 代码

```python
import copy

class CliffWalkingEnv:
    """ 悬崖漫步环境"""
    def __init__(self, ncol=12, nrow=4):
        self.ncol = ncol  # 定义网格世界的列
        self.nrow = nrow  # 定义网格世界的行
        # 转移矩阵P[state][action] = [(p, next_state, reward, done)]包含下一个状态和奖励
        self.P = self.createP()

    def createP(self):
        # 初始化
        P = [[[] for j in range(4)] for i in range(self.nrow * self.ncol)]
        # 4种动作, change[0]:上,change[1]:下, change[2]:左, change[3]:右。坐标系原点(0,0)
        # 定义在左上角
        change = [[0, -1], [0, 1], [-1, 0], [1, 0]]
        for i in range(self.nrow):
            for j in range(self.ncol):
                for a in range(4):
                    # 位置在悬崖或者目标状态,因为无法继续交互,任何动作奖励都为0
                    if i == self.nrow - 1 and j > 0:
                        P[i * self.ncol + j][a] = [(1, i * self.ncol + j, 0,
                                                    True)]
                        continue
                    # 其他位置
                    next_x = min(self.ncol - 1, max(0, j + change[a][0]))
                    next_y = min(self.nrow - 1, max(0, i + change[a][1]))
                    next_state = next_y * self.ncol + next_x
                    reward = -1
                    done = False
                    # 下一个位置在悬崖或者终点
                    if next_y == self.nrow - 1 and next_x > 0:
                        done = True
                        if next_x != self.ncol - 1:  # 下一个位置在悬崖
                            reward = -100
                    P[i * self.ncol + j][a] = [(1, next_state, reward, done)]
        return P
```

```python
class PolicyIteration:
    """ 策略迭代算法 """
    def __init__(self, env, theta, gamma):
        self.env = env
        self.v = [0] * self.env.ncol * self.env.nrow  # 初始化价值为0
        self.pi = [[0.25, 0.25, 0.25, 0.25]
                   for i in range(self.env.ncol * self.env.nrow)]  # 初始化为均匀随机策略
        self.theta = theta  # 策略评估收敛阈值
        self.gamma = gamma  # 折扣因子

    def policy_evaluation(self):  # 策略评估
        cnt = 1  # 计数器
        while 1:
            max_diff = 0
            new_v = [0] * self.env.ncol * self.env.nrow
            for s in range(self.env.ncol * self.env.nrow):
                qsa_list = []  # 开始计算状态s下的所有Q(s,a)价值
                for a in range(4):
                    qsa = 0
                    for res in self.env.P[s][a]:
                        p, next_state, r, done = res
                        qsa += p * (r + self.gamma * self.v[next_state] *
                                    (1 - done))
                        # 本章环境比较特殊,奖励和下一个状态有关,所以需要和状态转移概率相乘
                    qsa_list.append(self.pi[s][a] * qsa)
                new_v[s] = sum(qsa_list)  # 状态价值函数和动作价值函数之间的关系
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            if max_diff < self.theta: break  # 满足收敛条件,退出评估迭代
            cnt += 1
        print("策略评估进行%d轮后完成" % cnt)

    def policy_improvement(self):  # 策略提升
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = []
            for a in range(4):
                qsa = 0
                for res in self.env.P[s][a]:
                    p, next_state, r, done = res
                    qsa += p * (r + self.gamma * self.v[next_state] *
                                (1 - done))
                qsa_list.append(qsa)
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)  # 计算有几个动作得到了最大的Q值
            # 让这些动作均分概率
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]
        print("策略提升完成")
        return self.pi

    def policy_iteration(self):  # 策略迭代
        while 1:
            self.policy_evaluation()
            old_pi = copy.deepcopy(self.pi)  # 将列表进行深拷贝,方便接下来进行比较
            new_pi = self.policy_improvement()
            if old_pi == new_pi: break
```

```python
def print_agent(agent, action_meaning, disaster=[], end=[]):
    print("状态价值：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 为了输出美观,保持输出6个字符
            print('%6.6s' % ('%.3f' % agent.v[i * agent.env.ncol + j]),
                  end=' ')
        print()

    print("策略：")
    for i in range(agent.env.nrow):
        for j in range(agent.env.ncol):
            # 一些特殊的状态,例如悬崖漫步中的悬崖
            if (i * agent.env.ncol + j) in disaster:
                print('****', end=' ')
            elif (i * agent.env.ncol + j) in end:  # 目标状态
                print('EEEE', end=' ')
            else:
                a = agent.pi[i * agent.env.ncol + j]
                pi_str = ''
                for k in range(len(action_meaning)):
                    pi_str += action_meaning[k] if a[k] > 0 else 'o'
                print(pi_str, end=' ')
        print()

env = CliffWalkingEnv()
action_meaning = ['^', 'v', '<', '>']
theta = 0.001
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, list(range(37, 47)), [47])

# 策略评估进行60轮后完成
# 策略提升完成
# 策略评估进行72轮后完成
# 策略提升完成
# 策略评估进行44轮后完成
# 策略提升完成
# 策略评估进行12轮后完成
# 策略提升完成
# 策略评估进行1轮后完成
# 策略提升完成
# 状态价值：
# -7.712 -7.458 -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710
# -7.458 -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710 -1.900
# -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710 -1.900 -1.000
# -7.458  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000
# 策略：
# ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovoo
# ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovoo
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ^ooo **** **** **** **** **** **** **** **** **** **** EEEE
```

```python
class ValueIteration:
    """ 价值迭代算法 """
    def __init__(self, env, theta, gamma):
        self.env = env
        self.v = [0] * self.env.ncol * self.env.nrow  # 初始化价值为0
        self.theta = theta  # 价值收敛阈值
        self.gamma = gamma
        # 价值迭代结束后得到的策略
        self.pi = [None for i in range(self.env.ncol * self.env.nrow)]

    def value_iteration(self):
        cnt = 0
        while 1:
            max_diff = 0
            new_v = [0] * self.env.ncol * self.env.nrow
            for s in range(self.env.ncol * self.env.nrow):
                qsa_list = []  # 开始计算状态s下的所有Q(s,a)价值
                for a in range(4):
                    qsa = 0
                    for res in self.env.P[s][a]:
                        p, next_state, r, done = res
                        qsa += p * (r + self.gamma * self.v[next_state] *
                                    (1 - done))
                    qsa_list.append(qsa)  # 这一行和下一行代码是价值迭代和策略迭代的主要区别
                new_v[s] = max(qsa_list)
                max_diff = max(max_diff, abs(new_v[s] - self.v[s]))
            self.v = new_v
            if max_diff < self.theta: break  # 满足收敛条件,退出评估迭代
            cnt += 1
        print("价值迭代一共进行%d轮" % cnt)
        self.get_policy()

    def get_policy(self):  # 根据价值函数导出一个贪婪策略
        for s in range(self.env.nrow * self.env.ncol):
            qsa_list = []
            for a in range(4):
                qsa = 0
                for res in self.env.P[s][a]:
                    p, next_state, r, done = res
                    qsa += p * (r + self.gamma * self.v[next_state] * (1 - done))
                qsa_list.append(qsa)
            maxq = max(qsa_list)
            cntq = qsa_list.count(maxq)  # 计算有几个动作得到了最大的Q值
            # 让这些动作均分概率
            self.pi[s] = [1 / cntq if q == maxq else 0 for q in qsa_list]

# env = CliffWalkingEnv()
# action_meaning = ['^', 'v', '<', '>']
# theta = 0.001
# gamma = 0.9
# agent = ValueIteration(env, theta, gamma)
# agent.value_iteration()
# print_agent(agent, action_meaning, list(range(37, 47)), [47])

# 价值迭代一共进行14轮
# 状态价值：
# -7.712 -7.458 -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710
# -7.458 -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710 -1.900
# -7.176 -6.862 -6.513 -6.126 -5.695 -5.217 -4.686 -4.095 -3.439 -2.710 -1.900 -1.000
# -7.458  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000  0.000
# 策略：
# ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovoo
# ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovo> ovoo
# ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ooo> ovoo
# ^ooo **** **** **** **** **** **** **** **** **** **** EEEE
```

```python
import gym
env = gym.make("FrozenLake-v0")  # 创建环境
env = env.unwrapped  # 解封装才能访问状态转移矩阵P
env.render()  # 环境渲染,通常是弹窗显示或打印出可视化的环境

holes = set()
ends = set()
for s in env.P:
    for a in env.P[s]:
        for s_ in env.P[s][a]:
            if s_[2] == 1.0:  # 获得奖励为1,代表是目标
                ends.add(s_[1])
            if s_[3] == True:
                holes.add(s_[1])
holes = holes - ends
print("冰洞的索引:", holes)
print("目标的索引:", ends)

for a in env.P[14]:  # 查看目标左边一格的状态转移信息
    print(env.P[14][a])

# SFFF
# FHFH
# FFFH
# HFFG
# 冰洞的索引: {11, 12, 5, 7}
# 目标的索引: {15}
# [(0.3333333333333333, 10, 0.0, False), (0.3333333333333333, 13, 0.0, False),
#  (0.3333333333333333, 14, 0.0, False)]
# [(0.3333333333333333, 13, 0.0, False), (0.3333333333333333, 14, 0.0, False),
#  (0.3333333333333333, 15, 1.0, True)]
# [(0.3333333333333333, 14, 0.0, False), (0.3333333333333333, 15, 1.0, True),
#  (0.3333333333333333, 10, 0.0, False)]
# [(0.3333333333333333, 15, 1.0, True), (0.3333333333333333, 10, 0.0, False),
#  (0.3333333333333333, 13, 0.0, False)]
```

```python
# 这个动作意义是Gym库针对冰湖环境事先规定好的
action_meaning = ['<', 'v', '>', '^']
theta = 1e-5
gamma = 0.9
agent = PolicyIteration(env, theta, gamma)
agent.policy_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])

# 策略评估进行25轮后完成
# 策略提升完成
# 策略评估进行58轮后完成
# 策略提升完成
# 状态价值：
#  0.069  0.061  0.074  0.056
#  0.092  0.000  0.112  0.000
#  0.145  0.247  0.300  0.000
#  0.000  0.380  0.639  0.000
# 策略：
# <ooo ooo^ <ooo ooo^
# <ooo **** <o>o ****
# ooo^ ovoo <ooo ****
# **** oo>o ovoo EEEE
```

```python
action_meaning = ['<', 'v', '>', '^']
theta = 1e-5
gamma = 0.9
agent = ValueIteration(env, theta, gamma)
agent.value_iteration()
print_agent(agent, action_meaning, [5, 7, 11, 12], [15])

# 价值迭代一共进行60轮
# 状态价值：
#  0.069  0.061  0.074  0.056
#  0.092  0.000  0.112  0.000
#  0.145  0.247  0.300  0.000
#  0.000  0.380  0.639  0.000
# 策略：
# <ooo ooo^ <ooo ooo^
# <ooo **** <o>o ****
# ooo^ ovoo <ooo ****
# **** oo>o ovoo EEEE
```

<!-- course-full-migration:hrl-code:lesson4:end -->

<!-- course-full-migration:rl-book:ch4 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 4 Dynamic Programming

The term dynamic programming (DP) refers to a collection of algorithms that can be
used to compute optimal policies given a perfect model of the environment as a Markov
decision process (MDP). Classical DP algorithms are of limited utility in reinforcement
learning both because of their assumption of a perfect model and because of their great
computational expense, but they are still important theoretically. DP provides an essential
foundation for the understanding of the methods presented in the rest of this book. In
fact, all of these methods can be viewed as attempts to achieve much the same effect as
DP, only with less computation and without assuming a perfect model of the environment.
Starting with this chapter, we usually assume that the environment is a finite MDP.
That is, we assume that its state, action, and reward sets, S, A, and R, are finite, and
that its dynamics are given by a set of probabilities p(s0,r|s, a), for all s 2S, a 2A(s),
r 2R, and s0 2S+ (S+ is S plus a terminal state if the problem is episodic). Although
DP ideas can be applied to problems with continuous state and action spaces, exact
solutions are possible only in special cases. A common way of obtaining approximate
solutions for tasks with continuous states and actions is to quantize the state and action
spaces and then apply finite-state DP methods. The methods we explore in Part II are
applicable to continuous problems and are a significant extension of that approach.
The key idea of DP, and of reinforcement learning generally, is the use of value functions
to organize and structure the search for good policies. In this chapter we show how DP
can be used to compute the value functions defined in Chapter 3. As discussed there, we
can easily obtain optimal policies once we have found the optimal value functions, v∗ or
q∗, which satisfy the Bellman optimality equations:
v∗(s) = max a E[Rt+1 + γv∗(St+1) | St = s, At = a]
= max
a
X
s0 ,r
p(s0,r|s, a) h r + γv∗(s0) i , (4.1)
or
q∗(s, a)=E
h
Rt+1 + γ max a0 q∗(St+1,a0) γγγSt = s, At = a i
=
X
s0 ,r
p(s0,r|s, a) h r + γ max
a0
q∗(s0,a0) i , (4.2)
for all s 2S, a 2A(s), and s0 2S+. As we shall see, DP algorithms are obtained by
turning Bellman equations such as these into assignments, that is, into update rules for
improving approximations of the desired value functions.
#### 4.1 Policy Evaluation (Prediction)

First we consider how to compute the state-value function vπ for an arbitrary policy π.
This is called policy evaluation in the DP literature. We also refer to it as the prediction
problem. Recall from Chapter 3 that, for all s 2S,
vπ (s) .= Eπ[Gt | St = s]
= Eπ[Rt+1 + γGt+1 | St = s] (from (3.9))
= Eπ[Rt+1 + γvπ (St+1) | St = s] (4.3)
=
X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a) h r + γvπ (s0) i , (4.4)
where π(a|s) is the probability of taking action a in state s under policy π, and the
expectations are subscripted by π to indicate that they are conditional on π being followed.
The existence and uniqueness of vπ are guaranteed as long as either γ<1 or eventual
termination is guaranteed from all states under the policy π.
If the environment’s dynamics are completely known, then (4.4) is a system of |S|
simultaneous linear equations in |S| unknowns (the vπ (s), s 2S). In principle, its solution
is a straightforward, if tedious, computation. For our purposes, iterative solution methods
are most suitable. Consider a sequence of approximate value functions v0,v1,v2,...,
each mapping S+ to R (the real numbers). The initial approximation, v0, is chosen
arbitrarily (except that the terminal state, if any, must be given value 0), and each
successive approximation is obtained by using the Bellman equation for vπ (4.4) as an
update rule:
vk+1(s) .= Eπ[Rt+1 + γvk(St+1) | St = s]
=
X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a) h r + γvk(s0) i , (4.5)
for all s 2S. Clearly, vk = vπ is a fixed point for this update rule because the Bellman
equation for vπ assures us of equality in this case. Indeed, the sequence {vk} can be
shown in general to converge to vπ as k !1under the same conditions that guarantee
the existence of vπ . This algorithm is called iterative policy evaluation.
To produce each successive approximation, vk+1 from vk, iterative policy evaluation
applies the same operation to each state s: it replaces the old value of s with a new value
obtained from the old values of the successor states of s, and the expected immediate
rewards, along all the one-step transitions possible under the policy being evaluated. We
call this kind of operation an expected update. Each iteration of iterative policy evaluation
updates the value of every state once to produce the new approximate value function
vk+1. There are several different kinds of expected updates, depending on whether a
state (as here) or a state–action pair is being updated, and depending on the precise way
the estimated values of the successor states are combined. All the updates done in DP
algorithms are called expected updates because they are based on an expectation over all
possible next states rather than on a sample next state. The nature of an update can
be expressed in an equation, as above, or in a backup diagram like those introduced in
Chapter 3. For example, the backup diagram corresponding to the expected update used
in iterative policy evaluation is shown on page 59.
To write a sequential computer program to implement iterative policy evaluation as
given by (4.5) you would have to use two arrays, one for the old values, vk(s), and one
for the new values, vk+1(s). With two arrays, the new values can be computed one by
one from the old values without the old values being changed. Alternatively, you could
use one array and update the values “in place,” that is, with each new value immediately
overwriting the old one. Then, depending on the order in which the states are updated,
sometimes new values are used instead of old ones on the right-hand side of (4.5). This
in-place algorithm also converges to vπ ; in fact, it usually converges faster than the
two-array version, as you might expect, because it uses new data as soon as they are
available. We think of the updates as being done in a sweep through the state space. For
the in-place algorithm, the order in which states have their values updated during the
sweep has a significant influence on the rate of convergence. We usually have the in-place
version in mind when we think of DP algorithms.
A complete in-place version of iterative policy evaluation is shown in pseudocode in
the box below. Note how it handles termination. Formally, iterative policy evaluation
converges only in the limit, but in practice it must be halted short of this. The pseudocode
tests the quantity maxs2S |vk+1(s)γvk(s)| after each sweep and stops when it is suγciently
small.
Iterative Policy Evaluation, for estimating V πvπ
Input π, the policy to be evaluated
Algorithm parameter: a small threshold θ>0 determining accuracy of estimation
Initialize V (s) arbitrarily, for s 2S, and V (terminal)to0
Loop:
γ  0
Loop for each s 2S:
v  V (s)
V (s)  P a π(a|s) P s0 ,r p(s0,r|s, a) × r + γV (s0) ∗
γ  max(γ, |v γV (s)|)
until γ <θ
Example 4.1 Consider the 4×4 gridworld shown below.
actions
r  =  !1
on all transitions
1 2 3
4 5 6 7
8 9 1011
121314
Rt=γ1
The nonterminal states are S = {1, 2,...,14}. There are four actions possible in each
state, A = {up, down, right, left}, which deterministically cause the corresponding
state transitions, except that actions that would take the agent off the grid in fact leave
the state unchanged. Thus, for instance, p(6, γ1|5, right) = 1, p(7, γ1|7, right) = 1,
and p(10,r|5, right) = 0 for all r 2R. This is an undiscounted, episodic task. The
reward is γ1 on all transitions until the terminal state is reached. The terminal state is
shaded in the figure (although it is shown in two places, it is formally one state). The
expected reward function is thus r(s, a, s0)=γ1 for all states s, s0 and actions a. Suppose
the agent follows the equiprobable random policy (all actions equally likely). The left side
of Figure 4.1 shows the sequence of value functions {vk} computed by iterative policy
evaluation. The final estimate is in fact vπ , which in this case gives for each state the
negation of the expected number of steps from that state until termination.
Exercise 4.1 In Example 4.1, if π is the equiprobable random policy, what is qπ (11, down)?
What is qπ (7, down)? ∗
Exercise 4.2 In Example 4.1, suppose a new state 15 is added to the gridworld just below
state 13, and its actions, left, up, right, and down, take the agent to states 12, 13, 14,
and 15, respectively. Assume that the transitions from the original states are unchanged.
What, then, is vπ (15) for the equiprobable random policy? Now suppose the dynamics of
state 13 are also changed, such that action down from state 13 takes the agent to the new
state 15. What is vπ (15) for the equiprobable random policy in this case? ∗
Exercise 4.3 What are the equations analogous to (4.3), (4.4), and (4.5), but for action-
value functions instead of state-value functions? ∗
#### 4.2 Policy Improvement

Our reason for computing the value function for a policy is to help find better policies.
Suppose we have determined the value function vπ for an arbitrary deterministic policy
π. For some state s we would like to know whether or not we should change the policy
to deterministically choose an action a 6= π(s). We know how good it is to follow the
current policy from s—that is vπ (s)—but would it be better or worse to change to the
new policy? One way to answer this question is to consider selecting a in s and thereafter
 0.0 0.0 0.0
 0.0 0.0 0.0 0.0
 0.0 0.0 0.0 0.0
 0.0 0.0 0.0
-1.0-1.0-1.0
-1.0-1.0-1.0-1.0
-1.0-1.0-1.0-1.0
-1.0-1.0-1.0
-1.7-2.0-2.0
-1.7-2.0-2.0-2.0
-2.0-2.0-2.0-1.7
-2.0-2.0-1.7
-2.4-2.9-3.0
-2.4-2.9-3.0-2.9
-2.9-3.0-2.9-2.4
-3.0-2.9-2.4
-6.1-8.4-9.0
-6.1-7.7-8.4-8.4
-8.4-8.4-7.7-6.1
-9.0-8.4-6.1
-14.-20.-22.
-14.-18.-20.-20.
-20.-20.-18.-14.
-22.-20.-14.
Vk  for the
Random Policy
Greedy Policy
w.r.t. Vk
k = 0
k = 1
k = 2
k = 10
k = !
k = 3
optimal 
policy
random 
policy
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
 0.0
vk
      for the
random policy
vk greedy policy
    w.r.t.vk
Figure 4.1: Convergence of iterative policy evaluation on a small gridworld. The left column is
the sequence of approximations of the state-value function for the random policy (all actions
equally likely). The right column is the sequence of greedy policies corresponding to the value
function estimates (arrows are shown for all actions achieving the maximum, and the numbers
shown are rounded to two significant digits). The last policy is guaranteed only to be an
improvement over the random policy, but in this case it, and all policies after the third iteration,
are optimal.
following the existing policy, π. The value of this way of behaving is
qπ (s, a) .= E[Rt+1 + γvπ (St+1) | St = s, At = a] (4.6)
=
X
s0 ,r
p(s0,r|s, a) h r + γvπ (s0) i .
The key criterion is whether this is greater than or less than vπ (s). If it is greater—that
is, if it is better to select a once in s and thereafter follow π than it would be to follow
π all the time—then one would expect it to be better still to select a every time s is
encountered, and that the new policy would in fact be a better one overall.
That this is true is a special case of a general result called the policy improvement
theorem. Let π and π0 be any pair of deterministic policies such that, for all s 2S,
qπ (s, π0(s)) γvπ (s). (4.7)
Then the policy π0 must be as good as, or better than, π. That is, it must obtain greater
or equal expected return from all states s 2S:
vπ0 (s) γvπ (s). (4.8)
Moreover, if there is strict inequality of (4.7) at any state, then there must be strict
inequality of (4.8) at that state.
The policy improvement theorem applies to the two policies that we considered at the
beginning of this section: an original deterministic policy, π, and a changed policy, π0,
that is identical to π except that π0(s)=a 6= π(s). For states other than s, (4.7) holds
because the two sides are equal. Thus, if qπ (s, a) >vπ (s), then the changed policy is
indeed better than π.
The idea behind the proof of the policy improvement theorem is easy to understand.
Starting from (4.7), we keep expanding the qπ side with (4.6) and reapplying (4.7) until
we get vπ0 (s):
vπ (s) [qπ (s, π0(s))
= E[Rt+1 + γvπ (St+1) | St = s, At = π0(s)] (by (4.6))
= Eπ0[Rt+1 + γvπ (St+1) | St = s]
[Eπ0[Rt+1 + γqπ (St+1,π0(St+1)) | St = s] (by (4.7))
= Eπ0[Rt+1 + γE[Rt+2 + γvπ (St+2)|St+1,At+1 = π0(St+1)] | St = s]
= Eπ0
×
Rt+1 + γRt+2 + γ2vπ (St+2) γγSt = s ∗
[Eπ0
×
Rt+1 + γRt+2 + γ2Rt+3 + γ3vπ (St+3) γγSt = s ∗
...
[Eπ0
×
Rt+1 + γRt+2 + γ2Rt+3 + γ3Rt+4 + ··· γγSt = s ∗
= vπ0 (s).
So far we have seen how, given a policy and its value function, we can easily evaluate
a change in the policy at a single state. It is a natural extension to consider changes at
all states, selecting at each state the action that appears best according to qπ (s, a). In
other words, to consider the new greedy policy, π0, given by
π0(s) .= arg max
a
qπ (s, a)
= arg max
a
E[Rt+1 + γvπ (St+1) | St = s, At = a] (4.9)
= arg max
a
X
s0 ,r
p(s0,r|s, a) h r + γvπ (s0) i ,
where arg maxa denotes the value of a at which the expression that follows is maximized
(with ties broken arbitrarily). The greedy policy takes the action that looks best in the
short term—after one step of lookahead—according to vπ . By construction, the greedy
policy meets the conditions of the policy improvement theorem (4.7), so we know that it
is as good as, or better than, the original policy. The process of making a new policy that
improves on an original policy, by making it greedy with respect to the value function of
the original policy, is called policy improvement.
Suppose the new greedy policy, π0, is as good as, but not better than, the old policy π.
Then vπ = vπ0 , and from (4.9) it follows that for all s 2S:
vπ0 (s) = max a E[Rt+1 + γvπ0 (St+1) | St = s, At = a]
= max
a
X
s0 ,r
p(s0,r|s, a) h r + γvπ0 (s0) i .
But this is the same as the Bellman optimality equation (4.1), and therefore, vπ0 must be
v∗, and both π and π0 must be optimal policies. Policy improvement thus must give us a
strictly better policy except when the original policy is already optimal.
So far in this section we have considered the special case of deterministic policies.
In the general case, a stochastic policy π specifies probabilities, π(a|s), for taking each
action, a, in each state, s. We will not go through the details, but in fact all the ideas of
this section extend easily to stochastic policies. In particular, the policy improvement
theorem carries through as stated for the stochastic case. In addition, if there are ties in
policy improvement steps such as (4.9)—that is, if there are several actions at which the
maximum is achieved—then in the stochastic case we need not select a single action from
among them. Instead, each maximizing action can be given a portion of the probability
of being selected in the new greedy policy. Any apportioning scheme is allowed as long
as all submaximal actions are given zero probability.
The last row of Figure 4.1 shows an example of policy improvement for stochastic
policies. Here the original policy, π, is the equiprobable random policy, and the new
policy, π0, is greedy with respect to vπ . The value function vπ is shown in the bottom-left
diagram and the set of possible π0 is shown in the bottom-right diagram. The states
with multiple arrows in the π0 diagram are those in which several actions achieve the
maximum in (4.9); any apportionment of probability among these actions is permitted.
For any such policy, its state values vπ0 (s) can be seen by inspection to be either γ1, γ2,
or γ3, for all states s 2S, whereas vπ (s) is at most γ14. Thus, vπ0 (s) γvπ (s), for all
s 2S, illustrating policy improvement. Although in this case the new policy π0 happens
to be optimal, in general only an improvement is guaranteed.
#### 4.3 Policy Iteration

Once a policy, π, has been improved using vπ to yield a better policy, π0, we can then
compute vπ0 and improve it again to yield an even better π00. We can thus obtain a
sequence of monotonically improving policies and value functions:
π0
E
γ!vπ0
I
γ!π1
E
γ!vπ1
I
γ!π2
E
γ! · · ·
I
γ!π∗
E
γ!v∗,
where
E
γ! denotes a policy evaluation and
I
γ! denotes a policy improvement. Each
policy is guaranteed to be a strict improvement over the previous one (unless it is already
optimal). Because a finite MDP has only a finite number of deterministic policies, this
process must converge to an optimal policy and the optimal value function in a finite
number of iterations.
This way of finding an optimal policy is called policy iteration. A complete algorithm is
given in the box below. Note that each policy evaluation, itself an iterative computation,
is started with the value function for the previous policy. This typically results in a great
increase in the speed of convergence of policy evaluation (presumably because the value
function changes little from one policy to the next).
Policy Iteration (using iterative policy evaluation) for estimating π ππ∗
1. Initialization
V (s) 2R and π(s) 2A(s) arbitrarily for all s 2S; V (terminal) .=0
2. Policy Evaluation
Loop:
γ  0
Loop for each s 2S:
v  V (s)
V (s)  P s0 ,r p(s0,r|s, π(s)) × r + γV (s0) ∗
γ  max(γ, |v γV (s)|)
until γ <θ(a small positive number determining the accuracy of estimation)
3. Policy Improvement
policy-stable  true
For each s 2S:
old-action  π(s)
π(s)  arg maxa
P
s0 ,r p(s0,r|s, a) × r + γV (s0) ∗
If old-action 6= π(s), then policy-stable  false
If policy-stable, then stop and return V πv∗ and π ππ∗; else go to 2
Example 4.2: Jack’s Car Rental Jack manages two locations for a nationwide car
rental company. Each day, some number of customers arrive at each location to rent cars.
If Jack has a car available, he rents it out and is credited $10 by the national company.
If he is out of cars at that location, then the business is lost. Cars become available for
renting the day after they are returned. To help ensure that cars are available where
they are needed, Jack can move them between the two locations overnight, at a cost of
$2 per car moved. We assume that the number of cars requested and returned at each
location are Poisson random variables, meaning that the probability that the number is
n is γn n! eγγ,whereγ is the expected number. Suppose γ is 3 and 4 for rental requests at
the first and second locations and 3 and 2 for returns. To simplify the problem slightly,
we assume that there can be no more than 20 cars at each location (any additional cars
are returned to the nationwide company, and thus disappear from the problem) and a
maximum of five cars can be moved from one location to the other in one night. We take
the discount rate to be γ =0.9 and formulate this as a continuing finite MDP, where
the time steps are days, the state is the number of cars at each location at the end of
the day, and the actions are the net numbers of cars moved between the two locations
overnight. Figure 4.2 shows the sequence of policies found by policy iteration starting
from the policy that never moves any cars.
4V
612
#Cars at second location
0420
200
20
#Cars at first location
1
1
5
1
2
-4
432
432
3
0
0
5
1
234
1234
0
10 2
34
2
0
12
34
1
3
2
43
2
0
1
34
5
1
4
#Cars at second location
#Cars at first location5
2000 20 vπ4
π0 π1 π2
π3 π4
Figure 4.2: The sequence of policies found by policy iteration on Jack’s car rental problem,
and the final state-value function. The first five diagrams show, for each number of cars at
each location at the end of the day, the number of cars to be moved from the first location to
the second (negative numbers indicate transfers from the second location to the first). Each
successive policy is a strict improvement over the previous policy, and the last policy is optimal.
Policy iteration often converges in surprisingly few iterations, as illustrated in the
example of Jack’s car rental and in the example in Figure 4.1. The bottom-left diagram of
Figure 4.1 shows the value function for the equiprobable random policy, and the bottom-
right diagram shows a greedy policy for this value function. The policy improvement
theorem assures us that these policies are better than the original random policy. In this
case, however, these policies are not just better, but optimal, proceeding to the terminal
states in the minimum number of steps. In this example, policy iteration would find the
optimal policy after just one iteration.
Exercise 4.4 The policy iteration algorithm on page 80 has a subtle bug in that it may
never terminate if the policy continually switches between two or more policies that are
equally good. This is okay for pedagogy, but not for actual use. Modify the pseudocode
so that convergence is guaranteed. ∗
Exercise 4.5 How would policy iteration be defined for action values? Give a complete
algorithm for computing q∗, analogous to that on page 80 for computing v∗. Please pay
special attention to this exercise, because the ideas involved will be used throughout the
rest of the book. ∗
Exercise 4.6 Suppose you are restricted to considering only policies that are "-soft,
meaning that the probability of selecting each action in each state, s, is at least "/|A(s)|.
Describe qualitatively the changes that would be required in each of the steps 3, 2, and 1,
in that order, of the policy iteration algorithm for v∗ on page 80. ∗
Exercise 4.7 (programming) Write a program for policy iteration and re-solve Jack’s car
rental problem with the following changes. One of Jack’s employees at the first location
rides a bus home each night and lives near the second location. She is happy to shuttle
one car to the second location for free. Each additional car still costs $2, as do all cars
moved in the other direction. In addition, Jack has limited parking space at each location.
If more than 10 cars are kept overnight at a location (after any moving of cars), then an
additional cost of $4 must be incurred to use a second parking lot (independent of how
many cars are kept there). These sorts of nonlinearities and arbitrary dynamics often
occur in real problems and cannot easily be handled by optimization methods other than
dynamic programming. To check your program, first replicate the results given for the
original problem. ∗
#### 4.4 Value Iteration

One drawback to policy iteration is that each of its iterations involves policy evaluation,
which may itself be a protracted iterative computation requiring multiple sweeps through
the state set. If policy evaluation is done iteratively, then convergence exactly to vπ
occurs only in the limit. Must we wait for exact convergence, or can we stop short of
that? The example in Figure 4.1 certainly suggests that it may be possible to truncate
policy evaluation. In that example, policy evaluation iterations beyond the first three
have no effect on the corresponding greedy policy.
In fact, the policy evaluation step of policy iteration can be truncated in several ways
without losing the convergence guarantees of policy iteration. One important special
case is when policy evaluation is stopped after just one sweep (one update of each state).
This algorithm is called value iteration. It can be written as a particularly simple update
operation that combines the policy improvement and truncated policy evaluation steps:
vk+1(s) .= max a E[Rt+1 + γvk(St+1) | St = s, At = a]
= max
a
X
s0 ,r
p(s0,r|s, a) h r + γvk(s0) i , (4.10)
for all s 2S. For arbitrary v0,thesequence{vk} can be shown to converge to v∗ under
the same conditions that guarantee the existence of v∗.
Another way of understanding value iteration is by reference to the Bellman optimality
equation (4.1). Note that value iteration is obtained simply by turning the Bellman
optimality equation into an update rule. Also note how the value iteration update is
identical to the policy evaluation update (4.5) except that it requires the maximum to be
taken over all actions. Another way of seeing this close relationship is to compare the
backup diagrams for these algorithms on page 59 (policy evaluation) and on the left of
Figure 3.4 (value iteration). These two are the natural backup operations for computing
vπ and v∗.
Finally, let us consider how value iteration terminates. Like policy evaluation, value
iteration formally requires an infinite number of iterations to converge exactly to v∗.In
practice, we stop once the value function changes by only a small amount in a sweep.
The box below shows a complete algorithm with this kind of termination condition.
Value Iteration, for estimating π ππ∗
Algorithm parameter: a small threshold θ>0 determining accuracy of estimation
Initialize V (s), for all s 2S+, arbitrarily except that V (terminal)=0
Loop:
| γ  0
| Loop for each s 2S:
| v  V (s)
| V (s)  maxa
P
s0 ,r p(s0,r|s, a) × r + γV (s0) ∗
| γ  max(γ, |v γV (s)|)
until γ <θ
Output a deterministic policy, π ππ∗, such that
π(s) = arg maxa
P
s0 ,r p(s0,r|s, a) × r + γV (s0) ∗
Value iteration effectively combines, in each of its sweeps, one sweep of policy evaluation
and one sweep of policy improvement. Faster convergence is often achieved by interposing
multiple policy evaluation sweeps between each policy improvement sweep. In general,
the entire class of truncated policy iteration algorithms can be thought of as sequences
of sweeps, some of which use policy evaluation updates and some of which use value
iteration updates. Because the max operation in (4.10) is the only difference between
these updates, this just means that the max operation is added to some sweeps of policy
evaluation. All of these algorithms converge to an optimal policy for discounted finite
MDPs.
Example 4.3: Gambler’s Problem A gambler has the opportunity to make bets on the
outcomes of a sequence of coin flips. If the coin comes up heads, he wins as many dollars as
he has staked on that flip; if it is tails, he loses his stake. The game ends when the gambler
wins by reaching his goal of $100, or loses by running out of money. On each flip, the gam-
bler must decide what portion of his capital to stake, in integer numbers of dollars. This
problem can be formulated as an undiscounted, episodic, finite MDP. The state is the gam-
bler’s capital, s 2{1, 2,...,99} and the actions are stakes, a 2{0, 1,...,min(s, 100 γs)}.
997550251
1
10
20
30
40
50
1
0
0.2
0.4
0.6
0.8
1
25 50 75 99
Capital
Capital
Value
estimates
Final
policy
(stake)
sweep 1
sweep 2
sweep 3
sweep 32
Final value
function
Figure 4.3: The solution to the gambler’s problem for
ph =0.4. The upper graph shows the value function
found by successive sweeps of value iteration. The
lower graph shows the final policy.
The reward is zero on all transi-
tions except those on which the gam-
bler reaches his goal, when it is +1.
The state-value function then gives
the probability of winning from each
state. A policy is a mapping from
levels of capital to stakes. The opti-
mal policy maximizes the probability
of reaching the goal. Let ph denote
the probability of the coin coming
up heads. If ph is known, then the
entire problem is known and it can
be solved, for instance, by value iter-
ation. Figure 4.3 shows the change
in the value function over successive
sweeps of value iteration, and the
final policy found, for the case of
ph =0.4. This policy is optimal, but
not unique. In fact, there is a whole
family of optimal policies, all corre-
sponding to ties for the argmax ac-
tion selection with respect to the op-
timal value function. Can you guess
what the entire family looks like?
Exercise 4.8 Why does the optimal
policy for the gambler’s problem have such a curious form? In particular, for capital of 50
it bets it all on one flip, but for capital of 51 it does not. Why is this a good policy? ∗
Exercise 4.9 (programming) Implement value iteration for the gambler’s problem and
solve it for ph =0.25 and ph =0.55. In programming, you may find it convenient to
introduce two dummy states corresponding to termination with capital of 0 and 100,
giving them values of 0 and 1 respectively. Show your results graphically, as in Figure 4.3.
Are your results stable as θ !0? ∗
Exercise 4.10 What is the analog of the value iteration update (4.10) for action values,
qk+1(s, a)? ∗
#### 4.5 Asynchronous Dynamic Programming

A major drawback to the DP methods that we have discussed so far is that they involve
operations over the entire state set of the MDP, that is, they require sweeps of the state
set. If the state set is very large, then even a single sweep can be prohibitively expensive.
For example, the game of backgammon has over 1020 states. Even if we could perform
the value iteration update on a million states per second, it would take over a thousand
years to complete a single sweep.
Asynchronous DP algorithms are in-place iterative DP algorithms that are not organized
in terms of systematic sweeps of the state set. These algorithms update the values of
states in any order whatsoever, using whatever values of other states happen to be
available. The values of some states may be updated several times before the values of
others are updated once. To converge correctly, however, an asynchronous algorithm
must continue to update the values of all the states: it can’t ignore any state after some
point in the computation. Asynchronous DP algorithms allow great flexibility in selecting
states to update.
For example, one version of asynchronous value iteration updates the value, in place, of
only one state, sk, on each step, k, using the value iteration update (4.10). If 0 [γ<1,
asymptotic convergence to v∗ is guaranteed given only that all states occur in the sequence
{sk} an infinite number of times (the sequence could even be random).1 Similarly, it is
possible to intermix policy evaluation and value iteration updates to produce a kind of
asynchronous truncated policy iteration. Although the details of this and other more
unusual DP algorithms are beyond the scope of this book, it is clear that a few different
updates form building blocks that can be used flexibly in a wide variety of sweepless DP
algorithms.
Of course, avoiding sweeps does not necessarily mean that we can get away with less
computation. It just means that an algorithm does not need to get locked into any
hopelessly long sweep before it can make progress improving a policy. We can try to
take advantage of this flexibility by selecting the states to which we apply updates so
as to improve the algorithm’s rate of progress. We can try to order the updates to let
value information propagate from state to state in an eγcient way. Some states may not
need their values updated as often as others. We might even try to skip updating some
states entirely if they are not relevant to optimal behavior. Some ideas for doing this are
discussed in Chapter 8.
Asynchronous algorithms also make it easier to intermix computation with real-time
interaction. To solve a given MDP, we can run an iterative DP algorithm at the same
time that an agent is actually experiencing the MDP. The agent’s experience can be used
to determine the states to which the DP algorithm applies its updates. At the same time,
the latest value and policy information from the DP algorithm can guide the agent’s
decision making. For example, we can apply updates to states as the agent visits them.
This makes it possible to focus the DP algorithm’s updates onto parts of the state set
1In the undiscounted episodic case, it is possible that there are some orderings of updates that do not
result in convergence, but it is relatively easy to avoid these.
that are most relevant to the agent. This kind of focusing is a repeated theme in
reinforcement learning.
#### 4.6 Generalized Policy Iteration

Policy iteration consists of two simultaneous, interacting processes, one making the value
function consistent with the current policy (policy evaluation), and the other making
the policy greedy with respect to the current value function (policy improvement). In
policy iteration, these two processes alternate, each completing before the other begins,
but this is not really necessary. In value iteration, for example, only a single iteration
of policy evaluation is performed in between each policy improvement. In asynchronous
DP methods, the evaluation and improvement processes are interleaved at an even
finer grain. In some cases a single state is updated in one process before returning
to the other. As long as both processes continue to update all states, the ultimate
result is typically the same—convergence to the optimal value function and an optimal
policy.
evaluation
improvement
πγgreedy(V)
Vπ
Vγvπ
v∗π∗
We use the term generalized policy iteration (GPI) to refer
to the general idea of letting policy-evaluation and policy-
improvement processes interact, independent of the granularity
and other details of the two processes. Almost all reinforcement
learning methods are well described as GPI. That is, all have
identifiable policies and value functions, with the policy always
being improved with respect to the value function and the value
function always being driven toward the value function for the
policy, as suggested by the diagram to the right. If both the
evaluation process and the improvement process stabilize, that
is, no longer produce changes, then the value function and policy
must be optimal. The value function stabilizes only when it
is consistent with the current policy, and the policy stabilizes
only when it is greedy with respect to the current value function.
Thus, both processes stabilize only when a policy has been found that is greedy with
respect to its own evaluation function. This implies that the Bellman optimality equation
(4.1) holds, and thus that the policy and the value function are optimal.
The evaluation and improvement processes in GPI can be viewed as both competing
and cooperating. They compete in the sense that they pull in opposing directions. Making
the policy greedy with respect to the value function typically makes the value function
incorrect for the changed policy, and making the value function consistent with the policy
typically causes that policy no longer to be greedy. In the long run, however, these
two processes interact to find a single joint solution: the optimal value function and an
optimal policy.
One might also think of the interaction between the evaluation and improvement
processes in GPI in terms of two constraints or goals—for example, as two lines in
v∗,π∗
π= greedy(
v)
v,π
v=vπ
a two-dimensional space as suggested by the dia-
gram to the right. Although the real geometry is
much more complicated than this, the diagram sug-
gests what happens in the real case. Each process
drives the value function or policy toward one of
the lines representing a solution to one of the two
goals. The goals interact because the two lines are
not orthogonal. Driving directly toward one goal
causes some movement away from the other goal.
Inevitably, however, the joint process is brought closer to the overall goal of optimality.
The arrows in this diagram correspond to the behavior of policy iteration in that each
takes the system all the way to achieving one of the two goals completely. In GPI
one could also take smaller, incomplete steps toward each goal. In either case, the two
processes together achieve the overall goal of optimality even though neither is attempting
to achieve it directly.
#### 4.7 Eγciency of Dynamic Programming

DP may not be practical for very large problems, but compared with other methods
for solving MDPs, DP methods are actually quite eγcient. If we ignore a few technical
details, then, in the worst case, the time that DP methods take to find an optimal policy
is polynomial in the number of states and actions. If n and k denote the number of states
and actions, this means that a DP method takes a number of computational operations
that is less than some polynomial function of n and k. A DP method is guaranteed to
find an optimal policy in polynomial time even though the total number of (deterministic)
policies is kn. In this sense, DP is exponentially faster than any direct search in policy
space could be, because direct search would have to exhaustively examine each policy
to provide the same guarantee. Linear programming methods can also be used to solve
MDPs, and in some cases their worst-case convergence guarantees are better than those
of DP methods. But linear programming methods become impractical at a much smaller
number of states than do DP methods (by a factor of about 100). For the largest problems,
only DP methods are feasible.
DP is sometimes thought to be of limited applicability because of the curse of dimen-
sionality, the fact that the number of states often grows exponentially with the number
of state variables. Large state sets do create diγculties, but these are inherent diγculties
of the problem, not of DP as a solution method. In fact, DP is comparatively better
suited to handling large state spaces than competing methods such as direct search and
linear programming.
In practice, DP methods can be used with today’s computers to solve MDPs with
millions of states. Both policy iteration and value iteration are widely used, and it is not
clear which, if either, is better in general. In practice, these methods usually converge
much faster than their theoretical worst-case run times, particularly if they are started
with good initial value functions or policies.
On problems with large state spaces, asynchronous DP methods are often preferred. To
complete even one sweep of a synchronous method requires computation and memory for
every state. For some problems, even this much memory and computation is impractical,
yet the problem is still potentially solvable because relatively few states occur along
optimal solution trajectories. Asynchronous methods and other variations of GPI can be
applied in such cases and may find good or optimal policies much faster than synchronous
methods can.
#### 4.8 Summary

In this chapter we have become familiar with the basic ideas and algorithms of dynamic
programming as they relate to solving finite MDPs. Policy evaluation refers to the (typi-
cally) iterative computation of the value function for a given policy. Policy improvement
refers to the computation of an improved policy given the value function for that policy.
Putting these two computations together, we obtain policy iteration and value iteration,
the two most popular DP methods. Either of these can be used to reliably compute
optimal policies and value functions for finite MDPs given complete knowledge of the
MDP.
Classical DP methods operate in sweeps through the state set, performing an expected
update operation on each state. Each such operation updates the value of one state
based on the values of all possible successor states and their probabilities of occurring.
Expected updates are closely related to Bellman equations: they are little more than
these equations turned into assignment statements. When the updates no longer result in
any changes in value, convergence has occurred to values that satisfy the corresponding
Bellman equation. Just as there are four primary value functions (vπ , v∗, qπ , and q∗),
there are four corresponding Bellman equations and four corresponding expected updates.
An intuitive view of the operation of DP updates is given by their backup diagrams.
Insight into DP methods and, in fact, into almost all reinforcement learning methods,
can be gained by viewing them as generalized policy iteration (GPI). GPI is the general idea
of two interacting processes revolving around an approximate policy and an approximate
value function. One process takes the policy as given and performs some form of policy
evaluation, changing the value function to be more like the true value function for the
policy. The other process takes the value function as given and performs some form
of policy improvement, changing the policy to make it better, assuming that the value
function is its value function. Although each process changes the basis for the other,
overall they work together to find a joint solution: a policy and value function that are
unchanged by either process and, consequently, are optimal. In some cases, GPI can be
proved to converge, most notably for the classical DP methods that we have presented in
this chapter. In other cases convergence has not been proved, but still the idea of GPI
improves our understanding of the methods.
It is not necessary to perform DP methods in complete sweeps through the state
set. Asynchronous DP methods are in-place iterative methods that update states in an
arbitrary order, perhaps stochastically determined and using out-of-date information.
Many of these methods can be viewed as fine-grained forms of GPI.
Finally, we note one last special property of DP methods. All of them update estimates
of the values of states based on estimates of the values of successor states. That is, they
update estimates on the basis of other estimates. We call this general idea bootstrapping.
Many reinforcement learning methods perform bootstrapping, even those that do not
require, as DP requires, a complete and accurate model of the environment. In the next
chapter we explore reinforcement learning methods that do not require a model and do
not bootstrap. In the chapter after that we explore methods that do not require a model
but do bootstrap. These key features and properties are separable, yet can be mixed in
interesting combinations.
Bibliographical and Historical Remarks
The term “dynamic programming” is due to Bellman (1957a), who showed how these
methods could be applied to a wide range of problems. Extensive treatments of DP can
be found in many texts, including Bertsekas (2005, 2012), Bertsekas and Tsitsiklis (1996),
Dreyfus and Law (1977), Ross (1983), White (1969), and Whittle (1982, 1983). Our
interest in DP is restricted to its use in solving MDPs, but DP also applies to other types
of problems. Kumar and Kanal (1988) provide a more general look at DP.
To the best of our knowledge, the first connection between DP and reinforcement
learning was made by Minsky (1961) in commenting on Samuel’s checkers player. In
a footnote, Minsky mentioned that it is possible to apply DP to problems in which
Samuel’s backing-up process can be handled in closed analytic form. This remark may
have misled artificial intelligence researchers into believing that DP was restricted to
analytically tractable problems and therefore largely irrelevant to artificial intelligence.
Andreae (1969) mentioned DP in the context of reinforcement learning. Werbos (1977)
suggested an approach to approximating DP called “heuristic dynamic programming”
that emphasizes gradient-descent methods for continuous-state problems (Werbos, 1982,
1987, 1988, 1989, 1992). These methods are closely related to the reinforcement learning
algorithms that we discuss in this book. Watkins (1989) was explicit in connecting
reinforcement learning to DP, characterizing a class of reinforcement learning methods as
“incremental dynamic programming.”
4.1–4 These sections describe well-established DP algorithms that are covered in any of
the general DP references cited above. The policy improvement theorem and the
policy iteration algorithm are due to Bellman (1957a) and Howard (1960). Our
presentation was influenced by the local view of policy improvement taken by
Watkins (1989). Our discussion of value iteration as a form of truncated policy
iteration is based on the approach of Puterman and Shin (1978), who presented a
class of algorithms called modified policy iteration, which includes policy iteration
and value iteration as special cases. An analysis showing how value iteration can
be made to find an optimal policy in finite time is given by Bertsekas (1987).
Iterative policy evaluation is an example of a classical successive approximation
algorithm for solving a system of linear equations. The version of the algorithm
that uses two arrays, one holding the old values while the other is updated, is
often called a Jacobi-style algorithm, after Jacobi’s classical use of this method.
It is also sometimes called a synchronous algorithm because the effect is as if all
the values are updated at the same time. The second array is needed to simulate
this parallel computation sequentially. The in-place version of the algorithm
is often called a Gauss–Seidel-style algorithm after the classical Gauss–Seidel
algorithm for solving systems of linear equations. In addition to iterative policy
evaluation, other DP algorithms can be implemented in these different versions.
Bertsekas and Tsitsiklis (1989) provide excellent coverage of these variations and
their performance differences.
4.5 Asynchronous DP algorithms are due to Bertsekas (1982, 1983), who also called
them distributed DP algorithms. The original motivation for asynchronous
DP was its implementation on a multiprocessor system with communication
delays between processors and no global synchronizing clock. These algorithms
are extensively discussed by Bertsekas and Tsitsiklis (1989). Jacobi-style and
Gauss–Seidel-style DP algorithms are special cases of the asynchronous version.
Williams and Baird (1990) presented DP algorithms that are asynchronous at a
finer grain than the ones we have discussed: the update operations themselves
are broken into steps that can be performed asynchronously.
4.7 This section, written with the help of Michael Littman, is based on Littman,
Dean, and Kaelbling (1995). The phrase “curse of dimensionality” is due to
Bellman (1957a).
Foundational work on the linear programming approach to reinforcement learning
was done by Daniela de Farias (de Farias, 2002; de Farias and Van Roy, 2003).

