+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "稀疏奖励与内在激励"
skill_id = "sparse-reward"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 5
description = "稀疏奖励与内在激励：奖励塑形、HER、课程学习、ICM 好奇心与 Reward Hacking。"
math = true
+++

# 稀疏奖励与内在激励

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`sparse-reward`

## 技能概述

机器人任务常常只有"成功/失败"这一个最终奖励，导致探索几乎得不到学习信号。稀疏奖励技能通过奖励塑形、事后重标记、课程学习和内在 curiosity 提供中间信号，同时必须警惕 Reward Hacking：智能体找到奖励漏洞，却没有完成真实任务。好的设计让中间信号引导探索，但不改变最优策略。

主线：**稀疏目标 → 塑形/课程/内在奖励 → 探索样本 → 防作弊校验 → 真实任务指标**。

```mermaid
flowchart TD
    A[稀疏任务奖励] --> B[奖励塑形]
    A --> C[HER 事后重标记]
    A --> D[课程学习/逆向课程]
    A --> E[ICM 内在好奇]
    B --> F[策略学习]
    C --> F
    D --> F
    E --> F
    F --> G[真实任务成功率]
    F --> H{Reward Hacking?}
    H -->|是| I[修正奖励/验证器/约束]
    I --> B
    H -->|否| G
```

## 核心机制

### 1. 奖励塑形

接近性、接触力、姿态等中间奖励能加速学习。势函数塑形保留最优策略的条件是：
$$
F(s,a,s')=\gamma\Phi(s')-\Phi(s)
$$

其中 $\Phi$ 是势函数。任意依赖当前与下一状态的势差塑形不会改变最优策略，但会改变学习速度。

### 2. HER（Hindsight Experience Replay）

失败轨迹也能被重标记为"达成某个实际到达目标"的成功经验。对目标条件策略：
$$
(s,a,s',g)\rightarrow (s,a,s',g')
$$
其中 $g'$ 是轨迹中实际达到的状态。HER 极大提升稀疏目标任务的样本效率。

### 3. 课程与逆向课程

- 课程学习：从简单任务逐步增加难度。
- 逆向课程：从成功状态附近反向生成起点，保证每轮任务都可完成。
- 难度调度：根据当前成功率动态调整任务分布。

### 4. 内在激励

ICM 用前向模型预测误差作为好奇奖励：
$$
r_t^{\mathrm{int}}=\frac{\eta}{2}\|\hat f(s_t,a_t)-s_{t+1}\|^2
$$

风险是随机或不可预测噪声吸引智能体。应加入反向模型过滤不可控噪声，或使用 RND、信息增益等更稳定的变体。

### 5. Reward Hacking

常见形式：
- 反复触发中间奖励而不完成任务。
- 利用 verifier 漏洞。
- 隐藏失败条件或拖延时间。
- 刷接近性指标却停在安全距离外。

防御：
- 保留真实任务成功率作为主指标。
- 多奖励交叉验证。
- 规则约束和 terminal verifier。
- 人工抽检轨迹与对抗测试。

## 代码骨架：HER 重标记

```python
def her_relabel(transition, achieved_goal_fn, strategy="final"):
    s, a, s2, goal, done = transition
    if strategy == "final":
        new_goal = achieved_goal_fn(s2)
    elif strategy == "future":
        new_goal = achieved_goal_fn(random_future_state())
    else:
        new_goal = achieved_goal_fn(s2 if done else s)

    new_reward = int(goal_reached(achieved_goal_fn(s2), new_goal))
    return (s, a, s2, new_goal, new_reward, done)
```

工程要点：
- 塑形奖励要记录每一项，便于诊断刷分。
- HER 目标必须与真实任务目标同分布。
- 好奇奖励要随学习进度衰减，避免永久探索噪声。
- 课程难度要基于可验证成功率，而不是人工感觉。

## 对比表

| 方法 | 信号来源 | 适用 | 风险 |
|---|---|---|---|
| 奖励塑形 | 人工设计势函数 | 连续操作 | 设计偏差/刷分 |
| HER | 失败轨迹重标记 | 目标条件任务 | 目标分布偏移 |
| 课程学习 | 任务难度调度 | 复杂技能 | 课程设计成本 |
| ICM/RND | 预测误差/新奇度 | 探索不足 | 噪声吸引 |
| 逆向课程 | 从成功反推起点 | 可行域明确任务 | 起点覆盖有限 |

## 面试追问链

- **Q：稀疏奖励为什么难学？** → 大多数轨迹没有正反馈，信用分配困难，探索效率低。
- **Q：势函数塑形为什么不改最优策略？** → 势差在折扣回报中 telescoping，只改变不同策略间的相对优势常数结构。
- **Q：HER 为什么有效？** → 把失败轨迹重新解释为达成其他目标的经验，增加正样本密度。
- **Q：ICM 的局限是什么？** → 环境随机噪声也会有高预测误差，智能体可能追求不可控新奇状态。
- **Q：如何发现 Reward Hacking？** → 对比代理奖励与真实任务指标，人工查看高分轨迹，做对抗测试。
- **Q：课程学习如何自动调难度？** → 根据当前成功率设定阈值，成功后提升难度，失败过多则回退。

<!-- course-full-migration:hrl:lesson19:start -->

## 动手学强化学习 · 第19章 目标导向的强化学习

教程链接：[目标导向的强化学习](https://github.com/boyu-ai/Hands-on-RL/blob/main/第19章-目标导向的强化学习.ipynb)

**目标导向的强化学习**（goal-oriented reinforcement learning，GoRL）可以学习一个策略，使其可以在不同的目标（goal）作为条件下奏效，以此来解决较为复杂的决策任务。
- 奖励函数不仅与状态和动作相关，在目标导向强化学习中，还与设定的目标相关。
- 在目标导向强化学习中，由于对于不同的目标，奖励函数是不同的，因此状态价值函数$V(s,g)$也是基于目标的，动作状态价值函数$Q(s,a,g)$同理。

```python
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
import collections
import matplotlib.pyplot as plt
from typing import Tuple
```

### 1. HER 算法

目标导向的强化学习的奖励往往是非常稀疏的。由于智能体在训练初期难以完成目标而只能得到的奖励，从而使整个算法的训练速度较慢。**事后经验回放**（hindsight experience replay，HER）算法能有效地利用这些“失败”的经验，成为 GoRL 的一大经典方法。

首先定义一个简单二维平面上的环境。在一个二维网格世界上，每个维度的位置范围是$[0,5]$，在每一个序列的初始，智能体都处于$(0,0)$的位置，环境将自动从$3.5 \leq x,y \leq 4.5$的矩形区域内生成一个目标。每个时刻智能体可以选择纵向和横向分别移动$[-1,1]$作为这一时刻的动作。当智能体距离目标足够近的时候，它将收到的奖励0并结束任务，否则奖励为-1。每一条序列的最大长度为 50。

```python
class WorldEnv:
    def __init__(self):
        self.distance_threshold = 0.15
        self.action_bound = 1

    def reset(self) -> np.ndarray:
        """重置环境"""
        # 生成一个目标状态, 坐标范围是[3.5～4.5, 3.5～4.5]
        self.goal = np.array(
                [4 + random.uniform(-0.5, 0.5), 4 + random.uniform(-0.5, 0.5)]
            )
        self.state = np.array([0, 0])  # 初始状态
        self.count = 0
        return np.hstack((self.state, self.goal))

    def step(self, action:np.ndarray) -> Tuple[np.ndarray, float, bool]:
        action = np.clip(action, -self.action_bound, self.action_bound)
        x = max(0, min(5, self.state[0] + action[0]))
        y = max(0, min(5, self.state[1] + action[1]))
        self.state = np.array([x, y])
        self.count += 1

        dis = np.sqrt(np.sum(np.square(self.state - self.goal)))
        reward = -1.0 if dis > self.distance_threshold else 0
        if dis <= self.distance_threshold or self.count == 50:
            done = True
        else:
            done = False

        return np.hstack((self.state, self.goal)), reward, done
```

接着实现DDPG算法，定义Actor和Critic网络模型。

```python
class PolicyNet(nn.Module):
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, action_bound:float
        ):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound  # action_bound是环境可以接受的动作最大值

    def forward(self, x:th.Tensor) -> th.Tensor:
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return th.tanh(self.fc3(x)) * self.action_bound

class QValueNet(nn.Module):
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x:th.Tensor, a:th.Tensor) -> th.Tensor:
        cat = th.cat([x, a], dim=1)  # 拼接状态和动作
        x = F.relu(self.fc2(F.relu(self.fc1(cat))))
        return self.fc3(x)
```

定义DDPG算法，在此环境里动作是2维的。

```python
class DDPG:
    ''' DDPG算法 '''
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, action_bound:float,
            actor_lr:float, critic_lr:float, sigma:float, tau:float, gamma:float, 
            device:th.device
        ):
        self.action_dim = action_dim
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, 
                                action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim
                                ).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim, 
                                action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim, action_dim
                                ).to(device)
        # 初始化目标价值网络并使其参数和价值网络一样
        self.target_critic.load_state_dict(self.critic.state_dict())
        # 初始化目标策略网络并使其参数和策略网络一样
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = th.optim.Adam(self.actor.parameters(),
                                            lr=actor_lr)
        self.critic_optimizer = th.optim.Adam(self.critic.parameters(),
                                            lr=critic_lr)
        self.gamma = gamma
        self.sigma = sigma  # 高斯噪声的标准差,均值直接设为0
        self.tau = tau  # 目标网络软更新参数
        self.action_bound = action_bound
        self.device = device

    def take_action(self, state:th.Tensor) -> np.ndarray:
        state = th.tensor(np.array([state]), dtype=th.float).to(self.device)
        action = self.actor(state).detach().cpu().numpy()[0]
        # 给动作添加噪声，增加探索
        action = action + self.sigma * np.random.randn(self.action_dim)
        return action

    def soft_update(self, net:nn.Module, target_net:nn.Module):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(
                param_target.data * (1.0 - self.tau) + param.data * self.tau
            )

    def update(self, transition_dict:dict):
        states = th.tensor(transition_dict['states'], 
                                dtype=th.float).to(self.device)
        actions = th.tensor(transition_dict['actions'],
                                dtype=th.float).to(self.device)
        rewards = th.tensor(transition_dict['rewards'],
                                dtype=th.float).view(-1, 1).to(self.device)
        next_states = th.tensor(transition_dict['next_states'],
                                dtype=th.float).to(self.device)
        dones = th.tensor(transition_dict['dones'],
                                dtype=th.float).view(-1, 1).to(self.device)

        next_q_values = self.target_critic(
                            next_states, self.target_actor(next_states)
                        )
        q_targets = rewards + self.gamma * next_q_values * (1 - dones)
        # MSE损失函数
        critic_loss = th.mean(
                        F.mse_loss(self.critic(states, actions), q_targets)
                    )
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 策略网络就是为了使Q值最大化
        actor_loss = -th.mean(self.critic(states, self.actor(states)))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.soft_update(self.actor, self.target_actor)  # 软更新策略网络
        self.soft_update(self.critic, self.target_critic)  # 软更新价值网络
```

接下来定义一个特殊的经验回放池，此时回放池内不再存储每一步的数据，而是存储一整条轨迹。这是 HER 算法中的核心部分，之后可以用 HER 算法从该经验回放池中构建新的数据来帮助策略训练。

```python
class Trajectory:
    ''' 用来记录一条完整轨迹 '''
    def __init__(self, init_state):
        self.states = [init_state]
        self.actions = []
        self.rewards = []
        self.dones = []
        self.length = 0

    def store_step(self, action, state, reward, done):
        self.actions.append(action)
        self.states.append(state)
        self.rewards.append(reward)
        self.dones.append(done)
        self.length += 1

class ReplayBuffer_Trajectory:
    ''' 存储轨迹的经验回放池 '''
    def __init__(self, capacity:int):
        self.buffer = collections.deque(maxlen=capacity)

    def add_trajectory(self, trajectory:Trajectory):
        self.buffer.append(trajectory)

    def size(self) -> int:
        return len(self.buffer)

    def sample(self, 
            batch_size:int, use_her:bool, dis_threshold:float=0.15, 
            her_ratio:float=0.8
        ) -> dict:
        batch = dict(states=[],
                     actions=[],
                     next_states=[],
                     rewards=[],
                     dones=[])
        for _ in range(batch_size):
            traj = random.sample(self.buffer, 1)[0]
            step_state = np.random.randint(traj.length)
            state = traj.states[step_state]
            next_state = traj.states[step_state + 1]
            action = traj.actions[step_state]
            reward = traj.rewards[step_state]
            done = traj.dones[step_state]

            if use_her and np.random.uniform() <= her_ratio:
                step_goal = np.random.randint(step_state + 1, traj.length + 1)
                goal = traj.states[step_goal][:2]  # 使用HER算法的future方案设置目标
                dis = np.sqrt(np.sum(np.square(next_state[:2] - goal)))
                reward = -1.0 if dis > dis_threshold else 0
                done = False if dis > dis_threshold else True
                state = np.hstack((state[:2], goal))
                next_state = np.hstack((next_state[:2], goal))

            batch['states'].append(state)
            batch['next_states'].append(next_state)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['dones'].append(done)

        batch['states'] = np.array(batch['states'])
        batch['next_states'] = np.array(batch['next_states'])
        batch['actions'] = np.array(batch['actions'])
        return batch
```

```python
actor_lr = 1e-3
critic_lr = 1e-3
hidden_dim = 128
state_dim = 4
action_dim = 2
action_bound = 1
sigma = 0.1
tau = 0.005
gamma = 0.98
num_episodes = 2000
n_train = 20
batch_size = 256
minimal_episodes = 200
buffer_size = 10000
device = th.device("cuda") if th.cuda.is_available() else th.device("cpu")

random.seed(0)
np.random.seed(0)
th.manual_seed(0)
env = WorldEnv()
replay_buffer = ReplayBuffer_Trajectory(buffer_size)
agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
             critic_lr, sigma, tau, gamma, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            traj = Trajectory(state)
            done = False
            while not done:
                action = agent.take_action(state)
                state, reward, done = env.step(action)
                episode_return += reward
                traj.store_step(action, state, reward, done)
            replay_buffer.add_trajectory(traj)
            return_list.append(episode_return)
            if replay_buffer.size() >= minimal_episodes:
                for _ in range(n_train):
                    transition_dict = replay_buffer.sample(batch_size, True)
                    agent.update(transition_dict)
            if (i_episode + 1) % 10 == 0:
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
plt.title('DDPG with HER on {}'.format('GridWorld'))
plt.show()
```

接下来尝试不采用 HER 重新构造数据，而是直接使用收集的数据训练一个策略，看看是什么效果。

```python
random.seed(0)
np.random.seed(0)
th.manual_seed(0)
env = WorldEnv()
replay_buffer = ReplayBuffer_Trajectory(buffer_size)
agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
             critic_lr, sigma, tau, gamma, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            traj = Trajectory(state)
            done = False
            while not done:
                action = agent.take_action(state)
                state, reward, done = env.step(action)
                episode_return += reward
                traj.store_step(action, state, reward, done)
            replay_buffer.add_trajectory(traj)
            return_list.append(episode_return)
            if replay_buffer.size() >= minimal_episodes:
                for _ in range(n_train):
                    # 和使用HER训练的唯一区别
                    transition_dict = replay_buffer.sample(batch_size, False)
                    agent.update(transition_dict)
            if (i_episode + 1) % 10 == 0:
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
plt.title('DDPG without HER on {}'.format('GridWorld'))
plt.show()
```

通过实验对比，可以观察到使用 HER 算法后，效果有显著提升。这里 HER 算法的主要好处是通过重新对历史轨迹设置其目标（使用 future 方案）而使得奖励信号更加稠密，进而从原本失败的数据中学习到使“新任务”成功的经验，提升训练的稳定性和样本效率。

从 HER 的代码实践中还可以领会一种思维方式，即可以通过整条轨迹的信息来改善每个转移片段带给智能体策略的学习价值。例如，在 HER 算法的 future 方案中，采样当前轨迹后续的状态作为目标，然后根据下一步状态是否离目标足够近来修改当前步的奖励信号。此外，HER 算法只是一个经验回放的修改方式，并没有对策略网络和价值网络的架构做出任何修改。

<!-- course-full-migration:hrl:lesson19:end -->

<!-- course-full-migration:hrl-code:lesson19:start -->

## 动手学强化学习 · 第19章 目标导向的强化学习 · 代码

```python
import torch
import torch.nn.functional as F
import numpy as np
import random
from tqdm import tqdm
import collections
import matplotlib.pyplot as plt

class WorldEnv:
    def __init__(self):
        self.distance_threshold = 0.15
        self.action_bound = 1

    def reset(self):  # 重置环境
        # 生成一个目标状态, 坐标范围是[3.5～4.5, 3.5～4.5]
        self.goal = np.array(
            [4 + random.uniform(-0.5, 0.5), 4 + random.uniform(-0.5, 0.5)])
        self.state = np.array([0, 0])  # 初始状态
        self.count = 0
        return np.hstack((self.state, self.goal))

    def step(self, action):
        action = np.clip(action, -self.action_bound, self.action_bound)
        x = max(0, min(5, self.state[0] + action[0]))
        y = max(0, min(5, self.state[1] + action[1]))
        self.state = np.array([x, y])
        self.count += 1

        dis = np.sqrt(np.sum(np.square(self.state - self.goal)))
        reward = -1.0 if dis > self.distance_threshold else 0
        if dis <= self.distance_threshold or self.count == 50:
            done = True
        else:
            done = False

        return np.hstack((self.state, self.goal)), reward, done
```

```python
class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound  # action_bound是环境可以接受的动作最大值

    def forward(self, x):
        x = F.relu(self.fc2(F.relu(self.fc1(x))))
        return torch.tanh(self.fc3(x)) * self.action_bound

class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)  # 拼接状态和动作
        x = F.relu(self.fc2(F.relu(self.fc1(cat))))
        return self.fc3(x)
```

```python
class DDPG:
    ''' DDPG算法 '''
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound,
                 actor_lr, critic_lr, sigma, tau, gamma, device):
        self.action_dim = action_dim
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim,
                               action_bound).to(device)
        self.critic = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_actor = PolicyNet(state_dim, hidden_dim, action_dim,
                                      action_bound).to(device)
        self.target_critic = QValueNet(state_dim, hidden_dim,
                                       action_dim).to(device)
        # 初始化目标价值网络并使其参数和价值网络一样
        self.target_critic.load_state_dict(self.critic.state_dict())
        # 初始化目标策略网络并使其参数和策略网络一样
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.sigma = sigma  # 高斯噪声的标准差,均值直接设为0
        self.tau = tau  # 目标网络软更新参数
        self.action_bound = action_bound
        self.device = device

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        action = self.actor(state).detach().cpu().numpy()[0]
        # 给动作添加噪声，增加探索
        action = action + self.sigma * np.random.randn(self.action_dim)
        return action

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(),
                                       net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) +
                                    param.data * self.tau)

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions'],
                               dtype=torch.float).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        next_q_values = self.target_critic(next_states,
                                           self.target_actor(next_states))
        q_targets = rewards + self.gamma * next_q_values * (1 - dones)
        # MSE损失函数
        critic_loss = torch.mean(
            F.mse_loss(self.critic(states, actions), q_targets))
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        # 策略网络就是为了使Q值最大化
        actor_loss = -torch.mean(self.critic(states, self.actor(states)))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        self.soft_update(self.actor, self.target_actor)  # 软更新策略网络
        self.soft_update(self.critic, self.target_critic)  # 软更新价值网络
```

```python
class Trajectory:
    ''' 用来记录一条完整轨迹 '''
    def __init__(self, init_state):
        self.states = [init_state]
        self.actions = []
        self.rewards = []
        self.dones = []
        self.length = 0

    def store_step(self, action, state, reward, done):
        self.actions.append(action)
        self.states.append(state)
        self.rewards.append(reward)
        self.dones.append(done)
        self.length += 1

class ReplayBuffer_Trajectory:
    ''' 存储轨迹的经验回放池 '''
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add_trajectory(self, trajectory):
        self.buffer.append(trajectory)

    def size(self):
        return len(self.buffer)

    def sample(self, batch_size, use_her, dis_threshold=0.15, her_ratio=0.8):
        batch = dict(states=[],
                     actions=[],
                     next_states=[],
                     rewards=[],
                     dones=[])
        for _ in range(batch_size):
            traj = random.sample(self.buffer, 1)[0]
            step_state = np.random.randint(traj.length)
            state = traj.states[step_state]
            next_state = traj.states[step_state + 1]
            action = traj.actions[step_state]
            reward = traj.rewards[step_state]
            done = traj.dones[step_state]

            if use_her and np.random.uniform() <= her_ratio:
                step_goal = np.random.randint(step_state + 1, traj.length + 1)
                goal = traj.states[step_goal][:2]  # 使用HER算法的future方案设置目标
                dis = np.sqrt(np.sum(np.square(next_state[:2] - goal)))
                reward = -1.0 if dis > dis_threshold else 0
                done = False if dis > dis_threshold else True
                state = np.hstack((state[:2], goal))
                next_state = np.hstack((next_state[:2], goal))

            batch['states'].append(state)
            batch['next_states'].append(next_state)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['dones'].append(done)

        batch['states'] = np.array(batch['states'])
        batch['next_states'] = np.array(batch['next_states'])
        batch['actions'] = np.array(batch['actions'])
        return batch
```

```python
actor_lr = 1e-3
critic_lr = 1e-3
hidden_dim = 128
state_dim = 4
action_dim = 2
action_bound = 1
sigma = 0.1
tau = 0.005
gamma = 0.98
num_episodes = 2000
n_train = 20
batch_size = 256
minimal_episodes = 200
buffer_size = 10000
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
env = WorldEnv()
replay_buffer = ReplayBuffer_Trajectory(buffer_size)
agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
             critic_lr, sigma, tau, gamma, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            traj = Trajectory(state)
            done = False
            while not done:
                action = agent.take_action(state)
                state, reward, done = env.step(action)
                episode_return += reward
                traj.store_step(action, state, reward, done)
            replay_buffer.add_trajectory(traj)
            return_list.append(episode_return)
            if replay_buffer.size() >= minimal_episodes:
                for _ in range(n_train):
                    transition_dict = replay_buffer.sample(batch_size, True)
                    agent.update(transition_dict)
            if (i_episode + 1) % 10 == 0:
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
plt.title('DDPG with HER on {}'.format('GridWorld'))
plt.show()

# Iteration 0: 100%|██████████| 200/200 [00:03<00:00, 58.91it/s, episode=200,
# return=-50.000]
# Iteration 1: 100%|██████████| 200/200 [01:17<00:00,  2.56it/s, episode=400,
# return=-4.200]
# Iteration 2: 100%|██████████| 200/200 [01:18<00:00,  2.56it/s, episode=600,
# return=-4.700]
# Iteration 3: 100%|██████████| 200/200 [01:18<00:00,  2.56it/s, episode=800,
# return=-4.300]
# Iteration 4: 100%|██████████| 200/200 [01:17<00:00,  2.57it/s, episode=1000,
# return=-3.800]
# Iteration 5: 100%|██████████| 200/200 [01:17<00:00,  2.57it/s, episode=1200,
# return=-4.800]
# Iteration 6: 100%|██████████| 200/200 [01:18<00:00,  2.54it/s, episode=1400,
# return=-4.500]
# Iteration 7: 100%|██████████| 200/200 [01:19<00:00,  2.52it/s, episode=1600,
# return=-4.400]
# Iteration 8: 100%|██████████| 200/200 [01:18<00:00,  2.55it/s, episode=1800,
# return=-4.200]
# Iteration 9: 100%|██████████| 200/200 [01:18<00:00,  2.55it/s, episode=2000,
# return=-4.300]
```

```python
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)
env = WorldEnv()
replay_buffer = ReplayBuffer_Trajectory(buffer_size)
agent = DDPG(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
             critic_lr, sigma, tau, gamma, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            traj = Trajectory(state)
            done = False
            while not done:
                action = agent.take_action(state)
                state, reward, done = env.step(action)
                episode_return += reward
                traj.store_step(action, state, reward, done)
            replay_buffer.add_trajectory(traj)
            return_list.append(episode_return)
            if replay_buffer.size() >= minimal_episodes:
                for _ in range(n_train):
                    # 和使用HER训练的唯一区别
                    transition_dict = replay_buffer.sample(batch_size, False)
                    agent.update(transition_dict)
            if (i_episode + 1) % 10 == 0:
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
plt.title('DDPG without HER on {}'.format('GridWorld'))
plt.show()

# Iteration 0: 100%|██████████| 200/200 [00:03<00:00, 62.82it/s, episode=200,
# return=-50.000]
# Iteration 1: 100%|██████████| 200/200 [00:39<00:00,  5.01it/s, episode=400,
# return=-50.000]
# Iteration 2: 100%|██████████| 200/200 [00:41<00:00,  4.83it/s, episode=600,
# return=-50.000]
# Iteration 3: 100%|██████████| 200/200 [00:41<00:00,  4.82it/s, episode=800,
# return=-50.000]
# Iteration 4: 100%|██████████| 200/200 [00:41<00:00,  4.81it/s, episode=1000,
# return=-50.000]
# Iteration 5: 100%|██████████| 200/200 [00:41<00:00,  4.79it/s, episode=1200,
# return=-50.000]
# Iteration 6: 100%|██████████| 200/200 [00:42<00:00,  4.76it/s, episode=1400,
# return=-45.500]
# Iteration 7: 100%|██████████| 200/200 [00:41<00:00,  4.80it/s, episode=1600,
# return=-42.600]
# Iteration 8: 100%|██████████| 200/200 [00:40<00:00,  4.92it/s, episode=1800,
# return=-4.800]
# Iteration 9: 100%|██████████| 200/200 [00:40<00:00,  4.99it/s, episode=2000,
# return=-4.800]
```

<!-- course-full-migration:hrl-code:lesson19:end -->

<!-- course-full-migration:rl-book:ch17 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 17 Frontiers

In this final chapter we touch on some topics that are beyond the scope of this book but
that we see as particularly important for the future of reinforcement learning. Many of
these topics bring us beyond what is reliably known, and some bring us beyond the MDP
framework.
#### 17.1 General Value Functions and Auxiliary Tasks

Over the course of this book, our notion of value function has become quite general.
With off-policy learning we allowed a value function to be conditional on an arbitrary
target policy. Then in Section 12.8 we generalized discounting to a termination function
γ : S 7![0, 1], so that a different discount rate could be applied at each time step in
determining the return (12.17). This allowed us to express predictions about how much
reward we will get over an arbitrary, state-dependent horizon. The next, and perhaps
final, step is to generalize beyond rewards to permit predictions about arbitrary signals.
Rather than predicting the sum of future rewards, we might predict the sum of the future
values of a sound or color sensation, or of an internal, highly processed signal such as
another prediction. Whatever signal is added up in this way in a value-function-like
prediction, we call it the cumulant of that prediction. We formalize it in a cumulant
signal Ct 2R. Using this, a general value function, or GVF, is written
vπ,γ,C (s) .= E
"1X
k=t
 kY
i=t+1
γ(Si)
!
Ck+1
γγγγγSt = s, At:1 ∼π # . (17.1)
As with conventional value functions (such as vπ or q∗) this is an ideal function that
we seek to approximate with a parameterized form, which we might continue to denote
^v(s,w), although of course there would have to be a different w for each prediction, that
is, for each choice of π, γ, and C. Because a GVF has no necessary connection to reward,
it is perhaps a misnomer to call it a value function. You might simply call it a prediction
or, to make it more distinctive, a forecast (Ring, in preparation). Whatever it is called, it
is in the form of a value function and thus can be learned in the usual ways using the
methods developed in this book for learning approximate value functions. Along with
the learned predictions, we might also learn policies to maximize the predictions in the
usual ways by Generalized Policy Iteration (Section 4.6) or by actor–critic methods. In
this way an agent could learn to predict and control great numbers of signals, not just
long-term reward.
Why might it be useful to predict and control signals other than long-term reward?
These are auxiliary tasks in that they are extra (in addition to) the main task of
maximizing reward. One answer is that the ability to predict and control a diverse
multitude of signals can constitute a powerful kind of environmental model. As we saw
in Chapter 8, a good model can enable the agent to get reward more eγciently. It takes
a couple of further concepts to develop this answer clearly, so we postpone it to the next
section. First let’s consider two simpler ways in which a multitude of diverse predictions
can be helpful to a reinforcement learning agent.
One simple way in which auxiliary tasks can help on the main task is that they may
require some of the same representations as are needed on the main task. Some of the
auxiliary tasks may be easier, with less delay and a clearer connection between actions
and outcomes. If good features can be found early on easy auxiliary tasks, then those
features may significantly speed learning on the main task. There is no necessary reason
why this has to be true, but in many cases it seems plausible. For example, if you learn
to predict and control your sensors over short time scales, say seconds, then you might
plausibly come up with part of the idea of physical objects, which would then greatly
help with the prediction and control of long-term reward.
We might imagine an artificial neural network (ANN) in which the last layer is split
into multiple parts, or heads, each working on a different task. One head might produce
the approximate value function for the main task (with reward as its cumulant) whereas
the others would produce solutions to various auxiliary tasks. All heads could propagate
errors by stochastic gradient descent into the same body—the shared preceding part
of the network—which would then try to form representations, in its next-to-last layer,
to support all the heads. Researchers have experimented with auxiliary tasks such as
predicting change in pixels, predicting the next time step’s reward, and predicting the
distribution of the return. In many cases this approach has been shown to greatly
accelerate learning on the main task (Jaderberg et al., 2017). Multiple predictions
have similarly been repeatedly proposed as a way of directing the construction of state
estimates (see Section 17.3).
Another simple way in which the learning of auxiliary tasks can improve performance
is best explained by analogy to the psychological phenomena of classical conditioning
(Section 14.2). One way of understanding classical conditioning is that evolution has
built in a reflexive (non-learned) association to a particular action from the prediction
of a particular signal. For example, humans and many other animals appear to have a
built-in reflex to blink whenever their prediction of being poked in the eye exceeds some
threshold. The prediction is learned, but the association from prediction to eye closure
is built in, and thus the animal is saved many unprotected pokes in its eye. Similarly,
the association from fear to increased heart rate, or to freezing, may be built in. Agent
designers can do something similar, connecting by design (without learning) predictions
of specific events to predetermined actions. For example, a self-driving car that learns to
predict whether going forward will produce a collision could be given a built-in reflex to
stop, or to turn away, whenever the prediction is above some threshold. Or consider a
vacuum-cleaning robot that learned to predict whether it might run out of battery power
before returning to the charger and that reflexively headed back to the charger whenever
the prediction became non-zero. The correct prediction would depend on the size of the
house, the room the robot was in, and the age of the battery, all of which would be hard
for the robot designer to know. It would be diγcult for the designer to build in a reliable
algorithm for deciding whether to head back to the charger in sensory terms, but it might
be easy to do this in terms of the learned prediction. We foresee many possible ways
like this in which learned predictions might combine usefully with built-in algorithms for
controlling behavior.
Finally, perhaps the most important role for auxiliary tasks is in moving beyond the
assumption we have made throughout this book that the state representation is fixed
and given to the agent. To explain this role, we first have to take a few steps back to
appreciate the magnitude of this assumption and the implications of removing it. We do
that in Section 17.3.
#### 17.2 Temporal Abstraction via Options

An appealing aspect of the MDP formalism is that it can be applied usefully to tasks
at many different time scales. It can be used to formalize the task of deciding which
muscles to twitch to grasp an object, which airplane flight to take to arrive conveniently
at a distant city, and which job to take to lead a satisfying life. These tasks differ greatly
in their time scales, yet each can be usefully formulated as an MDP that can be solved
by planning or learning processes as described in this book. All involve interaction with
the world, sequential decision making, and a goal usefully conceived of as accumulating
rewards over time, and so all can be formulated as MDPs.
Although all these tasks can be formulated as MDPs, you might think that they cannot
be formulated as a single MDP. They involve such different time scales, such different
notions of choice and action! It would be no good, for example, to plan a flight across a
continent at the level of muscle twitches. Yet for other tasks—such as grasping objects,
throwing darts, or hitting a baseball—low-level muscle twitches may be just the right
level. People do all these things seamlessly without appearing to switch between levels.
Can the MDP framework be stretched to cover all the levels simultaneously?
Perhaps it can. One popular idea is to formalize an MDP at a detailed level, with a
small time step, yet enable planning at higher levels using extended courses of action that
correspond to many base-level time steps. To do this we need a notion of course of action
that extends over many time steps and includes a notion of termination. A general way to
formulate these two ideas is as a policy, π, and a state-dependent termination function, γ,
as in GVFs. We define a pair of these as a generalized notion of action termed an option.
To execute an option ! = hπ! ,γ! iat time t is to obtain the action to take, At, from
π! (·|St), then terminate at time t + 1 with probability 1 γγ! (St+1). If the option does
not terminate at t + 1, then At+1 is selected from π! (·|St+1), and the option terminates at
t + 2 with probability 1 γγ! (St+2), and so on until eventual termination. It is convenient
to consider low-level actions to be special cases of options—each action a corresponds
to an option hπ! ,γ! iwhose policy picks the action (π! (s)=a for all s 2S) and whose
termination function is zero (γ! (s) = 0 for all s 2S+). Options effectively extend the
action space. The agent can either select a low-level action/option, terminating after one
time step, or select an extended option that might execute for many time steps before
terminating.
Options are designed so that they are interchangable with low-level actions. For
example, the notion of an action-value function qπ naturally generalizes to an option-
value function that takes a state and option as input and returns the expected return
starting from that state, executing that option to termination, and thereafter following
the policy, π. We can also generalize the notion of policy to a hierarchical policy that
selects from options rather than actions, where options, when selected, execute until
termination. With these ideas, many of the algorithms in this book can be generalized to
learn approximate option-value functions and hierarchical policies. In the simplest case,
the learning process ‘jumps’ from option initiation to option termination, with an update
only occurring when an option terminates. More subtly, updates can be made on each
time step, using “intra-option” learning algorithms, which in general require off-policy
learning.
Perhaps the most important generalization made possible by option ideas is that of the
environmental model as developed in Chapters 3, 4, and 8. The conventional model of an
action is the state-transition probabilities and the expected immediate reward for taking
the action in each state. How do conventional action models generalize to option models?
For options, the appropriate model is again of two parts, one corresponding to the state
transition resulting from executing the option and one corresponding to the expected
cumulative reward along the way. The reward part of an option model, analogous to the
expected reward for state–action pairs (3.5), is
r(s, !) .= E × R1 + γR2 + γ2R3 + ···+ γτ γ1Rτ γγS0 = s, A0:τ γ1 ∼π! ,τ∼γ! ∗ , (17.2)
for all options ! and all states s 2S,whereτ is the random time step at which the option
terminates according to γ! . Note the role of the overall discounting parameter γ in this
equation—discounting is according to γ, but termination of the option is according to
γ! . The state-transition part of an option model is a little more subtle. This part of
the model characterizes the probability of each possible resulting state (as in (3.4)), but
now this state may result after various numbers of time steps, each of which must be
discounted differently. The model for option ! specifies, for each state s that ! might
start executing in, and for each state s0 that ! might terminate in,
p(s0 |s, !) .=
1X
k=1
γk Pr{Sk = s0,τ= k | S0 = s, A0:kγ1 ∼π! ,τ∼γ! }. (17.3)
Note that, because of the factor of γk,thisp(s0|s, !) is no longer a transition probability
and no longer sums to one over all values of s0. (Nevertheless, we continue to use the ‘|’
notation in p.)
The above definition of the transition part of an option model allows us to formulate
Bellman equations and dynamic programming algorithms that apply to all options,
including low-level actions as a special case. For example, the general Bellman equation
for the state values of a hierarchical policy π is
vπ (s)=
X
!2⌦(s)
π(!|s)
"
r(s, !)+
X
s0
p(s0 |s, !)vπ (s0)
#
, (17.4)
where ⌦(s) denotes the set of options available in state s.If⌦(s) includes only the
low-level actions, then this equation reduces to a version of the usual Bellman equation
(3.14), except of course γ is included in the new p (17.3) and thus does not appear.
Similarly, the corresponding planning algorithms also have no γ. For example, the value
iteration algorithm with options, analogous to (4.10), is
vk+1(s) .= max !2⌦(s)
"
r(s, !)+
X
s0
p(s0 |s, !)vk(s0)
#
, for all s 2S.
If ⌦(s) includes all the low-level actions available in each state s, then this algorithm
converges to the conventional v∗, from which the optimal policy can be computed.
However, it is particularly useful to plan with options when only a subset of the possible
options are considered (in ⌦(s)) in each state. Value iteration will then converge to the
best hierarchical policy limited to the restricted set of options. Although this policy may
be sub-optimal, convergence can be much faster because fewer options are considered
and because each option can jump over many time steps.
To plan with options, the agent must either be given the option models, or learn them.
One natural way to learn an option model is to formulate it as a collection of GVFs (as
defined in the preceding section) and then learn the GVFs using the methods presented
in this book. It is not diγcult to see how this could be done for the reward part of the
option model. You merely choose one GVF’s cumulant to be the reward (Ct = Rt), its
policy to be the option’s policy (π = π! ), and its termination function to be the discount
rate times the option’s termination function (γ(s)=γ · γ! (s)). The true GVF then
equals the reward part of the option model, vπ,γ,C (s)=r(s, !), and the learning methods
described in this book can be used to approximate it. The state-transition part of the
option model is a little more complicated. You need to allocate one GVF for each state
that the option might terminate in. We don’t want these GVFs to accumulate anything
except when the option terminates, and then only when termination is in the appropriate
state. This can be achieved by choosing the cumulant of the GVF that predicts transition
to state s0 to be Ct =(1γγ! (St))
 St =s0 . The GVF’s policy and termination functions
are chosen the same as for the reward part of the option model. The true GVF then
equals the s0 portion of the option’s state-transition model, vπ,γ,C (s)=p(s0 |s, !), and
again this book’s methods could be employed to learn it. Although each of these steps
is seemingly natural, putting them all together (including function approximation and
other essential components) is quite challenging and beyond the current state of the art.
Exercise 17.1 This section has presented options for the discounted case, but discounting
is arguably inappropriate for control when using function approximation (Section 10.4).
What is the natural Bellman equation for a hierarchical policy, analogous to (17.4),but
for the average reward setting (Section 10.3)? What are the two parts of the option
model, analogous to (17.2) and (17.3), for the average reward setting? ∗
#### 17.3 Observations and State

Throughout this book we have written the learned approximate value functions (and
the policies in Chapter 13) as functions of the environment’s state. This is a significant
limitation of the methods presented in Part I, in which the learned value function was
implemented as a table such that any value function could be exactly approximated;
that case is tantamount to assuming that the state of the environment is completely
observed by the agent. But in many cases of interest, and certainly in the lives of all
natural intelligences, the sensory input gives only partial information about the state of
the world. Some objects may be occluded by others, or behind the agent, or miles away.
In these cases, potentially important aspects of the environment’s state are not directly
observable, and it is a strong, unrealistic, and limiting assumption to assume that the
learned value function is implemented as a table over the environment’s state space.
The framework of parametric function approximation that we developed in Part II is far
less restrictive and, arguably, no limitation at all. In Part II we retained the assumption
that the learned value functions (and policies) are functions of the environment’s state,
but allowed these functions to be arbitrarily restricted by the parameterization. It is
somewhat surprising and not widely recognized that function approximation includes
important aspects of partial observability. For example, if there is a state variable that is
not observable, then the parameterization can be chosen such that the approximate value
does not depend on that state variable. The effect is just as if the state variable were not
observable. Because of this, all the results obtained for the parameterized case apply to
partial observability without change. In this sense, the case of parameterized function
approximation includes the case of partial observability.
Nevertheless, there are many issues that cannot be investigated without a more explicit
treatment of partial observability. Although we cannot give them a full treatment here,
we can outline the changes that would be needed to do so. There are four steps.
First, we would change the problem. The environment would emit not its states, but
only observations—signals that depend on its state but, like a robot’s sensors, provide
only partial information about it. For convenience, without loss of generality, we assume
that the reward is a direct, known function of the observation (perhaps the observation is
a vector, and the reward is one of its components). The environmental interaction would
then have no explicit states or rewards, but could simply be an alternating sequence of
actions At 2A and observations Ot 2O:
A0,O1,A1,O2,A2,O3,A3,O4,...,
going on forever (cf. Equation 3.1) or forming episodes each ending with a special terminal
observation.
Second, we can recover the idea of state as used in this book from the sequence of
observations and actions. Let us use the word history, and the notation Ht, for an initial
portion of the trajectory up to an observation: Ht
.= A0,O1,...,Atγ1,Ot. The history
represents the most that we can know about the past without looking outside of the
data stream (because the history is the whole past data stream). Of course, the history
grows with t and can become large and unwieldy. The idea of state is that of a compact
summary of the history that is useful for predicting future sequences. To be a summary
of the history, a state must be a function of history, St = f (Ht). The summary would be
informationally perfect if it retained all information about the history (and thus could
be used to predict futures as accurately as could be done from the full history). In this
case, the state St and the function f are said to have the Markov property, and St is a
state as we have used the term in this book. Let us henceforth call it a Markov state
to distinguish it from states that are summaries of the history but are not suγcient to
predict all futures. In practice, the states of real agents will not be Markov but may
approach it as an ideal.
To be more explicit about the Markov property it is useful to formalize possible futures.
Let a test be any specific sequence of alternating actions and observations that might
occur in the future. For example, a three-step test might be denoted τ = a1 o1 a2 o2 a3 o3.
The probability of this test given a specific history h is defined as
p(τ |h) .=Pr{Ot+1 = o1,Ot+2 = o2,Ot+3 = o3 | Ht = h, At = a1,At+1 = a2,At+2 = a3}.(17.5)
Formally, f is Markov if and only if, for any test τ , and for any histories h and h0 that
map to the same state under f , the test’s probabilities given the two histories are equal:
f (h)=f (h0) ) p(τ |h)=p(τ |h0), for all h, h0,τ 2{A ×O}∗. (17.6)
A Markov state summarizes all the information in the history necessary for determining
any test’s probability. In fact, it summarizes all that is necessary for making any prediction,
including any GVF. It also summarizes all that is necessary for optimal behavior: if f is
Markov, then there is always a deterministic function π such that choosing At
.= π(f (Ht))
is an optimal policy.
The third step in extending reinforcement learning to partial observability is to deal
with certain computational considerations. As mentioned earlier, we want the state to be
compact—relatively small compared to the history. (The identity function, for example,
is not a good f even though it is Markov, because the corresponding state St = Ht would
grow unboundedly with time.) In addition, we don’t really want a function f that takes
whole histories. Instead, we want an f that can be compactly implemented with an
incremental, recursive update that computes St+1 from St, incorporating only the next
increment of data, At and Ot+1:
St+1
.= u(St,At,Ot+1), for all t γ0, (17.7)
with the first state S0 given. The function u is called the state-update function. For
example, if f were the identity (St = Ht), then u would merely extend St by appending At
and Ot+1 to it. Given f , it is always possible to construct a corresponding u,butitmay
Policy, 
Value fn.
World
Planner
Model
AO
R
A, R
SuA
Figure 17.1: A conceptual agent architecture including a model, a planner, and a state-update
function. The world in this case receives actions A and emits observations O. The observations
and a copy of the action are used by the state-update function u to produce the new state. The
new state is input to the policy and value function, producing the next action, and is also input
to the planner (and to u). The information flows most responsible for learning are shown by
dashed lines that pass diagonally across the boxes that they change. The reward R directly
changes the policy and value function. The action, reward, and state change the model, which
works closely with the planner to also change the policy and value function. Note that the
operation of the planner can be decoupled from the agent–environment interaction, whereas the
other processes should operate in lock step with this interaction to keep up with the arrival of
new data. Also note that the model and planner do not deal with observations directly, but only
with the states produced by u, which can act as targets for model learning.
not be computationally convenient and, as in the identity example, it may not produce
a compact state. The state-update function is a central part of any agent architecture
that handles partial observability. It must be eγciently computable, as no actions or
predictions can be made until the state is available. An overall diagram of such an agent
architecture is given in Figure 17.1.
A common strategy for finding a Markov state is to look for something compact that
is recursively updatable and enables accurate short-term predictions. In fact, it is only
necessary to make accurate one-step predictions. An important fact is that, if an f
is incrementally updatable, then it is Markov if and only if all one-step tests can be
accurately predicted, that is, if and only if
f (h)=f (h0) ) Pr{Ot+1 = o|Ht = h, At = a} =Pr{Ot+1 = o|Ht = h0,At = a}, (17.8)
for all h, h0 2{A ×O}∗, o 2O and a 2A. Accurate one-step predictions are informa-
tionally suγcient, together with the state-update function, to accurately predict the
probability of any test of any length. This can be done by iteratively and alternately
making one-step predictions and applying the state-update function. From the whole
tree of possibilities the exact probability of any test or the expectation of any GVF
can be determined. These observations have led many researchers to focus on one-step
predictions rather than directly on multi-step predictions such as GVFs. However, note
that determining long-term predictions from single-step predictions is exponentially com-
plex in the length of the predictions. Moreover, one-step predictions can be iterated
to give accurate long-term predictions only if they are exact. If there is any error or
approximation in the one-step predictions, then it can compound to make the long-term
predictions wildly inaccurate. In practice this is often what happens.
An example of obtaining Markov states through a state-update function is provided
by the popular Bayesian approach known as Partially Observable MDPs, or POMDPs.
In this approach the environment is assumed to have a well defined latent state Xt that
underlies and produces the environment’s observations, but is never available to the agent
(and is not to be confused with the state St used by the agent to make predictions and
decisions). The natural Markov state, St, for a POMDP is the distribution over the latent
states given the history, called the belief state. For concreteness, assume the usual case in
which there are a finite number of hidden states, Xt 2{1, 2,...,d}. Then the belief state
is the vector St
.= st 2[0, 1]d with components
st[i] .=Pr{Xt = i | Ht}, for all possible latent states i 2{1, 2,...,d}. (17.9)
The belief state remains the same size (same number of components) even as t grows. It
can also be incrementally updated by Bayes’ rule, assuming complete knowledge of the
internal workings of the environment. Specifically, the ith component of the belief-state
update function is
u(s,a,o)[i] .=
Pd
x=1 s[x]p(i, o|x, a) Pd
x=1
Pd
x0 =1 s[x]p(x0,o|x, a) , for all a 2A,o 2O, (17.10)
and for all belief states s with components s[x], where the four-argument p function here
is not the usual one for MDPs (as in Chapter 3), but the analogous one for POMDPs,
in terms of the latent state: p(x0,o|x, a) .=Pr{Xt = x0,Ot = o |Xtγ1 = x, Atγ1 = a}.This
approach is popular in theoretical work and has many significant applications, but its
assumptions and computational complexity scale poorly, and we do not recommend it as
an approach to artificial intelligence.
Another example of Markov states is provided by Predictive State Representations,
or PSRs. PSRs address the weakness of the POMDP approach that the semantics of
its agent state St are grounded in the environment state, Xt, which is never observed
and thus is diγcult to learn about. In PSRs and related approaches, the semantics of
the agent state is instead grounded in predictions about future observations and actions,
which are readily observable. In PSRs, a Markov state is defined as a d-vector of the
probabilities of d specially chosen “core” tests as defined above (17.5). The vector is then
updated by a state-update function u that is analogous to Bayes rule, but with a semantics
grounded in observable data, which arguably makes it easier to learn. This approach has
been extended in many ways, including end-tests, compositional tests, powerful “spectral”
methods, and closed-loop and temporally abstract tests learned by TD methods. Some of
the best theoretical developments are for systems known as Observable Operator Models
(OOMs) and Sequential Systems (Thon, 2017).
The fourth and final step in our brief outline of how to handle partial observability in
reinforcement learning is to re-introduce approximation. As discussed in the introduction
to Part II, to approach artificial intelligence ambitiously we must embrace approximation.
This is just as true for states as it is for value functions. We must accept and work with
an approximate notion of state. The approximate state will play the same role in our
algorithms as before, so we continue to use the notation St for the state used by the
agent, even though it may not be Markov.
Perhaps the simplest example of an approximate state is just the latest observation,
St
.= Ot. Of course this approach cannot handle any hidden state information. It would
be better to use the last k observations and actions, St
.= Ot,Atγ1,Otγ1,...,Atγk, for
some k γ1, which can be achieved by a state-update function that just shifts the new
data in and the oldest data out. This kth-order history approach is still very simple,
but can greatly increase the agent’s capabilities compared to trying to use the single
immediate observation directly as the state.
What happens when the Markov property (17.8) is only approximately satisfied?
Unfortunately, long-term prediction performance can degrade dramatically when one-
step predictions become even slightly inaccurate. Longer-term tests, GVFs, and state-
update functions may or may not approximate better. The short-term and long-term
approximation objectives are just different, and there are no useful theoretical guarantees
at present.
Nevertheless, there are still reasons to think that the general idea outlined in this
section applies to the approximate case. The general idea is that a state that is good for
some predictions is also good for others—in particular, that a Markov state, suγcient for
one-step predictions, is also suγcient for all others. If we step back from that specific
result for the Markov case, the general idea is similar to what we discussed in Section 17.1
with multi-headed learning and auxiliary tasks. We discussed how representations that
were good for the auxiliary tasks were often also good for the main task. Taken together,
these suggest an approach to both partial observability and representation learning in
which multiple predictions are pursued and used to direct the construction of state
features. The guarantee provided by the perfect-but-impractical Markov property is
replaced by the heuristic that what’s good for some predictions may be good for others.
This approach scales well with computational resources. With a powerful computer we
could experiment with large numbers of predictions, perhaps favoring those that are most
similar to the ones of ultimate interest, that are easiest to learn reliably, or that satisfy
other criteria. It is important here to move beyond selecting the predictions manually.
The agent should do it. This would require a general language for predictions, so that
the agent can systematically explore a large space of possible predictions, sifting through
them for the ones that are most useful.
In particular, both POMDP and PSR approaches can be applied with approximate
states. The semantics of the state is often useful in forming the state-update function, as
it is in these two approaches and in the kth-order history approach. However, there is not
a strong need for the state to be accurate with respect to its semantics in order to retain
useful information. Some approaches to state augmentation, such as Echo state networks
(Jaeger, 2002), keep almost arbitrary information about the history and can nevertheless
perform well. There are many possibilities, and we expect more work and ideas in this
area. Learning the state-update function for an approximate state is a major part of the
representation learning problem as it arises in reinforcement learning.
#### 17.4 Designing Reward Signals

A major advantage of reinforcement learning over supervised learning is that reinforcement
learning does not rely on detailed instructional information: generating a reward signal
does not depend on knowledge of what the agent’s correct actions should be. But the
success of a reinforcement learning application strongly depends on how well the reward
signal frames the goal of the application’s designer and how well the signal assesses
progress in reaching that goal. For these reasons, designing a reward signal is a critical
part of any application of reinforcement learning.
By designing a reward signal we mean designing the part of an agent’s environment
that is responsible for computing each scalar reward Rt and sending it to the agent at
each time t. In our discussion of terminology at the end of Chapter 14, we said that Rt
is more like a signal generated inside an animal’s brain than it is like an object or event
in the animal’s external environment. The parts of our brains that generate these signals
for us evolved over millions of years to be well suited to the challenges our ancestors
had to face in their struggles to propagate their genes to future generations. We should
therefore not think that designing a good reward signal is always an easy thing to do!
One challenge is to design a reward signal so that as an agent learns, its behavior
approaches, and ideally eventually achieves, what the application’s designer actually
desires. This can be easy if the designer’s goal is simple and easy to identify, such as
finding the solution to a well-defined problem or earning a high score in a well-defined
game. In cases like these, it is usual to reward the agent according to its success in solving
the problem or its success in improving its score. But some problems involve goals that
are diγcult to translate into reward signals. This is especially true when the problem
requires the agent to skillfully perform a complex task or set of tasks, such as would be
required of a useful household robotic assistant. Further, reinforcement learning agents
can discover unexpected ways to make their environments deliver reward, some of which
might be undesirable, or even dangerous. This is a longstanding and critical challenge for
any method, like reinforcement learning, that is based on optimization. We discuss this
issue more in Section 17.6, the final section of this book.
Even when there is a simple and easily identifiable goal, the problem of sparse reward
often arises. Delivering non-zero reward frequently enough to allow the agent to achieve
the goal once, let alone to learn to achieve it eγciently from multiple initial conditions,
can be a daunting challenge. State–action pairs that clearly deserve to trigger reward may
be few and far between, and rewards that mark progress toward a goal can be infrequent
because progress is diγcult or even impossible to detect. The agent may wander aimlessly
for long periods of time (what Minsky, 1961, called the “plateau problem”).
In practice, designing a reward signal is often left to an informal trial-and-error search
for a signal that produces acceptable results. If the agent fails to learn, learns too slowly,
or learns the wrong thing, then the designer tweaks the reward signal and tries again.
To do this, the designer judges the agent’s performance by criteria that he or she is
attempting to translate into a reward signal so that the agent’s goal matches his or her
own. And if learning is too slow, the designer may try to design a non-sparse reward signal
that effectively guides learning throughout the agent’s interaction with its environment.
It is tempting to address the sparse reward problem by rewarding the agent for achieving
subgoals that the designer thinks are important way stations to the overall goal. But
augmenting the reward signal with well-intentioned supplemental rewards may lead the
agent to behave differently from what is intended; the agent may end up not achieving
the overall goal. A better way to provide such guidance is to leave the reward signal
alone and instead augment the value-function approximation with an initial guess of what
it should ultimately be, or augment it with initial guesses as to what certain parts of it
should be. For example, suppose we wants to offer v0 : S !R as an initial guess at the
true optimal value function v∗, and that we are using linear function approximation with
features x : S !Rd. Then we would define the initial value function approximation as
^v(s,w) .= w>x(s)+v0(s), (17.11)
and update the weights w as usual. If the initial weight vector is 0, then the initial
value function will be v0, but the asymptotic solution quality will be determined by the
feature vectors as usual. This initialization can also be done for arbitrary nonlinear
approximators and arbitrary forms of v0, though it is not guaranteed to always accelerate
learning.
A particularly effective approach to the sparse reward problem is the shaping tech-
nique introduced by the psychologist B. F. Skinner and described in Section 14.3. The
effectiveness of this technique relies on the fact that sparse reward problems are not just
problems with the reward signal; they are also problems with an agent’s policy in that
it prevents the agent from frequently encountering rewarding states. Shaping involves
changing the reward signal as learning proceeds, starting from a reward signal that is
not sparse given the agent’s initial behavior, and gradually modifying it toward a reward
signal suited to the problem of original interest. Shaping might also involve modifying
the dynamics of the task as learning proceeds. Each modification is made so that the
agent is frequently rewarded given its current behavior. The agent faces a sequence of
increasingly-diγcult reinforcement learning problems, where what is learned at each stage
makes the next-harder problem relatively easy because the agent now encounters reward
more frequently than it would if it did not have prior experience with easier problems.
This kind of shaping is an essential technique in training animals, and it is effective in
computational reinforcement learning as well.
What if you have no idea what the rewards should be, but there is another agent,
perhaps a person, who is already expert at the task and whose behavior can be observed?
In this case you could use methods known variously as “imitation learning,” “learning
from demonstration,” and “apprenticeship learning.” The idea here is to benefit from
the expert agent but leave open the possibility of eventually performing better. Learning
from an expert’s behavior can be done either by learning directly by supervised learning
or by extracting a reward signal using what is known as “inverse reinforcement learning”
and then using a reinforcement learning algorithm with that reward signal to learn a
policy. The task of inverse reinforcement learning as explored by Ng and Russell (2000)
is to try to recover the expert’s reward signal from the expert’s behavior alone. This
cannot be done exactly because a policy can be optimal with respect to many different
reward signals (for example, all policies are optimal with respect to a constant reward
signal), but it is possible to find plausible reward signal candidates. Unfortunately, strong
assumptions are required, including knowledge of the environment’s dynamics and of the
feature vectors in which the reward signal is linear. The method also requires completely
solving the problem (e.g., by dynamic programming methods) multiple times. These
diγculties notwithstanding, Abbeel and Ng (2004) argue that the inverse reinforcement
learning approach can sometimes be more effective than supervised learning for benefiting
from the behavior of an expert.
Another approach to finding a good reward signal is to automate the trial-and-error
search for a good signal that we mentioned above. From an application perspective, the
reward signal is a parameter of the learning algorithm. As is true for other algorithm
parameters, the search for a good reward signal can be automated by defining a space of
feasible candidates and applying an optimization algorithm. The optimization algorithm
evaluates each candidate reward signal by running the reinforcement learning system with
that signal for some number of steps, and then scoring the overall result by a “high-level”
objective function intended to encode the designer’s true goal, ignoring the limitations
of the agent. Reward signals can even be improved via online gradient ascent, where
the gradient is that of the high-level objective function (Sorg, Lewis, and Singh, 2010).
Relating this approach to the natural world, the algorithm for optimizing the high-level
objective function is analogous to evolution, where the high-level objective function is an
animal’s evolutionary fitness determined by the number of its offspring that survive to
reproductive age.
Computational experiments with this bilevel optimization approach—one level analo-
gous to evolution, and the other due to reinforcement learning by individual agents—have
confirmed that intuition alone is not always adequate to devise a good reward signal
(Singh, Lewis, and Barto, 2009). The performance of a reinforcement learning agent as
evaluated by the high-level objective function can be very sensitive to details of the agent’s
reward signal in subtle ways determined by the agent’s limitations and the environment
in which it acts and learns. These experiments have also demonstrated that an agent’s
goal should not always be the same as the goal of the agent’s designer.
At first this seems counterintuitive, but it may be impossible for the agent to achieve the
designer’s goal no matter what its reward signal is. The agent has to learn under various
kinds of constraints, such as limited computational power, limited access to information
about its environment, or limited time to learn. When there are constraints like these,
learning to achieve a goal that is different from the designer’s goal can sometimes end up
getting closer to the designer’s goal than if that goal were pursued directly (Sorg, Singh,
and Lewis, 2010; Sorg, 2011). Examples of this in the natural world are easy to find.
Because we cannot directly assess the nutritional value of most foods, evolution—the
designer of our reward signal—gave us a reward signal that makes us seek certain tastes.
Though certainly not infallible (indeed, possibly detrimental in environments that differ in
certain ways from ancestral environments), this compensates for many of our limitations:
our limited sensory abilities, the limited time over which we can learn, and the risks
involved in finding a healthy diet through personal experimentation. Similarly, because
an animal cannot always observe its own evolutionary fitness, that objective function
does not work as a reward signal for learning. Evolution instead provides reward signals
that are sensitive to observable predictors of evolutionary fitness.
Finally, remember that a reinforcement learning agent is not necessarily like a complete
organism or robot; it can be a component of a larger behaving system. This means
that reward signals may be influenced by things inside the larger behaving agent, such
as motivational states, memories, ideas, or even hallucinations. Reward signals may
also depend on properties of the learning process itself, such as measures of how much
progress learning is making. Making reward signals sensitive to information about internal
factors such as these makes it possible for an agent to learn how to control the “cognitive
architecture” of which it is a part, as well as to acquire knowledge and skills that would be
diγcult to learn from a reward signal that depended only on external events. Possibilities
like these led to the idea of “intrinsically-motivated reinforcement learning” that we
briefly discuss further at the end of the following section.
#### 17.5 Remaining Issues

In this book we have presented the foundations of a reinforcement learning approach to
artificial intelligence. Roughly speaking, that approach is based on model-free and model-
based methods working together, as in the Dyna architecture of Chapter 8, combined
with function approximation as developed in Part II. The focus has been on online and
incremental algorithms, which we see as fundamental even to model-based methods, and
on how these can be applied in off-policy training situations. The full rationale for the
latter has been presented only in this last chapter. That is, we have all along presented off-
policy learning as an appealing way to deal with the explore/exploit dilemma, but only in
this chapter have we discussed learning about many diverse auxiliary tasks simultaneously
with GVFs and learning about the world hierarchically in terms of temporally-abstract
option models, both of which involve off-policy learning. Much remains to be worked
out, as we have indicated throughout the book and as evidenced by the directions for
additional research discussed in this chapter. But suppose we are generous and grant the
broad outlines of everything that we have done in the book and everything that has been
outlined so far in this chapter. What would remain after that? Of course we can’t know
for sure what will be required, but we can make some guesses. In this section we highlight
six further issues which it seems to us will still need to be addressed by future research.
First, we still need powerful parametric function approximation methods that work well
in fully incremental and online settings. Methods based on deep learning and ANNs are
a major step in this direction but, still, only work well with batch training on large data
sets, with training from extensive off-line self play, or with learning from the interleaved
experience of multiple agents on the same task. These and other settings are ways of
working around a basic limitation of today’s deep learning methods, which struggle to
learn rapidly in the incremental, online settings that are most natural for the reinforcement
learning algorithms emphasized in this book. The problem is sometimes described as
one of “catastrophic interference” or “correlated data.” When something new is learned
it tends to replace what has previously been learned rather than adding to it, with the
result that the benefit of the older learning is lost. Techniques such as “replay buffers”
are often used to retain and replay old data so that its benefits are not permanently lost.
An honest assessment has to be that current deep learning methods are not well suited to
online learning. We see no reason that this limitation is insurmountable, but algorithms
that address it, while at the same time retaining the advantages of deep learning, have
not yet been devised. Most current deep learning research is directed toward working
around this limitation rather than removing it.
Second (and perhaps closely related), we still need methods for learning features such
that subsequent learning generalizes well. This issue is an instance of a general problem
variously called “representation learning,” “constructive induction,” and “meta-learning”—
how can we use experience not just to learn a given desired function, but to learn inductive
biases such that future learning generalizes better and is thus faster? This is an old
problem, dating back to the origins of artificial intelligence and pattern recognition in
the 1950s and 1960s.1 Such age should give one pause. Perhaps there is no solution. But
it is equally likely that the time for finding a solution and demonstrating its effectiveness
has not yet arrived. Today machine learning is conducted at a far larger scale than it has
been in the past, and the potential benefits of a good representation learning method have
become much more apparent. We note that a new annual conference—the International
Conference on Learning Representations—has been exploring this and related topics
every year since 2013. It is also less common to explore representation learning within
a reinforcement learning context. Reinforcement learning brings some new possibilities
to this old issue, such as the auxiliary tasks discussed in Section 17.1. In reinforcement
learning, the problem of representation learning can be identified with the problem of
learning the state-update function discussed in Section 17.3.
Third, we still need scalable methods for planning with learned environment models.
Planning methods have proven extremely effective in applications such as AlphaGo
Zero and computer chess in which the model of the environment is known from the
rules of the game or can otherwise be supplied by human designers. But cases of full
model-based reinforcement learning, in which the environment model is learned from
data and then used for planning, are rare. The Dyna system described in Chapter 8 is
one example, but as described there and in most subsequent work it uses a tabular model
without function approximation, which greatly limits its applicability. Only a few studies
have included learned linear models, and even fewer have also explored the inclusion of
temporally-abstract models using options as discussed in Section 17.2.
More work is needed before planning with learned models can be effective. For example,
the learning of the model needs to be selective because the scope of a model strongly
affects planning eγciency. If a model focuses on the key consequences of the most
important options, then planning can be eγcient and rapid, but if a model includes
details of unimportant consequences of options that are unlikely to be selected, then
planning may be almost useless. Environment models should be constructed judiciously
with regard to both their states and dynamics with the goal of optimizing the planning
process. The various parts of the model should be continually monitored as to the degree
to which they contribute to, or detract from, planning eγciency. The field has not
yet addressed this complex of issues or designed model-learning methods that take into
account their implications.
1Some would claim that deep learning solves this problem, for example, that DQN as described in
Section 16.5 illustrates a solution, but we are unconvinced. There is as yet little evidence that deep
learning alone solves the representation learning problem in a general and eγcient way.
A fourth issue that needs to be addressed in future research is that of automating the
choice of tasks on which an agent works and uses to structure its developing competence.
It is usual in machine learning for human designers to set the tasks that the learning
agent is expected to master. Because these tasks are known in advance and remain fixed,
they can be built into the learning algorithm code. However, looking ahead, we will want
the agent to make its own choices about what tasks it should try to master. These might
be subtasks of a specific overall task that is already known, or they might be intended to
create building blocks that permit more eγcient learning of many different tasks that the
agent is likely to face in the future but which are currently unknown.
These tasks may be like the auxiliary tasks or the GVFs discussed in Section 17.1, or
tasks solved by options as discussed in Section 17.2. In forming a GVF, for example, what
should the cumulant, the policy, and the termination function be? The current state of
the art is to select these manually, but far greater power and generality would come from
making these task choices automatically, particularly when they derive from what the
agent has previously constructed as a result of representation learning or experience with
previous subproblems. If GVF design is automated, then the design choices themselves
will have to be explicitly represented. Rather than the task choices being in the mind
of the designer and built into the code, they will have to be in the machine itself in
such a way that they can be set and changed, monitored, filtered, and searched among
automatically. Tasks could then be built hierarchically upon others much like features are
in an ANN. The tasks are the questions, and the contents of the ANN are the answers to
those questions. We expect there will need to be a full hierarchy of questions to match
the hierarchy of answers provided by modern deep learning methods.
The fifth issue that we would like to highlight for future research is that of the
interaction between behavior and learning via some computational analog of curiosity.
In this chapter we have been imagining a setting in which many tasks are being learned
simultaneously, using off-policy methods, from the same stream of experience. The actions
taken will of course influence this stream of experience, which in turn will determine how
much learning occurs and which tasks are learned. When reward is not available, or not
strongly influenced by behavior, the agent is free to choose actions that maximize in
some sense the learning on the tasks, that is, to use some measure of learning progress
as an internal or “intrinsic” reward, implementing a computational form of curiosity. In
addition to measuring learning progress, intrinsic reward can, among other possibilities,
signal the receipt of unexpected, novel, or otherwise interesting input, or can assess the
agent’s ability to cause changes in its environment. Intrinsic reward signals generated in
these ways can be used by an agent to pose tasks for itself by defining auxiliary tasks,
GVFs, or options, as discussed above, so that skills learned in this way can contribute
to the agent’s ability to master future tasks. The result is a computational analog of
something like play. Many preliminary studies of such uses of intrinsic reward signals
have been conducted, and exciting topics for future research remain in this general area.
A final issue that demands attention in future research is that of developing methods to
make it acceptably safe to embed reinforcement learning agents into physical environments.
This is one of the most pressing areas for future research, and we discuss it further in the
following section.
#### 17.6 Reinforcement Learning and the Future of

Artificial Intelligence
When we were writing the first edition of this book in the mid-1990s, artificial intelligence
was making significant progress and was having an impact on society, though it was
mostly still the promise of artificial intelligence that was inspiring developments. Machine
learning was part of that outlook, but it had not yet become indispensable to artificial
intelligence. By today that promise has transitioned to applications that are changing the
lives of millions of people, and machine learning has come into its own as a key technology.
As we write this second edition, some of the most remarkable developments in artificial
intelligence have involved reinforcement learning, most notably “deep reinforcement
learning”—reinforcement learning with function approximation by deep artificial neural
networks. We are at the beginning of a wave of real-world applications of artificial
intelligence, many of which will include reinforcement learning, deep and otherwise, that
will impact our lives in ways that are hard to predict.
But an abundance of successful real-world applications does not mean that true
artificial intelligence has arrived. Despite great progress in many areas, the gulf between
artificial intelligence and the intelligence of humans, and other animals, remains great.
Superhuman performance can be achieved in some domains, even formidable domains
like Go, but it remains a significant challenge to develop systems that are like us in
being complete, interactive agents having general adaptability and problem-solving skills,
emotional sophistication, creativity, and the ability to learn quickly from experience.
With its focus on learning by interacting with dynamic environments, reinforcement
learning, as it develops over the future, will be a critical component of agents with these
abilities.
Reinforcement learning’s connections to psychology and neuroscience (Chapters 14
and 15) underscore its relevance to another longstanding goal of artificial intelligence:
shedding light on fundamental questions about the mind and how it emerges from the
brain. Reinforcement learning theory is already contributing to our understanding of
the brain’s reward, motivation, and decision-making processes, and there is good reason
to believe that through its links to computational psychiatry, reinforcement learning
theory will contribute to methods for treating mental disorders, including drug abuse
and addiction.
Another contribution that reinforcement learning can make over the future is as an
aid to human decision making. Policies derived by reinforcement learning in simulated
environments can advise human decision makers in such areas as education, healthcare,
transportation, energy, and public-sector resource allocation. Particularly relevant is the
key feature of reinforcement learning that it takes long-term consequences of decisions
into account. This is very clear in games like backgammon and Go, where some of
the most impressive results of reinforcement learning have been demonstrated, but it
is also a property of many high-stakes decisions that affect our lives and our planet.
Reinforcement learning follows related methods for advising human decision making that
have been developed in the past by decision analysts in many disciplines. With advanced
function approximation methods and massive computational power, reinforcement learning
methods have the potential to overcome some of the diγculties of scaling up traditional
decision-support methods to larger and more complex problems.
The rapid pace of advances in artificial intelligence has led to warnings that artificial
intelligence poses serious threats to our societies, even to humanity itself. The renowned
scientist and artificial intelligence pioneer Herbert Simon anticipated the warnings we are
hearing today in a presentation at the Earthware Symposium at CMU in 2000 (Simon,
2000). He spoke of the eternal conflict between the promise and perils of any new
knowledge, reminding us of the Greek myths of Prometheus, the idealized hero of modern
science, who stole fire from the gods for the benefit of mankind, and of Pandora, whose
mythical box could be opened by a small and innocent action to release untold perils on
the world. While accepting that this conflict is inevitable, Simon urged us to recognize
that as designers of our future and not mere spectators, the decisions we make can tilt
the scale in Prometheus’ favor. This is certainly true for reinforcement learning, which
can benefit society but can also produce undesirable outcomes if it is carelessly deployed.
Thus, the safety of artificial intelligence applications involving reinforcement learning is a
topic that deserves careful attention.
A reinforcement learning agent can learn by interacting with either the real world or
with a simulation of some piece of the real world, or by a mixture of these two sources of
experience. Simulators provide safe environments in which an agent can explore and learn
without risking real damage to itself or to its environment. In most current applications,
policies are learned from simulated experience instead of direct interaction with the
real world. In addition to avoiding undesirable real-world consequences, learning from
simulated experience can make virtually unlimited data available for learning, generally
at less cost than needed to obtain real experience, and because simulations typically run
much faster than real time, learning can often occur more quickly than if it relied on real
experience.
Nevertheless, the full potential of reinforcement learning requires reinforcement learning
agents to be embedded into the flow of real-world experience, where they act, explore,
and learn in our world, and not just in their worlds. After all, reinforcement learning
algorithms—at least those upon which we focus in this book—are designed to learn online,
and they emulate many aspects of how animals are able to survive in nonstationary and
hostile environments. Embedding reinforcement learning agents in the real world can be
transformative in realizing the promises of artificial intelligence to amplify and extend
human abilities.
A major reason for wanting a reinforcement learning agent to act and learn in the real
world is that it is often diγcult, sometimes impossible, to simulate real-world experience
with enough fidelity to make the resulting policies, whether derived by reinforcement
learning or by other methods, work well—and safely—when directing real actions. This
is especially true for environments whose dynamics depend on the behavior of humans,
such as in education, healthcare, transportation, and public policy—domains that can
surely benefit from improved decision making. However, it is for real-world embedded
agents that warnings about potential dangers of artificial intelligence need to be heeded.
Some of these warnings are particularly relevant to reinforcement learning. Because
reinforcement learning is based on optimization, it inherits the plusses and minuses of all
optimization methods. On the minus side is the problem of devising objective functions,
or reward signals in the case of reinforcement learning, so that optimization produces
the desired results while avoiding undesirable results. We said in Section 17.4 that
reinforcement learning agents can discover unexpected ways to make their environments
deliver reward, some of which might be undesirable, or even dangerous. When we specify
what we want a system to learn only indirectly, as we do in designing a reinforcement
learning system’s reward signal, we will not know how closely the agent will fulfill our desire
until its learning is complete. This is hardly a new problem with reinforcement learning;
recognition of it has a long history in both literature and engineering. For example, in
Goethe’s poem “The Sorcerer’s Apprentice” (Goethe, 1878), the apprentice uses magic to
enchant a broom to do his job of fetching water, but the result is an unintended flood due
to the apprentice’s inadequate knowledge of magic. In the engineering context, Norbert
Wiener, the founder of cybernetics, warned of this problem more than half a century ago
by relating the supernatural story of “The Monkey’s Paw” (Wiener, 1964): “... it grants
what you ask for, not what you should have asked for or what you intend” (p. 59). The
problem has also been discussed at length in a modern context by Nick Bostrom (2014).
Anyone having experience with reinforcement learning has likely seen their systems
discover unexpected ways to obtain a lot of reward. Sometimes the unexpected behavior
is good: it solves a problem in a nice new way. In other instances, what the agent
learns violates considerations that the system designer may never have thought about.
Careful design of reward signals is essential if an agent is to act in the real world with no
opportunity for human vetting of its actions or means to easily interrupt its behavior.
Despite the possibility of unintended negative consequences, optimization has been used
for hundreds of years by engineers, architects, and others whose designs have positively
impacted the world. We owe much that is good in our environment to the application
of optimization methods. Many approaches have been developed to mitigate the risk
of optimization, such as adding hard and soft constraints, restricting optimization to
robust and risk-sensitive policies, and optimizing with multiple objective functions. Some
of these approaches have been adapted to reinforcement learning, and more research is
needed to address these concerns. The problem of ensuring that a reinforcement learning
agent’s goal is attuned to our own remains a challenge.
Another challenge if reinforcement learning agents are to act and learn in the real world
is not just about what they might learn eventually, but about how they will behave while
they are learning. How do you make sure that an agent gets enough experience to learn a
high-performing policy, all the while not harming its environment, other agents, or itself
(or more realistically, while keeping the probability of harm acceptably low)? This problem
is also not novel or unique to reinforcement learning. Risk management and mitigation
for embedded reinforcement learning is similar to what control engineers have had to
confront from the beginning of using automatic control in situations where a controller’s
behavior can have unacceptable, possibly catastrophic, consequences, as in the control of
an aircraft or a delicate chemical process. Control applications rely on careful system
modeling, model validation, and extensive testing, and there is a highly-developed body
of theory aimed at ensuring convergence and stability of adaptive controllers designed for
use when the dynamics of the system to be controlled are not fully known. Theoretical
guarantees are never iron-clad because they depend on the validity of the assumptions
underlying the mathematics, but without this theory, combined with risk-management
and mitigation practices, automatic control—adaptive and otherwise—would not be as
beneficial as it is today in improving the quality, eγciency, and cost-effectiveness of
processes on which we have come to rely. One of the most pressing areas for future
reinforcement learning research is to adapt and extend methods developed in control
engineering with the goal of making it acceptably safe to fully embed reinforcement
learning agents into physical environments.
In closing, we return to Simon’s call for us to recognize that we are designers of our
future and not simply spectators. By decisions we make as individuals, and by the
influence we can exert on how our societies are governed, we can work toward ensuring
that the benefits made possible by a new technology outweigh the harm it can cause.
There is ample opportunity to do this in the case of reinforcement learning, which can
help improve the quality, fairness, and sustainability of life on our planet, but which
can also release new perils. A threat already here is the displacement of jobs caused
by applications of artificial intelligence. Still there are good reasons to believe that the
benefits of artificial intelligence can outweigh the disruption it causes. As to safety,
hazards possible with reinforcement learning are not completely different from those
that have been managed successfully for related applications of optimization and control
methods. As reinforcement learning moves out into the real world in future applications,
developers have an obligation to follow best practices that have evolved for similar
technologies, while at the same time extending them to make sure that Prometheus keeps
the upper hand.
Bibliographical and Historical Remarks
17.1 General value functions were first explicitly identified by Sutton and colleagues
(Sutton, 1995a; Sutton et al., 2011; Modayil, White, and Sutton, 2013). Ring (in
preparation) developed an extensive thought experiment with GVFs (“forecasts”)
that has been influential despite not yet having been published.
The first demonstrations of multi-headed learning in reinforcement learning
were by Jaderberg et al. (2017). Bellemare, Dabney, and Munos (2017) showed
that predicting more things about the distribution of reward could significantly
accelerate learning to optimize its expectation, an instance of auxiliary tasks.
Many others have since taken up this line of research.
The general theory of classical conditioning as learned predictions together with
built-in, reflexive reactions to the predictions has not to our knowledge been
clearly articulated in the psychological literature. Modayil and Sutton (2014)
describe it as an approach to the engineering of robots and other agents, calling
it “Pavlovian control” to allude to its roots in classical conditioning.
17.2 The formalization of temporally abstract courses of action as options was intro-
duced by Sutton, Precup, and Singh (1999), building on prior work by Parr (1998)
and Sutton (1995a), and on classical work on Semi-MDPs (e.g., see Puterman,
1994). Precup’s (2000) PhD thesis developed option ideas fully. An important
limitation of these early works is that they did not treat the off-policy case
with function approximation. Intra-option learning in general requires off-policy
learning, which could not be done reliably with function approximation at that
time. Although now we have a variety of stable off-policy learning methods using
function approximation, their combination with option ideas had not been signif-
icantly explored at the time of publication of this book. Barto and Mahadevan
(2003) and Hengst (2012) review the options formalism and other approaches to
temporal abstraction.
Using GVFs to implement option models has not previously been described. Our
presentation uses the trick introduced by Modayil, White, and Sutton (2014) for
predicting signals at the termination of policies.
Among the few works that have learned option models with function approxi-
mation are those by Sorg and Singh (2010), and by Bacon, Harb, and Precup
(2017).
The extension of options and option models to the average-reward setting has
not yet been developed in the literature.
17.3 A good presentation of the POMDP approach is given by Monahan (1982). PSRs
and tests were introduced by Littman, Sutton, and Singh (2002). OOMs were
introduced by Jaeger (1997, 1998, 2000). Sequential Systems, which unify PSRs,
OOMs, and many other works, were introduced in the PhD thesis of Michael Thon
(2017; Thon and Jaeger, 2015). Extensions to networks of temporal relationships
were developed by Tanner (2006; Sutton and Tanner, 2005) and then extended
to options (Sutton, Rafols, and Koop, 2006).
The theory of reinforcement learning with a non-Markov state representation was
developed explicitly by Singh, Jaakkola, and Jordan (1994; Jaakkola, Singh, and
Jordan, 1995). Early reinforcement learning approaches to partial observability
were developed by Chrisman (1992), McCallum (1993, 1995), Parr and Russell
(1995), Littman, Cassandra, and Kaelbling (1995), and by Lin and Mitchell
(1992).
17.4 Early efforts to include advice and teaching in reinforcement learning include
those by Lin (1992), Maclin and Shavlik (1994), Clouse (1996), and Clouse and
Utgoff (1992).
Skinner’s shaping should not be confused with the “potential-based shaping”
technique introduced by Ng, Harada, and Russell (1999). Their technique has
been shown by Wiewiora (2003) to be equivalent to the simpler idea of providing
an initial approximation to the value function, as in (17.11).
17.5 We recommend the book by Goodfellow, Bengio, and Courville (2016) for discus-
sion of today’s deep learning techniques. The problem of catastrophic interference
in ANNs was developed by McCloskey and Cohen (1989), Ratcliff (1990), and
French (1999). The idea of a replay buffer was introduced by Lin (1992) and used
prominently in deep learning in the Atari game playing system (Section 16.5,
Mnih et al., 2013, 2015).
Minsky (1961) was one of the first to identify the problem of representation
learning.
Among the few works to consider planning with learned, approximate models
are those by Kuvayev and Sutton (1996), Sutton, Szepesvari, Geramifard, and
Bowling (2008), Nouri and Littman (2009), and Hester and Stone (2012).
The need to be selective in model construction to avoid slowing planning is well
known in artificial intelligence. Some of the classic work is by Minton (1990) and
Tambe, Newell, and Rosenbloom (1990). Hauskrecht, Meuleau, Kaelbling, Dean,
and Boutilier (1998) showed this effect in MDPs with deterministic options.
Schmidhuber (1991a, b) proposed how something like curiosity would result if
reward signals were a function of how quickly an agent’s environment model
is improving. The empowerment function proposed by Klyubin, Polani, and
Nehaniv (2005) is an information-theoretic measure of an agent’s ability to control
its environment that can function as an intrinsic reward signal. Baldassarre and
Mirolli (2013) is a collection of contributions by researchers studying intrinsic
reward and motivation from both biological and computational perspectives,
including a perspective on “intrinsically-motivated reinforcement learning,” to
use the term introduced by Singh, Barto, and Chentenez (2004). See also Oudeyer
and Kaplan (2007), Oudeyer, Kaplan, and Hafner (2007), and Barto (2013).

## 推荐学习资源

- [Hindsight Experience Replay (arXiv:1707.01495)](https://arxiv.org/abs/1707.01495)
- [Curiosity-driven Exploration by Self-supervised Prediction (arXiv:1705.05363)](https://arxiv.org/abs/1705.05363)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-mdp`、`rl-ppo`、`dqn`、`sac`、`offline-rl`、`il`

