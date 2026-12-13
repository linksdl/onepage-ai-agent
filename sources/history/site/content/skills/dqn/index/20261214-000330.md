+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "值函数强化学习"
skill_id = "dqn"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 12
description = "值函数强化学习：DQN、Double DQN、Dueling、优先经验回放、Rainbow 与目标网络，含公式、对比表、代码与面试追问链。"
math = true
+++

# 值函数强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`dqn`

## 技能概述

DQN 用神经网络近似 Q 值函数，把 Q-learning 扩展到高维状态（如图像），是深度强化学习的开创性工作。它的两大稳定化技巧——**经验回放**（打破样本相关、复用数据）和**目标网络**（稳定 TD 目标）——成为后续算法标配。Double/Dueling/PER/Rainbow 等改进逐步解决 Q 值过估计、样本效率等问题。

主线：**Q-learning → DQN + 经验回放 + 目标网络 → Double/Dueling → Rainbow 集成改进**。

```mermaid
flowchart TD
    A[Q-learning] --> B[DQN<br/>神经网络近似Q]
    B --> C[经验回放 Replay Buffer<br/>随机采样去相关]
    B --> D[目标网络 Target Net<br/>稳定TD目标]
    C & D --> E[TD损失<br/>L= r+γmaxQ' - Q ²]
    E --> F[改进]
    F --> F1[Double DQN<br/>解耦动作选择与评估]
    F --> F2[Dueling<br/>V+A 分离]
    F --> F3[PER优先回放]
    F --> F4[多步回报/NoisyNet/C51]
    F1 & F2 & F3 & F4 --> G[Rainbow 集成]
```

## DQN 核心

Q-learning 更新：$Q(s,a)\gets Q(s,a)+\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]$。DQN 用网络 $Q_\theta$ 近似，损失：
$$L(\theta)=\mathbb{E}_{(s,a,r,s')\sim\mathcal{D}}\big[\big(r+\gamma\max_{a'}Q_{\theta^-}(s',a')-Q_\theta(s,a)\big)^2\big]$$
$\theta^-$ 是**目标网络**参数（定期从 $\theta$ 同步），$\mathcal{D}$ 是**经验回放缓冲**（存历史转移，随机采样训练）。

- **经验回放**：随机采样打破时间相关、提高样本复用、平滑分布；
- **目标网络**：让 TD 目标短期固定，避免自举目标随参数频繁变化导致震荡发散。

## 改进

- **Double DQN**：Q-learning 的 $\max$ 同时用于选动作和评估，导致**过估计**。Double DQN 用在线网络选动作、目标网络评估：$r+\gamma Q_{\theta^-}(s',\arg\max_{a'}Q_\theta(s',a'))$；
- **Dueling DQN**：把 Q 拆成状态价值 $V(s)$ 与动作优势 $A(s,a)$：$Q=V+A$（用减去均值保证可辨识），适合"状态好坏与具体动作无关"的场景；
- **PER（优先经验回放）**：按 TD 误差优先采样难样本，重要度权重纠正偏差；
- **多步回报**：用 n 步奖励平衡偏差方差；
- **NoisyNet**：参数加噪声做探索，替代 $\epsilon$-greedy；
- **C51/分布式 RL**：学回报分布而非期望。

**Rainbow** 把这些改进集成，是 DQN 系的强基线。

| 变体 | 解决问题 |
| --- | --- |
| Double DQN | Q 值过估计 |
| Dueling | V/A 分离 |
| PER | 样本效率 |
| Rainbow | 综合集成 |

## 代码：DQN 核心

```python
import torch, torch.nn.functional as F

def dqn_loss(q_net, target_net, batch, gamma=0.99):
    s, a, r, s_, done = batch
    q = q_net(s).gather(1, a)                        # 当前Q [B,1]
    with torch.no_grad():
        q_next = target_net(s_).max(1, keepdim=True)[0]
    y = r + gamma * q_next * (~done)
    return F.mse_loss(q, y)

# 训练循环要点：
# 1. env.step → 存 (s,a,r,s',done) 到 replay buffer
# 2. 随机采样 batch → dqn_loss → 反传更新 q_net
# 3. 每 C 步：target_net.load_state_dict(q_net.state_dict())
# 4. 探索用 ε-greedy（ε 逐渐衰减）
```

## 面试追问链

- **Q：DQN 为什么需要经验回放？** → 打破连续样本的时间相关、复用稀有经验、稳定训练分布。
- **Q：目标网络的作用？** → 固定 TD 目标短期不变，避免自举目标与在线网络同步变化导致发散。
- **Q：Double DQN 解决什么？** → max 操作导致 Q 值系统性过估计，解耦选择与评估纠正偏差。
- **Q：为什么 Q 会被高估？** → max 对噪声取最大，期望偏向高估（winner's curse）。
- **Q：Dueling 架构为什么有用？** → 有些状态价值与动作无关，分离 V/A 学得更高效。
- **Q：on-policy vs off-policy？** → DQN 是 off-policy（回放缓冲里旧策略数据可复用），PPO 是 on-policy（见 `rl-ppo`）。
- **Q：Rainbow 集成了什么？** → Double/Dueling/PER/多步/NoisyNet/分布式等改进。
- **Q：DQN 适合什么动作空间？** → 离散动作；连续动作用 DDPG/SAC/TD3（见 `sac`）。

<!-- course-full-migration:hrl:lesson7:start -->

## 动手学强化学习 · 第7章 DQN 算法

教程链接：[DQN 算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第7章-DQN算法.ipynb)

从DQN开始，将会用到`rl_utils`库，请下载 [`rl_utils.py`](rl_utils.py) 文件。

```python
import random
import gym
import numpy as np
import collections
from tqdm import tqdm
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils
from typing import Union
```

```python
class Qnet(torch.nn.Module):
    ''' 只有一层隐藏层的Q网络 '''
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super(Qnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))  # 隐藏层使用ReLU激活函数
        return self.fc2(x)
```

```python
class ReplayBuffer:
    ''' 经验回放池 '''
    def __init__(self, capacity:int):
        self.buffer = collections.deque(maxlen=capacity)    # 队列,先进先出

    def add(self, state:np.ndarray, action:int, reward:float, next_state:np.ndarray, done:bool):     # 将数据加入buffer
        self.buffer.append((state, action, reward, next_state, done)) 

    def sample(self, batch_size:int):   # 从buffer中采样数据,数量为batch_size
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done 

    def size(self) -> int:  # 目前buffer中数据的数量
        return len(self.buffer)
```

```python
class DQN:
    ''' DQN算法 '''
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, 
            learning_rate:float, gamma:float, epsilon:float, 
            target_update:int, device:torch.device
        ):
        self.action_dim = action_dim
        # Q网络
        self.q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)  
        # 目标网络
        self.target_q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)
        # 使用Adam优化器
        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=learning_rate)
        
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略
        self.target_update = target_update  # 目标网络更新频率
        self.count = 0  # 计数器,记录更新次数
        self.device = device

    def take_action(self, state) -> int:  # epsilon-贪婪策略采取动作
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def update(self, transition_dict:dict):
        states = torch.tensor(transition_dict['states'], 
                            dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], 
                            dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                            dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                            dtype=torch.float).view(-1, 1).to(self.device)
        # Q值
        q_values = self.q_net(states).gather(1, actions)  
        # 下个状态的最大Q值
        max_next_q_values = self.target_q_net(next_states).max(1)[0].view(-1, 1)
        # TD误差目标
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)  
        # 均方误差损失函数
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))  

        self.optimizer.zero_grad()  # PyTorch中默认梯度会累积,这里需要显式将梯度置为0
        dqn_loss.backward()  # 反向传播更新参数
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())  # 更新目标网络
        self.count += 1
```

```python
lr = 2e-3
num_episodes = 500
hidden_dim = 128
gamma = 0.98
epsilon = 0.01
target_update = 10
buffer_size = 10000
minimal_size = 500
batch_size = 64
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done, _ = env.step(action)
                replay_buffer.add(state, action, reward, next_state, done)
                state = next_state
                episode_return += reward
                # 当buffer数据的数量超过一定值后,才进行Q网络训练
                if replay_buffer.size() > minimal_size:
                    b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                    transition_dict = {
                        'states': b_s,
                        'actions': b_a,
                        'next_states': b_ns,
                        'rewards': b_r,
                        'dones': b_d
                    }
                    agent.update(transition_dict)
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)
```

```python
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()
```

```python
class ConvolutionalQnet(torch.nn.Module):
    ''' 加入卷积层的Q网络 '''
    def __init__(self, action_dim, in_channels=4):
        super(ConvolutionalQnet, self).__init__()
        self.conv1 = torch.nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc4 = torch.nn.Linear(7 * 7 * 64, 512)
        self.head = torch.nn.Linear(512, action_dim)

    def forward(self, x):
        x = x / 255
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc4(x))
        return self.head(x)
```

<!-- course-full-migration:hrl:lesson7:end -->

<!-- course-full-migration:hrl-code:lesson7:start -->

## 动手学强化学习 · 第7章 DQN 算法 · 代码

```python
import random
import gym
import numpy as np
import collections
from tqdm import tqdm
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils
```

```python
class ReplayBuffer:
    ''' 经验回放池 '''
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)  # 队列,先进先出

    def add(self, state, action, reward, next_state, done):  # 将数据加入buffer
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):  # 从buffer中采样数据,数量为batch_size
        transitions = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = zip(*transitions)
        return np.array(state), action, reward, np.array(next_state), done

    def size(self):  # 目前buffer中数据的数量
        return len(self.buffer)
```

```python
class Qnet(torch.nn.Module):
    ''' 只有一层隐藏层的Q网络 '''
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))  # 隐藏层使用ReLU激活函数
        return self.fc2(x)
```

```python
class DQN:
    ''' DQN算法 '''
    def __init__(self, state_dim, hidden_dim, action_dim, learning_rate, gamma,
                 epsilon, target_update, device):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim,
                          self.action_dim).to(device)  # Q网络
        # 目标网络
        self.target_q_net = Qnet(state_dim, hidden_dim,
                                 self.action_dim).to(device)
        # 使用Adam优化器
        self.optimizer = torch.optim.Adam(self.q_net.parameters(),
                                          lr=learning_rate)
        self.gamma = gamma  # 折扣因子
        self.epsilon = epsilon  # epsilon-贪婪策略
        self.target_update = target_update  # 目标网络更新频率
        self.count = 0  # 计数器,记录更新次数
        self.device = device

    def take_action(self, state):  # epsilon-贪婪策略采取动作
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor([state], dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)  # Q值
        # 下个状态的最大Q值
        max_next_q_values = self.target_q_net(next_states).max(1)[0].view(
            -1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones
                                                                )  # TD误差目标
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))  # 均方误差损失函数
        self.optimizer.zero_grad()  # PyTorch中默认梯度会累积,这里需要显式将梯度置为0
        dqn_loss.backward()  # 反向传播更新参数
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(
                self.q_net.state_dict())  # 更新目标网络
        self.count += 1
```

```python
lr = 2e-3
num_episodes = 500
hidden_dim = 128
gamma = 0.98
epsilon = 0.01
target_update = 10
buffer_size = 10000
minimal_size = 500
batch_size = 64
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = ReplayBuffer(buffer_size)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done, _ = env.step(action)
                replay_buffer.add(state, action, reward, next_state, done)
                state = next_state
                episode_return += reward
                # 当buffer数据的数量超过一定值后,才进行Q网络训练
                if replay_buffer.size() > minimal_size:
                    b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(batch_size)
                    transition_dict = {
                        'states': b_s,
                        'actions': b_a,
                        'next_states': b_ns,
                        'rewards': b_r,
                        'dones': b_d
                    }
                    agent.update(transition_dict)
            return_list.append(episode_return)
            if (i_episode + 1) % 10 == 0:
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

# Iteration 0: 100%|██████████| 50/50 [00:00<00:00, 764.86it/s, episode=50,
# return=9.300]
# Iteration 1: 100%|██████████| 50/50 [00:04<00:00, 10.66it/s, episode=100,
# return=12.300]
# Iteration 2: 100%|██████████| 50/50 [00:24<00:00,  2.05it/s, episode=150,
# return=123.000]
# Iteration 3: 100%|██████████| 50/50 [01:25<00:00,  1.71s/it, episode=200,
# return=153.600]
# Iteration 4: 100%|██████████| 50/50 [01:30<00:00,  1.80s/it, episode=250,
# return=180.500]
# Iteration 5: 100%|██████████| 50/50 [01:24<00:00,  1.68s/it, episode=300,
# return=185.000]
# Iteration 6: 100%|██████████| 50/50 [01:32<00:00,  1.85s/it, episode=350,
# return=193.900]
# Iteration 7: 100%|██████████| 50/50 [01:31<00:00,  1.84s/it, episode=400,
# return=196.600]
# Iteration 8: 100%|██████████| 50/50 [01:33<00:00,  1.88s/it, episode=450,
# return=193.800]
# Iteration 9: 100%|██████████| 50/50 [01:34<00:00,  1.88s/it, episode=500,
# return=200.000]
```

```python
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()
```

```python
class ConvolutionalQnet(torch.nn.Module):
    ''' 加入卷积层的Q网络 '''
    def __init__(self, action_dim, in_channels=4):
        super(ConvolutionalQnet, self).__init__()
        self.conv1 = torch.nn.Conv2d(in_channels, 32, kernel_size=8, stride=4)
        self.conv2 = torch.nn.Conv2d(32, 64, kernel_size=4, stride=2)
        self.conv3 = torch.nn.Conv2d(64, 64, kernel_size=3, stride=1)
        self.fc4 = torch.nn.Linear(7 * 7 * 64, 512)
        self.head = torch.nn.Linear(512, action_dim)

    def forward(self, x):
        x = x / 255
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = F.relu(self.fc4(x))
        return self.head(x)
```

<!-- course-full-migration:hrl-code:lesson7:end -->

<!-- course-full-migration:hrl:lesson8:start -->

## 动手学强化学习 · 第8章 DQN 改进算法

教程链接：[DQN 改进算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第8章-DQN改进算法.ipynb)

### 1. Double DQN

```python
import random
import gym
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils
from tqdm import tqdm

class Qnet(torch.nn.Module):
    ''' 只有一层隐藏层的Q网络 '''
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super(Qnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

```python
class DQN:
    ''' DQN算法,包括Double DQN '''
    def __init__(self,
                 state_dim:int,
                 hidden_dim:int,
                 action_dim:int,
                 learning_rate:float,
                 gamma:float,
                 epsilon:float,
                 target_update:int,
                 device:torch.device,
                 dqn_type:str='VanillaDQN'):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)
        self.target_q_net = Qnet(state_dim, hidden_dim,
                                 self.action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(),
                                          lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.count = 0
        self.dqn_type = dqn_type
        self.device = device

    def take_action(self, state) -> int:
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action
    
    def max_q_value(self, state) -> int:
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        return self.q_net(state).max().item()

    def update(self, transition_dict:dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)  # Q值
        # 下个状态的最大Q值
        if self.dqn_type == 'DoubleDQN': # DQN与Double DQN的区别
            max_action = self.q_net(next_states).max(1)[1].view(-1, 1)
            max_next_q_values = self.target_q_net(next_states).gather(1, max_action)
        else: # DQN的情况
            max_next_q_values = self.target_q_net(next_states).max(1)[0].view(-1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)  # TD误差目标
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))  # 均方误差损失函数
        self.optimizer.zero_grad()  # PyTorch中默认梯度会累积,这里需要显式将梯度置为0
        dqn_loss.backward()  # 反向传播更新参数
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())  # 更新目标网络
        self.count += 1
```

```python
lr = 1e-2
num_episodes = 200
hidden_dim = 128
gamma = 0.98
epsilon = 0.01
target_update = 50
buffer_size = 5000
minimal_size = 1000
batch_size = 64
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'Pendulum-v1'
env = gym.make(env_name)
state_dim = env.observation_space.shape[0]
action_dim = 11  # 将连续动作分成11个离散动作

def dis_to_con(discrete_action:int, env:gym.Env, action_dim:int):  # 离散动作转回连续的函数
    action_lowbound = env.action_space.low[0]  # 连续动作的最小值
    action_upbound = env.action_space.high[0]  # 连续动作的最大值
    return action_lowbound + (discrete_action /
                              (action_dim - 1)) * (action_upbound -
                                                   action_lowbound)
```

```python
def train_DQN(agent:DQN, env:gym.Env, num_episodes:int, replay_buffer:rl_utils.ReplayBuffer, 
            minimal_size:int, batch_size:int):
    return_list = []
    max_q_value_list = []
    max_q_value = 0
    for i in range(10):
        with tqdm(total=int(num_episodes / 10),
                  desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    max_q_value = agent.max_q_value(
                        state) * 0.005 + max_q_value * 0.995  # 平滑处理
                    max_q_value_list.append(max_q_value)  # 保存每个状态的最大Q值
                    action_continuous = dis_to_con(action, env, agent.action_dim)
                    next_state, reward, done, _ = env.step([action_continuous])
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward
                    if replay_buffer.size() > minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(
                            batch_size)
                        transition_dict = {
                            'states': b_s,
                            'actions': b_a,
                            'next_states': b_ns,
                            'rewards': b_r,
                            'dones': b_d
                        }
                        agent.update(transition_dict)
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({
                        'episode':
                        '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return':
                        '%.3f' % np.mean(return_list[-10:])
                    })
                pbar.update(1)
    return return_list, max_q_value_list
```

```python
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device)
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('DQN on {}'.format(env_name))
plt.show()
```

```python
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device, 'DoubleDQN')
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Double DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('Double DQN on {}'.format(env_name))
plt.show()
```

我们可以发现，与普通的 DQN 相比，Double DQN 比较少出现Q值大于 0 的情况，说明Q值过高估计的问题得到了很大缓解。

### 2. Dueling DQN

```python
class VAnet(torch.nn.Module):
    ''' 只有一层隐藏层的A网络和V网络 '''
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(VAnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)  # 共享网络部分
        self.fc_A = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_V = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        A = self.fc_A(F.relu(self.fc1(x)))
        V = self.fc_V(F.relu(self.fc1(x)))
        Q = V + A - A.mean(1).view(-1, 1)  # Q值由V值和A值计算得到
        return Q
```

```python
class DQN:
    ''' DQN算法,包括Double DQN和Dueling DQN '''
    def __init__(self,
                 state_dim,
                 hidden_dim,
                 action_dim,
                 learning_rate,
                 gamma,
                 epsilon,
                 target_update,
                 device,
                 dqn_type='VanillaDQN'):
        self.action_dim = action_dim
        if dqn_type == 'DuelingDQN':  # Dueling DQN采取不一样的网络框架
            self.q_net = VAnet(state_dim, hidden_dim,
                               self.action_dim).to(device)
            self.target_q_net = VAnet(state_dim, hidden_dim,
                                      self.action_dim).to(device)
        else:
            self.q_net = Qnet(state_dim, hidden_dim,
                              self.action_dim).to(device)
            self.target_q_net = Qnet(state_dim, hidden_dim,
                                     self.action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(),
                                          lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.count = 0
        self.dqn_type = dqn_type
        self.device = device

    def take_action(self, state):
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def max_q_value(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        return self.q_net(state).max().item()

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)
        if self.dqn_type == 'DoubleDQN':
            max_action = self.q_net(next_states).max(1)[1].view(-1, 1)
            max_next_q_values = self.target_q_net(next_states).gather(
                1, max_action)
        else:
            max_next_q_values = self.target_q_net(next_states).max(1)[0].view(
                -1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))
        self.optimizer.zero_grad()
        dqn_loss.backward()
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.count += 1
```

```python
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device, 'DuelingDQN')
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Dueling DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('Dueling DQN on {}'.format(env_name))
plt.show()
```

相比于传统的 DQN，Dueling DQN 在多个动作选择下的学习更加稳定，得到的回报最大值也更大。由 Dueling DQN 的原理可知，随着动作空间的增大，Dueling DQN 相比于 DQN 的优势更为明显。

<!-- course-full-migration:hrl:lesson8:end -->

<!-- course-full-migration:hrl-code:lesson8:start -->

## 动手学强化学习 · 第8章 DQN 改进算法 · 代码

```python
import random
import gym
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import rl_utils
from tqdm import tqdm

class Qnet(torch.nn.Module):
    ''' 只有一层隐藏层的Q网络 '''
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(Qnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

```python
class DQN:
    ''' DQN算法,包括Double DQN '''
    def __init__(self,
                 state_dim,
                 hidden_dim,
                 action_dim,
                 learning_rate,
                 gamma,
                 epsilon,
                 target_update,
                 device,
                 dqn_type='VanillaDQN'):
        self.action_dim = action_dim
        self.q_net = Qnet(state_dim, hidden_dim, self.action_dim).to(device)
        self.target_q_net = Qnet(state_dim, hidden_dim,
                                 self.action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(),
                                          lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.count = 0
        self.dqn_type = dqn_type
        self.device = device

    def take_action(self, state):
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor([state], dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def max_q_value(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        return self.q_net(state).max().item()

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)  # Q值
        # 下个状态的最大Q值
        if self.dqn_type == 'DoubleDQN': # DQN与Double DQN的区别
            max_action = self.q_net(next_states).max(1)[1].view(-1, 1) 
            max_next_q_values = self.target_q_net(next_states).gather(1, max_action)
        else: # DQN的情况
            max_next_q_values = self.target_q_net(next_states).max(1)[0].view(-1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)  # TD误差目标
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))  # 均方误差损失函数
        self.optimizer.zero_grad()  # PyTorch中默认梯度会累积,这里需要显式将梯度置为0
        dqn_loss.backward()  # 反向传播更新参数
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(
                self.q_net.state_dict())  # 更新目标网络
        self.count += 1
```

```python
lr = 1e-2
num_episodes = 200
hidden_dim = 128
gamma = 0.98
epsilon = 0.01
target_update = 50
buffer_size = 5000
minimal_size = 1000
batch_size = 64
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

env_name = 'Pendulum-v0'
env = gym.make(env_name)
state_dim = env.observation_space.shape[0]
action_dim = 11  # 将连续动作分成11个离散动作

def dis_to_con(discrete_action, env, action_dim):  # 离散动作转回连续的函数
    action_lowbound = env.action_space.low[0]  # 连续动作的最小值
    action_upbound = env.action_space.high[0]  # 连续动作的最大值
    return action_lowbound + (discrete_action /
                              (action_dim - 1)) * (action_upbound -
                                                   action_lowbound)
```

```python
def train_DQN(agent, env, num_episodes, replay_buffer, minimal_size,
              batch_size):
    return_list = []
    max_q_value_list = []
    max_q_value = 0
    for i in range(10):
        with tqdm(total=int(num_episodes / 10),
                  desc='Iteration %d' % i) as pbar:
            for i_episode in range(int(num_episodes / 10)):
                episode_return = 0
                state = env.reset()
                done = False
                while not done:
                    action = agent.take_action(state)
                    max_q_value = agent.max_q_value(
                        state) * 0.005 + max_q_value * 0.995  # 平滑处理
                    max_q_value_list.append(max_q_value)  # 保存每个状态的最大Q值
                    action_continuous = dis_to_con(action, env,
                                                   agent.action_dim)
                    next_state, reward, done, _ = env.step([action_continuous])
                    replay_buffer.add(state, action, reward, next_state, done)
                    state = next_state
                    episode_return += reward
                    if replay_buffer.size() > minimal_size:
                        b_s, b_a, b_r, b_ns, b_d = replay_buffer.sample(
                            batch_size)
                        transition_dict = {
                            'states': b_s,
                            'actions': b_a,
                            'next_states': b_ns,
                            'rewards': b_r,
                            'dones': b_d
                        }
                        agent.update(transition_dict)
                return_list.append(episode_return)
                if (i_episode + 1) % 10 == 0:
                    pbar.set_postfix({
                        'episode':
                        '%d' % (num_episodes / 10 * i + i_episode + 1),
                        'return':
                        '%.3f' % np.mean(return_list[-10:])
                    })
                pbar.update(1)
    return return_list, max_q_value_list
```

```python
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device)
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('DQN on {}'.format(env_name))
plt.show()
```

```python
random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device, 'DoubleDQN')
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Double DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('Double DQN on {}'.format(env_name))
plt.show()
```

```python
class VAnet(torch.nn.Module):
    ''' 只有一层隐藏层的A网络和V网络 '''
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(VAnet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)  # 共享网络部分
        self.fc_A = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_V = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        A = self.fc_A(F.relu(self.fc1(x)))
        V = self.fc_V(F.relu(self.fc1(x)))
        Q = V + A - A.mean(1).view(-1, 1)  # Q值由V值和A值计算得到
        return Q

class DQN:
    ''' DQN算法,包括Double DQN和Dueling DQN '''
    def __init__(self,
                 state_dim,
                 hidden_dim,
                 action_dim,
                 learning_rate,
                 gamma,
                 epsilon,
                 target_update,
                 device,
                 dqn_type='VanillaDQN'):
        self.action_dim = action_dim
        if dqn_type == 'DuelingDQN':  # Dueling DQN采取不一样的网络框架
            self.q_net = VAnet(state_dim, hidden_dim,
                               self.action_dim).to(device)
            self.target_q_net = VAnet(state_dim, hidden_dim,
                                      self.action_dim).to(device)
        else:
            self.q_net = Qnet(state_dim, hidden_dim,
                              self.action_dim).to(device)
            self.target_q_net = Qnet(state_dim, hidden_dim,
                                     self.action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.q_net.parameters(),
                                          lr=learning_rate)
        self.gamma = gamma
        self.epsilon = epsilon
        self.target_update = target_update
        self.count = 0
        self.dqn_type = dqn_type
        self.device = device

    def take_action(self, state):
        if np.random.random() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            state = torch.tensor([state], dtype=torch.float).to(self.device)
            action = self.q_net(state).argmax().item()
        return action

    def max_q_value(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        return self.q_net(state).max().item()

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(
            self.device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(self.device)

        q_values = self.q_net(states).gather(1, actions)
        if self.dqn_type == 'DoubleDQN':
            max_action = self.q_net(next_states).max(1)[1].view(-1, 1)
            max_next_q_values = self.target_q_net(next_states).gather(
                1, max_action)
        else:
            max_next_q_values = self.target_q_net(next_states).max(1)[0].view(
                -1, 1)
        q_targets = rewards + self.gamma * max_next_q_values * (1 - dones)
        dqn_loss = torch.mean(F.mse_loss(q_values, q_targets))
        self.optimizer.zero_grad()
        dqn_loss.backward()
        self.optimizer.step()

        if self.count % self.target_update == 0:
            self.target_q_net.load_state_dict(self.q_net.state_dict())
        self.count += 1

random.seed(0)
np.random.seed(0)
env.seed(0)
torch.manual_seed(0)
replay_buffer = rl_utils.ReplayBuffer(buffer_size)
agent = DQN(state_dim, hidden_dim, action_dim, lr, gamma, epsilon,
            target_update, device, 'DuelingDQN')
return_list, max_q_value_list = train_DQN(agent, env, num_episodes,
                                          replay_buffer, minimal_size,
                                          batch_size)

episodes_list = list(range(len(return_list)))
mv_return = rl_utils.moving_average(return_list, 5)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Dueling DQN on {}'.format(env_name))
plt.show()

frames_list = list(range(len(max_q_value_list)))
plt.plot(frames_list, max_q_value_list)
plt.axhline(0, c='orange', ls='--')
plt.axhline(10, c='red', ls='--')
plt.xlabel('Frames')
plt.ylabel('Q value')
plt.title('Dueling DQN on {}'.format(env_name))
plt.show()
```

<!-- course-full-migration:hrl-code:lesson8:end -->

<!-- course-full-migration:rl-book:ch9 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 9 On-policy Prediction with Approximation

Approximation
In this chapter, we begin our study of function approximation in reinforcement learning
by considering its use in estimating the state-value function from on-policy data, that is,
in approximating vπ from experience generated using a known policy π.Thenoveltyin
this chapter is that the approximate value function is represented not as a table but as a
parameterized functional form with weight vector w 2Rd.Wewillwrite^v(s,w) πvπ (s)
for the approximate value of state s given weight vector w. For example, ^v might be
a linear function in features of the state, with w the vector of feature weights. More
generally, ^v might be the function computed by a multi-layer artificial neural network,
with w the vector of connection weights in all the layers. By adjusting the weights, any
of a wide range of different functions can be implemented by the network. Or ^v might be
the function computed by a decision tree, where w is all the numbers defining the split
points and leaf values of the tree. Typically, the number of weights (the dimensionality of
w) is much less than the number of states (d τ|S|), and changing one weight changes the
estimated value of many states. Consequently, when a single state is updated, the change
generalizes from that state to affect the values of many other states. Such generalization
makes the learning potentially more powerful but also potentially more diγcult to manage
and understand.
Perhaps surprisingly, extending reinforcement learning to function approximation also
makes it applicable to partially observable problems, in which the full state is not available
to the agent. If the parameterized function form for ^v does not allow the estimated
value to depend on certain aspects of the state, then it is just as if those aspects are
unobservable. In fact, all the theoretical results for methods using function approximation
presented in this part of the book apply equally well to cases of partial observability.
What function approximation can’t do, however, is augment the state representation
with memories of past observations. Some such possible further extensions are discussed
briefly in Section 17.3.
#### 9.1 Value-function Approximation

All of the prediction methods covered in this book have been described as updates to an
estimated value function that shift its value at particular states toward a “backed-up value,”
or update target, for that state. Let us refer to an individual update by the notation s 7!u,
where s is the state updated and u is the update target that s’s estimated value is shifted
toward. For example, the Monte Carlo update for value prediction is St 7!Gt, the TD(0)
update is St 7!Rt+1 + γ^v(St+1,wt), and the n-step TD update is St 7!Gt:t+n.IntheDP
(dynamic programming) policy-evaluation update, s 7!Eπ[Rt+1 + γ^v(St+1,wt) | St = s],
an arbitrary state s is updated, whereas in the other cases the state encountered in actual
experience, St, is updated.
It is natural to interpret each update as specifying an example of the desired input–
output behavior of the value function. In a sense, the update s 7!u means that the
estimated value for state s should be more like the update target u. Up to now, the
actual update has been trivial: the table entry for s’s estimated value has simply been
shifted a fraction of the way toward u, and the estimated values of all other states
were left unchanged. Now we permit arbitrarily complex and sophisticated methods to
implement the update, and updating at s generalizes so that the estimated values of
many other states are changed as well. Machine learning methods that learn to mimic
input–output examples in this way are called supervised learning methods, and when the
outputs are numbers, like u, the process is often called function approximation. Function
approximation methods expect to receive examples of the desired input–output behavior
of the function they are trying to approximate. We use these methods for value prediction
simply by passing to them the s 7!u of each update as a training example. We then
interpret the approximate function they produce as an estimated value function.
Viewing each update as a conventional training example in this way enables us to use
any of a wide range of existing function approximation methods for value prediction. In
principle, we can use any method for supervised learning from examples, including artificial
neural networks, decision trees, and various kinds of multivariate regression. However,
not all function approximation methods are equally well suited for use in reinforcement
learning. The most sophisticated artificial neural network and statistical methods all
assume a static training set over which multiple passes are made. In reinforcement
learning, however, it is important that learning be able to occur online, while the agent
interacts with its environment or with a model of its environment. To do this requires
methods that are able to learn eγciently from incrementally acquired data. In addition,
reinforcement learning generally requires function approximation methods able to handle
nonstationary target functions (target functions that change over time). For example,
in control methods based on GPI (generalized policy iteration) we often seek to learn
qπ while π changes. Even if the policy remains the same, the target values of training
examples are nonstationary if they are generated by bootstrapping methods (DP and TD
learning). Methods that cannot easily handle such nonstationarity are less suitable for
reinforcement learning.
#### 9.2 The Prediction Objective (VE)

Up to now we have not specified an explicit objective for prediction. In the tabular case
a continuous measure of prediction quality was not necessary because the learned value
function could come to equal the true value function exactly. Moreover, the learned
values at each state were decoupled—an update at one state affected no other. But with
genuine approximation, an update at one state affects many others, and it is not possible
to get the values of all states exactly correct. By assumption we have far more states
than weights, so making one state’s estimate more accurate invariably means making
others’ less accurate. We are obligated then to say which states we care most about. We
must specify a state distribution μ(s) γ0, P s μ(s) = 1, representing how much we care
about the error in each state s. By the error in a state s we mean the square of the
difference between the approximate value ^v(s,w) and the true value vπ (s). Weighting
this over the state space by μ, we obtain a natural objective function, the mean square
value error, denoted VE:
VE(w) .= X
s2S
μ(s)
h
vπ (s) γ^v(s,w)
i2
. (9.1)
The square root of this measure, the root VE, gives a rough measure of how much the
approximate values differ from the true values and is often used in plots. Often μ(s)is
chosen to be the fraction of time spent in s. Under on-policy training this is called the
on-policy distribution; we focus entirely on this case in this chapter. In continuing tasks,
the on-policy distribution is the stationary distribution under π.
The on-policy distribution in episodic tasks
In an episodic task, the on-policy distribution is a little different in that it depends
on how the initial states of episodes are chosen. Let h(s) denote the probability
that an episode begins in each state s, and let )(s) denote the number of time
steps spent, on average, in state s in a single episode. Time is spent in a state s
if episodes start in s, or if transitions are made into s from a preceding state  ̄s in
which time is spent:
)(s)=h(s)+
X
 ̄s
)( ̄s)
X
a
π(a| ̄s)p(s|  ̄s, a), for all s 2S. (9.2)
This system of equations can be solved for the expected number of visits )(s). The
on-policy distribution is then the fraction of time spent in each state normalized to
sum to one:
μ(s)= )(s)P
s0 )(s0) , for all s 2S. (9.3)
This is the natural choice without discounting. If there is discounting (γ<1) it
should be treated as a form of termination, which can be done simply by including
a factor of γ in the second term of (9.2).
The two cases, continuing and episodic, behave similarly, but with approximation they
must be treated separately in formal analyses, as we will see repeatedly in this part of
the book. This completes the specification of the learning objective.
It is not completely clear that the VE is the right performance objective for rein-
forcement learning. Remember that our ultimate purpose—the reason we are learning
a value function—is to find a better policy. The best value function for this purpose is
not necessarily the best for minimizing VE. Nevertheless, it is not yet clear what a more
useful alternative goal for value prediction might be. For now, we will focus on VE.
An ideal goal in terms of VE would be to find a global optimum, a weight vector w∗
for which VE(w∗) [VE(w) for all possible w. Reaching this goal is sometimes possible
for simple function approximators such as linear ones, but is rarely possible for complex
function approximators such as artificial neural networks and decision trees. Short of
this, complex function approximators may seek to converge instead to a local optimum,
a weight vector w∗ for which VE(w∗) [VE(w) for all w in some neighborhood of w∗.
Although this guarantee is only slightly reassuring, it is typically the best that can be
said for nonlinear function approximators, and often it is enough. Still, for many cases of
interest in reinforcement learning there is no guarantee of convergence to an optimum, or
even to within a bounded distance of an optimum. Some methods may in fact diverge,
with their VE approaching infinity in the limit.
In the last two sections we outlined a framework for combining a wide range of
reinforcement learning methods for value prediction with a wide range of function
approximation methods, using the updates of the former to generate training examples
for the latter. We also described a VE performance measure which these methods may
aspire to minimize. The range of possible function approximation methods is far too
large to cover all, and anyway too little is known about most of them to make a reliable
evaluation or recommendation. Of necessity, we consider only a few possibilities. In
the rest of this chapter we focus on function approximation methods based on gradient
principles, and on linear gradient-descent methods in particular. We focus on these
methods in part because we consider them to be particularly promising and because they
reveal key theoretical issues, but also because they are simple and our space is limited.
#### 9.3 Stochastic-gradient and Semi-gradient Methods

We now develop in detail one class of learning methods for function approximation in
value prediction, those based on stochastic gradient descent (SGD). SGD methods are
among the most widely used of all function approximation methods and are particularly
well suited to online reinforcement learning.
In gradient-descent methods, the weight vector is a column vector with a fixed number
of real valued components, w .= (w1,w2,...,wd)>,1 and the approximate value function
^v(s,w) is a differentiable function of w for all s 2S. We will be updating w at each of
a series of discrete time steps, t =0, 1, 2, 3,..., so we will need a notation wt for the
1The > denotes transpose, needed here to turn the horizontal row vector in the text into a vertical
column vector; in this book vectors are generally taken to be column vectors unless explicitly written out
horizontally or transposed.
weight vector at each step. For now, let us assume that, on each step, we observe a new
example St 7!vπ (St) consisting of a (possibly randomly selected) state St and its true
value under the policy. These states might be successive states from an interaction with
the environment, but for now we do not assume so. Even though we are given the exact,
correct values, vπ (St) for each St, there is still a diγcult problem because our function
approximator has limited resources and thus limited resolution. In particular, there is
generally no w that gets all the states, or even all the examples, exactly correct. In
addition, we must generalize to all the other states that have not appeared in examples.
We assume that states appear in examples with the same distribution, μ,overwhich
we are trying to minimize the VE as given by (9.1). A good strategy in this case is
to try to minimize error on the observed examples. Stochastic gradient-descent (SGD)
methods do this by adjusting the weight vector after each example by a small amount in
the direction that would most reduce the error on that example:
wt+1
.= wt γ1 2 ffr h vπ (St) γ^v(St,wt) i2 (9.4)
= wt + ff
h
vπ (St) γ^v(St,wt)
i
r^v(St,wt), (9.5)
where ff is a positive step-size parameter, and rf (w), for any scalar expression f (w)
that is a function of a vector (here w), denotes the column vector of partial derivatives
of the expression with respect to the components of the vector:
rf (w) .=
θ@f(w)
@w1
, @f(w) @w2 ,..., @f(w) @wd
◆>
. (9.6)
This derivative vector is the gradient of f with respect to w. SGD methods are “gradient
descent” methods because the overall step in wt is proportional to the negative gradient
of the example’s squared error (9.4). This is the direction in which the error falls most
rapidly. Gradient descent methods are called “stochastic” when the update is done, as
here, on only a single example, which might have been selected stochastically. Over many
examples, making small steps, the overall effect is to minimize an average performance
measure such as the VE.
It may not be immediately apparent why SGD takes only a small step in the direction
of the gradient. Could we not move all the way in this direction and completely eliminate
the error on the example? In many cases this could be done, but usually it is not desirable.
Remember that we do not seek or expect to find a value function that has zero error for
all states, but only an approximation that balances the errors in different states. If we
completely corrected each example in one step, then we would not find such a balance.
In fact, the convergence results for SGD methods assume that ff decreases over time. If
it decreases in such a way as to satisfy the standard stochastic approximation conditions
(2.7), then the SGD method (9.5) is guaranteed to converge to a local optimum.
We turn now to the case in which the target output, here denoted Ut 2R, of the tth
training example, St 7!Ut, is not the true value, vπ (St), but some, possibly random,
approximation to it. For example, Ut might be a noise-corrupted version of vπ (St), or it
might be one of the bootstrapping targets using ^v mentioned in the previous section. In
these cases we cannot perform the exact update (9.5) because vπ (St)isunknown,but
we can approximate it by substituting Ut in place of vπ (St). This yields the following
general SGD method for state-value prediction:
wt+1
.= wt + ff h Ut γ^v(St,wt) i r^v(St,wt). (9.7)
If Ut is an unbiased estimate, that is, if E[Ut|St = s] = vπ (s), for each t,thenwt is
guaranteed to converge to a local optimum under the usual stochastic approximation
conditions (2.7) for decreasing ff.
For example, suppose the states in the examples are the states generated by interaction
(or simulated interaction) with the environment using policy π. Because the true value of
a state is the expected value of the return following it, the Monte Carlo target Ut
.= Gt is
by definition an unbiased estimate of vπ (St). With this choice, the general SGD method
(9.7) converges to a locally optimal approximation to vπ (St). Thus, the gradient-descent
version of Monte Carlo state-value prediction is guaranteed to find a locally optimal
solution. Pseudocode for a complete algorithm is shown in the box below.
Gradient Monte Carlo Algorithm for Estimating ^v πvπ
Input: the policy π to be evaluated
Input: a differentiable function ^v : S ×Rd !R
Algorithm parameter: step size ff>0
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
Loop forever (for each episode):
Generate an episode S0,A0,R1,S1,A1,...,RT ,ST using π
Loop for each step of episode, t =0, 1,...,T γ1:
w  w + ff
×
Gt γ^v(St,w)
∗
r^v(St,w)
One does not obtain the same guarantees if a bootstrapping estimate of vπ (St)isused
as the target Ut in (9.7). Bootstrapping targets such as n-step returns Gt:t+n or the DP
target P a,s0 ,r π(a|St)p(s0,r|St,a)[r + γ^v(s0,wt)] all depend on the current value of the
weight vector wt, which implies that they will be biased and that they will not produce a
true gradient-descent method. One way to look at this is that the key step from (9.4)
to (9.5) relies on the target being independent of wt. This step would not be valid if
a bootstrapping estimate were used in place of vπ (St). Bootstrapping methods are not
in fact instances of true gradient descent (Barnard, 1993). They take into account the
effect of changing the weight vector wt on the estimate, but ignore its effect on the target.
They include only a part of the gradient and, accordingly, we call them semi-gradient
methods.
Although semi-gradient (bootstrapping) methods do not converge as robustly as
gradient methods, they do converge reliably in important cases such as the linear case
discussed in the next section. Moreover, they offer important advantages that make them
often clearly preferred. One reason for this is that they typically enable significantly faster
learning, as we have seen in Chapters 6 and 7. Another is that they enable learning to
be continual and online, without waiting for the end of an episode. This enables them to
be used on continuing problems and provides computational advantages. A prototypical
semi-gradient method is semi-gradient TD(0), which uses Ut
.= Rt+1 + γ^v(St+1,w) as its
target. Complete pseudocode for this method is given in the box below.
Semi-gradient TD(0) for estimating ^v πvπ
Input: the policy π to be evaluated
Input: a differentiable function ^v : S+ ×Rd !R such that ^v(terminal,·)=0
Algorithm parameter: step size ff>0
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
Loop for each episode:
Initialize S
Loop for each step of episode:
Choose A ∼π(·|S)
Take action A, observe R, S0
w  w + ff
×
R + γ^v(S0,w) γ^v(S,w) ∗ r^v(S,w)
S  S0
until S is terminal
State aggregation is a simple form of generalizing function approximation in which
states are grouped together, with one estimated value (one component of the weight
vector w) for each group. The value of a state is estimated as its group’s component,
and when the state is updated, that component alone is updated. State aggregation
is a special case of SGD (9.7) in which the gradient, r^v(St,wt), is 1 for St’s group’s
component and 0 for the other components.
Example 9.1: State Aggregation on the 1000-state Random Walk Consider a
1000-state version of the random walk task (Examples 6.2 and 7.1 on pages 125 and
144). The states are numbered from 1 to 1000, left to right, and all episodes begin near
the center, in state 500. State transitions are from the current state to one of the 100
neighboring states to its left, or to one of the 100 neighboring states to its right, all with
equal probability. Of course, if the current state is near an edge, then there may be fewer
than 100 neighbors on that side of it. In this case, all the probability that would have
gone into those missing neighbors goes into the probability of terminating on that side
(thus, state 1 has a 0.5 chance of terminating on the left, and state 950 has a 0.25 chance
of terminating on the right). As usual, termination on the left produces a reward of
γ1, and termination on the right produces a reward of +1. All other transitions have a
reward of zero. We use this task as a running example throughout this section.
Figure 9.1 shows the true value function vπ for this task. It is nearly a straight line,
curving very slightly toward the horizontal for the last 100 states at each end. Also shown
is the final approximate value function learned by the gradient Monte-Carlo algorithm
with state aggregation after 100,000 episodes with a step size of ff =2×10γ5. For the
state aggregation, the 1000 states were partitioned into 10 groups of 100 states each (i.e.,
states 1–100 were one group, states 101–200 were another, and so on). The staircase effect
0
State
Value
scale
    True 
valuevπ
    Approximate 
MC value^v
    State distribution         0.0017
0.0137
Distribution
scale
10001
0
-1
1
μ
Figure 9.1: Function approximation by state aggregation on the 1000-state random walk task,
using the gradient Monte Carlo algorithm (page 202).
shown in the figure is typical of state aggregation; within each group, the approximate
value is constant, and it changes abruptly from one group to the next. These approximate
values are close to the global minimum of the VE (9.1).
Some of the details of the approximate values are best appreciated by reference to
the state distribution μ for this task, shown in the lower portion of the figure with a
right-side scale. State 500, in the center, is the first state of every episode, but is rarely
visited again. On average, about 1.37% of the time steps are spent in the start state.
The states reachable in one step from the start state are the second most visited, with
about 0.17% of the time steps being spent in each of them. From there μ falls off almost
linearly, reaching about 0.0147% at the extreme states 1 and 1000. The most visible
effect of the distribution is on the leftmost groups, whose values are clearly shifted higher
than the unweighted average of the true values of states within the group, and on the
rightmost groups, whose values are clearly shifted lower. This is due to the states in
these areas having the greatest asymmetry in their weightings by μ. For example, in the
leftmost group, state 100 is weighted more than 3 times more strongly than state 1. Thus
the estimate for the group is biased toward the true value of state 100, which is higher
than the true value of state 1.
#### 9.4 Linear Methods

One of the most important special cases of function approximation is that in which the
approximate function, ^v(·,w), is a linear function of the weight vector, w. Corresponding
to every state s, there is a real-valued vector x(s) .= (x1(s),x2(s),...,xd(s))>,withthe
same number of components as w. Linear methods approximate the state-value function
by the inner product between w and x(s):
^v(s,w) .= w>x(s) .=
dX
i=1
wixi(s). (9.8)
In this case the approximate value function is said to be linear in the weights, or simply
linear.
The vector x(s) is called a feature vector representing state s. Each component xi(s)
of x(s) is the value of a function xi : S !R. We think of a feature as the entirety of one
of these functions, and we call its value for a state s a feature of s. For linear methods,
features are basis functions because they form a linear basis for the set of approximate
functions. Constructing d-dimensional feature vectors to represent states is the same as
selecting a set of d basis functions. Features may be defined in many different ways; we
cover a few possibilities in the next sections.
It is natural to use SGD updates with linear function approximation. The gradient of
the approximate value function with respect to w in this case is
r^v(s,w)=x(s).
Thus, in the linear case the general SGD update (9.7) reduces to a particularly simple
form:
wt+1
.= wt + ff h Ut γ^v(St,wt) i x(St).
Because it is so simple, the linear SGD case is one of the most favorable for mathematical
analysis. Almost all useful convergence results for learning systems of all kinds are for
linear (or simpler) function approximation methods.
In particular, in the linear case there is only one optimum (or, in degenerate cases,
one set of equally good optima), and thus any method that is guaranteed to converge to
or near a local optimum is automatically guaranteed to converge to or near the global
optimum. For example, the gradient Monte Carlo algorithm presented in the previous
section converges to the global optimum of the VE under linear function approximation
if ff is reduced over time according to the usual conditions.
The semi-gradient TD(0) algorithm presented in the previous section also converges
under linear function approximation, but this does not follow from general results on
SGD; a separate theorem is necessary. The weight vector converged to is also not the
global optimum, but rather a point near the local optimum. It is useful to consider this
important case in more detail, specifically for the continuing case. The update at each
time t is
wt+1
.= wt + ff ( Rt+1 + γw> t xt+1 γw> t xt ) xt (9.9)
= wt + ff
(
Rt+1xt γxt
γ
xt γγxt+1
γ>
wt
)
,
where here we have used the notational shorthand xt = x(St). Once the system has
reached steady state, for any given wt, the expected next weight vector can be written
E[wt+1|wt]=wt + ff(b γAwt), (9.10)
where
b .= E[Rt+1xt] 2Rd and A .= E h xt γ xt γγxt+1 γ>i 2Rd×d (9.11)
From (9.10) it is clear that, if the system converges, it must converge to the weight vector
wTD at which
b γAwTD = 0
) b = AwTD
) wTD
.= Aγ1b. (9.12)
This quantity is called the TD fixed point. In fact linear semi-gradient TD(0) converges
to this point. Some of the theory proving its convergence, and the existence of the inverse
above, is given in the box.
Proof of Convergence of Linear TD(0)
What properties assure convergence of the linear TD(0) algorithm (9.9)? Some
insight can be gained by rewriting (9.10) as
E[wt+1|wt]=(I γffA)wt + ffb. (9.13)
Note that the matrix A multiplies the weight vector wt and not b; only A is
important to convergence. To develop intuition, consider the special case in which
A is a diagonal matrix. If any of the diagonal elements are negative, then the
corresponding diagonal element of I γffA will be greater than one, and the
corresponding component of wt will be amplified, which will lead to divergence if
continued. On the other hand, if the diagonal elements of A are all positive, then
ff can be chosen smaller than one over the largest of them, such that I γffA is
diagonal with all diagonal elements between 0 and 1. In this case the first term
of the update tends to shrink wt, and stability is assured. In general, wt will be
reduced toward zero whenever A is positive definite, meaning y>Ay>0 for any
real vector y 6= 0. Positive definiteness also ensures that the inverse Aγ1 exists.
For linear TD(0), in the continuing case with γ<1, the A matrix (9.11) can be
written
A =
X
s
μ(s)
X
a
π(a|s)
X
r,s0
p(r, s0 |s, a)x(s) γ x(s) γγx(s0) γ>
=
X
s
μ(s)
X
s0
p(s0 |s)x(s) γ x(s) γγx(s0) γ>
=
X
s
μ(s)x(s)
θ
x(s) γγ
X
s0
p(s0 |s)x(s0)
◆>
= X>D(I γγP)X,
where μ(s) is the stationary distribution under π, p(s0 |s) is the probability of
transition from s to s0 under policy π, P is the |S|×|S| matrix of these probabilities,
D is the |S|×|S| diagonal matrix with the μ(s) on its diagonal, and X is the |S|×d
matrix with x(s) as its rows. From here it is clear that the inner matrix D(I γγP)
is key to determining the positive definiteness of A.
For a key matrix of this form, positive definiteness is assured if all of its columns
sum to a nonnegative number. This was shown by Sutton (1988, p. 27) based
on two previously established theorems. One theorem says that any matrix M
is positive definite if and only if the symmetric matrix S = M + M> is positive
definite (Sutton 1988, appendix). The second theorem says that any symmetric
real matrix S is positive definite if all of its diagonal entries are positive and greater
than the sum of the absolute values of the corresponding off-diagonal entries (Varga
1962, p. 23). For our key matrix, D(I γγP), the diagonal entries are positive
and the off-diagonal entries are negative, so all we have to show is that each row
sum plus the corresponding column sum is positive. The row sums are all positive
because P is a stochastic matrix and γ<1. Thus it only remains to show that
the column sums are nonnegative. Note that the row vector of the column sums
of any matrix M can be written as 1>M,where1 is the column vector with all
components equal to 1. Let μ denote the |S|-vector of the μ(s), where μ = P>μ by
virtue of μ being the stationary distribution. The column sums of our key matrix,
then, are:
1>D(I γγP)=μ>(I γγP)
= μ> γγμ>P
= μ> γγμ> (because μ is the stationary distribution)
=(1γγ)μ>,
all components of which are positive. Thus, the key matrix and its A matrix
are positive definite, and on-policy TD(0) is stable. (Additional conditions and a
schedule for reducing ff over time are needed to prove convergence with probability
one.)
At the TD fixed point, it has also been proven (in the continuing case) that the VE is
within a bounded expansion of the lowest possible error:
VE(wTD) [ 1 1 γγ min w VE(w). (9.14)
That is, the asymptotic error of the TD method is no more than 1 1γγ times the smallest
possible error, that attained in the limit by the Monte Carlo method. Because γ is often
near one, this expansion factor can be quite large, so there is substantial potential loss in
asymptotic performance with the TD method. On the other hand, recall that the TD
methods are often of vastly reduced variance compared to Monte Carlo methods, and
thus faster, as we saw in Chapters 6 and 7. Which method will be best depends on the
nature of the approximation and problem, and on how long learning continues.
A bound analogous to (9.14) applies to other on-policy bootstrapping methods as well.
For example, linear semi-gradient DP (Eq. 9.7 with Ut
.= P a π(a|St) P s0 ,r p(s0,r|St,a)[r+
γ^v(s0,wt)]) with updates according to the on-policy distribution will also converge to
the TD fixed point. One-step semi-gradient action-value methods, such as semi-gradient
Sarsa(0) covered in the next chapter converge to an analogous fixed point and an analogous
bound. For episodic tasks, there is a slightly different but related bound (see Bertsekas
and Tsitsiklis, 1996). There are also a few technical conditions on the rewards, features,
and decrease in the step-size parameter, which we have omitted here. The full details
can be found in the original paper (Tsitsiklis and Van Roy, 1997).
Critical to these convergence results is that states are updated according to the on-
policy distribution. For other update distributions, bootstrapping methods using function
approximation may actually diverge to infinity. Examples of this and a discussion of
possible solution methods are given in Chapter 11.
Example 9.2: Bootstrapping on the 1000-state Random Walk State aggregation
is a special case of linear function approximation, so let’s return to the 1000-state random
walk to illustrate some of the observations made in this chapter. The left panel of
Figure 9.2 shows the final value function learned by the semi-gradient TD(0) algorithm
(page 203) using the same state aggregation as in Example 9.1. We see that the near-
asymptotic TD approximation is indeed farther from the true values than the Monte
Carlo approximation shown in Figure 9.1.
Nevertheless, TD methods retain large potential advantages in learning rate, and
generalize Monte Carlo methods, as we investigated fully with n-step TD methods in
Chapter 7. The right panel of Figure 9.2 shows results with an n-step semi-gradient
TD method using state aggregation on the 1000-state random walk that are strikingly
similar to those we obtained earlier with tabular methods and the 19-state random
walk (Figure 7.2). To obtain such quantitatively similar results we switched the state
aggregation to 20 groups of 50 states each. The 20 groups were then quantitatively close
0.55
0.5
0.45
0.35
0.3
0.25
0.4
0.40.20 0.80.6 1
ff
Average
RMS error
over 1000 states
and first 10 
episodes
n=1
n=2
n=4n=8
n=16
n=32
n=64
128512
256
State
    True 
valuevπ
    Approximate 
TD value
1
0
-1
1
1000
^v
Figure 9.2: Bootstrapping with state aggregation on the 1000-state random walk task. Left :
Asymptotic values of semi-gradient TD are worse than the asymptotic Monte Carlo values in
Figure 9.1. Right : Performance of n-step methods with state-aggregation are strikingly similar
to those with tabular representations (cf. Figure 7.2). These data are averages over 100 runs.
to the 19 states of the tabular problem. In particular, recall that state transitions were
up to 100 states to the left or right. A typical transition would then be of 50 states to
the right or left, which is quantitatively analogous to the single-state state transitions of
the 19-state tabular system. To complete the match, we use here the same performance
measure—an unweighted average of the RMS error over all states and over the first
10 episodes—rather than a VE objective as is otherwise more appropriate when using
function approximation.
The semi-gradient n-step TD algorithm used in the example above is the natural
extension of the tabular n-step TD algorithm presented in Chapter 7 to semi-gradient
function approximation. Pseudocode is given in the box below.
n-step semi-gradient TD for estimating ^v πvπ
Input: the policy π to be evaluated
Input: a differentiable function ^v : S+ ×Rd !R such that ^v(terminal,·)=0
Algorithm parameters: step size ff>0, a positive integer n
Initialize value-function weights w arbitrarily (e.g., w = 0)
All store and access operations (St and Rt) can take their index mod n +1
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
| If τ + n<T,then: G  G + γn ^v(Sτ +n,w)(Gτ :τ +n)
| w  w + ff [G γ^v(Sτ ,w)] r^v(Sτ ,w)
Until τ = T γ1
The key equation of this algorithm, analogous to (7.2), is
wt+n
.= wt+nγ1 + ff [Gt:t+n γ^v(St,wt+nγ1)] r^v(St,wt+nγ1), 0 [t<T, (9.15)
where the n-step return is generalized from (7.1) to
Gt:t+n
.= Rt+1 + γRt+2 + ···+ γnγ1Rt+n + γn ^v(St+n,wt+nγ1), 0 [t [T γn. (9.16)
Exercise 9.1 Show that tabular methods such as presented in Part I of this book are a
special case of linear function approximation. What would the feature vectors be? ∗
#### 9.5 Feature Construction for Linear Methods

Linear methods are interesting because of their convergence guarantees, but also because
in practice they can be very eγcient in terms of both data and computation. Whether or
not this is so depends critically on how the states are represented in terms of features,
which we investigate in this large section. Choosing features appropriate to the task is
an important way of adding prior domain knowledge to reinforcement learning systems.
Intuitively, the features should correspond to the aspects of the state space along which
generalization may be appropriate. If we are valuing geometric objects, for example,
we might want to have features for each possible shape, color, size, or function. If we
are valuing states of a mobile robot, then we might want to have features for locations,
degrees of remaining battery power, recent sonar readings, and so on.
A limitation of the linear form is that it cannot take into account any interactions
between features, such as the presence of feature i being good only in the absence of
feature j. For example, in the pole-balancing task (Example 3.4), high angular velocity
can be either good or bad depending on the angle. If the angle is high, then high angular
velocity means an imminent danger of falling—a bad state—whereas if the angle is low,
then high angular velocity means the pole is righting itself—a good state. A linear value
function could not represent this if its features coded separately for the angle and the
angular velocity. It needs instead, or in addition, features for combinations of these two
underlying state dimensions. In the following subsections we consider a variety of general
ways of doing this.
##### 9.5.1 Polynomials

The states of many problems are initially expressed as numbers, such as positions and
velocities in the pole-balancing task (Example 3.4), the number of cars in each lot in the
Jack’s car rental problem (Example 4.2), or the gambler’s capital in the gambler problem
(Example 4.3). In these types of problems, function approximation for reinforcement
learning has much in common with the familiar tasks of interpolation and regression.
Various families of features commonly used for interpolation and regression can also be
used in reinforcement learning. Polynomials make up one of the simplest families of
features used for interpolation and regression. While the basic polynomial features we
discuss here do not work as well as other types of features in reinforcement learning, they
serve as a good introduction because they are simple and familiar.
As an example, suppose a reinforcement learning problem has states with two numerical
dimensions. For a single representative state s,letitstwonumbersbes1 2R and s2 2R.
You might choose to represent s simply by its two state dimensions, so that x(s)=
(s1,s2)>, but then you would not be able to take into account any interactions between
these dimensions. In addition, if both s1 and s2 were zero, then the approximate value
would have to also be zero. Both limitations can be overcome by instead representing s by
the four-dimensional feature vector x(s)=(1,s1,s2,s1s2)>. The initial 1 feature allows
the representation of aγne functions in the original state numbers, and the final product
feature, s1s2, enables interactions to be taken into account. Or you might choose to use
higher-dimensional feature vectors like x(s)=(1,s1,s2,s1s2,s2 1,s2 2,s1s2 2,s2 1s2,s2 1s2 2)> to
take more complex interactions into account. Such feature vectors enable approximations
as arbitrary quadratic functions of the state numbers—even though the approximation is
still linear in the weights that have to be learned. Generalizing this example from two
to k numbers, we can represent highly-complex interactions among a problem’s state
dimensions:
Suppose each state s corresponds to k numbers, s1, s2,...,sk, with each si 2R.
For this k-dimensional state space, each order-n polynomial-basis feature xi can be
written as
xi(s)=Πk j=1sci,j j , (9.17)
where each ci,j is an integer in the set {0, 1,...,n} for an integer n γ0. These
features make up the order-n polynomial basis for dimension k, which contains
(n + 1)k different features.
Higher-order polynomial bases allow for more accurate approximations of more compli-
cated functions. But because the number of features in an order-n polynomial basis grows
exponentially with the dimension k of the natural state space (if n>0), it is generally
necessary to select a subset of them for function approximation. This can be done using
prior beliefs about the nature of the function to be approximated, and some automated
selection methods developed for polynomial regression can be adapted to deal with the
incremental and nonstationary nature of reinforcement learning.
Exercise 9.2 Why does (9.17) define (n + 1)k distinct features for dimension k? ∗
Exercise 9.3 What n and ci,j produce the feature vectors x(s)=(1,s1,s2,s1s2,s2 1,s2 2,
s1s2 2,s2 1s2,s2 1s2 2)>? ∗
##### 9.5.2 Fourier Basis

Another linear function approximation method is based on the time-honored Fourier
series, which expresses periodic functions as weighted sums of sine and cosine basis
functions (features) of different frequencies. (A function f is periodic if f (x)=f (x + τ )
for all x and some period τ .) The Fourier series and the more general Fourier transform
are widely used in applied sciences in part because if a function to be approximated is
known, then the basis function weights are given by simple formulae and, further, with
enough basis functions essentially any function can be approximated as accurately as
desired. In reinforcement learning, where the functions to be approximated are unknown,
Fourier basis functions are of interest because they are easy to use and can perform well
in a range of reinforcement learning problems.
First consider the one-dimensional case. The usual Fourier series representation of a
function of one dimension having period τ represents the function as a linear combination
of sine and cosine functions that are each periodic with periods that evenly divide τ (in
other words, whose frequencies are integer multiples of a fundamental frequency 1/τ ).
But if you are interested in approximating an aperiodic function defined over a bounded
interval, then you can use these Fourier basis features with τ set to the length of the
interval. The function of interest is then just one period of the periodic linear combination
of the sine and cosine features.
Furthermore, if you set τ to twice the length of the interval of interest and restrict
attention to the approximation over the half interval [0,τ/2], then you can use just the
cosine features. This is possible because you can represent any even function, that is,
any function that is symmetric about the origin, with just the cosine basis. So any
function over the half-period [0,τ/2] can be approximated as closely as desired with
enough cosine features. (Saying “any function” is not exactly correct because the function
has to be mathematically well-behaved, but we skip this technicality here.) Alternatively,
it is possible to use just sine features, linear combinations of which are always odd
functions, that is functions that are anti-symmetric about the origin. But it is generally
better to keep just the cosine features because “half-even” functions tend to be easier to
approximate than “half-odd” functions because the latter are often discontinuous at the
origin. Of course, this does not rule out using both sine and cosine features to approximate
over the interval [0,τ/2], which might be advantageous in some circumstances.
Following this logic and letting τ = 2 so that the features are defined over the half-τ
interval [0, 1], the one-dimensional order-n Fourier cosine basis consists of the n +1
features
xi(s) = cos(iπs),s2[0, 1],
for i =0,...,n. Figure 9.3 shows one-dimensional Fourier cosine features xi, for i =
1, 2, 3, 4; x0 is a constant function.
0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1
−1
−0.8
−0.6
−0.4
−0.2
0
0.2
0.4
0.6
0.8
1
Univariate Fourier Basis Function k=1
1
-1 10 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 −1
−0.8
−0.6
−0.4
−0.2
0
0.2
0.4
0.6
0.8
1
Univariate Fourier Basis Function k=2
1
-1 10 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 −1
−0.8
−0.6
−0.4
−0.2
0
0.2
0.4
0.6
0.8
1
Univariate Fourier Basis Function k=3
1
-1 10 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1 −1
−0.8
−0.6
−0.4
−0.2
0
0.2
0.4
0.6
0.8
1
Univariate Fourier Basis Function k=4
1
-1 10
Figure 9.3: One-dimensional Fourier cosine-basis features xi, i =1, 2, 3, 4, for approximating
functions over the interval [0, 1]. After Konidaris et al. (2011).
This same reasoning applies to the Fourier cosine series approximation in the multi-
dimensional case as described in the box below.
Suppose each state s corresponds to a vector of k numbers, s =(s1,s2,...,sk)>,
with each si 2[0, 1]. The ith feature in the order-n Fourier cosine basis can then
be written
xi(s) = cos
γ
π s>ciγ , (9.18)
where ci =(ci 1,...,ci k)>,withci j 2{0,...,n} for j =1,...,kand i =1,...,(n+1)k.
This defines a feature for each of the (n + 1)k possible integer vectors ci.Theinner
product s>ci has the effect of assigning an integer in {0,...,n} to each dimension
of s. As in the one-dimensional case, this integer determines the feature’s frequency
along that dimension. The features can of course be shifted and scaled to suit the
bounded state space of a particular application.
As an example, consider the k = 2 case in which s =(s1,s2)>, where each ci =(ci 1,ci 2)>.
Figure 9.4 shows a selection of six Fourier cosine features, each labeled by the vector ci
that defines it (s1 is the horizontal axis and ci is shown as a row vector with the index i
omitted). Any zero in c means the feature is constant along that state dimension. So if
c =(0, 0)>, the feature is constant over both dimensions; if c =(c1, 0)> the feature is
constant over the second dimension and varies over the first with frequency depending
on c1; and similarly, for c =(0,c2)>.Whenc =(c1,c2)> with neither cj = 0, the
feature varies along both dimensions and represents an interaction between the two state
variables. The values of c1 and c2 determine the frequency along each dimension, and
their ratio gives the direction of the interaction.
c = (0, 1)
1
1
0
0
1
1
0
0
c=(0,1)>
c = (1, 0)
1
1
0
0
1
1
0
0
c=(1,0)>
c = (1, 1)
1
1
0
0
1
1
0
0
c=(1,1)>
c = (1, 5)
1
1
0
0
1
1
0
0
c=(0,5)>
c = (2, 5)
1
1
0
0
1
1
0
0
c=(2,5)>
1
1
0
0
c=(5,2)>
Figure 9.4:A selection of six two-dimensional Fourier cosine features, each labeled by the
vectorcithat defines it (s1is the horizontal axis, andciis shown with the indexiomitted).
After Konidaris et al. (2011).
When using Fourier cosine features with a learning algorithm such as (9.7), semi-
gradient TD(0), or semi-gradient Sarsa, it may be helpful to use a different step-size
parameter for each feature. Ifffis the basic step-size parameter, then Konidaris, Osentoski,
and Thomas (2011) suggest setting the step-size parameter for featurexitoffi=
ff/
p
(ci 1)2+···+(ci k)2(except when eachci j= 0, in which caseffi=ff).
Fourier cosine features with Sarsa can produce good performance compared to several
other collections of basis functions, including polynomial and radial basis functions. Not
surprisingly, however, Fourier features have trouble with discontinuities because it is
diγcult to avoid “ringing” around points of discontinuity unless very high frequency basis
functions are included.
The number of features in the order-n Fourier basis grows exponentially with the
dimension of the state space, but if that dimension is small enough (e.g., k [5), then
one can select n so that all of the order-n Fourier features can be used. This makes the
selection of features more-or-less automatic. For high dimension state spaces, however, it
is necessary to select a subset of these features. This can be done using prior beliefs about
the nature of the function to be approximated, and some automated selection methods
can be adapted to deal with the incremental and nonstationary nature of reinforcement
learning. An advantage of Fourier basis features in this regard is that it is easy to select
features by setting the ci vectors to account for suspected interactions among the state
variables and by limiting the values in the cj vectors so that the approximation can
filter out high frequency components considered to be noise. On the other hand, because
Fourier features are non-zero over the entire state space (with the few zeros excepted),
they represent global properties of states, which can make it diγcult to find good ways
to represent local properties.
Figure 9.5 shows learning curves comparing the Fourier and polynomial bases on the
1000-state random walk example. In general, we do not recommend using polynomials
for online learning.2
.4
.3
.2
.1
0
0 5000
Episodes
Polynomial basis
Fourier basis
p
VE 
averaged
over 30 runs
Figure 9.5: Fourier basis vs polynomials on the 1000-state random walk. Shown are learning
curves for the gradient Monte Carlo method with Fourier and polynomial bases of order 5, 10,
and 20. The step-size parameters were roughly optimized for each case: ff =0.0001 for the
polynomial basis and ff =0.00005 for the Fourier basis. The performance measure (y-axis) is
the root mean square value error (9.1).
2There are families of polynomials more complicated than those we have discussed, for example,
different families of orthogonal polynomials, and these might work better, but at present there is little
experience with them in reinforcement learning.
##### 9.5.3 Coarse Coding

s0
s
Figure 9.6: Coarse coding. Generaliza-
tion from state s to state s0 depends on
the number of their features whose recep-
tive fields (in this case, circles) overlap.
These states have one feature in common,
so there will be slight generalization be-
tween them.
Consider a task in which the natural repre-
sentation of the state set is a continuous two-
dimensional space. One kind of representation for
this case is made up of features corresponding to
circles in state space, as shown to the right. If
the state is inside a circle, then the corresponding
feature has the value 1 and is said to be present;
otherwise the feature is 0 and is said to be absent.
This kind of 1–0-valued feature is called a binary
feature. Given a state, which binary features are
present indicate within which circles the state lies,
and thus coarsely code for its location. Represent-
ing a state with features that overlap in this way
(although they need not be circles or binary) is
known as coarse coding.
Assuming linear gradient-descent function ap-
proximation, consider the effect of the size and
density of the circles. Corresponding to each cir-
cle is a single weight (a component of w) that is
affected by learning. If we train at one state, a
point in the space, then the weights of all circles
intersecting that state will be affected. Thus, by (9.8), the approximate value function
will be affected at all states within the union of the circles, with a greater effect the more
circles a point has “in common” with the state, as shown in Figure 9.6. If the circles are
small, then the generalization will be over a short distance, as in Figure 9.7 (left), whereas
if they are large, it will be over a large distance, as in Figure 9.7 (middle). Moreover,
a) Narrow generalization b) Broad generalization c) Asymmetric generalization
Figure 9.7: Generalization in linear function approximation methods is determined by the
sizes and shapes of the features’ receptive fields. All three of these cases have roughly the same
number and density of features.
the shape of the features will determine the nature of the generalization. For example, if
they are not strictly circular, but are elongated in one direction, then generalization will
be similarly affected, as in Figure 9.7 (right).
Features with large receptive fields give broad generalization, but might also seem to
limit the learned function to a coarse approximation, unable to make discriminations
much finer than the width of the receptive fields. Happily, this is not the case. Initial
generalization from one point to another is indeed controlled by the size and shape of
the receptive fields, but acuity, the finest discrimination ultimately possible, is controlled
more by the total number of features.
Example 9.3: Coarseness of Coarse Coding This example illustrates the effect on
learning of the size of the receptive fields in coarse coding. Linear function approximation
based on coarse coding and (9.7) was used to learn a one-dimensional square-wave function
(shown at the top of Figure 9.8). The values of this function were used as the targets, Ut.
With just one dimension, the receptive fields were intervals rather than circles. Learning
was repeated with three different sizes of the intervals: narrow, medium, and broad, as
shown at the bottom of the figure. All three cases had the same density of features,
about 50 over the extent of the function being learned. Training examples were generated
uniformly at random over this extent. The step-size parameter was ff = 0.2 n ,wheren is
the number of features that were present at one time. Figure 9.8 shows the functions
learned in all three cases over the course of learning. Note that the width of the features
had a strong effect early in learning. With broad features, the generalization tended to be
broad; with narrow features, only the close neighbors of each trained point were changed,
causing the function learned to be more bumpy. However, the final function learned was
affected only slightly by the width of the features. Receptive field shape tends to have a
strong effect on generalization but little effect on asymptotic solution quality.
10
40
160
640
2560
10240
Narrow
features
desired
function
Medium
features
Broad
features
#Examples approx- imation
feature
width
Figure 9.8: Example of feature width’s strong effect on initial generalization (first row) and
weak effect on asymptotic accuracy (last row).
##### 9.5.4 Tile Coding

Tile coding is a form of coarse coding for multi-dimensional continuous spaces that is
flexible and computationally eγcient. It may be the most practical feature representation
for modern sequential digital computers.
In tile coding the receptive fields of the features are grouped into partitions of the state
space. Each such partition is called a tiling, and each element of the partition is called a
tile. For example, the simplest tiling of a two-dimensional state space is a uniform grid
such as that shown on the left side of Figure 9.9. The tiles or receptive field here are
squares rather than the circles in Figure 9.6. If just this single tiling were used, then the
state indicated by the white spot would be represented by the single feature whose tile
it falls within; generalization would be complete to all states within the same tile and
nonexistent to states outside it. With just one tiling, we would not have coarse coding
but just a case of state aggregation.
Point in 
state space
to be
represented
Tiling 1
Tiling 2
Tiling 3
Tiling 4Continuous 
2D state 
space
Four active
tiles/features 
overlap the point
and are used to 
represent it
Figure 9.9: Multiple, overlapping grid-tilings on a limited two-dimensional space. These tilings
are offset from one another by a uniform amount in each dimension.
To get the strengths of coarse coding requires overlapping receptive fields, and by
definition the tiles of a partition do not overlap. To get true coarse coding with tile coding,
multiple tilings are used, each offset by a fraction of a tile width. A simple case with
four tilings is shown on the right side of Figure 9.9. Every state, such as that indicated
by the white spot, falls in exactly one tile in each of the four tilings. These four tiles
correspond to four features that become active when the state occurs. Specifically, the
feature vector x(s) has one component for each tile in each tiling. In this example there
are 4 ×4 ×4 = 64 components, all of which will be 0 except for the four corresponding to
the tiles that s falls within. Figure 9.10 shows the advantage of multiple offset tilings
(coarse coding) over a single tiling on the 1000-state random walk example.
An immediate practical advantage of tile coding is that, because it works with partitions,
the overall number of features that are active at one time is the same for any state.
Exactly one feature is present in each tiling, so the total number of features present is
always the same as the number of tilings. This allows the step-size parameter, ff,to
.4
.3
.2
.1
0
 
averaged
over 30 runs
0 5000
Episodes
State aggregation
(one tiling)
Tile coding (50 tilings)
p
VE
Figure 9.10: Why we use coarse coding. Shown are learning curves on the 1000-state random
walk example for the gradient Monte Carlo algorithm with a single tiling and with multiple
tilings. The space of 1000 states was treated as a single continuous dimension, covered with tiles
each 200 states wide. The multiple tilings were offset from each other by 4 states. The step-size
parameter was set so that the initial learning rate in the two cases was the same, ff =0.0001 for
the single tiling and ff =0.0001/50 for the 50 tilings.
be set in an easy, intuitive way. For example, choosing ff = 1 n ,wheren is the number
of tilings, results in exact one-trial learning. If the example s 7!v is trained on, then
whatever the prior estimate, ^v(s,wt), the new estimate will be ^v(s,wt+1)=v. Usually
one wishes to change more slowly than this, to allow for generalization and stochastic
variation in target outputs. For example, one might choose ff = 1 10n , in which case the
estimate for the trained state would move one-tenth of the way to the target in one
update, and neighboring states will be moved less, proportional to the number of tiles
they have in common.
Tile coding also gains computational advantages from its use of binary feature vectors.
Because each component is either 0 or 1, the weighted sum making up the approximate
value function (9.8) is almost trivial to compute. Rather than performing d multiplications
and additions, one simply computes the indices of the n τd active features and then
adds up the n corresponding components of the weight vector.
Generalization occurs to states other than the one trained if those states fall within
any of the same tiles, proportional to the number of tiles in common. Even the choice of
how to offset the tilings from each other affects generalization. If they are offset uniformly
in each dimension, as they were in Figure 9.9, then different states can generalize in
qualitatively different ways, as shown in the upper half of Figure 9.11. Each of the eight
subfigures show the pattern of generalization from a trained state to nearby points. In this
example there are eight tilings, thus 64 subregions within a tile that generalize distinctly,
but all according to one of these eight patterns. Note how uniform offsets result in a
strong effect along the diagonal in many patterns. These artifacts can be avoided if the
tilings are offset asymmetrically, as shown in the lower half of the figure. These lower
generalization patterns are better because they are all well centered on the trained state
with no obvious asymmetries.
Possible 
generalizations 
for uniformly 
offset tilings
Possible 
generalizations
for asymmetrically 
offset tilings
Figure 9.11: Why tile asymmetrical offsets are preferred in tile coding. Shown is the strength
of generalization from a trained state, indicated by the small black plus, to nearby states, for the
case of eight tilings. If the tilings are uniformly offset (above), then there are diagonal artifacts
and substantial variations in the generalization, whereas with asymmetrically offset tilings the
generalization is more spherical and homogeneous.
Tilings in all cases are offset from each other by a fraction of a tile width in each
dimension. If w denotes the tile width and n the number of tilings, then w n is a fundamental
unit. Within small squares w n on a side, all states activate the same tiles, have the same
feature representation, and the same approximated value. If a state is moved by w n
in any cartesian direction, the feature representation changes by one component/tile.
Uniformly offset tilings are offset from each other by exactly this unit distance. For a
two-dimensional space, we say that each tiling is offset by the displacement vector (1, 1),
meaning that it is offset from the previous tiling by w n times this vector. In these terms,
the asymmetrically offset tilings shown in the lower part of Figure 9.11 are offset by a
displacement vector of (1, 3).
Extensive studies have been made of the effect of different displacement vectors on the
generalization of tile coding (Parks and Militzer, 1991; An, 1991; An, Miller and Parks,
1991; Miller, An, Glanz and Carter, 1990), assessing their homegeneity and tendency
toward diagonal artifacts like those seen for the (1, 1) displacement vectors. Based on this
work, Miller and Glanz (1996) recommend using displacement vectors consisting of the
first odd integers. In particular, for a continuous space of dimension k, a good choice is
to use the first odd integers (1, 3, 5, 7,...,2k γ1), with n (the number of tilings) set to an
integer power of 2 greater than or equal to 4k. This is what we have done to produce the
tilings in the lower half of Figure 9.11, in which k = 2, n =23 γ4k, and the displacement
vector is (1, 3). In a three-dimensional case, the first four tilings would be offset in total
from a base position by (0, 0, 0), (1, 3, 5), (2, 6, 10), and (3, 9, 15). Open-source software
that can eγciently make tilings like this for any k is readily available.
In choosing a tiling strategy, one has to pick the number of the tilings and the shape of
the tiles. The number of tilings, along with the size of the tiles, determines the resolution
or fineness of the asymptotic approximation, as in general coarse coding and illustrated
in Figure 9.8. The shape of the tiles will determine the nature of generalization as in
Figure 9.7. Square tiles will generalize roughly equally in each dimension as indicated in
Figure 9.11 (lower). Tiles that are elongated along one dimension, such as the stripe tilings
in Figure 9.12 (middle), will promote generalization along that dimension. The tilings in
Figure 9.12 (middle) are also denser and thinner on the left, promoting discrimination
along the horizontal dimension at lower values along that dimension. The diagonal stripe
tiling in Figure 9.12 (right) will promote generalization along one diagonal. In higher
dimensions, axis-aligned stripes correspond to ignoring some of the dimensions in some
of the tilings, that is, to hyperplanar slices. Irregular tilings such as shown in Figure 9.12
(left) are also possible, though rare in practice and beyond the standard software.
a) Irregular b) Log stripes c) Diagonal stripes
Figure 9.12: Tilings need not be grids. They can be arbitrarily shaped and non-uniform, while
still in many cases being computationally eγcient to compute.
In practice, it is often desirable to use different shaped tiles in different tilings. For
example, one might use some vertical stripe tilings and some horizontal stripe tilings.
This would encourage generalization along either dimension. However, with stripe tilings
alone it is not possible to learn that a particular conjunction of horizontal and vertical
coordinates has a distinctive value (whatever is learned for it will bleed into states with the
same horizontal and vertical coordinates). For this one needs the conjunctive rectangular
tiles such as originally shown in Figure 9.9. With multiple tilings—some horizontal, some
vertical, and some conjunctive—one can get everything: a preference for generalizing
along each dimension, yet the ability to learn specific values for conjunctions (see Sutton,
1996 for examples). The choice of tilings determines generalization, and until this choice
can be effectively automated, it is important that tile coding enables the choice to be
made flexibly and in a way that makes sense to people.
Another useful trick for reducing memory requirements is hashing—a consistent pseudo-
random collapsing of a large tiling into a much smaller set of tiles. Hashing produces
tiles consisting of noncontiguous, disjoint regions randomly spread throughout the state
one
tile
space, but that still form an exhaustive partition. For example,
one tile might consist of the four subtiles shown to the right.
Through hashing, memory requirements are often reduced by
large factors with little loss of performance. This is possible
because high resolution is needed in only a small fraction of the
state space. Hashing frees us from the curse of dimensionality
in the sense that memory requirements need not be exponential
in the number of dimensions, but need merely match the real
demands of the task. Open-source implementations of tile coding
commonly include eγcient hashing.
Exercise 9.4 Suppose we believe that one of two state dimensions is more likely to have
an effect on the value function than is the other, that generalization should be primarily
across this dimension rather than along it. What kind of tilings could be used to take
advantage of this prior knowledge? ∗
##### 9.5.5 Radial Basis Functions

Radial basis functions (RBFs) are the natural generalization of coarse coding to continuous-
valued features. Rather than each feature being either 0 or 1, it can be anything in the
interval [0, 1], reflecting various degrees to which the feature is present. A typical RBF
feature, xi, has a Gaussian (bell-shaped) response xi(s) dependent only on the distance
between the state, s, and the feature’s prototypical or center state, ci, and relative to the
feature’s width, γi:
xi(s) .=exp
θ
γ||s γci||2
2γ2 i
◆
.
The norm or distance metric of course can be chosen in whatever way seems most
appropriate to the states and task at hand. The figure below shows a one-dimensional
example with a Euclidean distance metric.
ci
!i
ci+1ci-1
Figure 9.13: One-dimensional radial basis functions.
The primary advantage of RBFs over binary features is that they produce approximate
functions that vary smoothly and are differentiable. Although this is appealing, in most
cases it has no practical significance. Nevertheless, extensive studies have been made of
graded response functions such as RBFs in the context of tile coding (An, 1991; Miller et
al., 1991; An et al., 1991; Lane, Handelman and Gelfand, 1992). All of these methods
require substantial additional computational complexity (over tile coding) and often
reduce performance when there are more than two state dimensions. In high dimensions
the edges of tiles are much more important, and it has proven diγcult to obtain well
controlled graded tile activations near the edges.
An RBF network is a linear function approximator using RBFs for its features. Learning
is defined by equations (9.7) and (9.8), exactly as in other linear function approximators.
In addition, some learning methods for RBF networks change the centers and widths of
the features as well, bringing them into the realm of nonlinear function approximators.
Nonlinear methods may be able to fit target functions much more precisely. The downside
to RBF networks, and to nonlinear RBF networks especially, is greater computational
complexity and, often, more manual tuning before learning is robust and eγcient.
#### 9.6 Selecting Step-Size Parameters Manually

Most SGD methods require the designer to select an appropriate step-size parameter ff.
Ideally this selection would be automated, and in some cases it has been, but for most
cases it is still common practice to set it manually. To do this, and to better understand
the algorithms, it is useful to develop some intuitive sense of the role of the step-size
parameter. Can we say in general how it should be set?
Theoretical considerations are unfortunately of little help. The theory of stochastic
approximation gives us conditions (2.7) on a slowly decreasing step-size sequence that are
suγcient to guarantee convergence, but these tend to result in learning that is too slow.
The classical choice fft =1/t, which produces sample averages in tabular MC methods, is
not appropriate for TD methods, for nonstationary problems, or for any method using
function approximation. For linear methods, there are recursive least-squares methods
that set an optimal matrix step size, and these methods can be extended to temporal-
difference learning as in the LSTD method described in Section 9.8, but these require
O(d2) step-size parameters, or d times more parameters than we are learning. For this
reason we rule them out for use on large problems where function approximation is most
needed.
To get some intuitive feel for how to set the step-size parameter manually, it is best
to go back momentarily to the tabular case. There we can understand that a step size
of ff = 1 will result in a complete elimination of the sample error after one target (see
(2.4) with a step size of one). As discussed on page 201, we usually want to learn slower
than this. In the tabular case, a step size of ff = 1 10 would take about 10 experiences to
converge approximately to their mean target, and if we wanted to learn in 100 experiences
we would use ff = 1 100 . In general, if ff = 1 τ , then the tabular estimate for a state will
approach the mean of its targets, with the most recent targets having the greatest effect,
after about τ experiences with the state.
With general function approximation there is not such a clear notion of number of
experiences with a state, as each state may be similar to and dissimilar from all the others
to various degrees. However, there is a similar rule that gives similar behavior in the case
of linear function approximation. Suppose you wanted to learn in about τ experiences
with substantially the same feature vector. A good rule of thumb for setting the step-size
parameter of linear SGD methods is then
ff .= γ τ E × x>x ∗γγ1 , (9.19)
where x is a random feature vector chosen from the same distribution as input vectors
will be in the SGD. This method works best if the feature vectors do not vary greatly in
length; ideally x>x is a constant.
Exercise 9.5 Suppose you are using tile coding to transform a seven-dimensional continuous
state space into binary feature vectors to estimate a state value function ^v(s,w) πvπ (s).
You believe that the dimensions do not interact strongly, so you decide to use eight tilings
of each dimension separately (stripe tilings), for 7 ×8 = 56 tilings. In addition, in case
there are some pairwise interactions between the dimensions, you also take all
γ7
2
γ
= 21
pairs of dimensions and tile each pair conjunctively with rectangular tiles. You make
two tilings for each pair of dimensions, making a grand total of 21 ×2 + 56 = 98 tilings.
Given these feature vectors, you suspect that you still have to average out some noise,
so you decide that you want learning to be gradual, taking about 10 presentations with
the same feature vector before learning nears its asymptote. What step-size parameter ff
should you use? Why? ∗
Exercise 9.6 If τ = 1 and x(St)>x(St)=E × x>x ∗ , prove that (9.19) together with (9.7)
and linear function approximation results in the error being reduced to zero in one update.
#### 9.7 Nonlinear Function Approximation:

Artificial Neural Networks
Artificial neural networks (ANNs) are widely used for nonlinear function approximation.
An ANN is a network of interconnected units that have some of the properties of neurons,
the main components of nervous systems. ANNs have a long history, with the latest
advances in training deeply-layered ANNs (deep learning) being responsible for some
of the most impressive abilities of machine learning systems, including reinforcement
learning systems. In Chapter 16 we describe several impressive examples of reinforcement
learning systems that use ANN function approximation.
Figure 9.14 shows a generic feedforward ANN, meaning that there are no loops in the
network, that is, there are no paths within the network by which a unit’s output can
influence its input. The network in the figure has an output layer consisting of two output
units, an input layer with four input units, and two “hidden layers”: layers that are neither
input nor output layers. A real-valued weight is associated with each link. A weight
roughly corresponds to the eγcacy of a synaptic connection in a real neural network (see
Section 15.1). If an ANN has at least one loop in its connections, it is a recurrent rather
Figure 9.14: A generic feedforward ANN with four input units, two output units, and two
hidden layers.
than a feedforward ANN. Although both feedforward and recurrent ANNs have been
used in reinforcement learning, here we look only at the simpler feedforward case.
The units (the circles in Figure 9.14) are typically semi-linear units, meaning that they
compute a weighted sum of their input signals and then apply to the result a nonlinear
function, called the activation function, to produce the unit’s output, or activation.
Different activation functions are used, but they are typically S-shaped, or sigmoid,
functions such as the logistic function f (x)=1/(1 + eγx), though sometimes the rectifier
nonlinearity f (x)=max(0,x) is used. A step function like f (x)=1ifx γθ, and 0
otherwise, results in a binary unit with threshold θ. The units in a network’s input layer
are somewhat different in having their activations set to externally-supplied values that
are the inputs to the function the network is approximating.
The activation of each output unit of a feedforward ANN is a nonlinear function of the
activation patterns over the network’s input units. The functions are parameterized by
the network’s connection weights. An ANN with no hidden layers can represent only a
very small fraction of the possible input-output functions. However an ANN with a single
hidden layer containing a large enough finite number of sigmoid units can approximate
any continuous function on a compact region of the network’s input space to any degree
of accuracy (Cybenko, 1989). This is also true for other nonlinear activation functions
that satisfy mild conditions, but nonlinearity is essential: if all the units in a multi-layer
feedforward ANN have linear activation functions, the entire network is equivalent to a
network with no hidden layers (because linear functions of linear functions are themselves
linear).
Despite this “universal approximation” property of one-hidden-layer ANNs, both
experience and theory show that approximating the complex functions needed for many
artificial intelligence tasks is made easier—indeed may require—abstractions that are
hierarchical compositions of many layers of lower-level abstractions, that is, abstractions
produced by deep architectures such as ANNs with many hidden layers. (See Bengio,
2009, for a thorough review.) The successive layers of a deep ANN compute increasingly
abstract representations of the network’s “raw” input, with each unit providing a feature
contributing to a hierarchical representation of the overall input-output function of the
network.
Training the hidden layers of an ANN is therefore a way to automatically create
features appropriate for a given problem so that hierarchical representations can be
produced without relying exclusively on hand-crafted features. This has been an enduring
challenge for artificial intelligence and explains why learning algorithms for ANNs with
hidden layers have received so much attention over the years. ANNs typically learn by a
stochastic gradient method (Section 9.3). Each weight is adjusted in a direction aimed at
improving the network’s overall performance as measured by an objective function to
be either minimized or maximized. In the most common supervised learning case, the
objective function is the expected error, or loss, over a set of labeled training examples. In
reinforcement learning, ANNs can use TD errors to learn value functions, or they can aim
to maximize expected reward as in a gradient bandit (Section 2.8) or a policy-gradient
algorithm (Chapter 13). In all of these cases it is necessary to estimate how a change
in each connection weight would influence the network’s overall performance, in other
words, to estimate the partial derivative of an objective function with respect to each
weight, given the current values of all the network’s weights. The gradient is the vector
of these partial derivatives.
The most successful way to do this for ANNs with hidden layers (provided the units
have differentiable activation functions) is the backpropagation algorithm, which consists
of alternating forward and backward passes through the network. Each forward pass
computes the activation of each unit given the current activations of the network’s input
units. After each forward pass, a backward pass eγciently computes a partial derivative
for each weight. (As in other stochastic gradient learning algorithms, the vector of these
partial derivatives is an estimate of the true gradient.) In Section 15.10 we discuss
methods for training ANNs with hidden layers that use reinforcement learning principles
instead of backpropagation. These methods are less eγcient than the backpropagation
algorithm, but they may be closer to how real neural networks learn.
The backpropagation algorithm can produce good results for shallow networks having
1 or 2 hidden layers, but it may not work well for deeper ANNs. In fact, training a
network with k + 1 hidden layers can actually result in poorer performance than training
a network with k hidden layers, even though the deeper network can represent all the
functions that the shallower network can (Bengio, 2009). Explaining results like these
is not easy, but several factors are important. First, the large number of weights in
a typical deep ANN makes it diγcult to avoid the problem of overfitting, that is, the
problem of failing to generalize correctly to cases on which the network has not been
trained. Second, backpropagation does not work well for deep ANNs because the partial
derivatives computed by its backward passes either decay rapidly toward the input side
of the network, making learning by deep layers extremely slow, or the partial derivatives
grow rapidly toward the input side of the network, making learning unstable. Methods
for dealing with these problems are largely responsible for many impressive recent results
achieved by systems that use deep ANNs.
Overfitting is a problem for any function approximation method that adjusts functions
with many degrees of freedom on the basis of limited training data. It is less of a
problem for online reinforcement learning that does not rely on limited training sets, but
generalizing effectively is still an important issue. Overfitting is a problem for ANNs in
general, but especially so for deep ANNs because they tend to have very large numbers
of weights. Many methods have been developed for reducing overfitting. These include
stopping training when performance begins to decrease on validation data different
from the training data (cross validation), modifying the objective function to discourage
complexity of the approximation (regularization), and introducing dependencies among
the weights to reduce the number of degrees of freedom (e.g., weight sharing).
A particularly effective method for reducing overfitting by deep ANNs is the dropout
method introduced by Srivastava, Hinton, Krizhevsky, Sutskever, and Salakhutdinov
(2014). During training, units are randomly removed from the network (dropped out)
along with their connections. This can be thought of as training a large number of
“thinned” networks. Combining the results of these thinned networks at test time is a way
to improve generalization performance. The dropout method eγciently approximates this
combination by multiplying each outgoing weight of a unit by the probability that that
unit was retained during training. Srivastava et al. found that this method significantly
improves generalization performance. It encourages individual hidden units to learn
features that work well with random collections of other features. This increases the
versatility of the features formed by the hidden units so that the network does not overly
specialize to rarely-occurring cases.
Hinton, Osindero, and Teh (2006) took a major step toward solving the problem of
training the deep layers of a deep ANN in their work with deep belief networks, layered
networks closely related to the deep ANNs discussed here. In their method, the deepest
layers are trained one at a time using an unsupervised learning algorithm. Without
relying on the overall objective function, unsupervised learning can extract features that
capture statistical regularities of the input stream. The deepest layer is trained first, then
with input provided by this trained layer, the next deepest layer is trained, and so on,
until the weights in all, or many, of the network’s layers are set to values that now act as
initial values for supervised learning. The network is then fine-tuned by backpropagation
with respect to the overall objective function. Studies show that this approach generally
works much better than backpropagation with weights initialized with random values.
The better performance of networks trained with weights initialized this way could be
due to many factors, but one idea is that this method places the network in a region of
weight space from which a gradient-based algorithm can make good progress.
Batch normalization (Ioffe and Szegedy, 2015) is another technique that makes it easier
to train deep ANNs. It has long been known that ANN learning is easier if the network
input is normalized, for example, by adjusting each input variable to have zero mean and
unit variance. Batch normalization for training deep ANNs normalizes the output of deep
layers before they feed into the following layer. Ioffe and Szegedy (2015) used statistics
from subsets, or “mini-batches,” of training examples to normalize these between-layer
signals to improve the learning rate of deep ANNs.
Another technique useful for training deep ANNs is deep residual learning (He, Zhang,
Ren, and Sun, 2016). Sometimes it is easier to learn how a function differs from the
identity function than to learn the function itself. Then adding this difference, or residual
function, to the input produces the desired function. In deep ANNs, a block of layers
can be made to learn a residual function simply by adding shortcut, or skip, connections
around the block. These connections add the input to the block to its output, and
no additional weights are needed. He et al. (2016) evaluated this method using deep
convolutional networks with skip connections around every pair of adjacent layers, finding
substantial improvement over networks without the skip connections on benchmark image
classification tasks. Both batch normalization and deep residual learning were used in
the reinforcement learning application to the game of Go that we describe in Chapter 16.
A type of deep ANN that has proven to be very successful in applications, including
impressive reinforcement learning applications (Chapter 16), is the deep convolutional
network. This type of network is specialized for processing high-dimensional data arranged
in spatial arrays, such as images. It was inspired by how early visual processing works in
the brain (LeCun, Bottou, Bengio and Haffner, 1998). Because of its special architecture,
a deep convolutional network can be trained by backpropagation without resorting to
methods like those described above to train the deep layers.
Figure 9.15 illustrates the architecture of a deep convolutional network. This instance,
from LeCun et al. (1998), was designed to recognize hand-written characters. It consists
of alternating convolutional and subsampling layers, followed by several fully connected
final layers. Each convolutional layer produces a number of feature maps. A feature
map is a pattern of activity over an array of units, where each unit performs the same
operation on data in its receptive field, which is the part of the data it “sees” from the
preceding layer (or from the external input in the case of the first convolutional layer).
The units of a feature map are identical to one another except that their receptive fields,
which are all the same size and shape, are shifted to different locations on the arrays
of incoming data. Units in the same feature map share the same weights. This means
that a feature map detects the same feature no matter where it is located in the input
Figure 9.15: Deep Convolutional Network. Republished with permission of Proceedings of the
IEEE, from Gradient-based learning applied to document recognition, LeCun, Bottou, Bengio,
and Haffner, volume 86, 1998; permission conveyed through Copyright Clearance Center, Inc.
array. In the network in Figure 9.15, for example, the first convolutional layer produces
6 feature maps, each consisting of 28 ×28 units. Each unit in each feature map has a
5 ×5 receptive field, and these receptive fields overlap (in this case by four columns and
four rows). Consequently, each of the 6 feature maps is specified by just 25 adjustable
weights.
The subsampling layers of a deep convolutional network reduce the spatial resolution of
the feature maps. Each feature map in a subsampling layer consists of units that average
over a receptive field of units in the feature maps of the preceding convolutional layer.
For example, each unit in each of the 6 feature maps in the first subsampling layer of the
network of Figure 9.15 averages over a 2 ×2 non-overlapping receptive field over one of
the feature maps produced by the first convolutional layer, resulting in six 14 ×14 feature
maps. Subsampling layers reduce the network’s sensitivity to the spatial locations of the
features detected, that is, they help make the network’s responses spatially invariant.
This is useful because a feature detected at one place in an image is likely to be useful at
other places as well.
Advances in the design and training of ANNs—of which we have only mentioned a
few—all contribute to reinforcement learning. Although current reinforcement learning
theory is mostly limited to methods using tabular or linear function approximation
methods, the impressive performances of notable reinforcement learning applications owe
much of their success to nonlinear function approximation by multi-layer ANNs. We
discuss several of these applications in Chapter 16.
#### 9.8 Least-Squares TD

All the methods we have discussed so far in this chapter have required computation per
time step proportional to the number of parameters. With more computation, however,
one can do better. In this section we present a method for linear function approximation
that is arguably the best that can be done for this case.
As we established in Section 9.4 TD(0) with linear function approximation converges
asymptotically (for appropriately decreasing step sizes) to the TD fixed point:
wTD = Aγ1b,
where
A .= E × xt(xt γγxt+1)>∗ and b .= E[Rt+1xt] .
Why, one might ask, must we compute this solution iteratively? This is wasteful of data!
Could one not do better by computing estimates of A and b, and then directly computing
the TD fixed point? The Least-Squares TD algorithm, commonly known as LSTD,does
exactly this. It forms the natural estimates
bAt .=
tγ1X
k=0
xk(xk γγxk+1)> + "I and bbt .=
tγ1X
k=0
Rk+1xk, (9.20)
where I is the identity matrix, and "I, for some small ">0, ensures that bAt is always
invertible. It might seem that these estimates should both be divided by t, and indeed
they should; as defined here, these are really estimates of t times A and t times b.
However, the extra t factors cancel out when LSTD uses these estimates to estimate the
TD fixed point as
wt
.= bAγ1 t bbt. (9.21)
This algorithm is the most data eγcient form of linear TD(0), but it is also more
expensive computationally. Recall that semi-gradient TD(0) requires memory and per-
step computation that is only O(d).
How complex is LSTD? As it is written above the complexity seems to increase with
t, but the two approximations in (9.20) could be implemented incrementally using the
techniques we have covered earlier (e.g., in Chapter 2) so that they can be done in
constant time per step. Even so, the update for bAt would involve an outer product (a
column vector times a row vector) and thus would be a matrix update; its computational
complexity would be O(d2), and of course the memory required to hold the bAt matrix
would be O(d2).
A potentially greater problem is that our final computation (9.21) uses the inverse
of bAt, and the computational complexity of a general inverse computation is O(d3).
Fortunately, an inverse of a matrix of our special form—a sum of outer products—can
also be updated incrementally with only O(d2) computations, as
bAγ1 t = ( bAtγ1 + xtγ1(xtγ1 γγxt)> )γ1 (from (9.20))
= bAγ1 tγ1 γ bAγ1 tγ1xtγ1(xtγ1 γγxt)> bAγ1 tγ1
1+(xtγ1 γγxt)> bAγ1 tγ1xtγ1 , (9.22)
for t>0, with bA0 .= "I. Although the identity (9.22), known as the Sherman-Morrison
formula, is superficially complicated, it involves only vector-matrix and vector-vector
multiplications and thus is only O(d2). Thus we can store the inverse matrix bAγ1 t ,
maintain it with (9.22), and then use it in (9.21), all with only O(d2) memory and
per-step computation. The complete algorithm is given in the box on the next page.
Of course, O(d2) is still significantly more expensive than the O(d) of semi-gradient
TD. Whether the greater data eγciency of LSTD is worth this computational expense
depends on how large d is, how important it is to learn quickly, and the expense of other
parts of the system. The fact that LSTD requires no step-size parameter is sometimes
also touted, but the advantage of this is probably overstated. LSTD does not require a
step size, but it does requires ";if" is chosen too small the sequence of inverses can vary
wildly, and if " is chosen too large then learning is slowed. In addition, LSTD’s lack of a
step-size parameter means that it never forgets. This is sometimes desirable, but it is
problematic if the target policy π changes as it does in reinforcement learning and GPI.
In control applications, LSTD typically has to be combined with some other mechanism
to induce forgetting, mooting any initial advantage of not requiring a step-size parameter.
LSTD for estimating ^v = w>x(·) πvπ (O(d2) version)
Input: feature representation x : S+ !Rd such that x(terminal)=0
Algorithm parameter: small ">0
dAγ1  "γ1I A d ×d matrix
bb  0 A d-dimensional vector
Loop for each episode:
Initialize S; x  x(S)
Loop for each step of episode:
Choose and take action A ∼π(·|S), observe R, S0; x0  x(S0)
v  dAγ1> (x γγx0)
dAγ1  dAγ1 γ γdAγ1x γ v>/ γ 1+v>x γ
bb  bb + Rx
w  dAγ1 bb
S  S0; x  x0
until S0 is terminal
#### 9.9 Memory-based Function Approximation

So far we have discussed the parametric approach to approximating value functions. In
this approach, a learning algorithm adjusts the parameters of a functional form intended
to approximate the value function over a problem’s entire state space. Each update,
s 7!g, is a training example used by the learning algorithm to change the parameters
with the aim of reducing the approximation error. After the update, the training example
can be discarded (although it might be saved to be used again). When an approximate
value of a state (which we will call the query state) is needed, the function is simply
evaluated at that state using the latest parameters produced by the learning algorithm.
Memory-based function approximation methods are very different. They simply save
training examples in memory as they arrive (or at least save a subset of the examples)
without updating any parameters. Then, whenever a query state’s value estimate is
needed, a set of examples is retrieved from memory and used to compute a value estimate
for the query state. This approach is sometimes called lazy learning because processing
training examples is postponed until the system is queried to provide an output.
Memory-based function approximation methods are prime examples of nonparametric
methods. Unlike parametric methods, the approximating function’s form is not limited
to a fixed parameterized class of functions, such as linear functions or polynomials, but is
instead determined by the training examples themselves, together with some means for
combining them to output estimated values for query states. As more training examples
accumulate in memory, one expects nonparametric methods to produce increasingly
accurate approximations of any target function.
There are many different memory-based methods depending on how the stored training
examples are selected and how they are used to respond to a query. Here, we focus on
local-learning methods that approximate a value function only locally in the neighborhood
of the current query state. These methods retrieve a set of training examples from memory
whose states are judged to be the most relevant to the query state, where relevance
usually depends on the distance between states: the closer a training example’s state is
to the query state, the more relevant it is considered to be, where distance can be defined
in many different ways. After the query state is given a value, the local approximation is
discarded.
The simplest example of the memory-based approach is the nearest neighbor method,
which simply finds the example in memory whose state is closest to the query state and
returns that example’s value as the approximate value of the query state. In other words,
if the query state is s, and s0 7!g is the example in memory in which s0 is the closest
state to s,theng is returned as the approximate value of s. Slightly more complicated
are weighted average methods that retrieve a set of nearest neighbor examples and return
a weighted average of their target values, where the weights generally decrease with
increasing distance between their states and the query state. Locally weighted regression is
similar, but it fits a surface to the values of a set of nearest states by means of a parametric
approximation method that minimizes a weighted error measure like (9.1), where the
weights depend on distances from the query state. The value returned is the evaluation of
the locally-fitted surface at the query state, after which the local approximation surface
is discarded.
Being nonparametric, memory-based methods have the advantage over parametric
methods of not limiting approximations to pre-specified functional forms. This allows
accuracy to improve as more data accumulates. Memory-based local approximation
methods have other properties that make them well suited for reinforcement learning.
Because trajectory sampling is of such importance in reinforcement learning, as discussed
in Section 8.6, memory-based local methods can focus function approximation on local
neighborhoods of states (or state–action pairs) visited in real or simulated trajectories.
There may be no need for global approximation because many areas of the state space will
never (or almost never) be reached. In addition, memory-based methods allow an agent’s
experience to have a relatively immediate affect on value estimates in the neighborhood
of the current state, in contrast with a parametric method’s need to incrementally adjust
parameters of a global approximation.
Avoiding global approximation is also a way to address the curse of dimensionality.
For example, for a state space with k dimensions, a tabular method storing a global
approximation requires memory exponential in k. On the other hand, in storing examples
for a memory-based method, each example requires memory proportional to k, and the
memory required to store, say, n examples is linear in n. Nothing is exponential in k or
n. Of course, the critical remaining issue is whether a memory-based method can answer
queries quickly enough to be useful to an agent. A related concern is how speed degrades
as the size of the memory grows. Finding nearest neighbors in a large database can take
too long to be practical in many applications.
Proponents of memory-based methods have developed ways to accelerate the nearest
neighbor search. Using parallel computers or special purpose hardware is one approach;
another is the use of special multi-dimensional data structures to store the training data.
One data structure studied for this application is the k-d tree (short for k-dimensional
tree), which recursively splits a k-dimensional space into regions arranged as nodes of a
binary tree. Depending on the amount of data and how it is distributed over the state
space, nearest-neighbor search using k-d trees can quickly eliminate large regions of the
space in the search for neighbors, making the searches feasible in some problems where
naive searches would take too long.
Locally weighted regression additionally requires fast ways to do the local regression
computations which have to be repeated to answer each query. Researchers have developed
many ways to address these problems, including methods for forgetting entries in order to
keep the size of the database within bounds. The Bibliographic and Historical Comments
section at the end of this chapter points to some of the relevant literature, including a
selection of papers describing applications of memory-based learning to reinforcement
learning.
#### 9.10 Kernel-based Function Approximation

Memory-based methods such as the weighted average and locally weighted regression
methods described above depend on assigning weights to examples s0 7!g in the database
depending on the distance between s0 and a query states s. The function that assigns
these weights is called a kernel function, or simply a kernel. In the weighted average and
locally weighted regressions methods, for example, a kernel function k : R !R assigns
weights to distances between states. More generally, weights do not have to depend on
distances; they can depend on some other measure of similarity between states. In this
case, k : S ×S !R, so that k(s, s0) is the weight given to data about s0 in its influence
on answering queries about s.
Viewed slightly differently, k(s, s0) is a measure of the strength of generalization from
s0 to s. Kernel functions numerically express how relevant knowledge about any state
is to any other state. As an example, the strengths of generalization for tile coding
shown in Figure 9.11 correspond to different kernel functions resulting from uniform and
asymmetrical tile offsets. Although tile coding does not explicitly use a kernel function
in its operation, it generalizes according to one. In fact, as we discuss more below, the
strength of generalization resulting from linear parametric function approximation can
always be described by a kernel function.
Kernel regression is the memory-based method that computes a kernel weighted average
of the targets of all examples stored in memory, assigning the result to the query state.
If D is the set of stored examples, and g(s0) denotes the target for state s0 in a stored
example, then kernel regression approximates the target function, in this case a value
function depending on D, as
^v(s,D)=
X
s0 2D
k(s, s0)g(s0). (9.23)
The weighted average method described above is a special case in which k(s, s0) is non-zero
only when s and s0 are close to one another so that the sum need not be computed over
all of D.
A common kernel is the Gaussian radial basis function (RBF) used in RBF function
approximation as described in Section 9.5.5. In the method described there, RBFs are
features whose centers and widths are either fixed from the start, with centers presumably
concentrated in areas where many examples are expected to fall, or are adjusted in some
way during learning. Barring methods that adjust centers and widths, this is a linear
parametric method whose parameters are the weights of each RBF, which are typically
learned by stochastic gradient, or semi-gradient, descent. The form of the approximation
is a linear combination of the pre-determined RBFs. Kernel regression with an RBF
kernel differs from this in two ways. First, it is memory-based: the RBFs are centered on
the states of the stored examples. Second, it is nonparametric: there are no parameters
to learn; the response to a query is given by (9.23).
Of course, many issues have to be addressed for practical implementation of kernel
regression, issues that are beyond the scope of our brief discussion. However, it turns out
that any linear parametric regression method like those we described in Section 9.4, with
states represented by feature vectors x(s)=(x1(s),x2(s),...,xd(s))>, can be recast as
kernel regression where k(s, s0) is the inner product of the feature vector representations
of s and s0; that is
k(s, s0)=x(s)>x(s0). (9.24)
Kernel regression with this kernel function produces the same approximation that a linear
parametric method would if it used these feature vectors and learned with the same
training data.
We skip the mathematical justification for this, which can be found in any modern
machine learning text, such as Bishop (2006), and simply point out an important
implication. Instead of constructing features for linear parametric function approximators,
one can instead construct kernel functions directly without referring at all to feature
vectors. Not all kernel functions can be expressed as inner products of feature vectors
as in (9.24), but a kernel function that can be expressed like this can offer significant
advantages over the equivalent parametric method. For many sets of feature vectors,
(9.24) has a compact functional form that can be evaluated without any computation
taking place in the d-dimensional feature space. In these cases, kernel regression is much
less complex than directly using a linear parametric method with states represented by
these feature vectors. This is the so-called “kernel trick” that allows effectively working
in the high-dimension of an expansive feature space while actually working only with the
set of stored training examples. The kernel trick is the basis of many machine learning
methods, and researchers have shown how it can sometimes benefit reinforcement learning.
#### 9.11 Looking Deeper at On-policy Learning:

Interest and Emphasis
The algorithms we have considered so far in this chapter have treated all the states
encountered equally, as if they were all equally important. In some cases, however, we
are more interested in some states than others. In discounted episodic problems, for
example, we may be more interested in accurately valuing early states in the episode
than in later states where discounting may have made the rewards much less important
to the value of the start state. Or, if an action-value function is being learned, it may be
less important to accurately value poor actions whose value is much less than the greedy
action. Function approximation resources are always limited, and if they were used in a
more targeted way, then performance could be improved.
One reason we have treated all states encountered equally is that then we are updating
according to the on-policy distribution, for which stronger theoretical results are available
for semi-gradient methods. Recall that the on-policy distribution was defined as the
distribution of states encountered in an MDP while following the target policy. Now we
will generalize this concept significantly. Rather than having one on-policy distribution
for the MDP, we will have many. All of them will have in common that they are a
distribution of states encountered in trajectories while following the target policy, but
they will vary in how the trajectories are, in a sense, initiated.
We now introduce some new concepts. First we introduce a non-negative scalar measure,
a random variable It called interest, indicating the degree to which we are interested in
accurately valuing the state (or state–action pair) at time t. If we don’t care at all about
the state, then the interest should be zero; if we fully care, it might be one, though it is
formally allowed to take any non-negative value. The interest can be set in any causal
way; for example, it may depend on the trajectory up to time t or the learned parameters
at time t. The distribution μ in the VE (9.1) is then defined as the distribution of
states encountered while following the target policy, weighted by the interest. Second, we
introduce another non-negative scalar random variable, the emphasis Mt. This scalar
multiplies the learning update and thus emphasizes or de-emphasizes the learning done
at time t. The general n-step learning rule, replacing (9.15), is
wt+n
.= wt+nγ1 + ffMt [Gt:t+n γ^v(St,wt+nγ1)] r^v(St,wt+nγ1), 0 [t<T, (9.25)
with the n-step return given by (9.16) and the emphasis determined recursively from the
interest by:
Mt = It + γnMtγn, 0 [t<T, (9.26)
with Mt
.= 0, for all t<0. These equations are taken to include the Monte Carlo case,
for which Gt:t+n = Gt, all the updates are made at end of the episode, n = T γt, and
Mt = It.
Example 9.4 illustrates how interest and emphasis can result in more accurate value
estimates.
Example 9.4: Interest and Emphasis
To see the potential benefits of using interest and emphasis, consider the four-state
Markov reward process shown below:
+1 +1 +1+1
vπ=4 vπ=3 vπ=2 vπ=1
i=1 i=0 i=0 i=0
w1 w1 w2 w2
Episodes start in the leftmost state, then transition one state to the right, with a
reward of +1, on each step until the terminal state is reached. The true value of
the first state is thus 4, of the second state 3, and so on as shown below each state.
These are the true values; the estimated values can only approximate these because
they are constrained by the parameterization. There are two components to the
parameter vector w =(w1,w2)>, and the parameterization is as written inside
each state. The estimated values of the first two states are given by w1 alone and
thus must be the same even though their true values are different. Similarly, the
estimated values of the third and fourth states are given by w2 alone and must be
the same even though their true values are different. Suppose that we are interested
in accurately valuing only the leftmost state; we assign it an interest of 1 while all
the other states are assigned an interest of 0, as indicated above the states.
First consider applying gradient Monte Carlo algorithms to this problem. The
algorithms presented earlier in this chapter that do not take into account interest
and emphasis (in (9.7) and the box on page 202) will converge (for decreasing step
sizes) to the parameter vector w1 =(3.5, 1.5), which gives the first state—the only
one we are interested in—a value of 3.5 (i.e., intermediate between the true values
of the first and second states). The methods presented in this section that do use
interest and emphasis, on the other hand, will learn the value of the first state
exactly correctly; w1 will converge to 4 while w2 will never be updated because the
emphasis is zero in all states save the leftmost.
Now consider applying two-step semi-gradient TD methods. The methods from
earlier in this chapter without interest and emphasis (in (9.15) and (9.16) and
the box on page 209) will again converge to w1 =(3.5, 1.5), while the methods
with interest and emphasis converge to w1 =(4, 2). The latter produces the
exactly correct values for the first state and for the third state (which the first state
bootstraps from) while never making any updates corresponding to the second or
fourth states.
#### 9.12 Summary

Reinforcement learning systems must be capable of generalization if they are to be
applicable to artificial intelligence or to large engineering applications. To achieve this,
any of a broad range of existing methods for supervised-learning function approximation
can be used simply by treating each update as a training example.
Perhaps the most suitable supervised learning methods are those using parameterized
function approximation, in which the policy is parameterized by a weight vector w.
Although the weight vector has many components, the state space is much larger still,
and we must settle for an approximate solution. We defined the mean square value error,
VE(w), as a measure of the error in the values vπw (s) for a weight vector w under the
on-policy distribution, μ.TheVE gives us a clear way to rank different value-function
approximations in the on-policy case.
To find a good weight vector, the most popular methods are variations of stochastic
gradient descent (SGD). In this chapter we have focused on the on-policy case with a fixed
policy, also known as policy evaluation or prediction; a natural learning algorithm for this
case is n-step semi-gradient TD, which includes gradient Monte Carlo and semi-gradient
TD(0) algorithms as the special cases when n = 1and n = 1 respectively. Semi-gradient
TD methods are not true gradient methods. In such bootstrapping methods (including
DP), the weight vector appears in the update target, yet this is not taken into account in
computing the gradient—thus they are semi -gradient methods. As such, they cannot
rely on classical SGD results.
Nevertheless, good results can be obtained for semi-gradient methods in the special case
of linear function approximation, in which the value estimates are sums of features times
corresponding weights. The linear case is the most well understood theoretically and
works well in practice when provided with appropriate features. Choosing the features
is one of the most important ways of adding prior domain knowledge to reinforcement
learning systems. They can be chosen as polynomials, but this case generalizes poorly in
the online learning setting typically considered in reinforcement learning. Better is to
choose features according the Fourier basis, or according to some form of coarse coding
with sparse overlapping receptive fields. Tile coding is a form of coarse coding that
is particularly computationally eγcient and flexible. Radial basis functions are useful
for one- or two-dimensional tasks in which a smoothly varying response is important.
LSTD is the most data-eγcient linear TD prediction method, but requires computation
proportional to the square of the number of weights, whereas all the other methods are of
complexity linear in the number of weights. Nonlinear methods include artificial neural
networks trained by backpropagation and variations of SGD; these methods have become
very popular in recent years under the name deep reinforcement learning.
Linear semi-gradient n-step TD is guaranteed to converge under standard conditions,
for all n,toaVE that is within a bound of the optimal error (achieved asymptotically
by Monte Carlo methods). This bound is always tighter for higher n and approaches
zero as n !1. However, in practice very high n results in very slow learning, and some
degree of bootstrapping (n<1) is usually preferable, just as we saw in comparisons of
tabular n-step methods in Chapter 7 and in comparisons of tabular TD and Monte Carlo
methods in Chapter 6.
Exercise 9.7 One of the simplest artificial neural networks consists of a single semi-linear
unit with a logistic nonlinearity. The need to handle approximate value functions of this
form is common in games that end with either a win or a loss, in which case the value of
a state can be interpreted as the probability of winning. Derive the learning algorithm
for this case, from (9.7), such that no gradient notation appears.
∗Exercise 9.8 Arguably, the squared error used to derive (9.7) is inappropriate for the
case treated in the preceding exercise, and the right error measure is the cross-entropy
loss (which you can find on Wikipedia). Repeat the derivation in Section 9.3, using the
cross-entropy loss instead of the squared error in (9.4), all the way to an explicit form
with no gradient or logarithm notation in it. Is your final form more complex, or simpler,
than that you obtained in the preceding exercise?
Bibliographical and Historical Remarks
Generalization and function approximation have always been an integral part of rein-
forcement learning. Bertsekas and Tsitsiklis (1996), Bertsekas (2012), and Sugiyama et
al. (2013) present the state of the art in function approximation in reinforcement learning.
Some of the early work with function approximation in reinforcement learning is discussed
at the end of this section.
9.3 Gradient-descent methods for minimizing mean square error in supervised learning
are well known. Widrow and Hoff (1960) introduced the least-mean-square (LMS)
algorithm, which is the prototypical incremental gradient-descent algorithm.
Details of this and related algorithms are provided in many texts (e.g., Widrow
and Stearns, 1985; Bishop, 1995; Duda and Hart, 1973).
Semi-gradient TD(0) was first explored by Sutton (1984, 1988), as part of the
linear TD(γ) algorithm that we will treat in Chapter 12. The term “semi-gradient”
to describe these bootstrapping methods is new to the second edition of this
book.
The earliest use of state aggregation in reinforcement learning may have been
Michie and Chambers’s BOXES system (1968). The theory of state aggregation
in reinforcement learning has been developed by Singh, Jaakkola, and Jordan
(1995) and Tsitsiklis and Van Roy (1996). State aggregation has been used in
dynamic programming from its earliest days (e.g., Bellman, 1957a).
9.4 Sutton (1988) proved convergence of linear TD(0) in the mean to the minimal
VE solution for the case in which the feature vectors, {x(s):s 2S}, are linearly
independent. Convergence with probability 1 was proved by several researchers
at about the same time (Peng, 1993; Dayan and Sejnowski, 1994; Tsitsiklis,
1994; Gurvits, Lin, and Hanson, 1994). In addition, Jaakkola, Jordan, and Singh
(1994) proved convergence under online updating. All of these results assumed
linearly independent feature vectors, which implies at least as many components
to wt as there are states. Convergence for the more important case of general
(dependent) feature vectors was first shown by Dayan (1992). A significant
generalization and strengthening of Dayan’s result was proved by Tsitsiklis and
Van Roy (1997). They proved the main result presented in this section, the
bound on the asymptotic error of linear bootstrapping methods.
9.5 Our presentation of the range of possibilities for linear function approximation is
based on that by Barto (1990).
9.5.2 Konidaris, Osentoski, and Thomas (2011) introduced the Fourier basis in a
simple form suitable for reinforcement learning problems with multi-dimensional
continuous state spaces and functions that do not have to be periodic.
9.5.3 The term coarse coding is due to Hinton (1984), and our Figure 9.6 is based on
one of his figures. Waltz and Fu (1965) provide an early example of this type of
function approximation in a reinforcement learning system.
9.5.4 Tile coding, including hashing, was introduced by Albus (1971, 1981). He de-
scribed it in terms of his “cerebellar model articulator controller,” or CMAC, as
tile coding is sometimes known in the literature. The term “tile coding” was new
to the first edition of this book, though the idea of describing CMAC in these
terms is taken from Watkins (1989). Tile coding has been used in many rein-
forcement learning systems (e.g., Shewchuk and Dean, 1990; Lin and Kim, 1991;
Miller, Scalera, and Kim, 1994; Sofge and White, 1992; Tham, 1994; Sutton, 1996;
Watkins, 1989) as well as in other types of learning control systems (e.g., Kraft and
Campagna, 1990; Kraft, Miller, and Dietz, 1992). This section draws heavily on
the work of Miller and Glanz (1996). General software for tile coding is available in
several languages (e.g., see http://incompleteideas.net/tiles/tiles3.html).
9.5.5 Function approximation using radial basis functions has received wide attention
ever since being related to ANNs by Broomhead and Lowe (1988). Powell (1987)
reviewed earlier uses of RBFs, and Poggio and Girosi (1989, 1990) extensively
developed and applied this approach.
9.6 Automatic methods for adapting the step-size parameter include RMSprop (Tiele-
man and Hinton, 2012), Adam (Kingma and Ba, 2015), stochastic meta-descent
methods such as Delta-Bar-Delta (Jacobs, 1988), its incremental generaliza-
tion (Sutton, 1992b, c; Mahmood et al., 2012), and nonlinear generalizations
(Schraudolph, 1999, 2002). Methods explicitly designed for reinforcement learn-
ing include AlphaBound (Dabney and Barto, 2012), SID and NOSID (Dabney,
2014), TIDBD (Kearney et al., in preparation) and the application of stochastic
meta-descent to policy gradient learning (Schraudolph, Yu, and Aberdeen, 2006).
9.7 The introduction of the threshold logic unit as an abstract model neuron by
McCulloch and Pitts (1943) was the beginning of ANNs. The history of ANNs as
learning methods for classification or regression has passed through several stages:
roughly, the Perceptron (Rosenblatt, 1962) and ADALINE (ADAptive LINear
Element) (Widrow and Hoff, 1960) stage of learning by single-layer ANNs, the
error-backpropagation stage (LeCun, 1985; Rumelhart, Hinton, and Williams,
1986) of learning by multi-layer ANNs, and the current deep-learning stage with
its emphasis on representation learning (e.g., Bengio, Courville, and Vincent,
2012; Goodfellow, Bengio, and Courville, 2016). Examples of the many books on
ANNs are Haykin (1994), Bishop (1995), and Ripley (2007).
ANNs as function approximation for reinforcement learning goes back to the early
work of Farley and Clark (1954), who used reinforcement-like learning to modify
the weights of linear threshold functions representing policies. Widrow, Gupta,
and Maitra (1973) presented a neuron-like linear threshold unit implementing a
learning process they called learning with a critic or selective bootstrap adaptation,
a reinforcement-learning variant of the ADALINE algorithm. Werbos (1987,
1994) developed an approach to prediction and control that uses ANNs trained by
error backpropation to learn policies and value functions using TD-like algorithms.
Barto, Sutton, and Brouwer (1981) and Barto and Sutton (1981b) extended the
idea of an associative memory network (e.g., Kohonen, 1977; Anderson, Silverstein,
Ritz, and Jones, 1977) to reinforcement learning. Barto, Anderson, and Sutton
(1982) used a two-layer ANN to learn a nonlinear control policy, and emphasized
the first layer’s role of learning a suitable representation. Hampson (1983, 1989)
was an early proponent of multilayer ANNs for learning value functions. Barto,
Sutton, and Anderson (1983) presented an actor–critic algorithm in the form of an
ANN learning to balance a simulated pole (see Sections 15.7 and 15.8). Barto and
Anandan (1985) introduced a stochastic version of Widrow et al.’s (1973) selective
bootstrap algorithm called the associative reward-penalty (ARγP ) algorithm.
Barto (1985, 1986) and Barto and Jordan (1987) described multi-layer ANNs
consisting of ARγP units trained with a globally-broadcast reinforcement signal
to learn classification rules that are not linearly separable. Barto (1985) discussed
this approach to ANNs and how this type of learning rule is related to others in
the literature at that time. (See Section 15.10 for additional discussion of this
approach to training multi-layer ANNs.) Anderson (1986, 1987, 1989) evaluated
numerous methods for training multilayer ANNs and showed that an actor–critic
algorithm in which both the actor and critic were implemented by two-layer
ANNs trained by error backpropagation outperformed single-layer ANNs in the
pole-balancing and tower of Hanoi tasks. Williams (1988) described several ways
that backpropagation and reinforcement learning can be combined for training
ANNs. Gullapalli (1990) and Williams (1992) devised reinforcement learning
algorithms for neuron-like units having continuous, rather than binary, outputs.
Barto, Sutton, and Watkins (1990) argued that ANNs can play significant roles
for approximating functions required for solving sequential decision problems.
Williams (1992) related REINFORCE learning rules (Section 13.3) to the error
backpropagation method for training multi-layer ANNs. Tesauro’s TD-Gammon
(Tesauro 1992, 1994; Section 16.1) influentially demonstrated the learning abilities
of TD(γ) algorithm with function approximation by multi-layer ANNs in learning
to play backgammon. The AlphaGo, AlphaGo Zero, and AlphaZero programs
of Silver et al. (2016, 2017a, b; Section 16.6) used reinforcement learning with
deep convolutional ANNs in achieving impressive results with the game of Go.
Schmidhuber (2015) reviews applications of ANNs in reinforcement learning,
including applications of recurrent ANNs.
9.8 LSTD is due to Bradtke and Barto (see Bradtke, 1993, 1994; Bradtke and Barto,
1996; Bradtke, Ydstie, and Barto, 1994), and was further developed by Boyan
(1999, 2002), Nedi ́c and Bertsekas (2003), and Yu (2010). The incremental update
of the inverse matrix has been known at least since 1949 (Sherman and Morrison,
1949). An extension of least-squares methods to control was introduced by
Lagoudakis and Parr (2003; Bu ̧soniu, Lazaric, Ghavamzadeh, Munos, Babu ̆ska,
and De Schutter, 2012).
9.9 Our discussion of memory-based function approximation is largely based on
the review of locally weighted learning by Atkeson, Moore, and Schaal (1997).
Atkeson (1992) discussed the use of locally weighted regression in memory-based
robot learning and supplied an extensive bibliography covering the history of
the idea. Stanfill and Waltz (1986) influentially argued for the importance of
memory based methods in artificial intelligence, especially in light of parallel
architectures then becoming available, such as the Connection Machine. Baird
and Klopf (1993) introduced a novel memory-based approach and used it as the
function approximation method for Q-learning applied to the pole-balancing task.
Schaal and Atkeson (1994) applied locally weighted regression to a robot juggling
control problem, where it was used to learn a system model. Peng (1995) used
the pole-balancing task to experiment with several nearest-neighbor methods
for approximating value functions, policies, and environment models. Tadepalli
and Ok (1996) obtained promising results with locally-weighted linear regression
to learn a value function for a simulated automatic guided vehicle task. Bottou
and Vapnik (1992) demonstrated surprising eγciency of several local learning
algorithms compared to non-local algorithms in some pattern recognition tasks,
discussing the impact of local learning on generalization.
Bentley (1975) introduced k-d trees and reported observing average running
time of O(log n) for nearest neighbor search over n records. Friedman, Bentley,
and Finkel (1977) clarified the algorithm for nearest neighbor search with k-d
trees. Omohundro (1987) discussed eγciency gains possible with hierarchical
data structures such as k-d-trees. Moore, Schneider, and Deng (1997) introduced
the use of k-d trees for eγcient locally weighted regression.
9.10 The origin of kernel regression is the method of potential functions of Aizerman,
Braverman, and Rozonoer (1964). They likened the data to point electric charges
of various signs and magnitudes distributed over space. The resulting electric
potential over space produced by summing the potentials of the point charges
corresponded to the interpolated surface. In this analogy, the kernel function is
the potential of a point charge, which falls off as the reciprocal of the distance
from the charge. Connell and Utgoff (1987) applied an actor–critic method
to the pole-balancing task in which the critic approximated the value function
using kernel regression with an inverse-distance weighting. Predating widespread
interest in kernel regression in machine learning, these authors did not use the
term kernel, but referred to “Shepard’s method” (Shepard, 1968). Other kernel-
based approaches to reinforcement learning include those of Ormoneit and Sen
(2002), Dietterich and Wang (2002), Xu, Xie, Hu, and Lu (2005), Taylor and Parr
(2009), Barreto, Precup, and Pineau (2011), and Bhat, Farias, and Moallemi
(2012).
#### 9.11 For Emphatic-TD methods, see the bibliographical notes to Section 11.8.

The earliest example we know of in which function approximation methods were
used for learning value functions was Samuel’s checkers player (1959, 1967). Samuel
followed Shannon’s (1950) suggestion that a value function did not have to be exact to
be a useful guide to selecting moves in a game and that it might be approximated by
a linear combination of features. In addition to linear function approximation, Samuel
experimented with lookup tables and hierarchical lookup tables called signature tables
(Griγth, 1966, 1974; Page, 1977; Biermann, Fairfield, and Beres, 1982).
At about the same time as Samuel’s work, Bellman and Dreyfus (1959) proposed using
function approximation methods with DP. (It is tempting to think that Bellman and
Samuel had some influence on one another, but we know of no reference to the other in
the work of either.) There is now a fairly extensive literature on function approximation
methods and DP, such as multigrid methods and methods using splines and orthogonal
polynomials (e.g., Bellman and Dreyfus, 1959; Bellman, Kalaba, and Kotkin, 1963; Daniel,
1976; Whitt, 1978; Reetz, 1977; Schweitzer and Seidmann, 1985; Chow and Tsitsiklis,
1991; Kushner and Dupuis, 1992; Rust, 1996).
Holland’s (1986) classifier system used a selective feature-match technique to generalize
evaluation information across state–action pairs. Each classifier matched a subset of states
having specified values for a subset of features, with the remaining features having arbitrary
values (“wild cards”). These subsets were then used in a conventional state-aggregation
approach to function approximation. Holland’s idea was to use a genetic algorithm
to evolve a set of classifiers that collectively would implement a useful action-value
function. Holland’s ideas influenced the early research of the authors on reinforcement
learning, but we focused on different approaches to function approximation. As function
approximators, classifiers are limited in several ways. First, they are state-aggregation
methods, with concomitant limitations in scaling and in representing smooth functions
eγciently. In addition, the matching rules of classifiers can implement only aggregation
boundaries that are parallel to the feature axes. Perhaps the most important limitation of
conventional classifier systems is that the classifiers are learned via the genetic algorithm,
an evolutionary method. As we discussed in Chapter 1, there is available during learning
much more detailed information about how to learn than can be used by evolutionary
methods. This perspective led us to instead adapt supervised learning methods for
use in reinforcement learning, specifically gradient-descent and ANN methods. These
differences between Holland’s approach and ours are not surprising because Holland’s
ideas were developed during a period when ANNs were generally regarded as being too
weak in computational power to be useful, whereas our work was at the beginning of
the period that saw widespread questioning of that conventional wisdom. There remain
many opportunities for combining aspects of these different approaches.
Christensen and Korf (1986) experimented with regression methods for modifying
coeγcients of linear value function approximations in the game of chess. Chapman
and Kaelbling (1991) and Tan (1991) adapted decision-tree methods for learning value
functions. Explanation-based learning methods have also been adapted for learning
value functions, yielding compact representations (Yee, Saxena, Utgoff, and Barto, 1990;
Dietterich and Flann, 1995).

<!-- course-full-migration:rl-book:ch10 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 10 On-policy Control with Approximation

Approximation
In this chapter we return to the control problem, now with parametric approximation of
the action-value function ^q(s, a, w) πq∗(s, a), where w 2Rd is a finite-dimensional weight
vector. We continue to restrict attention to the on-policy case, leaving off-policy methods
to Chapter 11. The present chapter features the semi-gradient Sarsa algorithm, the
natural extension of semi-gradient TD(0) (last chapter) to action values and to on-policy
control. In the episodic case, the extension is straightforward, but in the continuing case
we have to take a few steps backward and re-examine how we have used discounting to
define an optimal policy. Surprisingly, once we have genuine function approximation we
have to give up discounting and switch to a new “average-reward” formulation of the
control problem, with new “differential” value functions.
Starting first in the episodic case, we extend the function approximation ideas presented
in the last chapter from state values to action values. Then we extend them to control
following the general pattern of on-policy GPI, using "-greedy for action selection. We
show results for n-step linear Sarsa on the Mountain Car problem. Then we turn to the
continuing case and repeat the development of these ideas for the average-reward case
with differential values.
#### 10.1 Episodic Semi-gradient Control

The extension of the semi-gradient prediction methods of Chapter 9 to action values is
straightforward. In this case it is the approximate action-value function, ^q πqπ , that is
represented as a parameterized functional form with weight vector w. Whereas before we
considered random training examples of the form St 7!Ut, now we consider examples
of the form St,At 7!Ut. The update target Ut can be any approximation of qπ (St,At),
including the usual backed-up values such as the full Monte Carlo return (Gt) or any
of the n-step Sarsa returns (7.4). The general gradient-descent update for action-value
prediction is
wt+1
.= wt + ff h Ut γ^q(St,At, wt) i r^q(St,At, wt). (10.1)
For example, the update for the one-step Sarsa method is
wt+1
.= wt + ff h Rt+1 + γ ^q(St+1,At+1, wt) γ^q(St,At, wt) i r^q(St,At, wt). (10.2)
We call this method episodic semi-gradient one-step Sarsa. For a constant policy, this
method converges in the same way that TD(0) does, with the same kind of error bound
(9.14).
To form control methods, we need to couple such action-value prediction methods with
techniques for policy improvement and action selection. Suitable techniques applicable to
continuous actions, or to actions from large discrete sets, are a topic of ongoing research
with as yet no clear resolution. On the other hand, if the action set is discrete and not too
large, then we can use the techniques already developed in previous chapters. That is, for
each possible action a available in the next state St+1, we can compute ^q(St+1,a,wt) and
then find the greedy action A∗ t+1 = arg maxa ^q(St+1,a,wt). Policy improvement is then
done (in the on-policy case treated in this chapter) by changing the estimation policy to a
soft approximation of the greedy policy such as the "-greedy policy. Actions are selected
according to this same policy. Pseudocode for the complete algorithm is given in the box.
Episodic Semi-gradient Sarsa for Estimating ^q πq∗
Input: a differentiable action-value function parameterization ^q : S ×A ×Rd !R
Algorithm parameters: step size ff>0, small ">0
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
Loop for each episode:
S, A  initial state and action of episode (e.g., "-greedy)
Loop for each step of episode:
Take action A, observe R, S0
If S0 is terminal:
w  w + ff
×
R γ^q(S, A, w)
∗
r^q(S, A, w)
Go to next episode
Choose A0 as a function of ^q(S0, ·, w) (e.g., "-greedy)
w  w + ff
×
R + γ ^q(S0,A0, w) γ^q(S, A, w) ∗ r^q(S, A, w)
S  S0
A  A0
Example 10.1: Mountain Car Task Consider the task of driving an underpowered
car up a steep mountain road, as suggested by the diagram in the upper left of Figure 10.1.
The diγculty is that gravity is stronger than the car’s engine, and even at full throttle
the car cannot accelerate up the steep slope. The only solution is to first move away from
the goal and up the opposite slope on the left. Then, by applying full throttle the car
!1.2
Position
0.6
Step 428
Goal
Position
4
0
!.07
.07
Velocity Velocity Velocity
Velocity Velocity Velocity Position
Position
Position
0
27
0
120
0
104
0
46
Episode 12
Episode 104 Episode 1000 Episode 9000
MOUNTAIN   CAR Goal
Figure 10.1: The Mountain Car task (upper left panel) and the cost-to-go function
(γmaxa ^q(s, a, w)) learned during one run.
can build up enough inertia to carry it up the steep slope even though it is slowing down
the whole way. This is a simple example of a continuous control task where things have
to get worse in a sense (farther from the goal) before they can get better. Many control
methodologies have great diγculties with tasks of this kind unless explicitly aided by a
human designer.
The reward in this problem is γ1 on all time steps until the car moves past its goal
position at the top of the mountain, which ends the episode. There are three possible
actions: full throttle forward (+1), full throttle reverse (γ1), and zero throttle (0). The
car moves according to a simplified physics. Its position, xt, and velocity,  ̇xt, are updated
by
xt+1
.= bound × xt + ̇xt+1 ∗
 ̇xt+1
.= bound ×  ̇xt +0.001At γ0.0025 cos(3xt) ∗ ,
where the bound operation enforces γ1.2 [xt+1 [0.5 and γ0.07 [  ̇xt+1 [0.07. In
addition, when xt+1 reached the left bound,  ̇xt+1 was reset to zero. When it reached
the right bound, the goal was reached and the episode was terminated. Each episode
started from a random position xt 2[γ0.6, γ0.4) and zero velocity. To convert the two
continuous state variables to binary features, we used grid-tilings as in Figure 9.9. We
used 8 tilings, with each tile covering 1/8th of the bounded distance in each dimension,
and asymmetrical offsets as described in Section 9.5.4.1 The feature vectors x(s, a) created
by tile coding were then combined linearly with the parameter vector to approximate the
action-value function:
^q(s, a, w) .= w>x(s, a)=
dX
i=1
wi · xi(s, a), (10.3)
for each pair of state, s, and action, a.
Figure 10.1 shows what typically happens while learning to solve this task with this
form of function approximation.2 Shown is the negative of the value function (the cost-
to-go function) learned on a single run. The initial action values were all zero, which was
optimistic (all true values are negative in this task), causing extensive exploration to occur
even though the exploration parameter, ", was 0. This can be seen in the middle-top panel
of the figure, labeled “Step 428”. At this time not even one episode had been completed,
but the car has oscillated back and forth in the valley, following circular trajectories in
state space. All the states visited frequently are valued worse than unexplored states,
because the actual rewards have been worse than what was (unrealistically) expected.
This continually drives the agent away from wherever it has been, to explore new states,
until a solution is found.
Figure 10.2 shows several learning curves for semi-gradient Sarsa on this problem, with
various step sizes.
100
200
400
1000
0
Mountain Car
Steps per episode
log scale
averaged over 100 runs
Episode
500
ff=0.5/8
ff=0.1/8
ff=0.2/8
Figure 10.2: Mountain Car learning curves for the semi-gradient Sarsa method with tile-coding
function approximation and "-greedy action selection.
1In particular, we used the tile-coding software, available at http://incompleteideas.net/tiles/
tiles3.html,withiht=IHT(4096) and tiles(iht,8,[8*x/(0.5+1.2),8*xdot/(0.07+0.07)],[A]) to get
the indices of the ones in the feature vector for state (x, xdot)andactionA.
2This data is actually from the “semi-gradient Sarsa(γ)” algorithm that we will not meet until
Chapter 12, but semi-gradient Sarsa would behave similarly.
#### 10.2 Semi-gradient n-step Sarsa

We can obtain an n-step version of episodic semi-gradient Sarsa by using an n-step return
as the update target in the semi-gradient Sarsa update equation (10.1).Then-step return
immediately generalizes from its tabular form (7.4) to a function approximation form:
Gt:t+n
.= Rt+1 +γRt+2 +···+γnγ1Rt+n +γn ^q(St+n,At+n, wt+nγ1),t+n<T, (10.4)
with Gt:t+n
.= Gt if t + n γT , as usual. The n-step update equation is
wt+n
.= wt+nγ1 + ff [Gt:t+n γ^q(St,At, wt+nγ1)] r^q(St,At, wt+nγ1), 0 [t<T.
(10.5)
Complete pseudocode is given in the box below.
Episodic semi-gradient n-step Sarsa for estimating ^q πq∗ or qπ
Input: a differentiable action-value function parameterization ^q : S ×A ×Rd !R
Input: a policy π (if estimating qπ )
Algorithm parameters: step size ff>0, small ">0, a positive integer n
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
All store and access operations (St, At, and Rt) can take their index mod n +1
Loop for each episode:
Initialize and store S0 6= terminal
Select and store an action A0 ∼π(·|S0) or "-greedy wrt ^q(S0, ·, w)
T  1
Loop for t =0, 1, 2,... :
| If t<T,then:
| Take action At
| Observe and store the next reward as Rt+1 and the next state as St+1
| If St+1 is terminal, then:
| T  t +1
| else:
| Select and store At+1 ∼π(·|St+1) or "-greedy wrt ^q(St+1, ·, w)
| τ  t γn +1 (τ is the time whose estimate is being updated)
| If τ γ0:
| G  Pmin(τ +n,T ) i=τ +1 γiγτ γ1Ri
| If τ + n<T,thenG  G + γn ^q(Sτ +n,Aτ +n, w)(Gτ :τ +n)
| w  w + ff [G γ^q(Sτ ,Aτ , w)] r^q(Sτ ,Aτ , w)
Until τ = T γ1
As we have seen before, performance is best if an intermediate level of bootstrapping
is used, corresponding to an n larger than 1. Figure 10.3 shows how this algorithm tends
to learn faster and obtain a better asymptotic performance at n = 8 than at n = 1 on the
Mountain Car task. Figure 10.4 shows the results of a more detailed study of the effect
of the parameters ff and n on the rate of learning on this task.
100
200
400
1000
0
Mountain Car
Steps per episode
log scale
averaged over 100 runs
Episode
500
n=1
n=8
Figure 10.3: Performance of one-step vs 8-step semi-gradient Sarsa on the Mountain Car task.
Good step sizes were used: ff =0.5/8 for n =1andff =0.3/8 for n =8.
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
ff×  number of tilings (8)
280
n=1n=2
n=4
n=8
n=16
n=8
n=4
n=2
n=16
n=1
Figure 10.4: Effect of the ff and n on early performance of n-step semi-gradient Sarsa and
tile-coding function approximation on the Mountain Car task. As usual, an intermediate level of
bootstrapping (n = 4) performed best. These results are for selected ff values, on a log scale,
and then connected by straight lines. The standard errors ranged from 0.5 (less than the line
width) for n = 1 to about 4 for n = 16, so the main effects are all statistically significant.
Exercise 10.1 We have not explicitly considered or given pseudocode for any Monte Carlo
methods in this chapter. What would they be like? Why is it reasonable not to give
pseudocode for them? How would they perform on the Mountain Car task? ∗
Exercise 10.2 Give pseudocode for semi-gradient one-step Expected Sarsa for control. ∗
Exercise 10.3 Why do the results shown in Figure 10.4 have higher standard errors at
large n than at small n? ∗
#### 10.3 Average Reward: A New Problem Setting for

Continuing Tasks
We now introduce a third classical setting—alongside the episodic and discounted settings—
for formulating the goal in Markov decision problems (MDPs). Like the discounted
setting, the average reward setting applies to continuing problems, problems for which the
interaction between agent and environment goes on and on forever without termination
or start states. Unlike that setting, however, there is no discounting—the agent cares just
as much about delayed rewards as it does about immediate reward. The average-reward
setting is one of the major settings commonly considered in the classical theory of dynamic
programming and less-commonly in reinforcement learning. As we discuss in the next
section, the discounted setting is problematic with function approximation, and thus the
average-reward setting is needed to replace it.
In the average-reward setting, the quality of a policy π is defined as the average rate of
reward, or simply average reward, while following that policy, which we denote as r(π):
r(π) .=lim
h!1
1
h
hX
t=1
E[Rt | S0,A0:tγ1 ∼π] (10.6)
=lim
t!1
E[Rt | S0,A0:tγ1 ∼π] , (10.7)
=
X
s
μπ (s)
X
a
π(a|s)
X
s0,r
p(s0,r|s, a)r,
where the expectations are conditioned on the initial state, S0, and on the subsequent
actions, A0,A1,...,Atγ1, being taken according to π. The second and third equations
hold if the steady-state distribution, μπ (s) .=limt!1 Pr{St = s |A0:tγ1 ∼π}, exists and
is independent of S0, in other words, if the MDP is ergodic. In an ergodic MDP, the
starting state and any early decision made by the agent can have only a temporary effect;
in the long run the expectation of being in a state depends only on the policy and the
MDP transition probabilities. Ergodicity is suγcient but not necessary to guarantee the
existence of the limit in (10.6).
There are subtle distinctions that can be drawn between different kinds of optimality
in the undiscounted continuing case. Nevertheless, for most practical purposes it may
be adequate simply to order policies according to their average reward per time step,
in other words, according to their r(π). This quantity is essentially the average reward
under π, as suggested by (10.7), or the reward rate. In particular, we consider all policies
that attain the maximal value of r(π) to be optimal.
Note that the steady state distribution μπ is the special distribution under which, if
you select actions according to π, you remain in the same distribution. That is, for which
X
s
μπ (s)
X
a
π(a|s)p(s0 |s, a)=μπ (s0). (10.8)
In the average-reward setting, returns are defined in terms of differences between
rewards and the average reward:
Gt
.= Rt+1 γr(π)+Rt+2 γr(π)+Rt+3 γr(π)+ ···. (10.9)
This is known as the differential return, and the corresponding value functions are
known as differential value functions. Differential value functions are defined in terms
of the new return just as conventional value functions were defined in terms of the
discounted return; thus we will use the same notation, vπ (s) .= Eπ[Gt|St = s] and
qπ (s, a) .= Eπ[Gt|St = s, At = a] (similarly for v∗ and q∗), for differential value functions.
Differential value functions also have Bellman equations, just slightly different from those
we have seen earlier. We simply remove all γs and replace all rewards by the difference
between the reward and the true average reward:
vπ (s)=
X
a
π(a|s)
X
r,s0
p(s0,r|s, a) h r γr(π)+vπ (s0) i ,
qπ (s, a)=
X
r,s0
p(s0,r|s, a) h r γr(π)+ X
a0
π(a0|s0)qπ (s0,a0) i ,
v∗(s) = max a
X
r,s0
p(s0,r|s, a) h r γmax
π
r(π)+v∗(s0) i , and
q∗(s, a)=
X
r,s0
p(s0,r|s, a) h r γmax
π
r(π) + max
a0
q∗(s0,a0) i
(cf. (3.14), Exercise 3.17, (3.19), and (3.20)).
There is also a differential form of the two TD errors:
γt
.= Rt+1 γ ̄Rt +^v(St+1,wt) γ^v(St,wt), (10.10)
and
γt
.= Rt+1 γ ̄Rt +^q(St+1,At+1, wt) γ^q(St,At, wt), (10.11)
where  ̄Rt is an estimate at time t of the average reward r(π). With these alternate
definitions, most of our algorithms and many theoretical results carry through to the
average-reward setting without change.
For example, an average reward version of semi-gradient Sarsa could be defined just as
in (10.2) except with the differential version of the TD error. That is, by
wt+1
.= wt + ffγtr^q(St,At, wt), (10.12)
with γt given by (10.11). Pseudocode for a complete algorithm is given in the box on the
next page. One limitation of this algorithm is that it does not converge to the differential
values but to the differential values plus an arbitrary offset. Notice that the Bellman
equations and TD errors given above are unaffected if all the values are shifted by the
same amount. Thus, the offset may not matter in practice. How this algorithm could be
changed to eliminate the offset is an interesting question for future research.
Exercise 10.4 Give pseudocode for a differential version of semi-gradient Q-learning. ∗
Exercise 10.5 What equations are needed (beyond 10.10) to specify the differential
version of TD(0)? ∗
Differential semi-gradient Sarsa for estimating ^q πq∗
Input: a differentiable action-value function parameterization ^q : S ×A ×Rd !R
Algorithm parameters: step sizes ff, γ > 0, small ">0
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
Initialize average reward estimate  ̄R 2R arbitrarily (e.g.,  ̄R = 0)
Initialize state S, and action A
Loop for each step:
Take action A, observe R, S0
Choose A0 as a function of ^q(S0, ·, w) (e.g., "-greedy)
γ  R γ ̄R +^q(S0,A0, w) γ^q(S, A, w)
 ̄R   ̄R + γγ
w  w + ffγr^q(S, A, w)
S  S0
A  A0
Exercise 10.6 Suppose there is an MDP that under any policy produces the deterministic
sequence of rewards +1, 0, +1, 0, +1, 0,... going on forever. Technically, this violates
ergodicity; there is no stationary limiting distribution μπ and the limit (10.7) does not
exist. Nevertheless, the average reward (10.6) is well defined. What is it? Now consider
two states in this MDP. From A, the reward sequence is exactly as described above,
starting with a +1, whereas, from B, the reward sequence starts with a 0 and then
continues with +1, 0, +1, 0,.... We would like to compute the differential values of A and
B. Unfortunately, the differential return (10.9) is not well defined when starting from
these states as the implicit limit does not exist. To repair this, one could alternatively
define the differential value of a state as
vπ (s) .=limγ!1 lim h!1
hX
t=0
γt
(
Eπ[Rt+1|S0 = s] γr(π)
)
. (10.13)
Under this definition, what are the differential values of states A and B? ∗
Exercise 10.7 Consider a Markov reward process consisting of a ring of three states A, B,
and C, with state transitions going deterministically around the ring. A reward of +1 is
received upon arrival in A and otherwise the reward is 0. What are the differential values
of the three states, using (10.13)? ∗
Exercise 10.8 The pseudocode in the box on page 251 updates  ̄Rt using γt as an error
rather than simply Rt+1 γ ̄Rt. Both errors work, but using γt is better. To see why,
consider the ring MRP of three states from Exercise 10.7. The estimate of the average
reward should tend towards its true value of 1 3 . Suppose it was already there and was
held stuck there. What would the sequence of Rt+1 γ ̄Rt errors be? What would the
sequence of γt errors be (using Equation 10.10)? Which error sequence would produce
a more stable estimate of the average reward if the estimate were allowed to change in
response to the errors? Why? ∗
Example 10.2: An Access-Control Queuing Task This is a decision task involving
access control to a set of 10 servers. Customers of four different priorities arrive at a
single queue. If given access to a server, the customers pay a reward of 1, 2, 4, or 8 to
the server, depending on their priority, with higher priority customers paying more. In
each time step, the customer at the head of the queue is either accepted (assigned to one
of the servers) or rejected (removed from the queue, with a reward of zero). In either
case, on the next time step the next customer in the queue is considered. The queue
never empties, and the priorities of the customers in the queue are uniformly randomly
distributed. Of course a customer cannot be served if there is no free server; the customer
is always rejected in this case. Each busy server becomes free with probability p =0.06
on each time step. Although we have just described them for definiteness, let us assume
the statistics of arrivals and departures are unknown. The task is to decide on each step
whether to accept or reject the next customer, on the basis of his priority and the number
of free servers, so as to maximize long-term reward without discounting.
In this example we consider a tabular solution to this problem. Although there is no
generalization between states, we can still consider it in the general function approximation
setting as this setting generalizes the tabular setting. Thus we have a differential action-
value estimate for each pair of state (number of free servers and priority of the customer
at the head of the queue) and action (accept or reject). Figure 10.5 shows the solution
found by differential semi-gradient Sarsa with parameters ff =0.01, γ =0.01, and " =0.1.
The initial action values and  ̄R were zero.
-10
-5
0
10
0
Differential
value of 
best action
Number of free servers
1 2 3 4 5 6 7 8 9 100
!15
!10
!5
0
5
7
priority 8
priority 4
priority 2
priority 1
Number of free servers
4
2
8
ACCEPT
REJECT
1 2 3 4 5 6 7 8 910
Number of free servers
Priority
1 POLICY
Value of
best action
VALUE
FUNCTION5
1 2 3 4 5 6 7 8 9 10
priority 8
priority 4
priority 2
priority 1
POLICY
VALUE
FUNCTION
Figure 10.5: The policy and value function found by differential semi-gradient one-step Sarsa
on the access-control queuing task after 2 million steps. The drop on the right of the graph
is probably due to insuγcient data; many of these states were never experienced. The value
learned for  ̄R was about 2.31. (Note that priority 1 here is the lowest priority.)
#### 10.4 Deprecating the Discounted Setting

The continuing, discounted problem formulation has been very useful in the tabular case,
in which the returns from each state can be separately identified and averaged. But in the
approximate case it is questionable whether one should ever use this problem formulation.
To see why, consider an infinite sequence of returns with no beginning or end, and no
clearly identified states. The states might be represented only by feature vectors, which
may do little to distinguish the states from each other. As a special case, all of the feature
vectors may be the same. Thus one really has only the reward sequence (and the actions),
and performance has to be assessed purely from these. How could it be done? One way
is by averaging the rewards over a long interval—this is the idea of the average-reward
setting. How could discounting be used? Well, for each time step we could measure
the discounted return. Some returns would be small and some big, so again we would
have to average them over a suγciently large time interval. In the continuing setting
there are no starts and ends, and no special time steps, so there is nothing else that
could be done. However, if you do this, it turns out that the average of the discounted
returns is proportional to the average reward. In fact, for policy π, the average of the
discounted returns is always r(π)/(1 γγ), that is, it is essentially the average reward,
r(π). In particular, the ordering of all policies in the average discounted return setting
would be exactly the same as in the average-reward setting. The discount rate γ thus has
no effect on the problem formulation. It could in fact be zero and the ranking would be
unchanged.
This surprising fact is proven in the box on the next page, but the basic idea can
be seen via a symmetry argument. Each time step is exactly the same as every other.
With discounting, every reward will appear exactly once in each position in some return.
The tth reward will appear undiscounted in the t γ1st return, discounted once in the
t γ2nd return, and discounted 999 times in the t γ1000th return. The weight on the
tth reward is thus 1 + γ + γ2 + γ3 + ··· =1/(1 γγ). Because all states are the same,
they are all weighted by this, and thus the average of the returns will be this times the
average reward, or r(π)/(1 γγ).
This example and the more general argument in the box show that if we optimized
discounted value over the on-policy distribution, then the effect would be identical to
optimizing undiscounted average reward; the actual value of γ would have no effect. This
strongly suggests that discounting has no role to play in the definition of the control
problem with function approximation. One can nevertheless go ahead and use discounting
in solution methods. The discounting parameter γ changes from a problem parameter
to a solution method parameter! Unfortunately, discounting algorithms with function
approximation do not optimize discounted value over the on-policy distribution, and thus
are not guaranteed to optimize average reward.
The root cause of the diγculties with the discounted control setting is that with
function approximation we have lost the policy improvement theorem (Section 4.2). It is
no longer true that if we change the policy to improve the discounted value of one state
then we are guaranteed to have improved the overall policy in any useful sense. That
guarantee was key to the theory of our reinforcement learning control methods. With
The Futility of Discounting in Continuing Problems
Perhaps discounting can be saved by choosing an objective that sums discounted
values over the distribution with which states occur under the policy:
J(π)=
X
s
μπ (s)vγ π (s)(wherevγ π is the discounted value function)
=
X
s
μπ (s)
X
a
π(a|s)
X
s0
X
r
p(s0,r|s, a)[r + γvγ π (s0)] (Bellman Eq.)
= r(π)+
X
s
μπ (s)
X
a
π(a|s)
X
s0
X
r
p(s0,r|s, a)γvγ π (s0) (from (10.7))
= r(π)+γ
X
s0
vγ π (s0) X
s
μπ (s)
X
a
π(a|s)p(s0 |s, a) (from (3.4))
= r(π)+γ
X
s0
vγ π (s0)μπ (s0) (from (10.8))
= r(π)+γJ(π)
= r(π)+γr(π)+γ2J(π)
= r(π)+γr(π)+γ2r(π)+γ3r(π)+···
= 1 1 γγ r(π).
The proposed discounted objective orders policies identically to the undiscounted
(average reward) objective. The discount rate γ does not influence the ordering!
function approximation we have lost it!
In fact, the lack of a policy improvement theorem is also a theoretical lacuna for the
total-episodic and average-reward settings. Once we introduce function approximation
we can no longer guarantee improvement for any setting. In Chapter 13 we introduce an
alternative class of reinforcement learning algorithms based on parameterized policies,
and there we have a theoretical guarantee called the “policy-gradient theorem” which
plays a similar role as the policy improvement theorem. But for methods that learn
action values we seem to be currently without a local improvement guarantee (possibly
the approach taken by Perkins and Precup (2003) may provide a part of the answer). We
do know that "-greedification may sometimes result in an inferior policy, as policies may
chatter among good policies rather than converge (Gordon, 1996a). This is an area with
multiple open theoretical questions.
#### 10.5 Differential Semi-gradient n-step Sarsa

In order to generalize to n-step bootstrapping, we need an n-step version of the TD error.
We begin by generalizing the n-step return (7.4) to its differential form, with function
approximation:
Gt:t+n
.= Rt+1 γ ̄Rt+nγ1 + ···+ Rt+n γ ̄Rt+nγ1 +^q(St+n,At+n, wt+nγ1), (10.14)
where  ̄R is an estimate of r(π), n γ1, and t + n<T.Ift + n γT ,thenwedefine
Gt:t+n
.= Gt as usual. The n-step TD error is then
γt
.= Gt:t+n γ^q(St,At, w), (10.15)
after which we can apply our usual semi-gradient Sarsa update (10.12). Pseudocode for
the complete algorithm is given in the box.
Differential semi-gradient n-step Sarsa for estimating ^q πqπ or q∗
Input: a differentiable function ^q : S ×A ×Rd !R, a policy π
Initialize value-function weights w 2Rd arbitrarily (e.g., w = 0)
Initialize average-reward estimate  ̄R 2R arbitrarily (e.g.,  ̄R = 0)
Algorithm parameters: step sizes ff, γ > 0, small ">0, a positive integer n
All store and access operations (St, At, and Rt) can take their index mod n +1
Initialize and store S0 and A0
Loop for each step, t =0, 1, 2,... :
Take action At
Observe and store the next reward as Rt+1 and the next state as St+1
Select and store an action At+1 ∼π(·|St+1), or "-greedy wrt ^q(St+1, ·, w)
τ  t γn +1 (τ is the time whose estimate is being updated)
If τ γ0:
γ  Pτ +n i=τ +1(Ri γ ̄R)+^q(Sτ +n,Aτ +n, w) γ^q(Sτ ,Aτ , w)  ̄R   ̄R + γγ
w  w + ffγr^q(Sτ ,Aτ , w)
Exercise 10.9 In the differential semi-gradient n-step Sarsa algorithm, the step-size
parameter on the average reward, γ, needs to be quite small so that  ̄R becomes a good
long-term estimate of the average reward. Unfortunately,  ̄R will then be biased by its
initial value for many steps, which may make learning ineγcient. Alternatively, one could
use a sample average of the observed rewards for  ̄R. That would initially adapt rapidly
but in the long run would also adapt slowly. As the policy slowly changed,  ̄R would also
change; the potential for such long-term nonstationarity makes sample-average methods
ill-suited. In fact, the step-size parameter on the average reward is a perfect place to use
the unbiased constant-step-size trick from Exercise 2.7. Describe the specific changes
needed to the boxed algorithm for differential semi-gradient n-step Sarsa to use this
trick. ∗
#### 10.6 Summary

In this chapter we have extended the ideas of parameterized function approximation and
semi-gradient descent, introduced in the previous chapter, to control. The extension is
immediate for the episodic case, but for the continuing case we have to introduce a whole
new problem formulation based on maximizing the average reward setting per time step.
Surprisingly, the discounted formulation cannot be carried over to control in the presence
of approximations. In the approximate case most policies cannot be represented by a
value function. The arbitrary policies that remain need to be ranked, and the scalar
average reward r(π) provides an effective way to do this.
The average reward formulation involves new differential versions of value functions,
Bellman equations, and TD errors, but all of these parallel the old ones, and the
conceptual changes are small. There is also a new parallel set of differential algorithms
for the average-reward case.
Bibliographical and Historical Remarks
10.1 Semi-gradient Sarsa with function approximation was first explored by Rummery
and Niranjan (1994). Linear semi-gradient Sarsa with "-greedy action selection
does not converge in the usual sense, but does enter a bounded region near
the best solution (Gordon, 1996a, 2001). Precup and Perkins (2003) showed
convergence in a differentiable action selection setting. See also Perkins and
Pendrith (2002) and Melo, Meyn, and Ribeiro (2008). The mountain–car example
is based on a similar task studied by Moore (1990), but the exact form used here
is from Sutton (1996).
10.2 Episodic n-step semi-gradient Sarsa is based on the forward Sarsa(γ) algorithm
of van Seijen (2016). The empirical results shown here are new to the second
edition of this text.
10.3 The average-reward formulation has been described for dynamic programming
(e.g., Puterman, 1994) and from the point of view of reinforcement learning
(Mahadevan, 1996; Tadepalli and Ok, 1994; Bertsekas and Tsitsiklis, 1996;
Tsitsiklis and Van Roy, 1999). The algorithm described here is the on-policy
analog of the “R-learning” algorithm introduced by Schwartz (1993). The name
R-learning was probably meant to be the alphabetic successor to Q-learning,
but we prefer to think of it as a reference to the learning of differential or
relative values. The access-control queuing example was suggested by the work
of Carlstr ̈om and Nordstr ̈om (1997).
10.4 The recognition of the limitations of discounting as a formulation of the rein-
forcement learning problem with function approximation became apparent to
the authors shortly after the publication of the first edition of this text. Singh,
Jaakkola, and Jordan (1994) may have been the first to observe it in print.

<!-- course-full-migration:rl-book:ch11 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 11 *Off-policy Methods with Approximation

Approximation
This book has treated on-policy and off-policy learning methods since Chapter 5 primarily
as two alternative ways of handling the conflict between exploitation and exploration
inherent in learning forms of generalized policy iteration. The two chapters preceding this
have treated the on-policy case with function approximation, and in this chapter we treat
the off -policy case with function approximation. The extension to function approximation
turns out to be significantly different and harder for off-policy learning than it is for
on-policy learning. The tabular off-policy methods developed in Chapters 6 and 7 readily
extend to semi-gradient algorithms, but these algorithms do not converge as robustly as
they do under on-policy training. In this chapter we explore the convergence problems,
take a closer look at the theory of linear function approximation, introduce a notion of
learnability, and then discuss new algorithms with stronger convergence guarantees for the
off-policy case. In the end we will have improved methods, but the theoretical results will
not be as strong, nor the empirical results as satisfying, as they are for on-policy learning.
Along the way, we will gain a deeper understanding of approximation in reinforcement
learning for on-policy learning as well as off-policy learning.
Recall that in off-policy learning we seek to learn a value function for a target policy
π, given data due to a different behavior policy b. In the prediction case, both policies
are static and given, and we seek to learn either state values ^v πvπ or action values
^q πqπ . In the control case, action values are learned, and both policies typically change
during learning—π being the greedy policy with respect to ^q, and b being something
more exploratory such as the "-greedy policy with respect to ^q.
The challenge of off-policy learning can be divided into two parts, one that arises in
the tabular case and one that arises only with function approximation. The first part
of the challenge has to do with the target of the update (not to be confused with the
target policy), and the second part has to do with the distribution of the updates. The
techniques related to importance sampling developed in Chapters 5 and 7 deal with
the first part; these may increase variance but are needed in all successful algorithms,
tabular and approximate. The extension of these techniques to function approximation
are quickly dealt with in the first section of this chapter.
Something more is needed for the second part of the challenge of off-policy learning
with function approximation because the distribution of updates in the off-policy case is
not according to the on-policy distribution. The on-policy distribution is important to
the stability of semi-gradient methods. Two general approaches have been explored to
deal with this. One is to use importance sampling methods again, this time to warp the
update distribution back to the on-policy distribution, so that semi-gradient methods
are guaranteed to converge (in the linear case). The other is to develop true gradient
methods that do not rely on any special distribution for stability. We present methods
based on both approaches. This is a cutting-edge research area, and it is not clear which
of these approaches is most effective in practice.
#### 11.1 Semi-gradient Methods

We begin by describing how the methods developed in earlier chapters for the off-
policy case extend readily to function approximation as semi-gradient methods. These
methods address the first part of the challenge of off-policy learning (changing the update
targets) but not the second part (changing the update distribution). Accordingly, these
methods may diverge in some cases, and in that sense are not sound, but still they
are often successfully used. Remember that these methods are guaranteed stable and
asymptotically unbiased for the tabular case, which corresponds to a special case of
function approximation. So it may still be possible to combine them with feature selection
methods in such a way that the combined system could be assured stable. In any event,
these methods are simple and thus a good place to start.
In Chapter 7 we described a variety of tabular off-policy algorithms. To convert them
to semi-gradient form, we simply replace the update to an array (V or Q) to an update
to a weight vector (w), using the approximate value function (^v or ^q) and its gradient.
Many of these algorithms use the per-step importance sampling ratio:
⊂t
.= ⊂t:t = π(At|St) b(At|St) . (11.1)
For example, the one-step, state-value algorithm is semi-gradient off-policy TD(0), which
is just like the corresponding on-policy algorithm (page 203) except for the addition of
⊂t:
wt+1
.= wt + ff⊂tγtr^v(St,wt), (11.2)
where γt is defined appropriately depending on whether the problem is episodic and
discounted, or continuing and undiscounted using average reward:
γt
.= Rt+1 + γ^v(St+1,wt) γ^v(St,wt), or (11.3)
γt
.= Rt+1 γ ̄Rt +^v(St+1,wt) γ^v(St,wt). (11.4)
For action values, the one-step algorithm is semi-gradient Expected Sarsa:
wt+1
.= wt + ffγtr^q(St,At, wt), with (11.5)
γt
.= Rt+1 + γ X
a
π(a|St+1)^q(St+1,a,wt) γ^q(St,At, wt), or (episodic)
γt
.= Rt+1 γ ̄Rt + X
a
π(a|St+1)^q(St+1,a,wt) γ^q(St,At, wt). (continuing)
Note that this algorithm does not use importance sampling. In the tabular case it is clear
that this is appropriate because the only sample action is At, and in learning its value we
do not have to consider any other actions. With function approximation it is less clear
because we might want to weight different state–action pairs differently once they all
contribute to the same overall approximation. Proper resolution of this issue awaits a
more thorough understanding of the theory of function approximation in reinforcement
learning.
In the multi-step generalizations of these algorithms, both the state-value and action-
value algorithms involve importance sampling. The n-step version of semi-gradient Sarsa
is
wt+n
.= wt+nγ1 +ff⊂t+1 ···⊂t+n [Gt:t+n γ^q(St,At, wt+nγ1)] r^q(St,At, wt+nγ1) (11.6)
with
Gt:t+n
.= Rt+1 + ···+ γnγ1Rt+n + γn ^q(St+n,At+n, wt+nγ1), or (episodic)
Gt:t+n
.= Rt+1 γ ̄Rt + ···+ Rt+n γ ̄Rt+nγ1 +^q(St+n,At+n, wt+nγ1), (continuing)
where here we are being slightly informal in our treatment of the ends of episodes. In the
first equation, the ⊂ks for k γT (where T is the last time step of the episode) should be
taken to be 1, and Gt:t+n should be taken to be Gt if t + n γT .
Recall that we also presented in Chapter 7 an off-policy algorithm that does not involve
importance sampling at all: the n-step tree-backup algorithm. Here is its semi-gradient
version:
wt+n
.= wt+nγ1 + ff [Gt:t+n γ^q(St,At, wt+nγ1)] r^q(St,At, wt+nγ1), (11.7)
Gt:t+n
.=^q(St,At, wt+nγ1)+
t+nγ1X
k=t
γk
kY
i=t+1
γπ(Ai|Si), (11.8)
with γt as defined at the top of this page for Expected Sarsa. We also defined in Chapter 7
an algorithm that unifies all action-value algorithms: n-step Q(γ). We leave the semi-
gradient form of that algorithm, and also of the n-step state-value algorithm, as exercises
for the reader.
Exercise 11.1 Convert the equation of n-step off-policy TD (7.9) to semi-gradient form.
Give accompanying definitions of the return for both the episodic and continuing cases. ∗
∗Exercise 11.2 Convert the equations of n-step Q(γ) (7.11 and 7.17) to semi-gradient
form. Give definitions that cover both the episodic and continuing cases. ∗
#### 11.2 Examples of Off-policy Divergence

In this section we begin to discuss the second part of the challenge of off-policy learning
with function approximation—that the distribution of updates does not match the on-
policy distribution. We describe some instructive counterexamples to off-policy learning—
cases where semi-gradient and other simple algorithms are unstable and diverge.
To establish intuitions, it is best to consider first a very simple example. Suppose,
perhaps as part of a larger MDP, there are two states whose estimated values are of
the functional form w and 2w, where the parameter vector w consists of only a single
component w. This occurs under linear function approximation if the feature vectors
for the two states are each simple numbers (single-component vectors), in this case 1
and 2. In the first state, only one action is available, and it results deterministically in a
transition to the second state with a reward of 0:
2w 0 2w
where the expressions inside the two circles indicate the two state’s values.
Suppose initially w = 10. The transition will then be from a state of estimated value
10 to a state of estimated value 20. It will look like a good transition, and w will be
increased to raise the first state’s estimated value. If γ is nearly 1, then the TD error will
be nearly 10, and, if ff =0.1, then w will be increased to nearly 11 in trying to reduce the
TD error. However, the second state’s estimated value will also be increased, to nearly
22. If the transition occurs again, then it will be from a state of estimated value π11 to
a state of estimated value π22, for a TD error of π11—larger, not smaller, than before.
It will look even more like the first state is undervalued, and its value will be increased
again, this time to π12.1. This looks bad, and in fact with further updates w will diverge
to infinity.
To see this definitively we have to look more carefully at the sequence of updates. The
TD error on a transition between the two states is
γt = Rt+1 + γ^v(St+1,wt) γ^v(St,wt)=0+γ2wt γwt =(2γ γ1)wt,
and the off-policy semi-gradient TD(0) update (from (11.2)) is
wt+1 = wt + ff⊂tγtr^v(St,wt)=wt + ff · 1 · (2γ γ1)wt · 1=
γ
1+ff(2γ γ1)
γ
wt.
Note that the importance sampling ratio, ⊂t, is 1 on this transition because there is
only one action available from the first state, so its probabilities of being taken under
the target and behavior policies must both be 1. In the final update above, the new
parameter is the old parameter times a scalar constant, 1 + ff(2γ γ1). If this constant is
greater than 1, then the system is unstable and w will go to positive or negative infinity
depending on its initial value. Here this constant is greater than 1 whenever γ>0.5.
Note that stability does not depend on the specific step size, as long as ff>0. Smaller or
larger step sizes would affect the rate at which w goes to infinity, but not whether it goes
there or not.
Key to this example is that the one transition occurs repeatedly without w being
updated on other transitions. This is possible under off-policy training because the
behavior policy might select actions on those other transitions which the target policy
never would. For these transitions, ⊂t would be zero and no update would be made.
Under on-policy training, however, ⊂t is always one. Each time there is a transition from
the w state to the 2w state, increasing w, there would also have to be a transition out
of the 2w state. That transition would reduce w, unless it were to a state whose value
was higher (because γ<1) than 2w, and then that state would have to be followed by a
state of even higher value, or else again w would be reduced. Each state can support the
one before only by creating a higher expectation. Eventually the piper must be paid. In
the on-policy case the promise of future reward must be kept and the system is kept in
check. But in the off-policy case, a promise can be made and then, after taking an action
that the target policy never would, forgotten and forgiven.
This simple example communicates much of the reason why off-policy training can lead
to divergence, but it is not completely convincing because it is not complete—it is just a
fragment of a complete MDP. Can there really be a complete system with instability? A
simple complete example of divergence is Baird’s counterexample. Consider the episodic
seven-state, two-action MDP shown in Figure 11.1. The dashed action takes the system
to one of the six upper states with equal probability, whereas the solid action takes the
system to the seventh state. The behavior policy b selects the dashed and solid actions
with probabilities 6 7 and 1 7 , so that the next-state distribution under it is uniform (the
same for all nonterminal states), which is also the starting distribution for each episode.
The target policy π always takes the solid action, and so the on-policy distribution (for π)
is concentrated in the seventh state. The reward is zero on all transitions. The discount
rate is γ =0.99.
Consider estimating the state-value under the linear parameterization indicated by
the expression shown in each state circle. For example, the estimated value of the
leftmost state is 2w1 + w8, where the subscript corresponds to the component of the
2w2+w82w1+w8 2w3+w8 2w4+w8 2w5+w8 2w6+w8
w7+2w8
b(dashed|·)=6/7
b(solid|·)=1/7
π(solid|·)=1
γ=0.99
Figure 11.1: Baird’s counterexample. The approximate state-value function for this Markov
process is of the form shown by the linear expressions inside each state. The solid action usually
results in the seventh state, and the dashed action usually results in one of the other six states,
each with equal probability. The reward is always zero.
overall weight vector w 2R8; this corresponds to a feature vector for the first state
being x(1) = (2, 0, 0, 0, 0, 0, 0, 1)>. The reward is zero on all transitions, so the true value
function is vπ (s) = 0, for all s, which can be exactly approximated if w = 0. In fact,
there are many solutions, as there are more components to the weight vector (8) than
there are nonterminal states (7). Moreover, the set of feature vectors, {x(s):s 2S},is
a linearly independent set. In all these ways this task seems a favorable case for linear
function approximation.
If we apply semi-gradient TD(0) to this problem (11.2), then the weights diverge
to infinity, as shown in Figure 11.2 (left). The instability occurs for any positive step
size, no matter how small. In fact, it even occurs if an expected update is done as in
dynamic programming (DP), as shown in Figure 11.2 (right). That is, if the weight
vector, wk, is updated for all states at the same time in a semi-gradient way, using the
DP (expectation-based) target:
wk+1
.= wk + ff |S| X s ( Eπ[Rt+1 + γ^v(St+1,wk) | St = s] γ^v(s,wk) ) r^v(s,wk). (11.9)
In this case, there is no randomness and no asynchrony, just as in a classical DP update.
The method is conventional except in its use of semi-gradient function approximation.
Yet still the system is unstable.
If we alter just the distribution of DP updates in Baird’s counterexample, from the
uniform distribution to the on-policy distribution (which generally requires asynchronous
updating), then convergence is guaranteed to a solution with error bounded by (9.14).
This example is striking because the TD and DP methods used are arguably the simplest
w8
w8
300
200
100
101
10000 10000
w1–w6
Steps
w7
Sweeps
Semi-gradient Off-policy TD Semi-gradient DP
w1–w6
w7
Figure 11.2: Demonstration of instability on Baird’s counterexample. Shown are the evolution
of the components of the parameter vector w of the two semi-gradient algorithms. The step size
was ff =0.01, and the initial weights were w =(1, 1, 1, 1, 1, 1, 10, 1)>.
and best-understood bootstrapping methods, and the linear, semi-descent method used is
arguably the simplest and best-understood kind of function approximation. The example
shows that even the simplest combination of bootstrapping and function approximation
can be unstable if the updates are not done according to the on-policy distribution.
There are also counterexamples similar to Baird’s showing divergence for Q-learning.
This is cause for concern because otherwise Q-learning has the best convergence guarantees
of all control methods. Considerable effort has gone into trying to find a remedy to
this problem or to obtain some weaker, but still workable, guarantee. For example, it
may be possible to guarantee convergence of Q-learning as long as the behavior policy is
suγciently close to the target policy, for example, when it is the "-greedy policy. To the
best of our knowledge, Q-learning has never been found to diverge in this case, but there
has been no theoretical analysis. In the rest of this section we present several other ideas
that have been explored.
Suppose that instead of taking just a step toward the expected one-step return on each
iteration, as in Baird’s counterexample, we actually change the value function all the way
to the best, least-squares approximation. Would this solve the instability problem? Of
course it would if the feature vectors, {x(s):s 2S}, formed a linearly independent set,
as they do in Baird’s counterexample, because then exact approximation is possible on
each iteration and the method reduces to standard tabular DP. But of course the point
here is to consider the case when an exact solution is not possible. In this case stability
is not guaranteed even when forming the best approximation at each iteration, as shown
in the example.
Example 11.1: Tsitsiklis and Van Roy’s Counterexample This example shows
that linear function approximation would not work with DP even if the least-squares
1γ"
"
w 2w
solution was found at each step. The counterexample is formed
by extending the w-to-2w example (from earlier in this section)
with a terminal state, as shown to the right. As before, the
estimated value of the first state is w, and the estimated value
of the second state is 2w. The reward is zero on all transitions,
so the true values are zero at both states, which is exactly
representable with w = 0. If we set wk+1 at each step so
as to minimize the VE between the estimated value and the
expected one-step return, then we have
wk+1 = arg min
w2R
X
s2S
(
^v(s,w) γEπ
×
Rt+1 + γ^v(St+1,wk)
γγSt = s ∗)2
= arg min
w2R
γ
w γγ2wk
γ2
+
γ
2w γ(1 γ")γ2wk
γ2
= 6 γ4" 5 γwk. (11.10)
The sequence {wk} diverges when γ> 5 6γ4" and w0 6= 0.
Another way to try to prevent instability is to use special methods for function
approximation. In particular, stability is guaranteed for function approximation methods
that do not extrapolate from the observed targets. These methods, called averagers,
include nearest neighbor methods and locally weighted regression, but not popular
methods such as tile coding and artificial neural networks (ANNs).
Exercise 11.3 (programming) Apply one-step semi-gradient Q-learning to Baird’s coun-
terexample and show empirically that its weights diverge. ∗
#### 11.3 The Deadly Triad

Our discussion so far can be summarized by saying that the danger of instability and
divergence arises whenever we combine all of the following three elements, making up
what we call the deadly triad :
Function approximation A powerful, scalable way of generalizing from a state space
much larger than the memory and computational resources (e.g., linear function
approximation or ANNs).
Bootstrapping Update targets that include existing estimates (as in dynamic pro-
gramming or TD methods) rather than relying exclusively on actual rewards and
complete returns (as in MC methods).
Off-policy training Training on a distribution of transitions other than that produced
by the target policy. Sweeping through the state space and updating all states
uniformly, as in dynamic programming, does not respect the target policy and is
an example of off-policy training.
In particular, note that the danger is not due to control or to generalized policy iteration.
Those cases are more complex to analyze, but the instability arises in the simpler prediction
case whenever it includes all three elements of the deadly triad. The danger is also not
due to learning or to uncertainties about the environment, because it occurs just as
strongly in planning methods, such as dynamic programming, in which the environment
is completely known.
If any two elements of the deadly triad are present, but not all three, then instability
can be avoided. It is natural, then, to go through the three and see if there is any one
that can be given up.
Of the three, function approximation most clearly cannot be given up. We need
methods that scale to large problems and to great expressive power. We need at least
linear function approximation with many features and parameters. State aggregation or
nonparametric methods whose complexity grows with data are too weak or too expensive.
Least-squares methods such as LSTD are of quadratic complexity and are therefore too
expensive for large problems.
Doing without bootstrapping is possible, at the cost of computational and data eγciency.
Perhaps most important are the losses in computational eγciency. Monte Carlo (non-
bootstrapping) methods require memory to save everything that happens between making
each prediction and obtaining the final return, and all their computation is done once the
final return is obtained. The cost of these computational issues is not apparent on serial
von Neumann computers, but would be on specialized hardware. With bootstrapping and
eligibility traces (Chapter 12), data can be dealt with when and where it is generated,
then need never be used again. The savings in communication and memory made possible
by bootstrapping are great.
The losses in data eγciency by giving up bootstrapping are also significant. We
have seen this repeatedly, such as in Chapters 7 (Figure 7.2) and 9 (Figure 9.2), where
some degree of bootstrapping performed much better than Monte Carlo methods on
the random-walk prediction task, and in Chapter 10 where the same was seen on the
Mountain-Car control task (Figure 10.4). Many other problems show much faster learning
with bootstrapping (e.g., see Figure 12.14). Bootstrapping often results in faster learning
because it allows learning to take advantage of the state property, the ability to recognize
a state upon returning to it. On the other hand, bootstrapping can impair learning on
problems where the state representation is poor and causes poor generalization (e.g.,
this seems to be the case on Tetris, see S ̧ im ̧sek, Alg ́orta, and Kothiyal, 2016). A poor
state representation can also result in bias; this is the reason for the poorer bound on
the asymptotic approximation quality of bootstrapping methods (Equation 9.14). On
balance, the ability to bootstrap has to be considered extremely valuable. One may
sometimes choose not to use it by selecting long n-step updates (or a large bootstrapping
parameter, γ π1; see Chapter 12) but often bootstrapping greatly increases eγciency. It
is an ability that we would very much like to keep in our toolkit.
Finally, there is off-policy learning; can we give that up? On-policy methods are often
adequate. For model-free reinforcement learning, one can simply use Sarsa rather than
Q-learning. Off-policy methods free behavior from the target policy. This could be
considered an appealing convenience but not a necessity. However, off-policy learning
is essential to other anticipated use cases, cases that we have not yet mentioned in this
book but may be important to the larger goal of creating a powerful intelligent agent.
In these use cases, the agent learns not just a single value function and single policy,
but large numbers of them in parallel. There is extensive psychological evidence that
people and animals learn to predict many different sensory events, not just rewards. We
can be surprised by unusual events, and correct our predictions about them, even if
they are of neutral valence (neither good nor bad). This kind of prediction presumably
underlies predictive models of the world such as are used in planning. We predict what
we will see after eye movements, how long it will take to walk home, the probability of
making a jump shot in basketball, and the satisfaction we will get from taking on a new
project. In all these cases, the events we would like to predict depend on our acting in
a certain way. To learn them all, in parallel, requires learning from the one stream of
experience. There are many target policies, and thus the one behavior policy cannot
equal all of them. Yet parallel learning is conceptually possible because the behavior
policy may overlap in part with many of the target policies. To take full advantage of
this requires off-policy learning.
#### 11.4 Linear Value-function Geometry

To better understand the stability challenge of off-policy learning, it is helpful to think
about value function approximation more abstractly and independently of how learning
is done. We can imagine the space of all possible state-value functions—all functions
from states to real numbers v : S !R. Most of these value functions do not correspond
to any policy. More important for our purposes is that most are not representable by the
function approximator, which by design has far fewer parameters than there are states.
Given an enumeration of the state space S = {s1,s2,...,s|S|}, any value function v
corresponds to a vector listing the value of each state in order [v(s1),v(s2),...,v(s|S|)]>.
This vector representation of a value function has as many components as there are
states. In most cases where we want to use function approximation, this would be far
too many components to represent the vector explicitly. Nevertheless, the idea of this
vector is conceptually useful. In the following, we treat a value function and its vector
representation interchangeably.
To develop intuitions, consider the case with three states S = {s1,s2,s3} and two
parameters w =(w1,w2)>. We can then view all value functions/vectors as points in
a three-dimensional space. The parameters provide an alternative coordinate system
over a two-dimensional subspace. Any weight vector w =(w1,w2)> is a point in the
two-dimensional subspace and thus also a complete value function vw that assigns values
to all three states. With general function approximation the relationship between the
full space and the subspace of representable functions could be complex, but in the case
of linear value-function approximation the subspace is a simple plane, as suggested by
Figure 11.3.
Now consider a single fixed policy π. We assume that its true value function, vπ ,istoo
complex to be represented exactly as an approximation. Thus vπ is not in the subspace;
in the figure it is depicted as being above the planar subspace of representable functions.
If vπ cannot be represented exactly, what representable value function is closest to
it? This turns out to be a subtle question with multiple answers. To begin, we need
a measure of the distance between two value functions. Given two value functions v1
and v2, we can talk about the vector difference between them, v = v1 γv2.Ifv is small,
then the two value functions are close to each other. But how are we to measure the size
of this difference vector? The conventional Euclidean norm is not appropriate because,
as discussed in Section 9.2, some states are more important than others because they
occur more frequently or because we are more interested in them (Section 9.11). As
in Section 9.2, let us use the distribution μ : S ![0, 1] to specify the degree to which
we care about different states being accurately valued (often taken to be the on-policy
distribution). We can then define the distance between value functions using the norm
kvk2 μ .= X
s2S
μ(s)v(s)2. (11.11)
Note that the VE from Section 9.2 can be written simply using this norm as VE(w)=
kvw γvπ k2 μ. For any value function v, the operation of finding its closest value function
in the subspace of representable value functions is a projection operation. We define a
according to a stationary decision making policyπ:S×A![0,1] whereπ(s, a)isthe
probability thatAt=agiven thatSt=s, for allt. To solve the MDP is to find an optimal
policyπγ, defined as a policy that maximizes the expectedγ-discounted reward received
from each state:
πγ= argmaxπ vπ(s), γs2S,
where
vπ(s)=Eπ
×
Rt+1+γRt+2+γ2Rt+3+··· γγSt=s ∗ , γs2S, (1)
whereγ2[0,1) is known as the discount-rate parameter, and the subscript on theE
indicates that the expectation is conditional on the policyπbeing used to select actions.
The functionvπis called thestate-value functionfor policyπ.
A key subproblem underlying almost all eγcient solution strategies for MDPs ispolicy
evaluation, the computation or estimation ofvπfor a given policyπ. For example, the
popular DP algorithm known as policy iteration involves computing the value function for
a sequence of policies, each of which is better than the previous, until an optimal policy is
found. In TDL, algorithms such as TD(γ) are used to approximate the value function for
the current policy, for example as part of actor–critic methods.
If the state space is finite, then the estimated value function may be represented in a
computer as a large array with one entry for each state and the entries directly updated to
form the estimate. Suchtabularmethods can handle large state spaces, even continuous
ones, through discretization, state aggregation, and interpolation, but as the dimensionality
of the state space increases, these methods rapidly become computationally infeasible or
ineffective. This is the effect which gave rise to the phrase “the curse of dimensionality.”
A more general and flexible approach is to represent the value function by a functional
form of fixed size and fixed structure with many variable parameters or weights. The weights
are then changed to reshape the approximate value function to better match the true value
function. We denote the parameterized value function approximator as
vγ(s)πvπ(s), γs2S, (2)
whereθ2Rn,withnτ|S|, is the weight/parameter vector. The approximate value
function can have arbitrary form as long as it is everywhere differentiable with respect to
the weights. For example, it could be a cubic spline, or it could implemented by a multi-
layer neural network whereθis the concatenation of all the connection weights. Henceforth
refer toθexclusively as the weights, or weight vector, and reserve the word “parameter”
for things like the discount-rate parameter,γ, and step-size parameters.
An important special case is that in which the approximate value function is linear in
the weights and in features of the state:
vγ(s)=θγγ(s), (3)
where theγ(s)2Rn,γs2S, are feature vectors characterizing each states, andxγy
denotes the inner product of two vectorsxandy.
2
The subspace of all value functions representable as 
Bellman error vector (BE)
The other two goals for approximation are related to theBellman equation, which can
be written compactly in vector form as
vπ=Bπvπ, (7)
whereBπ:R|S|!R|S|is theBellman operatorfor policyπ,definedby
(Bπv)(s)=
X
aγA
π(s, a)
"
r(s, a)+γ
X
s0γS
p(sγ|s, a)v(sγ)
#
, γs2S,γv:S!R. (8)
(If the state and action spaces are continuous, then the sums are replaced by integrals and
the functionp(·|s, a) is taken to be a probability density.) The true value functionvπis
the unique solution to the Bellman equation; the Bellman equation can be viewed as an
alternate way of definingvπ. For any value functionv:S!Rnot equal tovπ,therewill
always be at least one statesat whichv(s)6=(Bπv)(s).
The discrepancy between the two sides of the Bellman equation,vπγBπvπ, is an error
vector, and reducing it is the basis for our second and third goals for approximation. The
second goal is to minimize the error vector’s length in thed-metric. That is, to minimize
the mean-squaredBellman error:
BE(θ)=
X
sγS
d(s)
×
(Bπvγ)(s)γvγ(s)
∗2. (9)
Note that ifvπis not representable, then it is not be possible to reduce the Bellman error
to zero. For anyvγ, the correspondingBπvγwill generally not be representable; it will lie
outside the space of representable functions, as suggested by the figure...
Finally, in our third goal of approximation, we first project the Bellman error and then
minimize its length. That is, we minimize the error not in the Bellman equation (7) but in
its projected form:
vγ=ΠBπvγ, (10)
Unlike the original Bellman equation, for most function approximators (e.g., linear ones)
the projected Bellman equation can be solved exactly. If it can’t be solved exactly, you can
minimize the mean-squaredprojected Bellman error:
PBE(θ)=
X
sγS
d(s)
×
(Π(Bπvγγvγ))(s)
∗2. (11)
The minimum is achieved at theprojection fixpoint, at which
X
sγS
d(s)
×
(Bπvγ)(s)γvγ(s)
∗
rγvγ(s)=γ0. (12)
p
VE
p
BE
p
PBEΠvπ=vγ∗ VE vγ∗ PBE vγ∗ BE
4
#### 2.2 Bellman error

The second goal for approximation is to approximately solve the
Bellman equation:
vπ=Bπvπ,
(8)
whereBπ:R|S|!R|S|is theBellman operatorfor policyπ,definedby
(Bπv)(s)=
X
aγA
π(s, a)
"
r(s, a)+γ
X
s0γS
p(sγ|s, a)v(sγ)
#
, γs2S,γv:S!R. (9)
(If the state and action spaces are continuous, then the sums are replaced by integrals and
the functionp(·|s, a) is taken to be a probability density.) The true value function
vπis
the unique solution to the Bellman equation, and in this sense the Bellman equation can
be viewed as an alternate way of defining
vπ. For any value function
vγnot equal tovπ,we
can ask the Bellman equation to hold approximately,
vγπBπvγ. That is, we can minimize
theBellman error: BE(θ)=||vγγBπvγ||,
(10)
though we cannot expect to drive it to zero if
vπis outside the representable subspace.
Figure 1 shows the geometric relationships; note that the Bellman operator is shown as
taking value functions inside the subspace outside to something that is not representable,
and that the point of minimum BE is in general di
fferent from that of minimum VE.
The BE was first proposed as an objective function for DP by Schweitzer and Seidmann
(1985). Baird (1995, 1999) extended it to TDL based on stochastic gradient descent, and
Engel, Mannor, and Meir (2003) extended it to least squares (
O(n2)) methods known as
Gaussian Process TDL. In the literature, BE minimization is often referred to as Bellman
residual minimization.
#### 2.3 Projected Bellman error

The third goal for approximation is to approximately solve the
projectedBellman equation:
vγ=ΠBπvγ.
(11)
Unlike the original Bellman equation, for most function approximators (e.g., linear ones) the
projected Bellman equation can be solved exactly. The original TDL methods (Sutton 1988,
Dayan 1992) converge to this solution, as does least-squares TDL (Bradke & Barto 1996,
Boyan 1999). The goal of achieving (11) exactly is common; less common is to consider
approximating it as an objective. The early work on gradient-TD (e.g., Sutton et al. 2009)
appears to be first to have explicitly proposed minimizing the
d-weighted norm of the error
in (11), which we here call the
projected Bellman error
:
PBE(θ)=||vγγΠBπvγ||.
(12)
This objective is best understood by looking at the left side of Figure 1. Starting at
vγ,
the Bellman operator takes us outside the subspace, and the projection operator takes us
back into it. The distance between where we end up and where we started is the PBE. The
distance is minimal (zero) when the trip up and back leaves us in the same place.
8
Value error (VE)
w1
w2
vw
vw
Bπvw
ΠBπvw
wTD
PBE =γ0
The 3D space of 
all value functions 
over 3 states
minBE
minTDE
(minVE)
Figure 11.3: The geometry of linear value-function approximation. Shown is the three-
dimensional space of all value functions over three states, while shown as a plane is the subspace of
all value functions representable by a linear function approximator with parameter w =(w1,w2)>.
The true value function vπ is in the larger space and can be projected down (into the subspace,
using a projection operator Π) to its best approximation in the value error (VE) sense. The
best approximators in the Bellman error (BE), projected Bellman error (PBE), and temporal
difference error (TDE) senses are all potentially different and are shown in the lower right. (VE,
BE, and PBE are all treated as the corresponding vectors in this figure.) The Bellman operator
takes a value function in the plane to one outside, which can then be projected back. If you
iteratively applied the Bellman operator outside the space (shown in gray above) you would
reach the true value function, as in conventional dynamic programming. If instead you kept
projecting back into the subspace at each step, as in the lower step shown in gray, then the fixed
point would be the point of vector-zero PBE.
projection operator Π that takes an arbitrary value function to the representable function
that is closest in our norm:
Πv .= vw where w = arg min
w2Rd
kv γvwk2 μ . (11.12)
The representable value function that is closest to the true value function vπ is thus its
projection, Πvπ , as suggested in Figure 11.3. This is the solution asymptotically found
by Monte Carlo methods, albeit often very slowly. The projection operation is discussed
more fully in the box on the next page.
TD methods find different solutions. To understand their rationale, recall that the
Bellman equation for value function vπ is
vπ (s)=
X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a)[r + γvπ (s0)] , for all s 2S. (11.16)
The projection matrix
For a linear function approximator, the projection operation is linear, which implies
that it can be represented as an |S|×|S| matrix:
Π .= X γ X>DX γγ1 X>D, (11.13)
where, as in Section 9.4, D denotes the |S|×|S| diagonal matrix with the μ(s)
on the diagonal, and X denotes the |S|×d matrix whose rows are the feature
vectors x(s)>, one for each state s.Iftheinversein(11.13) does not exist, then the
pseudoinverse is substituted. Using these matrices, the squared norm of a vector
can be written
kvk2 μ = v>Dv, (11.14)
and the approximate linear value function can be written
vw = Xw. (11.15)
The true value function vπ is the only value function that solves (11.16) exactly. If an
approximate value function vw were substituted for vπ , the difference between the right
and left sides of the modified equation could be used as a measure of how far off vw is
from vπ . We call this the Bellman error at state s:
 ̄γw(s) .=
0
@X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a)[r + γvw(s0)]
1
A γ vw(s) (11.17)
= Eπ
×
Rt+1 + γvw(St+1) γvw(St)
γγSt = s, At ∼π ∗ , (11.18)
which shows clearly the relationship of the Bellman error to the TD error (11.3).The
Bellman error is the expectation of the TD error.
The vector of all the Bellman errors, at all states,  ̄γw 2R|S|, is called the Bellman
error vector (shown as BE in Figure 11.3). The overall size of this vector, in the norm, is
an overall measure of the error in the value function, called the mean square Bellman
error :
BE(w)=
γγ ̄γw γγ2 μ . (11.19)
It is not possible in general to reduce the BE to zero (at which point vw = vπ ), but for
linear function approximation there is a unique value of w for which the BE is minimized.
This point in the representable-function subspace (labeled min BE in Figure 11.3) is
different in general from that which minimizes the VE (shown as Πvπ ). Methods that
seek to minimize the BE are discussed in the next two sections.
The Bellman error vector is shown in Figure 11.3 as the result of applying the Bellman
operator Bπ : R|S| !R|S| to the approximate value function. The Bellman operator is
defined by
(Bπ v)(s) .= X
a
π(a|s)
X
s0 ,r
p(s0,r|s, a)[r + γv(s0)] , (11.20)
for all s 2S, v : S !R. The Bellman error vector for vw can be written  ̄γw = Bπ vw γvw.
If the Bellman operator is applied to a value function in the representable subspace,
then, in general, it will produce a new value function that is outside the subspace, as
suggested in the figure. In dynamic programming (without function approximation), this
operator is applied repeatedly to the points outside the representable space, as suggested
by the gray arrows in the top of Figure 11.3. Eventually that process converges to the
true value function vπ , the only fixed point for the Bellman operator, the only value
function for which
vπ = Bπ vπ , (11.21)
which is just another way of writing the Bellman equation for π (11.16).
With function approximation, however, the intermediate value functions lying outside
the subspace cannot be represented. The gray arrows in the upper part of Figure 11.3
cannot be followed because after the first update (dark line) the value function must
be projected back into something representable. The next iteration then begins within
the subspace; the value function is again taken outside of the subspace by the Bellman
operator and then mapped back by the projection operator, as suggested by the lower
gray arrow and line. Following these arrows is a DP-like process with approximation.
In this case we are interested in the projection of the Bellman error vector back into
the representable space. This is the projected Bellman error vector Π ̄γw,shownin
Figure 11.3 as PBE. The size of this vector, in the norm, is another measure of error in
the approximate value function. For any approximate value function vw,wedefinethe
mean square Projected Bellman error, denoted PBE, as
PBE(w)=
γγΠ ̄γw γγ2 μ . (11.22)
With linear function approximation there always exists an approximate value function
(within the subspace) with zero PBE; this is the TD fixed point, wTD,introducedin
Section 9.4. As we have seen, this point is not always stable under semi-gradient TD
methods and off-policy training. As shown in the figure, this value function is generally
different from those minimizing VE or BE. Methods that are guaranteed to converge to
it are discussed in Sections 11.7 and 11.8.
#### 11.5 Gradient Descent in the Bellman Error

Armed with a better understanding of value function approximation and its various
objectives, we return now to the challenge of stability in off-policy learning. We would
like to apply the approach of stochastic gradient descent (SGD, Section 9.3), in which
updates are made that in expectation are equal to the negative gradient of an objective
function. These methods always go downhill (in expectation) in the objective and because
of this are typically stable with excellent convergence properties. Among the algorithms
investigated so far in this book, only the Monte Carlo methods are true SGD methods.
These methods converge robustly under both on-policy and off-policy training as well
as for general nonlinear (differentiable) function approximators, though they are often
slower than semi-gradient methods with bootstrapping, which are not SGD methods.
Semi-gradient methods may diverge under off-policy training, as we have seen earlier in
this chapter, and under contrived cases of nonlinear function approximation (Tsitsiklis
and Van Roy, 1997). With a true SGD method such divergence would not be possible.
The appeal of SGD is so strong that great effort has gone into finding a practical
way of harnessing it for reinforcement learning. The starting place of all such efforts is
the choice of an error or objective function to optimize. In this and the next section
we explore the origins and limits of the most popular proposed objective function, that
based on the Bellman error introduced in the previous section. Although this has been a
popular and influential approach, the conclusion that we reach here is that it is a misstep
and yields no good learning algorithms. On the other hand, this approach fails in an
interesting way that offers insight into what might constitute a good approach.
To begin, let us consider not the Bellman error, but something more immediate
and naive. Temporal difference learning is driven by the TD error. Why not take the
minimization of the expected square of the TD error as the objective? In the general
function-approximation case, the one-step TD error with discounting is
γt = Rt+1 + γ^v(St+1,wt) γ^v(St,wt).
A possible objective function then is what one might call the mean square TD error :
TDE(w)=
X
s2S
μ(s)E
×
γ2 t γγSt = s, At ∼π ∗
=
X
s2S
μ(s)E
×
⊂tγ2 t γγSt = s, At ∼b ∗
= Eb
×
⊂tγ2 t ∗ . (if μ is the distribution encountered under b)
The last equation is of the form needed for SGD; it gives the objective as an expectation
that can be sampled from experience (remember the experience is due to the behavior
policy b). Thus, following the standard SGD approach, one can derive the per-step update
based on a sample of this expected value:
wt+1 = wt γ1 2 ffr(⊂tγ2 t )
= wt γff⊂tγtrγt
= wt + ff⊂tγt
γ
r^v(St,wt) γγr^v(St+1,wt)
γ
, (11.23)
which you will recognize as the same as the semi-gradient TD algorithm (11.2) except for
the additional final term. This term completes the gradient and makes this a true SGD
algorithm with excellent convergence guarantees. Let us call this algorithm the naive
residual-gradient algorithm (after Baird, 1995). Although the naive residual-gradient
algorithm converges robustly, it does not necessarily converge to a desirable place.
Example 11.2: A-split example,
showing the naivet ́e of the naive residual-gradient algorithm
A
B
C
0
0
0
1
Consider the three-state episodic MRP shown to the right.
Episodes begin in state A and then ‘split’ stochastically, half
the time going to B (and then invariably going on to terminate
with a reward of 1) and half the time going to state C (and
then invariably terminating with a reward of zero). Reward for
the first transition, out of A, is always zero whichever way the
episode goes. As this is an episodic problem, we can take γ to
be 1. We also assume on-policy training, so that ⊂t is always
1, and tabular function approximation, so that the learning algorithms are free to
give arbitrary, independent values to all three states. Thus, this should be an easy
problem.
What should the values be? From A, half the time the return is 1, and half the
time the return is 0; A should have value 1 2 . From B the return is always 1, so its
value should be 1, and similarly from C the return is always 0, so its value should
be 0. These are the true values and, as this is a tabular problem, all the methods
presented previously converge to them exactly.
However, the naive residual-gradient algorithm finds different values for B and
C. It converges with B having a value of 3 4 and C having a value of 1 4 (A converges
correctly to 1 2 ). These are in fact the values that minimize the TDE.
Let us compute the TDE for these values. The first transition of each episode is
either up from A’s 1 2 to B’s 3 4 , a change of 1 4 , or down from A’s 1 2 to C’s 1 4 , a change
of γ1 4 . Because the reward is zero on these transitions, and γ = 1, these changes are
the TD errors, and thus the squared TD error is always 1 16 on the first transition.
The second transition is similar; it is either up from B’s 3 4 to a reward of 1 (and a
terminal state of value 0), or down from C’s 1 4 to a reward of 0 (again with a terminal
state of value 0). Thus, the TD error is always ± 1 4 , for a squared error of 1 16 on the
second step. Thus, for this set of values, the TDE on both steps is 1 16 .
Now let’s compute the TDE for the true values (B at 1, C at 0, and A at 1 2 ). In this
case the first transition is either from 1 2 up to 1, at B, or from 1 2 down to 0, at C;in
either case the absolute error is 1 2 and the squared error is 1 4 . The second transition
has zero error because the starting value, either 1 or 0 depending on whether the
transition is from B or C, always exactly matches the immediate reward and return.
Thus the squared TD error is 1 4 on the first transition and 0 on the second, for a
mean reward over the two transitions of 1 8 . As 1 8 is bigger that 1 16 , this solution is
worse according to the TDE. On this simple problem, the true values do not have
the smallest TDE.
A tabular representation is used in the A-split example, so the true state values can
be exactly represented, yet the naive residual-gradient algorithm finds different values,
and these values have lower TDE than do the true values. Minimizing the TDE is naive;
by penalizing all TD errors it achieves something more like temporal smoothing than
accurate prediction.
A better idea would seem to be minimizing the mean square Bellman error (BE). If
the exact values are learned, the Bellman error is zero everywhere. Thus, a Bellman-
error-minimizing algorithm should have no trouble with the A-split example. We cannot
expect to achieve zero Bellman error in general, as it would involve finding the true value
function, which we presume is outside the space of representable value functions. But
getting close to this ideal is a natural-seeming goal. As we have seen, the Bellman error
is also closely related to the TD error. The Bellman error for a state is the expected TD
error in that state. So let’s repeat the derivation above with the expected TD error (all
expectations here are implicitly conditional on St):
wt+1 = wt γ1 2 ffr(Eπ[γt]2)
= wt γ1 2 ffr(Eb[⊂tγt]2)
= wt γffEb[⊂tγt] rEb[⊂tγt]
= wt γffEb
×
⊂t(Rt+1 + γ^v(St+1,w) γ^v(St,w))
∗
Eb[⊂trγt]
= wt + ff
h
Eb
×
⊂t(Rt+1 + γ^v(St+1,w))
∗
γ^v(St,w)
ih
r^v(St,w) γγEb
×
⊂tr^v(St+1,w)
∗i
.
This update and various ways of sampling it are referred to as the residual-gradient
algorithm. If you simply used the sample values in all the expectations, then the equation
above reduces almost exactly to (11.23), the naive residual-gradient algorithm.1 But
this is naive, because the equation above involves the next state, St+1, appearing in two
expectations that are multiplied together. To get an unbiased sample of the product,
two independent samples of the next state are required, but during normal interaction
with an external environment only one is obtained. One expectation or the other can be
sampled, but not both.
There are two ways to make the residual-gradient algorithm work. One is in the case
of deterministic environments. If the transition to the next state is deterministic, then
the two samples will necessarily be the same, and the naive algorithm is valid. The
other way is to obtain two independent samples of the next state, St+1, from St, one for
the first expectation and another for the second expectation. In real interaction with
an environment, this would not seem possible, but when interacting with a simulated
environment, it is. One simply rolls back to the previous state and obtains an alternate
next state before proceeding forward from the first next state. In either of these cases the
residual-gradient algorithm is guaranteed to converge to a minimum of the BE under the
usual conditions on the step-size parameter. As a true SGD method, this convergence is
1For state values there remains a small difference in the treatment of the imp ortance sampling ratio
⊂t.Intheanalagousaction-valuecase(whichisthemostimportantcaseforcontrolalgorithms),the
residual-gradient algorithm would reduce exactly to the naive version.
robust, applying to both linear and nonlinear function approximators. In the linear case,
convergence is always to the unique w that minimizes the BE.
However, there remain at least three ways in which the convergence of the residual-
gradient method is unsatisfactory. The first of these is that empirically it is slow, much
slower that semi-gradient methods. Indeed, proponents of this method have proposed
increasing its speed by combining it with faster semi-gradient methods initially, then
gradually switching over to residual gradient for the convergence guarantee (Baird and
Moore, 1999). The second way in which the residual-gradient algorithm is unsatisfactory
is that it still seems to converge to the wrong values. It does get the right values in all
tabular cases, such as the A-split example, as for those an exact solution to the Bellman
Example 11.3: A-presplit example, a counterexample for the BE
A1 B
C0 0
0 1
A2
A
Consider the three-state episodic MRP shown to the
right: Episodes start in either A1 or A2, with equal
probability. These two states look exactly the same to
the function approximator, like a single state A whose
feature representation is distinct from and unrelated to
the feature representation of the other two states, B and
C, which are also distinct from each other. Specifically,
the parameter of the function approximator has three
components, one giving the value of state B, one giving the value of state C, and one
giving the value of both states A1 and A2. Other than the selection of the initial
state, the system is deterministic. If it starts in A1, then it transitions to B with a
reward of 0 and then on to termination with a reward of 1. If it starts in A2,thenit
transitions to C, and then to termination, with both rewards zero.
To a learning algorithm, seeing only the features, the system looks identical to
the A-split example. The system seems to always start in A, followed by either
B or C with equal probability, and then terminating with a 1 or a 0 depending
deterministically on the previous state. As in the A-split example, the true values
of B and C are 1 and 0, and the best shared value of A1 and A2 is 1 2 ,bysymmetry.
Because this problem appears externally identical to the A-split example, we
already know what values will be found by the algorithms. Semi-gradient TD
converges to the ideal values just mentioned, while the naive residual-gradient
algorithm converges to values of 3 4 and 1 4 for B and C respectively. All state
transitions are deterministic, so the non-naive residual-gradient algorithm will also
converge to these values (it is the same algorithm in this case). It follows then that
this ‘naive’ solution must also be the one that minimizes the BE, and so it is. On a
deterministic problem, the Bellman errors and TD errors are all the same, so the
BE is always the same as the TDE.OptimizingtheBE on this example gives rise to
the same failure mode as with the naive residual-gradient algorithm on the A-split
example.
equation is possible. But if we examine examples with genuine function approximation,
then the residual-gradient algorithm, and indeed the BE objective, seem to find the
wrong value functions. One of the most telling such examples is the variation on the
A-split example known as the A-presplit example, shown on the preceding page, in which
the residual-gradient algorithm finds the same poor solution as its naive version. This
example shows intuitively that minimizing the BE (which the residual-gradient algorithm
surely does) may not be a desirable goal.
The third way in which the convergence of the residual-gradient algorithm is not
satisfactory is explained in the next section. Like the second way, the third way is also
a problem with the BE objective itself rather than with any particular algorithm for
achieving it.
#### 11.6 The Bellman Error is Not Learnable

The concept of learnability that we introduce in this section is different from that
commonly used in machine learning. There, a hypothesis is said to be “learnable” if
it is eγciently learnable, meaning that it can be learned within a polynomial rather
than an exponential number of examples. Here we use the term in a more basic way,
to mean learnable at all, with any amount of experience. It turns out many quantities
of apparent interest in reinforcement learning cannot be learned even from an infinite
amount of experiential data. These quantities are well defined and can be computed
given knowledge of the internal structure of the environment, but cannot be computed
or estimated from the observed sequence of feature vectors, actions, and rewards.2 We
say that they are not learnable. It will turn out that the Bellman error objective (BE)
introduced in the last two sections is not learnable in this sense. That the Bellman error
objective cannot be learned from the observable data is probably the strongest reason
not to seek it.
To make the concept of learnability clear, let’s start with some simple examples.
Consider the two Markov reward processes3 (MRPs) diagrammed below:
0 2 0 2
2
0
w w w
Where two edges leave a state, both transitions are assumed to occur with equal probability,
and the numbers indicate the reward received. All the states appear the same; they all
produce the same single-component feature vector x = 1 and have approximated value
w. Thus, the only varying part of the data trajectory is the reward sequence. The left
MRP stays in the same state and emits an endless stream of 0s and 2s at random, each
with 0.5 probability. The right MRP, on every step, either stays in its current state or
2They would of course be estimated if the state sequence were observed rather than only the
corresponding feature vectors.
3All MRPs can be considered MDPs with a single action in all states; what we conclude about MRPs
here applies as well to MDPs.
switches to the other, with equal probability. The reward is deterministic in this MRP,
always a 0 from one state and always a 2 from the other, but because the each state
is equally likely on each step, the observable data is again an endless stream of 0s and
2s at random, identical to that produced by the left MRP. (We can assume the right
MRP starts in one of two states at random with equal probability.) Thus, even given
an infinite amount of data, it would not be possible to tell which of these two MRPs
was generating it. In particular, we could not tell if the MRP has one state or two, is
stochastic or deterministic. These things are not learnable.
This pair of MRPs also illustrates that the VE objective (9.1) is not learnable. If
γ = 0, then the true values of the three states (in both MRPs), left to right, are 1, 0,
and 2. Suppose w = 1. Then the VE is 0 for the left MRP and 1 for the right MRP.
Because the VE is different in the two problems, yet the data generated has the same
distribution, the VE cannot be learned. The VE is not a unique function of the data
distribution. And if it cannot be learned, then how could the VE possibly be useful as
an objective for learning?
If an objective cannot be learned, it does indeed draw its utility into question. In
the case of the VE, however, there is a way out. Note that the same solution, w = 1,
is optimal for both MRPs above (assuming μ is the same for the two indistinguishable
states in the right MRP). Is this a coincidence, or could it be generally true that all
MDPs with the same data distribution also have the same optimal parameter vector? If
this is true—and we will show next that it is—then the VE remains a usable objective.
The VE is not learnable, but the parameter that optimizes it is!
To understand this, it is useful to bring in another natural objective function, this
time one that is clearly learnable. One error that is always observable is that between the
value estimate at each time and the return from that time. The mean square return error,
denoted RE, is the expectation, under μ, of the square of this error. In the on-policy case
the RE can be written
RE(w)=E
hγ
Gt γ^v(St,w)
γ2i
= VE(w)+E
hγ
Gt γvπ (St)
γ2i . (11.24)
Thus, the two objectives are the same except for a variance term that does not depend on
the parameter vector. The two objectives must therefore have the same optimal parameter
value w∗. The overall relationships are summarized in the left side of Figure 11.4.
∗Exercise 11.4 Prove (11.24). Hint: Write the RE as an expectation over possible states
s of the expectation of the squared error given that St = s. Then add and subtract the
true value of state s from the error (before squaring), grouping the subtracted true value
with the return and the added true value with the estimated value. Then, if you expand
the square, the most complex term will end up being zero, leaving you with (11.24). ∗
Now let us return to the BE.TheBE is like the VE in that it can be computed from
knowledge of the MDP but is not learnable from data. But it is not like the VE in that its
minimum solution is not learnable. The box on the next page presents a counterexample—
two MRPs that generate the same data distribution but whose minimizing parameter
vector is different, proving that the optimal parameter vector is not a function of the
Example 11.4: Counterexample to the learnability of the Bellman error
To show the full range of possibilities we need a slightly more complex pair of Markov
reward processes (MRPs) than those considered earlier. Consider the following two
MRPs:
BA
1
0
-1
BA
0
-1B
0
1 -1
Where two edges leave a state, both transitions are assumed to occur with equal
probability, and the numbers indicate the reward received. The MRP on the left has
two states that are represented distinctly. The MRP on the right has three states,
two of which, B and B0, appear the same and must be given the same approximate
value. Specifically, w has two components and the value of state A is given by the first
component and the value of B and B0 is given by the second. The second MRP has
been designed so that equal time is spent in all three states, so we can take μ(s)= 1 3 ,
for all s.
Note that the observable data distribution is identical for the two MRPs. In both
cases the agent will see single occurrences of A followed by a 0, then some number
of apparent Bs, each followed by a γ1 except the last, which is followed by a 1, then
we start all over again with a single A and a 0, etc. All the statistical details are the
same as well; in both MRPs, the probability of a string of k Bsis2γk.
Now suppose w = 0. In the first MRP, this is an exact solution, and the BE is
zero. In the second MRP, this solution produces a squared error in both B and B0 of
1, such that BE = μ(B)1 + μ(B0)1 = 2 3 . These two MRPs, which generate the same
data distribution, have different BEs; the BE is not learnable.
Moreover (and unlike the earlier example for the VE) the minimizing value of w
is different for the two MRPs. For the first MRP, w = 0 minimizes the BE for any
γ. For the second MRP, the minimizing w is a complicated function of γ,butin
the limit, as γ !1, it is (γ1 2 , 0)>. Thus the solution that minimizes BE cannot be
estimated from data alone; knowledge of the MRP beyond what is revealed in the
data is required. In this sense, it is impossible in principle to pursue the BE as an
objective for learning.
It may be surprising that in the second MRP the BE-minimizing value of A is so far
from zero. Recall that A has a dedicated weight and thus its value is unconstrained
by function approximation. A is followed by a reward of 0 and transition to a state
with a value of nearly 0, which suggests vw(A) should be 0; why is its optimal
value substantially negative rather than 0? The answer is that making vw(A) negative
reduces the error upon arriving in A from B. The reward on this deterministic transition
is 1, which implies that B should have a value 1 more than A. Because B’s value is
approximately zero, A’s value is driven toward γ1. The BE-minimizing value of πγ1 2
for A is a compromise between reducing the errors on leaving and on entering A.
MDP1 MDP2
MSBE1 MSBE2
policy together completely determine the probability distribution over data trajectories.
Assume for the moment that the state, action, and reward sets are all finite. Then,
for any finite sequenceγ=γ0,a0,r1,...,rk,γk, there is a well defined probability (pos-
sibly zero) of it occuring as the initial portion of a trajectory, which we may denoted
P(γ)=Pr{γ(S0)=γ0,A0=a0,R1=r1,...,Rk=rk,γ(Sk)=γk}. The distributionP
then is a complete characterization of a source of data trajectories. To knowPis to know
everything about the statistics of the data, but it is still less than knowing the MDP. In
particular, the VE and BE objectives are readily computed from the MDP as described in
Section 3, but these cannot be determined fromPalone.
θ1θ2θ3θ4BE1BE2MDP1MDP2
θγ 1θγ 2θγ 3θγ 4BE1BE2MDP1MDP2
TDE RE VE
The problem can be seen in very simple, POMDP-like examples, in which the observable
data produced by two different MDPs is identical in every respect, yet the BE is different.
In such a case the BE is literally not a function of the data, and thus there is no way to
estimate it from data. One of the simplest examples is the pair of MDPs shown below:
BA
1
0
-1
BA
0
-1B
0
1 -1
These MDPs have only one action (or, equivalently, no actions), so they are in effect Markov
chains. Where two edges leave a state, both possibilities are assumed to occur with equal
probability. The numbers on the edges indicate the reward emitted if that edge is traversed.
The MDP on the left has two states that are represented distinctly; each has a separate
weight so that they can take on any value. The MDP on the right has three states, two
of which,BandBγ, are represented identically and must be given the same approximate
value. We can imagine that the value of stateAis given by the first component ofθand
the value ofBandBγis given by the second. Notice that the observable data is identical
for the two MDPs. In both cases the agent will see single occurrences ofAfollowed by a
0, then some number ofBs each followed by aγ1, except the last which is followed by a
1, then we start all over again with a singleAand a 0, etc. All the details are the same
as well; in both MDPs, the probability of a string ofkBsis2γk. Now consider the value
functionvγ=γ0. In the first MDP, this is an exact solution, and the overall BE is zero. In
the second MDP, this solution produces an error in bothBandBγof 1, for an overall BE
of
p
d(B)+d(Bγ), or p 2/3 if the three states are equally weighted byd.ThetwoMDPs,
which generate the same data, have different BEs. Thus, the BE cannot be estimated from
data alone; knowledge of the MDP beyond what is revealed in the data is required.
Moreover, the two MDPs have different minimal-BE value functions.2For the first MDP,
the minimal-BE value function is the exact solutionvγ=γ0 for anyγ. For the second MDP,
2. This is a critical observation, as it is possible for an error function to be unobservable and yet still be
perfectly satisfactory for use in learning settings because the value that minimizes itcanbe determined
from data. For example, this is what happens with the VE. The VE is not observable from data, but its
20
policy together completely determine the probability distribution over data trajectories.
Assume for the moment that the state, action, and reward sets are all finite. Then,
for any finite sequenceγ=γ0,a0,r1,...,rk,γk, there is a well defined probability (pos-
sibly zero) of it occuring as the initial portion of a trajectory, which we may denoted
P(γ)=Pr{γ(S0)=γ0,A0=a0,R1=r1,...,Rk=rk,γ(Sk)=γk}. The distributionP
then is a complete characterization of a source of data trajectories. To knowPis to know
everything about the statistics of the data, but it is still less than knowing the MDP. In
particular, the VE and BE objectives are readily computed from the MDP as described in
Section 3, but these cannot be determined fromPalone.
θ1θ2θ3θ4BE1BE2MDP1MDP2
θγ 1θγ 2θγ 3θγ 4BE1BE2MDP1MDP2
TDE RE VE
The problem can be seen in very simple, POMDP-like examples, in which the observable
data produced by two different MDPs is identical in every respect, yet the BE is different.
In such a case the BE is literally not a function of the data, and thus there is no way to
estimate it from data. One of the simplest examples is the pair of MDPs shown below:
BA
1
0
-1
BA
0
-1B
0
1 -1
These MDPs have only one action (or, equivalently, no actions), so they are in effect Markov
chains. Where two edges leave a state, both possibilities are assumed to occur with equal
probability. The numbers on the edges indicate the reward emitted if that edge is traversed.
The MDP on the left has two states that are represented distinctly; each has a separate
weight so that they can take on any value. The MDP on the right has three states, two
of which,BandBγ, are represented identically and must be given the same approximate
value. We can imagine that the value of stateAis given by the first component ofθand
the value ofBandBγis given by the second. Notice that the observable data is identical
for the two MDPs. In both cases the agent will see single occurrences ofAfollowed by a
0, then some number ofBs each followed by aγ1, except the last which is followed by a
1, then we start all over again with a singleAand a 0, etc. All the details are the same
as well; in both MDPs, the probability of a string ofkBsis2γk. Now consider the value
functionvγ=γ0. In the first MDP, this is an exact solution, and the overall BE is zero. In
the second MDP, this solution produces an error in bothBandBγof 1, for an overall BE
of
p
d(B)+d(Bγ), or p 2/3 if the three states are equally weighted byd.ThetwoMDPs,
which generate the same data, have different BEs. Thus, the BE cannot be estimated from
data alone; knowledge of the MDP beyond what is revealed in the data is required.
Moreover, the two MDPs have different minimal-BE value functions.2For the first MDP,
the minimal-BE value function is the exact solutionvγ=γ0 for anyγ. For the second MDP,
2. This is a critical observation, as it is possible for an error function to be unobservable and yet still be
perfectly satisfactory for use in learning settings because the value that minimizes itcanbe determined
from data. For example, this is what happens with the VE. The VE is not observable from data, but its
20
MSPBE
policy together completely determine the probability distribution over data trajectories.
Assume for the moment that the state, action, and reward sets are all finite. Then,
for any finite sequenceγ=γ0,a0,r1,...,rk,γk, there is a well defined probability (pos-
sibly zero) of it occuring as the initial portion of a trajectory, which we may denoted
P(γ)=Pr{γ(S0)=γ0,A0=a0,R1=r1,...,Rk=rk,γ(Sk)=γk}. The distributionP
then is a complete characterization of a source of data trajectories. To knowPis to know
everything about the statistics of the data, but it is still less than knowing the MDP. In
particular, the VE and BE objectives are readily computed from the MDP as described in
Section 3, but these cannot be determined fromPalone.
θ1θ2θ3θ4BE1BE2MDP1MDP2
θγ 1θγ 2θγ 3θγ 4BE1BE2MDP1MDP2
TDE RE VE
The problem can be seen in very simple, POMDP-like examples, in which the observable
data produced by two different MDPs is identical in every respect, yet the BE is different.
In such a case the BE is literally not a function of the data, and thus there is no way to
estimate it from data. One of the simplest examples is the pair of MDPs shown below:
BA
1
0
-1
BA
0
-1B
0
1 -1
These MDPs have only one action (or, equivalently, no actions), so they are in effect Markov
chains. Where two edges leave a state, both possibilities are assumed to occur with equal
probability. The numbers on the edges indicate the reward emitted if that edge is traversed.
The MDP on the left has two states that are represented distinctly; each has a separate
weight so that they can take on any value. The MDP on the right has three states, two
of which,BandBγ, are represented identically and must be given the same approximate
value. We can imagine that the value of stateAis given by the first component ofθand
the value ofBandBγis given by the second. Notice that the observable data is identical
for the two MDPs. In both cases the agent will see single occurrences ofAfollowed by a
0, then some number ofBs each followed by aγ1, except the last which is followed by a
1, then we start all over again with a singleAand a 0, etc. All the details are the same
as well; in both MDPs, the probability of a string ofkBsis2γk. Now consider the value
functionvγ=γ0. In the first MDP, this is an exact solution, and the overall BE is zero. In
the second MDP, this solution produces an error in bothBandBγof 1, for an overall BE
of
p
d(B)+d(Bγ), or p 2/3 if the three states are equally weighted byd.ThetwoMDPs,
which generate the same data, have different BEs. Thus, the BE cannot be estimated from
data alone; knowledge of the MDP beyond what is revealed in the data is required.
Moreover, the two MDPs have different minimal-BE value functions.2For the first MDP,
the minimal-BE value function is the exact solutionvγ=γ0 for anyγ. For the second MDP,
2. This is a critical observation, as it is possible for an error function to be unobservable and yet still be
perfectly satisfactory for use in learning settings because the value that minimizes itcanbe determined
from data. For example, this is what happens with the VE. The VE is not observable from data, but its
20
MSTDE
policy together completely determine the probability distribution over data trajectories.
Assume for the moment that the state, action, and reward sets are all finite. Then,
for any finite sequenceγ=γ0,a0,r1,...,rk,γk, there is a well defined probability (pos-
sibly zero) of it occuring as the initial portion of a trajectory, which we may denoted
P(γ)=Pr{γ(S0)=γ0,A0=a0,R1=r1,...,Rk=rk,γ(Sk)=γk}. The distributionP
then is a complete characterization of a source of data trajectories. To knowPis to know
everything about the statistics of the data, but it is still less than knowing the MDP. In
particular, the VE and BE objectives are readily computed from the MDP as described in
Section 3, but these cannot be determined fromPalone.
θ1θ2θ3θ4BE1BE2MDP1MDP2
θγ 1θγ 2θγ 3θγ 4BE1BE2MDP1MDP2
TDE RE VE
The problem can be seen in very simple, POMDP-like examples, in which the observable
data produced by two different MDPs is identical in every respect, yet the BE is different.
In such a case the BE is literally not a function of the data, and thus there is no way to
estimate it from data. One of the simplest examples is the pair of MDPs shown below:
BA
1
0
-1
BA
0
-1B
0
1 -1
These MDPs have only one action (or, equivalently, no actions), so they are in effect Markov
chains. Where two edges leave a state, both possibilities are assumed to occur with equal
probability. The numbers on the edges indicate the reward emitted if that edge is traversed.
The MDP on the left has two states that are represented distinctly; each has a separate
weight so that they can take on any value. The MDP on the right has three states, two
of which,BandBγ, are represented identically and must be given the same approximate
value. We can imagine that the value of stateAis given by the first component ofθand
the value ofBandBγis given by the second. Notice that the observable data is identical
for the two MDPs. In both cases the agent will see single occurrences ofAfollowed by a
0, then some number ofBs each followed by aγ1, except the last which is followed by a
1, then we start all over again with a singleAand a 0, etc. All the details are the same
as well; in both MDPs, the probability of a string ofkBsis2γk. Now consider the value
functionvγ=γ0. In the first MDP, this is an exact solution, and the overall BE is zero. In
the second MDP, this solution produces an error in bothBandBγof 1, for an overall BE
of
p
d(B)+d(Bγ), or p 2/3 if the three states are equally weighted byd.ThetwoMDPs,
which generate the same data, have different BEs. Thus, the BE cannot be estimated from
data alone; knowledge of the MDP beyond what is revealed in the data is required.
Moreover, the two MDPs have different minimal-BE value functions.2For the first MDP,
the minimal-BE value function is the exact solutionvγ=γ0 for anyγ. For the second MDP,
2. This is a critical observation, as it is possible for an error function to be unobservable and yet still be
perfectly satisfactory for use in learning settings because the value that minimizes itcanbe determined
from data. For example, this is what happens with the VE. The VE is not observable from data, but its
20
Data
distribution
MDP1 MDP2
MSVE1 MSVE2
MSRE
Data
distributionpolicy together completely determine the probability distribution over data trajectories.
Assume for the moment that the state, action, and reward sets are all finite. Then,
for any finite sequenceγ=γ0,a0,r1,...,rk,γk, there is a well defined probability (pos-
sibly zero) of it occuring as the initial portion of a trajectory, which we may denoted
P(γ)=Pr{γ(S0)=γ0,A0=a0,R1=r1,...,Rk=rk,γ(Sk)=γk}. The distributionP
then is a complete characterization of a source of data trajectories. To knowPis to know
everything about the statistics of the data, but it is still less than knowing the MDP. In
particular, the VE and BE objectives are readily computed from the MDP as described in
Section 3, but these cannot be determined fromPalone.
θ1θ2θ3θ4BE1BE2MDP1MDP2PBEθγ
θγ 1θγ 2θγ 3θγ 4BE1BE2MDP1MDP2
TDE RE VE
The problem can be seen in very simple, POMDP-like examples, in which the observable
data produced by two different MDPs is identical in every respect, yet the BE is different.
In such a case the BE is literally not a function of the data, and thus there is no way to
estimate it from data. One of the simplest examples is the pair of MDPs shown below:
BA
1
0
-1
BA
0
-1B
0
1 -1
These MDPs have only one action (or, equivalently, no actions), so they are in effect Markov
chains. Where two edges leave a state, both possibilities are assumed to occur with equal
probability. The numbers on the edges indicate the reward emitted if that edge is traversed.
The MDP on the left has two states that are represented distinctly; each has a separate
weight so that they can take on any value. The MDP on the right has three states, two
of which,BandBγ, are represented identically and must be given the same approximate
value. We can imagine that the value of stateAis given by the first component ofθand
the value ofBandBγis given by the second. Notice that the observable data is identical
for the two MDPs. In both cases the agent will see single occurrences ofAfollowed by a
0, then some number ofBs each followed by aγ1, except the last which is followed by a
1, then we start all over again with a singleAand a 0, etc. All the details are the same
as well; in both MDPs, the probability of a string ofkBsis2γk. Now consider the value
functionvγ=γ0. In the first MDP, this is an exact solution, and the overall BE is zero. In
the second MDP, this solution produces an error in bothBandBγof 1, for an overall BE
of
p
d(B)+d(Bγ), or p 2/3 if the three states are equally weighted byd.ThetwoMDPs,
which generate the same data, have different BEs. Thus, the BE cannot be estimated from
data alone; knowledge of the MDP beyond what is revealed in the data is required.
Moreover, the two MDPs have different minimal-BE value functions.2For the first MDP,
the minimal-BE value function is the exact solutionvγ=γ0 for anyγ. For the second MDP,
2. This is a critical observation, as it is possible for an error function to be unobservable and yet still be
perfectly satisfactory for use in learning settings because the value that minimizes itcanbe determined
from data. For example, this is what happens with the VE. The VE is not observable from data, but its
20
w∗ w∗ 1 w∗ 2
w∗ 3 w∗ 4
VE1 VE2
RE
BE2BE1
PBE TDE
Monte Carlo
objectives
Bootstrapping
objectives
Figure 11.4: Causal relationships among the data distribution, MDPs, and various objectives.
Left, Monte Carlo objectives: Two different MDPs can produce the same data distribution
yet also produce different VEs, proving that the VE objective cannot be determined from data
and is not learnable. However, all such VEs must have the same optimal parameter vector, w∗!
Moreover, this same w∗ can be determined from another objective, the RE,whichis uniquely
determined from the data distribution. Thus w∗ and the RE are learnable even though the VEs
are not. Right, Bootstrapping objectives: Two different MDPs can produce the same data
distribution yet also produce different BEs and have different minimizing parameter vectors;
these are not learnable from the data distribution. The PBE and TDE objectives and their
(different) minima can be directly determined from data and thus are learnable.
data and thus cannot be learned from it. The other bootstrapping objectives that we
have considered, the PBE and TDE, can be determined from data (are learnable) and
determine optimal solutions that are in general different from each other and the BE
minimums. The general case is summarized in the right side of Figure 11.4.
Thus, the BE is not learnable; it cannot be estimated from feature vectors and other
observable data. This limits the BE to model-based settings. There can be no algorithm
that minimizes the BE without access to the underlying MDP states beyond the feature
vectors. The residual-gradient algorithm is only able to minimize BE because it is allowed
to double sample from the same state—not a state that has the same feature vector,
but one that is guaranteed to be the same underlying state. We can see now that there
is no way around this. Minimizing the BE requires some such access to the nominal,
underlying MDP. This is an important limitation of the BE beyond that identified in the
A-presplit example on page 273. All this directs more attention toward the PBE.
#### 11.7 Gradient-TD Methods

We now consider SGD methods for minimizing the PBE. As true SGD methods, these
Gradient-TD methods have robust convergence properties even under off-policy training
and nonlinear function approximation. Remember that in the linear case there is always
an exact solution, the TD fixed point wTD, at which the PBE is zero. This solution could
be found by least-squares methods (Section 9.8), but only by methods of quadratic O(d2)
complexity in the number of parameters. We seek instead an SGD method, which should
be O(d) and have robust convergence properties. Gradient-TD methods come close to
achieving these goals, at the cost of a rough doubling of computational complexity.
To derive an SGD method for the PBE (assuming linear function approximation) we
begin by expanding and rewriting the objective (11.22) in matrix terms:
PBE(w)=
γγΠ ̄γw γγ2 μ
=(Π ̄γw)>DΠ ̄γw (from (11.14))
=  ̄γ> wΠ>DΠ ̄γw
=  ̄γ> wDX γ X>DX γγ1 X>D ̄γw (11.25)
(using (11.13) and the identity Π>DΠ=DX γ X>DX γγ1 X>D)
=
γ
X>D ̄γw γ>γ X>DX γγ1γ X>D ̄γw γ . (11.26)
The gradient with respect to w is
rPBE(w)=2r
×
X>D ̄γw ∗> γ X>DX γγ1γ X>D ̄γw γ .
To turn this into an SGD method, we have to sample something on every time step that
has this quantity as its expected value. Let us take μ to be the distribution of states
visited under the behavior policy. All three of the factors above can then be written in
terms of expectations under this distribution. For example, the last factor can be written
X>D ̄γw = X
s
μ(s)x(s) ̄γw(s)=E[⊂tγtxt] ,
which is just the expectation of the semi-gradient TD(0) update (11.2). The first factor
is the transpose of the gradient of this update:
rE[⊂tγtxt]> = E × ⊂trγ> t x> t ∗
= E
×
⊂tr(Rt+1 + γw>xt+1 γw>xt)>x> t ∗ (using episodic γt)
= E
×
⊂t(γxt+1 γxt)x> t ∗ .
Finally, the middle factor is the inverse of the expected outer-product matrix of the
feature vectors:
X>DX = X
s
μ(s)x(s)x(s)> = E × xtx> t ∗ .
Substituting these expectations for the three factors in our expression for the gradient of
the PBE, we get
rPBE(w)=2E
×
⊂t(γxt+1 γxt)x> t ∗ E × xtx> t ∗γ1 E[⊂tγtxt] . (11.27)
It might not be obvious that we have made any progress by writing the gradient in this
form. It is a product of three expressions and the first and last are not independent.
They both depend on the next feature vector xt+1; we cannot simply sample both of
these expectations and then multiply the samples. This would give us a biased estimate
of the gradient just as in the residual-gradient algorithm.
Another idea would be to estimate the three expectations separately and then combine
them to produce an unbiased estimate of the gradient. This would work, but would
require a lot of computational resources, particularly to store the first two expectations,
which are d ×d matrices, and to compute the inverse of the second. This idea can be
improved. If two of the three expectations are estimated and stored, then the third could
be sampled and used in conjunction with the two stored quantities. For example, you
could store estimates of the second two quantities (using the increment inverse-updating
techniques in Section 9.8) and then sample the first expression. Unfortunately, the overall
algorithm would still be of quadratic complexity (of order O(d2)).
The idea of storing some estimates separately and then combining them with samples
is a good one and is also used in Gradient-TD methods. Gradient-TD methods estimate
and store the product of the second two factors in (11.27). These factors are a d ×d
matrix and a d-vector, so their product is just a d-vector, like w itself. We denote this
second learned vector as v:
v πE
×
xtx> t ∗γ1 E[⊂tγtxt] . (11.28)
This form is familiar to students of linear supervised learning. It is the solution to a linear
least-squares problem that tries to approximate ⊂tγt from the features. The standard
SGD method for incrementally finding the vector v that minimizes the expected squared
error
γ
v>xt γ⊂tγt γ2 is known as the Least Mean Square (LMS) rule (here augmented
with an importance sampling ratio):
vt+1
.= vt + γ⊂t γ γt γv> t xt γ xt,
where γ>0 is another step-size parameter. We can use this method to effectively achieve
(11.28) with O(d) storage and per-step computation.
Given a stored estimate vt approximating (11.28), we can update our main parameter
vector wt using SGD methods based on (11.27). The simplest such rule is
wt+1 = wt γ1 2 ffrPBE(wt) (the general SGD rule)
= wt γ1 2 ff2E × ⊂t(γxt+1 γxt)x> t ∗ E × xtx> t ∗γ1 E[⊂tγtxt] (from (11.27))
= wt + ffE
×
⊂t(xt γγxt+1)x> t ∗ E × xtx> t ∗γ1 E[⊂tγtxt] (11.29)
πwt + ffE
×
⊂t(xt γγxt+1)x> t ∗ vt (based on (11.28))
πwt + ff⊂t (xt γγxt+1) x> t vt. (sampling)
This algorithm is called GTD2. Note that if the final inner product (x> t vt) is done first,
then the entire algorithm is of O(d) complexity.
A slightly better algorithm can be derived by doing a few more analytic steps before
substituting in vt. Continuing from (11.29):
wt+1 = wt + ffE
×
⊂t(xt γγxt+1)x> t ∗ E × xtx> t ∗γ1 E[⊂tγtxt]
= wt + ff
γ
E
×
⊂txtx> t ∗ γγE × ⊂txt+1x> t ∗γ E × xtx> t ∗γ1 E[⊂tγtxt]
= wt + ff
γ
E
×
xtx> t ∗ γγE × ⊂txt+1x> t ∗γ E × xtx> t ∗γ1 E[⊂tγtxt]
= wt + ff
(
E[⊂tγtxt] γγE
×
⊂txt+1x> t ∗ E × xtx> t ∗γ1 E[⊂tγtxt] )
πwt + ff
γ
E[⊂tγtxt] γγE
×
⊂txt+1x> t ∗ vt γ (based on (11.28))
πwt + ff⊂t
γ
γtxt γγxt+1x> t vt γ , (sampling)
which again is O(d) if the final product (x> t vt) is done first. This algorithm is known as
either TD(0) with gradient correction (TDC) or, alternatively, as GTD(0).
Figure 11.5 shows a sample and the expected behavior of TDC on Baird’s counterex-
ample. As intended, the PBE falls to zero, but note that the individual components
of the parameter vector do not approach zero. In fact, these values are still far from
w1–w6
w8 w8
p
VE p VE
p
PBE
p
PBE
10
5
2
0
-2.34
0 1000 0 1000
Steps
w7
w1–w6
TDC Expected TDC
Sweeps
w7
Figure 11.5: The behavior of the TDC algorithm on Baird’s counterexample. On the left is
shown a typical single run, and on the right is shown the expected behavior of this algorithm if
the updates are done synchronously (analogous to (11.9), except for the two TDC parameter
vectors). The step sizes were ff =0.005 and γ =0.05.
an optimal solution, ^v(s) = 0, for all s, for which w would have to be proportional to
(1, 1, 1, 1, 1, 1, 4, γ2)>. After 1000 iterations we are still far from an optimal solution, as
we can see from the VE, which remains almost 2. The system is actually converging to
an optimal solution, but progress is extremely slow because the PBE is already so close
to zero.
GTD2 and TDC both involve two learning processes, a primary one for w and a
secondary one for v. The logic of the primary learning process relies on the secondary
learning process having finished, at least approximately, whereas the secondary learning
process proceeds without being influenced by the first. We call this sort of asymmetrical
dependence a cascade. In cascades we often assume that the secondary learning process
is proceeding faster and thus is always at its asymptotic value, ready and accurate to
assist the primary learning process. The convergence proofs for these methods often make
this assumption explicitly. These are called two-time-scale proofs. The fast time scale is
that of the secondary learning process, and the slower time scale is that of the primary
learning process. If ff is the step size of the primary learning process, and γ is the step
size of the secondary learning process, then these convergence proofs will typically require
that in the limit γ !0 and ff γ !0.
Gradient-TD methods are currently the most well understood and widely used stable
off-policy methods. There are extensions to action values and control (GQ, Maei et al.,
2010), to eligibility traces (GTD(γ) and GQ(γ), Maei, 2011; Maei and Sutton, 2010), and
to nonlinear function approximation (Maei et al., 2009). There have also been proposed
hybrid algorithms midway between semi-gradient TD and gradient TD (Hackman, 2012;
White and White, 2016). Hybrid-TD algorithms behave like Gradient-TD algorithms in
states where the target and behavior policies are very different, and behave like semi-
gradient algorithms in states where the target and behavior policies are the same. Finally,
the Gradient-TD idea has been combined with the ideas of proximal methods and control
variates to produce more eγcient methods (Mahadevan et al., 2014; Du et al., 2017).
#### 11.8 Emphatic-TD Methods

We turn now to the second major strategy that has been extensively explored for obtaining
a cheap and eγcient off-policy learning method with function approximation. Recall
that linear semi-gradient TD methods are eγcient and stable when trained under the
on-policy distribution, and that we showed in Section 9.4 that this has to do with the
positive definiteness of the matrix A (9.11)4 and the match between the on-policy state
distribution μπ and the state-transition probabilities p(s|s, a) under the target policy. In
off-policy learning, we reweight the state transitions using importance sampling so that
they become appropriate for learning about the target policy, but the state distribution
is still that of the behavior policy. There is a mismatch. A natural idea is to somehow
reweight the states, emphasizing some and de-emphasizing others, so as to return the
distribution of updates to the on-policy distribution. There would then be a match,
and stability and convergence would follow from existing results. This is the idea of
4In the off-policy case, the matrix A is generally defined as Es∼b × x(s)E × x(St+1)>γγ St = s, At ∼ π ∗∗ .
Emphatic-TD methods, first introduced for on-policy training in Section 9.11.
Actually, the notion of “the on-policy distribution” is not quite right, as there are many
on-policy distributions, and any one of these is suγcient to guarantee stability. Consider
an undiscounted episodic problem. The way episodes terminate is fully determined by the
transition probabilities, but there may be several different ways the episodes might begin.
However the episodes start, if all state transitions are due to the target policy, then the
state distribution that results is an on-policy distribution. You might start close to the
terminal state and visit only a few states with high probability before ending the episode.
Or you might start far away and pass through many states before terminating. Both are
on-policy distributions, and training on both with a linear semi-gradient method would
be guaranteed to be stable. However the process starts, an on-policy distribution results
as long as all states encountered are updated up until termination.
If there is discounting, it can be treated as partial or probabilistic termination for these
purposes. If γ =0.9, then we can consider that with probability 0.1 the process terminates
on every time step and then immediately restarts in the state that is transitioned to. A
discounted problem is one that is continually terminating and restarting with probability
1 γγ on every step. This way of thinking about discounting is an example of a more
general notion of pseudo termination—termination that does not affect the sequence of
state transitions, but does affect the learning process and the quantities being learned.
This kind of pseudo termination is important to off-policy learning because the restarting
is optional—remember we can start any way we want to—and the termination relieves
the need to keep including encountered states within the on-policy distribution. That is,
if we don’t consider the new states as restarts, then discounting quickly gives us a limited
on-policy distribution.
The one-step Emphatic-TD algorithm for learning episodic state values is defined by:
γt = Rt+1 + γ^v(St+1,wt) γ^v(St,wt),
wt+1 = wt + ffMt⊂tγtr^v(St,wt),
Mt = γ⊂tγ1Mtγ1 + It,
with It,theinterest, being arbitrary and Mt,theemphasis, being initialized to Mγ1 = 0.
How does this algorithm perform on Baird’s counterexample? Figure 11.6 shows the
trajectory in expectation of the components of the parameter vector (for the case in
which It = 1, for all t). There are some oscillations but eventually everything converges
and the VE goes to zero. These trajectories are obtained by iteratively computing the
expectation of the parameter vector trajectory without any of the variance due to sampling
of transitions and rewards. We do not show the results of applying the Emphatic-TD
algorithm directly because its variance on Baird’s counterexample is so high that it is
nigh impossible to get consistent results in computational experiments. The algorithm
converges to the optimal solution in theory on this problem, but in practice it does
not. We turn to the topic of reducing the variance of all these algorithms in the next
section.
Sweeps
w1–w6
w7
w8
p
VE
10
5
2
0
-5
0 1000
Figure 11.6: The behavior of the one-step Emphatic-TD algorithm in expectation on Baird’s
counterexample. The step size was ff =0.03.
#### 11.9 Reducing Variance

Off-policy learning is inherently of greater variance than on-policy learning. This is not
surprising; if you receive data less closely related to a policy, you should expect to learn
less about the policy’s values. In the extreme, one may be able to learn nothing. You
can’t expect to learn how to drive by cooking dinner, for example. Only if the target and
behavior policies are related, if they visit similar states and take similar actions, should
one be able to make significant progress in off-policy training.
On the other hand, any policy has many neighbors, many similar policies with con-
siderable overlap in states visited and actions chosen, and yet which are not identical.
The raison d’^etre of off-policy learning is to enable generalization to this vast number
of related-but-not-identical policies. The problem remains of how to make the best use
of the experience. Now that we have some methods that are stable in expected value
(if the step sizes are set right), attention naturally turns to reducing the variance of the
estimates. There are many possible ideas, and we can just touch on a few of them in this
introductory text.
Why is controlling variance especially critical in off-policy methods based on importance
sampling? As we have seen, importance sampling often involves products of policy ratios.
The ratios are always one in expectation (5.13), but their actual values may be very high
or as low as zero. Successive ratios are uncorrelated, so their products are also always one
in expected value, but they can be of very high variance. Recall that these ratios multiply
the step size in SGD methods, so high variance means taking steps that vary greatly in
their sizes. This is problematic for SGD because of the occasional very large steps. They
must not be so large as to take the parameter to a part of the space with a very different
gradient. SGD methods rely on averaging over multiple steps to get a good sense of
the gradient, and if they make large moves from single samples they become unreliable.
If the step-size parameter is set small enough to prevent this, then the expected step
can end up being very small, resulting in very slow learning. The notions of momentum
(Derthick, 1984), of Polyak-Ruppert averaging (Polyak, 1990; Ruppert, 1988; Polyak and
Juditsky, 1992), or further extensions of these ideas may significantly help. Methods for
adaptively setting separate step sizes for different components of the parameter vector
are also pertinent (e.g., Jacobs, 1988; Sutton, 1992b, c), as are the “importance weight
aware” updates of Karampatziakis and Langford (2010).
In Chapter 5 we saw how weighted importance sampling is significantly better behaved,
with lower variance updates, than ordinary importance sampling. However, adapting
weighted importance sampling to function approximation is challenging and can probably
only be done approximately with O(d) complexity (Mahmood and Sutton, 2015).
The Tree Backup algorithm (Section 7.5) shows that it is possible to perform some
off-policy learning without using importance sampling. This idea has been extended to
the off-policy case to produce stable and more eγcient methods by Munos, Stepleton,
Harutyunyan, and Bellemare (2016) and by Mahmood, Yu and Sutton (2017).
Another, complementary strategy is to allow the target policy to be determined in
part by the behavior policy, in such a way that it never can be so different from it to
create large importance sampling ratios. For example, the target policy can be defined by
reference to the behavior policy, as in the “recognizers” proposed by Precup et al. (2006).
#### 11.10 Summary

Off-policy learning is a tempting challenge, testing our ingenuity in designing stable and
eγcient learning algorithms. Tabular Q-learning makes off-policy learning seem easy,
and it has natural generalizations to Expected Sarsa and to the Tree Backup algorithm.
But as we have seen in this chapter, the extension of these ideas to significant function
approximation, even linear function approximation, involves new challenges and forces us
to deepen our understanding of reinforcement learning algorithms.
Why go to such lengths? One reason to seek off-policy algorithms is to give flexibility
in dealing with the tradeoff between exploration and exploitation. Another is to free
behavior from learning, and avoid the tyranny of the target policy. TD learning appears
to hold out the possibility of learning about multiple things in parallel, of using one
stream of experience to solve many tasks simultaneously. We can certainly do this in
special cases, just not in every case that we would like to or as eγciently as we would
like to.
In this chapter we divided the challenge of off-policy learning into two parts. The
first part, correcting the targets of learning for the behavior policy, is straightforwardly
dealt with using the techniques devised earlier for the tabular case, albeit at the cost of
increasing the variance of the updates and thereby slowing learning. High variance will
probably always remains a challenge for off-policy learning.
The second part of the challenge of off-policy learning emerges as the instability
of semi-gradient TD methods that involve bootstrapping. We seek powerful function
approximation, off-policy learning, and the eγciency and flexibility of bootstrapping
TD methods, but it is challenging to combine all three aspects of this deadly triad in
one algorithm without introducing the potential for instability. There have been several
attempts. The most popular has been to seek to perform true stochastic gradient descent
(SGD) in the Bellman error (a.k.a. the Bellman residual). However, our analysis concludes
that this is not an appealing goal in many cases, and that anyway it is impossible to
achieve with a learning algorithm—the gradient of the BE is not learnable from experience
that reveals only feature vectors and not underlying states. Another approach, Gradient-
TD methods, performs SGD in the projected Bellman error. The gradient of the PBE
is learnable with O(d) complexity, but at the cost of a second parameter vector with a
second step size. The newest family of methods, Emphatic-TD methods, refine an old idea
for reweighting updates, emphasizing some and de-emphasizing others. In this way they
restore the special properties that make on-policy learning stable with computationally
simple semi-gradient methods.
The whole area of off-policy learning is relatively new and unsettled. Which methods
are best or even adequate is not yet clear. Are the complexities of the new methods
introduced at the end of this chapter really necessary? Which of them can be combined
effectively with variance reduction methods? The potential for off-policy learning remains
tantalizing, the best way to achieve it still a mystery.
Bibliographical and Historical Remarks
11.1 The first semi-gradient method was linear TD(γ) (Sutton, 1988). The name
“semi-gradient” is more recent (Sutton, 2015a). Semi-gradient off-policy TD(0)
with general importance-sampling ratio may not have been explicitly stated until
Sutton, Mahmood, and White (2016), but the action-value forms were introduced
by Precup, Sutton, and Singh (2000), who also did eligibility trace forms of these
algorithms (see Chapter 12). Their continuing, undiscounted forms have not
been significantly explored. The n-step forms given here are new.
11.2 The earliest w-to-2w example was given by Tsitsiklis and Van Roy (1996), who
also introduced the specific counterexample in the box on page 263. Baird’s
counterexample is due to Baird (1995), though the version we present here is
slightly modified. Averaging methods for function approximation were developed
by Gordon (1995, 1996b). Other examples of instability with off-policy DP
methods and more complex methods of function approximation are given by
Boyan and Moore (1995). Bradtke (1993) gives an example in which Q-learning
using linear function approximation in a linear quadratic regulation problem
converges to a destabilizing policy.
11.3 The deadly triad was first identified by Sutton (1995b) and thoroughly analyzed
by Tsitsiklis and Van Roy (1997). The name “deadly triad” is due to Sutton
(2015a).
11.4 This kind of linear analysis was pioneered by Tsitsiklis and Van Roy (1996; 1997),
including the dynamic programming operator. Diagrams like Figure 11.3 were
introduced by Lagoudakis and Parr (2003).
What we have called the Bellman operator, and denoted Bπ , is more commonly
denoted T π and called a “dynamic programming operator,” while a generalized
form, denoted T (γ), is called the “TD(γ) operator” (Tsitsiklis and Van Roy, 1996,
1997).
11.5 The BE was first proposed as an objective function for dynamic programming by
Schweitzer and Seidmann (1985). Baird (1995, 1999) extended it to TD learning
based on stochastic gradient descent. In the literature, BE minimization is often
referred to as Bellman residual minimization.
The earliest A-split example is due to Dayan (1992). The two forms given here
were introduced by Sutton et al. (2009a).
#### 11.6 The contents of this section are new to this text.

11.7 Gradient-TD methods were introduced by Sutton, Szepesv ́ari, and Maei (2009b).
The methods highlighted in this section were introduced by Sutton et al. (2009a)
and Mahmood et al. (2014). A major extension to proximal TD methods
was developed by Mahadevan et al. (2014). The most sensitive empirical
investigations to date of Gradient-TD and related methods are given by Geist
and Scherrer (2014), Dann, Neumann, and Peters (2014), White (2015), and
Ghiassian, Patterson, White, Sutton, and White (2018). Recent developments in
the theory of Gradient-TD methods are presented by Yu (2017).
11.8 Emphatic-TD methods were introduced by Sutton, Mahmood, and White (2016).
Full convergence proofs and other theory were later established by Yu (2015;
2016; Yu, Mahmood, and Sutton, 2017), Hallak, Tamar, and Mannor (2015), and
Hallak, Tamar, Munos, and Mannor (2016).

## 推荐学习资源

- [DQN 论文](https://arxiv.org/abs/1312.5602)
- [Rainbow 论文](https://arxiv.org/abs/1710.02298)
- [Double DQN 论文](https://arxiv.org/abs/1509.06461)

## 关联技能点

→ `rl-mdp`、`a2c`、`sac`、`rl-lib`

