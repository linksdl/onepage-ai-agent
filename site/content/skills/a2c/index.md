+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Actor-Critic"
skill_id = "a2c"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:54"
version = 4
description = "Actor-Critic 方法：A2C/A3C 优势 Actor-Critic、GAE 广义优势估计、IMPALA 重要性加权与并行采样，含公式、对比表与面试追问链。"
math = true
+++

# Actor-Critic

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`a2c`

## 技能概述

Actor-Critic（演员-评论家）结合了策略梯度（Actor 直接优化策略）与价值估计（Critic 评估状态好坏）两条路线：Actor 负责"做什么"，Critic 负责"这一步好不好"，用 Critic 的估计（优势函数）给 Actor 提供更低方差的梯度信号。A2C/A3C 是同步/异步并行版本，IMPALA 引入重要性加权纠正，GAE 是优势估计的标准技巧。

主线：**策略梯度 → Actor-Critic 框架 → 优势函数与 GAE → A3C/A2C 并行 → IMPALA**。

```mermaid
flowchart TD
    A[策略梯度<br/>∇J = E∇logπ·R] --> B[Actor-Critic]
    B --> C[Actor πθ<br/>输出动作]
    B --> D[Critic Vφ<br/>评估状态价值]
    C & D --> E[优势函数<br/>A=Q-V 或 TD误差]
    E --> F[Actor更新<br/>∇logπ·A]
    E --> G[Critic更新<br/>拟合回报]
    E --> H[GAE<br/>λ权衡偏差方差]
    F --> I[A2C 同步 / A3C 异步并行]
    I --> J[IMPALA<br/>V-trace 重要性加权]
```

## 策略梯度与 Actor-Critic

策略梯度定理：$\nabla_\theta J(\theta)=\mathbb{E}_{\tau\sim\pi_\theta}\big[\sum_t \nabla_\theta\log\pi_\theta(a_t|s_t)\,R_t\big]$。直接用回报 $R_t$ 作权重方差极大。Actor-Critic 用 **优势函数** $A(s,a)=Q(s,a)-V(s)$ 替代回报——"这个动作比平均好多少"，能大幅降方差。

- **Actor**（策略 $\pi_\theta$）：按 $\nabla\log\pi_\theta(a|s)\,A$ 更新，优势为正就提高该动作概率；
- **Critic**（价值 $V_\phi$）：用 TD 误差 $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$ 拟合，作为优势的无偏低方差估计：$A(s_t,a_t)\approx\delta_t$。

## GAE 广义优势估计

单步 TD 误差偏差高、Monte Carlo 回报方差大。**GAE** 用参数 $\lambda\in[0,1]$ 在二者间插值，递归计算：
$$\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{\infty}(\gamma\lambda)^l\,\delta_{t+l}$$
$\lambda=0$ 退化为单步 TD（低方差高偏差），$\lambda=1$ 等价于 Monte Carlo 优势（无偏高方差）。GAE 是 PPO/A2C 等的标准组件。

## A3C / A2C / IMPALA

- **A3C（Asynchronous Advantage Actor-Critic）**：多个 worker 异步并行探索，各自与参数服务器交互更新，用不同经验去相关、无需经验回放；
- **A2C（Advantage Actor-Critic）**：A3C 的同步版本，所有 worker 同步更新，工程上更高效（GPU 友好）；
- **IMPALA**：针对异步训练的 **policy lag**（worker 用旧策略采样）问题，用 **V-trace** 重要性加权纠正 off-policy 偏差，支持大规模分布式、高吞吐。

| 算法 | 并行 | 关键 |
| --- | --- | --- |
| A2C | 同步 | 稳定、GPU 友好 |
| A3C | 异步 | 无回放、去相关 |
| IMPALA | 大规模异步 | V-trace 重要性采样 |

## 代码：A2C 核心更新

```python
import torch
# 概念：用 GAE 优势同时更新 actor 与 critic
def a2c_step(log_probs, values, rewards, dones, gamma=0.99, lam=0.95):
    T = len(rewards)
    next_value = 0.0
    gae = 0.0
    advantages = []
    for t in reversed(range(T)):
        delta = rewards[t] + gamma*next_value*(1-dones[t]) - values[t]
        gae = delta + gamma*lam*(1-dones[t])*gae
        advantages.insert(0, gae)
        next_value = values[t]
    advantages = torch.tensor(advantages)
    actor_loss  = -(log_probs * advantages.detach()).mean()
    critic_loss = (values - (advantages + values).detach()).pow(2).mean()
    return actor_loss + 0.5*critic_loss
```

## 面试追问链

- **Q：Actor-Critic 相比纯策略梯度的优势？** → Critic 提供优势估计替代高方差回报，梯度更稳、样本效率更高。
- **Q：优势函数为什么是 Q-V？** → 衡量"某动作相对当前状态平均水平的好多少"，减去 baseline 不改期望但降方差。
- **Q：GAE 的 λ 怎么理解？** → 在单步 TD（低方差高偏差）与 MC（无偏高方差）间权衡，0 和 1 是两个极端。
- **Q：A2C 和 A3C 区别？** → A3C 异步多 worker 更新，A2C 同步更新；A2C 更稳定、GPU 利用率高。
- **Q：IMPALA 解决什么问题？** → 异步采样导致策略滞后（off-policy），用 V-trace 重要性加权纠正偏差。
- **Q：为什么 Actor 和 Critic 可共享网络？** → 底层特征可复用（共享 backbone，输出 actor head 和 critic head），训练更高效。
- **Q：on-policy 算法为什么样本效率低于 off-policy？** → 每次更新后旧数据作废、不能复用回放，需重新采样（见 `dqn`/`sac`）。
- **Q：A2C 与 PPO 关系？** → PPO 在 Actor-Critic 基础上加 clipped surrogate 目标，限制策略更新幅度、更稳定（见 `rl-ppo`）。

<!-- course-full-migration:hrl:lesson10:start -->

## 动手学强化学习 · 第10章 Actor-Critic 算法

教程链接：[Actor-Critic 算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第10章-Actor-Critic算法.ipynb)

Actor-Critic 算法本质上是基于策略的算法，因为这一系列算法的目标都是优化一个带参数的策略，只是会额外学习价值函数，从而帮助策略函数更好地学习。Actor-Critic 是囊括一系列算法的整体架构，目前很多高效的前沿算法都属于 Actor-Critic 算法。

```python
import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import rl_utils
```

```python
class PolicyNet(nn.Module):
    """
    定义策略网络，与REINFORCE算法一样。其输入是某个状态，输出则是该状态下的动作概率分布
    """
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)
```

```python
class ValueNet(nn.Module):
    """
    定义价值网络，其输入是某个状态，输出则是状态的价值。
    """
    def __init__(self, state_dim:int, hidden_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

```python
class ActorCritic(rl_utils.BasePolicy):
    """
    定义ActorCritic算法
    """
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, 
            actor_lr:float, critic_lr:float, gamma:float, device:torch.device
        ):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)  
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)                                     
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)  

        self.gamma = gamma
        self.device = device

    def take_action(self, state:np.ndarray) -> int:
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

    def update(self, transition_dict:dict):
        states = torch.tensor(transition_dict['states'], dtype=torch.float).to(self.device)
        actions = torch.tensor(transition_dict['actions']).view(-1, 1).to(self.device)
        rewards = torch.tensor(transition_dict['rewards'], dtype=torch.float).view(-1, 1).to(self.device)
        next_states = torch.tensor(transition_dict['next_states'], dtype=torch.float).to(self.device)
        dones = torch.tensor(transition_dict['dones'], dtype=torch.float).view(-1, 1).to(self.device)

        # 时序差分目标
        td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        # 时序差分误差
        td_delta = td_target - self.critic(states)  
        log_probs = torch.log(self.actor(states).gather(1, actions))
        actor_loss = torch.mean(-log_probs * td_delta.detach())
        # 均方误差损失函数
        critic_loss = torch.mean(F.mse_loss(self.critic(states), td_target.detach()))
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        actor_loss.backward()  # 计算策略网络的梯度
        critic_loss.backward()  # 计算价值网络的梯度
        self.actor_optimizer.step()  # 更新策略网络的参数
        self.critic_optimizer.step()  # 更新价值网络的参数
```

```python
actor_lr = 1e-3
critic_lr = 1e-2
num_episodes = 1000
hidden_dim = 128
gamma = 0.98
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = ActorCritic(state_dim, hidden_dim, action_dim, actor_lr, critic_lr, gamma, device)

return_list = rl_utils.train_on_policy_agent(env, agent, num_episodes)
```

```python
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Actor-Critic on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Actor-Critic on {}'.format(env_name))
plt.show()
```

根据实验结果我们可以发现，Actor-Critic 算法很快便能收敛到最优策略，并且训练过程非常稳定，抖动情况相比 REINFORCE 算法有了明显的改进，这说明价值函数的引入减小了方差。

<!-- course-full-migration:hrl:lesson10:end -->

<!-- course-full-migration:hrl-code:lesson10:start -->

## 动手学强化学习 · 第10章 Actor-Critic 算法 · 代码

```python
import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import rl_utils
```

```python
class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)
```

```python
class ValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim):
        super(ValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

```python
class ActorCritic:
    def __init__(self, state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                 gamma, device):
        # 策略网络
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)  # 价值网络
        # 策略网络优化器
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)  # 价值网络优化器
        self.gamma = gamma
        self.device = device

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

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

        # 时序差分目标
        td_target = rewards + self.gamma * self.critic(next_states) * (1 -
                                                                       dones)
        td_delta = td_target - self.critic(states)  # 时序差分误差
        log_probs = torch.log(self.actor(states).gather(1, actions))
        actor_loss = torch.mean(-log_probs * td_delta.detach())
        # 均方误差损失函数
        critic_loss = torch.mean(
            F.mse_loss(self.critic(states), td_target.detach()))
        self.actor_optimizer.zero_grad()
        self.critic_optimizer.zero_grad()
        actor_loss.backward()  # 计算策略网络的梯度
        critic_loss.backward()  # 计算价值网络的梯度
        self.actor_optimizer.step()  # 更新策略网络的参数
        self.critic_optimizer.step()  # 更新价值网络的参数
```

```python
actor_lr = 1e-3
critic_lr = 1e-2
num_episodes = 1000
hidden_dim = 128
gamma = 0.98
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = ActorCritic(state_dim, hidden_dim, action_dim, actor_lr, critic_lr,
                    gamma, device)

return_list = rl_utils.train_on_policy_agent(env, agent, num_episodes)

# Iteration 0: 100%|██████████| 100/100 [00:00<00:00, 184.32it/s, episode=100,
# return=21.100]
# Iteration 1: 100%|██████████| 100/100 [00:01<00:00, 98.31it/s, episode=200,
# return=72.800]
# Iteration 2: 100%|██████████| 100/100 [00:01<00:00, 58.72it/s, episode=300,
# return=109.300]
# Iteration 3: 100%|██████████| 100/100 [00:04<00:00, 23.14it/s, episode=400,
# return=163.000]
# Iteration 4: 100%|██████████| 100/100 [00:08<00:00, 11.78it/s, episode=500,
# return=193.600]
# Iteration 5: 100%|██████████| 100/100 [00:08<00:00, 11.23it/s, episode=600,
# return=195.900]
# Iteration 6: 100%|██████████| 100/100 [00:08<00:00, 11.55it/s, episode=700,
# return=199.100]
# Iteration 7: 100%|██████████| 100/100 [00:09<00:00, 10.75it/s, episode=800,
# return=186.900]
# Iteration 8: 100%|██████████| 100/100 [00:08<00:00, 11.73it/s, episode=900,
# return=200.000]
# Iteration 9: 100%|██████████| 100/100 [00:08<00:00, 12.05it/s, episode=1000,
# return=200.000]
```

```python
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Actor-Critic on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('Actor-Critic on {}'.format(env_name))
plt.show()
```

<!-- course-full-migration:hrl-code:lesson10:end -->

## 推荐学习资源

- [A3C 论文](https://arxiv.org/abs/1602.01783)
- [GAE 论文](https://arxiv.org/abs/1506.02438)
- [IMPALA 论文](https://arxiv.org/abs/1802.01561)

## 关联技能点

→ `rl-ppo`、`rl-mdp`、`rl-pg`、`dqn`、`sac`、`rl-lib`

