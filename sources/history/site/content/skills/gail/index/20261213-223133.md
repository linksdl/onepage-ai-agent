+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GAIL"
skill_id = "gail"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
description = "GAIL 对抗模仿学习：判别器区分专家与策略轨迹，把对抗信号转成 RL 奖励，覆盖占用度量匹配、BC/DAgger/AIRL 对比、训练稳定性与工程评估。"
math = false
+++

# GAIL

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`gail`

## 技能概述

GAIL（Generative Adversarial Imitation Learning）把 GAN 的对抗思想引入模仿学习：判别器尝试区分“专家轨迹”和“当前策略采样轨迹”，生成器则变成强化学习策略，利用判别器给出的对抗分数作为奖励继续优化。它解决的是**没有人工奖励、但能拿到专家示范**的问题：不需要逐状态写 reward，也不像 BC 那样只做静态监督拟合。

主线是：**专家示范 → 判别器 → 伪奖励 → RL 更新 → 新轨迹 → 判别器再学习**，目标从“逐动作模仿”转向“匹配专家的状态-动作占用分布”。

```mermaid
flowchart TD
    A[专家轨迹示范] --> D[判别器 D(s,a)]
    B[当前策略采样] --> D
    D --> R[伪奖励 r = log D - log 1-D]
    R --> P[PPO/TRPO 等策略优化]
    P --> B
    D --> M[占用度量匹配]
```

## 关键要点（联网核实）

- GAIL 由 Ho 与 Ermon 2016 年提出，核心是将模仿学习看成**占用度量匹配**：让策略访问的状态-动作分布接近专家分布。
- 判别器输出通常解释为“该状态-动作来自专家的概率”，奖励可取 `log D(s,a)`、`-log(1-D(s,a))` 或二者之差 `log D - log(1-D)`。
- 策略侧一般接入 PPO/TRPO 等策略梯度算法，因此 GAIL 通常需要**在线环境交互**，不是纯离线监督。
- AIRL（Adversarial IRL）与 GAIL 相近，但更强调从示范中恢复可迁移的奖励函数；GAIL 更偏直接学策略。
- GAIL 不要求专家动作标注的逐帧监督目标，但示范数据仍需包含足够的状态-动作覆盖，否则判别器会过拟合、策略会利用盲区。

## 核心机制

判别器目标可写成：

`max_D E_{expert}[log D(s,a)] + E_{policy}[log(1-D(s,a))]`

策略侧把判别器输出转成奖励，再最大化带熵正则的回报：

`max_π E_π[r_D(s,a)] + α H(π)`

直觉上：

- 判别器越确信某段轨迹像专家，策略得到的奖励越高；
- 策略不断改进后，新轨迹越来越像专家，判别器又被迫提高分辨能力；
- 两者交替更新，直到策略分布难以被区分。

这与 BC 的差异很关键：BC 学习的是 `π(a|s)` 的条件映射，容易受协变量偏移影响；GAIL 学习的是整条轨迹分布，更接近“在专家分布内行动”。

## 与常见模仿学习方法对比

| 方法 | 监督信号 | 是否需要环境交互 | 主要优势 | 主要风险 |
| --- | --- | --- | --- | --- |
| BC | 专家 state-action 对 | 否 | 简单稳定 | 协变量偏移、误差累积 |
| DAgger | 专家在线回标访问状态 | 是 | 修正 BC 的分布偏移 | 专家成本高 |
| GAIL | 判别器对抗分数 | 是 | 无需手写 reward，匹配轨迹分布 | 训练不稳定、样本效率较低 |
| AIRL | 对抗式奖励恢复 | 是 | 奖励更可迁移 | 奖励辨识本身不唯一 |
| Offline RL | 固定数据集回报 | 通常否 | 不在线探索 | 受数据覆盖和外推误差限制 |

## 训练流程

1. **收集示范**：获得专家轨迹，尽量覆盖关键状态、失败恢复片段与任务边界。
2. **初始化策略与判别器**：策略可先用 BC 预热，减少早期探索的低效。
3. **采样轨迹**：当前策略与环境交互，得到 on-policy 轨迹。
4. **更新判别器**：专家轨迹标签为真，策略轨迹标签为假；使用梯度惩罚、谱归一化等稳定手段。
5. **计算伪奖励**：用 `log D` 或 `log D - log(1-D)` 给策略轨迹打分。
6. **更新策略**：用 PPO/TRPO 等优化伪奖励，保留熵正则避免过早坍缩。
7. **循环评估**：同时看任务成功率、专家相似度、真实奖励（如有）和覆盖率。

## 工程要点

- **BC 预热**：直接从随机策略开始会让判别器轻松区分专家与噪声，奖励信号过弱；先用 BC 得到“大致会做”的策略更稳。
- **判别器不要过强**：判别器过拟合会导致奖励稀疏或对抗失衡；可使用较小网络、权重衰减、dropout、标签平滑、梯度惩罚。
- **奖励形式选择**：`-log(1-D)` 在早期对“不像专家”的轨迹惩罚更强，`log D` 更平缓；`log D - log(1-D)` 常更均衡。
- **交替频率**：判别器每轮更新次数过多会压制策略学习；策略更新过猛又会让判别器跟不上。需记录 D loss、reward mean、policy KL。
- **分布覆盖**：专家数据若缺少某些状态，策略在那些区域会得到不可靠奖励，可能学会规避而非完成任务。
- **终止状态处理**：终止帧、截断帧、超时帧是否参与判别器训练要一致，否则奖励估计会带偏。
- **评测不能只看伪奖励**：伪奖励是训练信号，不是真实目标；上线前必须用任务成功率、安全约束、泛化场景评测（见 `bench-embodied`）。

## 常见问题与排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| 策略奖励长期不升 | 判别器太强，奖励饱和 | BC 预热、降低 D 更新次数、调整奖励形式 |
| 轨迹看似像专家但任务失败 | 判别器只学到表面特征 | 增加状态覆盖、检查示范质量、引入真实任务指标 |
| 判别器 loss 剧烈震荡 | G/G 不平衡、学习率过高 | TTTR、谱归一化、梯度惩罚、label smoothing |
| 策略多样性下降 | 熵过低、奖励过尖锐 | 提高熵系数、限制策略更新幅度 |
| 换环境后失效 | 观测/动力学分布变化 | 加强域随机化、重收集示范、做领域适配 |

## 面试追问链

1. **Q**：GAIL 为什么能不用手写 reward？
   **A**：它用判别器区分专家与策略轨迹，判别器分数被解释为奖励；本质上是在匹配专家的占用度量，而不是优化人工设计的任务回报。

2. **Q**：GAIL 和 BC 的核心区别是什么？
   **A**：BC 学条件动作分布 `π(a|s)`，是逐状态监督；GAIL 学整条轨迹分布，通过对抗信号和 RL 优化，能缓解 BC 的协变量偏移与误差累积，但需要在线交互且训练更不稳定。

3. **Q**：为什么判别器输出可以当奖励？
   **A**：当策略轨迹越接近专家时，判别器越难区分，输出越接近 0.5；用 `log D` 或 `-log(1-D)` 转换后，越像专家的转移获得越高奖励，从而给策略提供可优化的方向。

4. **Q**：GAIL 有哪些典型失败模式？
   **A**：判别器过拟合导致奖励不可靠、专家覆盖不足导致策略钻空子、策略与判别器更新失衡导致震荡、伪奖励与真实任务目标不一致导致“看起来像专家但不完成任务”。

5. **Q**：什么时候选 GAIL，什么时候选 AIRL 或 DAgger？
   **A**：能频繁获得专家在线回标时 DAgger 更直接；希望恢复可迁移奖励时 AIRL 更合适；只有示范轨迹、没有 reward、且环境可交互时 GAIL 是常见选择。

<!-- course-full-migration:hrl:lesson15:start -->

## 动手学强化学习 · 第15章 模仿学习

教程链接：[模仿学习](https://github.com/boyu-ai/Hands-on-RL/blob/main/第15章-模仿学习.ipynb)

模仿学习（imitation learning）假设存在一个专家智能体，其策略可以看成最优策略，我们就可以直接模仿这个专家在环境中交互的状态动作数据来训练一个策略，并且不需要用到环境提供的奖励信号。目前学术界模仿学习的方法基本上可以分为 3 类：
1. 行为克隆（behavior cloning，BC）
2. 逆强化学习（inverse RL）
3. 生成式对抗模仿学习（generative adversarial imitation learning，GAIL）

```python
import gym
import torch
import torch.nn.functional as F
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import random
import rl_utils
```

### 0. 生成专家数据

首先，我们需要有一定量的专家数据，为此，预先通过 PPO 算法训练出一个表现良好的专家模型，再利用专家模型生成专家数据。

```python
class PolicyNet(nn.Module):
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
    def __init__(self, state_dim:int, hidden_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)
```

```python
class PPO(rl_utils.BasePolicy):
    ''' PPO算法,采用截断方式 '''
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, 
            actor_lr:float, critic_lr:float, lmbda:float, 
            epochs:int, eps:float, gamma:float, device:torch.device
        ):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.critic = ValueNet(state_dim, hidden_dim).to(device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(),
                                                 lr=critic_lr)
        self.gamma = gamma
        self.lmbda = lmbda
        self.epochs = epochs  # 一条序列的数据用来训练轮数
        self.eps = eps  # PPO中截断范围的参数
        self.device = device

    def take_action(self, state:np.ndarray) -> int:
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        probs = self.actor(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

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

        td_target = rewards + self.gamma * self.critic(next_states) * (1 - dones)
        td_delta = td_target - self.critic(states)
        advantage = rl_utils.compute_advantage(
                        self.gamma, self.lmbda, td_delta.cpu()
                    ).to(self.device)
        old_log_probs = torch.log(self.actor(states).gather(1, actions)).detach()

        for _ in range(self.epochs):
            log_probs = torch.log(self.actor(states).gather(1, actions))
            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantage
            surr2 = torch.clamp(ratio, 1 - self.eps, 1 + self.eps) * advantage  # 截断
            actor_loss = torch.mean(-torch.min(surr1, surr2))  # PPO损失函数
            critic_loss = torch.mean(
                            F.mse_loss(self.critic(states), td_target.detach())
                        )
            self.actor_optimizer.zero_grad()
            self.critic_optimizer.zero_grad()
            actor_loss.backward()
            critic_loss.backward()
            self.actor_optimizer.step()
            self.critic_optimizer.step()
```

```python
actor_lr = 1e-3
critic_lr = 1e-2
num_episodes = 500
hidden_dim = 128
gamma = 0.98
lmbda = 0.95
epochs = 10
eps = 0.2
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = 'CartPole-v0'
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
ppo_agent = PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr, lmbda,
            epochs, eps, gamma, device)

return_list = rl_utils.train_on_policy_agent(env, ppo_agent, num_episodes)
```

```python
def sample_expert_data(n_episode:int, expert_agent:rl_utils.BasePolicy):
    states = []
    actions = []
    for episode in range(n_episode):
        state = env.reset()
        done = False
        while not done:
            action = expert_agent.take_action(state)
            states.append(state)
            actions.append(action)
            next_state, reward, done, _ = env.step(action)
            state = next_state
    return np.array(states), np.array(actions)

env.seed(0)
torch.manual_seed(0)
random.seed(0)
n_episode = 1
expert_s, expert_a = sample_expert_data(n_episode, ppo_agent)

n_samples = 30  # 采样30个数据
random_index = random.sample(range(expert_s.shape[0]), n_samples)
expert_s = expert_s[random_index]
expert_a = expert_a[random_index]
```

### 1. 行为克隆 (BC)

行为克隆（BC）就是直接使用监督学习方法，将专家数据中的$s_t$看作样本输入，$a_t$视为标签。若动作是离散的，该损失函数可以是**最大似然估计**得到的。若动作是连续的，该损失函数可以是均方误差函数。

在训练数据量比较大的时候，BC 能够很快地学习到一个不错的策略。例如，围棋人工智能 AlphaGo 就是首先在 16 万盘棋局的 3000 万次落子数据中学习人类选手是如何下棋的，仅仅凭这个行为克隆方法，AlphaGo 的棋力就已经超过了很多业余围棋爱好者。由于 BC 的实现十分简单，因此在很多实际场景下它都可以作为策略预训练的方法。

BC 也存在很大的局限性，该局限在数据量比较小的时候犹为明显。具体来说，由于通过 BC 学习得到的策略只是拿小部分专家数据进行训练，因此 BC 只能在专家数据的状态分布下预测得比较准。然而，强化学习面对的是一个序贯决策问题，通过 BC 学习得到的策略在和环境交互过程中不可能完全学成最优，只要存在一点偏差，就有可能导致下一个遇到的状态是在专家数据中没有见过的。此时，由于没有在此状态（或者比较相近的状态）下训练过，策略可能就会随机选择一个动作，这会导致下一个状态进一步偏离专家策略遇到的的数据分布。最终，该策略在真实环境下不能得到比较好的效果，这被称为行为克隆的**复合误差**（compounding error）问题。

```python
class BehaviorClone:
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, lr:float
        ):
        self.policy = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

    def learn(self, states:np.ndarray, actions:np.ndarray):
        states = torch.tensor(states, dtype=torch.float).to(device)
        actions = torch.tensor(actions).view(-1, 1).to(device)
        log_probs = torch.log(self.policy(states).gather(1, actions))
        bc_loss = torch.mean(-log_probs)  # 最大似然估计

        self.optimizer.zero_grad()
        bc_loss.backward()
        self.optimizer.step()

    def take_action(self, state:torch.Tensor) -> int:
        state = torch.tensor([state], dtype=torch.float).to(device)
        probs = self.policy(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()
```

```python
def test_agent(
        agent:BehaviorClone, env:gym.Env, n_episode:int
    ) -> np.ndarray:
    return_list = []
    for episode in range(n_episode):
        episode_return = 0
        state = env.reset()
        done = False
        while not done:
            action = agent.take_action(state)
            next_state, reward, done, _ = env.step(action)
            state = next_state
            episode_return += reward
        return_list.append(episode_return)
    return np.mean(return_list)
```

```python
env.seed(0)
torch.manual_seed(0)
np.random.seed(0)

lr = 1e-3
bc_agent = BehaviorClone(state_dim, hidden_dim, action_dim, lr)
n_iterations = 1000
batch_size = 64
test_returns = []

with tqdm(total=n_iterations, desc="进度条") as pbar:
    for i in range(n_iterations):
        sample_indices = np.random.randint(
                            low=0, high=expert_s.shape[0], size=batch_size
                        )
        bc_agent.learn(expert_s[sample_indices], expert_a[sample_indices])
        current_return = test_agent(bc_agent, env, 5)
        test_returns.append(current_return)
        if (i + 1) % 10 == 0:
            pbar.set_postfix({'return': '%.3f' % np.mean(test_returns[-10:])})
        pbar.update(1)
```

```python
iteration_list = list(range(len(test_returns)))
plt.plot(iteration_list, test_returns)
plt.xlabel('Iterations')
plt.ylabel('Returns')
plt.title('BC on {}'.format(env_name))
plt.show()
```

我们发现 BC 无法学习到最优策略，这主要是因为在数据量比较少的情况下，学习容易发生过拟合。

### 2. 生成式对抗模仿学习 (GAIL)

GAIL 实质上是模仿了专家策略的**占用度量**，即尽量使得策略在环境中的所有状态动作对的占用度量和专家策略的占用度量一致。为了达成这个目标，策略需要和环境进行交互，收集下一个状态的信息并进一步做出动作。这一点和 BC 不同，BC 完全不需要和环境交互。

GAIL 算法中有一个判别器和一个策略，策略就相当于是生成式对抗网络中的**生成器**（generator），给定一个状态，策略会输出这个状态下应该采取的动作，而**判别器**（discriminator）将状态动作对作为输入，输出一个 0 到 1 之间的实数，表示判别器认为该状态动作对是来自智能体策略而非专家的概率。判别器的目标是尽量将专家数据的输出靠近 0，将模仿者策略的输出靠近 1，这样就可以将两组数据分辨开来。

有了判别器之后，模仿者策略的目标就是其交互产生的轨迹能被判别器误认为专家轨迹。于是，我们可以用判别器的输出来作为奖励函数来训练模仿者策略。具体来说，若模仿者策略在环境中采样到状态$s$，并且采取动作$a$，此时该状态动作对$(s,a)$会输入到判别器$D$中，输出$D(s,a)$的值，然后将奖励设置为$r(s,a)=-\log D(s,a)$。

```python
class Discriminator(nn.Module):
    """
    判别器模型。模型输入为一个状态动作对，输出一个概率标量。
    """
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super(Discriminator, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x:torch.Tensor, a:torch.Tensor) -> torch.Tensor:
        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        return torch.sigmoid(self.fc2(x))
```

```python
class GAIL:
    def __init__(self, 
            agent:rl_utils.BasePolicy, 
            state_dim:int, action_dim:int, hidden_dim:int, lr_d:float
        ):
        self.discriminator = Discriminator(state_dim, hidden_dim, action_dim).to(device)
        self.discriminator_optimizer = torch.optim.Adam(self.discriminator.parameters(), 
                                            lr=lr_d)
        self.agent = agent

    def learn(self, 
            expert_s:np.ndarray, expert_a:np.ndarray, 
            agent_s:np.ndarray, agent_a:np.ndarray, next_s:np.ndarray, dones:np.ndarray
        ):
        expert_states = torch.tensor(expert_s, dtype=torch.float).to(device)
        expert_actions = torch.tensor(expert_a).to(device)
        agent_states = torch.tensor(agent_s, dtype=torch.float).to(device)
        agent_actions = torch.tensor(agent_a).to(device)
        expert_actions = F.one_hot(expert_actions, num_classes=2).float()
        agent_actions = F.one_hot(agent_actions, num_classes=2).float()

        expert_prob = self.discriminator(expert_states, expert_actions)
        agent_prob = self.discriminator(agent_states, agent_actions)
        discriminator_loss = nn.BCELoss()(agent_prob, torch.ones_like(agent_prob)
                        ) + nn.BCELoss()(expert_prob, torch.zeros_like(expert_prob))
        self.discriminator_optimizer.zero_grad()
        discriminator_loss.backward()
        self.discriminator_optimizer.step()

        rewards = -torch.log(agent_prob).detach().cpu().numpy()
        transition_dict = {
            'states': agent_s,
            'actions': agent_a,
            'rewards': rewards,
            'next_states': next_s,
            'dones': dones
        }
        self.agent.update(transition_dict)
```

每一轮迭代中，GAIL 中的策略和环境交互，采样新的状态动作对。基于专家数据和策略新采样的数据，首先训练判别器，然后将判别器的输出转换为策略的奖励信号，指导策略用 PPO 算法做训练。

```python
env.seed(0)
torch.manual_seed(0)
lr_d = 1e-3
agent = PPO(state_dim, hidden_dim, action_dim, actor_lr, critic_lr, lmbda,
            epochs, eps, gamma, device)
gail = GAIL(agent, state_dim, action_dim, hidden_dim, lr_d)
n_episode = 500
return_list = []

with tqdm(total=n_episode, desc="进度条") as pbar:
    for i in range(n_episode):
        episode_return = 0
        state = env.reset()
        done = False
        state_list = []
        action_list = []
        next_state_list = []
        done_list = []
        while not done:
            action = agent.take_action(state)
            next_state, reward, done, _ = env.step(action)
            state_list.append(state)
            action_list.append(action)
            next_state_list.append(next_state)
            done_list.append(done)
            state = next_state
            episode_return += reward
        return_list.append(episode_return)
        gail.learn(
            expert_s, expert_a, np.array(state_list), np.array(action_list),
            np.array(next_state_list), np.array(done_list)
        )
        if (i + 1) % 10 == 0:
            pbar.set_postfix({'return': '%.3f' % np.mean(return_list[-10:])})
        pbar.update(1)
```

```python
iteration_list = list(range(len(return_list)))
plt.plot(iteration_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('GAIL on {}'.format(env_name))
plt.show()
```

在数据样本有限的情况下，BC 不能学习到最优策略，但是 GAIL 在相同的专家数据下可以取得非常好的结果。这一方面归因于 GAIL 的训练目标（拉近策略和专家的占用度量）十分贴合模仿学习任务的目标，避免了 BC 中的复合误差问题；另一方面得益于 GAIL 训练中，策略可以和环境交互出更多的数据，以此训练判别器，进而生成对基于策略“量身定做”的指导奖励信号。

<!-- course-full-migration:hrl:lesson15:end -->

## 推荐学习资源

- [Generative Adversarial Imitation Learning (arXiv:1606.03476)](https://arxiv.org/abs/1606.03476)
- [Adversarial Inverse Reinforcement Learning (arXiv:1710.11248)](https://arxiv.org/abs/1710.11248)
- [A Survey of Imitation Learning: Algorithms, Recent Developments, and Challenges (arXiv:2309.02473)](https://arxiv.org/abs/2309.02473)
- [OpenAI Spinning Up：RL 算法实践](https://spinningup.openai.com/en/latest/)

## 关联技能点

→ `il`、`dagger`、`rl-agent`、`algo-adv`、`decision`、`demo-aug`

