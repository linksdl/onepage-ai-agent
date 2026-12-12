+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GAIL"
skill_id = "gail"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "对抗模仿学习、判别器奖励引导"
math = false
source = "sources/content/skills/gail.md"
+++

# GAIL

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`gail`

## 技能概述

对抗模仿学习、判别器奖励引导

## 关键要点（联网核实）

GAIL（Generative Adversarial Imitation Learning）用判别器区分专家轨迹与策略轨迹，把判别器输出当作奖励引导 RL，无需人工逐状态标注、也显式处理分布偏移。与 BC（仅离线监督）、DAgger（专家在线回标）形成三种模仿学习范式对比；当拿不到专家动作标注、只有专家状态-动作演示时尤为合适。

## 知识点拆解

- **对抗模仿学习**
- **判别器奖励引导**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「对抗模仿学习」的原理与适用场景？
- 能否说清「判别器奖励引导」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/learn-lr-master/3.前沿篇/14.模仿学习.ipynb`（sha `92caa3cfbd1e`）· 14.模仿学习

# 模仿学习

模仿学习（imitation learning）假设存在一个专家智能体，其策略可以看成最优策略，我们就可以直接模仿这个专家在环境中交互的状态动作数据来训练一个策略，并且不需要用到环境提供的奖励信号。目前学术界模仿学习的方法基本上可以分为 3 类：
1. 行为克隆（behavior cloning，BC）
2. 逆强化学习（inverse RL）
3. 生成式对抗模仿学习（generative adversarial imitation learning，GAIL）

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第3章ppt.pdf`（sha `1aa38c5b33ec`）· 第10页

生成式对抗模仿学习（Generative Adversarial Imitation Learning, GAIL）
具身智能之心
www.zdjszx.com
生成对抗模仿学习（Generative Adversarial Imitation Learning, GAIL）是一种基于生成对抗
网络（GAN）的模仿学习方法。它通过对抗训练，学习一个能够模仿专家行为的智能体
核心思想：将模仿学习问题转化为一个生成对抗问题。具体来说，我们训练一个智能体
生成器和一个判别器，智能体试图模仿专家行为，判别器试图区分智能体和专家的轨迹。
通过对抗训练，智能体逐渐学习到接近专家策略的行为。
难以训练：梯度消失、模式崩塌
虽然现在这个方法几乎没人用了，但模仿生成的思想影响深远

### 来源：`AI Basics/动手学强化学习/Hands-on-RL/第15章-模仿学习.ipynb`（sha `931f6d7dd2a8`）· 第15章-模仿学习

```python
class GAIL:
    def __init__(self, agent, state_dim, action_dim, hidden_dim, lr_d):
        self.discriminator = Discriminator(state_dim, hidden_dim,
                                           action_dim).to(device)
        self.discriminator_optimizer = torch.optim.Adam(
            self.discriminator.parameters(), lr=lr_d)
        self.agent = agent

    def learn(self, expert_s, expert_a, agent_s, agent_a, next_s, dones):
        expert_states = torch.tensor(expert_s, dtype=torch.float).to(device)
        expert_actions = torch.tensor(expert_a).to(device)
        agent_states = torch.tensor(agent_s, dtype=torch.float).to(device)
        agent_actions = torch.tensor(agent_a).to(device)
        expert_actions = F.one_hot(expert_actions, num_classes=2).float()
        agent_actions = F.one_hot(agent_actions, num_classes=2).float()

        expert_prob = self.discriminator(expert_states, expert_actions)
        agent_prob = self.discriminator(agent_states, agent_actions)
        discriminator_loss = nn.BCELoss()(
            agent_prob, torch.ones_like(agent_prob)) + nn.BCELoss()(
                expert_prob, torch.zeros_like(expert_prob))
        self.discriminator_optimizer.zero_grad()
        discriminator_loss.backward()
        self.discriminator_optimizer.step()

        rewards = -torch.log(agent_prob).detach().cpu().numpy()
        transition_dict = {
            'states': agent_s,
            'actions': agent_a,
            'rewards': rewards,
            'n

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Imitation Learning/Robust Imitation of Diverse Behaviors.pdf`（sha `a828580aa4df`）· 第3页

As in generative modeling, we can easily apply maximum likelihood to imitation learning. For
instance, if the dynamics are tractable, we can maximize the likelihood of the states directly:
max✓
P
i
PTi
t=1 log p(xi t+1|xi t,⇡✓(xi t)). If a model of the dynamics is unavailable, we can instead
maximize the likelihood of the actions: max✓
P
i
PTi
t=1 log ⇡✓(ai t|xi t). The latter approach is what we referred to as behavioral cloning (BC) in the introduction.
When demonstrations are plentiful, BC is effective [24, 30, 6]. Without abundant data, BC is known
to be inadequate [28, 29, 12]. The inefﬁciencies of BC stem from the sequential nature of the problem.
When using BC, even the slightest errors in mimicking the demonstration behavior can quickly
accumulate as the policy is unrolled. A good policy should correct for mistakes made previously, but
for BC to achieve this, the corrective behaviors have to appear frequently in the training data.
GAIL [12] avoids some of the pitfalls of BC by allowing the agent to interact with the environment and
learn from these interactions. It constructs a reward function using GANs to measure the similarity
between the policy-generated trajectories and the expert trajectories. As in GANs, GAIL adopts the
following objective function
min
✓
max

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Papers/Imitation Learning/Robust Imitation of Diverse Behaviors.pdf`（sha `a828580aa4df`）· 第4页

Action decoder
State decoder
Demonstration state encoder
...
...
...
Autoregressive state model
(given     ,           )
Figure 1: Schematic of the encoder decoder architecture. LEFT: Bidirectional LSTM on demonstra-
tion states, followed by action and state decoders at each time step. RIGHT: State decoder model
within a single time step, that is autoregressive over the state dimensions.
In particular, it conditions on the embedding z and previous state xt1 to generate the vector xt
autoregressively. That is, the autoregression is over the components of the vector xt. Wavenet lessens
the load of the encoder which no longer has to carry information that can be captured by modeling
auto-correlations between components of the state vector . Finally, instead of a Softmax, we use a
mixture of Gaussians as the output of the WaveNet.
3.2 Diverse generative adversarial imitation learning
As pointed out earlier, it is hard for BC policies to mimic experts under environmental perturbations.
Our solution to obtain more robust policies from few demonstrations, which are also capable of
diverse behaviors, is to build on GAIL. Speciﬁcally, to enable GAIL to produce diverse solutions,
we condition the discriminator on the embeddings generated by the VAE encoder and integrate out
the GAIL objective with respect to the variational posterior q(z|x1:T ). Speciﬁcally, we train the
discriminator by optimizing the following objective
max

