+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "策略梯度"
skill_id = "rl-pg"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 5
description = "REINFORCE、基线与方差缩减、探索-利用（ε-greedy/熵正则/参数噪声）、GAE"
math = false
+++

# 策略梯度

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-pg`

## 技能概述

REINFORCE、基线与方差缩减、探索-利用（ε-greedy/熵正则/参数噪声）、GAE

## 学习路径

## 1. REINFORCE算法

REINFORCE 算法是策略梯度乃至强化学习的典型代表，智能体根据当前策略直接和环境交互，通过采样得到的轨迹数据直接计算出策略参数的梯度，进而更新当前策略，使其向最大化策略期望回报的目标靠近。

这种学习方式是典型的从交互中学习，并且其优化的目标（即策略期望回报）正是最终所使用策略的性能，这比基于价值的强化学习算法的优化目标（一般是时序差分误差的最小化）要更加直接。

REINFORCE 算法理论上是能保证局部最优的，它实际上是借助蒙特卡洛方法采样轨迹来估计动作价值，这种做法的一大优点是可以得到无偏的梯度。但是，正是因为使用了蒙特卡洛方法，REINFORCE 算法的梯度估计的方差很大，可能会造成一定程度上的不稳定，这也是 Actor-Critic 算法要解决的问题。

在计算策略梯度的公式中，我们需要用到Q值函数，可以用多种方式对它进行估计，REINFORCE 算法便是采用了蒙特卡洛方法来估计Q值函数。

<!-- course-full-migration:hrl:lesson9:start -->

## 动手学强化学习 · 第9章 策略梯度算法

教程链接：[策略梯度算法](https://github.com/boyu-ai/Hands-on-RL/blob/main/第9章-策略梯度算法.ipynb)

基于值函数的方法主要是学习值函数，然后根据值函数导出一个策略，学习过程中并不存在一个显式的策略；而基于策略的方法则是直接显式地学习一个目标策略。

基于策略的方法首先需要将策略参数化。我们可以用一个线性模型或者神经网络模型来为这样一个策略函数建模，输入某个状态，然后输出一个动作的概率分布。我们的目标是要寻找一个最优策略并最大化这个策略在环境中的期望回报。

策略梯度算法为在线策略（on-policy）算法，即必须使用当前策略采样得到的数据来计算梯度。在每一个状态下，梯度的修改是让策略更多地去采样到*带来较高Q值的动作*，更少地去采样到带来较低Q值的动作。

### 1. REINFORCE算法

REINFORCE 算法是策略梯度乃至强化学习的典型代表，智能体根据当前策略直接和环境交互，通过采样得到的轨迹数据直接计算出策略参数的梯度，进而更新当前策略，使其向最大化策略期望回报的目标靠近。

这种学习方式是典型的从交互中学习，并且其优化的目标（即策略期望回报）正是最终所使用策略的性能，这比基于价值的强化学习算法的优化目标（一般是时序差分误差的最小化）要更加直接。

REINFORCE 算法理论上是能保证局部最优的，它实际上是借助蒙特卡洛方法采样轨迹来估计动作价值，这种做法的一大优点是可以得到无偏的梯度。但是，正是因为使用了蒙特卡洛方法，REINFORCE 算法的梯度估计的方差很大，可能会造成一定程度上的不稳定，这也是 Actor-Critic 算法要解决的问题。

在计算策略梯度的公式中，我们需要用到Q值函数，可以用多种方式对它进行估计，REINFORCE 算法便是采用了蒙特卡洛方法来估计Q值函数。

```python
import gym
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import rl_utils
```

```python
class PolicyNet(nn.Module):
    """
    定义策略网络，其输入是某个状态，输出则是该状态下的动作概率分布。
    """
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        """
        这里采用在离散动作空间上的 softmax() 函数来实现一个可学习的多项分布(multinomial distribution)。
        """
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=1)
```

```python
class REINFORCE:
    """
    REINFORCE 算法
    """
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, 
            learning_rate:float, gamma:float, 
            device:torch.device
        ):
        self.policy_net = PolicyNet(state_dim, hidden_dim, action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=learning_rate)  # 使用Adam优化器
        self.gamma = gamma  # 折扣因子
        self.device = device

    def take_action(self, state:np.ndarray) -> int:
        """根据动作概率分布随机采样"""
        state = torch.tensor(np.array([state]), dtype=torch.float).to(self.device)
        probs = self.policy_net(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

    def update(self, transition_dict:dict):
        reward_list = transition_dict['rewards']
        state_list = transition_dict['states']
        action_list = transition_dict['actions']

        G = 0
        self.optimizer.zero_grad()
        for i in reversed(range(len(reward_list))):  # 从最后一步算起
            reward = reward_list[i]
            state = torch.tensor(np.array([state_list[i]]), dtype=torch.float).to(self.device)
            action = torch.tensor(np.array([action_list[i]])).view(-1, 1).to(self.device)
            log_prob = torch.log(self.policy_net(state).gather(1, action))
            G = self.gamma * G + reward
            loss = -log_prob * G  # 每一步的损失函数
            loss.backward()  # 反向传播计算梯度
        self.optimizer.step()  # 梯度下降
```

```python
learning_rate = 1e-3
num_episodes = 1000
hidden_dim = 128
gamma = 0.98
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

env_name = "CartPole-v0"
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = REINFORCE(state_dim, hidden_dim, action_dim, learning_rate, gamma, device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            transition_dict = {
                'states': [],
                'actions': [],
                'next_states': [],
                'rewards': [],
                'dones': []
            }
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done, _ = env.step(action)
                transition_dict['states'].append(state)
                transition_dict['actions'].append(action)
                transition_dict['next_states'].append(next_state)
                transition_dict['rewards'].append(reward)
                transition_dict['dones'].append(done)
                state = next_state
                episode_return += reward
            return_list.append(episode_return)
            agent.update(transition_dict)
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
plt.title('REINFORCE on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('REINFORCE on {}'.format(env_name))
plt.show()
```

可以看到，随着收集到的轨迹越来越多，REINFORCE 算法有效地学习到了最优策略。不过，相比于前面的 DQN 算法，REINFORCE 算法使用了更多的序列，这是因为 REINFORCE 算法是一个在线策略算法，之前收集到的轨迹数据不会被再次利用。此外，REINFORCE 算法的性能也有一定程度的波动，这主要是因为每条采样轨迹的回报值波动比较大，这也是 REINFORCE 算法主要的不足。

<!-- course-full-migration:hrl:lesson9:end -->

<!-- course-full-migration:hrl-code:lesson9:start -->

## 动手学强化学习 · 第9章 策略梯度算法 · 代码

```python
import gym
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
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
class REINFORCE:
    def __init__(self, state_dim, hidden_dim, action_dim, learning_rate, gamma,
                 device):
        self.policy_net = PolicyNet(state_dim, hidden_dim,
                                    action_dim).to(device)
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(),
                                          lr=learning_rate)  # 使用Adam优化器
        self.gamma = gamma  # 折扣因子
        self.device = device

    def take_action(self, state):  # 根据动作概率分布随机采样
        state = torch.tensor([state], dtype=torch.float).to(self.device)
        probs = self.policy_net(state)
        action_dist = torch.distributions.Categorical(probs)
        action = action_dist.sample()
        return action.item()

    def update(self, transition_dict):
        reward_list = transition_dict['rewards']
        state_list = transition_dict['states']
        action_list = transition_dict['actions']

        G = 0
        self.optimizer.zero_grad()
        for i in reversed(range(len(reward_list))):  # 从最后一步算起
            reward = reward_list[i]
            state = torch.tensor([state_list[i]],
                                 dtype=torch.float).to(self.device)
            action = torch.tensor([action_list[i]]).view(-1, 1).to(self.device)
            log_prob = torch.log(self.policy_net(state).gather(1, action))
            G = self.gamma * G + reward
            loss = -log_prob * G  # 每一步的损失函数
            loss.backward()  # 反向传播计算梯度
        self.optimizer.step()  # 梯度下降
```

```python
learning_rate = 1e-3
num_episodes = 1000
hidden_dim = 128
gamma = 0.98
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

env_name = "CartPole-v0"
env = gym.make(env_name)
env.seed(0)
torch.manual_seed(0)
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = REINFORCE(state_dim, hidden_dim, action_dim, learning_rate, gamma,
                  device)

return_list = []
for i in range(10):
    with tqdm(total=int(num_episodes / 10), desc='Iteration %d' % i) as pbar:
        for i_episode in range(int(num_episodes / 10)):
            episode_return = 0
            transition_dict = {
                'states': [],
                'actions': [],
                'next_states': [],
                'rewards': [],
                'dones': []
            }
            state = env.reset()
            done = False
            while not done:
                action = agent.take_action(state)
                next_state, reward, done, _ = env.step(action)
                transition_dict['states'].append(state)
                transition_dict['actions'].append(action)
                transition_dict['next_states'].append(next_state)
                transition_dict['rewards'].append(reward)
                transition_dict['dones'].append(done)
                state = next_state
                episode_return += reward
            return_list.append(episode_return)
            agent.update(transition_dict)
            if (i_episode + 1) % 10 == 0:
                pbar.set_postfix({
                    'episode':
                    '%d' % (num_episodes / 10 * i + i_episode + 1),
                    'return':
                    '%.3f' % np.mean(return_list[-10:])
                })
            pbar.update(1)

# Iteration 0: 100%|██████████| 100/100 [00:04<00:00, 23.88it/s, episode=100,
# return=55.500]
# Iteration 1: 100%|██████████| 100/100 [00:08<00:00, 10.45it/s, episode=200,
# return=75.300]
# Iteration 2: 100%|██████████| 100/100 [00:16<00:00,  4.75it/s, episode=300,
# return=178.800]
# Iteration 3: 100%|██████████| 100/100 [00:20<00:00,  4.90it/s, episode=400,
# return=164.600]
# Iteration 4: 100%|██████████| 100/100 [00:21<00:00,  4.58it/s, episode=500,
# return=156.500]
# Iteration 5: 100%|██████████| 100/100 [00:21<00:00,  4.73it/s, episode=600,
# return=187.400]
# Iteration 6: 100%|██████████| 100/100 [00:22<00:00,  4.40it/s, episode=700,
# return=194.500]
# Iteration 7: 100%|██████████| 100/100 [00:23<00:00,  4.24it/s, episode=800,
# return=200.000]
# Iteration 8: 100%|██████████| 100/100 [00:23<00:00,  4.33it/s, episode=900,
# return=200.000]
# Iteration 9: 100%|██████████| 100/100 [00:22<00:00,  4.14it/s, episode=1000,
# return=186.100]
```

```python
episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('REINFORCE on {}'.format(env_name))
plt.show()

mv_return = rl_utils.moving_average(return_list, 9)
plt.plot(episodes_list, mv_return)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('REINFORCE on {}'.format(env_name))
plt.show()
```

<!-- course-full-migration:hrl-code:lesson9:end -->

<!-- course-full-migration:rl-book:ch13 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 13 Policy Gradient Methods

In this chapter we consider something new. So far in this book almost all the methods
have been action-value methods; they learned the values of actions and then selected
actions based on their estimated action values1; their policies would not even exist without
the action-value estimates. In this chapter we consider methods that instead learn a
parameterized policy that can select actions without consulting a value function. A value
function may still be used to learn the policy parameter, but is not required for action
selection. We use the notation θ 2Rd0 for the policy’s parameter vector. Thus we write
π(a|s, θ)=Pr{At = a | St = s, θt = θ} for the probability that action a is taken at time t
given that the environment is in state s at time t with parameter θ.Ifamethodusesa
learned value function as well, then the value function’s weight vector is denoted w 2Rd
as usual, as in ^v(s,w).
In this chapter we consider methods for learning the policy parameter based on the
gradient of some scalar performance measure J(θ) with respect to the policy parameter.
These methods seek to maximize performance, so their updates approximate gradient
ascent in J:
θt+1 = θt + ff \rJ(θt), (13.1)
where \rJ(θt) 2Rd0 is a stochastic estimate whose expectation approximates the gradient
of the performance measure with respect to its argument θt. All methods that follow
this general schema we call policy gradient methods, whether or not they also learn an
approximate value function. Methods that learn approximations to both policy and value
functions are often called actor–critic methods, where ‘actor’ is a reference to the learned
policy, and ‘critic’ refers to the learned value function, usually a state-value function.
First we treat the episodic case, in which performance is defined as the value of the start
state under the parameterized policy, before going on to consider the continuing case, in
1The lone exception is the gradient bandit algorithms of Section 2.8. In fact, that section goes through
many of the same steps, in the single-state bandit case, as we go through here for full MDPs. Reviewing
that section would be good preparation for fully understanding this chapter.
which performance is defined as the average reward rate, as in Section 10.3. In the end,
we are able to express the algorithms for both cases in very similar terms.
#### 13.1 Policy Approximation and its Advantages

In policy gradient methods, the policy can be parameterized in any way, as long as
π(a|s, θ) is differentiable with respect to its parameters, that is, as long as rπ(a|s, θ)(the
column vector of partial derivatives of π(a|s, θ) with respect to the components of θ)exists
and is finite for all s 2S, a 2A(s), and θ 2Rd0 . In practice, to ensure exploration we
generally require that the policy never becomes deterministic (i.e., that π(a|s, θ) 2(0, 1),
for all s, a, θ). In this section we introduce the most common parameterization for
discrete action spaces and point out the advantages it offers over action-value methods.
Policy-based methods also offer useful ways of dealing with continuous action spaces, as
we describe later in Section 13.7.
If the action space is discrete and not too large, then a natural and common kind of
parameterization is to form parameterized numerical preferences h(s, a, θ) 2R for each
state–action pair. The actions with the highest preferences in each state are given the
highest probabilities of being selected, for example, according to an exponential soft-max
distribution:
π(a|s, θ) .= eh(s,a,θ) P
b eh(s,b,θ) , (13.2)
where e π2.71828 is the base of the natural logarithm. Note that the denominator here
is just what is required so that the action probabilities in each state sum to one. We call
this kind of policy parameterization soft-max in action preferences.
The action preferences themselves can be parameterized arbitrarily. For example, they
might be computed by a deep artificial neural network (ANN), where θ is the vector
of all the connection weights of the network (as in the AlphaGo system described in
Section 16.6). Or the preferences could simply be linear in features,
h(s, a, θ)=θ>x(s, a), (13.3)
using feature vectors x(s, a) 2Rd0 constructed by any of the methods described in
Section 9.5.
One advantage of parameterizing policies according to the soft-max in action preferences
is that the approximate policy can approach a deterministic policy, whereas with "-greedy
action selection over action values there is always an " probability of selecting a random
action. Of course, one could select according to a soft-max distribution based on action
values, but this alone would not allow the policy to approach a deterministic policy.
Instead, the action-value estimates would converge to their corresponding true values,
which would differ by a finite amount, translating to specific probabilities other than 0 and
1. If the soft-max distribution included a temperature parameter, then the temperature
could be reduced over time to approach determinism, but in practice it would be diγcult
to choose the reduction schedule, or even the initial temperature, without more prior
knowledge of the true action values than we would like to assume. Action preferences
are different because they do not approach specific values; instead they are driven to
produce the optimal stochastic policy. If the optimal policy is deterministic, then the
preferences of the optimal actions will be driven infinitely higher than all suboptimal
actions (if permitted by the parameterization).
A second advantage of parameterizing policies according to the soft-max in action
preferences is that it enables the selection of actions with arbitrary probabilities. In
problems with significant function approximation, the best approximate policy may be
stochastic. For example, in card games with imperfect information the optimal play is
often to do two different things with specific probabilities, such as when bluγng in Poker.
Action-value methods have no natural way of finding stochastic optimal policies, whereas
policy approximating methods can, as shown in Example 13.1.
Example 13.1 Short corridor with switched actions
Consider the small corridor gridworld shown inset in the graph below. The reward
is γ1 per step, as usual. In each of the three nonterminal states there are only
two actions, right and left. These actions have their usual consequences in the
first and third states (left causes no movement in the first state), but in the
second state they are reversed, so that right moves to the left and left moves to
the right. The problem is diγcult because all the states appear identical under
the function approximation. In particular, we define x(s, right)=[1, 0]> and
x(s, left)=[0, 1]>, for all s. An action-value method with "-greedy action selection
is forced to choose between just two policies: choosing right with high probability
1 γ"/2 on all steps or choosing left with the same high probability on all time
steps. If " =0.1, then these two policies achieve a value (at the start state)
of less than γ44 and γ82, respectively, as shown in the graph. A method can
do significantly better if it can learn a specific probability with which to select
right. The best probability is about 0.59, which achieves a value of about γ11.6.
probability of right action
-11.6
0.1 0.2
-20
-40
-60
-80
-100
0.3 0.40 0.6 0.7 0.8 0.90.5 1
γ-greedy left 
γ-greedy right 
optimal
stochastic
policy 
J(θ)=vπθ(S)
GS
Perhaps the simplest advantage that policy parameterization may have over action-
value parameterization is that the policy may be a simpler function to approximate.
Problems vary in the complexity of their policies and action-value functions. For some,
the action-value function is simpler and thus easier to approximate. For others, the policy
is simpler. In the latter case a policy-based method will typically learn faster and yield a
superior asymptotic policy (as in Tetris; see S ̧im ̧sek, Alg ́orta, and Kothiyal, 2016).
Finally, we note that the choice of policy parameterization is sometimes a good way
of injecting prior knowledge about the desired form of the policy into the reinforcement
learning system. This is often the most important reason for using a policy-based learning
method.
Exercise 13.1 Use your knowledge of the gridworld and its dynamics to determine an
exact symbolic expression for the optimal probability of selecting the right action in
Example 13.1. ∗
#### 13.2 The Policy Gradient Theorem

In addition to the practical advantages of policy parameterization over "-greedy action
selection, there is also an important theoretical advantage. With continuous policy
parameterization the action probabilities change smoothly as a function of the learned
parameter, whereas in "-greedy selection the action probabilities may change dramatically
for an arbitrarily small change in the estimated action values, if that change results in a
different action having the maximal value. Largely because of this, stronger convergence
guarantees are available for policy-gradient methods than for action-value methods. In
particular, it is the continuity of the policy dependence on the parameters that enables
policy-gradient methods to approximate gradient ascent (13.1).
The episodic and continuing cases define the performance measure, J(θ), differently
and thus have to be treated separately to some extent. Nevertheless, we will try to
present both cases uniformly, and we develop a notation so that the major theoretical
results can be described with a single set of equations.
In this section we treat the episodic case, for which we define the performance measure
as the value of the start state of the episode. We can simplify the notation without
losing any meaningful generality by assuming that every episode starts in some particular
(non-random) state s0. Then, in the episodic case we define performance as
J(θ) .= vπθ (s0), (13.4)
where vπθ is the true value function for πθ , the policy determined by θ. From here on in
our discussion we will assume no discounting (γ = 1) for the episodic case, although for
completeness we do include the possibility of discounting in the boxed algorithms.
With function approximation it may seem challenging to change the policy parameter
in a way that ensures improvement. The problem is that performance depends on both
the action selections and the distribution of states in which those selections are made,
and that both of these are affected by the policy parameter. Given a state, the effect of
the policy parameter on the actions, and thus on reward, can be computed in a relatively
straightforward way from knowledge of the parameterization. But the effect of the policy
Proof of the Policy Gradient Theorem (episodic case)
With just elementary calculus and re-arranging of terms, we can prove the policy
gradient theorem from first principles. To keep the notation simple, we leave it
implicit in all cases that π is a function of θ, and all gradients are also implicitly
with respect to θ. First note that the gradient of the state-value function can be
written in terms of the action-value function as
rvπ (s)=r
"X
a
π(a|s)qπ (s, a)
#
, for all s 2S (Exercise 3.18)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)rqπ (s, a)
i
(product rule of calculus)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)r
X
s0 ,r
p(s0,r|s, a) γ r + vπ (s0) γi
(Exercise 3.19 and Equation 3.2)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)
X
s0
p(s0 |s, a)rvπ (s0) i (Eq. 3.4)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)
X
s0
p(s0 |s, a) (unrolling)
X
a0
×
rπ(a0|s0)qπ (s0,a0)+π(a0|s0) X
s00
p(s00 |s0,a0)rvπ (s00) ∗i
=
X
x2S
1X
k=0
Pr(s !x, k, π)
X
a
rπ(a|x)qπ (x, a),
after repeated unrolling, where Pr(s !x, k, π) is the probability of transitioning
from state s to state x in k steps under policy π. It is then immediate that
rJ(θ)=rvπ (s0)
=
X
s
 1X
k=0
Pr(s0 !s, k, π)
!X
a
rπ(a|s)qπ (s, a)
=
X
s
)(s)
X
a
rπ(a|s)qπ (s, a) (box page 199)
=
X
s0
)(s0) X
s
)(s)P
s0 )(s0)
X
a
rπ(a|s)qπ (s, a)
=
X
s0
)(s0) X
s
μ(s)
X
a
rπ(a|s)qπ (s, a) (Eq. 9.3)
/
X
s
μ(s)
X
a
rπ(a|s)qπ (s, a)(Q.E.D.)
on the state distribution is a function of the environment and is typically unknown. How
can we estimate the performance gradient with respect to the policy parameter when the
gradient depends on the unknown effect of policy changes on the state distribution?
Fortunately, there is an excellent theoretical answer to this challenge in the form of
the policy gradient theorem, which provides an analytic expression for the gradient of
performance with respect to the policy parameter (which is what we need to approximate
for gradient ascent (13.1)) that does not involve the derivative of the state distribution.
The policy gradient theorem for the episodic case establishes that
rJ(θ) /
X
s
μ(s)
X
a
qπ (s, a)rπ(a|s, θ), (13.5)
where the gradients are column vectors of partial derivatives with respect to the compo-
nents of θ, and π denotes the policy corresponding to parameter vector θ. The symbol /
here means “proportional to”. In the episodic case, the constant of proportionality is the
average length of an episode, and in the continuing case it is 1, so that the relationship is
actually an equality. The distribution μ here (as in Chapters 9 and 10) is the on-policy
distribution under π (see page 199). The policy gradient theorem is proved for the
episodic case in the box on the previous page.
#### 13.3 REINFORCE: Monte Carlo Policy Gradient

We are now ready to derive our first policy-gradient learning algorithm. Recall our overall
strategy of stochastic gradient ascent (13.1), which requires a way to obtain samples such
that the expectation of the sample gradient is proportional to the actual gradient of the
performance measure as a function of the parameter. The sample gradients need only be
proportional to the gradient because any constant of proportionality can be absorbed
into the step size ff, which is otherwise arbitrary. The policy gradient theorem gives an
exact expression proportional to the gradient; all that is needed is some way of sampling
whose expectation equals or approximates this expression. Notice that the right-hand
side of the policy gradient theorem is a sum over states weighted by how often the states
occur under the target policy π;ifπ is followed, then states will be encountered in these
proportions. Thus
rJ(θ) /
X
s
μ(s)
X
a
qπ (s, a)rπ(a|s, θ)
= Eπ
"X
a
qπ (St,a)rπ(a|St, θ)
#
. (13.6)
We could stop here and instantiate our stochastic gradient-ascent algorithm (13.1) as
θt+1
.= θt + ff X
a
^q(St,a,w)rπ(a|St, θ), (13.7)
where ^q is some learned approximation to qπ . This algorithm, which has been called
an all-actions method because its update involves all of the actions, is promising and
deserving of further study, but our current interest is the classical REINFORCE algorithm
(Willams, 1992) whose update at time t involves just At, the one action actually taken at
time t.
We continue our derivation of REINFORCE by introducing At in the same way as we
introduced St in (13.6)—by replacing a sum over the random variable’s possible values
by an expectation under π, and then sampling the expectation. Equation (13.6) involves
an appropriate sum over actions, but each term is not weighted by π(a|St, θ) as is needed
for an expectation under π. So we introduce such a weighting, without changing the
equality, by multiplying and then dividing the summed terms by π(a|St, θ). Continuing
from (13.6), we have
rJ(θ) /Eπ
"X
a
π(a|St, θ)qπ (St,a) rπ(a|St, θ) π(a|St, θ)
#
= Eπ
[
qπ (St,At) rπ(At|St, θ) π(At|St, θ) γ (replacing a by the sample At ∼π)
= Eπ
[
Gt
rπ(At|St, θ)
π(At|St, θ)
γ
, (because Eπ[Gt|St,At]=qπ (St,At))
where Gt is the return as usual. The final expression in brackets is exactly what is needed,
a quantity that can be sampled on each time step whose expectation is proportional
to the gradient. Using this sample to instantiate our generic stochastic gradient ascent
algorithm (13.1) yields the REINFORCE update:
θt+1
.= θt + ffGt rπ(At|St, θt) π(At|St, θt) . (13.8)
This update has an intuitive appeal. Each increment is proportional to the product of a
return Gt and a vector, the gradient of the probability of taking the action actually taken
divided by the probability of taking that action. The vector is the direction in parameter
space that most increases the probability of repeating the action At on future visits
to state St. The update increases the parameter vector in this direction proportional
to the return, and inversely proportional to the action probability. The former makes
sense because it causes the parameter to move most in the directions that favor actions
that yield the highest return. The latter makes sense because otherwise actions that are
selected frequently are at an advantage (the updates will be more often in their direction)
and might win out even if they do not yield the highest return.
Note that REINFORCE uses the complete return from time t, which includes all
future rewards up until the end of the episode. In this sense REINFORCE is a Monte
Carlo algorithm and is well defined only for the episodic case with all updates made in
retrospect after the episode is completed (like the Monte Carlo algorithms in Chapter 5).
This is shown explicitly in the boxed algorithm on the next page.
Notice that the update in the last line of pseudocode appears rather different from
the REINFORCE update rule (13.8). One difference is that the pseudocode uses the
compact expression rln π(At|St, θt) for the fractional vector rπ(At |St ,θt ) π(At |St ,θt ) in (13.8). That
these two expressions for the vector are equivalent follows from the identity rln x = rx x .
This vector has been given several names and notations in the literature; we will refer
to it simply as the eligibility vector. Note that it is the only place that the policy
parameterization appears in the algorithm.
REINFORCE: Monte-Carlo Policy-Gradient Control (episodic) for π∗
Input: a differentiable policy parameterization π(a|s, θ)
Algorithm parameter: step size ff>0
Initialize policy parameter θ 2Rd0 (e.g., to 0)
Loop forever (for each episode):
Generate an episode S0,A0,R1,...,ST γ1,AT γ1,RT , following π(·|·, θ)
Loop for each step of the episode t =0, 1,...,T γ1:
G  PT k=t+1 γkγtγ1Rk (Gt)
θ  θ + ffγt Grln π(At|St, θ)
The second difference between the pseudocode update and the REINFORCE update
equation (13.8) is that the former includes a factor of γt. This is because, as mentioned
earlier, in the text we are treating the non-discounted case (γ = 1) while in the boxed
algorithms we are giving the algorithms for the general discounted case. All of the ideas
go through in the discounted case with appropriate adjustments (including to the box on
page 199) but involve additional complexity that distracts from the main ideas.
∗Exercise 13.2 Generalize the box on page 199, the policy gradient theorem (13.5),the
proof of the policy gradient theorem (page 325), and the steps leading to the REINFORCE
update equation (13.8), so that (13.8) ends up with a factor of γt and thus aligns with
the general algorithm given in the pseudocode. ∗
Figure 13.1 shows the performance of REINFORCE on the short-corridor gridworld
from Example 13.1.
ff=2γ13
ff=2γ12
Episode
10008006004002001
-80
-90
-60
-40
-20
-10
Total reward
on episode
averaged over 100 runs
G0
v∗(s0)
ff=2γ14
Figure 13.1: REINFORCE on the short-corridor gridworld (Example 13.1). With a good step
size, the total reward per episode approaches the optimal value of the start state.
As a stochastic gradient method, REINFORCE has good theoretical convergence
properties. By construction, the expected update over an episode is in the same direction
as the performance gradient. This assures an improvement in expected performance for
suγciently small ff, and convergence to a local optimum under standard stochastic approx-
imation conditions for decreasing ff. However, as a Monte Carlo method REINFORCE
may be of high variance and thus produce slow learning.
Exercise 13.3 In Section 13.1 we considered policy parameterizations using the soft-max in
action preferences (13.2) with linear action preferences (13.3). For this parameterization,
prove that the eligibility vector is
rln π(a|s, θ)=x(s, a) γ
X
b
π(b|s, θ)x(s, b), (13.9)
using the definitions and elementary calculus. ∗
#### 13.4 REINFORCE with Baseline

The policy gradient theorem (13.5) can be generalized to include a comparison of the
action value to an arbitrary baseline b(s):
rJ(θ) /
X
s
μ(s)
X
a
(
qπ (s, a) γb(s)
)
rπ(a|s, θ). (13.10)
The baseline can be any function, even a random variable, as long as it does not vary
with a; the equation remains valid because the subtracted quantity is zero:
X
a
b(s)rπ(a|s, θ)=b(s)r
X
a
π(a|s, θ)=b(s)r1=0.
The policy gradient theorem with baseline (13.10) can be used to derive an update
rule using similar steps as in the previous section. The update rule that we end up with
is a new version of REINFORCE that includes a general baseline:
θt+1
.= θt + ff ( Gt γb(St) )rπ(At|St, θt) π(At|St, θt) . (13.11)
Because the baseline could be uniformly zero, this update is a strict generalization of
REINFORCE. In general, the baseline leaves the expected value of the update unchanged,
but it can have a large effect on its variance. For example, we saw in Section 2.8 that an
analogous baseline can significantly reduce the variance (and thus speed the learning) of
gradient bandit algorithms. In the bandit algorithms the baseline was just a number (the
average of the rewards seen so far), but for MDPs the baseline should vary with state.
In some states all actions have high values and we need a high baseline to differentiate
the higher valued actions from the less highly valued ones; in other states all actions will
have low values and a low baseline is appropriate.
One natural choice for the baseline is an estimate of the state value, ^v(St,w), where
w 2Rd is a weight vector learned by one of the methods presented in previous chapters.
Because REINFORCE is a Monte Carlo method for learning the policy parameter, θ,
it seems natural to also use a Monte Carlo method to learn the state-value weights, w.
A complete pseudocode algorithm for REINFORCE with baseline using such a learned
state-value function as the baseline is given in the box below.
REINFORCE with Baseline (episodic), for estimating πθ ππ∗
Input: a differentiable policy parameterization π(a|s, θ)
Input: a differentiable state-value function parameterization ^v(s,w)
Algorithm parameters: step sizes ffθ > 0, ffw > 0
Initialize policy parameter θ 2Rd0 and state-value weights w 2Rd (e.g., to 0)
Loop forever (for each episode):
Generate an episode S0,A0,R1,...,ST γ1,AT γ1,RT , following π(·|·, θ)
Loop for each step of the episode t =0, 1,...,T γ1:
G  PT k=t+1 γkγtγ1Rk (Gt)
γ  G γ^v(St,w)
w  w + ffw γ r^v(St,w)
θ  θ + ffθ γt γ rln π(At|St, θ)
This algorithm has two step sizes, denoted ffθ and ffw (where ffθ is the ff in (13.11)).
Choosing the step size for values (here ffw) is relatively easy; in the linear case we have
rules of thumb for setting it, such as ffw =0.1/E × kr^v(St,w)k2 μ ∗ (see Section 9.6). It is
much less clear how to set the step size for the policy parameters, ffθ , whose best value
depends on the range of variation of the rewards and on the policy parameterization.
ff=2γ13
Episode
10008006004002001
-80
-90
-60
-40
-20
-10 v∗(s0)
REINFORCE
REINFORCE with baseline
ff=2γ9
ffθ=2γ9,ffw=2γ6
Total reward
on episode
averaged over 100 runs
G0
Figure 13.2: Adding a baseline to REINFORCE can make it learn much faster, as illus-
trated here on the short-corridor gridworld (Example 13.1). The step size used here for plain
REINFORCE is that at which it performs best (to the nearest power of two; see Figure 13.1).
Figure 13.2 compares the behavior of REINFORCE with and without a baseline on
the short-corridor gridword (Example 13.1). Here the approximate state-value function
used in the baseline is ^v(s,w)=w. That is, w is a single component, w.
#### 13.5 Actor–Critic Methods

In REINFORCE with baseline, the learned state-value function estimates the value of
the first state of each state transition. This estimate sets a baseline for the subsequent
return, but is made prior to the transition’s action and thus cannot be used to assess that
action. In actor–critic methods, on the other hand, the state-value function is applied
also to the second state of the transition. The estimated value of the second state, when
discounted and added to the reward, constitutes the one-step return, Gt:t+1,whichisa
useful estimate of the actual return and thus is a way of assessing the action. As we have
seen in the TD learning of value functions throughout this book, the one-step return is
often superior to the actual return in terms of its variance and computational congeniality,
even though it introduces bias. We also know how we can flexibly modulate the extent
of the bias with n-step returns and eligibility traces (Chapters 7 and 12). When the
state-value function is used to assess actions in this way it is called a critic, and the
overall policy-gradient method is termed an actor–critic method. Note that the bias in
the gradient estimate is not due to bootstrapping as such; the actor would be biased even
if the critic was learned by a Monte Carlo method.
First consider one-step actor–critic methods, the analog of the TD methods introduced
in Chapter 6 such as TD(0), Sarsa(0), and Q-learning. The main appeal of one-step
methods is that they are fully online and incremental, yet avoid the complexities of
eligibility traces. They are a special case of the eligibility trace methods, but easier
to understand. One-step actor–critic methods replace the full return of REINFORCE
(13.11) with the one-step return (and use a learned state-value function as the baseline)
as follows:
θt+1
.= θt + ff ( Gt:t+1 γ^v(St,w) )rπ(At|St, θt) π(At|St, θt) (13.12)
= θt + ff
(
Rt+1 + γ^v(St+1,w) γ^v(St,w)
)rπ(At|St, θt)
π(At|St, θt) (13.13)
= θt + ffγt
rπ(At|St, θt)
π(At|St, θt) . (13.14)
The natural state-value-function learning method to pair with this is semi-gradient TD(0).
Pseudocode for the complete algorithm is given in the box at the top of the next page.
Note that it is now a fully online, incremental algorithm, with states, actions, and rewards
processed as they occur and then never revisited.
One-step Actor–Critic (episodic), for estimating πθ ππ∗
Input: a differentiable policy parameterization π(a|s, θ)
Input: a differentiable state-value function parameterization ^v(s,w)
Parameters: step sizes ffθ > 0, ffw > 0
Initialize policy parameter θ 2Rd0 and state-value weights w 2Rd (e.g., to 0)
Loop forever (for each episode):
Initialize S (first state of episode)
I  1
Loop while S is not terminal (for each time step):
A ∼π(·|S, θ)
Take action A, observe S0,R
γ  R + γ ^v(S0,w) γ^v(S,w)(ifS0 is terminal, then ^v(S0,w) .= 0)
w  w + ffw γ r^v(S,w)
θ  θ + ffθ Iγrln π(A|S, θ)
I  γI
S  S0
The generalizations to the forward view of n-step methods and then to a γ-return
algorithm are straightforward. The one-step return in (13.12) is merely replaced by Gt:t+n
or Gγ t respectively. The backward view of the γ-return algorithm is also straightforward,
using separate eligibility traces for the actor and critic, each after the patterns in
Chapter 12. Pseudocode for the complete algorithm is given in the box below.
Actor–Critic with Eligibility Traces (episodic), for estimating πθ ππ∗
Input: a differentiable policy parameterization π(a|s, θ)
Input: a differentiable state-value function parameterization ^v(s,w)
Parameters: trace-decay rates γθ 2[0, 1], γw 2[0, 1]; step sizes ffθ > 0, ffw > 0
Initialize policy parameter θ 2Rd0 and state-value weights w 2Rd (e.g., to 0)
Loop forever (for each episode):
Initialize S (first state of episode)
zθ  0 (d0-component eligibility trace vector)
zw  0 (d-component eligibility trace vector)
I  1
Loop while S is not terminal (for each time step):
A ∼π(·|S, θ)
Take action A, observe S0,R
γ  R + γ ^v(S0,w) γ^v(S,w)(ifS0 is terminal, then ^v(S0,w) .= 0)
zw  γγwzw + r^v(S,w)
zθ  γγθ zθ + I rln π(A|S, θ)
w  w + ffw γ zw
θ  θ + ffθ γ zθ
I  γI
S  S0
#### 13.6 Policy Gradient for Continuing Problems

As discussed in Section 10.3, for continuing problems without episode boundaries we need
to define performance in terms of the average rate of reward per time step:
J(θ) .= r(π) .=lim
h!1
1
h
hX
t=1
E[Rt | S0,A0:tγ1 ∼π] (13.15)
=lim
t!1
E[Rt | S0,A0:tγ1 ∼π]
=
X
s
μ(s)
X
a
π(a|s)
X
s0,r
p(s0,r|s, a)r,
where μ is the steady-state distribution under π, μ(s) .=limt!1 Pr{St = s|A0:t ∼π},
which is assumed to exist and to be independent of S0 (an ergodicity assumption).
Remember that this is the special distribution under which, if you select actions according
to π, you remain in the same distribution:
X
s
μ(s)
X
a
π(a|s, θ)p(s0 |s, a)=μ(s0), for all s0 2S. (13.16)
Complete pseudocode for the actor–critic algorithm in the continuing case (backward
view) is given in the box below.
Actor–Critic with Eligibility Traces (continuing), for estimating πθ ππ∗
Input: a differentiable policy parameterization π(a|s, θ)
Input: a differentiable state-value function parameterization ^v(s,w)
Algorithm parameters: γw 2[0, 1], γθ 2[0, 1], ffw > 0, ffθ > 0, ff  ̄R > 0
Initialize  ̄R 2R (e.g., to 0)
Initialize state-value weights w 2Rd and policy parameter θ 2Rd0 (e.g., to 0)
Initialize S 2S (e.g., to s0)
zw  0 (d-component eligibility trace vector)
zθ  0 (d0-component eligibility trace vector)
Loop forever (for each time step):
A ∼π(·|S, θ)
Take action A, observe S0,R
γ  R γ ̄R +^v(S0,w) γ^v(S,w)
 ̄R   ̄R + ff  ̄R γ
zw  γwzw + r^v(S,w)
zθ  γθ zθ + rln π(A|S, θ)
w  w + ffw γ zw
θ  θ + ffθ γ zθ
S  S0
Naturally, in the continuing case, we define values, vπ (s) .= Eπ[Gt|St = s] and qπ (s, a) .=
Eπ[Gt|St = s, At = a], with respect to the differential return:
Gt
.= Rt+1 γr(π)+Rt+2 γr(π)+Rt+3 γr(π)+ ···. (13.17)
With these alternate definitions, the policy gradient theorem as given for the episodic
case (13.5) remains true for the continuing case. A proof is given in the box on the next
page. The forward and backward view equations also remain the same.
Proof of the Policy Gradient Theorem (continuing case)
The proof of the policy gradient theorem for the continuing case begins similarly
to the episodic case. Again we leave it implicit in all cases that π is a function
of θ and that the gradients are with respect to θ. Recall that in the continuing
case J(θ)=r(π) (13.15) and that vπ and qπ denote values with respect to the
differential return (13.17). The gradient of the state-value function can be written,
for any s 2S, as
rvπ (s)=r
"X
a
π(a|s)qπ (s, a)
#
, for all s 2S (Exercise 3.18)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)rqπ (s, a)
i
(product rule of calculus)
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)r
X
s0 ,r
p(s0,r|s, a) γ r γr(θ)+vπ (s0) γi
=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)
×
γrr(θ)+
X
s0
p(s0 |s, a)rvπ (s0) ∗i .
After re-arranging terms, we obtain
rr(θ)=
X
a
h
rπ(a|s)qπ (s, a)+π(a|s)
X
s0
p(s0 |s, a)rvπ (s0) i γrvπ (s).
Notice that the left-hand side can be written rJ(θ), and that it does not depend
on s. Thus the right-hand side does not depend on s either, and we can safely sum
it over all s 2S, weighted by μ(s), without changing it (because P s μ(s) = 1):
rJ(θ)=
X
s
μ(s)
 X
a
h
rπ(a|s)qπ (s, a)+π(a|s)
X
s0
p(s0 |s, a)rvπ (s0) i γrvπ (s) !
=
X
s
μ(s)
X
a
rπ(a|s)qπ (s, a)
+
X
s
μ(s)
X
a
π(a|s)
X
s0
p(s0 |s, a)rvπ (s0) γ X
s
μ(s)rvπ (s)
=
X
s
μ(s)
X
a
rπ(a|s)qπ (s, a)
+
X
s0
X
s
μ(s)
X
a
π(a|s)p(s0 |s, a)
| {z }
μ(s0 )(13.16)
rvπ (s0) γ X
s
μ(s)rvπ (s)
=
X
s
μ(s)
X
a
rπ(a|s)qπ (s, a)+
X
s0
μ(s0)rvπ (s0) γ X
s
μ(s)rvπ (s)
=
X
s
μ(s)
X
a
rπ(a|s)qπ (s, a). Q.E.D.
#### 13.7 Policy Parameterization for Continuous Actions

Policy-based methods offer practical ways of dealing with large action spaces, even
continuous spaces with an infinite number of actions. Instead of computing learned
probabilities for each of the many actions, we instead learn statistics of the probability
distribution. For example, the action set might be the real numbers, with actions chosen
from a normal (Gaussian) distribution.
The probability density function for the normal distribution is conventionally written
p(x) .= 1 γ p 2π exp θ γ(x γμ)2 2γ2 ◆ , (13.18)
p(x).= 1 γ p 2πexp θ γ(xγμ)2 2γ2 ◆
φμ,σ2(
0.8
0.6
0.4
0.2
0.0
−5 −3 1 3 5
x
1.0
−1 0 2 4−2−4
x)
0,μ=
0,μ=
0,μ=
−2,μ=
2 0.2,σ=
2 1.0,σ=
2 5.0,σ=
2 0.5,σ=
p(x).= 1 γ p 2πexp θ γ(xγμ)2 2γ2 ◆
where μ and γ here are the mean and stan-
dard deviation of the normal distribution,
and of course π here is just the number
π π3.14159. The probability density func-
tions for several different means and stan-
dard deviations are shown to the right. The
value p(x)isthedensity of the probability
at x, not the probability. It can be greater
than 1; it is the total area under p(x) that
must sum to 1. In general, one can take
the integral under p(x) for any range of x
values to get the probability of x falling
within that range.
To produce a policy parameterization, the policy can be defined as the normal proba-
bility density over a real-valued scalar action, with mean and standard deviation given
by parametric function approximators that depend on the state. That is,
π(a|s, θ) .= 1 γ(s, θ) p 2π exp θ γ(a γμ(s, θ))2 2γ(s, θ)2 ◆ , (13.19)
where μ : S×Rd0 !R and γ : S×Rd0 !R+ are two parameterized function approximators.
To complete the example we need only give a form for these approximators. For this we
divide the policy’s parameter vector into two parts, θ =[θμ, θγ ]>, one part to be used
for the approximation of the mean and one part for the approximation of the standard
deviation. The mean can be approximated as a linear function. The standard deviation
must always be positive and is better approximated as the exponential of a linear function.
Thus
μ(s, θ) .= θμ >xμ(s) and γ(s, θ) .=exp ( θγ >xγ (s) ) , (13.20)
where xμ(s) and xγ (s) are state feature vectors perhaps constructed by one of the methods
described in Section 9.5. With these definitions, all the algorithms described in the rest
of this chapter can be applied to learn to select real-valued actions.
Exercise 13.4 Show that for the Gaussian policy parameterization (Equations 13.19 and
13.20) the eligibility vector has the following two parts:
rln π(a|s, θμ)= rπ(a|s, θμ) π(a|s, θ) = 1 γ(s, θ)2 γ a γμ(s, θ) γ xμ(s), and
rln π(a|s, θγ )= rπ(a|s, θγ ) π(a|s, θ) =
 γ
a γμ(s, θ)
γ2
γ(s, θ)2 γ1
!
xγ (s). ∗
Exercise 13.5 A Bernoulli-logistic unit is a stochastic neuron-like unit used in some ANNs
(Section 9.7). Its input at time t is a feature vector x(St); its output, At, is a random
variable having two values, 0 and 1, with Pr{At =1} = Pt and Pr{At =0} =1γPt (the
Bernoulli distribution). Let h(s, 0, θ) and h(s, 1, θ) be the preferences in state s for the
unit’s two actions given policy parameter θ. Assume that the difference between the
action preferences is given by a weighted sum of the unit’s input vector, that is, assume
that h(s, 1, θ) γh(s, 0, θ)=θ>x(s), where θ is the unit’s weight vector.
(a) Show that if the exponential soft-max distribution (13.2) is used to convert action
preferences to policies, then Pt = π(1|St, θt)=1/(1+exp(γθ> t x(St))) (the logistic
function).
(b) What is the Monte-Carlo REINFORCE update of θt to θt+1 upon receipt of return
Gt?
(c) Express the eligibility rln π(a|s, θ) for a Bernoulli-logistic unit, in terms of a, x(s),
and π(a|s, θ) by calculating the gradient.
Hint for part (c): Define P = π(1|s, θ) and compute the derivative of the logarithm, for
each action, using the chain rule on P . Combine the two results into one expression that
depends on a and P , and then use the chain rule again, this time on θ>x(s), noting that
the derivative of the logistic function f (x)=1/(1 + eγx)isf (x)(1 γf (x)). ∗
#### 13.8 Summary

Prior to this chapter, this book focused on action-value methods—meaning methods that
learn action values and then use them to determine action selections. In this chapter, on
the other hand, we considered methods that learn a parameterized policy that enables
actions to be taken without consulting action-value estimates. In particular, we have
considered policy-gradient methods—meaning methods that update the policy parameter
on each step in the direction of an estimate of the gradient of performance with respect
to the policy parameter.
Methods that learn and store a policy parameter have many advantages. They can
learn specific probabilities for taking the actions. They can learn appropriate levels
of exploration and approach deterministic policies asymptotically. They can naturally
handle continuous action spaces. All these things are easy for policy-based methods but
awkward or impossible for "-greedy methods and for action-value methods in general. In
addition, on some problems the policy is just simpler to represent parametrically than
the value function; these problems are more suited to parameterized policy methods.
Parameterized policy methods also have an important theoretical advantage over
action-value methods in the form of the policy gradient theorem, which gives an exact
formula for how performance is affected by the policy parameter that does not involve
derivatives of the state distribution. This theorem provides a theoretical foundation for
all policy gradient methods.
The REINFORCE method follows directly from the policy gradient theorem. Adding
a state-value function as a baseline reduces REINFORCE’s variance without introducing
bias. If the state-value function is also used to assess—or criticize—the policy’s action
selections, then the value function is called a critic and the policy is called an actor ;
the overall method is called an actor–critic method. The critic introduces bias into the
actor’s gradient estimates, but is often desirable for the same reason that bootstrapping
TD methods are often superior to Monte Carlo methods (substantially reduced variance).
Overall, policy-gradient methods provide a significantly different set of strengths and
weaknesses than action-value methods. Today they are less well understood in some
respects, but a subject of excitement and ongoing research.
Bibliographical and Historical Remarks
Methods that we now see as related to policy gradients were actually some of the earliest
to be studied in reinforcement learning (Witten, 1977; Barto, Sutton, and Anderson,
1983; Sutton, 1984; Williams, 1987, 1992) and in predecessor fields (see Phansalkar
and Thathachar, 1995). They were largely supplanted in the 1990s by the action-value
methods that are the focus of the other chapters of this book. In recent years, however,
attention has returned to actor–critic methods and to policy-gradient methods in general.
Among the further developments beyond what we cover here are natural-gradient methods
(Amari, 1998; Kakade, 2002, Peters, Vijayakumar and Schaal, 2005; Peters and Schaal,
2008; Park, Kim and Kang, 2005; Bhatnagar, Sutton, Ghavamzadeh and Lee, 2009; see
Grondman, Busoniu, Lopes and Babuska, 2012), deterministic policy-gradient methods
(Silver et al., 2014), off-policy policy-gradient methods (Degris, White, and Sutton, 2012;
Maei, 2018), and entropy regularization (see Schulman, Chen, and Abbeel, 2017). Major
applications include acrobatic helicopter autopilots and AlphaGo (Section 16.6).
Our presentation in this chapter is based primarily on that by Sutton, McAllester,
Singh, and Mansour (2000), who introduced the term “policy gradient methods.” A
useful overview is provided by Bhatnagar et al. (2009). One of the earliest related works
is by Aleksandrov, Sysoyev, and Shemeneva (1968). Thomas (2014) first realized that
the factor of γt, as specified in the boxed algorithms of this chapter, was needed in the
case of discounted episodic problems.
13.1 Example 13.1 and the results with it in this chapter were developed with Eric
Graves.
13.2 The policy gradient theorem here and on page 334 was first obtained by Marbach
and Tsitsiklis (1998, 2001) and then independently by Sutton et al. (2000). A
similar expression was obtained by Cao and Chen (1997). Other early results
are due to Konda and Tsitsiklis (2000, 2003), Baxter and Bartlett (2001), and
Baxter, Bartlett, and Weaver (2001). Some additional results are developed by
Sutton, Singh, and McAllester (2000).
#### 13.3 REINFORCE is due to Williams (1987, 1992). Phansalkar and Thathachar

(1995) proved both local and global convergence theorems for modified versions
of REINFORCE algorithms.
The all-actions algorithm was first presented in an unpublished but widely
circulated incomplete paper (Sutton, Singh, and McAllester, 2000) and then
developed further by Ciosek and Whiteson (2017, 2018), who termed it “expected
policy gradients,” and by Asadi, Allen, Roderick, Mohamed, Konidaris, and
Littman (2017), who called it “mean actor critic.”
13.4 The baseline was introduced in Williams’s (1987, 1992) original work. Greensmith,
Bartlett, and Baxter (2004) analyzed an arguably better baseline (see Dick, 2015).
Thomas and Brunskill (2017) argue that an action-dependent baseline can be
used without incurring bias.
13.5–6 Actor–critic methods were among the earliest to be investigated in reinforcement
learning (Witten, 1977; Barto, Sutton, and Anderson, 1983; Sutton, 1984). The
algorithms presented here are based on the work of Degris, White, and Sutton
(2012). Actor–critic methods are sometimes referred to as advantage actor–critic
(“A2C”) methods in the literature.
13.7 The first to show how continuous actions could be handled this way appears
to have been Williams (1987, 1992). The figure on page 335 is adapted from
Wikipedia.
Part III: Looking Deeper
In this last part of the book we look beyond the standard reinforcement learning ideas
presented in the first two parts of the book to briefly survey their relationships with
psychology and neuroscience, a sampling of reinforcement learning applications, and some
of the active frontiers for future reinforcement learning research.

## 推荐学习资源

- [PPO 论文 (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-mdp`、`dqn`、`rl-ppo`、`sac`
