+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MPC"
skill_id = "mpc"
level = "进阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 5
description = "滚动时域优化、约束处理、OSQP/QP 求解器"
math = false
+++

# MPC

> **等级**：进阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`mpc`

## 技能概述

滚动时域优化、约束处理、OSQP/QP 求解器

## 学习路径

## 1. 打靶法

MPC 方法中的一个关键是如何生成一些候选动作序列，候选动作生成的好坏将直接影响到 MPC 方法得到的动作。生成候选动作序列的过程我们称为**打靶**（shooting）。

- **随机打靶法**（random shooting method）的做法便是随机生成条动作序列，即在生成每条动作序列的每一个动作时，都是从动作空间中随机采样一个动作，最终组合成N条长度为H的动作序列。

- **交叉熵方法**（cross entropy method，CEM）是一种进化策略方法，它的核心思想是维护一个带参数的分布，根据每次采样的结果来更新分布中的参数，使得分布中能获得较高累积奖励的动作序列的概率比较高。相比于随机打靶法，交叉熵方法能够利用之前采样到的比较好的结果，在一定程度上减少采样到一些较差动作的概率，从而使得算法更加高效。

## 2. PETS 算法

带有轨迹采样的概率集成（probabilistic ensembles with trajectory sampling，PETS）是一种使用 MPC 的基于模型的强化学习算法。在 PETS 中，环境模型采用了集成学习的方法，即会构建多个环境模型，然后用这多个环境模型来进行预测，最后使用 CEM 进行模型预测控制。

在强化学习中，与智能体交互的环境是一个动态系统，所以拟合它的环境模型也通常是一个动态模型。我们通常认为一个系统中有两种不确定性，分别是**偶然不确定性**（aleatoric uncertainty）和**认知不确定性**（epistemic uncertainty）。偶然不确定性是由于系统中本身存在的随机性引起的，而认知不确定性是由“见”过的数据较少导致的自身认知的不足而引起的。

我们定义环境模型的输出为一个高斯分布，用来捕捉偶然不确定性，用**集成**（ensemble）方法来捕捉认知不确定性。具体而言，我们构建若干个网络框架一样的神经网络，它们的输入都是状态动作对，输出都是下一个状态的高斯分布的均值向量和协方差矩阵。但是它们的参数采用不同的随机初始化方式，并且当每次训练时，会从真实数据中随机采样不同的数据来训练。有了环境模型的集成后，MPC 算法会用其来预测奖励和下一个状态。具体来说，每一次预测会从这些模型中挑选一个来进行预测，因此一条轨迹的采样会使用到多个环境模型。

<!-- course-full-migration:hrl:lesson16:start -->

## 动手学强化学习 · 第16章 模型预测控制

在深度强化学习领域下，**基于模型**（model-based）的方法通常用神经网络学习一个环境模型，然后利用该环境模型来帮助智能体训练和决策。**模型预测控制**（model predictive control，MPC）算法并不构建一个显式的策略，只根据环境模型来选择当前步要采取的动作。

让我们用一个形象的比喻来帮助理解模型预测控制方法。假设我们在下围棋，现在根据棋盘的布局，我们要选择现在落子的位置。一个优秀的棋手会根据目前局势来推演落子几步可能发生的局势，然后选择局势最好的一种情况来决定当前落子位置。

MPC 方法在每次采取动作时，首先会生成一些候选动作序列，然后根据当前状态来确定每一条候选序列能得到多好的结果，最终选择结果最好的那条动作序列的第一个动作来执行。因此，在使用 MPC 方法时，主要在两个过程中迭代，一是根据历史数据学习环境模型，二是在和真实环境交互过程中用环境模型来选择动作。

模型预测控制（MPC）方法有着其独特的优势，例如它不用构建和训练策略，可以更好地利用环境，可以进行更长步数的规划。但是 MPC 也有其局限性，例如模型在多步推演之后的准确性会大大降低，简单的控制策略对于复杂系统可能不够。MPC 还有一个更为严重的问题，即每次计算动作的复杂度太大，这使其在一些策略及时性要求较高的系统中应用就变得不太现实。

```python
import numpy as np
from scipy.stats import truncnorm
import gym
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
import matplotlib.pyplot as plt
from typing import Tuple
```

### 1. 打靶法

MPC 方法中的一个关键是如何生成一些候选动作序列，候选动作生成的好坏将直接影响到 MPC 方法得到的动作。生成候选动作序列的过程我们称为**打靶**（shooting）。

- **随机打靶法**（random shooting method）的做法便是随机生成条动作序列，即在生成每条动作序列的每一个动作时，都是从动作空间中随机采样一个动作，最终组合成N条长度为H的动作序列。

- **交叉熵方法**（cross entropy method，CEM）是一种进化策略方法，它的核心思想是维护一个带参数的分布，根据每次采样的结果来更新分布中的参数，使得分布中能获得较高累积奖励的动作序列的概率比较高。相比于随机打靶法，交叉熵方法能够利用之前采样到的比较好的结果，在一定程度上减少采样到一些较差动作的概率，从而使得算法更加高效。

```python
class CEM:
    """交叉熵方法"""
    def __init__(self, 
            n_sequence:int, elite_ratio:float, fake_env, 
            upper_bound:float, lower_bound:float
        ):
        self.n_sequence = n_sequence
        self.elite_ratio = elite_ratio
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound
        self.fake_env = fake_env

    def optimize(self, 
            state:np.ndarray, init_mean:np.ndarray, init_var:np.ndarray
        ) -> np.ndarray:
        mean, var = init_mean, init_var
        X = truncnorm(-2, 2, loc=np.zeros_like(mean), scale=np.ones_like(var))
        state = np.tile(state, (self.n_sequence, 1))

        for _ in range(5):
            lb_dist, ub_dist = mean - self.lower_bound, self.upper_bound - mean
            constrained_var = np.minimum(
                                np.minimum(
                                    np.square(lb_dist / 2), np.square(ub_dist / 2)
                                ), var
                            )
            # 生成动作序列
            action_sequences = [X.rvs() for _ in range(self.n_sequence)
                            ] * np.sqrt(constrained_var) + mean
            # 计算每条动作序列的累积奖励
            returns = self.fake_env.propagate(state, action_sequences)[:, 0]
            # 选取累积奖励最高的若干条动作序列
            elites = action_sequences[np.argsort(returns)
                                ][-int(self.elite_ratio * self.n_sequence):]
            new_mean = np.mean(elites, axis=0)
            new_var = np.var(elites, axis=0)
            # 更新动作序列分布
            mean = 0.1 * mean + 0.9 * new_mean
            var = 0.1 * var + 0.9 * new_var

        return mean
```

### 2. PETS 算法

带有轨迹采样的概率集成（probabilistic ensembles with trajectory sampling，PETS）是一种使用 MPC 的基于模型的强化学习算法。在 PETS 中，环境模型采用了集成学习的方法，即会构建多个环境模型，然后用这多个环境模型来进行预测，最后使用 CEM 进行模型预测控制。

在强化学习中，与智能体交互的环境是一个动态系统，所以拟合它的环境模型也通常是一个动态模型。我们通常认为一个系统中有两种不确定性，分别是**偶然不确定性**（aleatoric uncertainty）和**认知不确定性**（epistemic uncertainty）。偶然不确定性是由于系统中本身存在的随机性引起的，而认知不确定性是由“见”过的数据较少导致的自身认知的不足而引起的。

我们定义环境模型的输出为一个高斯分布，用来捕捉偶然不确定性，用**集成**（ensemble）方法来捕捉认知不确定性。具体而言，我们构建若干个网络框架一样的神经网络，它们的输入都是状态动作对，输出都是下一个状态的高斯分布的均值向量和协方差矩阵。但是它们的参数采用不同的随机初始化方式，并且当每次训练时，会从真实数据中随机采样不同的数据来训练。有了环境模型的集成后，MPC 算法会用其来预测奖励和下一个状态。具体来说，每一次预测会从这些模型中挑选一个来进行预测，因此一条轨迹的采样会使用到多个环境模型。

首先，为了搭建这样一个较为复杂的模型，我们定义模型中每一层的构造。在定义时就必须考虑每一层都是一个集成。

```python
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

class Swish(nn.Module):
    ''' Swish激活函数 '''
    def __init__(self):
        super().__init__()

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)

def init_weights(m:nn.Module):
    ''' 初始化模型权重 '''
    def truncated_normal_init(
            t:torch.Tensor, mean:float=0.0, std:float=0.01
        ) -> torch.Tensor:
        torch.nn.init.normal_(t, mean=mean, std=std)
        while True:
            cond = (t < mean - 2 * std) | (t > mean + 2 * std)
            if not torch.sum(cond):
                break
            t = torch.where(
                cond,
                torch.nn.init.normal_(torch.ones(t.shape, device=device),
                                      mean=mean, std=std
                ), t
            )
        return t

    if type(m) == nn.Linear or isinstance(m, FCLayer):
        truncated_normal_init(m.weight, std=1 / (2 * np.sqrt(m._input_dim)))
        m.bias.data.fill_(0.0)

class FCLayer(nn.Module):
    ''' 集成之后的全连接层 '''
    def __init__(self, 
            input_dim:int, output_dim:int, ensemble_size:int, activation:nn.Module
        ):
        super().__init__()
        self._input_dim, self._output_dim = input_dim, output_dim
        self.weight = nn.Parameter(
                        torch.Tensor(ensemble_size, input_dim, output_dim).to(device)
                    )
        self._activation = activation
        self.bias = nn.Parameter(
                        torch.Tensor(ensemble_size, output_dim).to(device)
                    )

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        return self._activation(
            torch.add(torch.bmm(x, self.weight), self.bias[:, None, :])
        )
```

接着，使用高斯分布的概率模型来定义一个集成模型。

```python
class EnsembleModel(nn.Module):
    ''' 环境模型集成 '''
    def __init__(self,
            state_dim:int, action_dim:int, ensemble_size:int=5,
            learning_rate:float=1e-3
        ):
        super().__init__()
        # 输出包括均值和方差,因此是状态与奖励维度之和的两倍
        self._output_dim = (state_dim + 1) * 2
        self._max_logvar = nn.Parameter(
                                (torch.ones((1, self._output_dim // 2)).float() / 2
                                ).to(device),
                                requires_grad=False
                            )
        self._min_logvar = nn.Parameter(
                                (-torch.ones((1, self._output_dim // 2)).float() * 10
                                ).to(device),
                                requires_grad=False
                            )
        self.layer1 = FCLayer(state_dim + action_dim, 200, ensemble_size, Swish())
        self.layer2 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer3 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer4 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer5 = FCLayer(200, self._output_dim, ensemble_size, nn.Identity())
        self.apply(init_weights)  # 初始化环境模型中的参数
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, 
            x:torch.Tensor, return_log_var:bool=False
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        ret = self.layer5(
                self.layer4(self.layer3(self.layer2(self.layer1(x))))
            )
        mean = ret[:, :, :self._output_dim // 2]
        # 在PETS算法中,将方差控制在最小值和最大值之间
        logvar = self._max_logvar - \
                    F.softplus(self._max_logvar - ret[:, :, self._output_dim // 2:])
        logvar = self._min_logvar + \
                    F.softplus(logvar - self._min_logvar)
        return mean, logvar if return_log_var else torch.exp(logvar)

    def loss(self, 
            mean:torch.Tensor, logvar:torch.Tensor, labels:torch.Tensor, 
            use_var_loss:bool=True
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        inverse_var = torch.exp(-logvar)
        if use_var_loss:
            mse_loss = torch.mean(
                        torch.mean(
                            torch.pow(mean - labels, 2) * inverse_var, 
                            dim=-1
                        ),
                        dim=-1
                    )
            var_loss = torch.mean(torch.mean(logvar, dim=-1), dim=-1)
            total_loss = torch.sum(mse_loss) + torch.sum(var_loss)
        else:
            mse_loss = torch.mean(torch.pow(mean - labels, 2), dim=(1, 2))
            total_loss = torch.sum(mse_loss)
        return total_loss, mse_loss

    def train(self, loss:torch.Tensor):
        self.optimizer.zero_grad()
        loss += 0.01 * torch.sum(self._max_logvar) - \
                0.01 * torch.sum(self._min_logvar)
        loss.backward()
        self.optimizer.step()
```

接下来，我们定义一个EnsembleDynamicsModel的类，把模型集成的训练设计得更加精细化。具体而言，我们并不会选择模型训练的轮数，而是在每次训练的时候将一部分数据单独取出来，用于验证模型的表现，在 5 次没有获得表现提升时就结束训练。

```python
class EnsembleDynamicsModel:
    ''' 环境模型集成,加入精细化的训练 '''
    def __init__(self, state_dim:int, action_dim:int, num_network:int=5):
        self._num_network = num_network
        self._state_dim, self._action_dim = state_dim, action_dim
        self.model = EnsembleModel(state_dim, action_dim,
                                   ensemble_size=num_network)
        self._epoch_since_last_update = 0

    def train(self,
            inputs:torch.Tensor, labels:torch.Tensor,
            batch_size:int=64, holdout_ratio:float=0.1, max_iter:int=20
        ):
        # 设置训练集与验证集
        permutation = np.random.permutation(inputs.shape[0])
        inputs, labels = inputs[permutation], labels[permutation]
        num_holdout = int(inputs.shape[0] * holdout_ratio)
        train_inputs, train_labels = inputs[num_holdout:], labels[num_holdout:]
        holdout_inputs, holdout_labels = inputs[:num_holdout], labels[:num_holdout]
        holdout_inputs = torch.from_numpy(holdout_inputs).float().to(device)
        holdout_labels = torch.from_numpy(holdout_labels).float().to(device)
        holdout_inputs = holdout_inputs[None, :, :].repeat([self._num_network, 1, 1])
        holdout_labels = holdout_labels[None, :, :].repeat([self._num_network, 1, 1])

        # 保留最好的结果
        self._snapshots = {i: (None, 1e10) for i in range(self._num_network)}

        for epoch in itertools.count():
            # 定义每一个网络的训练数据
            train_index = np.vstack([
                            np.random.permutation(train_inputs.shape[0])
                            for _ in range(self._num_network)
                        ])
            # 所有真实数据都用来训练
            for batch_start_pos in range(0, train_inputs.shape[0], batch_size):
                batch_index = train_index[:, 
                                batch_start_pos:batch_start_pos + batch_size]
                train_input = torch.from_numpy(
                                train_inputs[batch_index]).float().to(device)
                train_label = torch.from_numpy(
                                train_labels[batch_index]).float().to(device)

                mean, logvar = self.model(train_input, return_log_var=True)
                loss, _ = self.model.loss(mean, logvar, train_label)
                self.model.train(loss)

            with torch.no_grad():
                mean, logvar = self.model(holdout_inputs, return_log_var=True)
                _, holdout_losses = self.model.loss(
                                        mean, logvar, holdout_labels,
                                        use_var_loss=False
                                    )
                holdout_losses = holdout_losses.cpu()
                break_condition = self._save_best(epoch, holdout_losses)
                if break_condition or epoch > max_iter:  # 结束训练
                    break

    def _save_best(self, 
            epoch:int, losses:torch.Tensor, threshold:float=0.1
        ) -> bool:
        updated = False
        for i in range(len(losses)):
            current = losses[i]
            _, best = self._snapshots[i]
            improvement = (best - current) / best
            if improvement > threshold:
                self._snapshots[i] = (epoch, current)
                updated = True
        self._epoch_since_last_update = 0 if updated \
                                        else self._epoch_since_last_update + 1
        return self._epoch_since_last_update > 5

    def predict(self, 
            inputs:torch.Tensor, batch_size:int=64
        ) -> Tuple[np.ndarray, np.ndarray]:
        mean, var = [], []
        for i in range(0, inputs.shape[0], batch_size):
            input = torch.from_numpy(
                        inputs[i:min(i + batch_size, inputs.shape[0])]
                    ).float().to(device)
            cur_mean, cur_var = self.model(
                                    input[None, :, :].repeat([self._num_network, 1, 1]),
                                    return_log_var=False
                                )
            mean.append(cur_mean.detach().cpu().numpy())
            var.append(cur_var.detach().cpu().numpy())
        return np.hstack(mean), np.hstack(var)
```

有了环境模型之后，我们就可以定义一个FakeEnv，主要用于实现给定状态和动作，用模型集成来进行预测。该功能会用在 MPC 算法中。

```python
class FakeEnv:
    def __init__(self, model:EnsembleDynamicsModel):
        self.model = model

    def step(self, 
            obs:torch.Tensor, act:torch.Tensor
        ) -> Tuple[np.ndarray, np.ndarray]:
        inputs = np.concatenate((obs, act), axis=-1)
        ensemble_model_means, ensemble_model_vars = self.model.predict(inputs)
        ensemble_model_means[:, :, 1:] += obs.numpy()
        ensemble_model_stds = np.sqrt(ensemble_model_vars)
        ensemble_samples = ensemble_model_means + \
                        np.random.normal(size=ensemble_model_means.shape
                        ) * ensemble_model_stds

        num_models, batch_size, _ = ensemble_model_means.shape
        models_to_use = np.random.choice(
                            [i for i in range(self.model._num_network)], 
                            size=batch_size
                        )
        batch_inds = np.arange(0, batch_size)
        samples = ensemble_samples[models_to_use, batch_inds]
        rewards, next_obs = samples[:, :1], samples[:, 1:]
        return rewards, next_obs

    def propagate(self, obs:np.ndarray, actions:np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs = np.copy(obs)
            total_reward = np.expand_dims(np.zeros(obs.shape[0]), axis=-1)
            obs, actions = torch.as_tensor(obs), torch.as_tensor(actions)
            for i in range(actions.shape[1]):
                action = torch.unsqueeze(actions[:, i], 1)
                rewards, next_obs = self.step(obs, action)
                total_reward += rewards
                obs = torch.as_tensor(next_obs)
            return total_reward
```

接下来定义经验回放池的类Replay Buffer，此处经验回放缓冲区会额外实现一个返回所有数据的函数。

```python
class ReplayBuffer:
    def __init__(self, capacity:int):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def size(self) -> int:
        return len(self.buffer)

    def return_all_samples(self):
        all_transitions = list(self.buffer)
        state, action, reward, next_state, done = zip(*all_transitions)
        return np.array(state), action, reward, np.array(next_state), done
```

接下来是 PETS 算法的主体部分。

```python
class PETS:
    ''' PETS算法 '''
    def __init__(self, 
            env:gym.Env, replay_buffer:ReplayBuffer, n_sequence:int, 
            elite_ratio:float, plan_horizon, num_episodes:int
        ):
        self._env = env
        self._env_pool = replay_buffer

        obs_dim = env.observation_space.shape[0]
        self._action_dim = env.action_space.shape[0]
        self._model = EnsembleDynamicsModel(obs_dim, self._action_dim)
        self._fake_env = FakeEnv(self._model)
        self.upper_bound = env.action_space.high[0]
        self.lower_bound = env.action_space.low[0]

        self._cem = CEM(n_sequence, elite_ratio, self._fake_env,
                        self.upper_bound, self.lower_bound)
        self.plan_horizon = plan_horizon
        self.num_episodes = num_episodes

    def train_model(self):
        env_samples = self._env_pool.return_all_samples()
        obs = env_samples[0]
        actions = np.array(env_samples[1])
        rewards = np.array(env_samples[2]).reshape(-1, 1)
        next_obs = env_samples[3]
        inputs = np.concatenate((obs, actions), axis=-1)
        labels = np.concatenate((rewards, next_obs - obs), axis=-1)
        self._model.train(inputs, labels)

    def mpc(self) -> float:
        mean = np.tile((self.upper_bound + self.lower_bound) / 2.0,
                       self.plan_horizon)
        var = np.tile(
            np.square(self.upper_bound - self.lower_bound) / 16,
            self.plan_horizon)
        obs, done, episode_return = self._env.reset(), False, 0.
        while not done:
            actions = self._cem.optimize(obs, mean, var)
            action = actions[:self._action_dim]  # 选取第一个动作
            next_obs, reward, done, _ = self._env.step(action)
            self._env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
            mean = np.concatenate([
                np.copy(actions)[self._action_dim:],
                np.zeros(self._action_dim)
            ])
        return episode_return

    def explore(self) -> float:
        obs, done, episode_return = self._env.reset(), False, 0.
        while not done:
            action = self._env.action_space.sample()
            next_obs, reward, done, _ = self._env.step(action)
            self._env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
        return episode_return

    def train(self) -> list:
        return_list = []
        explore_return = self.explore()  # 先进行随机策略的探索来收集一条序列的数据
        print('episode: 1, return: %d' % explore_return)
        return_list.append(explore_return)

        for i_episode in range(self.num_episodes - 1):
            self.train_model()
            episode_return = self.mpc()
            return_list.append(episode_return)
            print('episode: %d, return: %d' % (i_episode + 2, episode_return))
        return return_list
```

```python
buffer_size = 100000
n_sequence = 50
elite_ratio = 0.2
plan_horizon = 25
num_episodes = 10
env_name = 'Pendulum-v1'
env = gym.make(env_name)

replay_buffer = ReplayBuffer(buffer_size)
pets = PETS(env, replay_buffer, n_sequence, elite_ratio, plan_horizon,
            num_episodes)
return_list = pets.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('PETS on {}'.format(env_name))
plt.show()
```

可以看出，PETS 算法的效果非常好，但是由于每次选取动作都需要在环境模型上进行大量的模拟，因此运行速度非常慢。与 SAC 算法的结果进行对比可以看出，PETS 算法大大提高了样本效率，在比 SAC 算法的环境交互次数少得多的情况下就取得了差不多的效果。

<!-- course-full-migration:hrl:lesson16:end -->

<!-- course-full-migration:hrl-code:lesson16:start -->

## 动手学强化学习 · 第16章 模型预测控制 · 代码

```python
import numpy as np
from scipy.stats import truncnorm
import gym
import itertools
import torch
import torch.nn as nn
import torch.nn.functional as F
import collections
import matplotlib.pyplot as plt

class CEM:
    def __init__(self, n_sequence, elite_ratio, fake_env, upper_bound,
                 lower_bound):
        self.n_sequence = n_sequence
        self.elite_ratio = elite_ratio
        self.upper_bound = upper_bound
        self.lower_bound = lower_bound
        self.fake_env = fake_env

    def optimize(self, state, init_mean, init_var):
        mean, var = init_mean, init_var
        X = truncnorm(-2, 2, loc=np.zeros_like(mean), scale=np.ones_like(var))
        state = np.tile(state, (self.n_sequence, 1))

        for _ in range(5):
            lb_dist, ub_dist = mean - self.lower_bound, self.upper_bound - mean
            constrained_var = np.minimum(
                np.minimum(np.square(lb_dist / 2), np.square(ub_dist / 2)),
                var)
            # 生成动作序列
            action_sequences = [X.rvs() for _ in range(self.n_sequence)
                                ] * np.sqrt(constrained_var) + mean
            # 计算每条动作序列的累积奖励
            returns = self.fake_env.propagate(state, action_sequences)[:, 0]
            # 选取累积奖励最高的若干条动作序列
            elites = action_sequences[np.argsort(
                returns)][-int(self.elite_ratio * self.n_sequence):]
            new_mean = np.mean(elites, axis=0)
            new_var = np.var(elites, axis=0)
            # 更新动作序列分布
            mean = 0.1 * mean + 0.9 * new_mean
            var = 0.1 * var + 0.9 * new_var

        return mean
```

```python
device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

class Swish(nn.Module):
    ''' Swish激活函数 '''
    def __init__(self):
        super(Swish, self).__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)

def init_weights(m):
    ''' 初始化模型权重 '''
    def truncated_normal_init(t, mean=0.0, std=0.01):
        torch.nn.init.normal_(t, mean=mean, std=std)
        while True:
            cond = (t < mean - 2 * std) | (t > mean + 2 * std)
            if not torch.sum(cond):
                break
            t = torch.where(
                cond,
                torch.nn.init.normal_(torch.ones(t.shape, device=device),
                                      mean=mean,
                                      std=std), t)
        return t

    if type(m) == nn.Linear or isinstance(m, FCLayer):
        truncated_normal_init(m.weight, std=1 / (2 * np.sqrt(m._input_dim)))
        m.bias.data.fill_(0.0)

class FCLayer(nn.Module):
    ''' 集成之后的全连接层 '''
    def __init__(self, input_dim, output_dim, ensemble_size, activation):
        super(FCLayer, self).__init__()
        self._input_dim, self._output_dim = input_dim, output_dim
        self.weight = nn.Parameter(
            torch.Tensor(ensemble_size, input_dim, output_dim).to(device))
        self._activation = activation
        self.bias = nn.Parameter(
            torch.Tensor(ensemble_size, output_dim).to(device))

    def forward(self, x):
        return self._activation(
            torch.add(torch.bmm(x, self.weight), self.bias[:, None, :]))
```

```python
class EnsembleModel(nn.Module):
    ''' 环境模型集成 '''
    def __init__(self,
                 state_dim,
                 action_dim,
                 ensemble_size=5,
                 learning_rate=1e-3):
        super(EnsembleModel, self).__init__()
        # 输出包括均值和方差,因此是状态与奖励维度之和的两倍
        self._output_dim = (state_dim + 1) * 2
        self._max_logvar = nn.Parameter((torch.ones(
            (1, self._output_dim // 2)).float() / 2).to(device),
                                        requires_grad=False)
        self._min_logvar = nn.Parameter((-torch.ones(
            (1, self._output_dim // 2)).float() * 10).to(device),
                                        requires_grad=False)

        self.layer1 = FCLayer(state_dim + action_dim, 200, ensemble_size,
                              Swish())
        self.layer2 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer3 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer4 = FCLayer(200, 200, ensemble_size, Swish())
        self.layer5 = FCLayer(200, self._output_dim, ensemble_size,
                              nn.Identity())
        self.apply(init_weights)  # 初始化环境模型中的参数
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x, return_log_var=False):
        ret = self.layer5(self.layer4(self.layer3(self.layer2(
            self.layer1(x)))))
        mean = ret[:, :, :self._output_dim // 2]
        # 在PETS算法中,将方差控制在最小值和最大值之间
        logvar = self._max_logvar - F.softplus(
            self._max_logvar - ret[:, :, self._output_dim // 2:])
        logvar = self._min_logvar + F.softplus(logvar - self._min_logvar)
        return mean, logvar if return_log_var else torch.exp(logvar)

    def loss(self, mean, logvar, labels, use_var_loss=True):
        inverse_var = torch.exp(-logvar)
        if use_var_loss:
            mse_loss = torch.mean(torch.mean(torch.pow(mean - labels, 2) *
                                             inverse_var,
                                             dim=-1),
                                  dim=-1)
            var_loss = torch.mean(torch.mean(logvar, dim=-1), dim=-1)
            total_loss = torch.sum(mse_loss) + torch.sum(var_loss)
        else:
            mse_loss = torch.mean(torch.pow(mean - labels, 2), dim=(1, 2))
            total_loss = torch.sum(mse_loss)
        return total_loss, mse_loss

    def train(self, loss):
        self.optimizer.zero_grad()
        loss += 0.01 * torch.sum(self._max_logvar) - 0.01 * torch.sum(
            self._min_logvar)
        loss.backward()
        self.optimizer.step()
```

```python
class EnsembleDynamicsModel:
    ''' 环境模型集成,加入精细化的训练 '''
    def __init__(self, state_dim, action_dim, num_network=5):
        self._num_network = num_network
        self._state_dim, self._action_dim = state_dim, action_dim
        self.model = EnsembleModel(state_dim,
                                   action_dim,
                                   ensemble_size=num_network)
        self._epoch_since_last_update = 0

    def train(self,
              inputs,
              labels,
              batch_size=64,
              holdout_ratio=0.1,
              max_iter=20):
        # 设置训练集与验证集
        permutation = np.random.permutation(inputs.shape[0])
        inputs, labels = inputs[permutation], labels[permutation]
        num_holdout = int(inputs.shape[0] * holdout_ratio)
        train_inputs, train_labels = inputs[num_holdout:], labels[num_holdout:]
        holdout_inputs, holdout_labels = inputs[:
                                                num_holdout], labels[:
                                                                     num_holdout]
        holdout_inputs = torch.from_numpy(holdout_inputs).float().to(device)
        holdout_labels = torch.from_numpy(holdout_labels).float().to(device)
        holdout_inputs = holdout_inputs[None, :, :].repeat(
            [self._num_network, 1, 1])
        holdout_labels = holdout_labels[None, :, :].repeat(
            [self._num_network, 1, 1])

        # 保留最好的结果
        self._snapshots = {i: (None, 1e10) for i in range(self._num_network)}

        for epoch in itertools.count():
            # 定义每一个网络的训练数据
            train_index = np.vstack([
                np.random.permutation(train_inputs.shape[0])
                for _ in range(self._num_network)
            ])
            # 所有真实数据都用来训练
            for batch_start_pos in range(0, train_inputs.shape[0], batch_size):
                batch_index = train_index[:, batch_start_pos:batch_start_pos +
                                          batch_size]
                train_input = torch.from_numpy(
                    train_inputs[batch_index]).float().to(device)
                train_label = torch.from_numpy(
                    train_labels[batch_index]).float().to(device)

                mean, logvar = self.model(train_input, return_log_var=True)
                loss, _ = self.model.loss(mean, logvar, train_label)
                self.model.train(loss)

            with torch.no_grad():
                mean, logvar = self.model(holdout_inputs, return_log_var=True)
                _, holdout_losses = self.model.loss(mean,
                                                    logvar,
                                                    holdout_labels,
                                                    use_var_loss=False)
                holdout_losses = holdout_losses.cpu()
                break_condition = self._save_best(epoch, holdout_losses)
                if break_condition or epoch > max_iter:  # 结束训练
                    break

    def _save_best(self, epoch, losses, threshold=0.1):
        updated = False
        for i in range(len(losses)):
            current = losses[i]
            _, best = self._snapshots[i]
            improvement = (best - current) / best
            if improvement > threshold:
                self._snapshots[i] = (epoch, current)
                updated = True
        self._epoch_since_last_update = 0 if updated else self._epoch_since_last_update + 1
        return self._epoch_since_last_update > 5

    def predict(self, inputs, batch_size=64):
        mean, var = [], []
        for i in range(0, inputs.shape[0], batch_size):
            input = torch.from_numpy(
                inputs[i:min(i +
                             batch_size, inputs.shape[0])]).float().to(device)
            cur_mean, cur_var = self.model(input[None, :, :].repeat(
                [self._num_network, 1, 1]),
                                           return_log_var=False)
            mean.append(cur_mean.detach().cpu().numpy())
            var.append(cur_var.detach().cpu().numpy())
        return np.hstack(mean), np.hstack(var)
```

```python
class FakeEnv:
    def __init__(self, model):
        self.model = model

    def step(self, obs, act):
        inputs = np.concatenate((obs, act), axis=-1)
        ensemble_model_means, ensemble_model_vars = self.model.predict(inputs)
        ensemble_model_means[:, :, 1:] += obs.numpy()
        ensemble_model_stds = np.sqrt(ensemble_model_vars)
        ensemble_samples = ensemble_model_means + np.random.normal(
            size=ensemble_model_means.shape) * ensemble_model_stds

        num_models, batch_size, _ = ensemble_model_means.shape
        models_to_use = np.random.choice(
            [i for i in range(self.model._num_network)], size=batch_size)
        batch_inds = np.arange(0, batch_size)
        samples = ensemble_samples[models_to_use, batch_inds]
        rewards, next_obs = samples[:, :1], samples[:, 1:]
        return rewards, next_obs

    def propagate(self, obs, actions):
        with torch.no_grad():
            obs = np.copy(obs)
            total_reward = np.expand_dims(np.zeros(obs.shape[0]), axis=-1)
            obs, actions = torch.as_tensor(obs), torch.as_tensor(actions)
            for i in range(actions.shape[1]):
                action = torch.unsqueeze(actions[:, i], 1)
                rewards, next_obs = self.step(obs, action)
                total_reward += rewards
                obs = torch.as_tensor(next_obs)
            return total_reward
```

```python
class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def size(self):
        return len(self.buffer)

    def return_all_samples(self):
        all_transitions = list(self.buffer)
        state, action, reward, next_state, done = zip(*all_transitions)
        return np.array(state), action, reward, np.array(next_state), done
```

```python
class PETS:
    ''' PETS算法 '''
    def __init__(self, env, replay_buffer, n_sequence, elite_ratio,
                 plan_horizon, num_episodes):
        self._env = env
        self._env_pool = ReplayBuffer(buffer_size)

        obs_dim = env.observation_space.shape[0]
        self._action_dim = env.action_space.shape[0]
        self._model = EnsembleDynamicsModel(obs_dim, self._action_dim)
        self._fake_env = FakeEnv(self._model)
        self.upper_bound = env.action_space.high[0]
        self.lower_bound = env.action_space.low[0]

        self._cem = CEM(n_sequence, elite_ratio, self._fake_env,
                        self.upper_bound, self.lower_bound)
        self.plan_horizon = plan_horizon
        self.num_episodes = num_episodes

    def train_model(self):
        env_samples = self._env_pool.return_all_samples()
        obs = env_samples[0]
        actions = np.array(env_samples[1])
        rewards = np.array(env_samples[2]).reshape(-1, 1)
        next_obs = env_samples[3]
        inputs = np.concatenate((obs, actions), axis=-1)
        labels = np.concatenate((rewards, next_obs - obs), axis=-1)
        self._model.train(inputs, labels)

    def mpc(self):
        mean = np.tile((self.upper_bound + self.lower_bound) / 2.0,
                       self.plan_horizon)
        var = np.tile(
            np.square(self.upper_bound - self.lower_bound) / 16,
            self.plan_horizon)
        obs, done, episode_return = self._env.reset(), False, 0
        while not done:
            actions = self._cem.optimize(obs, mean, var)
            action = actions[:self._action_dim]  # 选取第一个动作
            next_obs, reward, done, _ = self._env.step(action)
            self._env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
            mean = np.concatenate([
                np.copy(actions)[self._action_dim:],
                np.zeros(self._action_dim)
            ])
        return episode_return

    def explore(self):
        obs, done, episode_return = self._env.reset(), False, 0
        while not done:
            action = self._env.action_space.sample()
            next_obs, reward, done, _ = self._env.step(action)
            self._env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
        return episode_return

    def train(self):
        return_list = []
        explore_return = self.explore()  # 先进行随机策略的探索来收集一条序列的数据
        print('episode: 1, return: %d' % explore_return)
        return_list.append(explore_return)

        for i_episode in range(self.num_episodes - 1):
            self.train_model()
            episode_return = self.mpc()
            return_list.append(episode_return)
            print('episode: %d, return: %d' % (i_episode + 2, episode_return))
        return return_list
```

```python
buffer_size = 100000
n_sequence = 50
elite_ratio = 0.2
plan_horizon = 25
num_episodes = 10
env_name = 'Pendulum-v0'
env = gym.make(env_name)

replay_buffer = ReplayBuffer(buffer_size)
pets = PETS(env, replay_buffer, n_sequence, elite_ratio, plan_horizon,
            num_episodes)
return_list = pets.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('PETS on {}'.format(env_name))
plt.show()

# episode: 1, return: -1062
# episode: 2, return: -1257
# episode: 3, return: -1792
# episode: 4, return: -1225
# episode: 5, return: -248
# episode: 6, return: -124
# episode: 7, return: -249
# episode: 8, return: -269
# episode: 9, return: -245
# episode: 10, return: -119
```

<!-- course-full-migration:hrl-code:lesson16:end -->

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-ad3a46a3 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L5 MPC

Autonomous Vehicle
Planning and Control
Wu Ning

Session 5
Vehicle Model Predictive Controller

Outline
Model predictive controller
• MPC main concept
• MPC VS classical control
• MPC formulation
• Linear MPC non-constraint case
• Linear MPC constraint case
• Nonlinear MPC
MPC based vehicle motion control
• Curvilinear Model
• Objective function
• Constraint generation
• Horizon length
• MPC solver
How to make MPC run faster

Model Predictive Control
Main concept
Part I

MPC = Model Predictive Control, also known as
• MHC = Moving Horizon Control
• RHC = Receding Horizon Control
• DMC = Dynamical Matrix Control
• GPC = Generalized Predictive Control
Control algorithms based on
• Receding horizon approach
• Constrained optimization
Model Predictive Control

Constraints in Control
All physical systems have constraints:
• Physical constraints, e.g. actuator limits
• Performance constraints, e.g. overshoot
• Safety constraints, e.g. temperature/pressure limits
Optimal operating points are often near constraints.
Classical control methods:
• Ad hoc constraint management
• Set point sufficiently far from constraints
• Suboptimal plant operation
Predictive control:
• Constraints included in the design
• Set point optimal
• Optimal plant operation

Objective:
• Minimize lap time
Constraints:
• Avoid other cars
• Stay on road
• Don’t skid
• Limited acceleration
Model Predictive Control Main Concept: Why MPC?

Objective:
• Minimize lap time
Problem:
What to do if something unexpected happens?
• We didn’t see a car around the corner!
• Must introduce feedback
Process:
• Obtain series of planned control actions
• Apply first control action
• Repeat the planning procedure
Model Predictive Control Main Concept : Why MPC?

Model Predictive Control: Simple Case study
xxkk+1= ff xxkk , uukk
yykk= h xxkk , uukk
{yyppkk+1|kk, yyppkk+2|kk , ... , yyppkk+pp|kk}
UUkk ≜ uukk|kk, uukk+1|kk, ... , uukk+pp−1|kk
rrkk+1 , rrkk+2, ... , rrkk+pp
JJ yykk , UUkk = �
ii=kk+1
kk+pp
rrii − yyppii|kk
2
Assume we have a system
The predicted output yypp:
The optimal input UUkk:
The reference rrkk:
The cost function:
uu(kk)
uu(kk + 1)
kk kk + 1 kk + mm kk + pp
kk + 1 + ppkk + 1 + mmkk + 2kk + 1
UUkk
UUkk+1
yypp|kk
yypp|kk+1

UUkk ∗ ≜ uukk|kk ∗ , uukk+1|kk ∗ , ... , uukk+pp−1|kk ∗
Optimal problem can be described as
min
UUkk
JJ yykk, UU
xxkk+1= ff xxkk , uukk
yykk= h xxkk , uukk
ss. tt.
uummiimm ≤ uukk+ii|kk ≤ uummaaaa, i = 0,1, ... , p − 1
yymmiimm ≤ yykk+ii|kk ≤ yymmaaaa, i = 0,1, ... , p.
UUkk ∗ = arg min UUkk JJ yykk, UUkk
Model Predictive Control: Simple Case study
uu(kk)
uu(kk + 1)
kk kk + 1 kk + mm kk + pp
kk + 1 + ppkk + 1 + mmkk + 2kk + 1
UUkk
UUkk+1
yypp|kk
yypp|kk+1

Can we use all the elements in UUkk ∗ = arg min UUkk JJ yykk, UUkk ?
No, only the first one.
• External disturbance and model-plan
mismatch
• Limited horizon length
MPC process:
1. Predict the system future state;
2. Find the optimal solution;
3. Use the first optimal solution to the system
Model Predictive Control: Simple Case study
uu(kk)
uu(kk + 1)
kk kk + 1 kk + mm kk + pp
kk + 1 + ppkk + 1 + mmkk + 2kk + 1
UUkk
UUkk+1
yypp|kk
yypp|kk+1

Model Predictive Control Main Structure
+
- Optimizer
future error
Model
current inputs
Reference
trajectory
Predicted Outputs
(states)
Cost function Constraints Past Inputs & States

Model Predictive Control
Formulation

Linear MPC – Unconstrained Case
• Linear system: �xxkk+1 = AAxxkk + BBuukk yykk = CCxxkk
• Relation between input and states:
• Forward simulation as matrix equation:
xxkk = AAkkxx0 + �
jj=0
kk−1
AAjjBBuukk−1−jj
xx1
xx2
⋮
xxNN−1
xxNN
=
BB 00 ⋯ 00
AABB BB ⋯ 00
⋮ ⋮ ⋱ ⋮
AANN−11BB AANN−22BB ⋯ BB
uu0
uu1
⋮
uuNN−1
+
AA
AA2
⋮
AANN
xx0

Linear MPC – Unconstrained Case
• Quadratic costs:
• Goal: find the best control sequence uu0:NN−1 ∗ that minimizes JJ
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
Positive semi-definite
PP = PPTT ≻ 0
QQ = QQTT ≻ 0
RR = RRTT ≻ 0
JJ = xx0 TTQQxx0 +
xx1
xx2
⋮
xxNN−1
xxNN
TT QQ 00 00 ⋯ 00
00 QQ 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
xx11
xx22
⋮
xxNN−11
xxNN
+
uu0
uu1
⋮
uuNN−1
TT RR 00 ⋯ 00
00 RR ⋯ 00
⋮ ⋮ ⋱ ⋮
00 ⋯ 00 RR
uu0
uu1
⋮
uuNN−1
Recall LQR cost function

Linear MPC – Unconstrained Case
JJ(zz, xx0 ) = xx0 TTQQxx0 +
xx1
xx2
⋮
xxNN−1
xxNN
TT QQ 00 00 ⋯ 00
00 QQ 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
xx11
xx22
⋮
xxNN−11
xxNN
+
uu0
uu1
⋮
uuNN−1
TT RR 00 ⋯ 00
00 RR ⋯ 00
⋮ ⋮ ⋱ ⋮
00 ⋯ 00 RR
uu0
uu1
⋮
uuNN−1
�QQ �RR
xx1
xx2
⋮
xxNN−1
xxNN
=
BB 00 ⋯ 00
AABB BB ⋯ 00
⋮ ⋮ ⋱ ⋮
AANN−11BB AANN−22BB ⋯ BB
uu0
uu1
⋮
uuNN−1
+
AA
AA2
⋮
AANN
xx0
�SS zz �TT
JJ(zz, xx0 ) = SSzz + TTxx0
TT
QQ SSzz + TTxx0 + zzTTRRzz + xx0 TTQQxx0
=
1
2 zzTT2 RR + SS TT QQ SS zz + xx0 T 2TT TT QQ SSzz + 1 2 xx0 TT 2 QQ + TT TT QQ TT xx0
HH FF EE

Linear MPC – Unconstrained Case
JJ(zz, xx0 ) = 1 2 zzTTHHzz + xx0 TTFFzz + 1 2 xx0 TTEExx0
• Condensed form of MPC:
The optimum is obtained by zeroing the gradient
zz =
uu0
uu1
⋮
uuNN−1
∇zzJJ zz, xx0 = HHzz + FFTTxx0 = 0  zz∗ = −HH−1FFTTxx0 (“batch” solution)
Wang, Yang, and Stephen Boyd. "Fast model predictive control using online optimization." IEEE Transactions on control systems technology 18.2 (2009): 267-278.
unconstrained linear MPC = linear state-feedback!
JJ(zz, xx0 ) =
1
2 zzTT2 RR + SS TT QQ SS zz + xx0 TT 2TT TT QQ SSzz + 1 2 xx0 TT 2 QQ + TT TT QQ TT xx0
HH FF EE

Linear MPC – Unconstrained Case
zz =
uu0
uu1
⋮
uuNN−1
xx1
⋮
xxNN
• Non-condensed form of MPC:
• Keep also xx1, ... , xxNN as optimization variables
• Equality constraints
More variables and constraints but very sparse
Wang, Yang, and Stephen Boyd. "Fast model predictive control using online optimization." IEEE Transactions on control systems technology 18.2 (2009): 267-278.
xxkk+1 = AAxxkk + BBuukk
JJ(zz, xx0 ) = xx0 TTQQxx0 +
uu0
uu1
⋮
xxNN−1
xxNN
TT RR 00 00 ⋯ 00
00 RR 00 ⋯ 00
⋮ ⋮ ⋱ ⋮ ⋮
00 ⋯ 00 QQ 00
00 00 ⋯ 00 PP
uu00
uu11
⋮
xxNN−11
xxNN

MPC and Linear Quadratic Regulator (LQR)
• “Batch” solution: zz∗ = −HH−1FFTTxx0
• Analytically
• Still requires to invert a large  matrix HH−1
• Bellman’s principle of optimality A  ...  B   ...  C
" An optimal policy has the property that, regardless of the decisions taken to enter a particular state, the
remaining decisions made for leaving that stage must constitute an optimal policy."
• Dynamic programming LQR
• Exploiting the sequential structure of the problem

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Exploiting the sequential structure of the problem
• Bellman’s principle of optimality
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
xx0 TTQQxx0 → ⋯ → xxkk TTQQxxkk → ⋯ → xxNN TT PPxxNN
uu0 ∗ uukk ∗... ... uuNN−1 ∗zz∗

Dynamic programming LQR
• Break up the problem into sub-smaller problems
uuNN−1 xxNN−1 = arg min uuNN−1 xxNN−1 TT QQxxNN−1 + uuNN−1 TT RRuuNN−1 + JJNN ∗ (AAxxNN−1 + BBuuNN−1)
JJNN ∗ xxNN ≜ xxNN TT PPxxNN
immediate cost cost-to-go
= arg min
uuNN−1
xxNN−1 TT AATTPPAA + QQ xxNN−1 + uuNN−1 TT BBTTPPBB + RR uuNN−1 + 2xxNN−1 TT AATTPPBBuuNN−1
const.
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
JJNN−1 xxNN−1 ≜ xxNN−1 TT QQxxNN−1 + uuNN−1 TT RRuuNN−1 + JJNN ∗ xxNN
xxNN = AAxxNN−1 + BBuuNN−1
2 BBTTPPBB + RR uuNN−1 ∗ + 2BBTTPPAAxxNN−1 = 0Zeroing the gradient:
uuNN−1 ∗ xxNN−1 = KKxxNN−1 KK = − BBTTPPBB + RR −1BBTTPPAA
MPC and Linear Quadratic Regulator (LQR)

Dynamic programming LQR
• Recursively solve the tail problems
JJ = xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
JJNN−1 xxNN−1 = xxNN−1 TT AATTPPAA + QQ xxNN−1 + uuNN−1 TT BBTTPPBB + RR uuNN−1 + 2xxNN−1 TT AATTPPBBuuNN−1
uuNN−1 ∗ xxNN−1 = KKxxNN−1 KK = − BBTTPPBB + RR −1BBTTPPAA
JJNN−1 ∗ xxNN−1 = xxNN−1 TT AATTPPAA + QQ + AATTPPBBKK xxNN−1
JJNN−2 xxNN−2 ≜ xxNN−2 TT QQxxNN−2 + uuNN−2 TT RRuuNN−2 + JJNN−1 ∗ xxNN−1
...
PP = AA′PPAA + QQ − AA′PPBB BBTTPPBB + RR −1BBTTPPAA
JJNN ∗ xxNN ≜ xxNN TT PPxxNN
Algebraic Riccati Equationuu0 ∗ xx0 = KKxx0
MPC and Linear Quadratic Regulator (LQR)

MPC and Linear Quadratic Regulator (LQR)
Dynamic programming LQR
• Consider again the MPC cost function
• Update matrix PP and terminal gain KK iteratively
KK = − BBTTPPBB + RR −11 BBTTPPAA
PP = AATTPPAA + QQ + AATTPPBBKK
min
zz
xxNN TT PPxxNN + �
kk=0
NN−1
xxkk TTQQxxkk + uukk TTRRuukk
(unconstrained) MPC = LQR for any choice of the prediction horizon NN
 Linear complexity in horizon NN
zz∗ = −HH−1FFTTxx0
“Batch” solution
OO(NN3) complexity
uu0 ∗ xx0 = KKxx0
...

Constrained Linear MPC
Convert the problem to
Quadratic Programming (QP)
min
zz
1
2 zzTTHHzz + xx0 TTFFzz
s. t. GGzz ≤ WW + SSxx0
(quadratic objective)
(linear constraints)
• Popular noncommercial QP solvers
• OOQP, OSQP, qpOASES, ECOS (SOCP)
• Popular Commercial QP solvers
• GUROBI, MOSEK (LPs, QPs, SOCPs, SDPs and MIPs ... )
JJ(zz, xx0 ) = 1 2 zzTTHHzz + xx0 TTFFzz + 1 2 xx0 TTEExx0

Constrained Linear MPC
Initialize (xx0, uu0)
Given Ref trajectory (rrkk/xxddddsskk ) and measure state (feedback xxkk/yykk)
Covert the problem to QP
Controller failure Is there a solution?
Solve QP problem
Obtain incremental control input: ∆uu kk ... ... ... ...
Apply control input:uu kk = uu kk − 1 + ∆uu kk
No
Yes

Constrained Linear MPC
Approaches of solving a QP problem:
• Interior-point method
• More general
• Active-set methods
• Only inequal constraint
Feasible
region

• Constrained (non)linear finite horizon discrete time case
• No closed form solution, must be solved numerically
inequality constraints
equality constraints
xx ∈ XX,
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJ (xxkk , uukk)
ss. tt. xxkk+1 = ff xxkk, uukk ,
cckk xxkk , uukk ≤ 0,
uu ∈ UU,
hkk xxkk , uukk = 0,
Nonlinear process model
State constraints
input constraints
Constrained Nonlinear MPC

Vehicle Motion Control
Part II

Vehicle Motion Control: Architecture
30
• The presented MPC framework performs iterative trajectory optimization over a finite time
horizon.
• A motion model of the vehicle as process model, allows MPC to understand evolution of the
vehicle state.
• Planner’s bounds are encoded by constraints.
• The objective function shapes desired driving behavior in the most fundamental way possible.
Model Predictive
Controller
Low Level
Controller
States (measured or estimated)
Throttle/
Braking
Steer torque
Predicted
trajectory
Optimal control
horizon
Reference velocity
+ constraints
Reference Path
Motion
Planner

Vehicle Motion Control: Output
31
● MPC outputs a finite optimal control horizon
corresponding to the optimal trajectory for every
control iteration.
● In the specific implementation of MPC, the control
horizon is available up to its second derivatives.
○ Speed -> acceleration -> jerk
○ Steering angle -> steering rate -> steering
acceleration
Model Predictive
Controller
Low Level
Controller
States (measured or estimated)
Throttle/
Braking
Steer torque
Predicted
trajectory
Optimal control
horizon
Reference velocity
+ constraints
Reference Path
Motion
Planner

• Model – used to propagate the system to predict the future information
• Cost function – Minimize
• Deviation from desired trajectory
• Minimization of control command magnitude, etc.
• Constraints – subject to
• Longitudinal and later dynamic models
• Tire force limits,etc.
• Can incorporate low level controller, adding constraints for:
• Engine map
• Full dynamic vehicle model
• Actuator models
• Tire force models
Vehicle Motion Control: Model Predictive Controller

Vehicle Motion Control
Model

Kinematic Bicycle Model
̇xx = vvaa cos ψψ − vvyy sin(ψψ)
̇yy = vvaa sin ψψ + vvyy cos(ψψ)
̇φφ = rr
̇vvaa = 1 mm FFrr,aa − FFff,yy sin δδ + mmvvyyrr
̇vvyy = 1 mm (FFrr,yy + FFff,yy cos δδ − mmvvaarr)
̇rr = 1 IIzz (FFff,yyllff cos δδ − FFrr,yyllrr)
Dynamic Bicycle Model
vs. AccuracySimplicity
ψψ
ψψ
̇ppaa = vv cos(ψψ)
̇ppyy = vv sin(ψψ)
̇ψψ = vv LL tan(δδ)
̇vv = aa
Vehicle Model (review)
rr
rr
ψψ
PP(ppaa, ppyy)

Curvilinear Coordinates Vehicle Model
A. Rucco, G. Notarstefano and J. Hauser, "An Efficient Minimum-Time Trajectory Generation Strategy for Two-Track Car Vehicles," in IEEE Transactions on Control Systems Technology, vol. 23,
no. 4, pp. 1505-1519, July 2015, doi: 10.1109/TCST.2014.2377777.
The state and input variables are the optimization variables of MPC
State Variables:
xx =
ss
nnμμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ
Progress
Lateral error
Local heading
Velocity
Acceleration in projected driving  direction
Steering angle
Steering rate
Jerk
Steering accel
Curvilinear coordination model is an efficient model to consider both longitudinal and lateral motion.

Curvilinear Coordinates Vehicle Model
The so called arc velocity ̇ss gives a way of describing the vehicles motion along a reference trajectory parameterized by ss.
Vehicle speed along ss:
vvss = vvaaccccssμμ − vvyysinμμ = RR − nn ̇φφss
�vvss = RR − nn ̇φφss
̇ss = RR ̇φφss ⇒ ̇ss = RR RR − nn vvaaccccssμμ − vvyysinμμ
�
̇ss = RR RR − nn vvaaccccssμμ − vvyysinμμ
κκ = 1 RR ⇒ ̇ss = vvaaccccssμμ − vvyysinμμ 1 − nnκκ
̇ss =
vvaaccccssμμ − vvyysinμμ
1 − nnκκ
vvaa = vvccccssββ
vvyy = vvssvvnnββ
⇒ ̇ss = vvccccssββccccssμμ − vvssvvnnββssvvnnμμ 1 − nnκκ = vvccccss(ββ + μμ) 1 − nnκκ
̇nn = vvaassvvnnμμ + vvyyccccssμμ = vvccccssββssvvnnμμ + vvssvvnnββccccssμμ = vvssvvnn ββ + μμ
̇μμ = rr − ̇φφss = vv RRvv − κκ vvccccss ββ + μμ 1 − nnκκ = vvssvvnnββ llrr − κκ vvccccss ββ + μμ 1 − nnκκ

R
G
A
B
Curvilinear Coordinates Vehicle Model
The motion model is a discretized kinematic bicycle model in curvilinear coordinates.
J. Kong, M. Pfeiffer, G. Schildbach and F. Borrelli, "Kinematic and dynamic vehicle models for autonomous driving control design," 2015 IEEE Intelligent Vehicles Symposium
(IV), Seoul, 2015, pp. 1094-1099, doi: 10.1109/IVS.2015.7225830.
where ββ = tan−1( llrr
llrr+llff
tan(δδff))is slip angle
llff : length from front of the car to CoG
llrr: length from rear  of the car to CoG
̇xx =
̇ss
̇nn
̇μμ
̇vv
̇aa
̇δδ
̈δδ
=
vvccccss(μμ + ββ)
1 − nnκ
vvssvvnn(μμ + ββ)
vv
llrr
sin ββ − κ vvccccss(μμ + ββ) 1 − nnκ
aa
uujjddrrkk
̇δδ
uu ̈δδ
ssvvnnββ = llrr
RR ∴ RR = llrr ssvvnnββ
llff
sin(δδff − ββ) = RR sin(ππ 2 − δδff )
llff
sin δδffccccssββ − ccccss δδff ssvvnnββ = llrr ccccss δδffssvvnnββ
llff
tan δδff − ttaannββ = llrr ttaannββ

Vehicle model choice for MPC
Fast
- Linear
- Kinematics
- Decoupled
Accuracy
- Nonlinearity
- Dynamics
- Coupled

Vehicle Motion Control
Objective/Cost function

Vehicle Motion Control: Objective/Cost function
The objective function is our main mechanism to shape driving behavior.
The objective function has different types of components:
• Tracking objectives (Reference from planner)
• Comfort objectives (Comfortability of vehicle motion, perceived danger)
• Safety objectives (Constraint violation)
Different weights can be applied to separate cost terms in order to favor a certain trade-off.
JJ = wwtt � JJttrraattkkiimmtt + wwtt � JJttccmmffccrrtt +wwss � JJssaaffddttyy
where
wwtt is the weight for tracking cost,
wwtt is the weight for comfort cost,
wwss is the weight for safety cost.

vv
ββ
Vehicle Motion Control: Tracking Objective/Cost function
Tracking objective function:
• follow the planner path
• follow the “speed profile”
JJttrraattkkiimmtt = ww ̇ss � ̇ss − ̇ssrrddff
2
+ wwmm � nn2 + wwμμ � μμ + ββ 2
where
ww ̇ss is the weight for minimizing the longitudinal speed tracking error,
wwmm is the weight for minimizing the lateral error,
wwμμ is the weight for minimizing the heading error.

Vehicle Motion Control: Comfort Objective/Cost function
The comfort objective function:
JJttccmmffccrrtt = wwjjxx � jjaa2 + wwaaxx � aaaa2 + wwaayy � aayy2 + ww ̇δδ � ̇δδ + ww ̈δδ � ̈δδ2
Where wwjjxx is the weight for minimizing the longitudinal jerk,
wwaaxx is the weight for minimizing the longitudinal acceleration,
wwaayy is the weight for minimizing the lateral acceleration,
ww ̇δδ is the weight for minimizing the steering rate,
ww ̈δδ is the weight for minimizing the steering acceleration.

Vehicle Motion Control: Safety Objective
• Input constraints are dictated by physical constraints on the actuators and are usually “hard”.
• State/output constraints arise from practical restrictions on the allowed operating range and are
rarely hard.
• Hard state/output constraints always lead to complications in the controller implementation,
• Feasible operating regime is constrained even for stable systems,
• Controller patches must be implemented to generate reasonable control action when
measured/estimated states move outside feasible range because of disturbances or noise.
• In industrial implementations, typically, state constraints are softened.
Safety cost: constraint violation            Soft Constraints: Motivation

Vehicle Motion Control: Safety Objective
• Slack variables (λλkk) are, just like states and inputs, free variables the optimizer can alter and
soften the constraint.
• Violating constraints is not cheap and should be penalized accordingly.
xx ∈ XX,
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJssttaattdd (xxkk, uukk)
ss. tt. xxkk+1 = ff xxkk , uukk ,
cckk xxkk , uukk ≤ 0,
uu ∈ UU.
cckk xxkk , uukk, λλkk ≤ 0,
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJssttaattdd (xxkk, uukk, λλkk)
ss. tt. xxkk+1 = ff xxkk , uukk ,
xx ∈ XX,
uu ∈ UU,
λλ ∈ Λ.
Original problem: “Softened” problem:

Vehicle Motion Control: Safety Objective/Cost function
The safety objective function:
Can use the constraint violation => slack to estimate
JJssaaffddttyy = λλssccfftt TT EEλλssccfftt + �HHλλhaarrdd
with EE = ddvvaadd(wwλλnn,ssssffss , wwλλvv,ssssffss , wwλλaa,ssssffss ), �HH = [wwλλnn , wwλλaa , wwλλss ].
λλssccfftt =
λλmm,ssccfftt
λλvv,ssccfftt
λλaa,ssccfftt
λλhaarrdd =
λλmm
λλaa
λλss
Lateral error violation
speed violation
acceleration violation

Vehicle Motion Control: Objective/Cost function
The full objective function:
JJttrraattkkiimmtt = ww ̇ss � ̇ss − ̇ssrrddff + wwmm � nn2 + wwμμ � μμ + ββ 2
JJttccmmffccrrtt = wwjjxx � jjaa2 + wwaaxx � aaaa2 + wwaayy � aayy2 + ww ̇δδ � ̇δδ + ww ̈δδ � ̈δδ2
JJssaaffddttyy = λλssccfftt TT EEλλssccfftt + �HHλλhaarrdd
Is that enough?

Vehicle Motion Control: Terminal cost and constraint
What can go wrong with “standard-finite-horizon” MPC?
• No feasibility guarantee, i.e., the MPC problem may not have a solution.
Example: inclusion of some “hard-to-achieve” constraints.
• No stability guarantee, i.e., trajectories may not converge to the origin.
Example: short horizon.
How to solve?
→ Introduce terminal cost and constraint to explicitly ensure feasibility and stability.

Vehicle Motion Control: Terminal Objective/Cost function
• The terminal cost is the cost imposed on the final stage of the finite prediction horizon and is
generally different from regular stage objectives.
• Aim to improve closed loop stability and overall cost by designing a terminal cost that accounts
for the lack of an infinite optimization horizon.
• In many cases, nonlinear MPC does not need a terminal cost and/or constraint for closed loop
stability, but this is generally hard to prove.
cckk xxkk , uukk, λλkk ≤ 0,
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJssttaattdd (xxkk, uukk, λλkk) + JJttddrrmmiimmaall (xxNN)
ss. tt. xxkk+1 = ff xxkk , uukk ,
xx ∈ XX,
uu ∈ UU,
λλ ∈ Λ.

Vehicle Motion Control: Terminal cost
Choice of Terminal Set and Cost:
• Terminal constraint provides a sufficient condition for stability.
• In practise: Enlarge horizon and check stability by sampling.
• For small horizon length NN, terminal constraint can be chosen as 0 for simplest choice but small
RoA (region of attraction).
• For large horizon length NN, RoA approaches maximum control invariant set.
• RoA without terminal constraint maybe larger than for MPC with terminal constraint but
characterization of RoA extremely difficult.

Vehicle Motion Control: Objective/Cost function
• The terminal cost imposes a high cost on not being aligned with the reference path (direction of
movement) in the final stage.
• The terminal objective “ensures” that we are following the reference path closely enough to act
on information beyond the control horizon.

Vehicle Motion Control
Inequality constraints and slack

Linear state and input inequality constraints
General nonlinear inequality constraints
Collision constraint derived from hard upper speed bound.
Speed constraint derived from soft upper speed bound.
Spatial soft/hard tube constraints imposed on car footprint.
Combined acceleration constraint on hard bounds.
Acceleration constraint on comfort bounds.
Speed dependent steering rate constraint.
Vehicle Motion Control: Inequality constraints

Vehicle Motion Control: Inequality constraints and slack
• The hard speed constraint is integrated to obtain a station constraint, representing a collision constraint.
For the hard bound, a station constraint is preferred, since speed constraint violation introduces integrated
station error. This approach of obtaining the station constraint is not ideal since it does not guarantee the
original speed constraint to be satisfied. Preferably, MPC receives the true station constraints imposed by
the environment.
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Vehicle Motion Control: Inequality constraints and slack
Constraints are modeled such that they allow for slack at a certain cost.
vv − λλ ≤ vvmmaaaa
The existence of slack variables is motivated by:
• Due to suddenly changing environments/constraints, being outside of the feasible
region is inevitable.
• When entering the infeasible region is the only option, we still want MPC to succeed in
finding a solution that makes a trade-off in constraint violations.
• Slack helps the solver converge when initialized outside of the feasible region.
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Vehicle Motion Control: Inequality constraints and slack
Spatial tube constraints
Lateral position and shift of corners due to
rotation of the car wrt the reference path Width of the tube at the corners
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Max Acceleration constraint:
• Vehicle dynamics are naturally defined in total accelerations
(lateral and longitudinal combined).
• An elliptical constraint is formulated to capture the constraint
on total accelerations.
Vehicle Motion Control: Inequality constraints and slack
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Comfort acceleration constraint
• Accelerations in the driving direction within comfortable bounds should be free to execute.
• Accelerations beyond comfort level are penalized with a soft bound on forward and backward
accelerations individually.
Vehicle Motion Control: Inequality constraints and slack
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Process model
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJssttaattdd (xxkk, uukk, λλkk) + JJttddrrmmiimmaall (xxNN)
ss. tt. xxkk+1 = ff xxkk , uukk ,
cckk xxkk , uukk, λλkk ≤ 0,
xx ∈ XX,
uu ∈ UU,
λλ ∈ Λ.
Model Predictive Control Formulation: Summary
MPC solves the following Optimal Control Problem for every control iteration
● MPC aims to find an optimal solution over a finite discrete (time) horizon of NN steps.
Objective
Inequality constraints
State constraints
Actuation limits
Optimal sequence control actions
State Variables:
xx =
ss
nn
μμ
vv
aa
δδ
̇δδ
Input variable:
uu = uujjddrrkk uu ̈δδ

Vehicle Motion Control
MPC solver

Different MPC solvers
60
Software Year Target License
ACADO Codegen 2009 NMPC LGPL v3
qpOASES 2006 QP LGPL v2.1
FORCES 2011 QP, QCQP proprietary
FORCES NLP 2017 NMPC proprietary
OSQP 2017 QP Apache v2.0
acados 2018 NMPC 2-clause BSD

Vehicle Motion Control
How to improve the computation time?
Part III

MPC complexity
MPC QP Problem
(QP: Quadratic Programming)
• Number of states
• Number of constraints
• Length of the horizon
MPC complexity
min
zz
1
2 zzTTHHzz + xx0 TT FFzz
s. t. GGzz ≤ WW + SSxx0

MPC complexity
Autonomous vehicle application
• Fast and real time: sampling time is in milliseconds scale
• Limited memory: cost of vehicle
How to make MPC faster?
• Reduce model order
• Shorter horizon
• Reduced Number of constraints
• Lower Precision Operations and data representation
Any systematic method?
• Explicit MPC

Explicit MPC
Can we implement constrained linear MPC without an online QP solver?
• Online optimization: given xx tt , solve the problem at each time step tt
(the control law uu = uu0 ∗ xx is implicitly defined by the QP solver)
• Offline optimization: solve the QP in advance for all xx tt in a given range to find the control law
uu = uu0 ∗ xx explicity
 Multi-parametric Quadratic Programming (mpQP)
 Quadratic Programming (QP)

Explicit MPC
Example
JJ∗ xx = min
zz
JJ zz, xx = 1 2 zz2
s. t. zz ≤ 1 + 3xx
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
KKT condition:
zz + λλ = 0
λλ(zz − 3xx − 1) = 0
λλ ≥ 0
zz − 3xx − 1 ≤ 0
It can be proved that the multiparametric solution of a strictly convex QP is continuous and
piecewise affine.
− 1 3

Explicit MPC

Explicit MPC
The number of regions is (usually) exponential with the number of possible combinations of active
constraints.
Borrelli, Francesco, Alberto Bemporad, and Manfred Morari. Predictive control for linear and hybrid systems. Cambridge University Press, 2017.
Too many regions make explicit MPC less attractive, due to memory (storage of polyhedra) and
throughput requirements (time to locate xx0).
?

Vehicle Motion Control
A simple example

Process model
min
UU≜ uukk|kk,uukk+1|kk,...
JJ xxkk, UU = �
kk=0
NN−1
JJssttaattdd (xxkk, uukk, λλkk) + JJttddrrmmiimmaall (xxNN)
ss. tt. xxkk+1 = ff xxkk , uukk ,
cckk xxkk , uukk, λλkk ≤ 0,
xx ∈ XX,
uu ∈ UU,
λλ ∈ Λ.
Model Predictive Control: A simple example (Formulation)
MPC solves the following Optimal Control Problem for every control iteration
● MPC aims to find an optimal solution over a finite discrete (time) horizon of NN steps.
Objective
Inequality constraints
State constraints
Actuation limits
Optimal sequence control actions

̇xx = vvaa cos ψψ − vvyy sin(ψψ)
̇yy = vvaa sin ψψ + vvyy cos(ψψ)
mm ̇vvaa = mmvvyyrr + FFrr,aa − FFff,yy sin δδ
mm ̇vvyy = FFrr,yy + FFff,yy cos δδ − mmvvaarr
IIzz ̇rr = FFff,yyllff cos δδ − FFrr,yyllrr
Linear Dynamic Bicycle Model:
Trade off between model accuracy and solve time
rr
ψψ
Model Predictive Control: A simple example (Model)
Recall tire force FFyyff = 2ccff(δδ − θθvvff)
FFyyrr = 2ccrr(−θθvvrr)

The objective function is our main mechanism to shape driving behavior.
The objective function has different types of components:
• Tracking objectives (Reference from planner)
• Comfort objectives (Comfortability of vehicle motion, perceived danger)
Different weights can be applied to separate cost terms in order to favor a certain trade-off.
JJ = wwtt � JJttrraattkkiimmtt + wwtt � JJttccmmffccrrtt
where
wwtt is the weight for tracking cost,
wwtt is the weight for comfort cost,
Model Predictive Control: A simple example (Objective/Cost function)
ppccssvvccnn eerrrrccrr, eepp + vveellccccvvttyy eerrrrccrr, eevv + heeaaddvvnndd eerrrrccrr, eeφφ ccccnnttrrccll vvnnppuutt: sstteeeerrvvnndd, δδ, ̇δδ + aacccceell, aa, ̇aa

Advantages of MPC
• Straightforward formulation
• Explicitly handles constraints
• Applicable to linear or nonlinear models
Disadvantages of MPC
• Computationally expensive
• May or may not be stable
• May or may not be feasible
Model Predictive Control: Summary

Thanks for Listening

## 推荐学习资源

- [Modern Robotics 控制章节](https://modernrobotics.northwestern.edu/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)

## 关联技能点

→ `motion-control`、`ro-control`、`contact-mech`、`planning`、`retarget`
