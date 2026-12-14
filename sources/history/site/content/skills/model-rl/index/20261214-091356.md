+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型基强化学习"
skill_id = "model-rl"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:03"
version = 12
description = "模型基强化学习：DreamerV3/TD-MPC2/Dreamer 4 世界模型 RL、MuZero 表征学习、RSSM 与想象 rollout、规划与学习的结合，含架构、对比表、代码与面试追问链。"
math = true
+++

# 模型基强化学习

> **等级**：高阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`model-rl`

## 技能概述

模型基强化学习（Model-Based RL）先学环境动力学模型，再在模型里做规划或生成数据训练策略，样本效率远高于无模型方法。代表路线：**Dreamer 系列**（在 RSSM 潜空间里想象 rollout 训练 Actor-Critic）、**MuZero**（学一个用于预测的隐状态模型 + MCTS 规划）、**TD-MPC2**（潜空间模型预测控制）。核心对立面是 model-free RL（PPO/SAC 等直接从经验学策略）。

```mermaid
flowchart TD
    A[真实经验] --> B[学世界模型<br/>RSSM / 隐动态]
    B --> C{怎么用模型}
    C -->|想象训练| D[Dreamer: 潜空间 rollout<br/>训练 Actor-Critic]
    C -->|在线规划| E[TD-MPC2: MPC over latent]
    C -->|MCTS| F[MuZero: 隐状态 + 树搜索]
    D & E & F --> G[输出动作到真实环境]
```

## 世界模型与 RSSM

RSSM（Recurrent State Space Model）是 Dreamer 的核心：隐状态 $h_t$（确定性，GRU 递推）+ 随机状态 $z_t$（随机，建模不确定性）：
$$
h_t = f(h_{t-1}, z_{t-1}, a_{t-1}),\quad z_t\sim p(z_t\mid h_t)
$$
模型预测奖励 $\hat r_t$、价值 $\hat v_t$ 和重构观测 $\hat x_t$，整体用 KL + 重构 + 奖励/价值预测联合训练。想象 rollout 就是从当前隐状态出发，用模型连续预测未来，在想象轨迹上训练策略。

## 主流方法对比

| 方法 | 模型 | 规划/学习 | 特点 |
|---|---|---|---|
| DreamerV3 | RSSM 潜世界模型 | 想象轨迹训练 Actor-Critic | 样本高效、跨域通用 |
| MuZero | 隐动态 + 奖励/价值预测 | MCTS 规划 | 无需显式环境模型、棋类/Atari 强 |
| TD-MPC2 | 潜动力学 + Terminal 价值 | 潜空间 MPC（MPPI） | 连续控制、规划实时 |
| Dreamer 4 | 更强世界模型 + 蒸馏策略 | 想象 + 快速推理 | 兼顾训练效率与部署速度 |

## Model-Based vs Model-Free

| 维度 | Model-Based | Model-Free |
|---|---|---|
| 样本效率 | 高（模型里造数据） | 低（靠真实交互） |
| 计算开销 | 训练/规划重 | 推理轻 |
| 模型误差 | 累积误差、分布外失真 | 无模型误差问题 |
| 代表 | Dreamer/MuZero/TD-MPC2 | PPO/SAC/DQN |

## 代码：想象 rollout 训练骨架

```python
def imagine_train(world_model, actor, critic, h0, horizon=15, gamma=0.99):
    h, z = h0, sample_prior(h0)
    lambda_returns = 0.0
    actor_loss = 0.0
    for t in range(horizon):
        a = actor(torch.cat([h.detach(), z.detach()]))
        h, z = world_model.transition(h, z, a)      # 潜空间转移
        r_hat = world_model.reward(h, z)
        v_hat = critic(h, z)
        # λ-return 反向累积
        lambda_returns = r_hat + gamma * (0.95 * lambda_returns + 0.05 * v_hat.detach())
        actor_loss += -lambda_returns.mean()
    return actor_loss
```

## 面试追问链

- **Q：Model-Based RL 为什么样本效率高？** → 学到环境模型后可在模型里生成大量想象数据训练策略，减少对真实环境交互的依赖。
- **Q：Dreamer 的 RSSM 为什么要分确定性和随机状态？** → 确定性状态 $h$ 记忆历史，随机状态 $z$ 建模环境随机性与观测不确定性，二者结合既能记忆又能表达多模态未来。
- **Q：MuZero 为什么不需要真实环境模型？** → 它学的是"对规划有用"的隐动态（预测奖励/价值/策略），不要求重建观测，因此更聚焦于决策。
- **Q：模型误差怎么处理？** → 短程 rollout、定期用真实数据校正、模型集成量化不确定性、价值函数兜底长程回报。
- **Q：TD-MPC2 和 Dreamer 的区别？** → Dreamer 用想象数据训练策略（学习为主）；TD-MPC2 在潜空间做在线 MPC 规划（规划为主），实时性靠 MPPI 与蒸馏。


<!-- course-full-migration:foundation-of-embodied-ai -->
## 基于世界模型的强化学习：从模型学习到可微策略优化

| 项目 | 说明 |
|---|---|
| 主题 | 基于模型的强化学习与可微策略优化 |
| 适用读者 | 已了解 MDP、PPO/SAC 与基本机器人动力学的学习者 |
| 修订日期 | 2026-10-30 |
| 许可 | CC BY-NC-SA 4.0 · Xiong Zeng and contributors |

### 1. 为什么需要 Model-Based RL？

#### 1.1 从一个直观的机器人任务开始

设机器人需要用手指将物体旋转到目标姿态。执行一个关节动作后，物体可能旋转，也可能因摩擦不足而滑落。**若能在执行前预测这些后果，就可以评估动作是否值得尝试。** 这正是基于模型的强化学习（Model-Based Reinforcement Learning, MBRL）的出发点。

在马尔可夫决策过程（MDP）中，状态按真实转移核 $P(s_{t+1}\mid s_t,a_t)$ 演化。目标是选择策略 $\pi$，最大化折扣回报：

$$
J(\pi)=\mathbb E_{P,\pi}\left[\sum_{t=0}^{T-1}\gamma^t r(s_t,a_t)\right].
$$

**Model-Free RL**（如 PPO、SAC）可直接利用收集到的转移与回报更新策略或价值函数，并不要求显式预测下一状态。**Model-Based RL** 则额外使用一个已知或学习得到的模型 $\hat P$，或者确定性模型 $f_\omega$：

$$
\hat s_{t+1}=f_\omega(s_t,a_t).
$$

需要区分三个独立问题：**是否有动力学模型、模型是否可微、是否通过模型对策略求导**。例如，MPC 可以用黑盒模拟器规划，MBPO 可以用模型生成数据再训练 SAC，而 SHAC / SuperMimic 利用可微计算图直接优化 Actor。

#### 1.2 一张图理解模型如何参与闭环

```mermaid
flowchart LR
  A["真实机器人 / 物理仿真器"] --> B["采集状态、动作、奖励"]
  B --> C["Replay Buffer"]
  C --> D["训练和验证世界模型"]
  D --> E["规划 / 想象未来轨迹"]
  E --> F["更新动作或策略"]
  F --> A
```

*图 1：通用 MBRL 闭环。在线规划可以在当前时刻直接选择动作；策略学习则将改进结果写入 Actor 参数。*

这个闭环解释了 MBRL 的潜在优势与代价：模型可反复用于低成本预测，但模型错误也会被策略利用（**model exploitation**）。因此模型学习和真实环境反馈必须配合，不能只相信想象回报。

<a id="course-02"></a>

### 2. 如何学习一个世界模型？

#### 2.1 先明确状态、动作与观测

在机器人问题中，可将状态、动作和观测写为：

$$
\begin{aligned}
s_t&=(q_t,\dot q_t,x_t^{\mathrm{obj}},v_t^{\mathrm{obj}}),\\
a_t&=\text{实际施加的关节控制命令},\\
o_t&=h(s_t)+\eta_t.
\end{aligned}
$$

$q_t,\dot q_t$ 为关节位置/速度，$x_t^{\mathrm{obj}},v_t^{\mathrm{obj}}$ 为物体位姿/速度；$\eta_t$ 表示观测噪声。摩擦、质量、惯量、执行器增益等环境参数可记为 $\xi$。**仿真器内部的特权状态 $s_t$ 不等于真机可获得的观测 $o_t$。** 学习阶段可以利用特权状态，但部署后的 Actor 必须满足传感器限制。

数据通常存入 Replay Buffer：

$$
\mathcal B=\{(s_t,a_t,r_{t+1},s_{t+1},d_{t+1},g_t,\xi)\}.
$$

其中 $g_t$ 是目标或参考动作，$d_{t+1}$ 是终止标记。记录的 $a_t$ 应是**噪声注入、裁剪、限幅之后真正执行的动作**。还应区分成功/失败终止与时间截断，避免把跨越环境 Reset 的记录当作连续轨迹。

#### 2.2 从单步拟合走向多步预测

最简单的世界模型通过监督学习最小化单步预测误差：

$$
\mathcal L_1(\omega)=\mathbb E_{\mathcal B}\bigl[\|f_\omega(s_t,a_t,\xi)-s_{t+1}\|_{W_s}^2\bigr].
$$

然而，策略优化需要在模型里连续执行多步。此时模型接收的是**自己上一步预测的状态**，而不是真实状态：

$$
\hat s_t=s_t,\qquad
\hat s_{t+j+1}=f_\omega(\hat s_{t+j},a_{t+j},\xi).
$$

用真实轨迹中的动作序列监督 $K$ 步自回归预测，可以定义：

$$
\mathcal L_K(\omega)=\mathbb E_{\mathcal B}\sum_{j=1}^{K}
\|\hat s_{t+j}-s_{t+j}\|_{W_s}^2.
$$

**为何单步准确还不够？** 假设每步位置预测都有微小误差；后续预测会把前一步误差继续传入模型。更严重的是，Actor 可能改变动作，使状态进入训练数据未覆盖的区域。多步误差与策略实际得到的回报，因而都应独立检查。

对四元数姿态，应处理 $q$ 与 $-q$ 的等价性，可使用测地角误差等合适的旋转损失。奖励、无噪观测和终止概率也可以是模型输出；如果奖励能从预测状态精确计算，就无需额外学习奖励网络。

#### 2.3 训练流程与可信度检验

一次完整迭代通常是：**采集数据 → 划分训练/验证轨迹 → 拟合单步或多步模型 → 在留出轨迹上评估 → 用模型改善策略 → 重新采集数据**。重点不只是减小训练损失，还要回答以下问题：

- **预测误差：**1、$K$、$H$ 步误差是否随预测长度急剧增大？
- **数据覆盖：**新策略访问的状态是否超出 Buffer 的分布？
- **不确定性：**多个模型（ensemble）在同一状态的预测是否分歧？
- **真实效果：**想象回报提高，真实仿真器中的任务回报是否也提高？

PETS 使用概率动力学集成与轨迹采样来表达预测不确定性；单个确定性代理模型更轻量，但通常更依赖持续的数据刷新与保守的策略更新。

<a id="course-03"></a>

### 3. 如何利用世界模型改善动作？

理解算法差异的关键不是模型网络结构，而是**模型输出最后怎样影响动作**。

| 方法 | 模型的作用 | 优化变量及机制 | 训练或执行时的计算 |
|---|---|---|---|
| Dyna / MBPO | 生成额外状态转移 | 用 SAC / TD 等方法训练 Actor–Critic | 训练期主要使用 |
| PETS / MPC | 预测候选动作序列 | 用 CEM / MPPI 等搜索动作块 | 执行时反复规划 |
| Dreamer | 在潜状态中想象未来 | 通过可微想象轨迹训练 Actor 与 Value | 训练期主要使用 |
| SHAC | 使用可微物理仿真器 | 短视野 BPTT + Critic | 训练期主要使用 |
| SuperMimic | 学习可微动力学代理模型 | 短视野 BPTT + Critic | 训练期主要使用 |

> **分类提醒：**“潜空间想象”和“可微策略学习”不是互斥类别：原始 Dreamer 本身也通过可微潜空间轨迹传播价值梯度。SHAC 使用的是可微物理引擎，而非必须学习的世界模型。

#### 3.1 规划一段动作，还是训练一个反馈策略？

PETS / MPC 类方法在当前状态下搜索一个动作序列 $A=(a_0,\ldots,a_{H-1})$：

$$
A^*=\arg\max_A\,\mathbb E_{\hat P}\left[
\sum_{t=0}^{H-1}\gamma^t r(\hat s_t,a_t)\right].
$$

CEM 按高回报样本更新候选动作分布；MPPI 按轨迹代价/回报加权动作扰动。模型可以是黑盒，**不需要计算** $\partial f_\omega/\partial a$。在线规划每个控制周期都要重复计算；反之，策略学习训练一个 $a_t=\pi_\theta(o_t)$，部署时通常只需一次前向推理。

**下一步的问题：** 如果模型可以求导，能不能不搜索每条动作序列，而直接学习“什么状态该做什么动作”？这就引出了 Pathwise Gradient。

<a id="course-04"></a>

### 4. 为什么可微模型能直接优化策略？

#### 4.1 两步例子：过去的动作也影响未来

考虑一个刻意简化的一维系统：

$$
s_{t+1}=s_t+a_t,\qquad a_t=\theta s_t,\qquad s_0=1.
$$

第一步、第二步的状态为：

$$
s_1=1+\theta,\qquad s_2=(1+\theta)^2.
$$

于是：

$$
\frac{\mathrm ds_2}{\mathrm d\theta}=2(1+\theta).
$$

如果目标是使 $s_2$ 接近 $s^*$，设 $J(\theta)=-(s_2-s^*)^2$，则

$$
\frac{\mathrm dJ}{\mathrm d\theta}
=-2(s_2-s^*)\,2(1+\theta).
$$

这里的梯度不仅包括第二步动作对状态的影响，也包括**第一步动作改变了第二步起始状态**这一间接效应。对长轨迹反复应用链式法则，就是 Through-Time Backpropagation（BPTT）。

#### 4.2 一般可微闭环的链式法则

设模型参数 $\omega$ 在本次 Actor 更新中固定：

$$
a_t=\pi_\theta(h(\hat s_t),g_t),\qquad
\hat s_{t+1}=f_\omega(\hat s_t,a_t,\xi).
$$

令 $D_t=\mathrm d\hat s_t/\mathrm d\theta$。在目标 $g_t$ 与环境参数 $\xi$ 固定时，

$$
\begin{aligned}
\frac{\mathrm da_t}{\mathrm d\theta}
&=\frac{\partial\pi_\theta}{\partial\theta}
+\frac{\partial\pi_\theta}{\partial o_t}
\frac{\partial h}{\partial s_t}D_t,\\[3pt]
D_{t+1}&=\frac{\partial f_\omega}{\partial s_t}D_t
+\frac{\partial f_\omega}{\partial a_t}
\frac{\mathrm da_t}{\mathrm d\theta}.
\end{aligned}
$$

如果想象的初始状态从 Buffer 采样并视为常量，则 $D_0=0$；但此后每一步都会积累此前动作的影响。实际实现通常交给自动微分，而不是显式存储完整 Jacobian。

#### 4.3 从状态梯度到策略目标

忽略终止细节，短时域想象目标可以写成：

$$
\hat J_H(\theta)=\mathbb E\left[
\sum_{t=0}^{H-1}\gamma^t\hat r(\hat s_t,a_t)
+\gamma^H V_\psi(\hat s_H)\right].
$$

梯度沿着 $\theta\to a_t\to\hat s_{t+1}\to\hat r, V_\psi$ 传播。与 PPO 的似然比梯度不同，这个方向依赖**动力学 Jacobian 是否可靠**。严格地说，它优化的是近似模型中的 $\hat J_H$，不保证等于真实系统 $J$ 的无偏梯度。

**一个重要实现细节：** 更新 Actor 时可以冻结 $\omega$，但不能把整个世界模型放进 `no_grad()`；冻结参数与切断动作到下一状态的梯度是两回事。

<a id="course-05"></a>

### 5. SHAC：短视野 BPTT 为什么需要 Critic？

#### 5.1 长视野不一定更好

把轨迹展开很多步会遇到两个问题：**Jacobian 连乘造成梯度消失/爆炸**，以及**模型预测误差沿轨迹累积**。SHAC（Short-Horizon Actor–Critic）的思路是只对较短的 $H$ 步做 BPTT，同时用价值函数估计更远的未来：

$$
G_t^{(H)}=\sum_{j=0}^{H-1}\gamma^j r_{t+j+1}
+\gamma^H V_\psi(s_{t+H}).
$$

前半部分让 Actor 获得近端的可微反馈；末尾 $V_\psi$ 提供长期任务信息。这并不消除 Critic 的误差，只是通过“短视野 + 终值近似”在两种困难之间折中。

#### 5.2 Critic 从哪里来？

Critic 仍需从轨迹数据中学习。一个易于理解的 $k$ 步 bootstrap 目标是：

$$
\widetilde V_t^{(k)}=
\sum_{j=0}^{k-1}\gamma^j r_{t+j+1}
+\gamma^k V_{\bar\psi}(s_{t+k}),\qquad
\mathcal L_V=\mathbb E\bigl[(V_\psi(s_t)-\widetilde V_t^{(k)})^2\bigr].
$$

可以用 TD($\lambda$) 对不同 $k$ 的回报加权。实际任务中，真实 Episode 终止后不应继续 bootstrap；时间上限截断是否保留尾项需根据环境语义决定。训练 Critic 的目标和 Actor 使用的可微轨迹，也不必是完全相同的一批样本。

#### 5.3 SHAC 与 SuperMimic 的梯度路径

```mermaid
flowchart TB
  subgraph S["SHAC：可微物理仿真"]
    direction LR
    S1["Actor"] --> S2["可微物理仿真器"] --> S3["短视野奖励 + Critic"] --> S4["BPTT 更新 Actor"]
  end
  subgraph M["SuperMimic：学习的可微动力学"]
    direction LR
    M1["Actor"] --> M2["学习的代理模型"] --> M3["短视野奖励 + Critic"] --> M4["BPTT 更新 Actor"]
  end
```

*图 2：两者共享优化原理，但可求导的动力学来源不同。SHAC 对可微物理仿真器求导；SuperMimic 对从普通仿真数据训练的可微代理模型求导。*

<a id="course-06"></a>

### 6. SuperMimic：从仿真数据到可微策略学习

[SuperMimic（2026）](https://arxiv.org/abs/2610.28480) 研究人形机器人的大规模全身动作跟踪。它使用普通刚体仿真器提供训练数据，用一个**共享的可微动力学模型**来训练跟踪策略，不要求对底层物理仿真器反向传播。

#### 6.1 三阶段闭环训练

1. **收集真实仿真轨迹：**当前 Actor 在物理仿真器中执行，记录实际动作、状态转移、奖励及参考命令，加入 Replay Buffer。
2. **更新世界模型：**从 Buffer 取连续片段，训练自回归动力学预测（以及任务需要的观测、奖励和终止表示）。
3. **更新 Actor–Critic：**从 Buffer 中的真实状态启动短步想象；保持模型权重不更新，但保留通过模型到动作的反向传播；用 Critic 补偿想象视野以外的长期回报。然后返回第 1 步。

这个循环最值得注意的是：**模型和策略可以交替改进，而不是先离线训练一个固定模型再无限制地优化 Actor**。

#### 6.2 不要混淆训练窗口 $K$ 和想象长度 $H$

论文中的代表性设置是 **$K=8$ 步模型训练窗口**和 **$H=32$ 步 Actor 想象轨迹**：

| 量 | 出现在哪一步？ | 用来做什么？ |
|---|---|---|
| $K=8$ | 世界模型训练 | 用有监督的自回归多步损失拟合动力学 |
| $H=32$ | Actor–Critic 更新 | 沿预测轨迹计算短视野回报、终值与策略梯度 |

两者不必相等。**$K=8$ 并不意味着模型只能够预测八步**；模型仍能递归展开更久，但超过监督窗口的误差和梯度可信度必须额外检验。同样，$H=32$ 也不意味着每次世界模型训练都必须取 32 步监督数据。

#### 6.3 梯度、观测和论文结果的边界

世界模型可以使用仿真器特权状态作监督，但 Actor 在部署时不能依赖不可获取的特权信息；目标动作的相位与时间也应在 Actor/Critic 中对齐。在 Actor 更新阶段，**冻结模型参数不等于切断模型的输入梯度**。

原论文报告单张 H100 约 3 小时的训练即可超过已发布的 SONIC 模型回报，并报告大规模动作跟踪和 Unitree G1 真机演示。但不同系统的硬件、数据与工程配置并不完全一致，这些数字不能理解为“BPTT 相对 PPO 的严格同预算加速比”。此外，论文验证的是**人形全身动作跟踪**，并未证明相同方法已经完成灵巧手真机掌内旋转。

<a id="course-07"></a>

### 7. 扩展到灵巧手：接触梯度与部署边界

#### 7.1 为什么接触会使梯度难用？

在抓取和掌内旋转中，手指与物体会在分离（separation）、碰撞（impact）、黏着（stick）和滑动（slip）之间切换。最简单的分段映射就能说明问题：

$$
y=\max(0,x+a),\qquad
\frac{\partial y}{\partial a}=
\begin{cases}0,&x+a<0,\\1,&x+a>0.\end{cases}
$$

在 $x+a=0$ 的切换点，经典导数不存在。真实刚体接触更复杂；一个光滑神经网络可能准确拟合附近状态值，却**平滑掉了决定动作方向的接触切换**。因此低预测 MSE 并不能保证 BPTT 获得正确的控制梯度。

#### 7.2 怎样判断代理梯度是否可信？

除了比较 $\|f_\omega(s,a)-F_{\mathrm{sim}}(s,a)\|$，还应选取动作方向 $u$，用小幅正负扰动检查实际仿真回报：

$$
\Delta_u J_{\mathrm{sim}}
=J_{\mathrm{sim}}(a+\varepsilon u)-J_{\mathrm{sim}}(a-\varepsilon u).
$$

将其符号和局部趋势与模型预测比较。靠近碰撞阈值时，这只是**有限扰动方向性检验**，不是在声称真实动力学处处可微。若模型更新后想象回报升高、物理仿真成功率却下降，应优先怀疑模型偏差或分布漂移。

#### 7.3 用灵巧手掌内旋转串起整门课

以“抓稳物体 → 手指交替施力 → 旋转到目标姿态”为例，世界模型宜包含关节位置/速度、物体位姿/速度、最近动作、目标姿态以及可能影响响应的执行器和摩擦上下文。对于 Revo3 一类灵巧手，还需确认控制命令与仿真实际执行动作一致，检查接触模型和观测延迟。

最重要的三个检验维度是：**轨迹预测**（物体姿态/速度）、**接触事件**（分离/滑移/掉落）和**闭环任务表现**（旋转误差与成功率）。从 SuperMimic 到这种任务属于有研究价值的迁移设想，而不是原论文已经验证的性能结论。

<a id="course-08"></a>

### 8. 回顾、自测与参考资料

#### 8.1 一句话串起各个方法

**MBRL** 用模型预估未来；**PETS/MPC** 在模型中搜索当前动作；**MBPO** 用模型产生训练数据；**Dreamer** 在潜空间想象并学习行为；**SHAC** 通过可微物理仿真器进行短视野策略梯度优化；**SuperMimic** 用从普通仿真轨迹学到的可微代理模型实现类似的短视野 Actor–Critic 更新。

#### 8.2 自测问题

1. 为什么“使用模型”不等于“对模型反向传播”？PETS 和 SuperMimic 分别怎样改善动作？
2. 推导两步例子中的 $\mathrm ds_2/\mathrm d\theta$，并指出第一步动作的间接影响。
3. 为什么 $K=8$ 的世界模型训练与 $H=32$ 的策略想象不矛盾？
4. SHAC 和 SuperMimic 的**可微计算图**分别从哪里来？
5. 对于灵巧手滑移，如何检验低模型预测误差是否也对应可信的动作改进方向？

#### 8.3 主要参考资料

- [Sutton, *Dyna: Integrated Architectures for Learning, Planning, and Reacting*（1991）](https://www.cs.utexas.edu/~pstone/Courses/394Rspring13/resources/sutton91dyna.pdf)
- [Chua et al., *PETS: Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models*（NeurIPS 2018）](https://arxiv.org/abs/1805.12114)
- [Janner et al., *When to Trust Your Model: Model-Based Policy Optimization*（NeurIPS 2019）](https://arxiv.org/abs/1906.08253)
- [Hafner et al., *Dream to Control: Learning Behaviors by Latent Imagination*（ICLR 2020）](https://arxiv.org/abs/1912.01603)
- [Xu et al., *Accelerated Policy Learning with Parallel Differentiable Simulation*（SHAC，ICLR 2022）](https://arxiv.org/abs/2204.07137)
- [Liao et al., *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*（2026）](https://arxiv.org/abs/2610.28480)

外部论文、代码及图片遵循其各自许可。


<!-- course-full-migration:hrl:lesson17:start -->

## 动手学强化学习 · 第17章 基于模型的策略优化

教程链接：[基于模型的策略优化](https://github.com/boyu-ai/Hands-on-RL/blob/main/第17章-基于模型的策略优化.ipynb)

在连续型状态和动作的环境中，我们需要像 PETS 算法一样学习一个用神经网络表示的环境模型，此时若继续利用 Dyna 的思想，可以在任意状态和动作下用环境模型来生成一些虚拟数据，这些虚拟数据可以帮助进行策略的学习。如此，通过和模型进行交互产生额外的虚拟数据，对真实环境中样本的需求量就会减少，因此通常会比无模型的强化学习方法具有更高的采样效率。

**基于模型的策略优化** (model-based policy optimization，MBPO）算法基于以下两个关键的观察： 
1. 随着环境模型的推演步数变长，模型累积的复合误差会快速增加，使得环境模型得出的结果变得很不可靠； 
2. 必须要权衡推演步数增加后模型增加的误差带来的负面作用与步数增加后使得训练的策略更优的正面作用，二者的权衡决定了推演的步数。

MBPO 算法在这两个观察的基础之上，提出只使用模型来从之前访问过的真实状态开始进行较短步数的推演，而非从初始状态开始进行完整的推演。这就是 MBPO 中的分支推演（branched rollout）的概念，即在原来真实环境中采样的轨迹上面推演出新的“短分支”。这样做可以使模型的累积误差不至于过大，从而保证最后的采样效率和策略表现。

Dyna-Q 采用的无模型强化学习部分是 Q-learning，而 MBPO 采用的是 SAC。此外，MBPO 算法中环境模型的构建和 PETS 算法中一致，都使用模型集成的方式，并且其中每一个环境模型的输出都是一个高斯分布。

```python
import gym
from collections import namedtuple
import itertools
from itertools import count
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np
import collections
import random
import matplotlib.pyplot as plt
from typing import Tuple
```

MBPO 算法使用 SAC 算法来训练策略。和 SAC 算法相比，MBPO 多用了一些模型推演得到的数据来训练策略。

```python
class PolicyNet(nn.Module):
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, action_bound:float
        ):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, action_dim)
        self.fc_std = nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x))
        dist = Normal(mu, std)
        normal_sample = dist.rsample()  # rsample()是重参数化采样
        log_prob = dist.log_prob(normal_sample)
        action = torch.tanh(normal_sample)
        # 计算tanh_normal分布的对数概率密度
        log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)
        action = action * self.action_bound
        return action, log_prob

class QValueNet(nn.Module):
    def __init__(self, state_dim:int, hidden_dim:int, action_dim:int):
        super().__init__()
        self.fc1 = nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 1)

    def forward(self, x:torch.Tensor, a:torch.Tensor) -> torch.Tensor:
        cat = torch.cat([x, a], dim=1)
        x = F.relu(self.fc1(cat))
        x = F.relu(self.fc2(x))
        return self.fc_out(x)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

class SAC:
    ''' 处理连续动作的SAC算法 '''
    def __init__(self, 
            state_dim:int, hidden_dim:int, action_dim:int, action_bound:float,
            actor_lr:float, critic_lr:float, alpha_lr:float, 
            target_entropy:float, tau:float, gamma:float
        ):
        # 策略网络
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim, action_bound).to(device)  
        # 第一个Q网络
        self.critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        # 第二个Q网络
        self.critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        # 第一个目标Q网络
        self.target_critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  
        # 第二个目标Q网络
        self.target_critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)  
        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                            lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(),
                                            lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(),
                                            lr=critic_lr)
        # 使用alpha的log值,可以使训练结果比较稳定
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float)
        self.log_alpha.requires_grad = True  # 可以对alpha求梯度
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha],
                                            lr=alpha_lr)
        self.target_entropy = target_entropy  # 目标熵的大小
        self.gamma = gamma
        self.tau = tau

    def take_action(self, state:torch.Tensor) -> list[int]:
        state = torch.tensor(np.array([state]), dtype=torch.float).to(device)
        action = self.actor(state)[0]
        return [action.item()]

    def calc_target(self, 
            rewards:torch.Tensor, next_states:torch.Tensor, dones:torch.Tensor
        ) -> torch.Tensor:
        """计算目标Q值"""
        next_actions, log_prob = self.actor(next_states)
        entropy = -log_prob
        q1_value = self.target_critic_1(next_states, next_actions)
        q2_value = self.target_critic_2(next_states, next_actions)
        next_value = torch.min(q1_value, q2_value) + self.log_alpha.exp() * entropy
        td_target = rewards + self.gamma * next_value * (1 - dones)
        return td_target

    def soft_update(self, net:nn.Module, target_net:nn.Module):
        for param_target, param in zip(target_net.parameters(), net.parameters()):
            param_target.data.copy_(
                param_target.data * (1.0 - self.tau) + param.data * self.tau
            )

    def update(self, transition_dict:dict):
        states = torch.tensor(transition_dict['states'],
                            dtype=torch.float).to(device)
        actions = torch.tensor(transition_dict['actions'],
                            dtype=torch.float).view(-1, 1).to(device)
        rewards = torch.tensor(transition_dict['rewards'],
                            dtype=torch.float).view(-1, 1).to(device)
        next_states = torch.tensor(transition_dict['next_states'],
                            dtype=torch.float).to(device)
        dones = torch.tensor(transition_dict['dones'],
                            dtype=torch.float).view(-1, 1).to(device)
        # 和之前章节一样,对倒立摆环境的奖励进行重塑以便训练
        rewards = (rewards + 8.0) / 8.0

        # 更新两个Q网络
        td_target = self.calc_target(rewards, next_states, dones)
        critic_1_loss = torch.mean(
                            F.mse_loss(self.critic_1(states, actions), td_target.detach())
                        )
        critic_2_loss = torch.mean(
                            F.mse_loss(self.critic_2(states, actions), td_target.detach())
                        )
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        # 更新策略网络
        new_actions, log_prob = self.actor(states)
        entropy = -log_prob
        q1_value = self.critic_1(states, new_actions)
        q2_value = self.critic_2(states, new_actions)
        actor_loss = torch.mean(
                        -self.log_alpha.exp() * entropy - torch.min(q1_value, q2_value)
                    )
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 更新alpha值
        alpha_loss = torch.mean(
                        (entropy - self.target_entropy).detach() * self.log_alpha.exp()
                    )
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)
```

接下来定义环境模型，注意这里的环境模型和 PETS 算法中的环境模型是一样的，由多个高斯分布策略的集成来构建。

```python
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

定义集成模型，其中就会用到刚刚定义的全连接层。

```python
class EnsembleModel(nn.Module):
    ''' 环境模型集成 '''
    def __init__(self,
            state_dim:int, action_dim:int, model_alpha:float, 
            ensemble_size:int=5, learning_rate:float=1e-3
        ):
        super().__init__()
        # 输出包括均值和方差,因此是状态与奖励维度之和的两倍
        self._output_dim = (state_dim + 1) * 2
        self._model_alpha = model_alpha  # 模型损失函数中加权时的权重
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
        loss += self._model_alpha * torch.sum(self._max_logvar) - \
                self._model_alpha * torch.sum(self._min_logvar)
        loss.backward()
        self.optimizer.step()

class EnsembleDynamicsModel:
    ''' 环境模型集成,加入精细化的训练 '''
    def __init__(self, 
            state_dim:int, action_dim:int, model_alpha:float=0.01, num_network:int=5
        ):
        self._num_network = num_network
        self._state_dim, self._action_dim = state_dim, action_dim
        self.model = EnsembleModel(state_dim, action_dim, model_alpha,
                                   ensemble_size=num_network)
        self._epoch_since_last_update = 0

    def train(self,
            inputs:np.ndarray, labels:np.ndarray,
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
        inputs = np.tile(inputs, (self._num_network, 1, 1))
        inputs = torch.tensor(inputs, dtype=torch.float).to(device)
        mean, var = self.model(inputs, return_log_var=False)
        return mean.detach().cpu().numpy(), var.detach().cpu().numpy()

class FakeEnv:
    def __init__(self, model:EnsembleDynamicsModel):
        self.model = model

    def step(self, obs, act) -> Tuple[np.ndarray, np.ndarray]:
        inputs = np.concatenate((obs, act), axis=-1)
        ensemble_model_means, ensemble_model_vars = self.model.predict(inputs)
        ensemble_model_means[:, :, 1:] += obs
        ensemble_model_stds = np.sqrt(ensemble_model_vars)
        ensemble_samples = ensemble_model_means + np.random.normal(
            size=ensemble_model_means.shape) * ensemble_model_stds

        num_models, batch_size, _ = ensemble_model_means.shape
        models_to_use = np.random.choice(
            [i for i in range(self.model._num_network)], size=batch_size)
        batch_inds = np.arange(0, batch_size)
        samples = ensemble_samples[models_to_use, batch_inds]
        rewards, next_obs = samples[:, :1][0][0], samples[:, 1:][0]
        return rewards, next_obs
```

最后，我们来实现 MBPO 算法的具体流程。

```python
class ReplayBuffer:
    def __init__(self, capacity:int):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def size(self) -> int:
        return len(self.buffer)

    def sample(self, batch_size:int):
        if batch_size > len(self.buffer):
            return self.return_all_samples()
        else:
            transitions = random.sample(self.buffer, batch_size)
            state, action, reward, next_state, done = zip(*transitions)
            return np.array(state), action, reward, np.array(next_state), done

    def return_all_samples(self):
        all_transitions = list(self.buffer)
        state, action, reward, next_state, done = zip(*all_transitions)
        return np.array(state), action, reward, np.array(next_state), done

class MBPO:
    def __init__(self, 
            env:gym.Env, agent:SAC, fake_env:FakeEnv, 
            env_pool:ReplayBuffer, model_pool:ReplayBuffer,
            rollout_length:int, rollout_batch_size:int, real_ratio:float, num_episode:float
        ):
        self.env = env
        self.agent = agent
        self.fake_env = fake_env
        self.env_pool = env_pool
        self.model_pool = model_pool
        self.rollout_length = rollout_length
        self.rollout_batch_size = rollout_batch_size
        self.real_ratio = real_ratio
        self.num_episode = num_episode

    def rollout_model(self):
        observations, _, _, _, _ = self.env_pool.sample(self.rollout_batch_size)
        for obs in observations:
            for i in range(self.rollout_length):
                action = self.agent.take_action(obs)
                reward, next_obs = self.fake_env.step(obs, action)
                self.model_pool.add(obs, action, reward, next_obs, False)
                obs = next_obs

    def update_agent(self, policy_train_batch_size:int=64):
        env_batch_size = int(policy_train_batch_size * self.real_ratio)
        model_batch_size = policy_train_batch_size - env_batch_size
        for epoch in range(10):
            env_obs, env_action, env_reward, env_next_obs, env_done = self.env_pool.sample(env_batch_size)
            if self.model_pool.size() > 0:
                model_obs, model_action, model_reward, model_next_obs, model_done = self.model_pool.sample(model_batch_size)
                obs = np.concatenate((env_obs, model_obs), axis=0)
                action = np.concatenate((env_action, model_action), axis=0)
                next_obs = np.concatenate((env_next_obs, model_next_obs), axis=0)
                reward = np.concatenate((env_reward, model_reward), axis=0)
                done = np.concatenate((env_done, model_done), axis=0)
            else:
                obs, action, next_obs, reward, done = env_obs, env_action, env_next_obs, env_reward, env_done
            transition_dict = {
                'states': obs,
                'actions': action,
                'next_states': next_obs,
                'rewards': reward,
                'dones': done
            }
            self.agent.update(transition_dict)

    def train_model(self):
        obs, action, reward, next_obs, done = self.env_pool.return_all_samples()
        inputs = np.concatenate((obs, action), axis=-1)
        reward = np.array(reward)
        labels = np.concatenate(
            (np.reshape(reward, (reward.shape[0], -1)), next_obs - obs),
            axis=-1)
        self.fake_env.model.train(inputs, labels)

    def explore(self) -> float:
        obs, done, episode_return = self.env.reset(), False, 0.
        while not done:
            action = self.agent.take_action(obs)
            next_obs, reward, done, _ = self.env.step(action)
            self.env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
        return episode_return

    def train(self) -> list:
        return_list = []
        explore_return = self.explore()  # 随机探索采取数据
        print('episode: 1, return: %d' % explore_return)
        return_list.append(explore_return)

        for i_episode in range(self.num_episode - 1):
            obs, done, episode_return = self.env.reset(), False, 0
            step = 0
            while not done:
                if step % 50 == 0:
                    self.train_model()
                    self.rollout_model()
                action = self.agent.take_action(obs)
                next_obs, reward, done, _ = self.env.step(action)
                self.env_pool.add(obs, action, reward, next_obs, done)
                obs = next_obs
                episode_return += reward

                self.update_agent()
                step += 1
            return_list.append(episode_return)
            print('episode: %d, return: %d' % (i_episode + 2, episode_return))
        return return_list
```

```python
real_ratio = 0.5
env_name = 'Pendulum-v1'
env = gym.make(env_name)
num_episodes = 20
actor_lr = 5e-4
critic_lr = 5e-3
alpha_lr = 1e-3
hidden_dim = 128
gamma = 0.98
tau = 0.005  # 软更新参数
buffer_size = 10000
target_entropy = -1
model_alpha = 0.01  # 模型损失函数中的加权权重
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作最大值

rollout_batch_size = 1000
rollout_length = 1  # 推演长度k,推荐更多尝试
model_pool_size = rollout_batch_size * rollout_length

agent = SAC(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
            critic_lr, alpha_lr, target_entropy, tau, gamma)
model = EnsembleDynamicsModel(state_dim, action_dim, model_alpha)
fake_env = FakeEnv(model)
env_pool = ReplayBuffer(buffer_size)
model_pool = ReplayBuffer(model_pool_size)
mbpo = MBPO(env, agent, fake_env, env_pool, model_pool, rollout_length,
            rollout_batch_size, real_ratio, num_episodes)

return_list = mbpo.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('MBPO on {}'.format(env_name))
plt.show()
```

<!-- course-full-migration:hrl:lesson17:end -->

<!-- course-full-migration:hrl-code:lesson17:start -->

## 动手学强化学习 · 第17章 基于模型的策略优化 · 代码

```python
import gym
from collections import namedtuple
import itertools
from itertools import count
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.normal import Normal
import numpy as np
import collections
import random
import matplotlib.pyplot as plt
```

```python
class PolicyNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound):
        super(PolicyNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim, hidden_dim)
        self.fc_mu = torch.nn.Linear(hidden_dim, action_dim)
        self.fc_std = torch.nn.Linear(hidden_dim, action_dim)
        self.action_bound = action_bound

    def forward(self, x):
        x = F.relu(self.fc1(x))
        mu = self.fc_mu(x)
        std = F.softplus(self.fc_std(x))
        dist = Normal(mu, std)
        normal_sample = dist.rsample()  # rsample()是重参数化采样函数
        log_prob = dist.log_prob(normal_sample)
        action = torch.tanh(normal_sample)  # 计算tanh_normal分布的对数概率密度
        log_prob = log_prob - torch.log(1 - torch.tanh(action).pow(2) + 1e-7)
        action = action * self.action_bound
        return action, log_prob

class QValueNet(torch.nn.Module):
    def __init__(self, state_dim, hidden_dim, action_dim):
        super(QValueNet, self).__init__()
        self.fc1 = torch.nn.Linear(state_dim + action_dim, hidden_dim)
        self.fc2 = torch.nn.Linear(hidden_dim, 1)

    def forward(self, x, a):
        cat = torch.cat([x, a], dim=1)  # 拼接状态和动作
        x = F.relu(self.fc1(cat))
        return self.fc2(x)

device = torch.device("cuda") if torch.cuda.is_available() else torch.device(
    "cpu")

class SAC:
    ''' 处理连续动作的SAC算法 '''
    def __init__(self, state_dim, hidden_dim, action_dim, action_bound,
                 actor_lr, critic_lr, alpha_lr, target_entropy, tau, gamma):
        self.actor = PolicyNet(state_dim, hidden_dim, action_dim,
                               action_bound).to(device)  # 策略网络
        # 第一个Q网络
        self.critic_1 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        # 第二个Q网络
        self.critic_2 = QValueNet(state_dim, hidden_dim, action_dim).to(device)
        self.target_critic_1 = QValueNet(state_dim, hidden_dim,
                                         action_dim).to(device)  # 第一个目标Q网络
        self.target_critic_2 = QValueNet(state_dim, hidden_dim,
                                         action_dim).to(device)  # 第二个目标Q网络
        # 令目标Q网络的初始参数和Q网络一样
        self.target_critic_1.load_state_dict(self.critic_1.state_dict())
        self.target_critic_2.load_state_dict(self.critic_2.state_dict())
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(),
                                                lr=actor_lr)
        self.critic_1_optimizer = torch.optim.Adam(self.critic_1.parameters(),
                                                   lr=critic_lr)
        self.critic_2_optimizer = torch.optim.Adam(self.critic_2.parameters(),
                                                   lr=critic_lr)
        # 使用alpha的log值,可以使训练结果比较稳定
        self.log_alpha = torch.tensor(np.log(0.01), dtype=torch.float)
        self.log_alpha.requires_grad = True  # 可以对alpha求梯度
        self.log_alpha_optimizer = torch.optim.Adam([self.log_alpha],
                                                    lr=alpha_lr)
        self.target_entropy = target_entropy  # 目标熵的大小
        self.gamma = gamma
        self.tau = tau

    def take_action(self, state):
        state = torch.tensor([state], dtype=torch.float).to(device)
        action = self.actor(state)[0]
        return [action.item()]

    def calc_target(self, rewards, next_states, dones):  # 计算目标Q值
        next_actions, log_prob = self.actor(next_states)
        entropy = -log_prob
        q1_value = self.target_critic_1(next_states, next_actions)
        q2_value = self.target_critic_2(next_states, next_actions)
        next_value = torch.min(q1_value,
                               q2_value) + self.log_alpha.exp() * entropy
        td_target = rewards + self.gamma * next_value * (1 - dones)
        return td_target

    def soft_update(self, net, target_net):
        for param_target, param in zip(target_net.parameters(),
                                       net.parameters()):
            param_target.data.copy_(param_target.data * (1.0 - self.tau) +
                                    param.data * self.tau)

    def update(self, transition_dict):
        states = torch.tensor(transition_dict['states'],
                              dtype=torch.float).to(device)
        actions = torch.tensor(transition_dict['actions'],
                               dtype=torch.float).view(-1, 1).to(device)
        rewards = torch.tensor(transition_dict['rewards'],
                               dtype=torch.float).view(-1, 1).to(device)
        next_states = torch.tensor(transition_dict['next_states'],
                                   dtype=torch.float).to(device)
        dones = torch.tensor(transition_dict['dones'],
                             dtype=torch.float).view(-1, 1).to(device)
        rewards = (rewards + 8.0) / 8.0  # 对倒立摆环境的奖励进行重塑

        # 更新两个Q网络
        td_target = self.calc_target(rewards, next_states, dones)
        critic_1_loss = torch.mean(
            F.mse_loss(self.critic_1(states, actions), td_target.detach()))
        critic_2_loss = torch.mean(
            F.mse_loss(self.critic_2(states, actions), td_target.detach()))
        self.critic_1_optimizer.zero_grad()
        critic_1_loss.backward()
        self.critic_1_optimizer.step()
        self.critic_2_optimizer.zero_grad()
        critic_2_loss.backward()
        self.critic_2_optimizer.step()

        # 更新策略网络
        new_actions, log_prob = self.actor(states)
        entropy = -log_prob
        q1_value = self.critic_1(states, new_actions)
        q2_value = self.critic_2(states, new_actions)
        actor_loss = torch.mean(-self.log_alpha.exp() * entropy -
                                torch.min(q1_value, q2_value))
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # 更新alpha值
        alpha_loss = torch.mean(
            (entropy - target_entropy).detach() * self.log_alpha.exp())
        self.log_alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.log_alpha_optimizer.step()

        self.soft_update(self.critic_1, self.target_critic_1)
        self.soft_update(self.critic_2, self.target_critic_2)
```

```python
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
                 model_alpha,
                 ensemble_size=5,
                 learning_rate=1e-3):
        super(EnsembleModel, self).__init__()
        # 输出包括均值和方差,因此是状态与奖励维度之和的两倍
        self._output_dim = (state_dim + 1) * 2
        self._model_alpha = model_alpha  # 模型损失函数中加权时的权重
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
        loss += self._model_alpha * torch.sum(
            self._max_logvar) - self._model_alpha * torch.sum(self._min_logvar)
        loss.backward()
        self.optimizer.step()

class EnsembleDynamicsModel:
    ''' 环境模型集成,加入精细化的训练 '''
    def __init__(self, state_dim, action_dim, model_alpha=0.01, num_network=5):
        self._num_network = num_network
        self._state_dim, self._action_dim = state_dim, action_dim
        self.model = EnsembleModel(state_dim,
                                   action_dim,
                                   model_alpha,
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
        inputs = np.tile(inputs, (self._num_network, 1, 1))
        inputs = torch.tensor(inputs, dtype=torch.float).to(device)
        mean, var = self.model(inputs, return_log_var=False)
        return mean.detach().cpu().numpy(), var.detach().cpu().numpy()

class FakeEnv:
    def __init__(self, model):
        self.model = model

    def step(self, obs, act):
        inputs = np.concatenate((obs, act), axis=-1)
        ensemble_model_means, ensemble_model_vars = self.model.predict(inputs)
        ensemble_model_means[:, :, 1:] += obs
        ensemble_model_stds = np.sqrt(ensemble_model_vars)
        ensemble_samples = ensemble_model_means + np.random.normal(
            size=ensemble_model_means.shape) * ensemble_model_stds

        num_models, batch_size, _ = ensemble_model_means.shape
        models_to_use = np.random.choice(
            [i for i in range(self.model._num_network)], size=batch_size)
        batch_inds = np.arange(0, batch_size)
        samples = ensemble_samples[models_to_use, batch_inds]
        rewards, next_obs = samples[:, :1][0][0], samples[:, 1:][0]
        return rewards, next_obs
```

```python
class MBPO:
    def __init__(self, env, agent, fake_env, env_pool, model_pool,
                 rollout_length, rollout_batch_size, real_ratio, num_episode):

        self.env = env
        self.agent = agent
        self.fake_env = fake_env
        self.env_pool = env_pool
        self.model_pool = model_pool
        self.rollout_length = rollout_length
        self.rollout_batch_size = rollout_batch_size
        self.real_ratio = real_ratio
        self.num_episode = num_episode

    def rollout_model(self):
        observations, _, _, _, _ = self.env_pool.sample(
            self.rollout_batch_size)
        for obs in observations:
            for i in range(self.rollout_length):
                action = self.agent.take_action(obs)
                reward, next_obs = self.fake_env.step(obs, action)
                self.model_pool.add(obs, action, reward, next_obs, False)
                obs = next_obs

    def update_agent(self, policy_train_batch_size=64):
        env_batch_size = int(policy_train_batch_size * self.real_ratio)
        model_batch_size = policy_train_batch_size - env_batch_size
        for epoch in range(10):
            env_obs, env_action, env_reward, env_next_obs, env_done = self.env_pool.sample(
                env_batch_size)
            if self.model_pool.size() > 0:
                model_obs, model_action, model_reward, model_next_obs, model_done = self.model_pool.sample(
                    model_batch_size)
                obs = np.concatenate((env_obs, model_obs), axis=0)
                action = np.concatenate((env_action, model_action), axis=0)
                next_obs = np.concatenate((env_next_obs, model_next_obs),
                                          axis=0)
                reward = np.concatenate((env_reward, model_reward), axis=0)
                done = np.concatenate((env_done, model_done), axis=0)
            else:
                obs, action, next_obs, reward, done = env_obs, env_action, env_next_obs, env_reward, env_done
            transition_dict = {
                'states': obs,
                'actions': action,
                'next_states': next_obs,
                'rewards': reward,
                'dones': done
            }
            self.agent.update(transition_dict)

    def train_model(self):
        obs, action, reward, next_obs, done = self.env_pool.return_all_samples(
        )
        inputs = np.concatenate((obs, action), axis=-1)
        reward = np.array(reward)
        labels = np.concatenate(
            (np.reshape(reward, (reward.shape[0], -1)), next_obs - obs),
            axis=-1)
        self.fake_env.model.train(inputs, labels)

    def explore(self):
        obs, done, episode_return = self.env.reset(), False, 0
        while not done:
            action = self.agent.take_action(obs)
            next_obs, reward, done, _ = self.env.step(action)
            self.env_pool.add(obs, action, reward, next_obs, done)
            obs = next_obs
            episode_return += reward
        return episode_return

    def train(self):
        return_list = []
        explore_return = self.explore()  # 随机探索采取数据
        print('episode: 1, return: %d' % explore_return)
        return_list.append(explore_return)

        for i_episode in range(self.num_episode - 1):
            obs, done, episode_return = self.env.reset(), False, 0
            step = 0
            while not done:
                if step % 50 == 0:
                    self.train_model()
                    self.rollout_model()
                action = self.agent.take_action(obs)
                next_obs, reward, done, _ = self.env.step(action)
                self.env_pool.add(obs, action, reward, next_obs, done)
                obs = next_obs
                episode_return += reward

                self.update_agent()
                step += 1
            return_list.append(episode_return)
            print('episode: %d, return: %d' % (i_episode + 2, episode_return))
        return return_list

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = collections.deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def size(self):
        return len(self.buffer)

    def sample(self, batch_size):
        if batch_size > len(self.buffer):
            return self.return_all_samples()
        else:
            transitions = random.sample(self.buffer, batch_size)
            state, action, reward, next_state, done = zip(*transitions)
            return np.array(state), action, reward, np.array(next_state), done

    def return_all_samples(self):
        all_transitions = list(self.buffer)
        state, action, reward, next_state, done = zip(*all_transitions)
        return np.array(state), action, reward, np.array(next_state), done
```

```python
real_ratio = 0.5
env_name = 'Pendulum-v0'
env = gym.make(env_name)
num_episodes = 20
actor_lr = 5e-4
critic_lr = 5e-3
alpha_lr = 1e-3
hidden_dim = 128
gamma = 0.98
tau = 0.005  # 软更新参数
buffer_size = 10000
target_entropy = -1
model_alpha = 0.01  # 模型损失函数中的加权权重
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.shape[0]
action_bound = env.action_space.high[0]  # 动作最大值

rollout_batch_size = 1000
rollout_length = 1  # 推演长度k,推荐更多尝试
model_pool_size = rollout_batch_size * rollout_length

agent = SAC(state_dim, hidden_dim, action_dim, action_bound, actor_lr,
            critic_lr, alpha_lr, target_entropy, tau, gamma)
model = EnsembleDynamicsModel(state_dim, action_dim, model_alpha)
fake_env = FakeEnv(model)
env_pool = ReplayBuffer(buffer_size)
model_pool = ReplayBuffer(model_pool_size)
mbpo = MBPO(env, agent, fake_env, env_pool, model_pool, rollout_length,
            rollout_batch_size, real_ratio, num_episodes)

return_list = mbpo.train()

episodes_list = list(range(len(return_list)))
plt.plot(episodes_list, return_list)
plt.xlabel('Episodes')
plt.ylabel('Returns')
plt.title('MBPO on {}'.format(env_name))
plt.show()

# episode: 1, return: -1083
# episode: 2, return: -1324
# episode: 3, return: -979
# episode: 4, return: -130
# episode: 5, return: -246
# episode: 6, return: -2
# episode: 7, return: -239
# episode: 8, return: -2
# episode: 9, return: -122
# episode: 10, return: -236
# episode: 11, return: -238
# episode: 12, return: -2
# episode: 13, return: -127
# episode: 14, return: -128
# episode: 15, return: -125
# episode: 16, return: -124
# episode: 17, return: -125
# episode: 18, return: -247
# episode: 19, return: -127
# episode: 20, return: -129
```

<!-- course-full-migration:hrl-code:lesson17:end -->

<!-- course-full-migration:rl-book:ch8 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 8 Planning and Learning with Tabular Methods

Tabular Methods
In this chapter we develop a unified view of reinforcement learning methods that require
a model of the environment, such as dynamic programming and heuristic search, and
methods that can be used without a model, such as Monte Carlo and temporal-difference
methods. These are respectively called model-based and model-free reinforcement learning
methods. Model-based methods rely on planning as their primary component, while
model-free methods primarily rely on learning. Although there are real differences between
these two kinds of methods, there are also great similarities. In particular, the heart of
both kinds of methods is the computation of value functions. Moreover, all the methods
are based on looking ahead to future events, computing a backed-up value, and then
using it as an update target for an approximate value function. Earlier in this book we
presented Monte Carlo and temporal-difference methods as distinct alternatives, then
showed how they can be unified by n-step methods. Our goal in this chapter is a similar
integration of model-based and model-free methods. Having established these as distinct
in earlier chapters, we now explore the extent to which they can be intermixed.
#### 8.1 Models and Planning

By a model of the environment we mean anything that an agent can use to predict how the
environment will respond to its actions. Given a state and an action, a model produces a
prediction of the resultant next state and next reward. If the model is stochastic, then
there are several possible next states and next rewards, each with some probability of
occurring. Some models produce a description of all possibilities and their probabilities;
these we call distribution models. Other models produce just one of the possibilities,
sampled according to the probabilities; these we call sample models. For example, consider
modeling the sum of a dozen dice. A distribution model would produce all possible sums
and their probabilities of occurring, whereas a sample model would produce an individual
sum drawn according to this probability distribution. The kind of model assumed in
dynamic programming—estimates of the MDP’s dynamics, p(s0,r|s, a)—is a distribution
model. The kind of model used in the blackjack example in Chapter 5 is a sample model.
Distribution models are stronger than sample models in that they can always be used
to produce samples. However, in many applications it is much easier to obtain sample
models than distribution models. The dozen dice are a simple example of this. It would
be easy to write a computer program to simulate the dice rolls and return the sum, but
harder and more error-prone to figure out all the possible sums and their probabilities.
Models can be used to mimic or simulate experience. Given a starting state and action,
a sample model produces a possible transition, and a distribution model generates all
possible transitions weighted by their probabilities of occurring. Given a starting state
and a policy, a sample model could produce an entire episode, and a distribution model
could generate all possible episodes and their probabilities. In either case, we say the
model is used to simulate the environment and produce simulated experience.
The word planning is used in several different ways in different fields. We use the
term to refer to any computational process that takes a model as input and produces or
improves a policy for interacting with the modeled environment:
planningmodel policy
In artificial intelligence, there are two distinct approaches to planning according to our
definition. State-space planning, which includes the approach we take in this book,
is viewed primarily as a search through the state space for an optimal policy or an
optimal path to a goal. Actions cause transitions from state to state, and value functions
are computed over states. In what we call plan-space planning, planning is instead a
search through the space of plans. Operators transform one plan into another, and
value functions, if any, are defined over the space of plans. Plan-space planning includes
evolutionary methods and “partial-order planning,” a common kind of planning in artificial
intelligence in which the ordering of steps is not completely determined at all stages of
planning. Plan-space methods are diγcult to apply eγciently to the stochastic sequential
decision problems that are the focus in reinforcement learning, and we do not consider
them further (but see, e.g., Russell and Norvig, 2010).
The unified view we present in this chapter is that all state-space planning methods
share a common structure, a structure that is also present in the learning methods
presented in this book. It takes the rest of the chapter to develop this view, but there are
two basic ideas: (1) all state-space planning methods involve computing value functions
as a key intermediate step toward improving the policy, and (2) they compute value
functions by updates or backup operations applied to simulated experience. This common
structure can be diagrammed as follows:
valuesbackupsmodel simulated experience policyupdatesbackups
Dynamic programming methods clearly fit this structure: they make sweeps through the
space of states, generating for each state the distribution of possible transitions. Each
distribution is then used to compute a backed-up value (update target) and update the
state’s estimated value. In this chapter we argue that various other state-space planning
methods also fit this structure, with individual methods differing only in the kinds of
updates they do, the order in which they do them, and in how long the backed-up
information is retained.
Viewing planning methods in this way emphasizes their relationship to the learning
methods that we have described in this book. The heart of both learning and planning
methods is the estimation of value functions by backing-up update operations. The
difference is that whereas planning uses simulated experience generated by a model,
learning methods use real experience generated by the environment. Of course this
difference leads to a number of other differences, for example, in how performance is
assessed and in how flexibly experience can be generated. But the common structure
means that many ideas and algorithms can be transferred between planning and learning.
In particular, in many cases a learning algorithm can be substituted for the key update
step of a planning method. Learning methods require only experience as input, and in
many cases they can be applied to simulated experience just as well as to real experience.
The box below shows a simple example of a planning method based on one-step tabular
Q-learning and on random samples from a sample model. This method, which we call
random-sample one-step tabular Q-planning, converges to the optimal policy for the model
under the same conditions that one-step tabular Q-learning converges to the optimal
policy for the real environment (each state–action pair must be selected an infinite number
of times in Step 1, and ff must decrease appropriately over time).
Random-sample one-step tabular Q-planning
Loop forever:
1. Select a state, S 2S, and an action, A 2A(S), at random
2. Send S, A to a sample model, and obtain
a sample next reward, R, and a sample next state, S0
3. Apply one-step tabular Q-learning to S, A, R, S0:
Q(S, A)  Q(S, A)+ff
×
R + γ maxa Q(S0,a) γQ(S, A) ∗
In addition to the unified view of planning and learning methods, a second theme in
this chapter is the benefits of planning in small, incremental steps. This enables planning
to be interrupted or redirected at any time with little wasted computation, which appears
to be a key requirement for eγciently intermixing planning with acting and with learning
of the model. Planning in very small steps may be the most eγcient approach even on
pure planning problems if the problem is too large to be solved exactly.
#### 8.2 Dyna: Integrated Planning, Acting, and Learning

When planning is done online, while interacting with the environment, a number of
interesting issues arise. New information gained from the interaction may change the
model and thereby interact with planning. It may be desirable to customize the planning
process in some way to the states or decisions currently under consideration, or expected
in the near future. If decision making and model learning are both computation-intensive
processes, then the available computational resources may need to be divided between
them. To begin exploring these issues, in this section we present Dyna-Q, a simple
architecture integrating the major functions needed in an online planning agent. Each
function appears in Dyna-Q in a simple, almost trivial, form. In subsequent sections we
elaborate some of the alternate ways of achieving each function and the trade-offs between
them. For now, we seek merely to illustrate the ideas and stimulate your intuition.
Within a planning agent, there are at least two roles for real experience: it can be
used to improve the model (to make it more accurately match the real environment)
and it can be used to directly improve the value function and policy using the kinds of
planning
value/policy
experiencemodel
model
learning
acting
direct
RL
reinforcement learning methods we have discussed
in previous chapters. The former we call model-
learning, and the latter we call direct reinforcement
learning (direct RL). The possible relationships
between experience, model, values, and policy are
summarized in the diagram to the right. Each ar-
row shows a relationship of influence and presumed
improvement. Note how experience can improve
value functions and policies either directly or in-
directly via the model. It is the latter, which is
sometimes called indirect reinforcement learning,
that is involved in planning.
Both direct and indirect methods have advantages and disadvantages. Indirect methods
often make fuller use of a limited amount of experience and thus achieve a better policy
with fewer environmental interactions. On the other hand, direct methods are much
simpler and are not affected by biases in the design of the model. Some have argued
that indirect methods are always superior to direct ones, while others have argued that
direct methods are responsible for most human and animal learning. Related debates
in psychology and artificial intelligence concern the relative importance of cognition as
opposed to trial-and-error learning, and of deliberative planning as opposed to reactive
decision making (see Chapter 14 for discussion of some of these issues from the perspective
of psychology). Our view is that the contrast between the alternatives in all these debates
has been exaggerated, that more insight can be gained by recognizing the similarities
between these two sides than by opposing them. For example, in this book we have
emphasized the deep similarities between dynamic programming and temporal-difference
methods, even though one was designed for planning and the other for model-free learning.
Dyna-Q includes all of the processes shown in the diagram above—planning, acting,
model-learning, and direct RL—all occurring continually. The planning method is the
random-sample one-step tabular Q-planning method on page 161. The direct RL method
is one-step tabular Q-learning. The model-learning method is also table-based and assumes
the environment is deterministic. After each transition St,At !Rt+1,St+1,themodel
records in its table entry for St,At the prediction that Rt+1,St+1 will deterministically
follow. Thus, if the model is queried with a state–action pair that has been experienced
before, it simply returns the last-observed next state and next reward as its prediction.
During planning, the Q-planning algorithm randomly samples only from state–action
pairs that have previously been experienced (in Step 1), so the model is never queried
with a pair about which it has no information.
The overall architecture of Dyna agents, of which the Dyna-Q algorithm is one example,
is shown in Figure 8.1. The central column represents the basic interaction between
agent and environment, giving rise to a trajectory of real experience. The arrow on the
left of the figure represents direct reinforcement learning operating on real experience to
improve the value function and the policy. On the right are model-based processes. The
model is learned from real experience and gives rise to simulated experience. We use the
term search control to refer to the process that selects the starting states and actions
for the simulated experiences generated by the model. Finally, planning is achieved by
applying reinforcement learning methods to the simulated experiences just as if they had
really happened. Typically, as in Dyna-Q, the same reinforcement learning method is
used both for learning from real experience and for planning from simulated experience.
The reinforcement learning method is thus the “final common path” for both learning
and planning. Learning and planning are deeply integrated in the sense that they share
almost all the same machinery, differing only in the source of their experience.
real
direct RL
update
Model
planning update
search
control
Policy/value functions
experience
model
learning
Environment
simulated
experience
Figure 8.1: The general Dyna Architecture. Real experience, passing back and forth between
the environment and the policy, affects policy and value functions in much the same way as does
simulated experience generated by the model of the environment.
Conceptually, planning, acting, model-learning, and direct RL occur simultaneously
and in parallel in Dyna agents. For concreteness and implementation on a serial computer,
however, we fully specify the order in which they occur within a time step. In Dyna-Q,
the acting, model-learning, and direct RL processes require little computation, and we
assume they consume just a fraction of the time. The remaining time in each step can be
devoted to the planning process, which is inherently computation-intensive. Let us assume
that there is time in each step, after acting, model-learning, and direct RL, to complete
n iterations (Steps 1–3) of the Q-planning algorithm. In the pseudocode algorithm for
Dyna-Q in the box below, Model(s, a) denotes the contents of the model (predicted
next state and reward) for state–action pair (s, a). Direct reinforcement learning, model-
learning, and planning are implemented by steps (d), (e), and (f), respectively. If (e) and
(f) were omitted, the remaining algorithm would be one-step tabular Q-learning.
Tabular Dyna-Q
Initialize Q(s, a) and Model(s, a) for all s 2S and a 2A(s)
Loop forever:
(a) S  current (nonterminal) state
(b) A  "-greedy(S, Q)
(c) Take action A; observe resultant reward, R, and state, S0
(d) Q(S, A)  Q(S, A)+ff
×
R + γ maxa Q(S0,a) γQ(S, A) ∗
(e) Model(S, A)  R, S0 (assuming deterministic environment)
(f) Loop repeat n times:
S  random previously observed state
A  random action previously taken in S
R, S0  Model(S, A)
Q(S, A)  Q(S, A)+ff
×
R + γ maxa Q(S0,a) γQ(S, A) ∗
Example 8.1: Dyna Maze Consider the simple maze shown inset in Figure 8.2. In
each of the 47 states there are four actions, up, down, right, and left, which take the
agent deterministically to the corresponding neighboring states, except when movement
is blocked by an obstacle or the edge of the maze, in which case the agent remains where
it is. Reward is zero on all transitions, except those into the goal state, on which it is +1.
After reaching the goal state (G), the agent returns to the start state (S) to begin a new
episode. This is a discounted, episodic task with γ =0.95.
The main part of Figure 8.2 shows average learning curves from an experiment in
which Dyna-Q agents were applied to the maze task. The initial action values were zero,
the step-size parameter was ff =0.1, and the exploration parameter was " =0.1. When
selecting greedily among actions, ties were broken randomly. The agents varied in the
number of planning steps, n, they performed per real step. For each n,thecurvesshow
the number of steps taken by the agent to reach the goal in each episode, averaged over 30
repetitions of the experiment. In each repetition, the initial seed for the random number
generator was held constant across algorithms. Because of this, the first episode was
exactly the same (about 1700 steps) for all values of n, and its data are not shown in
the figure. After the first episode, performance improved for all values of n,butmuch
more rapidly for larger values. Recall that the n = 0 agent is a nonplanning agent, using
only direct reinforcement learning (one-step tabular Q-learning). This was by far the
slowest agent on this problem, despite the fact that the parameter values (ff and ")were
optimized for it. The nonplanning agent took about 25 episodes to reach ("-)optimal
performance, whereas the n = 5 agent took about five episodes, and the n = 50 agent
took only three episodes.
2
800
600
400
200
14
2010 30 40 50
  0planningsteps
(direct RL only)
Episodes
Steps
per
episode 5 planning steps
  50planningsteps
S
G
actions
Figure 8.2: A simple maze (inset) and the average learning curves for Dyna-Q agents varying
in their number of planning steps (n) per real step. The task is to travel from S to G as quickly
as possible.
Figure 8.3 shows why the planning agents found the solution so much faster than
the nonplanning agent. Shown are the policies found by the n = 0 and n = 50 agents
halfway through the second episode. Without planning (n = 0), each episode adds only
one additional step to the policy, and so only one step (the last) has been learned so far.
With planning, again only one step is learned during the first episode, but here during
the second episode an extensive policy has been developed that by the end of the episode
will reach almost back to the start state. This policy is built by the planning process
while the agent is still wandering near the start state. By the end of the third episode a
complete optimal policy will have been found and perfect performance attained.
S
G
S
G
WITHOUT PLANNING (=0) WITH PLANNING (=50)n n
Figure 8.3: Policies found by planning and nonplanning Dyna-Q agents halfway through the
second episode. The arrows indicate the greedy action in each state; if no arrow is shown for a
state, then all of its action values were equal. The black square indicates the location of the
agent.
In Dyna-Q, learning and planning are accomplished by exactly the same algorithm,
operating on real experience for learning and on simulated experience for planning.
Because planning proceeds incrementally, it is trivial to intermix planning and acting.
Both proceed as fast as they can. The agent is always reactive and always deliberative,
responding instantly to the latest sensory information and yet always planning in the
background. Also ongoing in the background is the model-learning process. As new
information is gained, the model is updated to better match reality. As the model changes,
the ongoing planning process will gradually compute a different way of behaving to match
the new model.
Exercise 8.1 The nonplanning method looks particularly poor in Figure 8.3 because it is
a one-step method; a method using multi-step bootstrapping would do better. Do you
think one of the multi-step bootstrapping methods from Chapter 7 could do as well as
the Dyna method? Explain why or why not. ∗
#### 8.3 When the Model Is Wrong

In the maze example presented in the previous section, the changes in the model were
relatively modest. The model started out empty, and was then filled only with exactly
correct information. In general, we cannot expect to be so fortunate. Models may be
incorrect because the environment is stochastic and only a limited number of samples
have been observed, or because the model was learned using function approximation that
has generalized imperfectly, or simply because the environment has changed and its new
behavior has not yet been observed. When the model is incorrect, the planning process is
likely to compute a suboptimal policy.
In some cases, the suboptimal policy computed by planning quickly leads to the
discovery and correction of the modeling error. This tends to happen when the model
is optimistic in the sense of predicting greater reward or better state transitions than
are actually possible. The planned policy attempts to exploit these opportunities and in
doing so discovers that they do not exist.
Example 8.2: Blocking Maze A maze example illustrating this relatively minor
kind of modeling error and recovery from it is shown in Figure 8.4. Initially, there is a
short path from start to goal, to the right of the barrier, as shown in the upper left of the
figure. After 1000 time steps, the short path is “blocked,” and a longer path is opened up
along the left-hand side of the barrier, as shown in upper right of the figure. The graph
shows average cumulative reward for a Dyna-Q agent and an enhanced Dyna-Q+ agent
to be described shortly. The first part of the graph shows that both Dyna agents found
the short path within 1000 steps. When the environment changed, the graphs become
flat, indicating a period during which the agents obtained no reward because they were
wandering around behind the barrier. After a while, however, they were able to find the
new opening and the new optimal behavior.
Greater diγculties arise when the environment changes to become better than it was
before, and yet the formerly correct policy does not reveal the improvement. In these
cases the modeling error may not be detected for a long time, if ever.
Cumulative
reward
0 1000 2000 3000
Time steps
150
0
Dyna-Q+
S
G G
S
Dyna-Q
Figure 8.4: Average performance of Dyna agents on a blocking task. The left environment
was used for the first 1000 steps, the right environment for the rest. Dyna-Q+ is Dyna-Q with
an exploration bonus that encourages exploration.
Cumulative
reward
S
G G
S
0 3000 6000
Time steps
400
0
Dyna-Q+
Dyna-Q
Figure 8.5: Average performance of Dyna agents on
a shortcut task. The left environment was used for the
first 3000 steps, the right environment for the rest.
Example 8.3: Shortcut Maze
The problem caused by this kind of
environmental change is illustrated
by the maze example shown in Fig-
ure 8.5. Initially, the optimal path is
to go around the left side of the bar-
rier (upper left). After 3000 steps,
however, a shorter path is opened up
along the right side, without disturb-
ing the longer path (upper right).
The graph shows that the regular
Dyna-Q agent never switched to the
shortcut. In fact, it never realized
that it existed. Its model said that
there was no shortcut, so the more it
planned, the less likely it was to step
to the right and discover it. Even
with an "-greedy policy, it is very
unlikely that an agent will take so
many exploratory actions as to dis-
cover the shortcut.
The general problem here is another version of the conflict between exploration and
exploitation. In a planning context, exploration means trying actions that improve the
model, whereas exploitation means behaving in the optimal way given the current model.
We want the agent to explore to find changes in the environment, but not so much that
performance is greatly degraded. As in the earlier exploration/exploitation conflict, there
probably is no solution that is both perfect and practical, but simple heuristics are often
effective.
The Dyna-Q+ agent that did solve the shortcut maze uses one such heuristic. This
agent keeps track for each state–action pair of how many time steps have elapsed since
the pair was last tried in a real interaction with the environment. The more time that
has elapsed, the greater (we might presume) the chance that the dynamics of this pair
has changed and that the model of it is incorrect. To encourage behavior that tests
long-untried actions, a special “bonus reward” is given on simulated experiences involving
these actions. In particular, if the modeled reward for a transition is r, and the transition
has not been tried in τ time steps, then planning updates are done as if that transition
produced a reward of r + [pτ , for some small [. This encourages the agent to keep
testing all accessible state transitions and even to find long sequences of actions in order
to carry out such tests.1 Of course all this testing has its cost, but in many cases, as in the
shortcut maze, this kind of computational curiosity is well worth the extra exploration.
Exercise 8.2 Why did the Dyna agent with exploration bonus, Dyna-Q+, perform
better in the first phase as well as in the second phase of the blocking and shortcut
experiments? ∗
Exercise 8.3 Careful inspection of Figure 8.5 reveals that the difference between Dyna-Q+
and Dyna-Q narrowed slightly over the first part of the experiment. What is the reason
for this? ∗
Exercise 8.4 (programming) The exploration bonus described above actually changes
the estimated values of states and actions. Is this necessary? Suppose the bonus [pτ
was used not in updates, but solely in action selection. That is, suppose the action
selected was always that for which Q(St,a)+[
p
τ (St,a) was maximal. Carry out a
gridworld experiment that tests and illustrates the strengths and weaknesses of this
alternate approach. ∗
Exercise 8.5 How might the tabular Dyna-Q algorithm shown on page 164 be modified
to handle stochastic environments? How might this modification perform poorly on
changing environments such as considered in this section? How could the algorithm be
modified to handle stochastic environments and changing environments? ∗
#### 8.4 Prioritized Sweeping

In the Dyna agents presented in the preceding sections, simulated transitions are started in
state–action pairs selected uniformly at random from all previously experienced pairs. But
a uniform selection is usually not the best; planning can be much more eγcient if simulated
transitions and updates are focused on particular state–action pairs. For example, consider
1The Dyna-Q+ agent was changed in two other ways as well. First, actions that had never been
tried before from a state were allowed to be considered in the planning step (f) of the Tabular Dyna-Q
algorithm in the box above. Second, the initial model for such actions was that they would lead back to
the same state with a reward of zero.
what happens during the second episode of the first maze task (Figure 8.3). At the
beginning of the second episode, only the state–action pair leading directly into the goal
has a positive value; the values of all other pairs are still zero. This means that it is
pointless to perform updates along almost all transitions, because they take the agent
from one zero-valued state to another, and thus the updates would have no effect. Only
an update along a transition into the state just prior to the goal, or from it, will change
any values. If simulated transitions are generated uniformly, then many wasteful updates
will be made before stumbling onto one of these useful ones. As planning progresses, the
region of useful updates grows, but planning is still far less eγcient than it would be if
focused where it would do the most good. In the much larger problems that are our real
objective, the number of states is so large that an unfocused search would be extremely
ineγcient.
This example suggests that search might be usefully focused by working backward from
goal states. Of course, we do not really want to use any methods specific to the idea of
“goal state.” We want methods that work for general reward functions. Goal states are
just a special case, convenient for stimulating intuition. In general, we want to work back
not just from goal states but from any state whose value has changed. Suppose that the
values are initially correct given the model, as they were in the maze example prior to
discovering the goal. Suppose now that the agent discovers a change in the environment
and changes its estimated value of one state, either up or down. Typically, this will imply
that the values of many other states should also be changed, but the only useful one-step
updates are those of actions that lead directly into the one state whose value has been
changed. If the values of these actions are updated, then the values of the predecessor
states may change in turn. If so, then actions leading into them need to be updated, and
then their predecessor states may have changed. In this way one can work backward
from arbitrary states that have changed in value, either performing useful updates or
terminating the propagation. This general idea might be termed backward focusing of
planning computations.
As the frontier of useful updates propagates backward, it often grows rapidly, producing
many state–action pairs that could usefully be updated. But not all of these will be
equally useful. The values of some states may have changed a lot, whereas others may
have changed little. The predecessor pairs of those that have changed a lot are more
likely to also change a lot. In a stochastic environment, variations in estimated transition
probabilities also contribute to variations in the sizes of changes and in the urgency with
which pairs need to be updated. It is natural to prioritize the updates according to a
measure of their urgency, and perform them in order of priority. This is the idea behind
prioritized sweeping. A queue is maintained of every state–action pair whose estimated
value would change nontrivially if updated , prioritized by the size of the change. When
the top pair in the queue is updated, the effect on each of its predecessor pairs is computed.
If the effect is greater than some small threshold, then the pair is inserted in the queue
with the new priority (if there is a previous entry of the pair in the queue, then insertion
results in only the higher priority entry remaining in the queue). In this way the effects
of changes are eγciently propagated backward until quiescence. The full algorithm for
the case of deterministic environments is given in the box on the next page.
Prioritized sweeping for a deterministic environment
Initialize Q(s, a), Model(s, a), for all s, a, and PQueue to empty
Loop forever:
(a) S  current (nonterminal) state
(b) A  policy(S, Q)
(c) Take action A; observe resultant reward, R, and state, S0
(d) Model(S, A)  R, S0
(e) P  |R + γ maxa Q(S0,a) γQ(S, A)|.
(f) if P>θ,theninsertS, A into PQueue with priority P
(g) Loop repeat n times, while PQueue is not empty:
S, A  first(PQueue)
R, S0  Model(S, A)
Q(S, A)  Q(S, A)+ff
×
R + γ maxa Q(S0,a) γQ(S, A) ∗
Loop for all  ̄S,  ̄A predicted to lead to S:
 ̄R  predicted reward for  ̄S,  ̄A, S
P  | ̄R + γ maxa Q(S, a) γQ(  ̄S,  ̄A)|.
if P>θthen insert  ̄S,  ̄A into PQueue with priority P
Backups
until
optimal
solution
10
103
104
105
106
107
102
0 47 94 186 376 752 1504 30086016
Gridworld size (#states)
Dyna-Q
Prioritized
sweeping
UpdatesUpdates
until
optimal
solution
Example 8.4: Prioritized Sweeping
on MazesPrioritized sweeping has been
found to dramatically increase the speed
at which optimal solutions are found in
maze tasks, often by a factor of 5 to 10.
A typical example is shown to the right.
These data are for a sequence of maze
tasks of exactly the same structure as the
one shown in Figure 8.2, except that they
vary in the grid resolution. Prioritized
sweeping maintained a decisive advantage
over unprioritized Dyna-Q. Both systems
made at mostn= 5 updates per environ-
mental interaction. Adapted from Peng
and Williams (1993).
Extensions of prioritized sweeping to stochastic environments are straightforward. The
model is maintained by keeping counts of the number of times each state–action pair has
been experienced and of what the next states were. It is natural then to update each pair
not with a sample update, as we have been using so far, but with an expected update,
taking into account all possible next states and their probabilities of occurring.
Prioritized sweeping is just one way of distributing computations to improve planning
eγciency, and probably not the best way. One of prioritized sweeping’s limitations is that
it usesexpectedupdates, which in stochastic environments may waste lots of computation
on low-probability transitions. As we show in the following section, sample updates
Example 8.5 Prioritized Sweeping for Rod Maneuvering
Start
Goal
The objective in this task is to
maneuver a rod around some awk-
wardly placed obstacles within a
limited rectangular work space to a
goal position in the fewest number
of steps. The rod can be translated
along its long axis or perpendicu-
lar to that axis, or it can be ro-
tated in either direction around its
center. The distance of each move-
ment is approximately 1/20 of the
work space, and the rotation incre-
ment is 10 degrees. Translations
are deterministic and quantized to
one of 20 ×20 positions. To the
right is shown the obstacles and the
shortest solution from start to goal,
found by prioritized sweeping. This problem is deterministic, but has four actions
and 14,400 potential states (some of these are unreachable because of the obstacles).
This problem is probably too large to be solved with unprioritized methods. Figure
reprinted from Moore and Atkeson (1993).
can in many cases get closer to the true value function with less computation despite
the variance introduced by sampling. Sample updates can win because they break the
overall backing-up computation into smaller pieces—those corresponding to individual
transitions—which then enables it to be focused more narrowly on the pieces that will
have the largest impact. This idea was taken to what may be its logical limit in the “small
backups” introduced by van Seijen and Sutton (2013). These are updates along a single
transition, like a sample update, but based on the probability of the transition without
sampling, as in an expected update. By selecting the order in which small updates
are done it is possible to greatly improve planning eγciency beyond that possible with
prioritized sweeping.
We have suggested in this chapter that all kinds of state-space planning can be viewed
as sequences of value updates, varying only in the type of update, expected or sample,
large or small, and in the order in which the updates are done. In this section we have
emphasized backward focusing, but this is just one strategy. For example, another would
be to focus on states according to how easily they can be reached from the states that
are visited frequently under the current policy, which might be called forward focusing.
Peng and Williams (1993) and Barto, Bradtke and Singh (1995) have explored versions
of forward focusing, and the methods introduced in the next few sections take it to an
extreme form.
#### 8.5 Expected vs. Sample Updates

The examples in the previous sections give some idea of the range of possibilities for
combining methods of learning and planning. In the rest of this chapter, we analyze some
of the component ideas involved, starting with the relative advantages of expected and
sample updates.
Much of this book has been about different kinds of value-function updates, and we
have considered a great many varieties. Focusing for the moment on one-step updates,
they vary primarily along three binary dimensions. The first two dimensions are whether
they update state values or action values and whether they estimate the value for the
optimal policy or for an arbitrary given policy. These two dimensions give rise to four
classes of updates for approximating the four value functions, q∗, v∗, qπ , and vπ .The
Value
estimated
Expected updates
(DP)
Sample updates 
(one-step TD)
π
s
s0
π
rp
a
qπ(s, a)
q∗(s, a)
vπ(s)
v∗(s)
s
s0
r
max
a
p
policy evaluation
value iteration
r
s0
s, a
a0
π
p
q-policy evaluation
r
s0
s, a
a0
max
p
q-value iteration
s
A
S0
R
R
S0
s, a
A0
R
S0
s, a
max
TD(0)
Sarsa
Q-learning
a0
Figure 8.6: Backup diagrams for all the one-step
updates considered in this book.
other binary dimension is whether the
updates are expected updates, consider-
ing all possible events that might hap-
pen, or sample updates, considering a
single sample of what might happen.
These three binary dimensions give rise
to eight cases, seven of which corre-
spond to specific algorithms, as shown
in the figure to the right. (The eighth
case does not seem to correspond to
any useful update.) Any of these one-
step updates can be used in planning
methods. The Dyna-Q agents discussed
earlier use q∗ sample updates, but they
could just as well use q∗ expected up-
dates, or either expected or sample qπ
updates. The Dyna-AC system uses vπ
sample updates together with a learning
policy structure (as in Chapter 13). For
stochastic problems, prioritized sweep-
ing is always done using one of the ex-
pected updates.
When we introduced one-step sam-
ple updates in Chapter 6, we presented
them as substitutes for expected up-
dates. In the absence of a distribution
model, expected updates are not pos-
sible, but sample updates can be done
using sample transitions from the envi-
ronment or a sample model. Implicit in
that point of view is that expected up-
dates, if possible, are preferable to sam-
ple updates. But are they? Expected
updates certainly yield a better estimate because they are uncorrupted by sampling error,
but they also require more computation, and computation is often the limiting resource
in planning. To properly assess the relative merits of expected and sample updates for
planning we must control for their different computational requirements.
For concreteness, consider the expected and sample updates for approximating q∗,
and the special case of discrete states and actions, a table-lookup representation of
the approximate value function, Q, and a model in the form of estimated dynamics,
^p(s0,r|s, a). The expected update for a state–action pair, s, a,is:
Q(s, a)  
X
s0 ,r
^p(s0,r|s, a) h r + γ max
a0
Q(s0,a0) i . (8.1)
The corresponding sample update for s, a, given a sample next state and reward, S0 and
R (from the model), is the Q-learning-like update:
Q(s, a)  Q(s, a)+ff
h
R + γ max
a0
Q(S0,a0) γQ(s, a) i , (8.2)
where ff is the usual positive step-size parameter.
The difference between these expected and sample updates is significant to the extent
that the environment is stochastic, specifically, to the extent that, given a state and
action, many possible next states may occur with various probabilities. If only one next
state is possible, then the expected and sample updates given above are identical (taking
ff = 1). If there are many possible next states, then there may be significant differences.
In favor of the expected update is that it is an exact computation, resulting in a new
Q(s, a) whose correctness is limited only by the correctness of the Q(s0,a0) at successor
states. The sample update is in addition affected by sampling error. On the other hand,
the sample update is cheaper computationally because it considers only one next state,
not all possible next states. In practice, the computation required by update operations
is usually dominated by the number of state–action pairs at which Q is evaluated. For a
particular starting pair, s, a,letb be the branching factor (i.e., the number of possible
next states, s0, for which ^p(s0 |s, a) > 0). Then an expected update of this pair requires
roughly b times as much computation as a sample update.
If there is enough time to complete an expected update, then the resulting estimate is
generally better than that of b sample updates because of the absence of sampling error.
But if there is insuγcient time to complete an expected update, then sample updates are
always preferable because they at least make some improvement in the value estimate
with fewer than b updates. In a large problem with many state–action pairs, we are often
in the latter situation. With so many state–action pairs, expected updates of all of them
would take a very long time. Before that we may be much better off with a few sample
updates at many state–action pairs than with expected updates at a few pairs. Given a
unit of computational effort, is it better devoted to a few expected updates or to b times
as many sample updates?
Figure 8.7 shows the results of an analysis that suggests an answer to this question. It
shows the estimation error as a function of computation time for expected and sample
updates for a variety of branching factors, b. The case considered is that in which all
b = 2 (branching factor)
b =10
b =100
b =1000
b =10,000
sample
updates
expected
updates
1
0
0 1b 2b
RMS error
in value
estimate
Number of                         computationsmaxa0 Q(s0,a0)
Figure 8.7: Comparison of eγciency of expected and sample updates.
b successor states are equally likely and in which the error in the initial estimate is
1. The values at the next states are assumed correct, so the expected update reduces
the error to zero upon its completion. In this case, sample updates reduce the error
according to
q
bγ1
bt where t is the number of sample updates that have been performed
(assuming sample averages, i.e., ff =1/t). The key observation is that for moderately
large b the error falls dramatically with a tiny fraction of b updates. For these cases,
many state–action pairs could have their values improved dramatically, to within a few
percent of the effect of an expected update, in the same time that a single state–action
pair could undergo an expected update.
The advantage of sample updates shown in Figure 8.7 is probably an underestimate of
the real effect. In a real problem, the values of the successor states would be estimates
that are themselves updated. By causing estimates to be more accurate sooner, sample
updates will have a second advantage in that the values backed up from the successor
states will be more accurate. These results suggest that sample updates are likely to be
superior to expected updates on problems with large stochastic branching factors and
too many states to be solved exactly.
Exercise 8.6 The analysis above assumed that all of the b possible next states were
equally likely to occur. Suppose instead that the distribution was highly skewed, that
some of the b states were much more likely to occur than most. Would this strengthen or
weaken the case for sample updates over expected updates? Support your answer. ∗
#### 8.6 Trajectory Sampling

In this section we compare two ways of distributing updates. The classical approach, from
dynamic programming, is to perform sweeps through the entire state (or state–action)
space, updating each state (or state–action pair) once per sweep. This is problematic
on large tasks because there may not be time to complete even one sweep. In many
tasks the vast majority of the states are irrelevant because they are visited only under
very poor policies or with very low probability. Exhaustive sweeps implicitly devote
equal time to all parts of the state space rather than focusing where it is needed. As we
discussed in Chapter 4, exhaustive sweeps and the equal treatment of all states that they
imply are not necessary properties of dynamic programming. In principle, updates can
be distributed any way one likes (to assure convergence, all states or state–action pairs
must be visited in the limit an infinite number of times; although an exception to this is
discussed in Section 8.7 below), but in practice exhaustive sweeps are often used.
The second approach is to sample from the state or state–action space according
to some distribution. One could sample uniformly, as in the Dyna-Q agent, but this
would suffer from some of the same problems as exhaustive sweeps. More appealing
is to distribute updates according to the on-policy distribution, that is, according to
the distribution observed when following the current policy. One advantage of this
distribution is that it is easily generated; one simply interacts with the model, following
the current policy. In an episodic task, one starts in a start state (or according to the
starting-state distribution) and simulates until the terminal state. In a continuing task,
one starts anywhere and just keeps simulating. In either case, sample state transitions
and rewards are given by the model, and sample actions are given by the current policy.
In other words, one simulates explicit individual trajectories and performs updates at the
state or state–action pairs encountered along the way. We call this way of generating
experience and updates trajectory sampling.
It is hard to imagine any eγcient way of distributing updates according to the on-policy
distribution other than by trajectory sampling. If one had an explicit representation
of the on-policy distribution, then one could sweep through all states, weighting the
update of each according to the on-policy distribution, but this leaves us again with all
the computational costs of exhaustive sweeps. Possibly one could sample and update
individual state–action pairs from the distribution, but even if this could be done eγciently,
what benefit would this provide over simulating trajectories? Even knowing the on-policy
distribution in an explicit form is unlikely. The distribution changes whenever the policy
changes, and computing the distribution requires computation comparable to a complete
policy evaluation. Consideration of such other possibilities makes trajectory sampling
seem both eγcient and elegant.
Is the on-policy distribution of updates a good one? Intuitively it seems like a good
choice, at least better than the uniform distribution. For example, if you are learning to
play chess, you study positions that might arise in real games, not random positions of
chess pieces. The latter may be valid states, but to be able to accurately value them is a
different skill from evaluating positions in real games. We will also see in Part II that the
on-policy distribution has significant advantages when function approximation is used.
Whether or not function approximation is used, one might expect on-policy focusing to
significantly improve the speed of planning.
Focusing on the on-policy distribution could be beneficial because it causes vast,
uninteresting parts of the space to be ignored, or it could be detrimental because it causes
the same old parts of the space to be updated over and over. We conducted a small
experiment to assess the effect empirically. To isolate the effect of the update distribution,
we used entirely one-step expected tabular updates, as defined by (8.1). In the uniform
case, we cycled through all state–action pairs, updating each in place, and in the on-policy
case we simulated episodes, all starting in the same state, updating each state–action pair
that occurred under the current "-greedy policy (" =0.1). The tasks were undiscounted
episodic tasks, generated randomly as follows. From each of the |S| states, two actions
were possible, each of which resulted in one of b next states, all equally likely, with a
different random selection of b states for each state–action pair. The branching factor, b,
was the same for all state–action pairs. In addition, on all transitions there was a 0.1
probability of transition to the terminal state, ending the episode. The expected reward
on each transition was selected from a Gaussian distribution with mean 0 and variance 1.
b=10
b=3
b=1
b=1
io n - p o l c y
io n - p o l c y
uniform
uniform
 
0
1
2
3
Value of
start state
under
greedy
policy
0 5,000 10,000 15,000 20,000
Computation time, in full backups
0
1
2
3
Value of
start state
under
greedy
policy
0 50,000 100,000 150,000 200,000
Computation time, in full backups
uniform
uniform
on-policy
on-policy
expected updates
expected updates
1,000 STATES
10,000 STATES
Figure 8.8: Relative eγciency of updates dis-
tributed uniformly across the state space versus
focused on simulated on-policy trajectories, each
starting in the same state. Results are for randomly
generated tasks of two sizes and various branching
factors, b.
At any point in the planning process
one can stop and exhaustively compute
v ̃π (s0), the true value of the start state
under the greedy policy,  ̃π, given the cur-
rent action-value function Q, as an indi-
cation of how well the agent would do on
a new episode on which it acted greed-
ily (all the while assuming the model is
correct).
The upper part of the figure to
the right shows results averaged over
200 sample tasks with 1000 states and
branching factors of 1, 3, and 10. The
quality of the policies found is plotted as
a function of the number of expected up-
dates completed. In all cases, sampling
according to the on-policy distribution
resulted in faster planning initially and
retarded planning in the long run. The
effect was stronger, and the initial pe-
riod of faster planning was longer, at
smaller branching factors. In other ex-
periments, we found that these effects
also became stronger as the number of
states increased. For example, the lower
part of the figure shows results for a
branching factor of 1 for tasks with
10,000 states. In this case the advan-
tage of on-policy focusing is large and
long-lasting.
All of these results make sense. In the
short term, sampling according to the
on-policy distribution helps by focusing
on states that are near descendants of
the start state. If there are many states and a small branching factor, this effect will be
large and long-lasting. In the long run, focusing on the on-policy distribution may hurt
because the commonly occurring states all already have their correct values. Sampling
them is useless, whereas sampling other states may actually perform some useful work.
This presumably is why the exhaustive, unfocused approach does better in the long run,
at least for small problems. These results are not conclusive because they are only for
problems generated in a particular, random way, but they do suggest that sampling
according to the on-policy distribution can be a great advantage for large problems, in
particular for problems in which a small subset of the state–action space is visited under
the on-policy distribution.
Exercise 8.7 Some of the graphs in Figure 8.8 seem to be scalloped in their early portions,
particularly the upper graph for b = 1 and the uniform distribution. Why do you think
this is? What aspects of the data shown support your hypothesis? ∗
Exercise 8.8 (programming) Replicate the experiment whose results are shown in the
lower part of Figure 8.8, then try the same experiment but with b = 3. Discuss the
meaning of your results. ∗
#### 8.7 Real-time Dynamic Programming

Real-time dynamic programming, or RTDP, is an on-policy trajectory-sampling version of
the value-iteration algorithm of dynamic programming (DP). Because it is closely related
to conventional sweep-based policy iteration, RTDP illustrates in a particularly clear way
some of the advantages that on-policy trajectory sampling can provide. RTDP updates
the values of states visited in actual or simulated trajectories by means of expected
tabular value-iteration updates as defined by (4.10). It is basically the algorithm that
produced the on-policy results shown in Figure 8.8.
The close connection between RTDP and conventional DP makes it possible to derive
some theoretical results by adapting existing theory. RTDP is an example of an asyn-
chronous DP algorithm as described in Section 4.5. Asynchronous DP algorithms are
not organized in terms of systematic sweeps of the state set; they update state values in
any order whatsoever, using whatever values of other states happen to be available. In
RTDP, the update order is dictated by the order states are visited in real or simulated
trajectories.
Start States
Irrelevant States: 
unreachable  from any start state
under any optimal policy
Relevant States
reachable from some start state 
under some optimal policy
If trajectories can start only from a designated
set of start states, and if you are interested in
the prediction problem for a given policy, then on-
policy trajectory sampling allows the algorithm to
completely skip states that cannot be reached by
the given policy from any of the start states: such
states are irrelevant to the prediction problem.
For a control problem, where the goal is to find
an optimal policy instead of evaluating a given
policy, there might well be states that cannot be
reached by any optimal policy from any of the start states, and there is no need to specify
optimal actions for these irrelevant states. What is needed is an optimal partial policy,
meaning a policy that is optimal for the relevant states but can specify arbitrary actions,
or even be undefined, for the irrelevant states.
But finding such an optimal partial policy with an on-policy trajectory-sampling
control method, such as Sarsa (Section 6.4), in general requires visiting all state–action
pairs—even those that will turn out to be irrelevant—an infinite number of times. This
can be done, for example, by using exploring starts (Section 5.3). This is true for RTDP
as well: for episodic tasks with exploring starts, RTDP is an asynchronous value-iteration
algorithm that converges to optimal policies for discounted finite MDPs (and for the
undiscounted case under certain conditions). Unlike the situation for a prediction problem,
it is generally not possible to stop updating any state or state–action pair if convergence
to an optimal policy is important.
The most interesting result for RTDP is that for certain types of problems satisfying
reasonable conditions, RTDP is guaranteed to find a policy that is optimal on the relevant
states without visiting every state infinitely often, or even without visiting some states at
all. Indeed, in some problems, only a small fraction of the states need to be visited. This
can be a great advantage for problems with very large state sets, where even a single
sweep may not be feasible.
The tasks for which this result holds are undiscounted episodic tasks for MDPs with
absorbing goal states that generate zero rewards, as described in Section 3.4. At every step
of a real or simulated trajectory, RTDP selects a greedy action (breaking ties randomly)
and applies the expected value-iteration update operation to the current state. It can
also update the values of an arbitrary collection of other states at each step; for example,
it can update the values of states visited in a limited-horizon look-ahead search from the
current state.
For these problems, with each episode beginning in a state randomly chosen from the
set of start states and ending at a goal state, RTDP converges with probability one to a
policy that is optimal for all the relevant states provided: (1) the initial value of every
goal state is zero, (2) there exists at least one policy that guarantees that a goal state
will be reached with probability one from any start state, (3) all rewards for transitions
from non-goal states are strictly negative, and (4) all the initial values are equal to, or
greater than, their optimal values (which can be satisfied by simply setting the initial
values of all states to zero). This result was proved by Barto, Bradtke, and Singh (1995)
by combining results for asynchronous DP with results about a heuristic search algorithm
known as learning real-time A* due to Korf (1990).
Tasks having these properties are examples of stochastic optimal path problems,which
are usually stated in terms of cost minimization instead of as reward maximization as
we do here. Maximizing the negative returns in our version is equivalent to minimizing
the costs of paths from a start state to a goal state. Examples of this kind of task are
minimum-time control tasks, where each time step required to reach a goal produces a
reward of γ1, or problems like the Golf example in Section 3.5, whose objective is to hit
the hole with the fewest strokes.
Example 8.6: RTDP on the Racetrack The racetrack problem of Exercise 5.12
(page 111) is a stochastic optimal path problem. Comparing RTDP and the conventional
DP value iteration algorithm on an example racetrack problem illustrates some of the
advantages of on-policy trajectory sampling.
Recall from the exercise that an agent has to learn how to drive a car around a turn
like those shown in Figure 5.5 and cross the finish line as quickly as possible while staying
on the track. Start states are all the zero-speed states on the starting line; the goal states
are all the states that can be reached in one time step by crossing the finish line from
inside the track. Unlike Exercise 5.12, here there is no limit on the car’s speed, so the
state set is potentially infinite. However, the set of states that can be reached from the
set of start states via any policy is finite and can be considered to be the state set of the
problem. Each episode begins in a randomly selected start state and ends when the car
crosses the finish line. The rewards are γ1 for each step until the car crosses the finish
line. If the car hits the track boundary, it is moved back to a random start state, and the
episode continues.
A racetrack similar to the small racetrack on the left of Figure 5.5 has 9,115 states
reachable from start states by any policy, only 599 of which are relevant, meaning that
they are reachable from some start state via some optimal policy. (The number of relevant
states was estimated by counting the states visited while executing optimal actions for
107 episodes.)
The table below compares solving this task by conventional DP and by RTDP. These
results are averages over 25 runs, each begun with a different random number seed.
Conventional DP in this case is value iteration using exhaustive sweeps of the state set,
with values updated one state at a time in place, meaning that the update for each state
uses the most recent values of the other states (This is the Gauss-Seidel version of value
iteration, which was found to be approximately twice as fast as the Jacobi version on
this problem. See Section 4.8.) No special attention was paid to the ordering of the
updates; other orderings could have produced faster convergence. Initial values were all
zero for each run of both methods. DP was judged to have converged when the maximum
change in a state value over a sweep was less than 10γ4, and RTDP was judged to have
converged when the average time to cross the finish line over 20 episodes appeared to
stabilize at an asymptotic number of steps. This version of RTDP updated only the value
of the current state on each step.
DP RTDP
Average computation to convergence 28 sweeps 4000 episodes
Average number of updates to convergence 252,784 127,600
Average number of updates per episode — 31.9
% of states updated [100 times — 98.45
% of states updated [10 times — 80.51
% of states updated 0 times — 3.18
Both methods produced policies averaging between 14 and 15 steps to cross the finish
line, but RTDP required only roughly half of the updates that DP did. This is the result
of RTDP’s on-policy trajectory sampling. Whereas the value of every state was updated
in each sweep of DP, RTDP focused updates on fewer states. In an average run, RTDP
updated the values of 98.45% of the states no more than 100 times and 80.51% of the
states no more than 10 times; the values of about 290 states were not updated at all in
an average run.
Another advantage of RTDP is that as the value function approaches the optimal
value function v∗, the policy used by the agent to generate trajectories approaches an
optimal policy because it is always greedy with respect to the current value function.
This is in contrast to the situation in conventional value iteration. In practice, value
iteration terminates when the value function changes by only a small amount in a sweep,
which is how we terminated it to obtain the results in the table above. At this point,
the value function closely approximates v∗, and a greedy policy is close to an optimal
policy. However, it is possible that policies that are greedy with respect to the latest
value function were optimal, or nearly so, long before value iteration terminates. (Recall
from Chapter 4 that optimal policies can be greedy with respect to many different
value functions, not just v∗.) Checking for the emergence of an optimal policy before
value iteration converges is not a part of the conventional DP algorithm and requires
considerable additional computation.
In the racetrack example, by running many test episodes after each DP sweep, with
actions selected greedily according to the result of that sweep, it was possible to estimate
the earliest point in the DP computation at which the approximated optimal evaluation
function was good enough so that the corresponding greedy policy was nearly optimal.
For this racetrack, a close-to-optimal policy emerged after 15 sweeps of value iteration, or
after 136,725 value-iteration updates. This is considerably less than the 252,784 updates
DP needed to converge to v∗, but still more than the 127,600 updates RTDP required.
Although these simulations are certainly not definitive comparisons of the RTDP with
conventional sweep-based value iteration, they illustrate some of advantages of on-policy
trajectory sampling. Whereas conventional value iteration continued to update the value
of all the states, RTDP strongly focused on subsets of the states that were relevant to
the problem’s objective. This focus became increasingly narrow as learning continued.
Because the convergence theorem for RTDP applies to the simulations, we know that
RTDP eventually would have focused only on relevant states, i.e., on states making up
optimal paths. RTDP achieved nearly optimal control with about 50% of the computation
required by sweep-based value iteration.
#### 8.8 Planning at Decision Time

Planning can be used in at least two ways. The one we have considered so far in this
chapter, typified by dynamic programming and Dyna, is to use planning to gradually
improve a policy or value function on the basis of simulated experience obtained from a
model (either a sample or a distribution model). Selecting actions is then a matter of
comparing the current state’s action values obtained from a table in the tabular case we
have thus far considered, or by evaluating a mathematical expression in the approximate
methods we consider in Part II below. Well before an action is selected for any current
state St, planning has played a part in improving the table entries, or the function
approximation parameters, needed to select actions for many states, including St. Used
this way, planning is not focused on the current state. We call planning used in this way
background planning.
The other way to use planning is to begin and complete it after encountering each
new state St, as a computation whose output is the selection of a single action At; on
the next step planning begins anew with St+1 to produce At+1, and so on. The simplest,
and almost degenerate, example of this use of planning is when only state values are
available, and an action is selected by comparing the values of model-predicted next states
for each action (or by comparing the values of afterstates as in the tic-tac-toe example
in Chapter 1). More generally, planning used in this way can look much deeper than
one-step-ahead and evaluate action choices leading to many different predicted state and
reward trajectories. Unlike the first use of planning, here planning focuses on a particular
state. We call this decision-time planning.
These two ways of thinking about planning—using simulated experience to gradually
improve a policy or value function, or using simulated experience to select an action for
the current state—can blend together in natural and interesting ways, but they have
tended to be studied separately, and that is a good way to first understand them. Let us
now take a closer look at decision-time planning.
Even when planning is only done at decision time, we can still view it, as we did
in Section 8.1, as proceeding from simulated experience to updates and values, and
ultimately to a policy. It is just that now the values and policy are specific to the current
state and the action choices available there, so much so that the values and policy created
by the planning process are typically discarded after being used to select the current
action. In many applications this is not a great loss because there are very many states
and we are unlikely to return to the same state for a long time. In general, one may
want to do a mix of both: focus planning on the current state and store the results
of planning so as to be that much farther along should one return to the same state
later. Decision-time planning is most useful in applications in which fast responses are
not required. In chess playing programs, for example, one may be permitted seconds or
minutes of computation for each move, and strong programs may plan dozens of moves
ahead within this time. On the other hand, if low latency action selection is the priority,
then one is generally better off doing planning in the background to compute a policy
that can then be rapidly applied to each newly encountered state.
#### 8.9 Heuristic Search

The classical state-space planning methods in artificial intelligence are decision-time
planning methods collectively known as heuristic search. In heuristic search, for each
state encountered, a large tree of possible continuations is considered. The approximate
value function is applied to the leaf nodes and then backed up toward the current state
at the root. The backing up within the search tree is just the same as in the expected
updates with maxes (those for v∗ and q∗) discussed throughout this book. The backing
up stops at the state–action nodes for the current state. Once the backed-up values of
these nodes are computed, the best of them is chosen as the current action, and then all
backed-up values are discarded.
In conventional heuristic search no effort is made to save the backed-up values by
changing the approximate value function. In fact, the value function is generally designed
by people and never changed as a result of search. However, it is natural to consider
allowing the value function to be improved over time, using either the backed-up values
computed during heuristic search or any of the other methods presented throughout
this book. In a sense we have taken this approach all along. Our greedy, "-greedy, and
UCB (Section 2.7) action-selection methods are not unlike heuristic search, albeit on a
smaller scale. For example, to compute the greedy action given a model and a state-value
function, we must look ahead from each possible action to each possible next state, take
into account the rewards and estimated values, and then pick the best action. Just as
in conventional heuristic search, this process computes backed-up values of the possible
actions, but does not attempt to save them. Thus, heuristic search can be viewed as an
extension of the idea of a greedy policy beyond a single step.
The point of searching deeper than one step is to obtain better action selections. If one
has a perfect model and an imperfect action-value function, then in fact deeper search
will usually yield better policies.2 Certainly, if the search is all the way to the end of
the episode, then the effect of the imperfect value function is eliminated, and the action
determined in this way must be optimal. If the search is of suγcient depth k such that γk
is very small, then the actions will be correspondingly near optimal. On the other hand,
the deeper the search, the more computation is required, usually resulting in a slower
response time. A good example is provided by Tesauro’s grandmaster-level backgammon
player, TD-Gammon (Section 16.1). This system used TD learning to learn an afterstate
value function through many games of self-play, using a form of heuristic search to make
its moves. As a model, TD-Gammon used a priori knowledge of the probabilities of dice
rolls and the assumption that the opponent always selected the actions that TD-Gammon
rated as best for it. Tesauro found that the deeper the heuristic search, the better the
moves made by TD-Gammon, but the longer it took to make each move. Backgammon
has a large branching factor, yet moves must be made within a few seconds. It was
only feasible to search ahead selectively a few steps, but even so the search resulted in
significantly better action selections.
We should not overlook the most obvious way in which heuristic search focuses updates:
on the current state. Much of the effectiveness of heuristic search is due to its search tree
being tightly focused on the states and actions that might immediately follow the current
state. You may spend more of your life playing chess than checkers, but when you play
checkers, it pays to think about checkers and about your particular checkers position,
your likely next moves, and successor positions. No matter how you select actions, it
is these states and actions that are of highest priority for updates and where you most
urgently want your approximate value function to be accurate. Not only should your
computation be preferentially devoted to imminent events, but so should your limited
memory resources. In chess, for example, there are far too many possible positions to
store distinct value estimates for each of them, but chess programs based on heuristic
search can easily store distinct estimates for the millions of positions they encounter
2There are interesting exceptions to this (see Pearl, 1984).
looking ahead from a single position. This great focusing of memory and computational
resources on the current decision is presumably the reason why heuristic search can be so
effective.
The distribution of updates can be altered in similar ways to focus on the current
state and its likely successors. As a limiting case we might use exactly the methods of
heuristic search to construct a search tree, and then perform the individual, one-step
updates from bottom up, as suggested by Figure 8.9. If the updates are ordered in this
way and a tabular representation is used, then exactly the same overall update would
be achieved as in depth-first heuristic search. Any state-space search can be viewed in
this way as the piecing together of a large number of individual one-step updates. Thus,
the performance improvement observed with deeper searches is not due to the use of
multistep updates as such. Instead, it is due to the focus and concentration of updates
on states and actions immediately downstream from the current state. By devoting a
large amount of computation specifically relevant to the candidate actions, decision-time
planning can produce better decisions than can be produced by relying on unfocused
updates.
1 2
3
4 5
6
7
8 9
10
Figure 8.9: Heuristic search can be implemented as a sequence of one-step updates (shown
here outlined in blue) backing up values from the leaf nodes toward the root. The ordering
shown here is for a selective depth-first search.
#### 8.10 Rollout Algorithms

Rollout algorithms are decision-time planning algorithms based on Monte Carlo control
applied to simulated trajectories that all begin at the current environment state. They
estimate action values for a given policy by averaging the returns of many simulated
trajectories that start with each possible action and then follow the given policy. When
the action-value estimates are considered to be accurate enough, the action (or one of the
actions) having the highest estimated value is executed, after which the process is carried
out anew from the resulting next state. As explained by Tesauro and Galperin (1997),
who experimented with rollout algorithms for playing backgammon, the term “rollout”
comes from estimating the value of a backgammon position by playing out, i.e., “rolling
out,” the position many times to the game’s end with randomly generated sequences of
dice rolls, where the moves of both players are made by some fixed policy.
Unlike the Monte Carlo control algorithms described in Chapter 5, the goal of a
rollout algorithm is not to estimate a complete optimal action-value function, q∗, or a
complete action-value function, qπ , for a given policy π. Instead, they produce Monte
Carlo estimates of action values only for each current state and for a given policy usually
called the rollout policy. As decision-time planning algorithms, rollout algorithms make
immediate use of these action-value estimates, then discard them. This makes rollout
algorithms relatively simple to implement because there is no need to sample outcomes
for every state-action pair, and there is no need to approximate a function over either
the state space or the state-action space.
What then do rollout algorithms accomplish? The policy improvement theorem
described in Section 4.2 tells us that given any two policies π and π0 that are identical
except that π0(s)=a 6= π(s) for some state s,ifqπ (s, a) γvπ (s), then policy π0 is as good
as, or better, than π. Moreover, if the inequality is strict, then π0 is in fact better than π.
This applies to rollout algorithms where s is the current state and π is the rollout policy.
Averaging the returns of the simulated trajectories produces estimates of qπ (s, a0) for
each action a0 2A(s). Then the policy that selects an action in s that maximizes these
estimates and thereafter follows π is a good candidate for a policy that improves over
π. The result is like one step of the policy-iteration algorithm of dynamic programming
discussed in Section 4.3 (though it is more like one step of asynchronous value iteration
described in Section 4.5 because it changes the action for just the current state).
In other words, the aim of a rollout algorithm is to improve upon the rollout policy;
not to find an optimal policy. Experience has shown that rollout algorithms can be
surprisingly effective. For example, Tesauro and Galperin (1997) were surprised by the
dramatic improvements in backgammon playing ability produced by the rollout method.
In some applications, a rollout algorithm can produce good performance even if the
rollout policy is completely random. But the performance of the improved policy depends
on properties of the rollout policy and the ranking of actions produced by the Monte
Carlo value estimates. Intuition suggests that the better the rollout policy and the more
accurate the value estimates, the better the policy produced by a rollout algorithm is
likely be (but see Gelly and Silver, 2007).
This involves important tradeoffs because better rollout policies typically mean that
more time is needed to simulate enough trajectories to obtain good value estimates.
As decision-time planning methods, rollout algorithms usually have to meet strict time
constraints. The computation time needed by a rollout algorithm depends on the number
of actions that have to be evaluated for each decision, the number of time steps in the
simulated trajectories needed to obtain useful sample returns, the time it takes the rollout
policy to make decisions, and the number of simulated trajectories needed to obtain good
Monte Carlo action-value estimates.
Balancing these factors is important in any application of rollout methods, though there
are several ways to ease the challenge. Because the Monte Carlo trials are independent of
one another, it is possible to run many trials in parallel on separate processors. Another
approach is to truncate the simulated trajectories short of complete episodes, correcting
the truncated returns by means of a stored evaluation function (which brings into play
all that we have said about truncated returns and updates in the preceding chapters).
It is also possible, as Tesauro and Galperin (1997) suggest, to monitor the Monte Carlo
simulations and prune away candidate actions that are unlikely to turn out to be the
best, or whose values are close enough to that of the current best that choosing them
instead would make no real difference (though Tesauro and Galperin point out that this
would complicate a parallel implementation).
We do not ordinarily think of rollout algorithms as learning algorithms because they
do not maintain long-term memories of values or policies. However, these algorithms take
advantage of some of the features of reinforcement learning that we have emphasized
in this book. As instances of Monte Carlo control, they estimate action values by
averaging the returns of a collection of sample trajectories, in this case trajectories of
simulated interactions with a sample model of the environment. In this way they are
like reinforcement learning algorithms in avoiding the exhaustive sweeps of dynamic
programming by trajectory sampling, and in avoiding the need for distribution models
by relying on sample, instead of expected, updates. Finally, rollout algorithms take
advantage of the policy improvement property by acting greedily with respect to the
estimated action values.
#### 8.11 Monte Carlo Tree Search

Monte Carlo Tree Search (MCTS) is a recent and strikingly successful example of decision-
time planning. At its base, MCTS is a rollout algorithm as described above, but enhanced
by the addition of a means for accumulating value estimates obtained from the Monte
Carlo simulations in order to successively direct simulations toward more highly-rewarding
trajectories. MCTS is largely responsible for the improvement in computer Go from
a weak amateur level in 2005 to a grandmaster level (6 dan or more) in 2015. Many
variations of the basic algorithm have been developed, including a variant that we discuss
in Section 16.6 that was critical for the stunning 2016 victories of the program AlphaGo
over an 18-time world champion Go player. MCTS has proved to be effective in a wide
variety of competitive settings, including general game playing (e.g., see Finnsson and
Bj ̈ornsson, 2008; Genesereth and Thielscher, 2014), but it is not limited to games; it can
be effective for single-agent sequential decision problems if there is an environment model
simple enough for fast multistep simulation.
MCTS is executed after encountering each new state to select the agent’s action for
that state; it is executed again to select the action for the next state, and so on. As in a
rollout algorithm, each execution is an iterative process that simulates many trajectories
starting from the current state and running to a terminal state (or until discounting
makes any further reward negligible as a contribution to the return). The core idea
of MCTS is to successively focus multiple simulations starting at the current state by
extending the initial portions of trajectories that have received high evaluations from
earlier simulations. MCTS does not have to retain approximate value functions or policies
from one action selection to the next, though in many implementations it retains selected
action values likely to be useful for its next execution.
For the most part, the actions in the simulated trajectories are generated using a simple
policy, usually called a rollout policy as it is for simpler rollout algorithms. When both
the rollout policy and the model do not require a lot of computation, many simulated
trajectories can be generated in a short period of time. As in any tabular Monte Carlo
method, the value of a state–action pair is estimated as the average of the (simulated)
returns from that pair. Monte Carlo value estimates are maintained only for the subset
of state–action pairs that are most likely to be reached in a few steps, which form a tree
rooted at the current state, as illustrated in Figure 8.10. MCTS incrementally extends
the tree by adding nodes representing states that look promising based on the results
of the simulated trajectories. Any simulated trajectory will pass through the tree and
then exit it at some leaf node. Outside the tree and at the leaf nodes the rollout policy is
used for action selections, but at the states inside the tree something better is possible.
For these states we have value estimates for at least some of the actions, so we can pick
among them using an informed policy, called the tree policy, that balances exploration
Selection SimulationExpansion Backup
Repeat while time remains 
Tree
 Policy
Rollout
Policy
Figure 8.10: Monte Carlo Tree Search. When the environment changes to a new state, MCTS
executes as many iterations as possible before an action needs to be selected, incrementally
building a tree whose root node represents the current state. Each iteration consists of the four
operations Selection, Expansion (though possibly skipped on some iterations), Simulation,
and Backup, as explained in the text and illustrated by the bold arrows in the trees. Adapted
from Chaslot, Bakkes, Szita, and Spronck (2008).
and exploitation. For example, the tree policy could select actions using an "-greedy or
UCB selection rule (Chapter 2).
In more detail, each iteration of a basic version of MCTS consists of the following four
steps as illustrated in Figure 8.10:
1. Selection. Starting at the root node, a tree policy based on the action values
attached to the edges of the tree traverses the tree to select a leaf node.
2. Expansion. On some iterations (depending on details of the application), the tree
is expanded from the selected leaf node by adding one or more child nodes reached
from the selected node via unexplored actions.
3. Simulation. From the selected node, or from one of its newly-added child nodes
(if any), simulation of a complete episode is run with actions selected by the rollout
policy. The result is a Monte Carlo trial with actions selected first by the tree
policy and beyond the tree by the rollout policy.
4. Backup. The return generated by the simulated episode is backed up to update,
or to initialize, the action values attached to the edges of the tree traversed by
the tree policy in this iteration of MCTS. No values are saved for the states and
actions visited by the rollout policy beyond the tree. Figure 8.10 illustrates this by
showing a backup from the terminal state of the simulated trajectory directly to the
state–action node in the tree where the rollout policy began (though in general, the
entire return over the simulated trajectory is backed up to this state–action node).
MCTS continues executing these four steps, starting each time at the tree’s root node,
until no more time is left, or some other computational resource is exhausted. Then,
finally, an action from the root node (which still represents the current state of the
environment) is selected according to some mechanism that depends on the accumulated
statistics in the tree; for example, it may be an action having the largest action value
of all the actions available from the root state, or perhaps the action with the largest
visit count to avoid selecting outliers. This is the action MCTS actually selects. After
the environment transitions to a new state, MCTS is run again, sometimes starting
with a tree of a single root node representing the new state, but often starting with a
tree containing any descendants of this node left over from the tree constructed by the
previous execution of MCTS; all the remaining nodes are discarded, along with the action
values associated with them.
MCTS was first proposed to select moves in programs playing two-person competitive
games, such as Go. For game playing, each simulated episode is one complete play of the
game in which both players select actions by the tree and rollout policies. Section 16.6
describes an extension of MCTS used in the AlphaGo program that combines the Monte
Carlo evaluations of MCTS with action values learned by a deep artificial neural network
via self-play reinforcement learning.
Relating MCTS to the reinforcement learning principles we describe in this book
provides some insight into how it achieves such impressive results. At its base, MCTS is
a decision-time planning algorithm based on Monte Carlo control applied to simulations
that start from the root state; that is, it is a kind of rollout algorithm as described in
the previous section. It therefore benefits from online, incremental, sample-based value
estimation and policy improvement. Beyond this, it saves action-value estimates attached
to the tree edges and updates them using reinforcement learning’s sample updates. This
has the effect of focusing the Monte Carlo trials on trajectories whose initial segments
are common to high-return trajectories previously simulated. Further, by incrementally
expanding the tree, MCTS effectively grows a lookup table to store a partial action-value
function, with memory allocated to the estimated values of state–action pairs visited in
the initial segments of high-yielding sample trajectories. MCTS thus avoids the problem
of globally approximating an action-value function while it retains the benefit of using
past experience to guide exploration.
The striking success of decision-time planning by MCTS has deeply influenced artificial
intelligence, and many researchers are studying modifications and extensions of the basic
procedure for use in both games and single-agent applications.
#### 8.12 Summary of the Chapter

Planning requires a model of the environment. A distribution model consists of the
probabilities of next states and rewards for possible actions; a sample model produces
single transitions and rewards generated according to these probabilities. Dynamic
programming requires a distribution model because it uses expected updates, which involve
computing expectations over all the possible next states and rewards. A sample model,
on the other hand, is what is needed to simulate interacting with the environment during
which sample updates, like those used by many reinforcement learning algorithms, can be
used. Sample models are generally much easier to obtain than distribution models.
We have presented a perspective emphasizing the surprisingly close relationships be-
tween planning optimal behavior and learning optimal behavior. Both involve estimating
the same value functions, and in both cases it is natural to update the estimates incre-
mentally, in a long series of small backing-up operations. This makes it straightforward
to integrate learning and planning processes simply by allowing both to update the same
estimated value function. In addition, any of the learning methods can be converted into
planning methods simply by applying them to simulated (model-generated) experience
rather than to real experience. In this case learning and planning become even more
similar; they are possibly identical algorithms operating on two different sources of
experience.
It is straightforward to integrate incremental planning methods with acting and model-
learning. Planning, acting, and model-learning interact in a circular fashion (as in
the diagram on page 162), each producing what the other needs to improve; no other
interaction among them is either required or prohibited. The most natural approach
is for all processes to proceed asynchronously and in parallel. If the processes must
share computational resources, then the division can be handled almost arbitrarily—by
whatever organization is most convenient and eγcient for the task at hand.
In this chapter we have touched upon a number of dimensions of variation among
state-space planning methods. One dimension is the variation in the size of updates. The
smaller the updates, the more incremental the planning methods can be. Among the
smallest updates are one-step sample updates, as in Dyna. Another important dimension
is the distribution of updates, that is, of the focus of search. Prioritized sweeping focuses
backward on the predecessors of states whose values have recently changed. On-policy
trajectory sampling focuses on states or state–action pairs that the agent is likely to
encounter when controlling its environment. This can allow computation to skip over
parts of the state space that are irrelevant to the prediction or control problem. Real-
time dynamic programming, an on-policy trajectory sampling version of value iteration,
illustrates some of the advantages this strategy has over conventional sweep-based policy
iteration.
Planning can also focus forward from pertinent states, such as states actually encoun-
tered during an agent-environment interaction. The most important form of this is when
planning is done at decision time, that is, as part of the action-selection process. Classical
heuristic search as studied in artificial intelligence is an example of this. Other examples
are rollout algorithms and Monte Carlo Tree Search that benefit from online, incremental,
sample-based value estimation and policy improvement.
#### 8.13 Summary of Part I: Dimensions

This chapter concludes Part I of this book. In it we have tried to present reinforcement
learning not as a collection of individual methods, but as a coherent set of ideas cutting
across methods. Each idea can be viewed as a dimension along which methods vary. The
set of such dimensions spans a large space of possible methods. By exploring this space
at the level of dimensions we hope to obtain the broadest and most lasting understanding.
In this section we use the concept of dimensions in method space to recapitulate the view
of reinforcement learning developed so far in this book.
All of the methods we have explored so far in this book have three key ideas in common:
first, they all seek to estimate value functions; second, they all operate by backing up
values along actual or possible state trajectories; and third, they all follow the general
strategy of generalized policy iteration (GPI), meaning that they maintain an approximate
value function and an approximate policy, and they continually try to improve each on the
basis of the other. These three ideas are central to the subjects covered in this book. We
suggest that value functions, backing up value updates, and GPI are powerful organizing
principles potentially relevant to any model of intelligence, whether artificial or natural.
Two of the most important dimensions along which the methods vary are shown in
Figure 8.11. These dimensions have to do with the kind of update used to improve the
value function. The horizontal dimension is whether they are sample updates (based on a
sample trajectory) or expected updates (based on a distribution of possible trajectories).
Expected updates require a distribution model, whereas sample updates need only a
sample model, or can be done from actual experience with no model at all (another
dimension of variation). The vertical dimension of Figure 8.11 corresponds to the depth
of updates, that is, to the degree of bootstrapping. At three of the four corners of the
space are the three primary methods for estimating values: dynamic programming, TD,
and Monte Carlo. Along the left edge of the space are the sample-update methods,
width
of update
depth
(length)
of update
Temporal-
difference
learning
Dynamic
programming
Monte
Carlo
...
Exhaustive
search
Figure 8.11: A slice through the space of reinforcement learning methods, highlighting the
two of the most important dimensions explored in Part I of this book: the depth and width of
the updates.
ranging from one-step TD updates to full-return Monte Carlo updates. Between these
is a spectrum including methods based on n-step updates (and in Chapter 12 we will
extend this to mixtures of n-step updates such as the γ-updates implemented by eligibility
traces).
Dynamic programming methods are shown in the extreme upper-right corner of the
space because they involve one-step expected updates. The lower-right corner is the
extreme case of expected updates so deep that they run all the way to terminal states
(or, in a continuing task, until discounting has reduced the contribution of any further
rewards to a negligible level). This is the case of exhaustive search. Intermediate methods
along this dimension include heuristic search and related methods that search and update
up to a limited depth, perhaps selectively. There are also methods that are intermediate
along the horizontal dimension. These include methods that mix expected and sample
updates, as well as the possibility of methods that mix samples and distributions within
a single update. The interior of the square is filled in to represent the space of all such
intermediate methods.
A third dimension that we have emphasized in this book is the binary distinction
between on-policy and off-policy methods. In the former case, the agent learns the value
function for the policy it is currently following, whereas in the latter case it learns the
value function for the policy for a different policy, often the one that the agent currently
thinks is best. The policy generating behavior is typically different from what is currently
thought best because of the need to explore. This third dimension might be visualized as
perpendicular to the plane of the page in Figure 8.11.
In addition to the three dimensions just discussed, we have identified a number of
others throughout the book:
Definition of return Is the task episodic or continuing, discounted or undiscounted?
Action values vs. state values vs. afterstate values What kind of values should
be estimated? If only state values are estimated, then either a model or a separate
policy (as in actor–critic methods) is required for action selection.
Action selection/exploration How are actions selected to ensure a suitable trade-off
between exploration and exploitation? We have considered only the simplest ways to
do this: "-greedy, optimistic initialization of values, soft-max, and upper confidence
bound.
Synchronous vs. asynchronous Are the updates for all states performed simultane-
ously or one by one in some order?
Real vs. simulated Should one update based on real experience or simulated experi-
ence? If both, how much of each?
Location of updates What states or state–action pairs should be updated? Model-
free methods can choose only among the states and state–action pairs actually
encountered, but model-based methods can choose arbitrarily. There are many
possibilities here.
Timing of updates Should updates be done as part of selecting actions, or only after-
ward?
Memory for updates How long should updated values be retained? Should they be
retained permanently, or only while computing an action selection, as in heuristic
search?
Of course, these dimensions are neither exhaustive nor mutually exclusive. Individual
algorithms differ in many other ways as well, and many algorithms lie in several places
along several dimensions. For example, Dyna methods use both real and simulated
experience to affect the same value function. It is also perfectly sensible to maintain
multiple value functions computed in different ways or over different state and action
representations. These dimensions do, however, constitute a coherent set of ideas for
describing and exploring a wide space of possible methods.
The most important dimension not mentioned here, and not covered in Part I of
this book, is that of function approximation. Function approximation can be viewed as
an orthogonal spectrum of possibilities ranging from tabular methods at one extreme
through state aggregation, a variety of linear methods, and then a diverse set of nonlinear
methods. This dimension is explored in Part II.
Bibliographical and Historical Remarks
8.1 The overall view of planning and learning presented here has developed gradually
over a number of years, in part by the authors (Sutton, 1990, 1991a, 1991b;
Barto, Bradtke, and Singh, 1991, 1995; Sutton and Pinette, 1985; Sutton and
Barto, 1981b); it has been strongly influenced by Agre and Chapman (1990; Agre
1988), Bertsekas and Tsitsiklis (1989), Singh (1993), and others. The authors
were also strongly influenced by psychological studies of latent learning (Tolman,
1932) and by psychological views of the nature of thought (e.g., Galanter and
Gerstenhaber, 1956; Craik, 1943; Campbell, 1960; Dennett, 1978). In Part
III of the book, Section 14.6 relates model-based and model-free methods to
psychological theories of learning and behavior, and Section 15.11 discusses ideas
about how the brain might implement these types of methods.
8.2 The terms direct and indirect, which we use to describe different kinds of
reinforcement learning, are from the adaptive control literature (e.g., Goodwin
and Sin, 1984), where they are used to make the same kind of distinction. The
term system identification is used in adaptive control for what we call model-
learning (e.g., Goodwin and Sin, 1984; Ljung and S ̈oderstrom, 1983; Young,
1984). The Dyna architecture is due to Sutton (1990), and the results in this
and the next section are based on results reported there. Barto and Singh
(1990) consider some of the issues in comparing direct and indirect reinforcement
learning methods. Early work extending Dyna to linear function approximation
was done by Sutton, Szepesv ́ari, Geramifard, and Bowling (2008) and by Parr,
Li, Taylor, Painter-Wakefield, and Littman (2008).
8.3 There have been several works with model-based reinforcement learning that take
the idea of exploration bonuses and optimistic initialization to its logical extreme,
in which all incompletely explored choices are assumed maximally rewarding
and optimal paths are computed to test them. The E3 algorithm of Kearns and
Singh (2002) and the R-max algorithm of Brafman and Tennenholtz (2003) are
guaranteed to find a near-optimal solution in time polynomial in the number
of states and actions. This is usually too slow for practical algorithms but is
probably the best that can be done in the worst case.
8.4 Prioritized sweeping was developed simultaneously and independently by Moore
and Atkeson (1993) and Peng and Williams (1993). The results in the box on
page 170 are due to Peng and Williams (1993). The results in the box on page 171
are due to Moore and Atkeson. Key subsequent work in this area includes that
by McMahan and Gordon (2005) and by van Seijen and Sutton (2013).
8.5 This section was strongly influenced by the experiments of Singh (1993).
8.6–7 Trajectory sampling has implicitly been a part of reinforcement learning from
the outset, but it was most explicitly emphasized by Barto, Bradtke, and Singh
(1995) in their introduction of RTDP. They recognized that Korf’s (1990) learning
real-time A* (LRTA*) algorithm is an asynchronous DP algorithm that applies
to stochastic problems as well as the deterministic problems on which Korf
focused. Beyond LRTA*, RTDP includes the option of updating the values of
many states in the time intervals between the execution of actions. Barto et
al. (1995) proved the convergence result described here by combining Korf’s (1990)
convergence proof for LRTA* with the result of Bertsekas (1982) (also Bertsekas
and Tsitsiklis, 1989) ensuring convergence of asynchronous DP for stochastic
shortest path problems in the undiscounted case. Combining model-learning
with RTDP is called Adaptive RTDP, also presented by Barto et al. (1995) and
discussed by Barto (2011).
8.9 For further reading on heuristic search, the reader is encouraged to consult texts
and surveys such as those by Russell and Norvig (2009) and Korf (1988). Peng
and Williams (1993) explored a forward focusing of updates much as is suggested
in this section.
8.10 Abramson’s (1990) expected-outcome model is a rollout algorithm applied to two-
person games in which the play of both simulated players is random. He argued
that even with random play, it is a “powerful heuristic” that is “precise, accurate,
easily estimable, eγciently calculable, and domain-independent.” Tesauro and
Galperin (1997) demonstrated the effectiveness of rollout algorithms for improving
the play of backgammon programs, adopting the term “rollout” from its use
in evaluating backgammon positions by playing out positions with different
randomly generating sequences of dice rolls. Bertsekas, Tsitsiklis, and Wu (1997)
examine rollout algorithms applied to combinatorial optimization problems, and
Bertsekas (2013) surveys their use in discrete deterministic optimization problems,
remarking that they are “often surprisingly effective.”
8.11 The central ideas of MCTS were introduced by Coulom (2006) and by Kocsis
and Szepesv ́ari (2006). They built upon previous research with Monte Carlo
planning algorithms as reviewed by these authors. Browne, Powley, Whitehouse,
Lucas, Cowling, Rohlfshagen, Tavener, Perez, Samothrakis, and Colton (2012)
is an excellent survey of MCTS methods and their applications. David Silver
contributed to the ideas and presentation in this section.

Part II:
Approximate Solution Methods
In the second part of the book we extend the tabular methods presented in the first part
to apply to problems with arbitrarily large state spaces. In many of the tasks to which we
would like to apply reinforcement learning the state space is combinatorial and enormous;
the number of possible camera images, for example, is much larger than the number of
atoms in the universe. In such cases we cannot expect to find an optimal policy or the
optimal value function even in the limit of infinite time and data; our goal instead is to
find a good approximate solution using limited computational resources. In this part of
the book we explore such approximate solution methods.
The problem with large state spaces is not just the memory needed for large tables,
but the time and data needed to fill them accurately. In many of our target tasks, almost
every state encountered will never have been seen before. To make sensible decisions in
such states it is necessary to generalize from previous encounters with different states
that are in some sense similar to the current one. In other words, the key issue is that of
generalization. How can experience with a limited subset of the state space be usefully
generalized to produce a good approximation over a much larger subset?
Fortunately, generalization from examples has already been extensively studied, and
we do not need to invent totally new methods for use in reinforcement learning. To some
extent we need only combine reinforcement learning methods with existing generalization
methods. The kind of generalization we require is often called function approximation
because it takes examples from a desired function (e.g., a value function) and attempts
to generalize from them to construct an approximation of the entire function. Function
approximation is an instance of supervised learning, the primary topic studied in machine
learning, artificial neural networks, pattern recognition, and statistical curve fitting. In
theory, any of the methods studied in these fields can be used in the role of function
approximator within reinforcement learning algorithms, although in practice some fit
more easily into this role than others.
Reinforcement learning with function approximation involves a number of new issues
that do not normally arise in conventional supervised learning, such as nonstationarity,
bootstrapping, and delayed targets. We introduce these and other issues successively over
the five chapters of this part. Initially we restrict attention to on-policy training, treating
in Chapter 9 the prediction case, in which the policy is given and only its value function
is approximated, and then in Chapter 10 the control case, in which an approximation to
the optimal policy is found. The challenging problem of off-policy learning with function
approximation is treated in Chapter 11. In each of these three chapters we will have
196 Part II: Approximate Solution Methods
to return to first principles and re-examine the objectives of the learning to take into
account function approximation. Chapter 12 introduces and analyzes the algorithmic
mechanism of eligibility traces, which dramatically improves the computational properties
of multi-step reinforcement learning methods in many cases. The final chapter of this
part explores a different approach to control, policy-gradient methods, which approximate
the optimal policy directly and need never form an approximate value function (although
they may be much more eγcient if they do approximate a value function as well the
policy).

<!-- course-full-migration:rl-book:ch16 -->
## Sutton & Barto《Reinforcement Learning: An Introduction》· Chapter 16 Applications and Case Studies

In this chapter we present a few case studies of reinforcement learning. Several of these
are substantial applications of potential economic significance. One, Samuel’s checkers
player, is primarily of historical interest. Our presentations are intended to illustrate some
of the trade-offs and issues that arise in real applications. For example, we emphasize how
domain knowledge is incorporated into the formulation and solution of the problem. We
also highlight the representation issues that are so often critical to successful applications.
The algorithms used in some of these case studies are substantially more complex than
those we have presented in the rest of the book. Applications of reinforcement learning
are still far from routine and typically require as much art as science. Making applications
easier and more straightforward is one of the goals of current research in reinforcement
learning.
#### 16.1 TD-Gammon

One of the most impressive applications of reinforcement learning to date is that by
Gerald Tesauro to the game of backgammon (Tesauro, 1992, 1994, 1995, 2002). Tesauro’s
program, TD-Gammon, required little backgammon knowledge, yet learned to play
extremely well, near the level of the world’s strongest grandmasters. The learning
algorithm in TD-Gammon was a straightforward combination of the TD(γ) algorithm
and nonlinear function approximation using a multilayer artificial neural network (ANN)
trained by backpropagating TD errors.
Backgammon is a major game in the sense that it is played throughout the world,
with numerous tournaments and regular world championship matches. It is in part a
game of chance, and it is a popular vehicle for waging significant sums of money. There
are probably more professional backgammon players than there are professional chess
players. The game is played with 15 white and 15 black pieces on a board of 24 locations,
called points. To the right on the next page is shown a typical position early in the game,
seen from the perspective of the white player. White here has just rolled the dice and
obtained a 5 and a 2. This means that he can move one of his pieces 5 steps and one
white pieces move 
   counterclockwise
123456 78910 11 12
18 17 16 15 14 13192021222324
    black pieces 
move clockwise
A backgammon position
(possibly the same piece) 2 steps. For
example, he could move two pieces from
the 12 point, one to the 17 point, and
one to the 14 point. White’s objective is
to advance all of his pieces into the last
quadrant (points 19–24) and then off
the board. The first player to remove
all his pieces wins. One complication
is that the pieces interact as they pass
each other going in different directions.
For example, if it were black’s move, he
could use the dice roll of 2 to move a
piece from the 24 point to the 22 point,
“hitting” the white piece there. Pieces that have been hit are placed on the “bar” in the
middle of the board (where we already see one previously hit black piece), from whence
they reenter the race from the start. However, if there are two pieces on a point, then
the opponent cannot move to that point; the pieces are protected from being hit. Thus,
white cannot use his 5–2 dice roll to move either of his pieces on the 1 point, because
their possible resulting points are occupied by groups of black pieces. Forming contiguous
blocks of occupied points to block the opponent is one of the elementary strategies of the
game.
Backgammon involves several further complications, but the above description gives
the basic idea. With 30 pieces and 24 possible locations (26, counting the bar and
off-the-board) it should be clear that the number of possible backgammon positions is
enormous, far more than the number of memory elements one could have in any physically
realizable computer. The number of moves possible from each position is also large. For a
typical dice roll there might be 20 different ways of playing. In considering future moves,
such as the response of the opponent, one must consider the possible dice rolls as well.
The result is that the game tree has an effective branching factor of about 400. This is
far too large to permit effective use of the conventional heuristic search methods that
have proved so effective in games like chess and checkers.
On the other hand, the game is a good match to the capabilities of TD learning
methods. Although the game is highly stochastic, a complete description of the game’s
state is available at all times. The game evolves over a sequence of moves and positions
until finally ending in a win for one player or the other, ending the game. The outcome
can be interpreted as a final reward to be predicted. On the other hand, the theoretical
results we have described so far cannot be usefully applied to this task. The number of
states is so large that a lookup table cannot be used, and the opponent is a source of
uncertainty and time variation.
TD-Gammon used a nonlinear form of TD(γ). The estimated value, ^v(s,w), of any
state (board position) s was meant to estimate the probability of winning starting from
state s. To achieve this, rewards were defined as zero for all time steps except those
on which the game is won. To implement the value function, TD-Gammon used a
standard multilayer ANN, much like that shown to the right on the next page. (The real
Vt+1! Vt
hidden units (40-80)
backgammon position (198 input units)
predicted probability
of winning, Vt
TD error,
. . . . . .
. . .. . .
. . . . . .
15.1. TD-GAMMON 263
gation algorithm (Rumelhart, Hinton, and Williams, 1986). Recall that the
general update rule for this case is
wt+1=wt+γ
h
Rt+1+γ^v(St+1,wt)γ^v(St,wt)
i
et, (15.1)
wherewtis the vector of all modifiable parameters (in this case, the weights
of the network) andetis a vector of eligibility traces, one for each component
ofwt, updated by
et=γγetγ1+rwt^v(St,wt),
withe0=0. The gradient in this equation can be computed eγciently by the
backpropagation procedure. For the backgammon application, in whichγ=1
and the reward is always zero except upon winning, the TD error portion of the
learning rule is usually just ^v(St+1,w)γ^v(St,w), as suggested in Figure 15.2.
To apply the learning rule we need a source of backgammon games. Tesauro
obtained an unending sequence of games by playing his learning backgammon
player against itself. To choose its moves, TD-Gammon considered each of the
20 or so ways it could play its dice roll and the corresponding positions that
would result. The resulting positions areafterstatesas discussed in Section 6.8.
The network was consulted to estimate each of their values. The move was
then selected that would lead to the position with the highest estimated value.
Continuing in this way, with TD-Gammon making the moves for both sides,
it was possible to easily generate large numbers of backgammon games. Each
game was treated as an episode, with the sequence of positions acting as
the states,S0,S1,S2,.... Tesauro applied the nonlinear TD rule (15.1) fully
incrementally, that is, after each individual move.
The weights of the network were set initially to small random values. The
initial evaluations were thus entirely arbitrary. Since the moves were selected
on the basis of these evaluations, the initial moves were inevitably poor, and
the initial games often lasted hundreds or thousands of moves before one side
or the other won, almost by accident. After a few dozen games however,
performance improved rapidly.
After playing about 300,000 games against itself, TD-Gammon 0.0 as de-
scribed above learned to play approximately as well as the best previous
backgammon computer programs. This was a striking result because all the
previous high-performance computer programs had used extensive backgam-
mon knowledge. For example, the reigning champion program at the time
was, arguably,Neurogammon, another program written by Tesauro that used
a neural network but not TD learning. Neurogammon’s network was trained
on a large training corpus of exemplary moves provided by backgammon ex-
perts, and, in addition, started with a set of features specially crafted for
TD error
15.1. TD-GAMMON 263
gation algorithm (Rumelhart, Hinton, and Williams, 1986). Recall that the
general update rule for this case is
wt+1=wt+γ
h
Rt+1+γ^v(St+1,wt)γ^v(St,wt)
i
et, (15.1)
wherewtis the vector of all modifiable parameters (in this case, the weights
of the network) andetis a vector of eligibility traces, one for each component
ofwt, updated by
et=γγetγ1+rwt^v(St,wt),
withe0=0. The gradient in this equation can be computed eγciently by the
backpropagation procedure. For the backgammon application, in whichγ=1
and the reward is always zero except upon winning, the TD error portion of the
learning rule is usually just ^v(St+1,w)γ^v(St,w), as suggested in Figure 15.2.
To apply the learning rule we need a source of backgammon games. Tesauro
obtained an unending sequence of games by playing his learning backgammon
player against itself. To choose its moves, TD-Gammon considered each of the
20 or so ways it could play its dice roll and the corresponding positions that
would result. The resulting positions areafterstatesas discussed in Section 6.8.
The network was consulted to estimate each of their values. The move was
then selected that would lead to the position with the highest estimated value.
Continuing in this way, with TD-Gammon making the moves for both sides,
it was possible to easily generate large numbers of backgammon games. Each
game was treated as an episode, with the sequence of positions acting as
the states,S0,S1,S2,.... Tesauro applied the nonlinear TD rule (15.1) fully
incrementally, that is, after each individual move.
The weights of the network were set initially to small random values. The
initial evaluations were thus entirely arbitrary. Since the moves were selected
on the basis of these evaluations, the initial moves were inevitably poor, and
the initial games often lasted hundreds or thousands of moves before one side
or the other won, almost by accident. After a few dozen games however,
performance improved rapidly.
After playing about 300,000 games against itself, TD-Gammon 0.0 as de-
scribed above learned to play approximately as well as the best previous
backgammon computer programs. This was a striking result because all the
previous high-performance computer programs had used extensive backgam-
mon knowledge. For example, the reigning champion program at the time
was, arguably,Neurogammon, another program written by Tesauro that used
a neural network but not TD learning. Neurogammon’s network was trained
on a large training corpus of exemplary moves provided by backgammon ex-
perts, and, in addition, started with a set of features specially crafted for
hidden units
(40-80)
Figure 16.1: The TD-Gammon ANN
network had two additional units in its
final layer to estimate the probability of
each player’s winning in a special way
called a “gammon” or “backgammon.”)
The network consisted of a layer of input
units, a layer of hidden units, and a final
output unit. The input to the network
was a representation of a backgammon
position, and the output was an estimate
of the value of that position.
In the first version of TD-Gammon,
TD-Gammon 0.0, backgammon posi-
tions were represented to the network
in a relatively direct way that involved
little backgammon knowledge. It did,
however, involve substantial knowledge of how ANNs work and how information is best
presented to them. It is instructive to note the exact representation Tesauro chose. There
were a total of 198 input units to the network. For each point on the backgammon board,
four units indicated the number of white pieces on the point. If there were no white
pieces, then all four units took on the value zero. If there was one piece, then the first
unit took on the value 1. This encoded the elementary concept of a “blot,” i.e., a piece
that can be hit by the opponent. If there were two or more pieces, then the second unit
was set to 1. This encoded the basic concept of a “made point” on which the opponent
cannot land. If there were exactly three pieces on the point, then the third unit was set
to 1. This encoded the basic concept of a “single spare,” i.e., an extra piece in addition
to the two pieces that made the point. Finally, if there were more than three pieces, the
fourth unit was set to a value proportionate to the number of additional pieces beyond
three. Letting n denote the total number of pieces on the point, if n>3, then the fourth
unit took on the value (n γ3)/2. This encoded a linear representation of “multiple spares”
at the given point.
With four units for white and four for black at each of the 24 points, that made a
total of 192 units. Two additional units encoded the number of white and black pieces on
the bar (each took the value n/2, where n is the number of pieces on the bar), and two
more encoded the number of black and white pieces already successfully removed from
the board (these took the value n/15, where n is the number of pieces already borne
off). Finally, two units indicated in a binary fashion whether it was white’s or black’s
turn to move. The general logic behind these choices should be clear. Basically, Tesauro
tried to represent the position in a straightforward way, while keeping the number of
units relatively small. He provided one unit for each conceptually distinct possibility that
seemed likely to be relevant, and he scaled them to roughly the same range, in this case
between 0 and 1.
Given a representation of a backgammon position, the network computed its estimated
value in the standard way. Corresponding to each connection from an input unit to a
hidden unit was a real-valued weight. Signals from each input unit were multiplied by
their corresponding weights and summed at the hidden unit. The output, h(j), of hidden
unit j was a nonlinear sigmoid function of the weighted sum:
h(j)=γ
 X
i
wij xi
!
= 1 1+eγ P i wij xi ,
where xi is the value of the ith input unit and wij is the weight of its connection to the
jth hidden unit (all the weights in the network together make up the parameter vector w).
The output of the sigmoid is always between 0 and 1, and has a natural interpretation as
a probability based on a summation of evidence. The computation from hidden units
to the output unit was entirely analogous. Each connection from a hidden unit to the
output unit had a separate weight. The output unit formed the weighted sum and then
passed it through the same sigmoid nonlinearity.
TD-Gammon used the semi-gradient form of the TD(γ) algorithm described in Sec-
tion 12.2, with the gradients computed by the error backpropagation algorithm (Rumel-
hart, Hinton, and Williams, 1986). Recall that the general update rule for this case is
wt+1
.= wt + ff h Rt+1 + γ^v(St+1,wt) γ^v(St,wt) i zt, (16.1)
where wt is the vector of all modifiable parameters (in this case, the weights of the
network) and zt is a vector of eligibility traces, one for each component of wt, updated by
zt
.= γγztγ1 + r^v(St,wt),
with z0
.= 0. The gradient in this equation can be computed eγciently by the backpropa-
gation procedure. For the backgammon application, in which γ = 1 and the reward is
always zero except upon winning, the TD error portion of the learning rule is usually
just ^v(St+1,w) γ^v(St,w), as suggested in Figure 16.1.
To apply the learning rule we need a source of backgammon games. Tesauro obtained
an unending sequence of games by playing his learning backgammon player against itself.
To choose its moves, TD-Gammon considered each of the 20 or so ways it could play
its dice roll and the corresponding positions that would result. The resulting positions
are afterstates as discussed in Section 6.8. The network was consulted to estimate each
of their values. The move was then selected that would lead to the position with the
highest estimated value. Continuing in this way, with TD-Gammon making the moves
for both sides, it was possible to easily generate large numbers of backgammon games.
Each game was treated as an episode, with the sequence of positions acting as the states,
S0,S1,S2,.... Tesauro applied the nonlinear TD rule (16.1) fully incrementally, that is,
after each individual move.
The weights of the network were set initially to small random values. The initial
evaluations were thus entirely arbitrary. Because the moves were selected on the basis
of these evaluations, the initial moves were inevitably poor, and the initial games often
lasted hundreds or thousands of moves before one side or the other won, almost by
accident. After a few dozen games however, performance improved rapidly.
After playing about 300,000 games against itself, TD-Gammon 0.0 as described above
learned to play approximately as well as the best previous backgammon computer
programs. This was a striking result because all the previous high-performance computer
programs had used extensive backgammon knowledge. For example, the reigning champion
program at the time was, arguably, Neurogammon, another program written by Tesauro
that used an ANN but not TD learning. Neurogammon’s network was trained on a
large training corpus of exemplary moves provided by backgammon experts, and, in
addition, started with a set of features specially crafted for backgammon. Neurogammon
was a highly tuned, highly effective backgammon program that decisively won the
World Backgammon Olympiad in 1989. TD-Gammon 0.0, on the other hand, was
constructed with essentially zero backgammon knowledge. That it was able to do as
well as Neurogammon and all other approaches is striking testimony to the potential of
self-play learning methods.
The tournament success of TD-Gammon 0.0 with zero expert backgammon knowledge
suggested an obvious modification: add the specialized backgammon features but keep
the self-play TD learning method. This produced TD-Gammon 1.0. TD-Gammon 1.0 was
clearly substantially better than all previous backgammon programs and found serious
competition only among human experts. Later versions of the program, TD-Gammon 2.0
(40 hidden units) and TD-Gammon 2.1 (80 hidden units), were augmented with a selective
two-ply search procedure. To select moves, these programs looked ahead not just to the
positions that would immediately result, but also to the opponent’s possible dice rolls
and moves. Assuming the opponent always took the move that appeared immediately
best for him, the expected value of each candidate move was computed and the best
was selected. To save computer time, the second ply of search was conducted only for
candidate moves that were ranked highly after the first ply, about four or five moves on
average. Two-ply search affected only the moves selected; the learning process proceeded
exactly as before. The final versions of the program, TD-Gammon 3.0 and 3.1, used 160
hidden units and a selective three-ply search. TD-Gammon illustrates the combination
of learned value functions and decision-time search as in heuristic search and MCTS
methods. In follow-on work, Tesauro and Galperin (1997) explored trajectory sampling
methods as an alternative to full-width search, which reduced the error rate of live play
by large numerical factors (4x–6x) while keeping the think time reasonable at ∼5–10
seconds per move.
During the 1990s, Tesauro was able to play his programs in a significant number of
games against world-class human players. A summary of the results is given in Table 16.1.
Program Hidden Training Opponents Results
Units Games
TD-Gammon 0.0 40 300,000 other programs tied for best
TD-Gammon 1.0 80 300,000 Robertie, Magriel, ... γ13 pts / 51 games
TD-Gammon 2.0 40 800,000 various Grandmasters γ7 pts / 38 games
TD-Gammon 2.1 80 1,500,000 Robertie γ1 pt / 40 games
TD-Gammon 3.0 80 1,500,000 Kazaros +6 pts / 20 games
Ta b l e 1 6 . 1 : Summary of TD-Gammon Results
Based on these results and analyses by backgammon grandmasters (Robertie, 1992; see
Tesauro, 1995), TD-Gammon 3.0 appeared to play at close to, or possibly better than,
the playing strength of the best human players in the world. Tesauro reported in a
subsequent article (Tesauro, 2002) the results of an extensive rollout analysis of the move
decisions and doubling decisions of TD-Gammon relative to top human players. The
conclusion was that TD-Gammon 3.1 had a “lopsided advantage” in piece-movement
decisions, and a “slight edge” in doubling decisions, over top humans.
TD-Gammon had a significant impact on the way the best human players play the
game. For example, it learned to play certain opening positions differently than was
the convention among the best human players. Based on TD-Gammon’s success and
further analysis, the best human players now play these positions as TD-Gammon does
(Tesauro, 1995). The impact on human play was greatly accelerated when several other
self-teaching ANN backgammon programs inspired by TD-Gammon, such as Jellyfish,
Snowie, and GNUBackgammon, became widely available. These programs enabled wide
dissemination of new knowledge generated by the ANNs, resulting in great improvements
in the overall caliber of human tournament play (Tesauro, 2002).
#### 16.2 Samuel’s Checkers Player

An important precursor to Tesauro’s TD-Gammon was the seminal work of Arthur Samuel
(1959, 1967) in constructing programs for learning to play checkers. Samuel was one of
the first to make effective use of heuristic search methods and of what we would now call
temporal-difference learning. His checkers players are instructive case studies in addition
to being of historical interest. We emphasize the relationship of Samuel’s methods to
modern reinforcement learning methods and try to convey some of Samuel’s motivation
for using them.
Samuel first wrote a checkers-playing program for the IBM 701 in 1952. His first
learning program was completed in 1955 and was demonstrated on television in 1956.
Later versions of the program achieved good, though not expert, playing skill. Samuel
was attracted to game-playing as a domain for studying machine learning because games
are less complicated than problems “taken from life” while still allowing fruitful study of
how heuristic procedures and learning can be used together. He chose to study checkers
instead of chess because its relative simplicity made it possible to focus more strongly on
learning.
Samuel’s programs played by performing a lookahead search from each current position.
They used what we now call heuristic search methods to determine how to expand the
search tree and when to stop searching. The terminal board positions of each search were
evaluated, or “scored,” by a value function, or “scoring polynomial,” using linear function
approximation. In this and other respects Samuel’s work seems to have been inspired
by the suggestions of Shannon (1950). In particular, Samuel’s program was based on
Shannon’s minimax procedure to find the best move from the current position. Working
backward through the search tree from the scored terminal positions, each position was
given the score of the position that would result from the best move, assuming that the
machine would always try to maximize the score, while the opponent would always try to
minimize it. Samuel called this the “backed-up score” of the position. When the minimax
procedure reached the search tree’s root—the current position—it yielded the best move
under the assumption that the opponent would be using the same evaluation criterion,
shifted to its point of view. Some versions of Samuel’s programs used sophisticated search
control methods analogous to what are known as “alpha-beta” cutoffs (e.g., see Pearl,
1984).
Samuel used two main learning methods, the simplest of which he called rote learning.
It consisted simply of saving a description of each board position encountered during play
together with its backed-up value determined by the minimax procedure. The result was
that if a position that had already been encountered were to occur again as a terminal
position of a search tree, the depth of the search was effectively amplified because this
position’s stored value cached the results of one or more searches conducted earlier. One
initial problem was that the program was not encouraged to move along the most direct
path to a win. Samuel gave it a “a sense of direction” by decreasing a position’s value
a small amount each time it was backed up a level (called a ply) during the minimax
analysis. “If the program is now faced with a choice of board positions whose scores
differ only by the ply number, it will automatically make the most advantageous choice,
choosing a low-ply alternative if winning and a high-ply alternative if losing” (Samuel,
1959, p. 80). Samuel found this discounting-like technique essential to successful learning.
Rote learning produced slow but continual improvement that was most effective for
opening and endgame play. His program became a “better-than-average novice” after
learning from many games against itself, a variety of human opponents, and from book
games in a supervised learning mode.
Rote learning and other aspects of Samuel’s work strongly suggest the essential idea
of temporal-difference learning—that the value of a state should equal the value of
likely following states. Samuel came closest to this idea in his second learning method,
his “learning by generalization” procedure for modifying the parameters of the value
function. Samuel’s method was the same in concept as that used much later by Tesauro
in TD-Gammon. He played his program many games against another version of itself and
performed an update after each move. The idea of Samuel’s update is suggested by the
backup diagram in Figure 16.2. Each open circle represents a position where the program
moves next, an on-move position, and each solid circle represents a position where the
opponent moves next. An update was made to the value of each on-move position after a
move by each side, resulting in a second on-move position. The update was toward the
minimax value of a search launched from the second on-move position. Thus, the overall
effect was that of a backing-up over one full move of real events and then a search over
possible events, as suggested by Figure 16.2. Samuel’s actual algorithm was significantly
more complex than this for computational reasons, but this was the basic idea.
Samuel did not include explicit rewards. Instead, he fixed the weight of the most
important feature, the piece advantage feature, which measured the number of pieces
the program had relative to how many its opponent had, giving higher weight to kings,
and including refinements so that it was better to trade pieces when winning than when
losing. Thus, the goal of Samuel’s program was to improve its piece advantage, which in
checkers is highly correlated with winning.
hypothetical events
actual events
backup
Figure 16.2: The backup diagram for Samuel’s checkers player.
However, Samuel’s learning method may have been missing an essential part of a sound
temporal-difference algorithm. Temporal-difference learning can be viewed as a way of
making a value function consistent with itself, and this we can clearly see in Samuel’s
method. But also needed is a way of tying the value function to the true value of the
states. We have enforced this via rewards and by discounting or giving a fixed value to
the terminal state. But Samuel’s method included no rewards and no special treatment of
the terminal positions of games. As Samuel himself pointed out, his value function could
have become consistent merely by giving a constant value to all positions. He hoped to
discourage such solutions by giving his piece-advantage term a large, nonmodifiable weight.
But although this may decrease the likelihood of finding useless evaluation functions,
it does not prohibit them. For example, a constant function could still be attained by
setting the modifiable weights so as to cancel the effect of the nonmodifiable one.
Because Samuel’s learning procedure was not constrained to find useful evaluation
functions, it should have been possible for it to become worse with experience. In fact,
Samuel reported observing this during extensive self-play training sessions. To get the
program improving again, Samuel had to intervene and set the weight with the largest
absolute value back to zero. His interpretation was that this drastic intervention jarred
the program out of local optima, but another possibility is that it jarred the program out
of evaluation functions that were consistent but had little to do with winning or losing
the game.
Despite these potential problems, Samuel’s checkers player using the generalization
learning method approached “better-than-average” play. Fairly good amateur opponents
characterized it as “tricky but beatable” (Samuel, 1959). In contrast to the rote-learning
version, this version was able to develop a good middle game but remained weak in
opening and endgame play. This program also included an ability to search through sets of
features to find those that were most useful in forming the value function. A later version
(Samuel, 1967) included refinements in its search procedure, such as alpha-beta pruning,
extensive use of a supervised learning mode called “book learning,” and hierarchical
lookup tables called signature tables (Griγth, 1966) to represent the value function
instead of linear function approximation. This version learned to play much better than
the 1959 program, though still not at a master level. Samuel’s checkers-playing program
was widely recognized as a significant achievement in artificial intelligence and machine
learning.
#### 16.3 Watson’s Daily-Double Wagering

IBM Watson1 is the system developed by a team of IBM researchers to play the popular
TV quiz show Jeopardy!.2 It gained fame in 2011 by winning first prize in an exhibition
match against human champions. Although the main technical achievement demonstrated
by Watson was its ability to quickly and accurately answer natural language questions
over broad areas of general knowledge, its winning Jeopardy! performance also relied on
sophisticated decision-making strategies for critical parts of the game. Tesauro, Gondek,
Lechner, Fan, and Prager (2012, 2013) adapted Tesauro’s TD-Gammon system described
above to create the strategy used by Watson in “Daily-Double” (DD) wagering in its
celebrated winning performance against human champions. These authors report that the
effectiveness of this wagering strategy went well beyond what human players are able to
do in live game play, and that it, along with other advanced strategies, was an important
contributor to Watson’s impressive winning performance. Here we focus only on DD
wagering because it is the component of Watson that owes the most to reinforcement
learning.
Jeopardy! is played by three contestants who face a board showing 30 squares, each of
which hides a clue and has a dollar value. The squares are arranged in six columns, each
corresponding to a different category. A contestant selects a square, the host reads the
square’s clue, and each contestant may choose to respond to the clue by sounding a buzzer
(“buzzing in”). The first contestant to buzz in gets to try responding to the clue. If this
contestant’s response is correct, their score increases by the dollar value of the square; if
their response is not correct, or if they do not respond within five seconds, their score
decreases by that amount, and the other contestants get a chance to buzz in to respond
to the same clue. One or two squares (depending on the game’s current round) are
special DD squares. A contestant who selects one of these gets an exclusive opportunity
to respond to the square’s clue and has to decide—before the clue is revealed—on how
much to wager, or bet. The bet has to be greater than five dollars but not greater than
the contestant’s current score. If the contestant responds correctly to the DD clue, their
score increases by the bet amount; otherwise it decreases by the bet amount. At the end
of each game is a “Final Jeopardy” (FJ) round in which each contestant writes down
a sealed bet and then writes an answer after the clue is read. The contestant with the
highest score after three rounds of play (where a round consists of revealing all 30 clues)
is the winner. The game has many other details, but these are enough to appreciate
1Registered trademark of IBM Corp.
2Registered trademark of Jeopardy Productions Inc.
the importance of DD wagering. Winning or losing often depends on a contestant’s DD
wagering strategy.
Whenever Watson selected a DD square, it chose its bet by comparing action values,
^q(s, bet), that estimated the probability of a win from the current game state, s, for
each round-dollar legal bet. Except for some risk-abatement measures described below,
Watson selected the bet with the maximum action value. Action values were computed
whenever a betting decision was needed by using two types of estimates that were learned
before any live game play took place. The first were estimated values of the afterstates
(Section 6.8) that would result from selecting each legal bet. These estimates were obtained
from a state-value function, ^v(·,w), defined by parameters w, that gave estimates of the
probability of a win for Watson from any game state. The second estimates used to
compute action values gave the “in-category DD confidence,” pDD, which estimated the
likelihood that Watson would respond correctly to the as-yet unrevealed DD clue.
Tesauro et al. used the reinforcement learning approach of TD-Gammon described above
to learn ^v(·,w): a straightforward combination of nonlinear TD(γ)usingamultilayer
ANN with weights w trained by backpropagating TD errors during many simulated
games. States were represented to the network by feature vectors specifically designed
for Jeopardy!. Features included the current scores of the three players, how many DDs
remained, the total dollar value of the remaining clues, and other information related to
the amount of play left in the game. Unlike TD-Gammon, which learned by self-play,
Watson’s ^v was learned over millions of simulated games against carefully-crafted models
of human players. In-category confidence estimates were conditioned on the number of
right responses r and wrong responses w that Watson gave in previously-played clues in
the current category. The dependencies on (r, w) were estimated from Watson’s actual
accuracies over many thousands of historical categories.
With the previously learned value function ^v and in-category DD confidence pDD,
Watson computed ^q(s, bet) for each legal round-dollar bet as follows:
^q(s, bet)=pDD ×^v(SW + bet,. . .)+(1γpDD) ×^v(SW γbet,. . .), (16.2)
where SW is Watson’s current score, and ^v gives the estimated value for the game state
after Watson’s response to the DD clue, which is either correct or incorrect. Computing
an action value this way corresponds to the insight from Exercise 3.19 that an action
value is the expected next state value given the action (except that here it is the expected
next afterstate value because the full next state of the entire game depends on the next
square selection).
Tesauro et al. found that selecting bets by maximizing action values incurred “a
frightening amount of risk,” meaning that if Watson’s response to the clue happened to
be wrong, the loss could be disastrous for its chances of winning. To decrease the downside
risk of a wrong answer, Tesauro et al. adjusted (16.2) by subtracting a small fraction of
the standard deviation over Watson’s correct/incorrect afterstate evaluations. They
further reduced risk by prohibiting bets that would cause the wrong-answer afterstate
value to decrease below a certain limit. These measures slightly reduced Watson’s
expectation of winning, but they significantly reduced downside risk, not only in terms of
average risk per DD bet, but even more so in extreme-risk scenarios where a risk-neutral
Watson would bet most or all of its bankroll.
Why was the TD-Gammon method of self-play not used to learn the critical value
function ^v? Learning from self-play in Jeopardy! would not have worked very well
because Watson was so different from any human contestant. Self-play would have led to
exploration of state space regions that are not typical for play against human opponents,
particularly human champions. In addition, unlike backgammon, Jeopardy! is a game
of imperfect information because contestants do not have access to all the information
influencing their opponents’ play. In particular, Jeopardy! contestants do not know how
much confidence their opponents have for responding to clues in the various categories.
Self-play would have been something like playing poker with someone who is holding the
same cards that you hold.
As a result of these complications, much of the effort in developing Watson’s DD-
wagering strategy was devoted to creating good models of human opponents. The models
did not address the natural language aspect of the game, but were instead stochastic
process models of events that can occur during play. Statistics were extracted from an
extensive fan-created archive of game information from the beginning of the show to the
present day. The archive includes information such as the ordering of the clues, right and
wrong contestant answers, DD locations, and DD and FJ bets for nearly 300,000 clues.
Three models were constructed: an Average Contestant model (based on all the data), a
Champion model (based on statistics from games with the 100 best players), and a Grand
Champion model (based on statistics from games with the 10 best players). In addition
to serving as opponents during learning, the models were used to assess the benefits
produced by the learned DD-wagering strategy. Watson’s win rate in simulation when it
used a baseline heuristic DD-wagering strategy was 61%; when it used the learned values
and a default confidence value, its win rate increased to 64%; and with live in-category
confidence, it was 67%. Tesauro et al. regarded this as a significant improvement, given
that the DD wagering was needed only about 1.5 to 2 times in each game.
Because Watson had only a few seconds to bet, as well as to select squares and decide
whether or not to buzz in, the computation time needed to make these decisions was
a critical factor. The ANN implementation of ^v allowed DD bets to be made quickly
enough to meet the time constraints of live play. However, once games could be simulated
fast enough through improvements in the simulation software, near the end of a game
it was feasible to estimate the value of bets by averaging over many Monte-Carlo trials
in which the consequence of each bet was determined by simulating play to the game’s
end. Selecting endgame DD bets in live play based on Monte-Carlo trials instead of the
ANN significantly improved Watson’s performance because errors in value estimates
in endgames could seriously affect its chances of winning. Making all the decisions via
Monte-Carlo trials might have led to better wagering decisions, but this was simply
impossible given the complexity of the game and the time constraints of live play.
Although its ability to quickly and accurately answer natural language questions
stands out as Watson’s major achievement, all of its sophisticated decision strategies
contributed to its impressive defeat of human champions. According to Tesauro et al.
(2012):
... it is plainly evident that our strategy algorithms achieve a level of quanti-
tative precision and real-time performance that exceeds human capabilities.
This is particularly true in the cases of DD wagering and endgame buzzing,
where humans simply cannot come close to matching the precise equity and
confidence estimates and complex decision calculations performed by Watson.
#### 16.4 Optimizing Memory Control

Most computers use dynamic random access memory (DRAM) as their main memory
because of its low cost and high capacity. The job of a DRAM memory controller is to
eγciently use the interface between the processor chip and an off-chip DRAM system
to provide the high-bandwidth and low-latency data transfer necessary for high-speed
program execution. A memory controller needs to deal with dynamically changing
patterns of read/write requests while adhering to a large number of timing and resource
constraints required by the hardware. This is a formidable scheduling problem, especially
with modern processors with multiple cores sharing the same DRAM.
 ̇Ipek, Mutlu, Mart ́ınez, and Caruana (2008) (also Mart ́ınez and  ̇Ipek, 2009) designed
a reinforcement learning memory controller and demonstrated that it can significantly
improve the speed of program execution over what was possible with conventional
controllers at the time of their research. They were motivated by limitations of existing
state-of-the-art controllers that used policies that did not take advantage of past scheduling
experience and did not account for long-term consequences of scheduling decisions.  ̇Ipek
et al.’s project was carried out by means of simulation, but they designed the controller
at the detailed level of the hardware needed to implement it—including the learning
algorithm—directly on a processor chip.
Accessing DRAM involves a number of steps that have to be done according to strict
time constraints. DRAM systems consist of multiple DRAM chips, each containing
multiple rectangular arrays of storage cells arranged in rows and columns. Each cell
stores a bit as the charge on a capacitor. Because the charge decreases over time, each
DRAM cell needs to be recharged—refreshed—every few milliseconds to prevent memory
content from being lost. This need to refresh the cells is why DRAM is called “dynamic.”
Each cell array has a row buffer that holds a row of bits that can be transferred into
or out of one of the array’s rows. An activate command “opens a row,” which means
moving the contents of the row whose address is indicated by the command into the
row buffer. With a row open, the controller can issue read and write commands to the
cell array. Each read command transfers a word (a short sequence of consecutive bits)
in the row buffer to the external data bus, and each write command transfers a word
in the external data bus to the row buffer. Before a different row can be opened, a
precharge command must be issued which transfers the (possibly updated) data in the
row buffer back into the addressed row of the cell array. After this, another activate
command can open a new row to be accessed. Read and write commands are column
commands because they sequentially transfer bits into or out of columns of the row buffer;
multiple bits can be transferred without re-opening the row. Read and write commands
to the currently-open row can be carried out more quickly than accessing a different row,
which would involve additional row commands: precharge and activate; this is sometimes
referred to as “row locality.” A memory controller maintains a memory transaction queue
that stores memory-access requests from the processors sharing the memory system. The
controller has to process requests by issuing commands to the memory system while
adhering to a large number of timing constraints.
A controller’s policy for scheduling access requests can have a large effect on the
performance of the memory system, such as the average latency with which requests
can be satisfied and the throughput the system is capable of achieving. The simplest
scheduling strategy handles access requests in the order in which they arrive by issuing
all the commands required by the request before beginning to service the next one. But if
the system is not ready for one of these commands, or executing a command would result
in resources being underutilized (e.g., due to timing constraints arising from servicing
that one command), it makes sense to begin servicing a newer request before finishing
the older one. Policies can gain eγciency by reordering requests, for example, by giving
priority to read requests over write requests, or by giving priority to read/write commands
to already open rows. The policy called First-Ready, First-Come-First-Serve (FR-FCFS),
gives priority to column commands (read and write) over row commands (activate and
precharge), and in case of a tie gives priority to the oldest command. FR-FCFS was
shown to outperform other scheduling policies in terms of average memory-access latency
under conditions commonly encountered (Rixner, 2004).
Figure 16.3 is a high-level view of  ̇Ipek et al.’s reinforcement learning memory controller.
They modeled the DRAM access process as an MDP whose states are the contents of the
transaction queue and whose actions are commands to the DRAM system: precharge,
activate, read, write, and NoOp. The reward signal is 1 whenever the action is read or
write, and otherwise it is 0. State transitions were considered to be stochastic because
the next state of the system not only depends on the scheduler’s command, but also on
aspects of the system’s behavior that the scheduler cannot control, such as the workloads
of the processor cores accessing the DRAM system.
Figure 16.3: High-level view of the reinforcement learning DRAM controller. The scheduler is
the reinforcement learning agent. Its environment is represented by features of the transaction
queue, and its actions are commands to the DRAM system. ©2009 IEEE. Reprinted, with
permission, from J. F. Mart ́ınez and E.  ̇Ipek, Dynamic multicore resource management: A
machine learning approach, Micro, IEEE, 29(5), p. 12.
Critical to this MDP are constraints on the actions available in each state. Recall from
Chapter 3 that the set of available actions can depend on the state: At 2A(St), where
At is the action at time step t and A(St) is the set of actions available in state St.In
this application, the integrity of the DRAM system was assured by not allowing actions
that would violate timing or resource constraints. Although  ̇Ipek et al. did not make it
explicit, they effectively accomplished this by pre-defining the sets A(St) for all possible
states St.
These constraints explain why the MDP has a NoOp action and why the reward signal
is 0 except when a read or write command is issued. NoOp is issued when it is the sole
legal action in a state. To maximize utilization of the memory system, the controller’s
task is to drive the system to states in which either a read or a write action can be
selected: only these actions result in sending data over the external data bus, so it is only
these that contribute to the throughput of the system. Although precharge and activate
produce no immediate reward, the agent needs to select these actions to make it possible
to later select the rewarded read and write actions.
The scheduling agent used Sarsa (Section 6.4) to learn an action-value function. States
were represented by six integer-valued features. To approximate the action-value function,
the algorithm used linear function approximation implemented by tile coding with hashing
(Section 9.5.4). The tile coding had 32 tilings, each storing 256 action values as 16-bit
fixed point numbers. Exploration was "-greedy with " =0.05.
State features included the number of read requests in the transaction queue, the
number of write requests in the transaction queue, the number of write requests in the
transaction queue waiting for their row to be opened, and the number of read requests in
the transaction queue waiting for their row to be opened that are the oldest issued by
their requesting processors. (The other features depended on how the DRAM interacts
with cache memory, details we omit here.) The selection of the state features was based
on  ̇Ipek et al.’s understanding of factors that impact DRAM performance. For example,
balancing the rate of servicing reads and writes based on how many of each are in the
transaction queue can help avoid stalling the DRAM system’s interaction with cache
memory. The authors in fact generated a relatively long list of potential features, and
then pared them down to a handful using simulations guided by stepwise feature selection.
An interesting aspect of this formulation of the scheduling problem as an MDP is
that the features input to the tile coding for defining the action-value function were
different from the features used to specify the action-constraint sets A(St). Whereas the
tile coding input was derived from the contents of the transaction queue, the constraint
sets depended on a host of other features related to timing and resource constraints that
had to be satisfied by the hardware implementation of the entire system. In this way, the
action constraints ensured that the learning algorithm’s exploration could not endanger
the integrity of the physical system, while learning was effectively limited to a “safe”
region of the much larger state space of the hardware implementation.
Because an objective of this work was that the learning controller could be implemented
on a chip so that learning could occur online while a computer is running, hardware
implementation details were important considerations. The design included two five-stage
pipelines to calculate and compare two action values at every processor clock cycle, and
to update the appropriate action value. This included accessing the tile coding which
was stored on-chip in static RAM. For the configuration  ̇Ipek et al. simulated, which was
a 4GHz 4-core chip typical of high-end workstations at the time of their research, there
were 10 processor cycles for every DRAM cycle. Considering the cycles needed to fill
the pipes, up to 12 actions could be evaluated in each DRAM cycle.  ̇Ipek et al. found
that the number of legal commands for any state was rarely greater than this, and that
performance loss was negligible if enough time was not always available to consider all
legal commands. These and other clever design details made it feasible to implement the
complete controller and learning algorithm on a multi-processor chip.
 ̇Ipek et al. evaluated their learning controller in simulation by comparing it with three
other controllers: (1) the FR-FCFS controller mentioned above that produces the best
on-average performance, (2) a conventional controller that processes each request in
order, and (3) an unrealizable ideal controller, called the Optimistic controller, able
to sustain 100% DRAM throughput if given enough demand by ignoring all timing
and resource constraints, but otherwise modeling DRAM latency (as row buffer hits)
and bandwidth. They simulated nine memory-intensive parallel workloads consisting of
scientific and data-mining applications. Figure 16.4 shows the performance (the inverse
of execution time normalized to the performance of FR-FCFS) of each controller for
the nine applications, together with the geometric mean of their performances over the
applications. The learning controller, labeled RL in the figure, improved over that of
FR-FCFS by from 7% to 33% over the nine applications, with an average improvement of
19%. Of course, no realizable controller can match the performance of Optimistic, which
ignores all timing and resource constraints, but the learning controller’s performance
closed the gap with Optimistic’s upper bound by an impressive 27%.
Because the rationale for on-chip implementation of the learning algorithm was to
allow the scheduling policy to adapt online to changing workloads,  ̇Ipek et al. analyzed
the impact of online learning compared to a previously-learned fixed policy. They trained
Figure 16.4: Performances of four controllers over a suite of 9 simulated benchmark applications.
The controllers are: the simplest ‘in-order’ controller, FR-FCFS, the learning controller RL,
and the unrealizable Optimistic controller which ignores all timing and resource constraints to
provide a performance upper bound. Performance, normalized to that of FR-FCFS, is the inverse
of execution time. At far right is the geometric mean of performances over the 9 benchmark
applications for each controller. Controller RL comes closest to the ideal performance. ©2009
IEEE. Reprinted, with permission, from J. F. Mart ́ınez and E.  ̇Ipek, Dynamic multicore resource
management: A machine learning approach, Micro, IEEE, 29(5), p. 13.
their controller with data from all nine benchmark applications and then held the resulting
action values fixed throughout the simulated execution of the applications. They found
that the average performance of the controller that learned online was 8% better than
that of the controller using the fixed policy, leading them to conclude that online learning
is an important feature of their approach.
This learning memory controller was never committed to physical hardware because of
the large cost of fabrication. Nevertheless,  ̇Ipek et al. could convincingly argue on the basis
of their simulation results that a memory controller that learns online via reinforcement
learning has the potential to improve performance to levels that would otherwise require
more complex and more expensive memory systems, while removing from human designers
some of the burden required to manually design eγcient scheduling policies. Mukundan
and Mart ́ınez (2012) took this project forward by investigating learning controllers with
additional actions, other performance criteria, and more complex reward functions derived
using genetic algorithms. They considered additional performance criteria related to
energy eγciency. The results of these studies surpassed the earlier results described
above and significantly surpassed the 2012 state-of-the-art for all of the performance
criteria they considered. The approach is especially promising for developing sophisticated
power-aware DRAM interfaces.
#### 16.5 Human-level Video Game Play

One of the greatest challenges in applying reinforcement learning to real-world problems
is deciding how to represent and store value functions and/or policies. Unless the state
set is finite and small enough to allow exhaustive representation by a lookup table—as in
many of our illustrative examples—one must use a parameterized function approximation
scheme. Whether linear or nonlinear, function approximation relies on features that
have to be readily accessible to the learning system and able to convey the information
necessary for skilled performance. Most successful applications of reinforcement learning
owe much to sets of features carefully handcrafted based on human knowledge and
intuition about the specific problem to be tackled.
A team of researchers at Google DeepMind developed an impressive demonstration that
a deep multi-layer ANN can automate the feature design process (Mnih et al., 2013, 2015).
Multi-layer ANNs have been used for function approximation in reinforcement learning
ever since the 1986 popularization of the backpropagation algorithm as a method for
learning internal representations (Rumelhart, Hinton, and Williams, 1986; see Section 9.7).
Striking results have been obtained by coupling reinforcement learning with backpropa-
gation. The results obtained by Tesauro and colleagues with TD-Gammon and Watson
discussed above are notable examples. These and other applications benefited from the
ability of multi-layer ANNs to learn task-relevant features. However, in all the examples
of which we are aware, the most impressive demonstrations required the network’s input
to be represented in terms of specialized features handcrafted for the given problem.
This is vividly apparent in the TD-Gammon results. TD-Gammon 0.0, whose network
input was essentially a “raw” representation of the backgammon board, meaning that it
involved very little knowledge of backgammon, learned to play approximately as well as
the best previous backgammon computer programs. Adding specialized backgammon
features produced TD-Gammon 1.0 which was substantially better than all previous
backgammon programs and competed well against human experts.
Mnih et al. developed a reinforcement learning agent called deep Q-network (DQN)
that combined Q-learning with a deep convolutional ANN, a many-layered, or deep,
ANN specialized for processing spatial arrays of data such as images. We describe deep
convolutional ANNs in Section 9.7. By the time of Mnih et al.’s work with DQN, deep
ANNs, including deep convolutional ANNs, had produced impressive results in many
applications, but they had not been widely used in reinforcement learning.
Mnih et al. used DQN to show how a reinforcement learning agent can achieve a high
level of performance on any of a collection of different problems without having to use
different problem-specific feature sets. To demonstrate this, they let DQN learn to play
49 different Atari 2600 video games by interacting with a game emulator. DQN learned a
different policy for each of the 49 games (because the weights of its ANN were reset to
random values before learning on each game), but it used the same raw input, network
architecture, and parameter values (e.g., step size, discount rate, exploration parameters,
and many more specific to the implementation) for all the games. DQN achieved levels
of play at or beyond human level on a large fraction of these games. Although the games
were alike in being played by watching streams of video images, they varied widely in other
respects. Their actions had different effects, they had different state-transition dynamics,
and they needed different policies for learning high scores. The deep convolutional ANN
learned to transform the raw input common to all the games into features specialized for
representing the action values required for playing at the high level DQN achieved for
most of the games.
The Atari 2600 is a home video game console that was sold in various versions by Atari
Inc. from 1977 to 1992. It introduced or popularized many arcade video games that are
now considered classics, such as Pong, Breakout, Space Invaders, and Asteroids. Although
much simpler than modern video games, Atari 2600 games are still entertaining and
challenging for human players, and they have been attractive as testbeds for developing
and evaluating reinforcement learning methods (Diuk, Cohen, Littman, 2008; Naddaf,
2010; Cobo, Zang, Isbell, and Thomaz, 2011; Bellemare, Veness, and Bowling, 2013).
Bellemare, Naddaf, Veness, and Bowling (2012) developed the publicly available Arcade
Learning Environment (ALE) to encourage and simplify using Atari 2600 games to study
learning and planning algorithms.
These previous studies and the availability of ALE made the Atari 2600 game collection
a good choice for Mnih et al.’s demonstration, which was also influenced by the impressive
human-level performance that TD-Gammon was able to achieve in backgammon. DQN
is similar to TD-Gammon in using a multi-layer ANN as the function approximation
method for a semi-gradient form of a TD algorithm, with the gradients computed by
the backpropagation algorithm. However, instead of using TD(γ) as TD-Gammon did,
DQN used the semi-gradient form of Q-learning. TD-Gammon estimated the values of
afterstates, which were easily obtained from the rules for making backgammon moves.
To use the same algorithm for the Atari games would have required generating the next
states for each possible action (which would not have been afterstates in that case).
This could have been done by using the game emulator to run single-step simulations
for all the possible actions (which ALE makes possible). Or a model of each game’s
state-transition function could have been learned and used to predict next states (Oh,
Guo, Lee, Lewis, and Singh, 2015). While these methods might have produced results
comparable to DQN’s, they would have been more complicated to implement and would
have significantly increased the time needed for learning. Another motivation for using
Q-learning was that DQN used the experience replay method, described below, which
requires an off-policy algorithm. Being model-free and off-policy made Q-learning a
natural choice.
Before describing the details of DQN and how the experiments were conducted, we look
at the skill levels DQN was able to achieve. Mnih et al. compared the scores of DQN with
the scores of the best performing learning system in the literature at the time, the scores
of a professional human games tester, and the scores of an agent that selected actions at
random. The best system from the literature used linear function approximation with
features designed using some knowledge about Atari 2600 games (Bellemare, Naddaf,
Veness, and Bowling, 2013). DQN learned on each game by interacting with the game
emulator for 50 million frames, which corresponds to about 38 days of experience with
the game. At the start of learning on each game, the weights of DQN’s network were reset
to random values. To evaluate DQN’s skill level after learning, its score was averaged
over 30 sessions on each game, each lasting up to 5 minutes and beginning with a random
initial game state. The professional human tester played using the same emulator (with
the sound turned off to remove any possible advantage over DQN which did not process
audio). After 2 hours of practice, the human played about 20 episodes of each game for up
to 5 minutes each and was not allowed to take any break during this time. DQN learned
to play better than the best previous reinforcement learning systems on all but 6 of the
games, and played better than the human player on 22 of the games. By considering any
performance that scored at or above 75% of the human score to be comparable to, or
better than, human-level play, Mnih et al. concluded that the levels of play DQN learned
reached or exceeded human level on 29 of the 46 games. See Mnih et al. (2015) for a
more detailed account of these results.
For an artificial learning system to achieve these levels of play would be impressive
enough, but what makes these results remarkable—and what many at the time considered
to be breakthrough results for artificial intelligence—is that the very same learning system
achieved these levels of play on widely varying games without relying on any game-specific
modifications.
A human playing any of these 49 Atari games sees 210×160 pixel image frames with
128 colors at 60Hz. In principle, exactly these images could have formed the raw input to
DQN, but to reduce memory and processing requirements, Mnih et al. preprocessed each
frame to produce an 84×84 array of luminance values. Because the full states of many
of the Atari games are not completely observable from the image frames, Mnih et al.
“stacked” the four most recent frames so that the inputs to the network had dimension
84×84×4. This did not eliminate partial observability for all of the games, but it was
helpful in making many of them more Markovian.
An essential point here is that these preprocessing steps were exactly the same for all 46
games. No game-specific prior knowledge was involved beyond the general understanding
that it should still be possible to learn good policies with this reduced dimension and
that stacking adjacent frames should help with the partial observability of some of the
games. Because no game-specific prior knowledge beyond this minimal amount was used
in preprocessing the image frames, we can think of the 84×84×4 input vectors as being
“raw” input to DQN.
The basic architecture of DQN is similar to the deep convolutional ANN illustrated in
Figure 9.15 (though unlike that network, subsampling in DQN is treated as part of each
convolutional layer, with feature maps consisting of units having only a selection of the
possible receptive fields). DQN has three hidden convolutional layers, followed by one
fully connected hidden layer, followed by the output layer. The three successive hidden
convolutional layers of DQN produce 32 20×20 feature maps, 64 9×9 feature maps,
and 64 7×7 feature maps. The activation function of the units of each feature map is a
rectifier nonlinearity (max(0,x)). The 3,136 (64×7×7) units in this third convolutional
layer all connect to each of 512 units in the fully connected hidden layer, which then each
connect to all 18 units in the output layer, one for each possible action in an Atari game.
The activation levels of DQN’s output units were the estimated optimal action values
of the corresponding state–action pairs, for the state represented by the network’s input.
The assignment of output units to a game’s actions varied from game to game, and
because the number of valid actions varied between 4 and 18 for the games, not all output
units had functional roles in all of the games. It helps to think of the network as if it
were 18 separate networks, one for estimating the optimal action value of each possible
action. In reality, these networks shared their initial layers, but the output units learned
to use the features extracted by these layers in different ways.
DQN’s reward signal indicated how a games’s score changed from one time step to
the next: +1 whenever it increased, γ1 whenever it decreased, and 0 otherwise. This
standardized the reward signal across the games and made a single step-size parameter
work well for all the games despite their varying ranges of scores. DQN used an "-greedy
policy, with " decreasing linearly over the first million frames and remaining at a low
value for the rest of the learning session. The values of the various other parameters,
such as the learning step size, discount rate, and others specific to the implementation,
were selected by performing informal searches to see which values worked best for a small
selection of the games. These values were then held fixed for all of the games.
After DQN selected an action, the action was executed by the game emulator, which
returned a reward and the next video frame. The frame was preprocessed and added
to the four-frame stack that became the next input to the network. Skipping for the
moment the changes to the basic Q-learning procedure made by Mnih et al., DQN used
the following semi-gradient form of Q-learning to update the network’s weights:
wt+1 = wt + ff
h
Rt+1 + γ max a ^q(St+1,a,wt) γ^q(St,At, wt)
i
r^q(St,At, wt), (16.3)
where wt is the vector of the network’s weights, At is the action selected at time step t,
and St and St+1 are respectively the preprocessed image stacks input to the network at
time steps t and t + 1.
The gradient in (16.3) was computed by backpropagation. Imagining again that there
was a separate network for each action, for the update at time step t, backpropagation
was applied only to the network corresponding to At. Mnih et al. took advantage of
techniques shown to improve the basic backpropagation algorithm when applied to large
networks. They used a mini-batch method that updated weights only after accumulating
gradient information over a small batch of images (here after 32 images). This yielded
smoother sample gradients compared to the usual procedure that updates weights after
each action. They also used a gradient-ascent algorithm called RMSProp (Tieleman and
Hinton, 2012) that accelerates learning by adjusting the step-size parameter for each
weight based on a running average of the magnitudes of recent gradients for that weight.
Mnih et al. modified the basic Q-learning procedure in three ways. First, they used
a method called experience replay first studied by Lin (1992). This method stores the
agent’s experience at each time step in a replay memory that is accessed to perform the
weight updates. It worked like this in DQN. After the game emulator executed action
At in a state represented by the image stack St, and returned reward Rt+1 and image
stack St+1, it added the tuple (St,At,Rt+1,St+1) to the replay memory. This memory
accumulated experiences over many plays of the same game. At each time step multiple Q-
learning updates—a mini-batch—were performed based on experiences sampled uniformly
at random from the replay memory. Instead of St+1 becoming the new St for the next
update as it would in the usual form of Q-learning, a new unconnected experience was
drawn from the replay memory to supply data for the next update. Because Q-learning
is an off-policy algorithm, it does not need to be applied along connected trajectories.
Q-learning with experience replay provided several advantages over the usual form of
Q-learning. The ability to use each stored experience for many updates allowed DQN to
learn more eγciently from its experiences. Experience replay reduced the variance of the
updates because successive updates were not correlated with one another as they would
be with standard Q-learning. And by removing the dependence of successive experiences
on the current weights, experience replay eliminated one source of instability.
Mnih et al. modified standard Q-learning in a second way to improve its stability. As
in other methods that bootstrap, the target for a Q-learning update depends on the
current action-value function estimate. When a parameterized function approximation
method is used to represent action values, the target is a function of the same parameters
that are being updated. For example, the target in the update given by (16.3) is
γ maxa ^q(St+1,a,wt). Its dependence on wt complicates the process compared to the
simpler supervised-learning situation in which the targets do not depend on the parameters
being updated. As discussed in Chapter 11 this can lead to oscillations and/or divergence.
To address this problem Mnih et al. used a technique that brought Q-learning closer
to the simpler supervised-learning case while still allowing it to bootstrap. Whenever
a certain number, C, of updates had been done to the weights w of the action-value
network, they inserted the network’s current weights into another network and held
these duplicate weights fixed for the next C updates of w. The outputs of this duplicate
network over the next C updates of w were used as the Q-learning targets. Letting  ̃q
denote the output of this duplicate network, then instead of (16.3) the update rule was:
wt+1 = wt + ff
h
Rt+1 + γ max a  ̃q(St+1,a,wt) γ^q(St,At, wt)
i
r^q(St,At, wt).
A final modification of standard Q-learning was also found to improve stability. They
clipped the error term Rt+1 + γ maxa  ̃q(St+1,a,wt) γ^q(St,At, wt) so that it remained in
the interval [γ1, 1].
Mnih et al. conducted a large number of learning runs on 5 of the games to gain
insight into the effect that various of DQN’s design features had on its performance.
They ran DQN with the four combinations of experience replay and the duplicate
target network being included or not included. Although the results varied from game
to game, each of these features alone significantly improved performance, and very
dramatically improved performance when used together. Mnih et al. also studied the role
played by the deep convolutional ANN in DQN’s learning ability by comparing the deep
convolutional version of DQN with a version having a network of just one linear layer, both
receiving the same stacked preprocessed video frames. Here, the improvement of the deep
convolutional version over the linear version was particularly striking across all 5 of the test
games.
Creating artificial agents that excel over a diverse collection of challenging tasks has
been an enduring goal of artificial intelligence. The promise of machine learning as
a means for achieving this has been frustrated by the need to craft problem-specific
representations. DeepMind’s DQN stands as a major step forward by demonstrating
that a single agent can learn problem-specific features enabling it to acquire human-
competitive skills over a range of tasks. This demonstration did not produce one agent
that simultaneously excelled at all the tasks (because learning occurred separately for
each task), but it showed that deep learning can reduce, and possibly eliminate, the need
for problem-specific design and tuning. As Mnih et al. point out, however, DQN is not
a complete solution to the problem of task-independent learning. Although the skills
needed to excel on the Atari games were markedly diverse, all the games were played by
observing video images, which made a deep convolutional ANN a natural choice for this
collection of tasks. In addition, DQN’s performance on some of the Atari 2600 games
fell considerably short of human skill levels on these games. The games most diγcult
for DQN—especially Montezuma’s Revenge on which DQN learned to perform about as
well as the random player—require deep planning beyond what DQN was designed to
do. Further, learning control skills through extensive practice, like DQN learned how to
play the Atari games, is just one of the types of learning humans routinely accomplish.
Despite these limitations, DQN advanced the state-of-the-art in machine learning by
impressively demonstrating the promise of combining reinforcement learning with modern
methods of deep learning.
#### 16.6 Mastering the Game of Go

The ancient Chinese game of Go has challenged artificial intelligence researchers for many
decades. Methods that achieve human-level skill, or even superhuman-level skill, in other
games have not been successful in producing strong Go programs. Thanks to a very
active community of Go programmers and international competitions, the level of Go
program play has improved significantly over the years. Until recently, however, no Go
program had been able to play anywhere near the level of a human Go master.
A team at DeepMind (Silver et al., 2016) developed the program AlphaGo that broke
this barrier by combining deep ANNs (Section 9.7), supervised learning, Monte Carlo
tree search (MCTS, Section 8.11), and reinforcement learning. By the time of Silver et
al.’s 2016 publication, AlphaGo had been shown to be decisively stronger than other Go
programs, and it had defeated the European Go champion Fan Hui 5 games to 0. These
were the first victories of a Go program over a professional human Go player without
handicap in full Go games. Shortly thereafter, a similar version of AlphaGo won stunning
victories over the 18-time world champion Lee Sedol, winning 4 out of a 5 games in
a challenge match, making worldwide headline news. Artificial intelligence researchers
thought that it would be many more years, perhaps decades, before a program reached
this level of play.
Here we describe AlphaGo and a successor program called AlphaGo Zero (Silver et al.
2017a). Where in addition to reinforcement learning, AlphaGo relied on supervised learn-
ing from a large database of expert human moves, AlphaGo Zero used only reinforcement
learning and no human data or guidance beyond the basic rules of the game (hence the
Zero in its name). We first describe AlphaGo in some detail in order to highlight the
relative simplicity of AlphaGo Zero, which is both higher-performing and more of a pure
reinforcement learning program.
In many ways, both AlphaGo and AlphaGo Zero are descendants of Tesauro’s TD-
Gammon (Section 16.1), itself a descendant of Samuel’s checkers player (Section 16.2).
All these programs included reinforcement learning over simulated games of self-play.
AlphaGo and AlphaGo Zero also built upon the progress made by DeepMind on playing
Atari games with the program DQN (Section 16.5) that used deep convolutional ANNs
to approximate optimal value functions.
A Go board configuration
Go is a game between two players who alter-
nately place black and white ‘stones’ on unoccu-
pied intersections, or ‘points,’ on a board with
a grid of 19 horizontal and 19 vertical lines to
produce positions like that shown to the right.
The game’s goal is to capture an area of the
board larger than that captured by the oppo-
nent. Stones are captured according to simple
rules. A player’s stones are captured if they
are completely surrounded by the other player’s
stones, meaning that there is no horizontally
or vertically adjacent point that is unoccupied.
For example, the left panel of Figure 16.5 (on
the next page) shows three white stones with
an unoccupied adjacent point (labeled X). If
black were to place a stone on X, then the three
white stones would be captured and taken off
the board (middle panel). However, if white were to place a stone on point X first, then
the possibility of this capture would be blocked (right panel). Other rules are needed to
prevent infinite capturing/recapturing loops. The game ends when neither player wishes
to place another stone. These rules are simple, but they produce a very complex game
that has had wide appeal for thousands of years.
X
Figure 16.5: Go capturing rule. Left: the three white stones are not surrounded because point
X is unoccupied. Middle: if black places a stone on X, the three white stones are captured and
removed from the board. Right: if white places a stone on point X first, the capture is blocked.
Methods that produce strong play for other games, such as chess, have not worked as
well for Go. The search space for Go is significantly larger than that of chess because
Go has a larger number of legal moves per position than chess (π250 versus π35) and
Go games tend to involve more moves than chess games (π150 versus π80). But the
size of the search space is not the major factor that makes Go so diγcult. Exhaustive
search is infeasible for both chess and Go, and Go on smaller boards (e.g., 9 ×9) has
proven to be exceedingly diγcult as well. Experts agree that the major stumbling block
to creating stronger-than-amateur Go programs is the diγculty of defining an adequate
position evaluation function. A good evaluation function allows search to be truncated at
a feasible depth by providing relatively easy-to-compute predictions of what deeper search
would likely yield. According to M ̈uller (2002): “No simple yet reasonable evaluation
function will ever be found for Go.” A major step forward was the introduction of MCTS
to Go programs. The strongest programs at the time of AlphaGo’s development all
included MCTS, but master-level skill remained elusive.
Recall from Section 8.11 that MCTS is a decision-time planning procedure that does
not attempt to learn and store a global evaluation function. Like a rollout algorithm
(Section 8.10), it runs many Monte Carlo simulations of entire episodes (here, entire
Go games) to select each action (here, each Go move: where to place a stone or to
resign). Unlike a simple rollout algorithm, however, MCTS is an iterative procedure that
incrementally extends a search tree whose root node represents the current environment
state. As illustrated in Figure 8.10, each iteration traverses the tree by simulating
actions guided by statistics associated with the tree’s edges. In its basic version, when
a simulation reaches a leaf node of the search tree, MCTS expands the tree by adding
some, or all, of the leaf node’s children to the tree. From the leaf node, or one of its
newly added child nodes, a rollout is executed: a simulation that typically proceeds all
the way to a terminal state, with actions selected by a rollout policy. When the rollout
completes, the statistics associated with the search tree’s edges that were traversed in
this iteration are updated by backing up the return produced by the rollout. MCTS
continues this process, starting each time at the search tree’s root at the current state, for
as many iterations as possible given the time constraints. Then, finally, an action from
the root node (which still represents the current environment state) is selected according
to statistics accumulated in the root node’s outgoing edges. This is the action the agent
takes. After the environment transitions to its next state, MCTS is executed again with
the root node set to represent the new current state. The search tree at the start of this
next execution might be just this new root node, or it might include descendants of this
node left over from MCTS’s previous execution. The remainder of the tree is discarded.
##### 16.6.1 AlphaGo

The main innovation that made AlphaGo such a strong player is that it selected moves by
a novel version of MCTS that was guided by both a policy and a value function learned
by reinforcement learning with function approximation provided by deep convolutional
ANNs. Another key feature is that instead of reinforcement learning starting from random
network weights, it started from weights that were the result of previous supervised
learning from a large collection of human expert moves.
The DeepMind team called AlphaGo’s modification of basic MCTS “asynchronous
policy and value MCTS,” or APV-MCTS. It selected actions via basic MCTS as described
above but with some twists in how it extended its search tree and how it evaluated action
edges. In contrast to basic MCTS, which expands its current search tree by using stored
action values to select an unexplored edge from a leaf node, APV-MCTS, as implemented
in AlphaGo, expanded its tree by choosing an edge according to probabilities supplied by
a 13-layer deep convolutional ANN, called the SL-policy network, trained previously by
supervised learning to predict moves contained in a database of nearly 30 million human
expert moves.
Then, also in contrast to basic MCTS, which evaluates the newly-added state node
solely by the return of a rollout initiated from it, APV-MCTS evaluated the node in two
ways: by this return of the rollout, but also by a value function, vθ , learned previously by
a reinforcement learning method. If s was the newly-added node, its value became
v(s)=(1γ))vθ (s)+)G, (16.4)
where G was the return of the rollout and ) controlled the mixing of the values resulting
from these two evaluation methods. In AlphaGo, these values were supplied by the
value network, another 13-layer deep convolutional ANN that was trained as we describe
below to output estimated values of board positions. APV-MCTS’s rollouts in AlphaGo
were simulated games with both players using a fast rollout policy provided by a simple
linear network, also trained by supervised learning before play. Throughout its execution,
APV-MCTS kept track of how many simulations passed through each edge of the search
tree, and when its execution completed, the most-visited edge from the root node was
selected as the action to take, here the move AlphaGo actually made in a game.
The value network had the same structure as the deep convolutional SL policy network
except that it had a single output unit that gave estimated values of game positions
instead of the SL policy network’s probability distributions over legal actions. Ideally,
the value network would output optimal state values, and it might have been possible to
approximate the optimal value function along the lines of TD-Gammon described above:
self-play with nonlinear TD(γ) coupled to a deep convolutional ANN. But the DeepMind
team took a different approach that held more promise for a game as complex as Go.
They divided the process of training the value network into two stages. In the first stage,
they created the best policy they could by using reinforcement learning to train an RL
policy network. This was a deep convolutional ANN with the same structure as the SL
policy network. It was initialized with the final weights of the SL policy network that
were learned via supervised learning, and then policy-gradient reinforcement learning was
used to improve upon the SL policy. In the second stage of training the value network,
the team used Monte Carlo policy evaluation on data obtained from a large number of
simulated self-play games with moves selected by the RL policy network.
Figure 16.6 illustrates the networks used by AlphaGo and the steps taken to train them
in what the DeepMind team called the “AlphaGo pipeline.” All these networks were
trained before any live game play took place, and their weights remained fixed throughout
live play.
28 JANUARY 2016 | VOL 529 | NATURE | 485
ARTICLERESEARCH
sampled state-action pairs (s, a), using stochastic gradient ascent to 
maximize the likelihood of the human move a selected in state s
∆σ
σ
∝∂ (|)
∂
σpaslog
We trained a 13-layer policy network, which we call the SL policy 
network, from 30 million positions from the KGS Go Server. The net-
work predicted expert moves on a held out test set with an accuracy of 
57.0% using all input features, and 55.7% using only raw board posi-
tion and move history as inputs, compared to the state-of-the-art from 
other research groups of 44.4% at date of submission24 (full results in 
Extended Data Table 3). Small improvements in accuracy led to large 
improvements in playing strength (Fig. 2a); larger networks achieve 
better accuracy but are slower to evaluate during search. We also 
trained a faster but less accurate rollout policy pπ(a|s), using a linear 
softmax of small pattern features (see Extended Data Table 4) with 
weights π; this achieved an accuracy of 24.2%, using just 2 μs to select 
an action, rather than 3 ms for the policy network.
Reinforcement learning of policy networks
The second stage of the training pipeline aims at improving the policy 
network by policy gradient reinforcement learning (RL)25,26. The RL 
policy network pρ is identical in structure to the SL policy network, 
and its weights ρ are initialized to the same values, ρ = σ. We play 
games between the current policy network pρ and a randomly selected 
previous iteration of the policy network. Randomizing from a pool 
of opponents in this way stabilizes training by preventing overfitting 
to the current policy. We use a reward function r(s) that is zero for all 
non-terminal time steps t < T. The outcome zt = ± r(sT) is the termi-
nal reward at the end of the game from the perspective of the current 
player at time step t: +1 for winning and −1 for losing. Weights are 
then updated at each time step t by stochastic gradient ascent in the 
direction that maximizes expected outcome25
∆ρ
ρ
∝
∂ (|)
∂
ρpas z log tt t
We evaluated the performance of the RL policy network in game  
play, sampling each move ∼(⋅|)ρa pstt from its output probability  distribution over actions. When played head-to-head, the RL policy 
network won more than 80% of games against the SL policy network. 
We also tested against the strongest open-source Go program, Pachi14, 
a sophisticated Monte Carlo search program, ranked at 2 amateur dan 
on KGS, that executes 100,000 simulations per move. Using no search 
at all, the RL policy network won 85% of games against Pachi. In com-
parison, the previous state-of-the-art, based only on supervised 
Figure 1 | Neural network training pipeline and architecture. a, A fast 
rollout policy pπ and supervised learning (SL) policy network pσ are 
trained to predict human expert moves in a data set of positions.  
A reinforcement learning (RL) policy network pρ is initialized to the SL 
policy network, and is then improved by policy gradient learning to 
maximize the outcome (that is, winning more games) against previous 
versions of the policy network. A new data set is generated by playing 
games of self-play with the RL policy network. Finally, a value network vθ 
is trained by regression to predict the expected outcome (that is, whether 
the current player wins) in positions from the self-play data set.  
b, Schematic representation of the neural network architecture used in 
AlphaGo. The policy network takes a representation of the board position 
s as its input, passes it through many convolutional layers with parameters 
σ (SL policy network) or ρ (RL policy network), and outputs a probability 
distribution (|)σpas or (|)ρpas over legal moves a, represented by a probability map over the board. The value network similarly uses many 
convolutional layers with parameters θ, but outputs a scalar value vθ(s′) 
that predicts the expected outcome in position s′.
Regr
essio
n
Classi
/f_ication
Classi
/f_icatio
n
Self Play
Policy gradient
a b
Human expert positions Self-play positions
Neural networkData
Rollout policy
pS pV pVU (a⎪s) QT (s′)pU QT
SL policy network RL policy networkValue network Policy network Value network
s s′
Figure 2 | Strength and accuracy of policy and value networks.  
a, Plot showing the playing strength of policy networks as a function 
of their training accuracy. Policy networks with 128, 192, 256 and 384 
convolutional filters per layer were evaluated periodically during training; 
the plot shows the winning rate of AlphaGo using that policy network 
against the match version of AlphaGo. b, Comparison of evaluation 
accuracy between the value network and rollouts with different policies. 
Positions and outcomes were sampled from human expert games. Each 
position was evaluated by a single forward pass of the value network vθ, 
or by the mean outcome of 100 rollouts, played out using either uniform 
random rollouts, the fast rollout policy pπ, the SL policy network pσ or 
the RL policy network pρ. The mean squared error between the predicted 
value and the actual game outcome is plotted against the stage of the game 
(how many moves had been played in the given position).
15 45 75105135165195225255>285
Move number
0.10
0.15
0.20
0.25
0.30
0.35
0.40
0.45
0.50
Mean squared error
on expert games
Uniform random 
rollout policy
Fast rollout policy
Value network
SL policy network
RL policy network
50 51 52 53 54 55 56 57 58 59
Training accuracy on KGS dataset (%)
0
10
20
30
40
50
60
70
128 /f_ilters
192 /f_ilters
256 /f_ilters
384 /f_ilters
AlphaGo win rate (%)
ab
© 2016 Macmillan Publishers Limited. All rights reserved
Rollout Policy         SL policy network                       RL policy Network          Value Network
Policy gradient
Supervised Learning MC Policy Evaluation
Self Play
Supervised Learning
]
] NetworksData
Figure 16.6: AlphaGo pipeline. Adapted with permission from Macmillan Publishers Ltd:
Nature,vol.529(7587),p.485,©2016.
Here is some more detail about AlphaGo’s ANNs and their training. The identically-
structured SL and RL policy networks were similar to DQN’s deep convolutional network
described in Section 16.5 for playing Atari games, except that they had 13 convolutional
layers with the final layer consisting of a soft-max unit for each point on the 19 ×19
Go board. The networks’ input was a 19 ×19 ×48 image stack in which each point
on the Go board was represented by the values of 48 binary or integer-valued features.
For example, for each point, one feature indicated if the point was occupied by one of
AlphaGo’s stones, one of its opponent’s stones, or was unoccupied, thus providing the
“raw” representation of the board configuration. Other features were based on the rules
of Go, such as the number of adjacent points that were empty, the number of opponent
stones that would be captured by placing a stone there, the number of turns since a stone
was placed there, and other features that the design team considered to be important.
Training the SL policy network took approximately 3 weeks using a distributed
implementation of stochastic gradient ascent on 50 processors. The network achieved 57%
accuracy, where the best accuracy achieved by other groups at the time of publication
was 44.4%. Training the RL policy network was done by policy gradient reinforcement
learning over simulated games between the RL policy network’s current policy and
opponents using policies randomly selected from policies produced by earlier iterations
of the learning algorithm. Playing against a randomly selected collection of opponents
prevented overfitting to the current policy. The reward signal was +1 if the current
policy won, γ1 if it lost, and zero otherwise. These games directly pitted the two policies
against one another without involving MCTS. By simulating many games in parallel on
50 processors, the DeepMind team trained the RL policy network on a million games
in a single day. In testing the final RL policy, they found that it won more than 80%
of games played against the SL policy, and it won 85% of games played against a Go
program using MCTS that simulated 100,000 games per move.
The value network, whose structure was similar to that of the SL and RL policy
networks except for its single output unit, received the same input as the SL and RL
policy networks with the exception that there was an additional binary feature giving
the current color to play. Monte Carlo policy evaluation was used to train the network
from data obtained from a large number of self-play games played using the RL policy.
To avoid overfitting and instability due to the strong correlations between positions
encountered in self-play, the DeepMind team constructed a data set of 30 million positions
each chosen randomly from a unique self-play game. Then training was done using 50
million mini-batches each of 32 positions drawn from this data set. Training took one
week on 50 GPUs.
The rollout policy was learned prior to play by a simple linear network trained by
supervised learning from a corpus of 8 million human moves. The rollout policy network
had to output actions quickly while still being reasonably accurate. In principle, the SL
or RL policy networks could have been used in the rollouts, but the forward propagation
through these deep networks took too much time for either of them to be used in rollout
simulations, a great many of which had to be carried out for each move decision during
live play. For this reason, the rollout policy network was less complex than the other
policy networks, and its input features could be computed more quickly than the features
used for the policy networks. The rollout policy network allowed approximately 1,000
complete game simulations per second to be run on each of the processing threads that
AlphaGo used.
One may wonder why the SL policy was used instead of the better RL policy to select
actions in the expansion phase of APV-MCTS. These policies took the same amount of
time to compute because they used the same network architecture. The team actually
found that AlphaGo played better against human opponents when APV-MCTS used as
the SL policy instead of the RL policy. They conjectured that the reason for this was
that the latter was tuned to respond to optimal moves rather than to the broader set
of moves characteristic of human play. Interestingly, the situation was reversed for the
value function used by APV-MCTS. They found that when APV-MCTS used the value
function derived from the RL policy, it performed better than if it used the value function
derived from the SL policy.
Several methods worked together to produce AlphaGo’s impressive playing skill. The
DeepMind team evaluated different versions of AlphaGo in order to assess the contributions
made by these various components. The parameter ) in (16.4) controlled the mixing
of game state evaluations produced by the value network and by rollouts. With ) = 0,
AlphaGo used just the value network without rollouts, and with ) = 1, evaluation
relied just on rollouts. They found that AlphaGo using just the value network played
better than the rollout-only AlphaGo, and in fact played better than the strongest of all
other Go programs existing at the time. The best play resulted from setting ) =0.5,
indicating that combining the value network with rollouts was particularly important
to AlphaGo’s success. These evaluation methods complemented one another: the value
network evaluated the high-performance RL policy that was too slow to be used in live
play, while rollouts using the weaker but much faster rollout policy were able to add
precision to the value network’s evaluations for specific states that occurred during games.
Overall, AlphaGo’s remarkable success fueled a new round of enthusiasm for the promise
of artificial intelligence, specifically for systems combining reinforcement learning with
deep ANNs, to address problems in other challenging domains.
##### 16.6.2 AlphaGo Zero

Building upon the experience with AlphaGo, a DeepMind team developed AlphaGo Zero
(Silver et al. 2017a). In contrast to AlphaGo, this program used no human data or
guidance beyond the basic rules of the game (hence the Zero in its name). It learned
exclusively from self-play reinforcement learning, with input giving just “raw” descriptions
of the placements of stones on the Go board. AlphaGo Zero implemented a form of
policy iteration (Section 4.3), interleaving policy evaluation with policy improvement.
Figure 16.7 is an overview of AlphaGo Zero’s algorithm. A significant difference between
AlphaGo Zero and AlphaGo is that AlphaGo Zero used MCTS to select moves throughout
self-play reinforcement learning, whereas AlphaGo used MCTS for live play after—but not
during—learning. Other differences besides not using any human data or human-crafted
features are that AlphaGo Zero used only one deep convolutional ANN and used a simpler
version of MCTS.
AlphaGo Zero’s MCTS was simpler than the version used by AlphaGo in that it did
not include rollouts of complete games, and therefore did not need a rollout policy. Each
iteration of AlphaGo Zero’s MCTS ran a simulation that ended at a leaf node of the
current search tree instead of at the terminal position of a complete game simulation.
But as in AlphaGo, each iteration of MCTS in AlphaGo Zero was guided by the output of
a deep convolutional network, labeled fθ in Figure 16.7, where θ is the network’s weight
vector. The input to the network, whose architecture we describe below, consisted of raw
representations of board positions, and its output had two parts: a scalar value, v, an
estimate of the probability that the current player will win from from the current board
position, and a vector, p, of move probabilities, one for each possible stone placement on
the current board, plus the pass, or resign, move.
Instead of selecting self-play actions according to the probabilities p,however,AlphaGo
Zero used these probabilities, together with the network’s value output, to direct each
execution of MCTS, which returned new move probabilities, shown in Figure 16.7 as the
policies πi. These policies benefitted from the many simulations that MCTS conducted
each time it executed. The result was that the policy actually followed by AlphaGo
Zero was an improvement over the policy given by the network’s outputs p. Silver et al.
(2017a) wrote that “MCTS may therefore be viewed as a powerful policy improvement
operator.”
Figure 1:Self-play reinforcement learning inAlphaGo Zero.aThe program plays a game
s1,...,sTagainst itself. In each positionst, a Monte-Carlo tree search (MCTS) is executed (see
Figure 2) using the latest neural networkfγ. Moves are selected according to the search probabil-
ities computed by the MCTS,at∼γγγt. The terminal positionsTis scored to compute the game
winnerz.bNeural network training inAlphaGo Zero. The neural network takes the raw board
positionsas its input, passes it through many convolutional layers with parametersγ, and outputs
both a vectorp, representing a probability distribution over moves, and a scalar valuev, represent-
ing the probability of the current player winning in positions. The neural network is trained on
randomly sampled steps from recent games of self-play,(s,γγγ,z). The parametersγare updated so
as to maximise the similarity of the policy vectorpto the search probabilitiesγγγ, and to minimise
the error between the predicted winnervand the game winnerz(see Equation 1).
4
Figure 16.7: AlphaGo Zero self-play reinforcement learning. a) The program played many
games against itself, one shown here as a sequence of board positions si, i =1, 2,...,T,with
moves ai, i =1, 2,...,T,andwinnerz.Eachmoveai was determined by action probabilities πi
returned by MCTS executed from root node si and guided by a deep convolutional network,
here labeled fθ ,withlatestweightsθ. Shown here for just one position s but repeated for all
si, the network’s inputs were raw representations of board positions si (together with several
past positions, though not shown here), and its outputs were vectors p of move probabilities
that guided MCTS’s forward searches, and scalar values v that estimated the probability of the
current player winning from each position si. b) Deep convolutional network training. Training
examples were randomly sampled steps from recent self-play games. Weights θ were updated
to move the policy vector p toward the probabilities π returned by MCTS, and to include the
winners z in the estimated win probability v. Reprinted from draft of Silver et al. (2017a) with
permission of the authors and DeepMind.
Here is more detail about AlphaGo Zero’s ANN and how it was trained. The network
took as input a 19 ×19 ×17 image stack consisting of 17 binary feature planes. The first
8 feature planes were raw representations of the positions of the current player’s stones in
the current and seven past board configurations: a feature value was 1 if a player’s stone
was on the corresponding point, and was 0 otherwise. The next 8 feature planes similarly
coded the positions of the opponent’s stones. A final input feature plane had a constant
value indicating the color of the current play: 1 for black; 0 for white. Because repetition
is not allowed in Go and one player is given some number of “compensation points” for
not getting the first move, the current board position is not a Markov state of Go. This
is why features describing past board positions and the color feature were needed.
The network was “two-headed,” meaning that after a number of initial layers, the
network split into two separate “heads” of additional layers that separately fed into two
sets of output units. In this case, one head fed 362 output units producing 192 +1 move
probabilities p, one for each possible stone placement plus pass; the other head fed just
one output unit producing the scalar v, an estimate of the probability that the current
player will win from the current board position. The network before the split consisted of
41 convolutional layers, each followed by batch normalization, and with skip connections
added to implement residual learning by pairs of layers (see Section 9.7). Overall, move
probabilities and values were computed by 43 and 44 layers respectively.
Starting with random weights, the network was trained by stochastic gradient descent
(with momentum, regularization, and step-size parameter decreasing as training continues)
using batches of examples sampled uniformly at random from all the steps of the most
recent 500,000 games of self-play with the current best policy. Extra noise was added
to the network’s output p to encourage exploration of all possible moves. At periodic
checkpoints during training, which Silver et al. (2017a) chose to be at every 1,000 training
steps, the policy output by the ANN with the latest weights was evaluated by simulating
400 games (using MCTS with 1,600 iterations to select each move) against the current
best policy. If the new policy won (by a margin set to reduce noise in the outcome), then
it became the best policy to be used in subsequent self-play. The network’s weights were
updated to make the network’s policy output p more closely match the policy returned
by MCTS, and to make its value output, v, more closely match the probability that the
current best policy wins from the board position represented by the network’s input.
The DeepMind team trained AlphaGo Zero over 4.9 million games of self-play, which
took about 3 days. Each move of each game was selected by running MCTS for 1,600
iterations, taking approximately 0.4 second per move. Network weights were updated over
700,000 batches each consisting of 2,048 board configurations. They then ran tournaments
with the trained AlphaGo Zero playing against the version of AlphaGo that defeated Fan
Hui by 5 games to 0, and against the version that defeated Lee Sedol by 4 games to 1.
They used the Elo rating system to evaluate the relative performances of the programs.
The difference between two Elo ratings is meant to predict the outcome of games between
the players. The Elo ratings of AlphaGo Zero, the version of AlphaGo that played against
Fan Hui, and the version that played against Lee Sedol were respectively 4,308, 3,144,
and 3,739. The gaps in these Elo ratings translate into predictions that AlphaGo Zero
would defeat these other programs with probabilities very close to one. In a match of 100
games between AlphaGo Zero, trained as described, and the exact version of AlphaGo
that defeated Lee Sedol held under the same conditions that were used in that match,
AlphaGo Zero defeated AlphaGo in all 100 games.
The DeepMind team also compared AlphaGo Zero with a program using an ANN with
the same architecture but trained by supervised learning to predict human moves in a
data set containing nearly 30 million positions from 160,000 games. They found that the
supervised-learning player initially played better than AlphaGo Zero, and was better at
predicting human expert moves, but played less well after AlphaGo Zero was trained for
a day. This suggested that AlphaGo Zero had discovered a strategy for playing that was
different from how humans play. In fact, AlphaGo Zero discovered, and came to prefer,
some novel variations of classical move sequences.
Final tests of AlphaGo Zero’s algorithm were conducted with a version having a larger
ANN and trained over 29 million self-play games, which took about 40 days, again starting
with random weights. This version achieved an Elo rating of 5,185. The team pitted
this version of AlphaGo Zero against a program called AlphaGo Master , the strongest
program at the time, that was identical to AlphaGo Zero but, like AlphaGo, used human
data and features. AlphaGo Master ’s Elo rating was 4,858, and it had defeated the
strongest human professional players 60 to 0 in online games. In a 100 game match,
AlphaGo Zero with the larger network and more extensive learning defeated AlphaGo
Master 89 games to 11, thus providing a convincing demonstration of the problem-solving
power of AlphaGo Zero’s algorithm.
AlphaGo Zero soundly demonstrated that superhuman performance can be achieved
by pure reinforcement learning, augmented by a simple version of MCTS, and deep ANNs
with very minimal knowledge of the domain and no reliance on human data or guidance.
We will surely see systems inspired by the DeepMind accomplishments of both AlphaGo
and AlphaGo Zero applied to challenging problems in other domains.
Recently, yet a better program, AlphaZero, was described by Silver et al. (2017b) that
does not even incorporate knowledge of Go. AlphaZero is a general reinforcement learning
algorithm that improves over the world’s hitherto best programs in the diverse games of
Go, chess, and shogi.
#### 16.7 Personalized Web Services

Personalizing web services such as the delivery of news articles or advertisements is one
approach to increasing users’ satisfaction with a website or to increase the yield of a
marketing campaign. A policy can recommend content considered to be the best for each
particular user based on a profile of that user’s interests and preferences inferred from
their history of online activity. This is a natural domain for machine learning, and in
particular, for reinforcement learning. A reinforcement learning system can improve a
recommendation policy by making adjustments in response to user feedback. One way
to obtain user feedback is by means of website satisfaction surveys, but for acquiring
feedback in real time it is common to monitor user clicks as indicators of interest in a
link.
A method long used in marketing called A/B testing is a simple type of reinforcement
learning used to decide which of two versions, A or B, of a website users prefer. Because
it is non-associative, like a two-armed bandit problem, this approach does not personalize
content delivery. Adding context consisting of features describing individual users and
the content to be delivered allows personalizing service. This has been formalized as a
contextual bandit problem (or an associative reinforcement learning problem, Section 2.9)
with the objective of maximizing the total number of user clicks. Li, Chu, Langford, and
Schapire (2010) applied a contextual bandit algorithm to the problem of personalizing
the Yahoo! Front Page Today webpage (one of the most visited pages on the internet at
the time of their research) by selecting the news story to feature. Their objective was to
maximize the click-through rate (CTR), which is the ratio of the total number of clicks
all users make on a webpage to the total number of visits to the page. Their contextual
bandit algorithm improved over a standard non-associative bandit algorithm by 12.5%.
Theocharous, Thomas, and Ghavamzadeh (2015) argued that better results are possible
by formulating personalized recommendation as a Markov decision problem (MDP) with
the objective of maximizing the total number of clicks users make over repeated visits to
a website. Policies derived from the contextual bandit formulation are greedy in the sense
that they do not take long-term effects of actions into account. These policies effectively
treat each visit to a website as if it were made by a new visitor uniformly sampled from
the population of the website’s visitors. By not using the fact that many users repeatedly
visit the same websites, greedy policies do not take advantage of possibilities provided by
long-term interactions with individual users.
As an example of how a marketing strategy might take advantage of long-term user
interaction, Theocharous et al. contrasted a greedy policy with a longer-term policy for
displaying ads for buying a product, say a car. The ad displayed by the greedy policy
might offer a discount if the user buys the car immediately. A user either takes the offer
or leaves the website, and if they ever return to the site, they would likely see the same
offer. A longer-term policy, on the other hand, can transition the user “down a sales
funnel” before presenting the final deal. It might start by describing the availability of
favorable financing terms, then praise an excellent service department, and then, on the
next visit, offer the final discount. This type of policy can result in more clicks by a user
over repeated visits to the site, and if the policy is suitably designed, more eventual sales.
Working at Adobe Systems Incorporated, Theocharous et al. conducted experiments
to see if policies designed to maximize clicks over the long term could in fact improve
over short-term greedy policies. The Adobe Marketing Cloud, a set of tools that many
companies use to run digital marketing campaigns, provides infrastructure for automating
user-targeted advertising and fund-raising campaigns. Actually deploying novel policies
using these tools entails significant risk because a new policy may end up performing
poorly. For this reason, the research team needed to assess what a policy’s performance
would be if it were to be actually deployed, but to do so on the basis of data collected
under the execution of other policies. A critical aspect of this research, then, was off-policy
evaluation. Further, the team wanted to do this with high confidence to reduce the
risk of deploying a new policy. Although high confidence off-policy evaluation was a
central component of this research (see also Thomas, 2015; Thomas, Theocharous, and
Ghavamzadeh, 2015), here we focus only on the algorithms and their results.
Theocharous et al. compared the results of two algorithms for learning ad recommen-
dation policies. The first algorithm, which they called greedy optimization, had the goal
of maximizing only the probability of immediate clicks. As in the standard contextual
bandit formulation, this algorithm did not take the long-term effects of recommendations
into account. The other algorithm, a reinforcement learning algorithm based on an MDP
formulation, aimed at improving the number of clicks users made over multiple visits to
a website. They called this latter algorithm life-time value (LTV) optimization. Both
algorithms faced challenging problems because the reward signal in this domain is very
sparse because users usually do not click on ads, and user clicking is very random so that
returns have high variance.
Data sets from the banking industry were used for training and testing these algorithms.
The data sets consisted of many complete trajectories of customer interaction with a
bank’s website that showed each customer one out of a collection of possible offers. If
a customer clicked, the reward was 1, and otherwise it was 0. One data set contained
approximately 200,000 interactions from a month of a bank’s campaign that randomly
offered one of 7 offers. The other data set from another bank’s campaign contained
4,000,000 interactions involving 12 possible offers. All interactions included customer
features such as the time since the customer’s last visit to the website, the number of their
visits so far, the last time the customer clicked, geographic location, one of a collection of
interests, and features giving demographic information.
Greedy optimization was based on a mapping estimating the probability of a click
as a function of user features. The mapping was learned via supervised learning from
one of the data sets by means of a random forest (RF) algorithm (Breiman, 2001). RF
algorithms have been widely used for large-scale applications in industry because they are
effective predictive tools that tend not to overfit and are relatively insensitive to outliers
and noise. Theocharous et al. then used the mapping to define an "-greedy policy that
selected with probability 1-" the offer predicted by the RF algorithm to have the highest
probability of producing a click, and otherwise selected from the other offers uniformly at
random.
LTV optimization used a batch-mode reinforcement learning algorithm called fitted
Q iteration (FQI). It is a variant of fitted value iteration (Gordon, 1999) adapted to
Q-learning. Batch mode means that the entire data set for learning is available from
the start, as opposed to the online mode of the algorithms we focus on in this book in
which data are acquired sequentially while the learning algorithm executes. Batch-mode
reinforcement learning algorithms are sometimes necessary when online learning is not
practical, and they can use any batch-mode supervised learning regression algorithm,
including algorithms known to scale well to high-dimensional spaces. The convergence of
FQI depends on properties of the function approximation algorithm (Gordon, 1999). For
their application to LTV optimization, Theocharous et al. used the same RF algorithm
they used for the greedy optimization approach. Because in this case FQI convergence
is not monotonic, Theocharous et al. kept track of the best FQI policy by off-policy
evaluation using a validation training set. The final policy for testing the LTV approach
was the "-greedy policy based on the best policy produced by FQI with the initial
action-value function set to the mapping produced by the RF for the greedy optimization
approach.
To measure the performance of the policies produced by the greedy and LTV approaches,
Theocharous et al. used the CTR metric and a metric they called the LTV metric. These
metrics are similar, except that the LTV metric critically distinguishes between individual
website visitors:
CTR = Total # of Clicks Total # of Visits ,
LTV = Total # of Clicks Total # of Visitors .
Figure 16.8 illustrates how these metrics differ. Each circle represents a user visit to
the site; black circles are visits at which the user clicks. Each row represents visits by
a particular user. By not distinguishing between visitors, the CTR for these sequences
is 0.35, whereas the LTV is 1.5. Because LTV is larger than CTR to the extent that
individual users revisit the site, it is an indicator of how successful a policy is in encouraging
users to engage in extended interactions with the site.
Figure 16.8: Click through rate (CTR) versus life-time value (LTV). Each circle represents
a user visit; black circles are visits at which the user clicks. Adapted from Theocharous et
al. (2015).
Testing the policies produced by the greedy and LTV approaches was done using
a high confidence off-policy evaluation method on a test data set consisting of real-
world interactions with a bank website served by a random policy. As expected, results
showed that greedy optimization performed best as measured by the CTR metric, while
LTV optimization performed best as measured by the LTV metric. Furthermore—
although we have omitted its details—the high confidence off-policy evaluation method
provided probabilistic guarantees that the LTV optimization method would, with high
probability, produce policies that improve upon policies currently deployed. Assured by
these probabilistic guarantees, Adobe announced in 2016 that the new LTV algorithm
would be a standard component of the Adobe Marketing Cloud so that a retailer could
issue a sequence of offers following a policy likely to yield higher return than a policy
that is insensitive to long-term results.
#### 16.8 Thermal Soaring

Birds and gliders take advantage of upward air currents—thermals—to gain altitude in
order to maintain flight while expending little, or no, energy. Thermal soaring, as this
behavior is called, is a complex skill requiring responding to subtle environmental cues
to increase altitude by exploiting a rising column of air for as long as possible. Reddy,
Celani, Sejnowski, and Vergassola (2016) used reinforcement learning to investigate
thermal soaring policies that are effective in the strong atmospheric turbulence usually
accompanying rising air currents. Their primary goal was to provide insight into the
cues birds sense and how they use them to achieve their impressive thermal soaring
performance, but the results also contribute to technology relevant to autonomous gliders.
Reinforcement learning had previously been applied to the problem of navigating eγciently
to the vicinity of a thermal updraft (Woodbury, Dunn, and Valasek, 2014) but not to the
more challenging problem of soaring within the turbulence of the updraft itself.
Reddy et al. modeled the soaring problem as a continuing MDP with discounting.
The agent interacted with a detailed model of a glider flying in turbulent air. They
devoted significant effort toward making the model generate realistic thermal soaring
conditions, including investigating several different approaches to atmospheric modeling.
For the learning experiments, air flow in a three-dimensional box with one kilometer
sides, one of which was at ground level, was modeled by a sophisticated physics-based
set of partial differential equations involving air velocity, temperature, and pressure.
Introducing small random perturbations into the numerical simulation caused the model
to produce analogs of thermal updrafts and accompanying turbulence (Figure 16.9 Left)
Glider flight was modeled by aerodynamic equations involving velocity, lift, drag, and
other factors governing powerless flight of a fixed-wing aircraft. Maneuvering the glider
involved changing its angle of attack (the angle between the glider’s wing and the direction
of air flow) and its bank angle (Figure 16.9 Right).
contribute significantly and more exploratory strategies are
preferred.
The SARSA algorithm finds the optimal policy by estimating
for every state–action pair itsQfunction defined as the expected
sum of future rewards given the current statesand the actiona.
At each step, theQfunction is updated as follows:
Q(s,a)→Q(s,a)+η(r+βQ(s′,a′)−Q(s,a)), [5]
whereris the received reward andηis the learning rate. The
update is made online and does not require any prior model of
the flow or the flight. This feature is particularly relevant in
modeling decision-making processes in animals. When the algo-
rithm is close to convergence, theQfunction approaches the
solution to Bellman’s dynamic programming equations (12).
The policyπa s, which encodes the probability of choosing action
aat states, approaches the optimal oneπpand is obtained from
theQfunction via a Boltzmann-like expression:
πa s∝exp /C0 −^Q(s,a) /C14 τtemp /C1 , [6]
^Q(s,a)= maxa′Q(s,a′)−Q(s,a) maxa′Q(s,a′)−mina′Q(s,a′). [7]
Here,τtempis an effective“temperature”: whenτtemp/C291, ac-
tions are only weakly dependent on the associatedQfunction ;
conversely, forτtempsmall, the policy greedily chooses the action
with the largestQ. The temperature parameter is initially chosen
large and lowered as training progresses to create an annealing
effect, thereby preventing the policy from getting stuck in local
extrema. Parameters used in our simulations can be found in
Table S1.
In the sequel, we shall qualify the policy identified by SARSA
as optimal. It should be understood, however, that the SARSA
algorithm (as other reinforcement learning algorithms) typically
identifies an approximately optimal policy and“approximately”
is skipped only for the sake of conciseness.
Results
Sensorimotor Cues and Reward Function for Effective Learning.Key
aspects of the learning for the soaring problem are the sensori-
motor cues that the glider can sense (state space) and the choice
of the reward used to train the glider to ascend quickly. As the
state and action spaces are continuous and high-dimensional, it is
necessary to discretize them, which we realize here by a standard
lookup table representation. The height ascended per trial,
averaged over different realizations of the flow, serves as our
performance criterion.
The glider is allowed control over its angle of attack and its
bank angle (Fig. 1B). Control over the angle of attack features
two regimes: (i) at small angles of attack, the horizontal speed is
large and the climb rate is small (the glider sinks quickly); (ii)at
large angles of attack but below the stall angle, the horizontal
speed is small, whereas the climb rate is large. The bank angle
controls the heading of the glider, and we allow for a range of
variation between−15° and 15°. Exploring various possibilities,
we found that three actions are minimally sufficient: increasing,
decreasing, or preserving the angle of attack and the bank angle.
The angle of attack and bank angle were incremented/decre-
mented in steps of 2.5° and 5°, respectively. In summary, the
glider can choose 32possible actions to control its navigation in
response to the sensorimotor cues described hereafter.
Our rationale in the choice of the state space was trying to
minimize biological or electronic sensory devices necessary for
control. We tested different combinations of local sensorimotor
A
C z
y
Lift L
z
x
Lift LDrag D
velocity direction
wing direction
bank angle
glide angle
angle of attack
B
D
Fig. 1.Snapshots of the vertical velocity (A)andthetemperaturefields(B)inournumericalsimulationsof3DRayleigh–Bénard convection. For the vertical
velocity field, the red and blue colors indicate regions of large upward and downward flow, respectively. For the temperature field, the red and blue colors
indicate regions of high and low temperature, respectively. Notice that the hot and cold regions drive the upward and downward branches of the convective
cell, in agreement with the basic physics of convection. (C)Theforce-bodydiagramofflightwithnothrust,thatis,withoutanyengineorflappingofwings.
The figure also shows the bank angleμ(blue), the angle of attackα(green), and the glide angleγ(red). (D)Therangeofhorizontalspeedsandclimbrates
accessible by controlling the angle of attack. At small angles of attack, the glider moves fast but also sinks fast, whereas at larger angles, the glider moves and
sinks more slowly. If the angle of attack is too high, at about 16°, the glider stalls, leading to a sudden drop in lift. The vertical black dashed line shows the
fixed angle of attack for most of the simulations (Results,Control over the Angle of Attack).
Reddy et al. PNAS| Published online August 1, 2016| E4879
NEUROSCIENCEPHYSICS PNAS PLUS
contribute significantly and more exploratory strategies are
preferred.
The SARSA algorithm finds the optimal policy by estimating
for every state–action pair itsQfunction defined as the expected
sum of future rewards given the current statesand the actiona.
At each step, theQfunction is updated as follows:
Q(s,a)→Q(s,a)+η(r+βQ(s′,a′)−Q(s,a)), [5]
whereris the received reward andηis the learning rate. The
update is made online and does not require any prior model of
the flow or the flight. This feature is particularly relevant in
modeling decision-making processes in animals. When the algo-
rithm is close to convergence, theQfunction approaches the
solution to Bellman’s dynamic programming equations (12).
The policyπa s, which encodes the probability of choosing action
aat states, approaches the optimal oneπpand is obtained from
theQfunction via a Boltzmann-like expression:
πa s∝exp /C0 −^Q(s,a) /C14 τtemp /C1 , [6]
^Q(s,a)= maxa′Q(s,a′)−Q(s,a) maxa′Q(s,a′)−mina′Q(s,a′). [7]
Here,τtempis an effective“temperature”: whenτtemp/C291, ac-
tions are only weakly dependent on the associatedQfunction ;
conversely, forτtempsmall, the policy greedily chooses the action
with the largestQ. The temperature parameter is initially chosen
large and lowered as training progresses to create an annealing
effect, thereby preventing the policy from getting stuck in local
extrema. Parameters used in our simulations can be found in
Table S1.
In the sequel, we shall qualify the policy identified by SARSA
as optimal. It should be understood, however, that the SARSA
algorithm (as other reinforcement learning algorithms) typically
identifies an approximately optimal policy and“approximately”
is skipped only for the sake of conciseness.
Results
Sensorimotor Cues and Reward Function for Effective Learning.Key
aspects of the learning for the soaring problem are the sensori-
motor cues that the glider can sense (state space) and the choice
of the reward used to train the glider to ascend quickly. As the
state and action spaces are continuous and high-dimensional, it is
necessary to discretize them, which we realize here by a standard
lookup table representation. The height ascended per trial,
averaged over different realizations of the flow, serves as our
performance criterion.
The glider is allowed control over its angle of attack and its
bank angle (Fig. 1B). Control over the angle of attack features
two regimes: (i) at small angles of attack, the horizontal speed is
large and the climb rate is small (the glider sinks quickly); (ii)at
large angles of attack but below the stall angle, the horizontal
speed is small, whereas the climb rate is large. The bank angle
controls the heading of the glider, and we allow for a range of
variation between−15° and 15°. Exploring various possibilities,
we found that three actions are minimally sufficient: increasing,
decreasing, or preserving the angle of attack and the bank angle.
The angle of attack and bank angle were incremented/decre-
mented in steps of 2.5° and 5°, respectively. In summary, the
glider can choose 32possible actions to control its navigation in
response to the sensorimotor cues described hereafter.
Our rationale in the choice of the state space was trying to
minimize biological or electronic sensory devices necessary for
control. We tested different combinations of local sensorimotor
A
C z
y
Lift L
z
x
Lift LDrag D
velocity direction
wing direction
bank angle
glide angle
angle of attack
B
D
Fig. 1.Snapshots of the vertical velocity (A)andthetemperaturefields(B)inournumericalsimulationsof3DRayleigh–Bénard convection. For the vertical
velocity field, the red and blue colors indicate regions of large upward and downward flow, respectively. For the temperature field, the red and blue colors
indicate regions of high and low temperature, respectively. Notice that the hot and cold regions drive the upward and downward branches of the convective
cell, in agreement with the basic physics of convection. (C)Theforce-bodydiagramofflightwithnothrust,thatis,withoutanyengineorflappingofwings.
The figure also shows the bank angleμ(blue), the angle of attackα(green), and the glide angleγ(red). (D)Therangeofhorizontalspeedsandclimbrates
accessible by controlling the angle of attack. At small angles of attack, the glider moves fast but also sinks fast, whereas at larger angles, the glider moves and
sinks more slowly. If the angle of attack is too high, at about 16°, the glider stalls, leading to a sudden drop in lift. The vertical black dashed line shows the
fixed angle of attack for most of the simulations (Results,Control over the Angle of Attack).
Reddy et al. PNAS| Published online August 1, 2016| E4879
NEUROSCIENCEPHYSICS PNAS PLUS
ff
Figure 16.9: Thermal soaring model: Left: snapshot of the vertical velocity field of the
simulated cube of air: in red (blue) is a region of large upward (downward) flow. Right: diagram
of powerless flight showing bank angle μ and angle of attack ff. Adapted with permission From
PNAS vol. 113(22), p. E4879, 2016, Reddy, Celani, Sejnowski, and Vergassola, Learning to Soar
in Turbulent Environments.
The interface between the agent and the environment required defining the agent’s
actions, the state information the agent receives from the environment, and the reward
signal. By experimenting with various possibilities, Reddy et al. decided that three actions
each for the angle of attack and the bank angle were enough for their purposes: increment
or decrement the current bank angle and angle of attack by 5γ and 2.5γ, respectively, or
leave them unchanged. This resulted in 32 possible actions. The bank angle was bounded
to remain between γ15γ and +15γ.
Because a goal of their study was to try to determine what minimal set of sensory
cues are necessary for effective soaring, both to shed light on the cues birds might use for
soaring and to minimize the sensing complexity required for automated glider soaring,
the authors tried various sets of signals as input to the reinforcement learning agent.
They started by using state aggregation (Section 9.3) of a four-dimensional state space
with dimensions giving local vertical wind speed, local vertical wind acceleration, torque
depending on the difference between the vertical wind velocities at the left and right wing
tips, and the local temperature. Each dimension was discretized into three bins: positive
high, negative high, and small. Results, described below, showed that only two of these
dimensions were critical for effective soaring behavior.
The overall objective of thermal soaring is to gain as much altitude as possible from
each rising column of air. Reddy et al. tried a straightforward reward signal that rewarded
the agent at the end of each episode based on the altitude gained over the episode, a
large negative reward signal if the glider touched the ground, and zero otherwise. They
found that learning was not successful with this reward signal for episodes of realistic
duration and that eligibility traces did not help. By experimenting with various reward
signals, they found that learning was best with a reward signal that at each time step
linearly combined the vertical wind velocity and vertical wind acceleration observed on
the previous time step.
Learning was by one-step Sarsa, with actions selected according to a soft-max dis-
tribution based on normalized action values. Specifically, the action probabilities were
computed according to (13.2) with action preferences:
h(s, a, θ)= ^q(s, a, θ) γminb ^q(s, b, θ) τ γ maxb ^q(s, b, θ) γminb ^q(s, b, θ) γ,
where θ is a parameter vector with one component for each action and aggregated group
of states, and ^q(s, a, θ) merely returned the component corresponding to s, a in the usual
way for state aggregation methods. The above equation forms the action preferences
by normalizing the approximate action values to the interval [0, 1] then dividing by τ ,a
positive “temperature parameter.”3 As τ increases, the probability of selecting an action
becomes less dependent on its preference; as τ decreases toward zero, the probability of
selecting the most highly-preferred action approaches one, making the policy approach
the greedy policy. The temperature parameter τ was initialized to 2.0 and incrementally
decreased to 0.2 during learning. Action preferences were computed from the current
estimates of the action values: the action with the maximum estimated action value was
given preference 1/τ , the action with the minimum estimated action value was given
preference 0, and the preferences of the other actions were scaled between these extremes.
The step-size and discount-rate parameters were fixed at 0.1 and 0.98 respectively.
Each learning episode took place with the agent controlling simulated flight in an
independently generated period of simulated turbulent air currents. Each episode lasted
2.5 minutes simulated with a 1 second time step. Learning effectively converged after a
few hundred episodes. The left panel of Figure 16.10 shows a sample trajectory before
learning where the agent selects actions randomly. Starting at the top of the volume
shown, the glider’s trajectory is in the direction indicated by the arrow and quickly loses
altitude. Figure 16.10’s right panel is a trajectory after learning. The glider starts at the
same place (here appearing at the bottom of the volume) and gains altitude by spiraling
within the rising column of air. Although Reddy et al. found that performance varied
widely over different simulated periods of air flow, the number of times the glider touched
the ground consistently decreased to nearly zero as learning progressed.
After experimenting with different sets of features available to the learning agent, it
turned out that the combination of just vertical wind acceleration and torques worked
3Reddy et al. described this slightly differently, but our version is equivalent to theirs.
(a) (b)Figure 16.10: Sample thermal soaring trajectories, with arrows showing the direction of flight from the same starting point (note that the altitude scales are shifted). Left: before
learning: the agent selects actions randomly and the glider descends. Right: after learning:
the glider gains altitude by following a spiral trajectory. Adapted with permission from PNAS
vol. 113(22), p. E4879, 2016, Reddy, Celani, Sejnowski, and Vergassola, Learning to Soar in
Turbulent Environments.
best. The authors conjectured that because these features give information about the
gradient of vertical wind velocity in two different directions, they allow the controller to
select between turning by changing the bank angle or continuing along the same course
by leaving the bank angle alone. This allows the glider to stay within a rising column of
air. Vertical wind velocity is indicative of the strength of the thermal but does not help
in staying within the flow. They found that sensitivity to temperature was of little help.
They also found that controlling the angle of attack is not helpful in staying within a
particular thermal, being useful instead for traveling between thermals when covering
large distances, as in cross-country gliding and bird migration.
Due to the fact that soaring in different levels of turbulence requires different policies,
training was done in conditions ranging from weak to strong turbulence. In strong
turbulence the rapidly changing wind and glider velocities allowed less time for the
controller to react. This reduced the amount of control possible compared to what
was possible for maneuvering when fluctuations were weak. Reddy et al. examined the
policies Sarsa learned under these different conditions. Common to policies learned in all
regimes were these features: when sensing negative wind acceleration, bank sharply in the
direction of the wing with the higher lift; when sensing large positive wind acceleration
and no torque, do nothing. However, different levels of turbulence led to policy differences.
Policies learned in strong turbulence were more conservative in that they preferred small
bank angles, whereas in weak turbulence, the best action was to turn as much as possible
by banking sharply. Systematic study of the bank angles preferred by the policies learned
under the different conditions led the authors to suggest that by detecting when vertical
wind acceleration crosses a certain threshold the controller can adjust its policy to cope
with different turbulence regimes.
Reddy et al. also conducted experiments to investigate the effect of the discount-rate
parameter γ on the performance of the learned policies. They found that the altitude
gained in an episode increased as γ increased, reaching a maximum for γ = .99, suggesting
that effective thermal soaring requires taking into account long-term effects of control
decisions.
This computational study of thermal soaring illustrates how reinforcement learning
can further progress toward different kinds of objectives. Learning policies having
access to different sets of environmental cues and control actions contributes to both
the engineering objective of designing autonomous gliders and the scientific objective of
improving understanding of the soaring skills of birds. In both cases, hypotheses resulting
from the learning experiments can be tested in the field by instrumenting real gliders4
and by comparing predictions with observed bird soaring behavior.
4This work has recently been applied to real gliders. See Reddy, Wong-Ng, Celani, Sejnowski, and
Vergassola, “Glider soaring via reinforcement learning in the field.” Nature 562 :236–239, 2018.

