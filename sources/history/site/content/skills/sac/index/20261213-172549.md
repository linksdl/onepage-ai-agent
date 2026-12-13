+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "连续控制强化学习"
skill_id = "sac"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "DDPG/TD3/SAC、最大熵框架、温度自动调节与大规模并行异策略强化学习。"
math = true
+++

# 连续控制强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`sac`

## 技能概述

连续动作空间无法直接对 Q 表取 argmax，常用 actor-critic 框架：critic 估计动作价值，actor 输出连续动作。DDPG 用确定性策略加探索噪声；TD3 用双 critic、延迟策略更新和目标策略平滑缓解 Q 值高估；SAC 引入最大熵目标，在最大化回报的同时保持策略随机性，具备更好的探索与鲁棒性。FastTD3 类工作强调大规模并行采样，提高异策略算法吞吐。

主线：**经验回放 → critic 拟合 → actor 改进 → 熵正则/高估修正 → 并行采样**。

```mermaid
flowchart TD
    A[环境交互样本 s a r s'] --> B[Replay Buffer]
    B --> C[Critic 更新: TD target]
    C --> D{算法变体}
    D -->|DDPG| E[确定性 actor + 探索噪声]
    D -->|TD3| F[双 critic + 延迟更新 + 平滑]
    D -->|SAC| G[随机 actor + 最大熵 + α 自动调节]
    E --> H[下一步动作]
    F --> H
    G --> H
    H --> A
```

## 核心机制

### 1. DDPG

DDPG 使用确定性策略 $\mu(s)$ 和 Q 网络：
$$
\nabla_\theta J\approx \mathbb{E}_s\big[\nabla_a Q(s,a)|_{a=\mu(s)}\nabla_\theta\mu(s)\big]
$$

问题：Q 值容易高估，对超参敏感，探索依赖人工噪声。

### 2. TD3

三个关键技巧：
- **Twin Critic**：取两个 Q 目标的最小值，抑制高估。
- **Delayed Policy Update**：actor 更新频率低于 critic。
- **Target Policy Smoothing**：目标动作加噪声，避免 Q 函数尖峰。

### 3. SAC 最大熵

SAC 优化：
$$
J(\pi)=\sum_t\mathbb{E}\big[r_t+\alpha\mathcal{H}(\pi(\cdot|s_t))\big]
$$

软 Q 目标：
$$
Q(s,a)=r+\gamma\mathbb{E}_{s'}\big[V(s')\big],\quad
V(s)=\mathbb{E}_{a\sim\pi}[Q(s,a)-\alpha\log\pi(a|s)]
$$

温度 $\alpha$ 可自动调节，使策略熵接近目标熵。熵项带来：
- 更强探索。
- 多模态动作偏好。
- 对扰动更鲁棒。

### 4. 大规模并行

FastTD3 类思路通过并行环境提高样本吞吐，并配合：
- 更大的 batch 与更稳定的 normalization。
- GPU 加速仿真和训练。
- 减少策略更新等待环境的时间。
- 并行采样下的 off-policy 数据多样性管理。

## 代码骨架：SAC 更新要点

```python
def sac_update(actor, q1, q2, replay, alpha):
    s, a, r, s2, done = replay.sample()

    with torch.no_grad():
        a2, logp2 = actor.sample(s2)
        target_q = r + (1 - done) * gamma * (
            torch.min(q1.target(s2, a2), q2.target(s2, a2)) - alpha * logp2
        )

    q_loss = mse(q1(s, a), target_q) + mse(q2(s, a), target_q)
    update(q1, q2, q_loss)

    a_new, logp = actor.sample(s)
    actor_loss = (alpha * logp - q1(s, a_new)).mean()
    update(actor, actor_loss)
    update_alpha(alpha, target_entropy, logp)
```

工程要点：
- 奖励尺度对 SAC 非常敏感，先 normalize 再调 $\alpha$。
- Replay buffer 要记录 done 与 truncated 的差别。
- 评估时使用确定性动作或低熵动作。
- 机器人实机部署必须加安全层，不能让探索噪声直连执行器。

## 对比表

| 算法 | 策略类型 | 探索方式 | 主要优势 | 主要风险 |
|---|---|---|---|---|
| DDPG | 确定性 | 外加噪声 | 简单直接 | 高估、脆弱 |
| TD3 | 确定性 | 噪声 + 双 critic | 抑制高估 | 探索仍有限 |
| SAC | 随机 | 最大熵 | 鲁棒、探索好 | 对奖励尺度敏感 |
| PPO | 随机 on-policy | 随机采样 | 稳定易并行 | 样本效率较低 |
| FastTD3 | 异策略并行 | 并行环境 | 吞吐高 | 工程复杂 |

## 面试追问链

- **Q：SAC 为什么要最大熵？** → 在获得奖励的同时保持策略随机性，提升探索和对模型扰动的鲁棒性。
- **Q：TD3 如何解决 Q 值高估？** → 用两个 critic 的较小值构造 target，并延迟 actor 更新。
- **Q：SAC 的 α 过大或过小会怎样？** → 过大策略过于随机，过小接近确定性，探索变差。
- **Q：DDPG 为什么对超参敏感？** → 确定性策略加函数逼近容易陷入次优，Q 高估会被 actor 放大。
- **Q：异策略算法为什么样本效率高？** → replay buffer 可重复利用旧样本，不需要每次更新都重新采样。
- **Q：连续控制上 PPO 和 SAC 怎么选？** → PPO 稳定且易并行，SAC 样本效率与鲁棒性更好；机器人仿真并行充足时两者都可做基线。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：Q 学习 / SAC（整合自《具身智能基础》主题 6，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 6「Q 学习 / SAC」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

**讲义主线**：*图 1：课程的因果主线。每一步都是为了克服前一方法的某项限制；这不是“所有算法都必须按顺序训练”的流程。*

### 从 Q-learning 到 Soft Actor-Critic
- **先修知识。** 条件期望、概率分布、梯度下降、神经网络反向传播；建议先阅读本课程 PPO/Actor–Critic 讲义中关于 Policy Gradient 与 Advantage 的部分。
- **参考范围。** 本讲义为独立改写的原创教学表述，吸收 [Berkeley CS185/285](https://rail.eecs.berkeley.edu/deeprlcourse/) 的价值学习组织方式与 [Stanford CS224R](https://cs224r.stanford.edu/) 的机器人应用视角；不是两门课的翻译或逐页整理。关键研究论文在文末列出。

### 1.1 为什么需要 $Q(s,a)$？
- 即时奖励无法单独反映行动价值：例如机器人调整手指姿态的这一步可能没有奖励，却能显著提高后续旋转螺丝刀的成功概率。因而定义给定策略 $\pi$ 下的状态价值与动作价值：
- 两者的区别是：$V^\pi(s)$ 先按照策略选择动作；$Q^\pi(s,a)$ 固定第一步动作 $a$，此后才按照策略。于是
- $A^\pi$ 是当前动作相对于策略平均表现的改进幅度。它将在本课程 PPO 讲义中发挥核心作用，而本讲义更关注 $Q$ 的学习。

### 1.2 Bellman Expectation：把长期问题化为一步
- 这里的 $r(s,a)=\mathbb E[r_t\mid s,a]$，下一动作遵循**给定策略** $\pi$。这叫 **Policy Evaluation**：评价当前策略有多好，而不是直接求最佳策略。

### 1.3 Bellman Optimality：从评估变成改进
- 若每次都选择最有价值的动作，则 $V^*(s)=\max_a Q^*(s,a)$（对有限动作集或最大值存在的情形）。代入得
- **最重要的区别：** Expectation Equation 在未来动作上取 $\mathbb E_{a'\sim\pi}$，Optimality Equation 则取 $\max_{a'}$。后者连接了 Policy Evaluation 与 Greedy Policy Improvement。
- 若已准确知道 $Q^\pi$，可构造 $\pi_{\mathrm{new}}(s)\in\arg\max_aQ^\pi(s,a)$。在精确、适当条件下，新策略不会比旧策略差。这是 Policy Iteration 的基本思想，也是后面 SAC“Critic 评价、Actor 改进”结构的来源。

### 2.1 Monte Carlo 与 Temporal-Difference
- Monte Carlo（MC）以完整实际回报 $G_t$ 为学习目标；TD 方法利用已有价值估计提前构造目标。对 $V$ 的一步 TD(0)：
- TD 的优点是无需等待轨迹结束；代价是目标依赖于当前估计，即 **Bootstrapping**。因此训练误差既有采样误差，也可能包含价值估计误差的传播。

### 2.2 SARSA 与 Q-learning：下一动作来自哪里？
- 行为策略 $\beta$ 可以是 $\varepsilon$-greedy，甚至与目标贪心策略不同；Target 仍取未来动作的最大 Q。这种**行为策略与学习目标分离**，使 Q-learning 成为 Off-Policy 方法。它不依赖是否使用 Replay Buffer。
- **数值检查。** 设 $Q_t(s,a)=4$、$r=1$、$\max_{a'}Q(s',a')=6$、$\gamma=0.9$、$\eta=0.2$。则 $y=6.4$，新值为 $4+0.2(6.4-4)=4.48$。这正是“沿 TD Error 调整 Q”的含义。

### 2.3 N-step Returns：终点奖励怎样传回早期动作？
- $n=1$ 为一步 Q-learning；较大的 $n$ 使用更多真实采集的奖励，减少对远端 Bootstrap 的依赖，但回报方差可能增加。对于稀疏成功奖励，N-step 有助于把后期成功信号更快传播到先前的接触与抓取动作。
- **必须区分两种目标。** 若连续 $n$ 步来自 Off-Policy 行为策略，未经校正的多步 Target 含有行为策略产生的中间奖励，其期望一般不等于当前贪心目标策略的 $n$ 步 Bellman Backup。实际算法可能使用 Importance Sampling、Retrace、Tree Backup 等修正，或者有意识地接受这种偏差。**不能把任意历史轨迹的 N-step 返回称为无偏最优性备份。**
- 遇到真实终止应停止累计并删除之后的 Bootstrap；若只是 Time-Limit Truncation，则应根据任务时间模型决定是否继续 Bootstrap。对于人为固定时长的有限时域任务，还应显式处理剩余时间的信息。

### 2.4 Q-learning 的收敛条件与限制
- 在有限状态/动作、固定 MDP、有界奖励、充分访问每个状态动作对、以及适当递减学习率等经典假设下，表格 Q-learning 可以收敛到 $Q^*$。**这一结论不能直接推广到使用非线性网络的 DQN 或 SAC。** 后者同时存在 Off-Policy、函数逼近和 Bootstrapping 时，可能出现所谓 Deadly Triad。

### 3.1 缺失的桥梁：Fitted Q-Iteration
- 在连续状态或视觉输入下，无法存储覆盖全部状态的 Q 表。于是用网络 $Q_\phi(s,a)$ 近似 Q；固定一轮目标网络 $Q_{\bar\phi}$，对样本 $\mathcal D=\{(s_i,a_i,r_i,s_i',d_i)\}_{i=1}^N$ 构造
- 这叫 **Fitted Q-Iteration（FQI）**：以 Bellman Backup 生成标签，用监督学习拟合价值函数，然后用新网络重新生成标签。它揭示了深度 Q-learning 的一个核心事实：**Critic 的训练从形式上是回归，但标签不是固定真值，而是网络自身的 Bootstrap 估计。**
- 严格地说，FQI 通常指以固定数据集、按迭代轮次生成目标并拟合的批处理方法；DQN 则是在线收集数据、从 Replay Buffer 采样、持续进行随机梯度 TD 更新的深度 RL 算法。两者共享 Fitted Bellman 回归思想，但不是同一个训练过程。

### 3.2 DQN：经验回放与目标网络
- 其中 $y$ 在 Critic 更新时视作常量（Semi-Gradient）。经验回放缓解相邻数据的时间相关性，并使旧数据得到多次学习；目标网络使 TD Target 不随当前 $\phi$ 每一步剧烈变化。两者都有助于稳定训练，但不能保证消除分布偏移或函数逼近误差。

### 3.3 为什么会高估？Double DQN 与 SAC 的双 Q 有何不同？
- SAC 中的 Clipped Double-Q 则使用 $\min(Q_{\bar\phi_1},Q_{\bar\phi_2})$ 评价**给定的连续动作**。它与 Double DQN 有相同的抑制过乐观估计动机，但公式和机制不同；取最小还可能带来低估。

### 3.4 Update-to-Data Ratio：数据效率不等于训练速度
- 例如每收集 100 个新 Transition，执行 400 次网络更新，UTD 为 4。Off-Policy 方法允许 UTD 大于 1，因为 Replay Buffer 中的旧数据可重复利用。但 **UTD 增大不等于结果必然改善**：随着重复训练，Critic 可能过拟合数据覆盖较少的状态动作区域，Bootstrap 误差累积，Actor 又会利用错误的高 Q 值。
- 评估训练效率必须至少区分：环境样本数、梯度更新数、训练墙钟时间和真实机器人交互时间。对于并行仿真，PPO 可能具有更高吞吐；对于稀缺真机交互，SAC 的数据复用优势更有意义，但需要计算资源和价值学习稳定性共同支持。

### 3.5 理解 Deadly Triad
- **Off-Policy 数据 + Bootstrapping + 函数逼近** 同时存在时，训练存在不稳定甚至发散的风险。Replay 和目标网络分别作用于采样相关性与目标变化速度，Double Q 则作用于高估；它们解决的是不同方面，不能互相替代。

### 4.1 连续控制为何不直接使用 $\max_a Q(s,a)$？
- 对离散动作，枚举 $\max_a Q(s,a)$ 可行；对 $d$ 维机械臂关节、末端位姿增量或力矩动作，$a\in\mathbb R^d$，每次计算 TD Target 都求解高维非凸优化往往代价过高。**连续动作并不在数学上要求必须有 Actor**，但显式策略网络提供了计算上实用的近似：将昂贵的动作搜索“摊销”为一次前向传播。
- 这解释了 DDPG 一类 Off-Policy 连续控制方法的关键机制：Critic 用历史数据学习，Actor 接受 Critic 给出的动作改进方向。

### 4.2 DDPG、TD3 到 SAC 的设计动机
- 确定性 Actor 的探索通常需要单独加入动作噪声；若 Critic 在某些动作区域高估，Actor 可能持续朝这些方向优化。TD3 通过 **Clipped Double-Q、延迟 Actor 更新、Target Policy Smoothing** 缓解函数逼近误差。SAC 则进一步引入随机 Actor 与最大熵目标，使探索成为优化目标的一部分，而不是仅在输出上额外叠加噪声。

### 5.1 为什么不是只最大化奖励？
- $\mathcal H(\pi(\cdot\mid s))=\mathbb E[-\log\pi(a\mid s)]$，温度 $\alpha$ 在高价值动作与较高熵之间调节权重。$\alpha\to0$ 逐渐回到普通奖励目标。对于连续动作，使用的是**微分熵**，它可以为负，且受动作坐标缩放影响，因此不能把目标熵数值当作与单位无关的常数。

### 5.2 Soft Bellman：价值中究竟包含哪一步的熵？
- 为了使公式无歧义，定义 Soft $V^\pi$ 从当前时刻起包含所有熵项；Soft $Q^\pi$ 固定当前动作，不包含当前动作的 $-\alpha\log\pi(a\mid s)$，而从下一时刻起计入熵：
- 这是 **Soft Policy Evaluation**：Critic 学习的是**当前随机 Actor** 的 Soft Q。它与经典 Q-learning 的 $\max_{a'}Q(s',a')$ 所描述的最优性备份不同。

### 5.3 从最优 Soft Policy 到 Actor Loss
- 将其代回得到 $V^*_{\mathrm{soft}}(s)=\alpha\log\sum_a\exp(Q^*_{\mathrm{soft}}(s,a)/\alpha)$；当 $\alpha\to0$ 时，它趋向 $\max_a Q(s,a)$。连续动作可将求和换为积分，但须要求相应归一化常数有限，且要指定动作的基准测度。
- 高维连续动作中直接计算该 Boltzmann 分布的归一化常数不可行，因此使用参数化 Actor $\pi_\theta$，最小化它到 Boltzmann 分布的 Reverse KL：
- 请注意：$\min_i Q_{\phi_i}$ 是实际算法中的保守估计选择，不是理想 Boltzmann 推导本身的必要条件。该 Actor Loss 的两项分别鼓励适度探索和高价值动作。

### 5.4 Critic：用历史数据做 Soft TD Regression
- 现代连续动作 SAC 通常使用两个 Critic $Q_{\phi_1},Q_{\phi_2}$ 及各自的 Target Critic $Q_{\bar\phi_1},Q_{\bar\phi_2}$。对 $\mathcal D$ 中的 $(s,a,r,s',d)$，在**下一状态**由当前 Actor 采样 $a'\sim\pi_\theta(\cdot\mid s')$，定义
- 这里有两个要点：第一，Buffer 提供 $(s,a,r,s',d)$，而**下一动作 $a'$ 要由当前 Actor 重新生成**；第二，构建 TD Target 时停止梯度，不能同时让当前 Critic 通过 Target 分支改变其训练标签。
- 固定环境下，不同策略产生的同一 $(s,a)$ 的条件转移分布相同，这支持 Off-Policy Bellman 回归的基本机制。但如果历史数据没有覆盖新策略选择的动作，Critic 仍可能在这些区域外推错误；Off-Policy 并不代表任意 Replay 都可靠。

### 5.5 Actor：重参数化与 Tanh Gaussian
- 这叫 Reparameterization Trick：随机性集中在与 $\theta$ 无关的 $\epsilon$ 中，因而 $Q_\phi(s,a)$ 可通过动作路径对 Actor 参数反向传播。Actor 的梯度包含 $-\nabla_a Q(s,a)\,\partial a/\partial\theta$，还包含熵项 $\alpha\log\pi_\theta(a\mid s)$ 的**全导数**。训练 Actor 时一般冻结 Critic 参数，但不能切断 $Q$ 对动作的梯度。
- 数值实现应采用稳定的等价表达，避免动作接近 $\pm1$ 时直接计算 $\log(0)$。若归一化动作经可逆仿射变换映射至实际关节、末端增量或力矩空间，还要注意该变换对物理动作密度的常数 Jacobian 贡献。若实际执行存在硬截断、限幅或安全过滤，执行动作分布通常不再等于网络的 Tanh Gaussian 分布。

### 5.6 Temperature：自动熵调节从哪里来？
- 若当前熵低于目标，最小化使 $\alpha$ 上升；若当前熵高于目标，则使 $\alpha$ 下降。令 $\eta=\log\alpha$ 保证 $\alpha=e^\eta>0$；实现中有使用精确指数形式的损失，也有使用 $\eta$ 乘以停止梯度的熵误差作为 Surrogate，二者对 $\eta$ 的梯度尺度不同，不能混作完全相同的数学目标（见附录 A）。

### 5.7 一次 SAC 更新的完整信息流
- 现代常见 SAC 只有 Actor、两个当前 Critic、两个 Target Critic 和温度参数；早期 SAC v1 还训练显式的 $V_\psi(s)$ 网络。**数学上的 Soft $V$ 并未消失，改变的是其是否由单独网络估计。**

### 5.8 三个损失分别在学习什么？
- **Critic：** 学会预测执行某动作后的长期 Soft Return；其监督信号来自奖励、目标 Critic 和当前 Actor。**Actor：** 在保留适度随机性的同时朝 Critic 评分高的动作移动；其训练不要求环境模型可微。**Temperature：** 动态调节偏好“高 Q”还是“高熵”的相对强度，使平均熵接近目标。
- 三者之间的失败模式也不同：Critic 可能由于覆盖不足或 Bootstrap 错误高估；Actor 可能利用错误的高值区域；过大的 $\alpha$ 可能牺牲任务回报，过小的 $\alpha$ 可能削弱探索。因此判断训练质量不能只观察 Critic Loss 降低或 Q 数值上升，还应检查实际任务成功率、约束违规和价值校准。

### 6.1 数据范式比“有没有 Actor”更重要
- **Online/Offline** 指训练过程中是否新采集环境数据；**On-Policy/Off-Policy** 指学习目标是否能利用其他行为策略的数据。Online SAC 虽持续采集数据，却是 Off-Policy；固定演示数据上训练并不自动构成可靠的 Offline SAC。

### 6.2 为什么 SAC 可能比 PPO 更省样本，却不一定更快？
- PPO 通常用近期 Rollout 和 Advantage 进行策略优化，易于在大型并行仿真中使用；SAC 对 Replay Buffer 中的历史转移反复执行 Critic 回归和 Actor 更新，可能减少所需环境样本，但每条环境样本的计算量也可能更高。要同时报告环境步骤数、成功率、墙钟时间、GPU 成本、部署频率和安全约束，不能仅凭“Off-Policy”推断算法全面占优。
- PPO 的常见策略梯度依赖 $\nabla_\theta\log\pi_\theta(a\mid s)\widehat A(s,a)$ 并用概率比 Clipping 控制更新；SAC 的标准连续动作 Actor 通过 Reparameterization 使用 $\nabla_a Q\,\partial a/\partial\theta$。**二者都可以采用随机策略，其关键区别不是“随机与确定性”，而是目标函数、梯度估计和数据复用机制。**

### 6.3 一张选择逻辑图
- 研究离散动作与基本价值学习时，DQN 是很好的教学起点；大规模高速并行仿真中的运动控制常使用 PPO；连续动作、真机数据昂贵且奖励与观测接口相对稳定时，SAC 值得优先评估。若任务的动作来自复杂的 Flow/Diffusion 生成器，或训练只允许使用固定离线数据，应先检查概率密度、数据支持集和策略优化接口，而不是直接照搬标准 SAC。

### 7.1 为什么 SAC 适合研究真实机器人数据利用？
- 真实机器人每次交互都可能消耗时间、磨损硬件，并承担接触或碰撞风险。若仅将已采集轨迹使用一次，成本较高。SAC 的 Replay Buffer + Off-Policy Critic 为**多次复用有效数据**提供了算法接口；但它并不自动解决探索安全、传感器延迟、状态估计误差或动作约束。
- 一个典型操作任务可使用头/腕相机和关节状态作为观测，以末端位姿增量或关节目标作为动作，奖励则体现任务进展、稳定抓取与安全约束。训练前必须决定动作的物理语义、执行时长、低层控制器和观测同步方式。网络输出的 $[-1,1]^d$ 本身不是“可直接驱动机器人的力矩”。

### 7.2 HIL-SERL：从人类示教到在线 RL
- [HIL-SERL](https://arxiv.org/abs/2410.19113) 将人类参与、示教和在线 RL 结合到真实机器人精密操作。这里不复现论文系统细节，而借它解释一个具有代表性的训练逻辑：
- **为什么有 BC 还需要 RL？** BC 学习“示教者在数据里做了什么”；RL 根据真实反馈改进长时程回报，并可能在示教分布之外学到恢复动作。**为什么还需要人类介入？** 真实交互有风险、稀疏成功奖励难以探索，干预可以提高安全性与有效数据密度。**为什么不能只把数据堆进 Replay？** Critic 必须在相关状态动作上有足够覆盖，奖励与终止标记必须一致，示教与在线数据比例也会影响训练。
- 可进一步阅读 [RLPD](https://arxiv.org/abs/2302.02948) 中“将离线数据与在线交互相结合”的思想。这里不将 HIL-SERL、RLPD 与原始 SAC 视为同一个算法，也不将论文的特定成功率解释为对所有机器人任务的普适保证。

### 7.3 机器人在线 RL 最容易忽略的五个接口
- 3. **状态估计：** RGB-D 遮挡、接触突变与姿态估计误差可能造成部分可观测性；堆叠历史或引入隐状态时要重新检查 Markov 假设。
- 4. **奖励与安全：** 接触任务仅使用稀疏成功奖励可能导致探索困难，加入密集塑形需防止奖励投机；限位、速度与碰撞规则不能只依靠价值函数学习。
- 5. **数据分布：** Replay 中应包含初始化差异、失败与恢复轨迹，而非只有理想成功示教；真机的安全过滤动作会改变实际行为分布。

### 7.4 从单步 SAC 到动作块价值学习
- 具身基础模型常输出长度为 $H$ 的动作块 $A_t=(a_t,\ldots,a_{t+H-1})$，实际每次可能只执行 $K\le H$ 个底层动作后再次观测。若把执行 $K$ 步视为一个宏观决策，并假定宏观观测足以描述 Markov 状态，则自然的 $K$ 步 Target 是
- **为什么这里不能直接套用单步 SAC？** 一方面，宏观动作与实际执行动作不一定相同；另一方面，Transformer/Flow/Diffusion 动作生成器通常不提供标准 Tanh Gaussian 的易计算边缘 $\log\pi(A\mid o)$ 或可直接使用的重参数化路径。即使可以学 $Q(o,A)$，Actor 的优化还需要单独选择可计算且稳定的接口。可行思路包括训练可显式求密度的动作头、学习残差 Actor、优化潜变量、构造适配生成器的价值引导目标，或使用另外的策略梯度估计方法。
- 这些内容属于后续[VLA和WAM的后训练](Embodied_Post_Training_ZH.md)课程。**本讲义只建立价值学习与数据复用的共同理论基础，不将 SAC 误称为所有 VLA/WAM 的通用后训练器。**

完整推导、公式与配套实验见课程原文：[Q 学习 / SAC · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL (arXiv:1801.01290)](https://arxiv.org/abs/1801.01290)
- [TD3: Addressing Function Approximation Error in Actor-Critic Methods (arXiv:1802.09477)](https://arxiv.org/abs/1802.09477)
- [DDPG (arXiv:1509.02971)](https://arxiv.org/abs/1509.02971)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-pg`、`rl-mdp`、`dqn`、`a2c`、`rl-ppo`、`offline-rl`
