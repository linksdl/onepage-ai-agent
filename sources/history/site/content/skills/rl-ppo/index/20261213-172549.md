+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "PPO 与 TRPO"
skill_id = "rl-ppo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "PPO：重要性采样、裁剪目标、信任域直觉、KL 惩罚与多 epoch 离线复用。"
math = true
+++

# PPO 与 TRPO

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-ppo`

## 技能概述

PPO（Proximal Policy Optimization）解决策略梯度里"更新一步太大导致策略崩塌"的问题。TRPO 用 KL 约束严格限制新旧策略距离，但求解复杂；PPO 用裁剪目标或自适应 KL 惩罚近似信任域，保留稳定性的同时可以用普通 SGD/Adam 多次复用同一批轨迹。它既是机器人强化学习常用基线，也是 RLHF 后训练的默认优化器之一。

主线：**采样轨迹 → 计算优势 → 重要性比 → 裁剪/Penalty → 多 epoch 小批量更新**。

```mermaid
flowchart TD
    A[旧策略 π_old 采样轨迹] --> B[计算回报与优势 A_t]
    B --> C[新策略 π_θ 重算概率比 r_t]
    C --> D{PPO 变体}
    D -->|Clip| E[L^CLIP = min(rA, clip(r)A)]
    D -->|Penalty| F[L = rA - β KL]
    E --> G[多 epoch 小批量更新]
    F --> G
    G --> H[更新策略并刷新 π_old]
```

## 核心机制

### 1. 重要性采样

用旧策略采样、新策略优化时，需要概率比修正分布偏移：
$$
r_t(\theta)=\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{\mathrm{old}}}(a_t|s_t)}
$$

朴素策略梯度目标：
$$
L^{\mathrm{PG}}(\theta)=\mathbb{E}_t\big[r_t(\theta)\hat A_t\big]
$$

若 $r_t$ 偏离 1 太大，重要性权重方差爆炸，训练不稳定。

### 2. PPO-Clip

裁剪目标把概率比限制在 $[1-\epsilon,1+\epsilon]$：
$$
L^{\mathrm{CLIP}}(\theta)=\mathbb{E}_t\Big[\min\big(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t\big)\Big]
$$

直觉：
- 当优势为正时，限制"把好动作概率继续推高"的收益，防止过更新。
- 当优势为负时，限制"把坏动作概率继续压低"的收益，避免策略剧烈偏移。
- min 操作形成悲观下界，过于激进的更新不会得到奖励。

### 3. PPO-Penalty

另一种方式是直接把 KL 放进目标：
$$
L(\theta)=\mathbb{E}_t[r_t\hat A_t]-\beta\,\mathrm{KL}(\pi_{\theta_{\mathrm{old}}}\Vert\pi_\theta)
$$

$\beta$ 自适应调整：KL 大于目标值就增大惩罚，小于目标值就减小。

### 4. 优势估计

常用 GAE：
$$
\hat A_t^{\mathrm{GAE}(\gamma,\lambda)}=\sum_{l=0}^{T-t-1}(\gamma\lambda)^l\delta_{t+l}
$$
其中 $\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)$。$\lambda$ 在偏差和方差之间折中。

## 代码骨架

```python
def ppo_clip_loss(logp, old_logp, adv, eps=0.2, vf_coef=0.5, ent_coef=0.01):
    ratio = torch.exp(logp - old_logp)
    surrogate1 = ratio * adv
    surrogate2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * adv
    policy_loss = -torch.min(surrogate1, surrogate2).mean()
    value_loss = vf_coef * ((values - returns) ** 2).mean()
    entropy_bonus = ent_coef * entropy.mean()
    return policy_loss + value_loss - entropy_bonus
```

训练要点：
- 采样用旧策略，更新时固定 `old_logp`。
- 同一批 rollout 通常做多个 epoch，但要监控 KL 与 clip fraction。
- observation/value normalization 对稳定性影响很大。
- 奖励缩放、guardrails 与早停同样关键。

## 对比表

| 算法 | 约束方式 | 实现难度 | 采样效率 | 典型问题 |
|---|---|---:|---:|---|
| Vanilla PG | 无约束 | 低 | 低 | 更新大时崩溃 |
| TRPO | 硬 KL 约束 | 高 | 中 | 需二阶优化/共轭梯度 |
| PPO-Clip | 概率比裁剪 | 中 | 中 | 对 clip 范围敏感 |
| PPO-Penalty | 自适应 KL 惩罚 | 中 | 中 | β 调整策略影响大 |
| SAC | 熵正则 + off-policy | 中 | 高 | 连续动作更适合 |

## 面试追问链

- **Q：PPO 为什么要裁剪？** → 限制策略更新幅度，降低重要性权重方差，避免一次更新把策略推到采样分布之外。
- **Q：clip 是硬约束吗？** → 不是。它只是目标函数上的悲观截断，不直接保证 KL 小于某值。
- **Q：PPO 为什么能多 epoch 复用数据？** → 裁剪和 KL 控制降低了分布偏移风险，但复用过多仍会过拟合。
- **Q：GAE 的 γ 和 λ 各管什么？** → γ 是 MDP 折扣；λ 控制优势估计中多步回报的偏差-方差折中。
- **Q：PPO 在 LLM RLHF 里为什么常用？** → 它稳定、易实现、支持小批量更新，并能兼容奖励模型与 KL 到参考模型的约束。
- **Q：clip fraction 很高说明什么？** → 新旧策略差异大或学习率过高，需要降低学习率、减少 epoch 或增大 clip 范围谨慎调整。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：PPO / 行动者–评论家（整合自《具身智能基础》主题 5，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 5「PPO / 行动者–评论家」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

**讲义主线**：**学习主线**：Critic 根据固定的 Bootstrap/GAE Target 学会估计长期回报 $\rightarrow$ 用 TD Error / GAE 为旧动作计算相对优劣 $\rightarrow$ Actor 根据优势梯度更新动作概率分布 $\rightarrow$ PPO-Clip 抑制过度策略变化 $\rightarrow$ 新策略重新采样。**Critic 做回归，Actor 做动作分布的带裁剪策略优化；二者通过固定的 Advantage 信号协同。**

### 1. 定义强化学习优化问题
- **动机与困难**：$\theta$ 首先改变动作分布，再通过环境动力学影响整条未来轨迹：
- 对于碰撞、摩擦、接触切换和未知动力学，$R(\tau)$ 一般不能简单地通过环境对 $\theta$ 反向传播。因此需要一种**不要求环境动力学可微**的梯度估计方法。

### 2. 利用 Log-Derivative Trick 推导 Policy Gradient
- 这称为 Likelihood-Ratio / Score-Function Trick。它把**概率密度的梯度**转为**对数概率的梯度**。下一个关键点是：MDP 轨迹概率恰好可以分解。
- **这一转换解决了什么？** 我们只需要对策略网络的 $\log\pi_\theta(a_t\mid s_t)$ 求梯度。机器人动力学和奖励仍然只用于前向采样，不必可微。

### 3. 因果性与 Reward-to-Go
- 式 (5) 的每个动作梯度都乘以整条轨迹回报。但 $a_t$ 不能影响发生在 $t$ 以前的奖励。利用 score function 的零均值性质，过去奖励对应的交叉项期望为零，于是可改写成
- **动机**：对 $a_t$ 的更新应由它能够影响的未来后果决定。去除过去奖励通常可以降低估计方差，而不改变梯度期望。式中的 $\gamma^t$ 与原始折扣目标严格一致；实际 PPO 代码经常直接对采样时间步平均，属于相应采样分布下的优化约定，不应混为完全相同的无穷时域表达式。

### 4. 为什么可以减去 Baseline？
- 虽然使用 Reward-to-Go 比整条轨迹回报更合理，但 $G_t$ 仍会因未来随机性而显著波动。考虑引入只依赖状态的 Baseline $b(s_t)$：
- **动机**：去除与“当前动作相对质量”无关的整体回报水平，从而减小随机波动。要注意：不是任何 Baseline 都能保证减小方差；严格的最优方差 Baseline 通常还与 score gradient 的平方范数有关。$V^\pi(s)$ 是实用而自然的选择。

### 5. 为什么使用 Value Function 作为 Baseline？
- $V^\pi(s)$ 衡量“从该状态按现有策略继续执行的平均回报”；$Q^\pi(s,a)$ 衡量“先执行指定动作再按策略继续执行的平均回报”。因此：
- 从而引出 Actor–Critic：Actor $\pi_\theta$ 负责产生动作；Critic $V_\phi$ 近似状态价值；Advantage 连接二者。使用不准确的 Value Baseline 本身不会改变理想 score-function 公式的期望，但使用自举构造 Advantage 时会引入额外估计偏差。

### 6. 旧数据为什么不能无限重复使用？
- Policy Gradient 假设采样数据与当前策略一致。若使用 $\pi_{\theta_0}$ 采样后更新到 $\pi_{\theta_1}$、$\pi_{\theta_2}$，旧 Rollout 依然服从 $\pi_{\theta_0}$，并不服从新策略。每次梯度步都重新采样又非常昂贵。
- PPO 的目标之一是：**在一批由旧策略采集的数据上，进行多次相对安全的一阶更新**。要做到这一点，必须区分状态分布的变化和给定状态下动作分布的变化。

### 7. Performance Difference Lemma 的逐步证明
- **证明**：由旧策略的 Bellman 方程，
- **重要直觉**：新策略的回报提升，等于它在自身将访问的状态、执行的动作上，取得的“相对于旧策略”的 Advantage 总和。

### 8. 将真实性能改进近似为 Surrogate Objective
- 它比直接优化新策略的整条轨迹分布容易得多：状态分布固定，只需要研究给定状态下动作概率的变化。在旧参数附近，准确 Advantage 对应的 Surrogate 与真实目标具有相同的一阶局部方向（差一个正常数）。
- **核心前提**：只有当 $\pi_\theta$ 不远离 $\pi_{\mathrm{old}}$ 时，这种状态分布替换才比较可信。这为后面的 Trust Region 和 Clipping 提供了动机。

### 9. Importance Sampling 推导 Probability Ratio
- 概率比的解释：若旧动作概率为 $0.2$、新概率为 $0.3$，则 $r=1.5$；若新概率变为 $0.1$，则 $r=0.5$。正 Advantage 鼓励 $r$ 上升，负 Advantage 鼓励 $r$ 下降。
- **边界与限制**：上述重要性采样要求新策略对旧策略概率为零的动作不赋正概率（绝对连续性）；对于一般 Gaussian 分布，通常满足动作密度支持条件。重要性采样仅精确修正了**给定状态下的动作分布**，并未修正 $d_{\pi_\theta}$ 与 $d_{\pi_{\mathrm{old}}}$ 的差异。因此，它没有消除式 (13) 的状态分布近似误差。

### 10. 直接最大化 CPI 为什么危险？
- 对于正 Advantage 样本，$r_t\hat A_t$ 随 $r_t$ 增长：若 $\hat A=5$，$r=1.2,2,10$ 对应 $6,10,50$。代理目标似乎鼓励无限放大好动作的概率。但这些 Advantage 是根据旧策略计算的；如果新策略改变很大，旧估计不一定再可信。
- 尤其在机器人操作中，动作分布的一次较大改变可能引发接触切换、掉落甚至完全不同的未来状态访问。故 $L^{\mathrm{CPI}}$ 增大**不保证**真实 $J$ 增大。

### 11. KL Divergence 与 TRPO 约束
- $\delta$ 决定信赖域大小。其动机不是“策略改变越小越好”，而是**在一个代理目标足够可信的局部区域内寻找改进**。

### 12. TRPO 局部二阶近似与 Natural Gradient
- 方向 $F^{-1}g$ 正是 Natural Policy Gradient 的核心形式。实际训练不能显式反演一个巨大矩阵，因此需要 Fisher-vector product、共轭梯度、线搜索等技术；非正定或病态情况下还需阻尼。**PPO 的设计动机**：保留保守策略更新的思想，但避免 TRPO 的复杂二阶/约束优化。

### 13. 从 KL Penalty 到 Clipped Surrogate
- 但 $\beta$ 太小会限制不足，太大则更新过慢，还需要调整罚系数。PPO-Clip 改为限制“过大的概率比带来的额外目标收益”。设
- 常见起点为 $\epsilon=0.1\sim0.2$，但应当根据环境、动作维度和监测的 KL 调整。**这里的 `min` 与 `clip` 必须一起理解。**

### 14. 正 Advantage：好动作不能无限被奖励
- 当 $r_t>1.2$ 时，这个样本不再因为概率继续上升而增加代理目标，梯度在此方向上为零。**设计动机**：避免对看起来“好”的旧策略样本过度提高概率。

### 15. 负 Advantage：坏动作也不能无限被压低
- PPO 最大化目标，因此负 Advantage 时降低 $r$ 有利；但当 $r<0.8$ 时不再额外奖励进一步压低该动作的概率。

### 16. 为什么一定要有 `min`，而不是只用 `clip`？
- 假设只有 $\operatorname{clip}(r,1-\epsilon,1+\epsilon)\hat A$。若 $\hat A>0$、$r=0.5$、$\epsilon=0.2$，说明好动作的概率已经被错误地大幅降低，但单独的 `clip` 会输出 $0.8\hat A$，在 $r<0.8$ 区域梯度为零，无法纠正错误方向。
- 加入 `min` 后，由于 $r\hat A<0.8\hat A$，实际使用原始项 $r\hat A$，因此仍有正梯度推动 $r$ 回升。负 Advantage 下的错误方向同理。
- 而且由 $\min(x,y)\le x$，逐样本成立 $L^{\mathrm{CLIP}}\le L^{\mathrm{CPI}}$：这是对**未裁剪代理目标**的保守下界，**不等于对真实回报 $J$ 的严格下界**。

### 17. 从梯度看 PPO 在何处停止更新
- 当 $\theta=\theta_{\mathrm{old}}$，$r_t=1$，因此初始局部梯度与 CPI/Advantage Policy Gradient 一致（差相应归一化常数）。**PPO 不改变初始策略改进方向，而是在重复更新、概率比逐渐偏离 1 时抑制过大更新收益。**

### 18. PPO 不能保证 Ratio 或 KL 被硬性约束
- $\epsilon=0.2$ **不意味着**更新后始终有 $0.8\le r_t\le1.2$。Clipping 修改的是损失，而不是把策略投影到可行集合。共享神经网络参数会同时影响其他状态和样本；多个 Mini-batch Epoch 后，平均 KL 依然可能过大。
- 并使用 Target-KL Early Stopping，必要时结合学习率调整、Gradient Clipping。需要分清三种裁剪：**Ratio Clipping** 控制代理收益；**Gradient Clipping** 控制梯度范数；**Action Clipping** 限制真实执行动作范围。三者不是一回事。

### 19. Monte Carlo Advantage 的动机与代价
- PPO 中使用的 $\hat A_t$ 不是凭空给定。按定义 $A^\pi=Q^\pi-V^\pi$，最直接的方法是把样本回报 $G_t$ 作为 $Q^\pi$ 的样本估计：
- 对完整终止轨迹，在正确策略分布下，$G_t$ 的条件期望等于 $Q^\pi(s_t,a_t)$。它不需要用 Critic 对未来进行自举，因此目标相对直接。然而，如果抓取任务直到第 100 步成功才给出奖励，早期动作的 $G_t$ 会受到大量后续随机因素影响，梯度方差可能很大。
- **问题**：能否尽早利用较少步数的信息估计 Advantage，而不依赖整条未来轨迹？

### 20. 由 Bellman 方程得到 One-Step TD Advantage
- 它只需要一个转移样本 $s_t,a_t,r_t,s_{t+1}$。未来随机回报被 $V_\phi(s_{t+1})$ 代替，通常可以降低方差；代价是 Critic 不准确时会引入自举偏差。对于真正终止状态，未来价值为零；对于人为时间截断，则通常仍需 Bootstrap。

### 21. 从 One-Step 推导 N-Step Advantage
- 较小 $n$ 更多依赖 Value Bootstrap，较大 $n$ 更多依赖真实未来奖励。**GAE 的出发点**：不要在单一的 $n$ 上做硬选择，而是平滑组合多个 N-Step 估计器。

### 22. GAE 的指数权重与求和交换推导
- **两个极端**：$\lambda=0$ 时只剩 $\delta_t$，即 One-Step TD；$\lambda\to1$ 时趋于所有后续 TD Residual 之和。对于完整终止轨迹，$\lambda=1$ 对应 $G_t-V(s_t)$。实用 PPO 常把 $\gamma=0.99,\lambda=0.95$ 作为起点。
- GAE 并非数学上保证任何情况下方差都更低。它提供可调的偏差—方差折中：$\lambda$ 较小通常更依赖 Critic，$\lambda$ 较大通常更依赖长期采样回报。

### 23. GAE 的 $O(T)$ 反向递推
- 这样从 $T-1$ 向前循环一次就能完成全部计算，复杂度为 $O(T)$。固定长度 Rollout 的最后一个状态若并未真正终止，应使用 $V(s_T)$ Bootstrap；而递归不能跨越一次 Episode Reset 错误地把下一条 Episode 的 Advantage 累加进来。实现时应区分 **terminated（真实终止）**、**truncated（外部时间限制）**和 **Rollout Boundary（采样段边界）**。

### 24. 用 GAE 构造 Critic 训练目标
- 这里 $V_{\phi_{\mathrm{old}}}$ 是计算这一批 Rollout 目标时保存的旧 Value，整个 PPO 更新阶段必须视为常量。这一技巧让 Actor 的 Advantage 估计与 Critic 的回归目标保持一致。

### 24.1 Critic 的学习信号：Bellman Target 与半梯度
- Critic 不知道真实的 $V^{\pi_{\mathrm{old}}}(s)$，但可以从旧策略产生的样本 $(s_t,a_t,r_t,s_{t+1})$ 构造近似监督信号。对于不是真正终止的下一状态，一步自举目标为
- 若 $d_t=1$ 代表真实的 MDP 终止，则使用 $y_t^{\mathrm{TD}}=r_t+\gamma(1-d_t)V_{\phi_{\mathrm{old}}}(s_{t+1})$。人工时间上限、Rollout 切分和真正终止不能直接使用同一个 Mask：若环境只是截断而非终止，应从截断前的真实最后观测 Bootstrap，不能误用 Reset 后的状态。
- 这就是常说的 **Semi-Gradient TD**：目标中的旧 Critic 值不接受本次反向传播；但预测项 $V_\phi(s_t)$ 接受梯度。若让梯度同时穿过目标 $V_\phi(s_{t+1})$，优化的就不再是通常的固定目标 TD 回归。注意：PPO **通常不要求**像 DQN 那样再维护一个长期滞后的 Target Network；一次 Rollout 内保存旧值并固定回归目标即可。

### 24.2 为什么 PPO 常用 TD($\lambda$) Return，而非仅用 One-Step TD？
- 在采样段尾部用合适的 $V_{\mathrm{old}}(s_T)$ 初始化 Bootstrap；遇到真正终止则令后续回报为零。$\lambda=0$ 退化为 One-Step TD Target；对完整终止轨迹，$\lambda=1$ 退化为 Monte Carlo Return。中间值同时利用多步奖励与 Bootstrap，这既可作为 Actor 的 Advantage 信号，也可形成 Critic 的回归目标。
- **关键区分：**“计算 GAE 的旧 Value”与“当前要训练的 $V_\phi$”是两个时间快照；PPO 一轮优化中，$\hat A_t$、$\hat R_t^\lambda$ 和旧动作 Log Probability 均固定，即使 Critic 参数已更新也不在同一轮内偷偷重算它们。

### 25. Actor Loss
- 如果 $\hat A_t$ 通过当前可训练 Critic 的计算图产生，应在 Actor Loss 中对其 `detach`，避免无意把 Actor 更新传播到 Advantage 目标。

### 25.1 Actor 没有正确动作标签，为什么仍能学习？
- 行为克隆需要专家标签 $a_t^*$，PPO 不需要。它只有自己采样的动作及其**相对质量** $\hat A_t$。先看未裁剪代理目标：
- 对参数做梯度下降后，神经网络会改变许多状态与动作的概率，因此上面讨论的是**单样本、局部的梯度贡献**，不保证某个动作最终概率必然按该方向变化。Clipping 只在样本的概率比朝有利方向变化过多时，停止提供额外收益；第 17 节已经给出精确的分段梯度。

### 25.2 一个 Actor 更新数值例子
- 设某个采样动作在旧策略下的概率为 $\pi_{\mathrm{old}}(a_t\mid s_t)=0.20$，$\epsilon=0.2$，$\hat A_t=+2$。若新概率变成 $0.22$，则 $\rho_t=1.1$，该样本的未裁剪收益为 $2.2$；若变成 $0.30$，则 $\rho_t=1.5$，PPO-Clip 对该样本只计 $1.2\times2=2.4$，进一步增大这一概率不再增加其代理收益。对于负 Advantage，过度**降低**概率时也出现相应平台。这里为了直观以离散动作的概率作例子；连续 Gaussian Policy 应使用**概率密度**与联合 Log Probability，而非单点概率。

### 26. Critic Loss
- 也可以直接回归 Monte Carlo Return。某些实现另设 Value Clipping 或 $\tfrac12$ 系数，但它们不是 PPO-Clip 目标的必要组成。Critic 过差会导致 Advantage 的符号或量级不准确，因此 PPO 的训练稳定性很大程度依赖 Value Function 的估计质量。

完整推导、公式与配套实验见课程原文：[PPO / 行动者–评论家 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Proximal Policy Optimization Algorithms (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [Trust Region Policy Optimization (arXiv:1502.05477)](https://arxiv.org/abs/1502.05477)
- [High-Dimensional Continuous Control Using Generalized Advantage Estimation (arXiv:1506.02438)](https://arxiv.org/abs/1506.02438)
- [Stable-Baselines3 PPO 文档](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)

## 关联技能点

→ `rl-pg`、`rl-mdp`、`a2c`、`rl-lib`、`rl-agent`、`dpo`
