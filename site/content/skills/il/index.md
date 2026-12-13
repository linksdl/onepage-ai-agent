+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模仿学习"
skill_id = "il"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "模仿学习（Imitation Learning）：行为克隆 BC、DAgger、逆强化学习 IRL、生成对抗模仿学习 GAIL、从观察模仿、第三视角/单样本模仿、Diffusion Policy。以经典论文与综述为主体，含方法对比、公式、面试追问链与公开资源。"
math = true
+++

# 模仿学习（Imitation Learning）

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`il`

## 技能概述

模仿学习让智能体从**专家示范**中学习策略，而不（或很少）依赖环境奖励信号——解决强化学习中"奖励函数难设计"的痛点。三条主线：**行为克隆**（监督学习直接学动作）、**逆强化学习**（先从示范反推奖励，再做RL）、**对抗式模仿**（让判别器区分专家/智能体，生成器骗过判别器）。在机器人、自动驾驶端到端、VLA 中大量使用。

```mermaid
flowchart TD
    A[专家示范轨迹] --> B[行为克隆 BC<br/>状态→动作监督学习]
    A --> C[逆强化学习 IRL<br/>反推奖励函数]
    A --> D[对抗模仿 GAIL<br/>判别器+生成器]
    B --> E[DAgger<br/>交互式纠错]
    D --> F[GAIL/InfoGAIL]
    A --> G[从观察模仿<br/>无动作标签]
    G --> H[第三视角/单样本模仿]
    B --> I[Diffusion Policy<br/>扩散建模多峰动作]
```

## 一、行为克隆（Behavior Cloning, BC）

把专家轨迹 $\{(s_t,a_t)\}$ 当成监督学习样本，学一个策略 $\pi_\theta(a|s)$ 最小化动作负对数似然：

$$
\theta^*=\arg\min_\theta\sum_t -\log \pi_\theta(a_t|s_t)
$$

- **优点**：简单、稳定、不需要与环境交互；
- **缺点**：**协变量偏移（covariate shift）**——训练只见专家状态分布，测试时一旦偏离，误差 cascades 越滚越大（分布偏移问题，见 `distribution-shift`）；只能学到示范覆盖的状态。

**Diffusion Policy**：把动作序列生成建模成条件扩散过程，逐步去噪出动作，能表达**多峰动作分布**（同一状态多种合理动作），在机器人操作上效果显著优于简单 BC。

## 二、DAgger（Dataset Aggregation）

解决 BC 的协变量偏移：迭代地让当前策略在环境中运行，收集**自己访问到的状态**，请专家对这些状态标注动作，加入数据集重训。

1. 用专家数据训 $\pi_0$；
2. $\pi_t$ 运行，收集其访问的状态 $s$（不管动作好坏）；
3. 专家给这些 $s$ 标注专家动作 $a$；
4. 聚合数据 $\mathcal{D}\leftarrow \mathcal{D}\cup\{(s,a)\}$，重训 $\pi_{t+1}$。

代价：需要专家持续在线标注（成本高），但显著缓解分布偏移。

## 三、逆强化学习（IRL）

不直接学策略，而是假设专家在**优化某个未知奖励函数**，先从示范反推奖励，再用 RL 优化这个奖励：

$$
\max_R \sum_t \mathbb{E}_{\pi_E}[R(s_t,a_t)] - \mathbb{E}_{\pi}[R(s_t,a_t)] \quad (\text{专家奖励高于当前策略})
$$

经典方法：最大熵 IRL、最大边际 IRL。**难点**：奖励函数不唯一（很多奖励都能解释同一示范，歧义性），需要正则/先验约束。

## 四、生成对抗模仿学习（GAIL）

Ho & Ermon 2016：类比 GAN，让**判别器 D(s,a)** 区分"专家轨迹"与"智能体轨迹"，策略（生成器）学着产生让 D 误判为专家的轨迹：

$$
\min_\pi\max_D \ \mathbb{E}_{\pi_E}[\log D(s,a)] + \mathbb{E}_{\pi}[\log(1-D(s,a))] - \lambda H(\pi)
$$

- 无需手工设计奖励、无需访问专家奖励信号；
- 判别器的输出可当作"学习到的奖励"供 RL 优化；
- 变体：InfoGAIL（ latent 变量学多样性行为）、 AIRL（可迁移奖励）。

## 五、从观察模仿（Imitation from Observation）

很多场景**拿不到专家动作标签**（只有视频）。方法：
- **状态到状态映射**：学"当前状态→专家下一状态"，再用逆动力学推动作；
- **上下文翻译**（Context Translation）：把专家视频风格翻译成机器人可执行的动作；
- **时间对比网络（TCN）**：自监督学多视角视频表征，用时间同步信号对齐专家与智能体状态。

**第三视角模仿（Third-Person IL）**：专家示范来自第三人称视角（如摄像头拍人），智能体是第一人称（机器人视角），需做视角/本体映射。**单样本模仿（One-shot IL）**：只看一次示范就能复现，常结合元学习。

## 六、与相关范式的关系

| 范式 | 监督信号 | 是否需要奖励 | 代表方法 |
|---|---|---|---|
| 行为克隆 BC | 专家(state,action) | 否 | BC / Diffusion Policy |
| DAgger | 专家在线纠错 | 否 | DAgger |
| 逆强化学习 IRL | 专家轨迹 | 反推奖励 | MaxEnt IRL |
| 对抗模仿 GAIL | 专家轨迹 | 判别器隐式给出 | GAIL / AIRL |
| 从观察模仿 | 专家视频(无动作) | 否 | TCN / Context Translation |
| 强化学习 RL | 环境奖励 | 是 | PPO / DQN（见各RL技能） |

## 面试追问链

1. **BC 的核心缺陷是什么？怎么缓解？** 协变量偏移——训练分布与测试分布不一致，误差累积。用 DAgger 让专家标注策略自己访问到的状态，或在数据里注入噪声增强覆盖。
2. **DAgger 为什么要专家在线标注？** 因为要纠正策略在**自己访问状态**上的错误，这些状态专家原始示范里没有；代价是标注成本高。
3. **IRL 为什么有歧义性？** 多个奖励函数都能让专家行为成为最优（如常数奖励也能"解释"），需最大熵原则/先验/正则来约束解空间。
4. **GAIL 和 GAN 的类比？** GAIL 的判别器区分专家/智能体轨迹（类比GAN判别真伪图），策略是生成器产出轨迹骗过判别器；判别器输出可当 reward 供RL优化。
5. **为什么 Diffusion Policy 比普通 BC 强？** 动作往往多峰（同一状态多种合理动作），MSE 回归会平均成"折中动作"；扩散模型能表达多峰分布，采样出真正合理的动作。
6. **从观察模仿难在哪？** 没有动作标签，需解决"状态转移→动作"的逆动力学 + 视角/本体差异映射。

## 公开资源

- Imitation Learning 综述（Hussein et al. 2017）：<https://arxiv.org/abs/1705.08841>
- GAIL 原论文（Ho & Ermon 2016）：<https://arxiv.org/abs/1606.03476>
- DAgger 论文（Ross et al. 2011）：<https://www.ri.cmu.edu/pub_files/2011/4/Ross-Algorithms-Incurring-Expert-Annotations.pdf>
- Diffusion Policy（Chi et al. 2023）：<https://arxiv.org/abs/2303.08737>
- CS234 Imitation Learning 讲义：<http://cs234.stanford.edu/lectures/lecture-13-imitation-learning.pdf>

## 关联技能点

→ `dagger`、`gail`、`rl-pg`、`vla`、`offline-rl`、`distribution-shift`

<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：模仿学习和 VLA（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 8「模仿学习和 VLA」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`模仿学习和VLA`、`1. 模仿学习基础：BC 与 DAgger`、`1.1 一个统一的学习对象`、`1.2 Behavior Cloning：监督拟合及其边界`、`1.3 DAgger：在策略实际访问的状态上得到专家标签`、`1.4 人类干预式纠错：HG-DAgger、IWR 与 RaC`、`2. 动作块与生成式模仿学习`、`2.1 Action Chunking：预测长度并非执行长度`、`2.2 ACT：Transformer + 条件 VAE`、`2.3 Diffusion Policy 与 Flow Matching`、`2.4 RDP：动作块之外还需要高频接触反馈`、`3. 从模仿学习到视觉–语言–动作模型（VLA）`、`3.1 VLA 扩展了条件，并不取代 BC`、`3.2 两类常见动作头`、`3.3 数据与部署接口必须保持一致`、`4. 实时动作执行：从 RTC 到未来状态补偿`、`4.1 两种时间，三个长度`、`4.2 RTC 与 Training-Time RTC：先处理动作前缀`、`4.3 VLASH：执行时状态与预测时状态对齐`、`4.4 FutureRTC：进一步考虑未来视觉表征`、`4.5 RDP 与 RTR：不是所有实时问题都一样`、`4.6 实际系统怎样组合`、`参考文献与延伸阅读`

**讲义核心判断**：
- 本讲结论： 模仿学习不仅是“学会预测动作”。完整链路需要正确的监督分布、可表达多峰动作的生成器、对任务有条件的 VLA，以及能在机器人实际时钟下安全、及时执行的闭环系统。

完整推导、公式与案例见课程原文：[模仿学习和 VLA · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。
