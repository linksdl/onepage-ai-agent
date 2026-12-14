+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA 在线 RL 后训练"
skill_id = "vla-rl"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 21
description = "VLA 在线 RL 后训练：成功信号组内优势、Flow-Noise/SDE、专家干预与数字孪生抗过拟合。"
math = true
+++

# VLA 在线 RL 后训练

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla-rl`

## 技能概述

VLA 模仿学习受限于示范覆盖，遇到新物体、姿态和扰动容易失败。在线强化学习用任务成功信号继续优化策略，但真实机器人采样昂贵且安全约束强。SimpleVLA-RL 用 0/1 成功信号做组内相对优势，πRL 通过 Flow-Noise/Flow-SDE 处理流匹配动作生成，HIL-SERL 引入专家干预，数字孪生和生成式场景用于扩大覆盖并抑制过拟合。

主线：**示范预训练 → 在线采样 → 成功/干预信号 → 组内优势或流匹配 RL → 真机安全验证**。

```mermaid
flowchart TD
    A[VLA 模仿预训练] --> B[真机/仿真在线采样]
    B --> C{结果}
    C -->|成功| D[0/1 reward = 1]
    C -->|失败| E[reward = 0 或专家干预]
    D --> F[组内相对优势估计]
    E --> F
    F --> G[策略梯度/GRPO 更新]
    H[Flow-Noise / Flow-SDE] --> G
    I[数字孪生/生成式场景] --> B
    G --> J[真机评测与安全过滤]
```

## 核心机制

### 1. 0/1 成功信号与组内优势

对同一任务采样一组轨迹 $\{y_1,\dots,y_G\}$，成功率奖励 $r_i\in\{0,1\}$：
$$
\hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)+\epsilon}
$$

这与 GRPO/RLVR 思路相似：无需价值网络，用组内相对成功衡量哪条动作更好。局限是组内全成功或全失败时没有有效梯度。

### 2. Flow-Noise / Flow-SDE

流匹配 VLA 动作头不是简单高斯策略，动作通过 ODE/SDE 生成。在线 RL 可通过：
- Flow-Noise：在流过程中注入结构化噪声，增加探索。
- Flow-SDE：把确定性流扩展为随机微分过程，使似然与策略梯度可计算。

关键是在保持动作平滑的同时获得足够探索。

### 3. 专家干预与 HIL-SERL

人类可在失败前接管：
- 干预片段成为高价值正样本。
- 干预前后状态标记危险边界。
- 策略学习"何时停止/求助"而不只是模仿动作。

HIL-SERL 类方案强调 human-in-the-loop 与离线/在线样本结合，提高样本效率。

### 4. 数字孪生与生成式场景

真实采样昂贵，需补充：
- 真机场景重建的数字孪生。
- 生成式场景扩展物体、光照和初始状态。
- 随机化 dynamics 避免仿真过拟合。
- 只在仿真中验证的动作仍需真机小步确认。

## 代码骨架

```python
def vla_rl_group_update(policy, tasks, group_size=6):
    for task in tasks:
        rollouts = [policy.rollout(task) for _ in range(group_size)]
        rewards = [float(r.success) for r in rollouts]
        advantages = group_normalize(rewards)
        loss = policy.grpo_action_loss(rollouts, advantages)
        policy.update(loss)
```

工程要点：
- 真机 RL 必须有安全层与人工急停。
- 成功判定器要可靠，错误 verifier 会直接教坏策略。
- 记录每组成功率，过滤全 0/全 1 无梯度组。
- 仿真增益必须通过真机 heldout 任务验证。

## 对比表

| 方法 | 信号 | 优点 | 风险 |
|---|---|---|---|
| 成功信号 GRPO | 0/1 完成 | 简单客观 | 稀疏、无梯度组 |
| Flow-Noise/SDE | 流模型探索 | 适配连续动作 | 数学与实现复杂 |
| 专家干预 | 人类接管 | 高效纠错 | 人力成本 |
| 数字孪生 RL | 仿真扩展 | 可大规模 | 迁移偏差 |

## 面试追问链

- **Q：VLA 在线 RL 为什么难？** → 采样昂贵、奖励稀疏、安全约束强、动作分布复杂。
- **Q：0/1 组内优势的来源？** → 类似 GRPO，用同任务多条轨迹的相对成功替代 critic。
- **Q：全成功或全失败怎么办？** → 过滤该组、调整任务难度或增加探索噪声。
- **Q：Flow-SDE 为什么适合流匹配动作头？** → 它在保持流生成结构的同时引入可控随机性，便于探索与似然计算。
- **Q：专家干预如何避免只学人类动作？** → 用干预点标记风险状态，并结合自主成功轨迹更新。
- **Q：数字孪生会不会导致过拟合？** → 会，需要动力学随机化和真机 heldout 验证。


<!-- course-full-migration:foundation-of-embodied-ai -->
## VLA 和 WAM 的后训练

**Post-training for VLA and WAM**

**VLA 与 World Action Model（WAM）的训练目标、算法接口和部署边界 · 2026 年 10 月**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [WAM-RL 原论文](https://arxiv.org/abs/2606.17906) · [RLinf 文档](https://rlinf.readthedocs.io/en/latest/) · [English](Embodied_Post_Training_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_Post_Training_ZH.pdf)

>
>
> WAM-RL 的具体方法和数据引自 [Qian et al., 2026](https://arxiv.org/abs/2606.17906)。

### 1. 后训练究竟训练什么？

**预训练（pretraining）**赋予模型跨任务的视觉、语言和动作先验；**后训练（post-training）**是在已有模型 $\theta_0$ 上，针对目标任务、机器人、数据分布或反馈信号进行进一步适配。SFT 和 RL 是按**优化信号**划分；VLA 和 WAM 是按**策略结构**划分，两个维度正交。

| 模型架构 | SFT：用带目标的监督数据 | RL：利用交互与回报优化 |
|:---|:---|:---|
| **VLA** | 微调视觉语言骨干、Action Expert 或适配器，拟合专家动作 | 直接优化生成器，或冻结生成器训练噪声、特征、残差 Actor |
| **WAM** | 学习未来视频/世界状态预测与视频到动作的映射；可使用在线成功轨迹 | 优化动作模型的实际执行一致性；在 WAM-RL 中同时以在线 Video SFT 适配世界模型 |

```mermaid
flowchart LR
  P["基础模型预训练"] --> S["SFT：示教或成功轨迹"]
  S --> R["RL：交互 / 回报 / 优化"]
  R -.->|"新的高质量轨迹"| S
  S --> V["独立评估与部署"]
  R --> V
```

*图 1：SFT 与 RL 可以交替执行，也可以联合安排；“先 SFT、后 RL”是常见路线，不是全部方法的硬性顺序。*

统一记号：$o_t$ 为当前观测，$g_t$ 为语言指令或任务目标，$A_t=(a_t,\ldots,a_{t+H-1})$ 为长度 $H$ 的候选动作块。实际执行的控制步数记为 $K$；通常 **$K\neq H$**。后训练需要分别回答：**监督目标是什么、可更新哪些权重、RL 奖励从哪里来、哪些数据能够重用、怎样保持预训练能力与安全性**。

<a id="post-section-02"></a>

### 2. SFT 与 RL：目标函数及相互关系

#### 2.1 监督微调：最大化示教或成功轨迹的可解释性

对于显式动作分布 $\pi_\theta$，VLA 的行为克隆可写作

$$
\mathcal L_{\mathrm{SFT}}^{\mathrm{VLA}}(\theta)
=-\mathbb E_{(o,g,A)\sim\mathcal D_{\mathrm{sup}}}
\log\pi_\theta(A\mid o,g).
$$

如果动作头是 Flow Matching 或 Diffusion，通常不直接最小化上式，而使用**速度场匹配**或**去噪损失**。例如在 $x_\tau=(1-\tau)x_0+\tau x_1$ 上，条件 Flow Matching 可以写成

$$
\mathcal L_{\mathrm{FM}}=\mathbb E_{x_0,x_1,\tau,c}
\big[\|v_\theta(x_\tau,\tau,c)-(x_1-x_0)\|_2^2\big],
$$

其中 $c=(o,g)$，$x_1$ 表示真实动作块或未来视频样本。这个公式给出了一个常用的线性插值训练目标；并非所有 Flow 模型都采用完全相同的路径。SFT 既可用于预训练后的任务专门化，也可在 RL 过程中利用**新产生的高质量轨迹**进行在线微调。

#### 2.2 强化学习：用奖励决定“哪个动作更好”

RL 典型目标为

$$
J(\pi)=\mathbb E_{\tau\sim\pi}\!\left[\sum_{t=0}^{T}\gamma^t r_t\right].
$$

SFT 拟合“数据中的动作或未来”；RL 提升“环境中得到的长期回报”。RL 可以超出示教分布，但依赖探索、奖励、价值估计和实际交互。实践中往往要在 RL 目标中加入模仿约束、参考策略约束或定期 SFT，以防遗忘和不稳定。

**关键区别**：Online/Offline 说明是否在训练期间新增环境数据；On-policy/Off-policy 说明学习器是否复用旧策略数据。因此 **Online 不等于 On-policy**。RL 中嵌入 Online Video SFT 也不意味着“世界模型正在做策略梯度优化”。

<a id="post-section-03"></a>

### 3. VLA 的 SFT 后训练

#### 3.1 模型和可训练层

VLA 的典型路径为 $\text{image} + \text{language} + \text{robot state}\rightarrow \text{visual-language features}\rightarrow \text{action chunk}$。采用离散动作 token 时，SFT 通常是 token 交叉熵；采用连续的 Diffusion / Flow Action Expert 时，SFT 通常是去噪或 Flow Matching。两种输出形式不能混用同一个 log-prob 实现。

| 可训练范围 | 作用 | 主要代价或风险 |
|:---|:---|:---|
| **全参数微调** | 适配模型所有可学习层 | 显存与优化成本高；原有能力易漂移 |
| **LoRA / Adapter** | 只更新低秩或附加参数 | 目标能力受适配容量与插入位置影响 |
| **只训练 Action Expert** | 保留视觉语言表征，专门调动作 | 视觉或语言表示不匹配时难以根治 |
| **冻结骨干 + 新动作头** | 面向新机器人动作空间或控制频率 | 需要认真核对动作单位、坐标系与时间语义 |

#### 3.2 怎样组织 SFT 数据

示教样本除了 $(o_t,g_t,A_t)$，还应包含机器人构型、动作表达（关节/末端）、归一化统计、采集频率、相机标定与时间戳。多任务 SFT 要合理平衡机器人、任务和成功/恢复轨迹；对真正需要闭环恢复的任务，**只看理想成功演示往往不够**。

SFT 的常见训练路径是：**原始多模态数据 → 坐标与时间对齐 → 动作块监督 → 选定可训练层 → 独立闭环评估**。要将它与后续的 RL 相接，必须使 observation、action、reward、done、版本号等语义一致。SFT 的损失降低并不能替代真实成功率或接触安全的评估。

<a id="post-section-04"></a>

### 4. VLA 的 RL 后训练：保留原课程的六类路线

VLA 的关键困难是：Diffusion / Flow 的**动作块概率密度及其 KL 未必易于精确计算**，所以直接套用 Gaussian PPO / SAC 可能不成立。对预训练生成器，最清晰的组织方式是按**更新哪一部分**分类。

```mermaid
flowchart TB
  P["预训练 VLA / Diffusion / Flow"] --> Q{"基础生成器是否更新？"}
  Q --> U["更新生成器 / Action Expert"]
  Q --> F["冻结生成器，训练额外模块"]
  U --> A["DPPO · OGPO · Q-VGM"]
  F --> B["DSRL · Residual RL · RL Token"]
```

*图 2：方法是并列的更新接口，不是先后依次执行的六个训练步骤。LoRA 和混合方案可能同时跨越多个接口。*

#### 4.1 直接更新生成器 / Action Expert

**DPPO：逐步去噪的策略梯度。** [DPPO](https://arxiv.org/abs/2409.00588) 将 Diffusion Policy 的去噪链转化为可优化的策略过程。PPO 的裁剪目标提供直观背景：

$$
L_{\mathrm{clip}}=\mathbb E\!\left[\min\!\left(
\rho\hat A,\operatorname{clip}(\rho,1-\epsilon,1+\epsilon)\hat A\right)\right].
$$

上式**不是 DPPO 的完整损失**；真实成本来自 On-policy Rollout、去噪采样与梯度计算，且更新过大时可能损害原技能。

**OGPO：借助 Off-policy Replay 优化生成过程。** [OGPO](https://arxiv.org/abs/2605.03065) 复用历史与新交互数据训练 Critic，再将价值信号传给生成器：**Replay → Critic / Advantage → Generator**。即便目标含有 PPO 风格项，也不能据此把 OGPO 归为 On-policy PPO；需要控制行为策略漂移、价值偏差与反向传播开销。

**Q-VGM：价值引导的 Flow Matching。** [Q-VGM](https://arxiv.org/abs/2606.08015) 用 Q 梯度构造局部速度场更新目标，作用于 Flow Action Expert，而不是通过完整 Flow 采样轨迹传播策略梯度。其价值学习结合离线 IQL 和在线 TD。**Q-VGM 更新生成器**，不能被归到冻结策略类。

#### 4.2 冻结生成器，训练轻量模块

**DSRL：学习采样噪声 / 潜变量 Actor。** [DSRL](https://arxiv.org/abs/2506.15799) 通过

$$
z\sim q_\phi(z\mid o,g),\qquad
A=G_{\theta_0}(o,g,z),\quad \theta_0\ \mathrm{fixed}
$$

优化一个比生成器小得多的 Actor。优点是减少可训练权重、保留预训练主体；限制是改善范围受**冻结生成器可到达的动作分布**约束。特定 Diffusion Policy 的噪声接口不能不经验证推广到任意 Flow/VLA。

**Residual RL：执行前对动作做受限修正。** 冻结生成器产生 $A_0$，残差 Actor 给出 $\Delta A_\phi$：

$$
A_{\mathrm{cmd}}=\operatorname{Safe}(A_0+\lambda\Delta A_\phi).
$$

Residual RL 是一种**策略组合架构**，并非指定唯一 PPO 或 SAC 优化器。部署时需要处理新旧动作块拼接、尺度、坐标系、接触稳定性与独立的限幅安全层。

**RL Token：在可读出的 VLA 特征上训练 Actor–Critic。** [RL Token](https://arxiv.org/abs/2604.23073) 建立紧凑特征接口后，在冻结主体特征网络的条件下进行轻量 Online Off-policy RL。建立特征接口可能需要前置的示教适配；RL Token 不等同于动作残差。

#### 4.3 VLA 方法对照

| 方法 | RL 更新对象 | 数据机制 | 主要条件与风险 |
|:---|:---|:---|:---|
| **DPPO** | Diffusion 生成器 | 主要 On-policy | Rollout 和去噪成本高 |
| **OGPO** | 生成式策略 | Online Off-policy | Replay 分布偏差与 Critic 精度 |
| **Q-VGM** | Flow Expert 速度网络 | Offline-to-Online | 局部价值梯度可靠性 |
| **DSRL** | 噪声/潜变量 Actor | 可 Off-policy | 生成器冻结、动作支持集受限 |
| **Residual RL** | 动作修正 Actor | 依所选优化器而定 | Chunk/控制安全与邻域限制 |
| **RL Token** | 特征 Actor–Critic | Online Off-policy | 特征语义一致性与前置适配 |

**选型顺序**：先检查原模型能否提供可训练的采样/动作接口，再检查数据能否复用、Critic 是否可信，最后比较计算与真实采样成本。不要将“全参/LoRA”“On/Off-policy”“Velocity Matching/Policy Gradient”三个独立维度混成一棵分类树。

<a id="post-section-05"></a>

### 5. WAM 的结构和 SFT 后训练

#### 5.1 WAM 为什么不是“另一种 VLA Action Head”？

以 WAM-RL 所研究的 **World-Action（WA）结构**为例，模型包含两个相互依赖的部分：

$$
\underbrace{\hat X_{t+1:t+H},\ z_t=f_\theta(X_{\le t},g)}_{\text{World Model：预测未来与潜在表征}}
\quad\longrightarrow\quad
\underbrace{A_t=\pi_\phi(z_t,o_t,g)}_{\text{Action Model：转换为可执行动作}}.
$$

这里 $X$ 表示图像/视频观测序列。**并非所有叫作 WAM 的模型都严格采用相同的两模块接口**；上式是理解 WAM-RL 的工作假设。与只以动作输出为主要训练目标的 VLA 相比，WA 结构把“预测接下来会看到什么”和“怎样让它发生”显式耦合。

```mermaid
flowchart LR
  I["当前视频 / 目标"] --> W["World Model"]
  W --> P["想象的未来视频 / Latent"]
  P --> A["Action Model"]
  A --> E["机器人执行"]
  E --> O["真实视频与轨迹"]
  O -.->|"Video SFT"| W
  O -.->|"Recon Reward → RL"| A
```

*图 3：WAM-RL 的两条不同更新路径：世界模型用成功视频做 SFT，动作模型用重建一致性奖励做 RL。*

#### 5.2 预训练后的 WAM SFT 有两个监督接口

第一种是**视频/世界模型监督**：给定过去的视觉观测，拟合未来视频或隐变量。第二种是**动作映射监督**：以真实机器人动作监督从 World Model latent 到 Action Model 的映射。在不同 WAM 架构中，视频与动作还可能采用联合生成损失。由此不能认为“WAM 的 SFT 只训视频，不训动作”。

针对 WAM-RL，本文重点解释它**后训练阶段**的 World Model 更新，即从新近在线成功轨迹中继续学习视频预测；作者在该阶段对 World Model 执行 SFT，对 Actor 执行 RL。其基本视频损失为

$$
\mathcal L_{\mathrm{video}}=
\mathbb E_{X_{1:T}\sim\mathcal D_{\mathrm{success}}}
\big[\ell(f_\theta(X_{<t}),X_t)\big],
$$

其中 $\ell$ 可以是 Flow Matching 或重建损失，$\mathcal D_{\mathrm{success}}$ 是在线采集并筛选成功的视觉轨迹。成功轨迹内部仍可能包含**失败后调整并最终成功**的片段，因此能够提供恢复动作对应的视频动态；但仅凭成功数据不代表覆盖全部失败模式。

#### 5.3 为什么需要潜空间 KL 正则化？

WAM 中 Actor 使用 World Model 的 latent。假如只用新视频更新 $f_\theta$，潜变量分布可能变化，旧 Actor 将看到不熟悉的表示。WAM-RL 为确定性中间特征构造**对角高斯近似**：

$$
q_\theta(z_t)=\mathcal N\big(z_t,\Sigma_\theta\big),\qquad
q_0(z_t)=\mathcal N\big(z_t^0,\Sigma_0\big),
$$

其中 $z_t=f_\theta(X_{<t})$，$z_t^0=f_{\theta_0}(X_{<t})$；$\theta_0$ 是冻结的参考世界模型。当前协方差按特征统计的 EMA 更新，参考协方差固定。这里的**高斯是为计算 KL 构造的近似，并不意味着确定性 latent 原本具有已知的真实概率分布**。

$$
\mathcal L_{\mathrm{WM}}
=\mathcal L_{\mathrm{video}}
+\lambda_{\mathrm{KL}}\,
\mathbb E_t\!\left[D_{\mathrm{KL}}\big(q_\theta(z_t)\|q_0(z_t)\big)\right].
$$

对角高斯可以解析计算 KL，约束世界模型逐步改善，而不使动作模型的输入表示突然漂移。**代价**是强约束可能限制世界模型摆脱原分布的能力；论文也将稳定性与适应性的张力列为局限。

<a id="post-section-06"></a>

### 6. WAM 的 RL 后训练：以 WAM-RL 为核心案例

#### 6.1 奖励针对“想象是否被执行出来”

在 WAM-RL 中，World Model 预测未来视频 $\hat X_{t+1:t+H}$，Actor 给出动作并在环境中执行，得到真实 $X_{t+1:t+H}$。用于 Actor 的密集重建奖励是

$$
r_t^{\mathrm{recon}}
=\operatorname{sim}\!\big(\hat X_{t+1:t+H},X_{t+1:t+H}\big).
$$

例如可用负的像素均方误差来实现 $\operatorname{sim}$。论文也对比 Optical Flow、DINOv2 和 V-JEPA2 特征的一致性。**这不是直接的任务成功奖励**：重建一致性衡量实际执行与想象未来的匹配，而非自动证明机器人已经完成用户任务。World Model 的任务相关性尤其重要；如果它预测了错误目标，忠实执行错误预测也可能获得高相似度。

#### 6.2 怎样把 Flow Action Model 接到策略梯度？

论文借助 Flow-SDE，将用于生成的确定性 Flow ODE 加入随机扰动，以得到具有可计算转移密度的采样过程：

$$
dx_\tau=v_\phi(x_\tau,\tau)\,d\tau+\sigma\,dW_\tau,
$$

$$
p_\phi(x_{i-1}\mid x_i)
=\mathcal N\big(x_{i-1};\mu_\phi(x_i,i),\sigma^2I\big).
$$

因而可以对**采样路径**的条件 log-prob 求和，并使用优势加权的策略梯度：

$$
\nabla_\phi J\approx
\mathbb E\big[\nabla_\phi\log p_\phi(\text{sampling path}\mid s_t)\,\hat A_t\big].
$$

此处刻意写作**路径似然**：多步采样路径的联合密度并不自动等于最终动作边缘分布的精确 log-prob；实际实现需沿论文指定的随机采样过程正确构建优化量。这也说明不能对任意确定性 Flow Head 直接照搬普通 PPO。

#### 6.3 两部分怎样共同进步？

WAM-RL 的协调思路可以整理为四个环节：

1. **预测**：当前 World Model 生成任务相关的想象未来，Actor 生成可执行动作。
2. **交互**：在环境中执行并收集真实视频、动作、成功与否等反馈。
3. **Actor RL**：用想象–实际的一致性定义密集奖励，更新动作模型的控制能力。
4. **World Model Online Video SFT**：筛选成功轨迹，对世界模型做视频监督更新；参考特征 KL 用于保持 Actor–World Model 兼容性。

这两种更新信号**不相同**：Actor 接收 RL 回报，World Model 接收监督视频损失与 KL。用“联合后训练（co-adaptation）”比“整个 WAM 都采用 RL 策略梯度”更准确。

#### 6.4 论文证据、对照和局限

[WAM-RL](https://arxiv.org/abs/2606.17906) 报告如下指定评测上的成功率：

| 对比方法 | LIBERO-Object | RLBench Water Plants |
|:---|---:|---:|
| 预训练 WA Base | 68% | 19% |
| 只进行 Actor RL（$\pi_{\mathrm{RL}}$） | 78% | 18% |
| **WAM-RL：Actor RL + World Model Online Video SFT** | **82%** | **22%** |

从表中能支持的结论是：在论文所报告的任务和设置中，**只优化 Actor 在较长时程任务上收益有限，联合改进世界预测和动作映射更有帮助**。论文没有给出足以确立跨所有 WAM、VLA 或机器人平台普适排名的证据。其实现以 Genie Envisioner-ACT 为基础，报告的训练配置是 **8 张 NVIDIA A800、约 8 小时**；这只是论文配方，不能当作“训练任何 WAM 的最低需求”。

在论文的**重建奖励消融（另一个比较设置）**中，RLBench Water Plants 的 Pixel MSE、Optical Flow MSE、DINO MSE、V-JEPA2 分别报告 **21%、19%、16%、17%**，而相同消融表中的 Base 为 19%、Actor-only 为 18%。这些数值应保留在消融上下文中，**不可擅自将 Pixel MSE 的 21% 与主表 WAM-RL 的 22% 当作同一行的对照**。

论文给出的局限包括：世界模型的 KL 约束限制快速适应；手工构造或预训练视觉特征的重建奖励不一定充分区分成功和失败；高维视频更新可能影响吞吐与协同稳定性。独立的真实任务奖励、鲁棒的失败恢复和跨机器人持续学习仍然是开放问题。

<a id="post-section-07"></a>

### 7. VLA 与 WAM 后训练：系统比较

| 维度 | VLA 后训练 | WAM 后训练（以 WAM-RL 为例） |
|:---|:---|:---|
| **主要结构** | 视觉语言特征 → Action Expert / Action Chunk | World Model 预测未来 → latent → Action Model |
| **SFT 对象** | 专家动作；离散交叉熵或连续生成损失 | 视频未来预测；可包含动作监督；WAM-RL 在线阶段重点更新 World Model |
| **RL 更新对象** | 生成器、LoRA、噪声 Actor、残差或特征 Actor | Actor 的执行映射；World Model 以 Video SFT 协同适配 |
| **RL 信号** | 成功、接触、进度、奖励模型或 Critic 等 | 论文采用想象–真实视频重建一致性奖励 |
| **训练稳定性** | 生成式动作 log-prob、Critic 偏差、旧技能保持 | 除 Actor 学习外，还需控制世界模型 latent 漂移 |
| **推理计算** | 取决于 VLM/Action Expert 大小与采样步数 | 通常额外涉及未来生成与动作映射，成本取决于实现与视频长度 |
| **学习成本** | 大模型反传、环境采样与 Replay 维护 | 还需训练/使用视频预测模块，可能产生额外显存和时延 |
| **优势假设** | 直接动作生成，部署链路较短 | 显式未来预测有助于建模长时程变化、偏差与恢复 |
| **关键风险** | 分布外操作和接触精度、长时程漂移 | 预测偏差、奖励错位、latent 不兼容和视频生成延迟 |

**关于算力的准确表述**：不能笼统说 WAM 一定比 VLA 更省算力或一定更贵。必须报告模型参数规模、视频/动作生成步数、分辨率、预测 horizon、GPU、批大小、真实交互小时数及成功率提升；上述 WAM-RL 的 8×A800 数字不构成跨模型的公平对比。**关于性能的准确表述**：单项 benchmark 上成功率较高，不代表零后训练的 WAM 在所有任务上都优于需要后训练的 VLA。

<a id="post-section-08"></a>

### 8. 两种模型共用的 Online RL 与 Actor–Critic 闭环

典型 Off-policy 系统存储 $\mathcal D=\{(o_t,A_t,r_t,o_{t+K},d_{t+K},K)\}$。对动作块执行后的一个**教学版** Bellman 目标：

$$
y_t^{(K)}=\sum_{j=0}^{K-1}\gamma^j r_{t+j}
+\gamma^K(1-d_{t+K})\,\mathbb E_{A'\sim\pi}
\big[Q_{\bar\psi}(o_{t+K},A')\big].
$$

其中 $H$ 是生成的候选 Chunk 长度，$K$ 是真正在机器人上执行的步数。Replay、奖励折扣、时间戳、动作覆盖与 Critic 目标都应对应实际的 $K$。这个式子是**含折扣和终止标志的简化教学抽象**，不等于 SAC、OGPO 或 WAM-RL 的完整损失。

```mermaid
flowchart LR
  P["策略 v"] --> R["仿真 / 真机交互"]
  R --> D["有时间戳与版本的 Replay"]
  D --> L["Learner：SFT / Critic / RL"]
  L --> G["独立评估 / 门禁"]
  G -.->|"通过后升级 v+1"| P
```

*图 4：数据质量和部署门禁是后训练闭环的组成部分，而不是算法目标自带的保证。*

<a id="post-section-09"></a>

### 9. RLinf：保留原有 VLA 基础设施讨论，补充 WAM 边界

[RLinf](https://github.com/RLinf/RLinf) 可组织模型、环境采样、Actor–Learner、SFT/RL 训练、评测以及部分真机接入流程。它是理解**基础设施和算法分别负责什么**的代表，而不是所有“模型 × 算法 × 机器人”组合的即插即用证明。

#### 9.1 目前能从公开材料确认的 VLA 侧接口

| 公开案例/能力 | 该案例能说明什么 | 不能直接推出什么 |
|:---|:---|:---|
| [$\pi_0/\pi_{0.5}$ + PPO/GRPO](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/pi0.html) | 指定 VLA 的 On-policy RL 配方 | 任意 Flow Model 已有通用 Off-policy 接口 |
| [DSRL + 冻结 $\pi_0$](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/dsrl.html) | 冻结基础策略、训练噪声 Actor 的案例 | 新模型噪声接口无需改动 |
| [SAC-Flow](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/sac_flow.html) | 专用 Flow Actor 的 SAC 更新 | 冻结 $\pi_{0.5}$ 使用 SAC 已验证 |
| [RLT / RL Token](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/rlt.html) | 表示适配与轻量 Actor–Critic | 它是无须预处理的残差方法 |
| [RLinf-USER 与真机指南](https://rlinf.readthedocs.io/en/latest/rst_source/guides/realworld_robot.html) | 异步、多机器人、真机数据工作流的部分案例 | 新机械臂已完成驱动和安全验证 |
| [RTC](https://rlinf.readthedocs.io/en/latest/rst_source/guides/rtc.html) | 推理和动作执行重叠可降低等待 | 自动提供硬实时控制或安全保证 |
| [Adding a Robot](https://rlinf.readthedocs.io/en/latest/rst_source/extending/new_robot.html) | 机器人适配接口和开发路径 | 任意厂商 SDK、坐标系与手部控制即插即用 |

RLinf 已包含 SFT 与多类 RL 工作流，不能声称“它只支持 RL”或“不支持 Off-policy/真机”。然而，要接入一个新 WAM，仍需核验**World Model 视频训练、latent 提取、参考模型 KL、基于预测–执行一致性的奖励、Actor 梯度路径、时间对齐和资源调度**；原有 VLA 配方不等于 WAM-RL 已经在 RLinf 上完成端到端集成。

#### 9.2 从“VLA RL”扩展到“WAM SFT + RL”新增的系统接口

| 组件 | VLA 中常见需求 | WAM-RL 增量需求 |
|:---|:---|:---|
| **数据通道** | 观测、动作、奖励、终止标志 | 同步的未来视频、想象视频、成功轨迹标记 |
| **优化器** | Action Expert、Actor、Critic 更新 | 独立的 World Model Video SFT + Actor RL 调度 |
| **特征契约** | 动作头与视觉表征兼容 | World Model 更新前后 latent 分布受控，参考网络与 KL |
| **奖励** | 任务成功/进度/接触等 | 视频帧或表征的一致性与严格时间同步 |
| **推理服务** | VLA/Action Expert、Chunk、RTC | 视频预测缓存、Actor 翻译、额外延迟与显存预算 |
| **评估** | 成功率、失败恢复、技能保持 | 同时检查预测质量、执行一致性和真实任务结果 |

这里的“增量需求”是**依据 WAM-RL 方法推导的系统集成清单**，不是对 RLinf 当前仓库缺失功能逐项做出的代码审计结论。

#### 9.3 原课程中的 RLinf 训练侧缺口仍须保留

| 缺口 | 根本原因 | 接入新模型应检查什么 |
|:---|:---|:---|
| **模型 × 算法兼容性** | $\pi_{0.5}$ + PPO/GRPO、$\pi_0$ + DSRL、专用 Flow + SAC 是不同配方 | 可计算的路径概率、梯度路径、冻结范围与采样噪声 |
| **通用 Online Off-policy Flow/VLA** | Replay 数据复用要求 Critic 与生成器更新目标兼容 | 实际更新哪些参数、策略版本及 Replay 组成 |
| **接触任务 Critic 可信度** | 视觉遮挡、稀疏奖励及离策略偏差会放大 Q 误差 | Q 校准、失败样本、任务成功判断和风险约束 |
| **Action Chunk 的 RL 语义** | 生成长度 $H$ 与实际执行步数 $K$ 不一定相同 | $K$ 步奖励、$\gamma^K$、终止标志、时间戳和动作覆盖 |
| **计算与数据吞吐** | VLA 推理、仿真吞吐、分布式 Learner 和真机复位共同限制训练效率 | GPU-hours、Robot-hours、网络背压、Checkpoint 与复现 |
| **多任务技能保持** | 局部 Online RL 可能破坏已有能力 | 留出任务评测、SFT/Replay 比例、旧模型回退 |

这些既包括**已验证配方覆盖不足**，也包括**方法和系统可靠性的研究问题**；不能全部简化为“RLinf 尚未实现”。对 WAM 而言，前述挑战仍存在，另需解决世界模型与动作模型的双 Learner 调度、潜表示漂移和重建奖励可信度。

<a id="post-section-10"></a>

### 10. 真机部署与研究难题

训练奖励不能替代执行时的安全约束；仿真和真实机器人交互必须区分；模型生成频率与底层伺服频率也必须分离。

| 风险层 | 需要独立验证的指标或机制 |
|:---|:---|
| **实时控制** | 策略平均/P95/P99 延迟、网络抖动、Chunk 拼接不连续、底层频率 |
| **安全执行** | 关节限位、碰撞/电流阈值、Watchdog、急停、失联回退与人工接管 |
| **奖励可靠性** | 独立任务成功判定、视频重建奖励和真实任务成功的相关性、误报率 |
| **持续训练** | Replay 的来源与版本、旧技能回归、GPU/Robot-hours、人工复位成本 |
| **新硬件适配** | 厂商 SDK、CAN/RS485、ROS、关节/末端动作单位与故障复位接口 |
| **多模态感知** | 相机内外参、时间同步、遮挡时奖励置信度与 OOD 告警 |
| **灰度发布** | 异步候选权重的独立评测、策略版本、可回滚发布机制 |
| **WAM 特有问题** | 视频预测 horizon 与实际执行时延、latent drift、重建奖励被错误预测利用 |

需要避免五个错误等式：**Online = On-policy**、**冻结基础生成器 = 不需要训练**、**Velocity Matching = 全参微调**、**PPO/GRPO 案例 = Online Off-policy 案例**、**仿真成功 = 真机安全**。上述等式均不成立。

值得区分的开放问题包括：**低成本真机 Online Off-policy VLA**、**冻结大生成器时突破其动作支持集**、**接触任务可信 Critic**、**WAM World Model 与 Actor 的稳定共同适应**、**不牺牲实时性的长时程视频预测**、以及**跨机器人长期持续学习**。这些仍是研究问题，不应描述为某一框架“修改几个配置即可实现”。

<a id="post-section-11"></a>

### 11. 总结：一张选择路线图

| 已有模型与目标 | 优先考虑的后训练路径 | 特别核验 |
|:---|:---|:---|
| VLA 缺少目标任务的示教能力 | **VLA SFT**，优先对齐数据与动作语义 | Action Expert 训练目标、旧任务保持 |
| VLA 有基础技能但成功率不够 | **VLA RL**：依据更新接口选 DPPO / OGPO / Q-VGM / DSRL / Residual / RL Token | Rollout 成本、Critic、可执行 Chunk |
| WAM 预测未来不准 | **World Model SFT**；在线成功视频可提供恢复动态 | 视频预测误差、latent 与 Actor 兼容性 |
| WAM 预测合理但动作执行不可靠 | **Actor RL**，如 WAM-RL 的 reconstruction reward | 想象与执行严格对齐；奖励错位 |
| WAM 长时程错误积累或恢复不足 | **World Model SFT + Actor RL** 的协调后训练 | KL 稳定性、两模型同步更新与真实成功率 |

**核心判断**：SFT 解决“如何从高质量轨迹学习”，RL 解决“如何用反馈超越示教”；VLA 主要面向**动作生成器及其接口**，而 WAM-RL 面向**未来预测和动作落地的双组件协同**。是否需要 RL、哪部分可以冻结、以及训练成本如何，均取决于目标任务与模型架构，不能凭 VLA/WAM 名称一概而论。

<a id="post-section-12"></a>

### 12. 原始论文与扩展阅读

| 主题 | 原始资料 |
|:---|:---|
| **VLA/基础** | [PPO](https://arxiv.org/abs/1707.06347) · [SAC](https://arxiv.org/abs/1801.01290) · [Diffusion Policy](https://diffusion-policy.cs.columbia.edu/) |
| **更新生成器** | [DPPO](https://arxiv.org/abs/2409.00588) · [OGPO](https://arxiv.org/abs/2605.03065) · [Q-VGM](https://arxiv.org/abs/2606.08015) |
| **冻结/辅助接口** | [DSRL](https://arxiv.org/abs/2506.15799) · [RL Token](https://arxiv.org/abs/2604.23073) |
| **WAM 及其后训练** | [DreamZero](https://dreamzero0.github.io/) · [WAM-RL (arXiv:2606.17906)](https://arxiv.org/abs/2606.17906) |
| **训练与部署系统** | [RLinf](https://github.com/RLinf/RLinf) · [RLinf-USER](https://arxiv.org/abs/2602.07837) · [RTC](https://rlinf.readthedocs.io/en/latest/rst_source/guides/rtc.html) |

*资料截至 2026 年 10 月 20 日；公式与表格以教学结构呈现，论文数值均明确标注出处。*

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-3498f151 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 1 VLA模型概述bak

VLA-RL:通用机器人强化学习大班课
主 讲:Ryan
公众号:具身智能之心
1.1 VLA模型概述

主要内容
1 VLA模型是什么
2 VLA模型的核心结构有哪些
3 经典VLA模型

VLA模型是什么01

背景
具身智能之心
工业领域
科研领域
社会领域
教育领域
• 零部件搬运
• 发动机装配
• 机器人科学家
• 加速实验过程
• 家务助手
• 高效配送和物流
• 科研助理
• Dirty Work
机器人操作

背景
具身智能之心
机器人操作策略范式
基于规则的范式
基于学习的范式
视觉 视觉 + 语言 + 动作 (VLA)
视觉 + 动作

背景
具身智能之心
视觉-语言-动作模型 (VLA)

具身智能之心
视觉-语言-动作模型 (VLA)
物理本体 智能大脑 环境交互具身智能
本体:
传感器和执行器
大脑:
多模态大模型(MLLM)
交互:
实时的反馈和适应

具身智能之心
视觉-语言-动作模型 (VLA)
感知
规划
动作反馈
EAI 系统
环境变化
机器人动作
具身智能并非静态输出,而是智能体与物理世界之间持续进行的实时对话。

具身智能之心
视觉-语言-动作模型 (VLA)
Action Head
VLM VLA

VLA模型的核心结构有哪些02

VLA模型的核心结构
具身智能之心

12
文本推理
Zawalski, et al. Robotic Control via Embodied Chain-of-Thought Reasoning. CoRL 2024.
VLA模型的核心结构 —— 思维链推理
具身智能之心

13
Zhao, et al. CoT-VLA: Visual Chain-of-Thought Reasoning for  Vision-Language-Action Models. CVPR 2025.
视觉推理
predicting future image frames autoregressively as visual goals before generating a short action sequence
具身智能之心
VLA模型的核心结构 ——思维链推理

具身智能之心
视觉-语言-动作模型 (VLA)

经典的VLA模型03

具身智能之心
视觉-语言-动作模型 (VLA)
16
OpenVLA 2024.6
• Transformer 架构
• 全开源
π0  2024.10
• 基于Flow的动作专家
• 支持移动操纵
• FAST tokenizer
HELIX
Sys2
Infrequent
V-L
Semantic
Reasoning
7B VLM
Sys1
Fast
Reactive
Control
80M transformer
latent vector
HELIX 2025.2
• Transformer 架构
• 完整的上半身控制 (35个自由度)
• 多机器人协作
G0 Plus 2026.1
• 开放世界推理和闭环控制
的双系统

具身智能之心
视觉-语言-动作模型 (VLA)

具身智能之心
视觉-语言-动作模型 (VLA)
RT-2 OpenVLA
π0 Octo

具身智能之心
视觉-语言-动作模型 (VLA)
GR00T N1.5
NORA
π0.5
VLA-Adapter

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-24e37731 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 2 VLA训练范式-模仿学习30min

主 讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
1.2 VLA训练范式:模仿学习

主要内容
1 VLA模型的模仿学习
2 模仿学习的限制
3 强化学习RL的动机
4 讨论与交流

VLA模型的模仿学习01

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
4
OpenVLA 2024.6
• Transformer 架构
• 全开源
π0  2024.10
• 基于Flow的动作专家
• 支持移动操纵
• FAST tokenizer
HELIX
Sys2
Infrequent
V-L
Semantic
Reasoning
7B VLM
Sys1
Fast
Reactive
Control
80M transformer
latent vector
HELIX 2025.2
• Transformer 架构
• 完整的上半身控制 (35个自由度)
• 多机器人协作
G0 Plus 2026.1
• 开放世界推理和闭环控制
的双系统

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)数据采集
环境
观察 (多模态)
有效策略 / 遥操作物理交互 (安全性)
↺ 重置环境 (手动)
感知
动
作
交
互
状态
Action
反馈
状态 st+1
Cut
at
状态 st
物理
视觉
本体感知
触觉定位
力 ...

模仿学习
⚫ 利用专家演示样本
⚫ 监督学习
环境
观测
目标
预测未来动作
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
( ot, l, st, at )
条件行为克隆(BC / SFT)
数据轨迹
具身智能之心

模仿学习的限制02

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
视觉-语言-动作(Vision-Language-Action, VLA)机器人基础模型通常通过大规模人类专
家操作示范数据进行训练。 数据采集模式(主从臂、VR遥操、UMI采集手套等)
优点:
• 在多种物体和任务上具备一定的泛化性
• 样本效率高
• 少量样本迁移到新场景和状态
缺点1: 数据采集成本高
时间成本
➢ 约10,000 小时机器人数据
➢ 约 2年 的采集周期
...
...
人力成本
➢ 数百名专家示范员进行数据采集和数据
筛选
...
Open X-
Embodiment
资金成本
➢ 大约 60万美元 用于雇佣专
家示范人员

最困难
最少
9
真实世界数据集
真实-模拟-真实 合成数据
最简单 最
大
仿真数据集
触觉数据集
• 接触丰富
• 成本极高
• 103 轨迹
人类视频数据集
• 真实物理接触的动作
• 高保真
• 耗时
• 106 轨迹
• 较纯方针更有保真度
• 物理近似
• 106 + 轨迹
• 纯方针交互
• 模拟-真实差距大
• 109+ 轨迹
• 视觉差距大
• 弱动作监督性
• 104 小时
具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)数据采集

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
分布内场景
分布外场景
缺点1: 在分布外物体状态下容易失败

强化学习RL的动机03

具身智能之心
强化学习模仿学习
细粒度操作
物体 / 任务 泛化
学的更快
表现更好
视觉-语言-动作模型 (VLA) – 模仿学习 (IL) vs 强化学习 (RL)

视觉-语言-动作模型 (VLA) – 模仿学习 (IL) vs 强化学习 (RL)
强化学习模仿学习
⚫ 利用专家演示样本
⚫ 监督学习
⚫ 和环境交互获得样本
⚫ 非监督学习
环境
动作
观测
目标
奖励
环境
动作
观测
目标
无反馈
预测未来动作 探索和利用平衡
具身智能之心

视觉-语言-动作模型 (VLA) – 强化学习 (RL)
具身智能之心

视觉-语言-动作模型 (VLA) – 强化学习 (RL)
具身智能之心
模仿学习:
强化学习:

具身智能之心
VLA+RL 视觉-语言-动作模型新训练范式
iReVLA
RLDG VLA-RL
RLinf
VLA-RFT
ProphRL
PLD
SOP
2024 2025 2026
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.

具身智能之心
VLA+RL 视觉-语言-动作模型新训练范式
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.

交流与讨论04

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-c3168b8a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 3 强化学习算法基础 30min

主 讲: Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
1.3 强化学习算法基础

主要内容
1 价值函数方法介绍
2 策略梯度方法介绍
3 ACTOR-CRITIC方法介绍

价值函数方法介绍01

强化学习背景
具身智能之心
Agent
Simulation
Environment
Action
RewardState
st+1 rt
Sample
at
Policy founction≈ç
State st
State-transition function

具身智能之心
强化学习背景
什么是好策略?
最大化累计奖励
定义:回报
定义:折扣回报
定义:动作-价值函数
定义:状态-价值函数
Wang Shusen, deep reinforcement learning

具身智能之心
价值函数方法介绍
定义:动作-价值函数
定义:最优动作-价值函数
Wang Shusen, deep reinforcement learning

具身智能之心
价值函数方法介绍
优化目标:获得最优的动作
挑战:如何获得最优动作-价值函数?
Actor
Learner
• Deep Q-Learning (DQN)
• Conservative Q-Learning (CQL)
• Calibrated Q-Learning (Cal-QL)
学习估计Q值
使用Q获取
更多样本
Wang Shusen, deep reinforcement learning

TD-Learning
具身智能之心
价值函数方法介绍 – Deep Q-Network
(Bellman)
Offline Actor-Critic Reinforcement Learning Scales to Large Models, 2024

问题:Q值过估计
具身智能之心
价值函数方法介绍 – Conservative Q-Learning (CQL)
离线数据buffer D中: 分布外动作: Q过估计
CQL Loss:降低分布外动作的Q值
Q-Transformer: Scalable Offline Reinforcement Learning via Autoregressive Q-Functions, 2024

具身智能之心
价值函数方法介绍 – Calibrated Q-Learning (Cal-QL)
问题:CQL过于保守
避免:
Cal-QL: Calibrated Offline RL Pre-Training for Efficient Online Fine-Tuning, 2024

策略梯度方法介绍02

具身智能之心
策略梯度方法介绍
定义:动作-价值函数
定义:状态-价值函数
策略梯度原理
估计
Wang Shusen, deep reinforcement learning

具身智能之心
策略梯度方法介绍
REINFORCE
优势函数
REINFORCE 更新幅度太大 TRPO Trust Region Policy Optimization
TRPO 计算开销大 PPO Proximal Policy Optimization
约束
Wang Shusen, deep reinforcement learning

具身智能之心
策略梯度方法介绍 - PPO
VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning, 2025

具身智能之心
策略梯度方法介绍 - DPO
DPO Direct Preference Optimization
NORA-1.5: A Vision-Language-Action Model Trained using World Model and Action-based Preference Rewards, 2025
直接把“偏好”变成了谁更应该比谁概率大,并通过 reference policy 的对比项实现隐式 KL 正则

具身智能之心
策略梯度方法介绍 - GRPO
GRPO Group Relative Policy Optimization
SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning, 2025
对同一个 prompt/状态 s,采样一组输出/动作得到对应奖励 Ri。用组内 baseline形成“相对优势”

Actor-Critic 方法介绍03

具身智能之心
Actor-Critic方法介绍
策略网络 (Actor) 价值网络 (Critic)
Actor
Learner
学习估计Q值
和环境交互
更多样本
Wang Shusen, deep reinforcement learning

具身智能之心
Actor-Critic方法介绍
Wang Shusen, deep reinforcement learning

具身智能之心
Actor-Critic方法介绍
Wang Shusen, deep reinforcement learning

具身智能之心
Actor-Critic方法介绍
更新Actor
Wang Shusen, deep reinforcement learning

具身智能之心
Actor-Critic方法介绍
更新Critic
Wang Shusen, deep reinforcement learning

具身智能之心
Actor-Critic方法介绍 - SAC
Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning, 2025

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-4277dfb6 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 4 VLA训练范式-强化学习 40min

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
1.4 VLA训练范式:强化学习

主要内容
1 从模仿学习到强化学习
2 马尔可夫决策过程建模
3 VLA-RL的多模态状态S建模
4 VLA-RL的动作空间A建模
5 VLA-RL的奖励R建模

从模仿学习到强化学习01

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)
分布内场景
分布外场景
缺点1: 在分布外物体状态下容易失败

5
Imitation Learning Reinforcement Learning
fine-grained manipulation
object / task generalization
learn faster
perform better
input
obs
prior state
instruction
tokenizer
de-tokenizer













grip
x

next-action prediction exploration & exploition tradeoff
具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL) vs 强化学习 (RL)

视觉-语言-动作模型 (VLA) – 模仿学习 (IL) vs 强化学习 (RL)
强化学习模仿学习
⚫ 利用专家演示样本
⚫ 监督学习
⚫ 和环境交互获得样本
⚫ 非监督学习
环境
动作
观测
目标
奖励
环境
动作
观测
目标
无反馈
预测未来动作 探索和利用平衡
具身智能之心

7
π0.6 ∗ 2025.11
• RECAP
• Offline-RL for finetune
• Advantage steering
VLA-RL 2025.5
• PPO
• Online-RL for finetune
• VLM-boosted reward
NORA 1.5 2025.11
• DPO
• Offline-RL with World Model
• Reward estimation via preference
具身智能之心
视觉-语言-动作模型 (VLA) – 强化学习 (RL)

具身智能之心
VLA+RL 视觉-语言-动作模型新训练范式
iReVLA
RLDG VLA-RL
RLinf
VLA-RFT
ProphRL
PLD
SOP
2024 2025 2026
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.

在线 RL+VLA
具身智能之心
9
SimpleVLA-RL
Rlinf-VLA πRL
VLA-RL SimpleVLA-RL: Scaling VLA Training via Reinforcement LearningVLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning
πRL Online RL Fine-tuning for Flow-based Vision-Language-Action ModelsRLinf-VLA: A Unified and Efficient Framework for VLA+RL Training
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.

离线 RL+VLA
NORA − 1. 5
ReinboT Amplifying Robot Visual-Language Manipulation with Reinforcement Learning
A Vision-Language-Action Model Trained using World Modeland Action-based
Preference Rewards
a VLA That Learns From Experience
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.
CO-RFT Efficient Fine-Tuning of Vision-Language-Action Models through Chunked Offline Reinforcement Learning
π0.6 ∗
具身智能之心

测试时 RL+VLA
具身智能之心
Deng, et al. A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.
VLA-Reasoner
Hume TT − VLA
V-GPS Empowering Vision-Language-Action Models with Reasoning via Online Monte Carlo Tree Search Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance
On-the-Fly VLA Adaptation via Test-Time Reinforcement LearningIntroducing System-2 Thinking in Visual-Language-Action Model

马尔可夫决策过程建模02

具身智能之心
视觉-语言-动作模型 (VLA)
感知
规划
动作反馈
EAI 系统
环境变化
机器人动作
具身智能并非静态输出,而是智能体与物理世界之间持续进行的实时对话。

马尔可夫决策过程建模
具身智能之心
Agent
Simulation
Environment
Action
RewardState
st+1 rt
Sample
at
Policy founction≈ç
State st
State-transition function
MDP定义
优化目标:

多模态状态S建模03

多模态状态S建模
具身智能之心
状态组成
编码器
模态连接器
LLMs
图像
点云
语言
....
➢ Image encoder
➢ OpenCLIP-ConvNext-L
➢ CLIP-ViT-L/14
➢ EVA-CLIP-ViT-G/14
➢ OpenCLIP-ViT-G/14
➢ Audio encoder
➢ CLAP
➢ Multi-Modality encoder
➢ ImageBind-LLM
本体感知

多模态状态S建模
POMDP 问题
从MDP到POMDP:
常用常态建模:
Memory
TactilePointcloud
具身智能之心
RGB

多模态状态S建模
具身智能之心
状态分布漂移
专家策略与学习策略的状态访问分布:
训练分布是 ,部署是 ,造成分布偏移。
Learning to Manipulate Anywhere: A Visual Generalizable Framework For Reinforcement Learning, 2024

动作空间A建模04

动作空间A建模
具身智能之心
动作形式
Robot action a(t)
(x, y, z)
(yaw, pitch, roll)
Gripper
open / close
3
3
1
7=++ yaw
pitch
roll
x
z
y
open
close
高维、连续、语义条件

具身智能之心
动作空间A建模
Normalizing Flow 或 Diffusion:

奖励R建模05

奖励R建模
具身智能之心
奖励形式
• 稀疏奖励
Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning, 2025

具身智能之心
过程奖励模型
奖励R建模
• 距离、进展、阶段
• Potential-Based Reward Shaping
IG-RFT: An Interaction-Guided RL Framework for VLA Models in Long-Horizon Robotic Manipulation, 2026

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-6372925e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 1 模拟数据集与基准-40min

主 讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
2.1 模拟数据集与基准

主要内容
1 单臂操作基准
2 双臂操作基准
3 移动操作基准

最困难
最少
3
真实世界数据集
真实-模拟-真实 合成数据
最简单 最
大
仿真数据集
触觉数据集
• 接触丰富
• 成本极高
• 103 轨迹
人类视频数据集
• 真实物理接触的动作
• 高保真
• 耗时
• 106 轨迹
• 较纯方针更有保真度
• 物理近似
• 106 + 轨迹
• 纯方针交互
• 模拟-真实差距大
• 109+ 轨迹
• 视觉差距大
• 弱动作监督性
• 104 小时
具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)数据采集

单臂操作基准01

真实世界数据集
自我探索
不可扩展
机器人自己尝试
安全环境 (e.g.,干净理想的桌面)
机器人
强化学习
No large-scale dataset
需求:
用途:
示例:
缺点:
方法: 人类数据
Embodiment差距
任务启动的人类视频
相机
人类
模仿学习
Ego4D
5
遥操作
人类密集型劳动
人类操纵的演示
人类接口 (e.g., VR, 摇杆)
人+机器人
模仿学习
OXE, DROID
具身智能之心

6
模拟器数据
Simulators Isaac-sim SAPIEN MuJoCo
Developer Nvidia UCSD, Stanford DeepMind
Scene import Scanning, with
Omniverse scenes
Scene
reconstruction
Manual modeling
Open source Free but requires
NVIDIA account
Fully open-source Fully open-source
Notable
projects
Orbit Maniskill OpenAI Gym, D4RL,
Brax
Manipulation demo in Isaac-sim
• 数据采集:
• 人类遥操作
• 脚本驱动数据生成
• 自我探索
• Data Usage:
• 模仿学习, 强化学习
• 优势
• 能容忍失败和危险
• 精确的传感
• 大规模并行部署
• 缺点
• Sim-to-real 差距
• 场景有限
具身智能之心

RL-VLA 模拟器基准
具身智能之心
A Survey on Reinforcement Learning of Vision-Language-Action Models for Robotic Manipulation. Preprint 2025.

具身智能之心
单臂操作基准 - Libero
LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, 2023

具身智能之心
单臂操作基准 – Libero-Spatial
Libero-spatial
LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, 2023

具身智能之心
单臂操作基准 – Libero-Object
Libero-object
LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, 2023

具身智能之心
单臂操作基准 – Libero-Goal
Libero-Goal
LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, 2023

具身智能之心
单臂操作基准 - Libero
LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning, 2023

单臂操作基准 - ManiSkill
ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI, 2025
具身智能之心

单臂操作基准 - RoboCasa
ROBOCASA365: A LARGE-SCALE SIMULATION FRAMEWORK FOR TRAINING AND BENCHMARKING GENERALIST ROBOTS, 2026
具身智能之心

单臂操作基准 - CALVIN
CALVIN: A Benchmark for Language-Conditioned Policy Learning for Long-Horizon Robot Manipulation Tasks, 2022
具身智能之心

单臂操作基准 – Isaac Lab
Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning, 2025
具身智能之心

单臂操作基准 – MetaWorld
Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning , 2021
具身智能之心

双臂操作基准02

双臂操作基准:RoboTwin
具身智能之心
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

双臂操作基准:RoboTwin
具身智能之心
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

双臂操作基准:RoboTwin
具身智能之心
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

具身智能之心
双臂操作基准:RoboTwin
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

具身智能之心
双臂操作基准:RoboTwin
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

具身智能之心
双臂操作基准:RoboTwin
RoboTwin 2.0: A Scalable Data Generator and Benchmark with Strong Domain Randomization for Robust Bimanual Robotic Manipulation, 2025

具身智能之心
双臂操作基准:RoboTwin
SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning, 2025

移动操作基准03

具身智能之心
移动操作基准 - Behavior
BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with 1,000 Everyday Activities and Realistic Simulation, 2024

移动操作基准 - RoboCasa
ROBOCASA365: A LARGE-SCALE SIMULATION FRAMEWORK FOR TRAINING AND BENCHMARKING GENERALIST ROBOTS, 2026
具身智能之心

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-8b7dd027 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 1 VLA动作建模与RL优化

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
3.1 VLA动作建模与RL优化

视觉-语言-动作模型 (VLA) – 模仿学习 (IL) vs 强化学习 (RL)
强化学习模仿学习
⚫ 利用专家演示样本
⚫ 监督学习
⚫ 和环境交互获得样本
⚫ 非监督学习
环境
动作
观测
目标
奖励
环境
动作
观测
目标
无反馈
预测未来动作 探索和利用平衡
具身智能之心

马尔可夫决策过程建模
具身智能之心
Agent
Simulation
Environment
Action
RewardState
st+1 rt
Sample
at
Policy founction≈ç
State st
State-transition function
MDP定义
优化目标:

动作空间A建模
具身智能之心
动作形式
Robot action a(t)
(x, y, z)
(yaw, pitch, roll)
Gripper
open / close
3
3
1
7=++ yaw
pitch
roll
x
z
y
open
close
高维、连续、语义条件

具身智能之心
动作空间A建模
Normalizing Flow 或 Diffusion:

主要内容
1 自回归模型优化
2 生成式模型优化
3 双系统模型优化

自回归模型优化01

具身智能之心
Token-level 监督优化
VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning, 2025
VLA-RL VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning

具身智能之心
Token-level 监督优化
SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning, 2025
SimpleVLA-RL SimpleVLA-RL: Scaling VLA Training via Reinforcement
Learning

具身智能之心
自回归优化的问题和挑战
局限性
• 自回归 VLA 将机器人动作序列建模为逐步生成的 token 序列。
• 该方法可以直接输出动作概率,因此能够与强化学习目标自然结合。
• 然而,机器人控制本质上是连续控制问题,而自回归模型通常依赖离散动作 token 表示。
• 当动作 token 设计较为粗粒度时,模型难以表达精细的操作控制能力。
• 当动作 token 设计为细粒度时,不同 token 之间的区分度降低,动作预测难度显著增加。
• 因此,离散 token 表示在精细操作任务中往往难以同时兼顾控制精度与学习稳定性。
• 此外,自回归策略需要逐步生成动作序列,容易产生误差累积问题。
• 在长时序机器人任务中,早期动作预测误差会不断传播并影响后续控制决策。
• 同时,自回归模型主要关注局部 token 预测,难以有效建模完整动作轨迹的整体结构。
• 因此,在复杂机器人操控任务中,自回归策略往往难以保证稳定性和控制精度。
为了解决上述问题,近年来研究开始采用生成式策略模型,通过直接建模完整动作轨迹分布来提升机器人控制性能。

生成式模型优化02

具身智能之心
基于Diffusion的方案
ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy, 2025
ConRFT A Reinforced Fine-tuning Method for VLA Models via Consistency Policy

基于Diffusion的方案
DSRL: Steering Your Diffusion Policy with Latent Space Reinforcement Learning, 2025
DSRL Steering Your Diffusion Policy with Latent Space Reinforcement Learning
具身智能之心

具身智能之心
基于Flow-matching的方案
πRL Online RL Fine-tuning for Flow-based Vision-Language-Action Models

基于Flow-matching的方案
VLA-RFT Vision-Language-Action Reinforcement Fine-Tuning withVerified Rewards
in World Simulators
具身智能之心
ReinFlow
VLA-RFT: Vision-Language-Action Reinforcement Fine-tuning with Verified Rewards in World Simulators, 2025

具身智能之心
基于Flow优化的问题和挑战
局限性
• 生成式 VLA 通过建模动作轨迹分布,实现连续动作生成并提升控制稳定性。
• 然而,在强化学习优化过程中,生成式模型仍然面临若干关键挑战。
• 首先,生成式策略通常依赖近似密度模型或基于 loss 的生成代理进行训练。
• 这些模型在强化学习优化时往往只关注高奖励区域的局部更新。
• 因此,策略更新主要依赖局部采样得到的不完备学习信号。
• 这种局部优化过程难以准确反映真实动作分布的整体结构。
• 当策略与预训练行为策略之间存在偏差时,该偏差会在多步生成过程中逐渐累积。
• 在多轮策略更新后,这些累积误差可能逐渐扭曲原有的动作分布。
• 极端情况下,生成模型甚至可能导致动作分布的部分模式发生塌缩。
需要进一步设计更加稳定的架构,使高层任务规划与低层动作控制能够在强化学习中实现有效协同。

双系统模型优化03

双系统控制器的协调
Hume : Introducing System-2 Thinking in Visual-Language-Action Model , 2025
Hume Introducing System-2 Thinking in Visual-Language-Action Model
具身智能之心

具身智能之心
RL价值对齐
Steering Vision-Language-Action Models as Anti-Exploration: A Test-Time Scaling Approach, 2025
TACO Steering Vision-Language-Action Models as Anti-Exploration: A Test-Time Scaling Approach

具身智能之心
双系统模型优化的问题和挑战
局限性
• 双系统 VLA 架构通常由高层 VLM 规划器和低层 VLA 控制器组成。
• 高层模块负责语言理解与任务规划,而低层模块负责连续动作控制。
• 这种分层结构能够显著提升复杂任务的规划能力和控制灵活性。
• 然而,实现高层规划与低层控制之间的价值对齐仍然是一个核心挑战。
• 由于两层模块的表示形式和时间尺度存在显著差异,高层语言规划产生的价值估计往往难以直接指导低层控制策略。
• 这种异构表示可能导致任务规划目标与实际控制行为之间出现偏差。
• 在长时序任务中,这种偏差会在执行过程中不断累积。
• 最终可能导致高层规划与低层执行之间出现策略失配问题。
因此,需要通过强化学习机制对高层规划与低层控制之间的价值进行对齐,从而实现稳定的层级策略优化。

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-e3e76eb4 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 2.奖励信号设计与优化

主讲:Amos
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
3.2奖励信号设计与优化

主要内容
1REWARD基础概念
2
3奖励形式(稀疏、稠密)
奖励来源分类(内在、外在)
4经典论文解读

Reward基础概念01

r
强化学习
l和环境交互获得样本
l非监督学习
环境
动作
观测
目标
奖励
👍
探索和利用平衡
具身智能之心
Reward基础概念
奖励(Reward):
•稀疏奖励
稀疏奖励问题:
1.policy获得奖励困难,导致学习困难
2.价值难以估计,Q V 难以准确预估
解决办法:奖励塑形(Rewardshaping):

r
具身智能之心
Reward基础概念
奖励塑形(Rewardshaping):
通过设计奖励函数,使智能体在执行某些动作时获得中间奖励。
这种方法通过人为设计中间奖励来加速学习。
比如稀疏奖励转为稠密奖励
奖励黑客(Reward hacking ):
在强化学习中,智能体通过操控或滥用奖励机制来获得不符合
预期或有害的行为结果。这种现象发生在智能体为了最大化奖
励而采取了原本设计者并不希望它采取的策略或行动,通常这
种策略或行动是偏离目标的。

r
具身智能之心
Reward基础概念
正奖励(Positive Reward):
智能体做出期望的行为时,给予正向反馈,通常表示目标行为或结果。
负奖励(惩罚)(Negative Reward):
智能体做出不期望的行为时,给予负向反馈,通常表示需要避免的行为。
例如,在自驾车任务中,撞到障碍物会给予负奖励,促进智能体避免这种行为。
奖励折扣因子(Discount Factor, γ):
概念:折扣因子是强化学习中的一个重要概念,用来衡量未来奖励相较于当前奖励的重要性。折扣因
子值介于0 和1 之间,通常用符号γ(gamma)表示。折扣因子越大,表示智能体越重视长期奖励;
如果γ 越小,智能体越倾向于关注短期奖励。
应用:在长期规划中,折扣因子决定了智能体在选择动作时如何权衡即时奖励和未来奖励。比如,
γ=0.9 表示智能体会考虑未来奖励的90%。

r
具身智能之心
Reward基础概念
稀疏奖励(Sparse Reward):
概念:稀疏奖励是指在任务中奖励的数量非常少,可能只有在完成整个任务后才会得到奖励反馈。
例如,智能体可能在长时间的交互过程中,只有在达到目标时才收到奖励。
应用:这通常出现在长时间步骤的任务中,如训练一个自动驾驶模型时,只有在成功停车后才能获得奖励。
密集奖励(Dense Reward):
概念:密集奖励是指智能体在执行任务的每个时间步骤后都能获得反馈,
奖励分布较为频繁。通常这种情况可以帮助智能体更快地学习,因为它能够在每个时间步获取关于行为的反馈。
应用:例如,在控制任务(如跑步机器人)中,智能体在每个动作后都能获得奖励,帮助它调整每一步。

r
具身智能之心
Reward基础概念
稀疏奖励(Sparse Reward):
概念:稀疏奖励是指在任务中奖励的数量非常少,可能只有在完成整个任务后才会得到奖励反馈。
例如,智能体可能在长时间的交互过程中,只有在达到目标时才收到奖励。
应用:这通常出现在长时间步骤的任务中,如训练一个自动驾驶模型时,只有在成功停车后才能获得奖励。
密集奖励(Dense Reward):重点
概念:密集奖励是指智能体在执行任务的每个时间步骤后都能获得反馈,
奖励分布较为频繁。通常这种情况可以帮助智能体更快地学习,因为它能够在每个时间步获取关于行为的反馈。
应用:例如,在控制任务(如跑步机器人)中,智能体在每个动作后都能获得奖励,帮助它调整每一步。

r
具身智能之心
Reward基础概念
奖励平滑(Reward Smoothing)
•概念:奖励平滑是通过对奖励进行某种程度的平滑处理,以避免奖励反馈中的剧烈波动。
这种方法有助于避免在训练过程中由于奖励的剧烈变化而导致的训练不稳定。
•应用:奖励平滑可以通过将奖励在时间步骤上进行平均,或者使用一些方法来减少奖励的尖锐变化。
如设定平滑窗口

02 奖励来源(内在、外在)

r
具身智能之心
奖励来源
内在奖励(Intrinsic Reward)
是指智能体通过内在动机获得的反馈。
内在奖励通常是为了激发智能体的探索性、学习动机或促进智能体对环境的理解,
而不一定直接关联到任务的最终目标。内在奖励一般由智能体内部的机制生成,而
非外部的奖励函数。
•示例:
•在一些开放世界任务中,内在奖励帮助智能体在没有明确外部奖励的情况下
持续探索环境。比如,训练一个智能体让其在没有外部奖励的情况下,通过
内在动机(如探索、学习新技能)进行学习。
•Potential-Based Reward Shaping
势能函数可以是手动设计的,使用启发式信号如距离目标的距离和能量减少
2.探索驱动的奖励:
探索驱动的奖励通过为探索行为赋予额外的内在价值,
鼓励智能体探索新的或不确定的状态,这增强了智能体发现未知动态的能力,
并避免了过早收敛到次优策略。
1.基于潜力的奖励塑造(PBRS)
问题:尽管内在奖励具有自主性,
但它们与任务目标的明确对齐缺乏

r
具身智能之心
奖励来源
外在奖励(Extrinsic Reward)
外在奖励是由环境或任务的设计者明确提供的奖励,通常用于指引智能体实现某个
特定的目标或任务。外在奖励与智能体的目标直接相关,通常是通过一个奖励函数
来定义的。
特点:
•外在奖励是智能体在与环境交互时从环境中获得的反馈。
•通常是由任务设计者预先定义的,指引智能体完成特定目标。
•外在奖励是与智能体的行为或目标任务直接相关的,比如完成任务、击败敌
人、达成某个目标等。
示例:
•在一个机器人任务中,智能体如果按照正确路线移动到目标位置,会得到外
在奖励(如+10 分)
现有的方法可以根据其监督来源大致分为:
1.人类对齐奖励
2.模型生成奖励

r
具身智能之心
奖励来源
人类对齐奖励(Human-aligned Rewards):
人类对齐奖励代表人类的偏好,确保智能体通过策略更新与人类的价值观对齐,
从而更有效地实现人类需求。基于人类反馈的强化学习(RLHF)通过训练一个奖励模型,
该模型基于人类对行为对的偏好比较来进行学习。
SEED 应用RLHF通过评估反馈克服奖励稀疏性。
除了静态的偏好数据集,交互式方法在训练过程中主动询问人类反馈。
DemPref通过迭代地在策略生成的轨迹上查询偏好标签,提高了人类反馈循环中的样本效率
Sirius 和Transic使得人类能够在训练过程中细化学习到的奖励函数,从而提供人类在环中的奖励塑造。
Learning Reward Functions from Diverse Sources of Human Feedback: Optimally Integrating Demonstrations and Preferences

r
具身智能之心
奖励来源
模型生成奖励(Model-generated Rewards):
模型生成奖励主要利用预训练的基础模型,而不是人类反馈,旨在将智能体行为与基础模型中的常识对齐,
并实现跨多种环境的可扩展监督。
奖励翻译器(Reward Translator)将语言指令和交互数据转换为参数化的奖励代码,
将自然语言任务规范与机器人强化学习连接起来。
Eureka 通过LLM生成的提案和环境反馈迭代地演化奖励代码,通常在多样的操作技能中超越专家设计的奖励。
DVD 通过区分人类和机器人视频之间的任务相似性来学习多任务奖励,达到零-shot泛化。
VIPER 从专家演示中学习视频预测变换器,并使用模型的似然性作为奖励,
TeViR使用文本到视频的扩散模型生成预测的图像序列,并通过将它们与实际观察进行比较来计算奖励。
GVL 将奖励估计公式化为视频帧的时间排序
ReWiND通过回滚帧增强任务序列,以提高对失败的鲁棒性,
VLAC 通过与负样本的对比学习增强可解释性。
RoboCLIP、RL-VLM-F 和RG-VLM ,直接查询VLMs从图像观察和文本任务描述生成奖励,
展示了强大的生成能力来捕捉任务进展。这些方法的核心原则是奖励分布对齐:
当智能体的行为与从专家数据或互联网规模视频中学习到的分布匹配时,它们会获得更高的奖励。

03 奖励形式(稀疏、稠密)

r
具身智能之心
奖励形式
环境通常只能提供稀疏的二元成功奖励。
这意味着智能体仅在任务最终完成的那一刻才能获得正向反馈,而在漫长的探索过程中获得的奖励始终为零。
这种稀疏反馈导致了严重的策略收敛困难、梯度消失、极低的样本效率,以及在复杂状态空间中的探索停滞。
过程奖励(Progress Reward)的概念应运而生并在2024年至今迎来了爆发式的研究进展。
过程奖励旨在构建一种能够量化“当前状态距离目标达成还有多远”的度量函数,
它充当了连接稀疏终点与当前策略之间的桥梁,为智能体提供持续的、稠密的梯度信号。
Sparse reward  vs  Dense progress reward

r
具身智能之心
奖励形式
Dense ProgressReward

r
具身智能之心
奖励形式
Dense Reward

04 经典论文解读

r
具身智能之心
论文解读
Reward研究趋势:
1.从几何距离向语义距离的跨越
2.从启发式手工规则向视觉语言模型(VLM)驱动的演进

r
具身智能之心
论文解读
GVL:VLM来预测任务进度
稠密奖励/模型生成奖励

r
具身智能之心
论文解读
稠密奖励/模型生成奖励 Eureka:可接入openclaw的大模型生成reward

r
具身智能之心
论文解读
Rewind:倒放构建任务进度回退稠密奖励/模型生成奖励

r
具身智能之心
论文解读
SARM:长程任务,分阶段reward稠密奖励/模型生成奖励
https://hugging-face.cn/docs/lerobot/sarm
RA-BC,rewardmodel
简单有效的应用方式

r
具身智能之心
论文解读
SARM:长程任务,分阶段reward稠密奖励/模型生成奖励
https://hugging-face.cn/docs/lerobot/sarm

r
具身智能之心
论文解读
SARM:长程任务,分阶段reward稠密奖励/模型生成奖励
https://hugging-face.cn/docs/lerobot/sarm

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-04916528 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 2.奖励信号设计与优化（代码实战）

主讲:Amos
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
3.2奖励信号设计与优化(代码实战)

主要内容
1
2
3
SARM论文回顾
4
环境配置、数据准备
SARM代码解析
RA-BC(可选)

Lerobot安装01

r
具身智能之心
Lerobot安装
https://github.com/huggingface/lerobot
面向具身智能开源的全栈Codebase,包括数据、模型训练、模型评测部署

r
具身智能之心
Lerobot安装

r
具身智能之心
Lerobot安装
https://huggingface.co/docs/lerobot/installation
注意:ffmpeg7.X

r
具身智能之心
Sarm环境安装
pip install -e ".[sarm]"
Lerobot针对不同的方法有不同的环境,因此,需要通过以下命令单独安装sarm环境

r
具身智能之心
数据准备
lerobot/xvla-soft-fold
https://huggingface.co/datasets/lerobot/xvla-soft-fold/blob/main/videos/observation.images.cam_high/chunk-000/file-000.mp4

r
具身智能之心
数据准备

r
具身智能之心
数据准备
1.直接数据集使用代码加载
2.还可以直接拉取远程的数据到本地方式使用,需要额外配置lerobot仓库本地路径

SARM论文回顾02

r
具身智能之心
SARM论文回顾

r
具身智能之心
SARM论文回顾
https://hugging-face.cn/docs/lerobot/sarm
双head设计

r
具身智能之心
SARM论文回顾
SARM:长程任务,分阶段reward稠密奖励/模型生成奖励
https://hugging-face.cn/docs/lerobot/sarm

r
具身智能之心
SARM论文回顾

r
具身智能之心
SARM论文回顾
小技巧:可以提前缓存下CLIP对图像的编码特征,储存到数据集中,加速训练

r
具身智能之心
SARM论文回顾
SARM:长程任务,分阶段reward稠密奖励/模型生成奖励
https://hugging-face.cn/docs/lerobot/sarm

代码解析03

r
具身智能之心
代码解析:数据标注
1.是不进行任何标注。3是论文的sparse和dense两种形式,区别在于粒度是否更细致

r
具身智能之心
Sparse标注

r
具身智能之心
dense标注
区别在于粒度是否更细致

r
具身智能之心
双重标注
推荐大家跑第三种,双重模式

r
具身智能之心
双重标注复现

r
具身智能之心
双重标注复现

r
具身智能之心
效果可视化
VLM标注本身有局限性,
zero-shot标注效果偏差

r
具身智能之心
SARM代码解读(重点)
1.从LeRobot数据集读取视频episode;
2. 用Qwen3-VL 对每个episode 进行时间段标注(subtask 起止时间);
3.把标注写回数据集parquet;
4. 计算子任务时长先验(temporal proportions),先算平均再归一化;
5. 可视化并可选push 到Hub
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py
/meta/episodes/chunk-000/file-000.parquet:
新增文件:
Json样例:

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py
核心函数:

r
具身智能之心
SARM模型训练

r
具身智能之心
SARM模型训练

r
具身智能之心
SARM模型训练

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py
SARM 专属processor 在:`src/lerobot/policies/sarm/processor_sarm.py:484`。
训练中创建processor:`src/lerobot/scripts/lerobot_train.py:286`,
且SARM 会额外传`dataset_meta`:`src/lerobot/scripts/lerobot_train.py:263`。
核心步骤(按顺序):
1.`AddBatchDimensionProcessorStep`
2. `RenameObservationsProcessorStep`
3. `NormalizerProcessorStep`
4. `SARMEncodingProcessorStep`(核心)
5.`DeviceProcessorStep`

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py

r
具身智能之心
SARM代码解读(重点)
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py
Rewind数据增强:用于模拟进度回退的数据增强,
让模型学习到部分进度倒退,而不是一味的增加进度

r
具身智能之心
progress可视化

RA-BC03

r
具身智能之心
RA-BC(可选)
Reward-alignedbehaviorcloning

r
具身智能之心
RA-BC(可选)

r
具身智能之心
RA-BC(可选)

r
具身智能之心
RA-BC(可选)

r
具身智能之心
RA-BC(可选)

r
具身智能之心
RA-BC(可选)
Kappa参数需要针对自己数据集进行有效调整

r
具身智能之心
RA-BC(可选)
重要:Kappa参数需要针对自己数据集进行有效调整!

r
具身智能之心
RA-BC(可选)

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-8fecb15a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 3 过度建模

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
3.3 过渡建模

主要内容
1 基于物理的模拟器
2 基于学习的世界模型

基于物理的模拟器01

多模态状态S建模
具身智能之心
状态组成
编码器
模态连接器
LLMs
图像
点云
语言
....
➢ Image encoder
➢ OpenCLIP-ConvNext-L
➢ CLIP-ViT-L/14
➢ EVA-CLIP-ViT-G/14
➢ OpenCLIP-ViT-G/14
➢ Audio encoder
➢ CLAP
➢ Multi-Modality
encoder
➢ ImageBind-LLM
本体感知

多模态状态S建模
POMDP 问题
从MDP到POMDP:
常用常态建模:
Memory
TactilePointcloud
具身智能之心
RGB

真实世界数据集
自我探索
不可扩展
机器人自己尝试
安全环境 (e.g.,干净理想的桌面)
机器人
强化学习
No large-scale dataset
需求:
用途:
示例:
缺点:
方法: 人类数据
Embodiment差距
任务启动的人类视频
相机
人类
模仿学习
Ego4D
6
遥操作
人类密集型劳动
人类操纵的演示
人类接口 (e.g., VR, 摇杆)
人+机器人
模仿学习
OXE, DROID
具身智能之心

7
基于物理的模拟器
Simulators Isaac-sim SAPIEN MuJoCo
Developer Nvidia UCSD, Stanford DeepMind
Scene import Scanning, with
Omniverse scenes
Scene
reconstruction
Manual modeling
Open source Free but requires
NVIDIA account
Fully open-source Fully open-source
Notable
projects
Orbit Maniskill OpenAI Gym, D4RL,
Brax
Manipulation demo in Isaac-sim
• 数据采集:
• 人类遥操作
• 脚本驱动数据生成
• 自我探索
• Data Usage:
• 模仿学习, 强化学习
• 优势
• 能容忍失败和危险
• 精确的传感
• 大规模并行部署
• 缺点
• Sim-to-real 差距
• 场景有限
具身智能之心

基于物理的模拟器 – Isaac Lab
Isaac Lab: A GPU-Accelerated Simulation Framework for Multi-Modal Robot Learning, 2025
具身智能之心

基于物理模拟器的在线 RL+VLA
具身智能之心
VLA-RL VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning

基于学习的世界模型02

具身智能之心
真实世界的挑战
环境
观察 (多模态)
有效策略 / 遥操作物理交互 (安全性)
↺ 重置环境 (手动)
感知
动
作
交
互
状态
Action
反馈
状态 st+1
Cut
at
状态 st
物理
视觉
本体感知
触觉定位
力 ...

vv
12
v
真实世界数据
我们如何低成本获得更多真实保真度的世界数据
•
High acquisition cost
•
Limited scale
模拟器数据
•
Low physics fidelity
数字孪生数据
•
Simulation-level scale & cost
•
Real-world fidelity
12
Real-to-Sim 模拟器
具身智能之心

World
Model
真实场景重建
Place orange into middle drawer
真实世界扫描和重建 Physics-aware 世界建模
在世界模型中RL Sim-to-real 迁移
Multi-sensor
Reconstruction
Images &
Depth
s 2
s 1
s 0
s 3
a0 a1 a2
13
Real-to-Sim 框架
具身智能之心

14
14
S 0
S 1
S n
World Model
Training Data
World Model
World Model Training
• Collect data in real-world to train world model, which is used to train RFM with physics-aware feedback.
S 0
S 1
Physics-aware
World Model
World
Model
a 0
a 1
. . .
Pull
a 0
Reward
14具身智能之心
Real-to-Sim 世界模型训练

RL training in world-model
• World model simulates robot interaction with real-world physics for safe, efficient manipulation learning
(End-Effort pose / Joint
angle, gripper openness )
World Model
VLA
a1 . . . an
S 0
S 1
S 2
a0
S 3
RewardRewardReward
Reinforcement Learning Training Process
S 2
15具身智能之心
Real-to-Sim 世界模型RL训练

16
Model-based RL VLA
具身智能之心
World-Env: Leveraging World Model as a Virtual
Environment for VLA Post-Training

Model-based RL VLA
具身智能之心
ProphRL: Reinforcing Action Policies by Prophesying
Cosmos

18
Model-based RL VLA
具身智能之心

Model-based RL VLA
具身智能之心
NORA-1.5: A Vision-Language-Action Model Trained using World Modeland Action-based Preference Rewards

Model-based RL VLA
具身智能之心
VLA-RFT: VISION-LANGUAGE-ACTION REINFORCE-MENT FINE-TUNING WITH VERIFIED REWARDS IN WORLD SIMULATORS

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-d1a19fe2 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 1.在线强化学习

主讲:Amos
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
4.1OnlineRL+VLA

主要内容
1
2
基础知识
论文解读

基础知识01

r
具身智能之心
基础知识
在线强化学习:
边交互、边学习
离线强化学习:
用已有数据集(包含reward)
直接训练策略
无法反事实查询

r
具身智能之心
基础知识
OnlineVS offlineRL
OnlineRL和offlineRL区别:
数据来源是否和当前policy有关
OnlineRL中
On-policy和off-policy的区别:
在于更新频率的快慢

r
具身智能之心
基础知识 OnlineRL训练依赖的环境(environment)是什么?
1.传统仿真器
如mujoco,Isaac sim
依赖人工设计资产,编辑物理属性
rewardGT方便获取
2.Worldmodel生成式仿真器
可以进行反事实查询
但存在幻觉问题
可以并行开启环境,算力换数据
但存在sim2realgap
3.真机
训练发生在端侧
端侧只做rollouts
云端做训练
真机很难并行式拓展
Reward获取困难
效率低下

r
具身智能之心
基础知识 OnlineRLpipeline有哪些?:同步VS异步

r
具身智能之心
PPO基础知识:
概率比:新策略和旧策略对于同一个动作的输出概率之比
PPO 的关键机制:Clipped Surrogate Objective(剪裁替代目标函数)
A 优势函数(Advantage Function):代表在状态s下,采取动作a相较于平均水平有多好。
来源有很多种,可以通过比如GAE(广义优势估计)
clip 函数的核心作用是截断。它将新旧策略的概率比率r强制限制在[1−ε,1+ε] 这个区间内。
这意味着我们只允许模型在旧策略的基础上进行小步调整,防止模型因为一次性更新幅度过大
基础知识

r
具身智能之心
SAC(Soft Actor-Critic)基础知识:
可以用于offlinerl或onlinerl
核心目标:最大化累积回报的同时最大化策略的探索熵
分别对应价值网络(Critic)和策略网络(Actor)
Qlearning:估计(s,a)的长期价值(Q 值)
Qφ(s,a):当前Critic 网络预测的当前状态动作值。
r(s,a) :智能体执行动作a后获得的即时奖励。
里面两项:最大化奖励项(期望q越大越好,选择更高q的动作)
+最大熵正则项(保证探索)
:Critic 网络估计下一状态sʹ的价值 如果训练收敛:
一般会出现Q数值稳步上升后不变,
探索熵保持一定数值不变
基础知识

r
具身智能之心
GRPO基础知识:
我不要绝对的裁判,我要相对的排名。
优势(Advantage)是基于组内统计值
GRPO 没有Critic 模型,但它依然保留了Reference Model 的KL 散度约束。防止模型过于偏离模型基础能力
基础知识

r
具身智能之心
基础知识 OnlineRL总结:
特点:
1.数据是边生成边使用的,即实时性强
2.训练过程与数据采集紧密耦合
3.策略更新会立即影响之后的交互数据分布
优点:
1.数据分布与当前策略高度一致,训练稳定性好(尤其在on-policy方法中
2.能适应动态变化的环境(自主探索)
缺点:
1.数据采集环境,需要实时与环境交互(在现实系统中可能昂贵或危险)
2.数据采集效率缓慢:真机模型采集一条有效轨迹的时间,数采人员通常能完成3-4 条更多高质量数据的采集
3.需要高效的采集策略,避免探索不足(如human in the loop 避免无意义探索)
4.当策略成功率变高后,通过模型自主探索收集难例数据的效率会变得极低
效率问题,是阻碍Online工业界应用的最大瓶颈

02 论文解读

r
具身智能之心
OnlineRL+VLA研究方向
https://www.techrxiv.org/doi/pdf/10.36227/techrxiv.176531955.54563920/v1

r
具身智能之心
OnlineRL+VLA研究方向
改进方向:
策略优化、样本效率、训练稳定性、学习框架与主动探索:
虽然变体很多,但OnlineRL目前所使用的主流仍然是PPO/GRPO/SAC,基于此改进变体

r
具身智能之心
策略优化VLA-RL:PPO让策略更稳定更新
论文解读
激进的优化方式会导致预训练动作空间内的训练失稳,而过于保守的策略则需要大量交互数据,推高训练成本。
PPO通过clip限制策略更新幅度,从而让训练更加稳定
收集轨迹→ 算GAE → 算PPO 损失→ 价值网络和policy同步更新→ 重复
最大化策略收益

r
具身智能之心
策略优化SimpleVLA-RL:重新适配GRPO算法论文解读
二元化奖励
仅限于仿真
无需critic训练
VLA 模型输出动作token 概率分布(如OpenVLA),通过随机采样生成多样化轨迹。

r
具身智能之心
策略优化PI-RL:针对Flowmatching的Online RL 方案论文解读
如何Flowmatching模型上做RL 微调?
1.Flow Matching 是连续流生成,没有显式的概率密度
2.PPO 必须要log π(a|s)(动作概率)才能更新策略
3.Flow Matching 生成动作是多步去噪得到的完整轨迹。
4.PPO 是单步决策:观察→ 动作→ 奖励→ 更新
PPO:需要随机探索、试错找最优策略。所以通过噪声注入随机性
就有了SDE/Noise两种形式,得到两种动作概率分布

r
具身智能之心
样本效率提升:iRe-VLA
论文解读
在强化学习和监督学习之间进行迭代,以有效地改进VLA 模型,既能利用强化学习的探索性优势,
又能保持监督学习的稳定性。

r
具身智能之心
VLAC:Actor和Critic一体化的onlineRL
论文解读
训练:一体化训练
OlineRL :2B VLAC model as the actor+8B VLAC model as the critic
然后进行PPO训练

r
具身智能之心
SRPO:worldmodel表征作为奖励函数
论文解读
不用人工奖励、不用专家数据,纯自监督
利用当前推理批次中成功的轨迹构建动态参考集
利用WM计算失败轨迹和成功轨迹latent距离
根据组内的reward均值方差来提取的advantage

r
具身智能之心
训练稳定:TGRPO:轨迹级和步骤级Advantage融合的GRPO论文解读
首先,计算组内轨迹之间的相对优势,以获得轨迹级优势。
鉴于所有轨迹同时终止,因此长度相同,依据每一步之间的reward,以获得step级优势
然后利用grpo的方式训练(唯一不同的是advantage计算方式)

r
具身智能之心
训练稳定:World-Env:Worldmodel+Online RL论文解读
世界模型当虚拟训练场+ VLM 作为rewardmodel
Worldmodel利用来几何特征、action、memory,提升预测能力
低成本,在worldmodel中训练,但存在模型幻觉问题(生成式固有问题)
但仍然存在sim2realgap问题

r
具身智能之心
高效训练:DSRL-SAC
论文解读
轻量SAC 引导冻结的扩散模型。目的是学习一个更好的噪声输入,来影响VLA的性能
通过RL 把噪声引导至高奖励区域,实现低成本在线提升
DSRL分为两个版本:
DSRL-NA为offlineRL 方案
DSRL-SAC为onlineRL 方案

r
具身智能之心
论文解读 样本效率提升:HIL-SERL
2元分类
reward
RLPD :SAC + 离线示范数据
通过human-in-loop方式来帮助模型更好的探索

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-3ba9f917 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 2 离线RL-VLA

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
4.2 离线RL-VLA

主要内容
1 离线RL-VLA的数据利用
2 离线RL-VLA的训练目标
3 离线RL-VLA的项目实战 – NORA-1.5

数据利用01

数据利用 – 保守约束方法 CO-RFT
具身智能之心
CO-RFT: Efficient Fine-Tuning of Vision-Language-Action Models through Chunked Offline Reinforcement Learning, 2025

数据利用 – 保守约束方法 CO-RFT
具身智能之心
Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning, 2025
离线RL的核心风险:
OOD action → Q overestimation
解决思路:
限制策略不要偏离数据分布 ( KL constraint / bc 正则 )
Chunked Reinforcement Learning:
Chunked Offline Reinforced Fine-tuning:
chunked-CalQL

具身智能之心
ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy, 2024
数据利用 – 保守约束方法 ConRFT

具身智能之心
ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy, 2024
阶段 1: Cal-ConRFT 离线微调
阶段 2: HIL-ConRFT 在线微调
数据利用 – 保守约束方法 ConRFT

具身智能之心
ConRFT: A Reinforced Fine-tuning Method for VLA Models via Consistency Policy, 2024
数据利用 – 保守约束方法 ConRFT

数据利用 – 定制化表示 ReinboT
具身智能之心

数据利用 – 定制化表示 ReinboT
具身智能之心
Sub-goal achievement
Task progress
Behavior smoothness
Task completion

数据利用 – 定制化表示 Pi0.6*
具身智能之心

数据利用 – 定制化表示 Pi0.6*
具身智能之心

数据利用 – 定制化表示 Pi0.6*
具身智能之心

训练目标02

训练目标 – ARFM 针对不同VLA结构定制RL目标
具身智能之心
Balancing Signal and Variance: Adaptive Offline RL Post-Training for VLA Flow Models

训练目标 – ARFM 针对不同VLA结构定制RL目标
具身智能之心
Balancing Signal and Variance: Adaptive Offline RL Post-Training for VLA Flow Models
Energy-weighted VLA flow model
Adaptive adjustment of the scaling factor α

训练目标– RL-100:利用RL目标增强离线数据集
具身智能之心

训练目标– RL-100:利用RL目标增强离线数据集
具身智能之心

项目实战03

NORA-1.5算法讲解
具身智能之心

基于Libero完成项目实战
具身智能之心

基于Libero完成项目实战
具身智能之心
training/post_training/generate_data.py
LIBERO data generation

基于Libero完成项目实战
具身智能之心
training/post_training/label_generated_data.py
正负样本构建

基于Libero完成项目实战
具身智能之心
training/post_training/train_dpo_nora.py
DPO 训练时动态选正负样本

基于Libero完成项目实战
具身智能之心
training/post_training/modelling_expert_with_dpo.py
DPO Loss

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-3885779e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 3 测试时VLA-RL

VLA-RL:通用机器人强化学习大班课
主  讲:Ryan
公众号:具身智能之心
4.3 测试时VLA-RL

主要内容
1 基于价值指导的测试时VLA-RL
2 基于内存缓冲指导的测试时VLA-RL
3 测试时VLA-RL中的规划引导适应
4 项目实战

基于价值指导的
测试时VLA-RL
01

具身智能之心
背景:强化学习中的价值指导
强化学习范畴 (2个维度):
• Agent学习方式:
1. Policy-based RL (基于策略的强化学习)  REINFORCE
2. Model-based RL (基于模型的强化学习) Dreamer
3. Value-based RL (基于价值的强化学习) Q-Learning, SAC
• Action生成方式:
1. On-policy RL (同策略的强化学习) PPO
2. Off-policy RL (异策略的强化学习) SAC

具身智能之心
背景:机器人操作强化学习中的价值指导
Value-based RL
状态价值函数 状态-动作价值函数 (Q-function)
状态动作优势函数
Temporal Difference (TD)
基于转换而不是长轨迹,逐步减少采样状态或状态动作的贝尔曼误差

具身智能之心
VLA-RL中的价值指导: V-GPS方法详解
Value-Guided Policy Steering (V-GPS)
首个将预训练的强化学习表征作用于VLA测试阶段的工作
解决的问题及核心贡献:
1. 通过离线强化学习来优化模仿学习带来的较差泛化性和对
数据的强拟合
2. 以二阶段的方式直接部署价值头在VLA后端,无需微调且
保持部署效率

具身智能之心
VLA-RL中的价值指导: V-GPS方法详解
CalQL:Calibrated Offline RL

具身智能之心
VLA-RL中的价值指导: V-GPS方法详解
Phase 1: Training Phase 2: Deployment

具身智能之心
VLA-RL中的价值指导: V-GPS方法详解
实验设计与分析

具身智能之心
VLA-RL中的价值指导: HUME方法详解
解决的问题及核心贡献:
1. 双系统式VLA:System 1 是快思考,凭直觉快速反应;
System 2 是慢思考,深思熟虑后再行动。
2. 价值引导的动作端思考,优化实时部署,兼顾了决策质量
和响应速度

具身智能之心
VLA-RL中的价值指导: HUME方法详解
核心创新:
(1) Value Query Head 与 Flow Matching Head 共享 VLM 骨干,训练时联合优化,
无需额外的独立价值网络;
(2) 双系统异步架构实现 4Hz 深度推理 + 90Hz 实时控制的频率解耦。

具身智能之心
VLA-RL中的价值指导: HUME方法详解

基于内存缓冲指导的测试时
VLA-RL
02

具身智能之心
背景:强化学习中的内存缓冲
内存:被忽略的强化学习基石
1. 均匀采样 Replay Buffer(DQN 时代)
2. 优先经验回放 Prioritized Experience Replay
3. 语义理解下的内存缓冲

具身智能之心
VLA-RL中的内存缓冲: STARP方法详解
一个紧凑且富有表现力的模式库,存储具有代表性的时
空模式,并丰富了历史、结构和语义信息,基于推理过
程中与当前输入的相似性检索轨迹的子片段,以此实现
记忆内存对测试时的指导。

具身智能之心
VLA-RL中的内存缓冲: STARP方法详解
问题:通才策略因负迁移在具体任务上表现不佳;数据收集成本高,无法为每个新任务重新采集。
关键洞察:不同任务间共享局部运动原语,子轨
迹级别的检索比全轨迹检索更精准、覆盖面更广。

具身智能之心
VLA-RL中的内存缓冲: STARP方法详解

具身智能之心
VLA-RL中的内存缓冲: ReSA方法详解
从回放缓冲区中识别并选择性地模仿高
质量的成功轨迹通过内在质量评估,确
保智能体始终与最终任务目标保持一
致。

具身智能之心
VLA-RL中的内存缓冲: ReSA方法详解
双通路架构:失败驱动的反思式 RL + 成功驱动的质量引导 SFT,形成自改进闭环。
将 reward engineering 从人工手动
设计转化为 VLM 的因果推理 + 模块化
组合,实现零人工干预的自主任务适应。

具身智能之心
VLA-RL中的内存缓冲: ReSA方法详解

测试时VLA-RL中的规
划引导适应
03

具身智能之心
背景:强化学习中的规划引导适应
Dyna   ->   MPC / CEM   ->   MCTS(AlphaGo, MuZero)
从人脑到VLA-RL:

具身智能之心
VLA-RL中的规划引导适应: VLA-Reasoner方法详解
Value-Guided Policy Steering (V-GPS)
首个将MCTS作用于VLA测试阶段的工作
解决的问题及核心贡献:
1. 通过测试时拓展提升VLA的在线推理能力
2. 无需微调VLA,结合轻量世界模型在较小算力需求下直接
提升VLA部署效果

具身智能之心
VLA-RL中的规划引导适应: VLA-Reasoner方法详解
三个关键组件: (1) KDE 置信采样——高效聚焦搜索空间;
(2) World Model 前瞻——预见未来状态;
(3) Offline Value 评估——提供密集中间反馈,替代稀疏的终端奖励

具身智能之心
VLA-RL中的规划引导适应: VLA-Reasoner方法详解

项目实战04

具身智能之心
项目实战:V-GPS 算法解析
https://github.com/nakamotoo/V-GPS
https://github.com/nakamotoo/V-GPS
V-GPS/
├── jaxrl_m/
│   ├── agents/continuous/
│   │   ├── cql.py                     # 核心:Cal-QL Agent, CQL损失, get_q_values
│   │   └── sac.py                     # 基类:Actor-Critic, TD更新, 动作采样
│   ├── vision/
│   │   ├── resnet_v1.py               # 视觉编码:ResNet-34 + FiLM注入
│   │   └── film_conditioning_layer.py # 语言调制:γ·conv + β
│   └── common/
│       └── encoding.py                # LCEncodingWrapper:语言-视觉融合
├── experiments/
│   ├── train.py                       # 价值函数训练
│   └── eval_vgps.py                   # V-GPS 推理:Octo采样 + Q值排序
└── octo/                              # [子模块] Octo 基础策略

具身智能之心
项目实战:V-GPS 算法解析

具身智能之心
项目实战:V-GPS 算法解析

具身智能之心
项目实战:Hume 算法解析
hume/
├── src/hume/
│   ├── models/
│   │   ├── modeling_hume.py       # 核心:HumePolicy, System2,
FastVisuoMatching, ValueQueryHead
│   │   ├── configuration_hume.py  # 配置:HumeConfig, System2Config
│   │   ├── paligemma_with_expert.py  # S2 backbone: PaliGemma + Gemma Expert
│   │   ├── fast_visuo_expert.py      # S1 backbone: DINOv2 + 轻量 Gemma Expert
│   │   └── value_query.py            # VQH: CalQL, Critics, Policy
│   └── training/                  # 训练脚本
https://github.com/hume-vla/hume
https://github.com/hume-vla/hume

具身智能之心
项目实战:Hume 算法解析

具身智能之心
项目实战:Hume 算法解析

具身智能之心
项目实战:Hume 算法解析

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-0220ee29 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · 物理世界强化学习

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
5 RL-VLA真实世界部署

最困难
最少
2
真实世界数据集
真实-模拟-真实 合成数据
最简单 最
大
仿真数据集
触觉数据集
• 接触丰富
• 成本极高
• 103 轨迹
人类视频数据集
• 真实物理接触的动作
• 高保真
• 耗时
• 106 轨迹
• 较纯方针更有保真度
• 物理近似
• 106 + 轨迹
• 纯方针交互
• 模拟-真实差距大
• 109+ 轨迹
• 视觉差距大
• 弱动作监督性
• 104 小时
具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)数据采集

3
模拟器数据
Simulators Isaac-sim SAPIEN MuJoCo
Developer Nvidia UCSD, Stanford DeepMind
Scene import Scanning, with
Omniverse scenes
Scene
reconstruction
Manual modeling
Open source Free but requires
NVIDIA account
Fully open-source Fully open-source
Notable
projects
Orbit Maniskill OpenAI Gym, D4RL,
Brax
Manipulation demo in Isaac-sim
• 数据采集:
• 人类遥操作
• 脚本驱动数据生成
• 自我探索
• Data Usage:
• 模仿学习, 强化学习
• 优势
• 能容忍失败和危险
• 精确的传感
• 大规模并行部署
• 缺点
• Sim-to-real 差距
• 场景有限
具身智能之心

具身智能之心
视觉-语言-动作模型 (VLA) – 模仿学习 (IL)数据采集
环境
观察 (多模态)
有效策略 / 遥操作物理交互 (安全性)
↺ 重置环境 (手动)
感知
动
作
交
互
状态
Action
反馈
状态 st+1
Cut
at
状态 st
物理
视觉
本体感知
触觉定位
力 ...

主要内容
1 SIM-TO-REAL方法
2 真实世界强化学习

Sim-to-Real 方法01

Domain Randomization
具身智能之心
Continual Domain Randomization, 2024

Domain Randomization
具身智能之心
SimpleVLA-RL: Scaling VLA Training via Reinforcement Learning, 2025

Digital Twin
具身智能之心

Digital Twin
具身智能之心

Domain Gap 仍然存在
具身智能之心
• Contact-rich task 很难模拟 • 长程任务误差累积
• Perception mismatch

物理世界强化学习02

Human-in-the-loop RL
具身智能之心
Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning, 2024

Human-in-the-loop RL
具身智能之心
Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning, 2024

Human-in-the-loop RL
具身智能之心
E2HiL: Entropy-Guided Sample Selection for Efficient Real-World Human-in-the-Loop Reinforcement Learning, 2026

Recoverability(可逆性)
具身智能之心
Failure-Aware RL: Reliable Offline-to-Online Reinforcement Learning with Self-Recovery for Real-World Manipulation, 2026

Recoverability(可逆性)
具身智能之心

安全探索
具身智能之心
SafeVLA: Towards Safety Alignment of VisionLanguage-Action Model via Constrained Learning, 2025

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

<!-- course-full-migration:phyai:VLA+RL算法与实战课程-ad6d24c1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260310-VLA+RL算法与实战课程-ok · RL-VLA未来方向

主  讲:Ryan
公众号:具身智能之心
VLA-RL:通用机器人强化学习大班课
6 RL-VLA前沿展望

主要内容
1 扩展到长时序任务
2 基于模型的强化学习集成
3 高效可扩展的真实机器人训练
4 安全和风险感知
5 可靠性和可复现性

扩展到长时序任务01

挑战
具身智能之心
• Credit Assignment • 长程任务误差累积 • 奖励稀疏

解决方案:分层RL
具身智能之心

解决方案:Reasoning-based policy
具身智能之心

解决方案:Planning + RL hybrid
具身智能之心

基于模型的强化学习集成02

挑战
具身智能之心
• 模型bias
• 视觉动态mismatch
• Rollout error accumulation

World Model for VLA
具身智能之心

RL fine-tuning world model
具身智能之心

Test-time imagination
具身智能之心

高效可扩展的真实世界训练03

具身智能之心
挑战
Real-world robotic RL suffers from low sample efficiency, and human interventions are costly,
making it difficult to scale human-in-the-loop RL (HiL-RL) training.
Corrective Takeover [1] Human Reset [2]
Corrective Takeover
[2] Lei et al. RL-100: Performant Robotic Manipulation with Real-World Reinforcement Learning. 2025
[1] Luo et al. Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning. Science Robotics 2025.

具身智能之心
Data-centric paradigm
E2HiL select samples with moderate influence values, pruning shortcut samples that induce sharp entropy drops and cause
premature convergence, as well as noisy samples with negligible effect
[1] Deng et al. E2HiL: Entropy-Guided Sample Selection for Efficient Real-World Human-in-the-Loop Reinforcement Learning. RA-L 2026.

具身智能之心
Human-in-the-loop RL

具身智能之心
Scalable infrastructure

安全和风险感知04

具身智能之心
挑战
• 模型bias • 视觉动态mismatch • Rollout error accumulation

具身智能之心
Risk-aware policy
[1] Li et al. Failure-Aware RL: Reliable Offline-to-Online Reinforcement Learning with Self-Recovery for Real-World Manipulation. 2026.

具身智能之心
Safe RL / constraints
[1] Deng et al. SafeBimanual: Diffusion-based Trajectory Optimization for Safe Bimanual Manipulation. CoRL 2025.

可靠性和可复现性05

具身智能之心
挑战
• Benchmark不统一 • Real-world结果不可复现 • Evaluation不标准

具身智能之心
Scalable RL-VLA infrastructure

RL-VLA:通用机器人强化学习课程大纲
具身智能之心

具身智能之心
打造行业领先的技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
PAPER
分享
视频号
技术视频一站式分享

