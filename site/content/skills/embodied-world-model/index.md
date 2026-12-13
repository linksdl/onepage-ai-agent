+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "具身世界模型"
skill_id = "embodied-world-model"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 11
description = "具身世界模型：潜在动态模型、Dreamer 潜想象、序列决策与观测模型、视频预测规划、世界模型中的 KL 散度与奖励预测，含公式、对比表、代码与面试追问链。"
math = true
+++

# 具身世界模型

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`embodied-world-model`

## 技能概述

具身世界模型让智能体在"想象"中学习：不直接靠真实环境试错，而是学一个环境的潜在动态模型，在潜空间里预测"我这样做会发生什么"，再用预测训练策略。Dreamer 系列是这条线的代表——**Dream to Control: Learning Behaviors by Latent Imagination**。核心是序列决策的建模：状态 $s_t$、动作 $a_t$、奖励 $r_t$，动力学 $s_{t+1}\sim p(\cdot|s_t,a_t)$，观测 $x_t\sim h(\cdot|s_t)$。

```mermaid
flowchart TD
    A[真实经验 x_t, a_t, r_t] --> B[编码器: x_t → 潜在状态 z_t]
    B --> C[潜在动态模型<br/>z_{t+1} ~ p(z_{t+1}|z_t,a_t)]
    C --> D[奖励预测器 r̂_t]
    C --> E[观测解码器 x̂_t]
    D & E --> F[潜想象 rollout<br/>在模型里模拟轨迹]
    F --> G[在想象轨迹上训练策略<br/>Actor-Critic]
    G --> H[部署到真实环境]
```

## 序列决策的形式化

- 状态 $s_t\in S$、动作 $a_t\in A$、奖励 $r_t\in R$
- 状态转移：$s_{t+1}\sim p(\cdot\mid s_t,a_t)$（系统动力学）
- 观测模型：$x_t\sim h(\cdot\mid s_t)$（状态到观测）
- 目标：学策略 $\pi(a_t\mid x_{\le t})$ 最大化累计折扣奖励

世界模型的关键是用神经网络近似 $p$ 和 $h$，把高维观测（图像）压到低维潜在状态 $z_t$，在潜空间做规划与想象。

## 潜在动态与训练目标

Dreamer 的世界模型由三部分组成：
1. **表示模型**：$z_t \sim q(z_t\mid x_t, z_{t-1}, a_{t-1})$（编码器/后验）
2. **转移模型**：$\hat z_t \sim p(z_t\mid z_{t-1}, a_{t-1})$（先验）
3. **奖励/解码器**：预测 $\hat r_t$、$\hat x_t$

训练损失把先验拉近后验（KL 散度约束）+ 观测重构 + 奖励预测：
$$
\mathcal{L}=\sum_t\big(\beta\,\mathrm{KL}(q(z_t|\cdot)\,\|\,p(z_t|\cdot)) - \log p(x_t\mid z_t) - \log p(r_t\mid z_t)\big)
$$

**KL 散度**在这里起正则作用：防止后验与先验偏离太大，保证潜动态是一致、可想象的（否则想象轨迹会漂移）。

## 方法对比

| 方法 | 空间 | 规划方式 | 特点 |
|---|---|---|---|
| Dreamer | 潜在空间 | 潜想象 + Actor-Critic | 样本高效、可扩展 |
| PlaNet | 潜在空间 | MPC over latent | 在线规划 |
| 视频预测规划 | 像素/视频 | 生成未来帧选动作 | 直观但计算重 |
| 世界模型自驾/具身 | 潜/视频 | 生成式仿真 + 策略 | 与仿真/数据飞轮结合 |

## 代码：世界模型损失骨架

```python
def world_model_loss(x_seq, a_seq, r_seq, enc, trans, dec, rew, beta=0.5):
    z, kl_sum, rec, rew_loss = None, 0.0, 0.0, 0.0
    for t in range(len(x_seq)):
        # 后验 q 与先验 p
        z_post = enc(x_seq[t], z, a_seq[t-1] if t else None)
        z_prior = trans(z, a_seq[t-1]) if t else z_post
        kl_sum += kl_divergence(z_post, z_prior)
        rec += recon_loss(dec(z_post), x_seq[t])
        rew_loss += mse(rew(z_post), r_seq[t])
        z = z_post
    return rec + rew_loss + beta * kl_sum
```

## 面试追问链

- **Q：世界模型为什么样本高效？** → 它在学到的模型里"想象"大量轨迹训练策略，减少对真实环境交互的依赖。
- **Q：为什么要压缩到潜在空间？** → 高维像素动态难建模、想象代价高；潜空间低维、计算省、结构更抽象。
- **Q：KL 散度在世界模型里做什么？** → 约束后验与先验一致，保证潜动态可作一致的多步想象，防止想象漂移。
- **Q：Dreamer 和 model-free RL 的区别？** → Dreamer 先用经验学模型，再在模型里用 Actor-Critic 学策略；model-free 直接从经验学策略/价值。
- **Q：世界模型的局限？** → 模型误差在长程想象里累积（compounding error）、对分布外场景泛化差，需定期用真实数据校正。


<!-- course-full-migration:foundation-of-embodied-ai -->
## 世界动作模型：从 DreamZero 到 Dream-1

| 项目 | 说明 |
|---|---|
| 主题 | 世界动作模型 |
| 修订日期 | 2026-10-30 |
| 前置知识 | 模仿学习、流匹配与入门机器人控制 |
| 许可 | CC BY-NC-SA 4.0 · Xiong Zeng and contributors |

### 1. 什么是世界动作模型？

**核心问题：** 机器人不仅要识别“现在有什么”，还要选择“做什么才会让场景按目标变化”。世界动作模型（World Action Model, **WAM**）把视频中的时序变化与可执行动作联系起来，学习从视觉、机器人状态和语言指令到动作的策略。本文将 **WAM 视为机器人策略**。

#### 1.1 从直接预测动作到利用未来信息

令 $o_t$ 为相机观测，$q_t$ 为本体状态，$\ell$ 为语言指令，$h_t=(o_{t-k:t},q_{t-k:t})$ 为历史，$A_t=(a_t,\ldots,a_{t+H-1})$ 为动作块。一个典型的直接动作策略可以写成

$$
A_t\sim \pi_\theta(A\mid h_t,\ell).
$$

WAM 的额外学习信号来自**动作与未来视觉变化之间的关系**。对于联合视频—动作生成型 WAM，可以用下式表示：

$$
(O_t^+,A_t)\sim p_\theta(O^+,A\mid h_t,\ell),\qquad
O_t^+=(o_{t+1},\ldots,o_{t+F}).
$$

**重要区别：** 上式只描述一类 WAM，不是所有 WAM 的定义。WAM 可以在训练时预测未来、在推理时只生成动作；也可以复用未来的隐式特征，而不渲染未来视频。视频中物体运动的合理性也不自动保证接触力、摩擦和可达性正确。

#### 1.2 四种常见范式

| 范式 | 推理过程 | 主要收益 | 主要代价或风险 |
|:--|:--|:--|:--|
| Imagine-then-execute | 先生成候选未来，再据此选择动作 | 可观察候选结果 | 视频采样慢；想象不一定可执行 |
| Joint video-action | 联合生成未来视觉与动作块 | 时序信息与动作紧耦合 | 联合去噪计算昂贵 |
| Video-feature-conditioned | 利用视频模型的中间特征生成动作 | 不一定需要像素解码 | 特征未必足以处理接触 |
| Auxiliary video prediction | 训练时预测未来，部署只保留动作路径 | 延迟小、便于实时部署 | 可能丢失测试时的未来条件信息 |

这些范式不是严格互斥的产品分类：一个系统可能同时使用联合训练、隐式未来特征与轻量动作头。**判断 WAM 的关键**是未来监督如何影响动作，而不是推理时有没有生成可见视频。[1, 3]

#### 1.3 三个不要混淆的概念

- **未来预测 $\neq$ 物理正确。** RGB 视频难以可靠反映抓取力、静摩擦阈值与微小滑移。
- **跨本体动作接口 $\neq$ 跨本体成功率。** 统一末端位姿（EEF pose）与逆运动学（IK）只是让不同机器人接收相同高层命令，并不提供可行轨迹或任务能力。
- **动作块长度 $\neq$ 推理延迟。** 生成一个可执行 $1.6\,\mathrm{s}$ 的动作块，不意味着模型耗时 $1.6\,\mathrm{s}$，也不意味着可以每 $20\,\mathrm{ms}$ 重新闭环。

**本节结论：** WAM 的研究重点是利用时序视觉先验改善机器人动作的泛化与控制质量，而非为视频生成本身追求更逼真的画面。

<a id="wam-section-02"></a>

### 2. WAM 如何训练？

#### 2.1 数据需要同时回答“看到了什么”和“执行了什么”

机器人示教通常包含同步的 $(o_t,q_t,a_t,o_{t+1},\ell,\Delta t)$；有奖励的在线交互还可加入 $(r_t,d_t)$。其中相机时间戳、动作执行时间、控制频率、坐标系、单位和控制模式必须明确，否则视频变化可能与错误的动作配对。

| 数据来源 | 主要贡献 | 必须说明的限制 |
|:--|:--|:--|
| 人类或互联网视频 | 运动、物体交互、任务时序先验 | 没有机器人真实动作标签 |
| 机器人示教/遥操 | 视频、本体状态和动作的监督对齐 | 机器人与任务覆盖有限 |
| 仿真轨迹 | 可扩展动作与扰动样本 | 几何、接触及渲染域差异 |
| 在线真机交互 | 失败恢复与分布外数据 | 成本、安全与数据治理 |

纯视频可以训练视觉预测部分，但**不能把缺失的机器人动作当作真实标签**。逆动力学估计和动作重定向产生的伪标签应单独标识；对不同本体还要统一动作语义，例如 base/EEF 坐标系、增量/绝对位姿和夹爪命令。[1]

#### 2.2 从视频先验到机器人动作

一种常见路线是以预训练视频 Diffusion Transformer（DiT）提供运动表征，再加入机器人状态编码器、动作编码器/解码器，将视频 latent $z$ 和动作 $A$ 对齐。可选的训练机制包括动作行为克隆、Flow Matching、视频预测和跨模态一致性；**并非所有 WAM 都共享一个损失函数**。

为了理解生成式动作学习，令 $x^\star$ 为目标动作或拼接的“视频 latent + 动作”，$\epsilon\sim\mathcal{N}(0,I)$。直线 Flow Matching 的一个标准教学形式是

$$
x_\tau=(1-\tau)\epsilon+\tau x^\star,\qquad
\mathcal{L}_{\mathrm{FM}}=\mathbb{E}\!\left[\left\|v_\theta(x_\tau,\tau,c)-(x^\star-\epsilon)\right\|_2^2\right],
$$

其中 $\tau\in[0,1]$ 是**生成时间**，不是机器人控制时间 $t$；$c$ 汇集视觉历史、语言与本体条件。DreamZero 使用联合视频—动作速度场；Fast-WAM 则主要研究训练时视频监督对部署动作预测的贡献。[1, 3]

#### 2.3 三种部署路径

可以把共同主线记作：**收集对齐轨迹 → 学习视频运动先验与动作映射 → 给定当前真实观测 → 输出动作块 → 执行一部分 → 再观测并纠偏。** 差别在于推理时用多少未来信息：

1. **显式未来：** 生成或采样未来视觉结果，再计算动作；适合需要解释、筛选候选计划的场景。
2. **联合未来与动作：** 一次联合采样未来视频 latent 和动作，借助真实观测更新下一次生成的条件。
3. **仅动作或压缩未来特征：** 用训练得到的时序表征直接输出动作，或者只读取少量未来特征，降低部署成本。

**本节结论：** 数据同步与动作语义是训练 WAM 的先决条件；是否需要在部署时显式生成未来，应由延迟与鲁棒性实验决定。

<a id="wam-section-03"></a>

### 3. DreamZero：联合生成与实时闭环

DreamZero（Ye 等，2026）的公开论文、模型与代码为研究 WAM 提供了可复现的主线。它从预训练视频生成骨干出发，将未来视频与动作块视作一个相关的生成任务。[1, 2]

#### 3.1 联合架构为什么不同于“先生成视频再运行 IK”？

DreamZero 基于 **Wan2.1-I2V-14B-480P** 视频骨干，以语言、视觉历史和本体状态作为条件，联合建模未来视频 latent 与动作。设第 $k$ 个时间块的干净目标为 $x_k^\star=[z_k^\star,A_k^\star]$，则联合训练可概念化为

$$
\mathcal{L}_{\mathrm{joint}}=
\mathbb{E}\Big[\|u_\theta(x_{k,\tau},\tau;h_k,\ell,q_k)-(x_k^\star-\epsilon_k)\|_2^2\Big].
$$

这是一种**便于教学的抽象写法**，并非论文所有加权项的逐字复现。核心是视频和动作在联合建模中相互约束，而不是先独立生成完整视频、再依赖一个外部 IK 求解动作。DreamZero 使用因果 chunk 和真实历史条件，使模型在连续执行中反复获得新观测。[1]

#### 3.2 数据规模、时间尺度与零样本结论

论文在 AgiBot 设置中使用约 **500 小时、7,200 段、22 个环境**的多样机器人轨迹。对应实验中的视频约 $5\,\mathrm{FPS}$、低层动作约 $30\,\mathrm{Hz}$、动作块 $H=48$ 步。这意味着动作块覆盖约 $48/30=1.6\,\mathrm{s}$，**不等于**模型推理耗时。大模型仍需要有覆盖面的机器人数据，并非“只用 30 分钟即可从零训练”。[1]

论文报告，相比所比较的强 VLA 基线，DreamZero 在未见任务和环境的**任务进度**指标上显著领先；任务进度不等同于“完整任务成功率”。它还展示了两种应分开的跨本体证据：其他机器人/人类视频可提供额外学习信号；在新机器人 YAM 上使用约 **30 分钟 play data 适配**后，模型再对未见任务进行零样本测试。后者不是“未见本体完全零数据部署”。[1]

#### 3.3 150 ms 与 7 Hz 如何实现？

基础模型联合采样开销很高。论文采用异步推理与动作执行、并行计算、算子和缓存优化，并提出 **DreamZero-Flash**：训练时改变视频与动作的噪声时间分布，使模型在未来视频尚不精确时仍能生成动作。

| 论文同一任务下的设置 | 去噪步数 | 任务进度 | 单块推理时间 |
|:--|--:|--:|--:|
| DreamZero | 4 | 83% | 350 ms |
| DreamZero 直接压到一步 | 1 | 52% | 150 ms |
| DreamZero-Flash | 1 | 74% | 150 ms |

该组结果说明**减步数会损害质量，训练方案需要配套修改**。论文进一步报告在 **两张 GB200** 上约 $150\,\mathrm{ms}$/块、约 $7\,\mathrm{Hz}$ 的高层闭环；这是特定硬件和工程配置下的报告值，不应直接外推到单张 RTX 4090 或其他任务。[1]

真正的闭环不是永远播放模型想象的未来：执行一部分动作后，应编码新采集的**真实图像与真实本体状态**，更新下一轮条件历史。KV cache 可以复用因果历史，但不能替代接触反馈或消除视觉估计误差。

**本节结论：** DreamZero 说明了联合生成式 WAM 可以通过系统优化实现真机闭环，但其真实泛化证据、动作时钟和计算硬件必须连同指标一起阅读。

<a id="wam-section-04"></a>

### 4. Dream-1：零样本跨本体与能力边界

Dream Labs 在 **2026 年 10 月**发布 Dream-1 及其云端 API。官方展示其在多种未见双臂平行夹爪机器人上的零样本控制；截至本文修订日期，公开材料仍以**技术公告和产品演示**为主，并未给出 DreamZero 那样完整的权重、训练配方与消融细节。因此下面区分“官方展示”“可合理解释的机制”和“尚待验证的因果结论”。[4]

#### 4.1 让不同机器人使用同一种动作语言

Dream-1 除已支持本体的关节控制外，还可输出左右末端执行器（EEF）的目标位姿及夹爪开合。对机器人 $r$，可将部署接口抽象为

$$
A_t^{\mathrm{shared}}=\{(T_{\mathrm{EE},i}^\star,g_i)\}_{i\in\{L,R\}},\qquad
q_{t+1}^\star=\mathrm{IK}_{r}(A_t^{\mathrm{shared}};q_t,\mathcal{C}_{r}).
$$

这是**教学抽象**，不是 Dream-1 公开的精确 action tensor；IK 提供关节目标，仍需碰撞检测、轨迹约束和底层控制器执行。共享 EEF 接口减小了机器人之间的关节空间差异，但单独使用 IK 并不能赋予机器人新技能，且 VLA 同样可以采用共享 EEF 表示。[4]

#### 4.2 为什么视觉先验可能有助于跨本体？

官方介绍的观测包括**头部一个相机与左右手腕各一个相机**。头部提供物体、任务和机器人整体几何，腕部视角提供局部操作变化。不同机器人虽然关节布局不同，物体被接近、抓起、搬运、放下等视觉变化具有一部分可共享结构。可用三条互补线索理解：**共享 EEF/IK 动作接口、视频—动作时序监督、跨本体视觉表示**。

但这三者的各自独立贡献，仍需在**相同相机、动作空间、训练数据和控制器**下消融验证。不能因为 Dream-1 展示跨本体迁移，就断言“只有 WAM 能零样本跨本体”；VLA 的 LAP-3B 也报告了未见机器人上的零样本迁移结果。[4, 8]

#### 4.3 Zero-shot 不等于不需要后训练

| 层次 | 含义 | DreamZero / Dream-1 的区别 |
|:--|:--|:--|
| 未见任务/环境 | 本体可能已见，任务或场景改变 | 两者都有相关展示 |
| 少样本本体适配 | 先收集该机器人数据，再更新策略 | DreamZero 的 YAM 约 30 分钟属于此类 |
| 零样本本体迁移 | 未用新本体数据微调就直接尝试 | Dream-1 对部分双臂夹爪机器人有相关演示 |

Dream-1 公告同时指出 IK、关节限位、工作空间和动力学差异的限制，并提供 Fine-tuning-as-a-Service（FaaS）。它展示了**用 5 分钟本体数据进行一些适配**的案例；对于与平行夹爪相距较远的灵巧手配置，官方展示的是使用更多本体数据的适配，而非同等条件下的零样本能力。[4]

官方 API 每次返回约 **1.6 秒动作覆盖范围**，并公布按动作小时估算的服务价格，但没有在公告中完整提供可复现的端到端网络 $p95$ 延迟、端侧缓存和底层控制频率。因此不能直接将 DreamZero 的 $150\,\mathrm{ms}$ 结果记为 Dream-1 的 API 延迟。[4]

**本节结论：** Dream-1 的意义是展示“共享机器人动作接口 + 视频时序先验”的跨本体潜力；但当前公开证据不能证明 WAM 必然优于 VLA，也不意味着未见灵巧手可直接可靠部署。

<a id="wam-section-05"></a>

### 5. 高效 WAM：推理时究竟需要多少未来信息？

部署 WAM 的关键矛盾是：**未来信息可能改善鲁棒性，但视频模型和动作生成又会增加延迟。** 2026 年的 Fast-WAM 与两篇同名 Faster-WAM 论文探索了三个不同折中点。[3, 5, 6]

#### 5.1 Fast-WAM：视频共训练，推理只保留动作

Fast-WAM（Yuan 等，2026）保留**训练时的视频预测监督**，推理时使用视频骨干的单次表征而不再生成未来视频。作者通过消融发现：在其基准设置里，移除视频共训练的性能损失，往往比取消测试时显式未来生成更大。论文报告约 **190 ms** 推理、比其对比的显式未来生成方案快 **4 倍以上**；这是论文指定硬件和工作负载下的数字。[3]

这回答的是“**未来预测的主要收益能否在训练时得到？**”而不是“所有任务都不需要未来特征”。

#### 5.2 Faster-WAM（Ma 等）：轻量动作头

**Faster-WAM: Do World Action Models Need Deep Action Modules?**（arXiv:2608.02365）把大部分表征能力留给视频骨干，用单层动作 expert，通过 **Lite KV-Fusion** 访问多层视频特征。项目页报告在特定真机工作站上约 **129 ms**，同一实验中的 Fast-WAM 为 **502 ms**；这组数字不能与另一论文的设备直接排名。其贡献针对的是**动作头深度与计算冗余**。[5]

#### 5.3 Faster-WAM（Zhao 等）：稀疏未来条件化

**Faster-WAM: Efficient Inference-Time Future Conditioning for Robust World Action Models**（arXiv:2608.04404）研究的是另一问题：完全删除推理期未来表征，是否会牺牲分布外鲁棒性？方法使用 **SparseMoT** 与 **Interval KV-Fusion**，只在少量阶段复用未来特征。

在该论文的 LIBERO-Plus 协议中，它报告 **73.57%** 成功率，Fast-WAM 对照为 **49.14%**，同时比作者实现的 Joint-WAM 快 **2.21 倍**。这支持“推理时保留少量未来表征在部分分布偏移下有价值”，但**不是**跨论文、跨硬件的统一性能排名。[6]

| 方法 | 推理时保留什么？ | 试图解决的问题 |
|:--|:--|:--|
| DreamZero-Flash | 联合视频—动作采样，压缩生成步数 | 联合生成太慢 |
| Fast-WAM | 训练出的世界表征，主要走动作推理路径 | 不必每次显式生成未来 |
| Faster-WAM（Ma） | 多层视频特征 + 单层动作头 | 动作 expert 过深 |
| Faster-WAM（Zhao） | 稀疏未来特征 + 动作去噪 | 速度与 OOD 鲁棒性的折中 |

**本节结论：** “不生成未来视频”与“完全不使用未来信息”不是同义词。真正的技术选型，是在**无显式未来、压缩未来特征、联合未来生成**之间找到任务需要的工作点。

<a id="wam-section-06"></a>

### 6. VLA 与 WAM：如何公平比较与选择？

#### 6.1 先比较学习信号，不按名称贴标签

| 对比维度 | 典型直接动作 VLA | 典型 WAM（多种变体） |
|:--|:--|:--|
| 主要训练监督 | 观测、语言到动作 | 动作监督之外还关联未来视觉变化 |
| 常用基础先验 | VLM 的视觉语义表征 | 视频模型的时序运动表征 |
| 推理输出 | 离散动作或连续动作块 | 最终同样输出可执行动作块 |
| 推理代价 | 取决于骨干、动作头与采样步数 | 还取决于未来特征/视频是否在推理时保留 |
| 泛化假设 | 语言、对象语义和动作分布迁移 | 时序运动与交互变化有助于陌生任务 |
| 典型风险 | 动作覆盖不足、感知偏差 | 上述风险外，还可能有视频幻觉与额外延迟 |

不能说“VLA 一定单步，WAM 一定多步”；$\pi_0/\pi_{0.5}$ 等 VLA 也可以使用 Flow Matching 采样动作。也不能说“VLA 必须微调，WAM 不需要微调”：训练数据覆盖、统一动作空间、相机布局和控制器都可能决定迁移成败。LAP-3B 的零样本跨本体实验是重要的反例。[8]

#### 6.2 算力与延迟应该怎样核算？

部署显存至少包含权重、激活、KV cache、视觉 latent 与运行时工作区。对 $P$ 个参数、每参数 $b$ bit 的模型，**权重理论下界**可写为

$$
M_{\mathrm{weights}}\;[\mathrm{GB}]\approx\frac{Pb}{8\times10^9},\qquad
M_{\mathrm{peak}}>M_{\mathrm{weights}}.
$$

以十进制单位计，BF16 约为每十亿参数 $2\,\mathrm{GB}$；该值**不是**实际 GPU 显存推荐配置。视频帧数、分辨率、token 数、去噪步数、量化、共享注意力和并行方式都显著改变计算量。由于训练语料、预训练覆盖、硬件和成功率指标不统一，**不存在有根据的“WAM 一定比 VLA 贵几倍”普适数字**。

估计部署时延至少需要

$$
T_{\mathrm{e2e}}=T_{\mathrm{sense}}+T_{\mathrm{encode}}+T_{\mathrm{network}}+T_{\mathrm{model}}+T_{\mathrm{dispatch}}.
$$

工程上还应报告 $p50/p95/p99$、并发负载、动作执行时长和闭环纠偏频率。模型加速不自动意味着整条控制链同比例加速。

#### 6.3 一个可操作的选型逻辑

- **机器人动作数据充分、GPU 有限、控制频率紧张：** 优先建立直接动作 VLA/Flow policy 基线；在相同数据上加入视频共训练，检验是否真的获益。
- **新任务中物体运动变化复杂、时序先验可能重要：** 比较 Fast-WAM 与保留压缩未来特征的 WAM，重点观察分布外成功率与恢复能力。
- **需要可解释的候选未来或视觉任务计划：** 才考虑完整联合未来采样，并核算其算力与真实闭环代价。
- **机器人本体变化很大：** 首先统一动作坐标系和末端控制接口，再测零样本结果；不要把 IK 的收益错误归因于视频生成。

为了评估“视频监督的独立价值”，应固定机器人、任务、控制模式、相机、动作空间、训练数据和评价预算，只改变是否加入未来监督以及推理时保留多少未来特征。

**本节结论：** WAM 和 VLA 是可比较、可组合的策略设计，不是非此即彼的两种机器人形态。选择取决于**分布外可靠性、延迟预算、数据规模和部署接口**。

<a id="wam-section-07"></a>

### 7. 真机部署、接触操作与研究方向

#### 7.1 将模型时钟连接到机器人时钟

真机有三个需要分别报告的时间尺度：

1. **底层控制频率** $f_{\mathrm{ctrl}}$：关节或末端命令实际更新频率。
2. **策略闭环频率** $f_{\mathrm{policy}}$：模型重新读取真实观测并重新规划的频率。
3. **动作块覆盖时长** $H/f_{\mathrm{ctrl}}$：一段预测动作可执行多久。

实际部署建议采用“相机与状态同步 → WAM 推理 → 安全过滤/IK → 低层控制器 → 新观测”的分层结构。若推理是异步的，需为动作块加时间戳和有效期，在新的动作块到来时做平滑交接；失联或超时应有安全停止策略。

#### 7.2 接触操作不能只靠视觉想象

精密接触任务的核心失败模式包括：遮挡引起的物体位姿误差、接触瞬间模型时延、摩擦和柔顺性失配、手指滑移、IK 可达但碰撞不可行。视频预测有助于“物体应该如何运动”的高层先验，但**不能代替**力/触觉反馈、阻抗/柔顺控制、限幅或碰撞检测。

尤其从双臂平行夹爪迁移到**多指灵巧手**时，动作空间、接触维度与低层控制差异很大。对这一类任务，合理路线通常是：WAM 提供目标与操作意图；可观测状态估计提供闭环反馈；低层控制器负责力与稳定性；必要时使用任务示教、残差策略或 RL 后训练补偿接触误差。这是**工程研究建议**，不是 Dream-1 已证实的通用配方。

#### 7.3 评价一个 WAM 研究结果需要什么证据？

| 测量对象 | 至少应报告 |
|:--|:--|
| 任务泛化 | 已见/未见任务、完整成功率及任务进度的区别 |
| 本体泛化 | 新机器人是否参加预训练；是否收集了适配数据 |
| 时序鲁棒性 | 相机抖动、遮挡、物体位置变化、接触扰动 |
| 计算成本 | 同硬件端到端延迟、$p95$、显存、吞吐、推理步数 |
| 可执行性 | 动作约束违规、IK 失败、碰撞、滑移和恢复率 |
| 可复现性 | 权重/代码/数据协议、控制接口、实验次数与方差 |

**最值得做的消融：** 在同一骨干、机器人和数据下，比较“无视频监督 → 训练时视频监督 → 测试时压缩未来条件 → 完整联合未来生成”。这比仅比较两篇论文报告的最高成功率，更能回答“视频模型究竟为机器人控制贡献了什么”。

**课程结束时应记住三句话：**

1. WAM 的价值是**未来相关的动作表示和时序监督**，不是生成好看的视频。
2. DreamZero 展示联合生成与优化后的闭环能力；Dream-1 展示部分未见双臂夹爪机器人的迁移潜力，但公开证据层级不同。
3. 高效 WAM 的关键问题不是“是否世界模型”，而是**在保证任务可靠性的前提下，推理时保留多少未来信息**。

<a id="wam-section-08"></a>

### 参考资料

[1] Ye et al., [*World Action Models are Zero-shot Policies* (DreamZero)](https://arxiv.org/abs/2602.15922), 2026. 主要参考：联合建模、训练数据、加速与真机实验。

[2] NVIDIA GEAR, [DreamZero 官方项目与开源实现](https://github.com/dreamzero0/dreamzero), 2026.

[3] Yuan et al., [*Fast-WAM: Do World Action Models Need Test-time Future Imagination?*](https://arxiv.org/abs/2603.16666), 2026.

[4] Dream Labs, [*Zero-Shot to New Robots: Introducing Dream-1*](https://dreamlabs.ai/research/dream-1/), 2026-10. **官方技术公告；不等同于完整公开的同行评审论文。**

[5] Ma et al., [*Faster-WAM: Do World Action Models Need Deep Action Modules?*](https://arxiv.org/abs/2608.02365), 2026.

[6] Zhao et al., [*Faster-WAM: Efficient Inference-Time Future Conditioning for Robust World Action Models*](https://arxiv.org/abs/2608.04404), 2026. **与 [5] 不同的同名论文。**

[7] Su et al., [*1Step-WAM: Your World Action Model but Faster using 1-Step Action Generation*](https://arxiv.org/abs/2610.15625), 2026. 延伸阅读：一步动作生成与推理并行。

[8] Zha et al., [*LAP: Language-Action Pre-training Enables Zero-Shot Cross-Embodiment Transfer*](https://roboticsproceedings.org/rss22/p203.html), RSS 2026. 对比证据：VLA 同样可能零样本跨本体。


---

*文中标为“教学抽象”的公式不代表具体模型公开的逐项实现。*

<!-- course-full-migration:phyai:具身世界模型算法与实战教程-80c54c6a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260320-具身世界模型算法与实战教程 · 第三章_笔记

具身世界模型—第三章
主  讲:王逸奇
公众号:具身智能之心

Dreamer
D
具身智能之心
www.zdjszx.com
Dream to Control: Learning Behaviors by Latent Imagination

Dreamer
D
具身智能之心
www.zdjszx.com
Dream to Control: Learning Behaviors by Latent Imagination
这里的距离为: KL散度

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
Dreamerv2的z的最终维度为: 32x32=1024
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
Dreamerv2的如何梯度下降?
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
MASTERING ATARI WITH DISCRETE WORLD MODELS

Dreamer
D
具身智能之心
www.zdjszx.com
Dream to Control: Learning Behaviors by Latent Imagination

Dreamer
D
具身智能之心
www.zdjszx.com

Dreamer
D
具身智能之心
www.zdjszx.com

Dreamer
D
具身智能之心
www.zdjszx.com
Training Agents Inside of Scalable World Models

Dreamer
D
具身智能之心
www.zdjszx.com
Training Agents Inside of Scalable World Models

Dreamer
D
具身智能之心
www.zdjszx.com
Training Agents Inside of Scalable World Models

Genie
D
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
D
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
Latent Action Model (LAM): 从视频中提取动作标签。
LAM的编码器抽取动作, 解码器在编码器学完后抛弃。
LAM提取的动作是离散的。
• 基于Vector-Quantize(VQ)层。
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
Latent Action Model (LAM): 从视频中提取动作标签。
具身智能之心
www.zdjszx.com
Neural Discrete Representation Learning

Genie
Latent Action Model (LAM): 从视频中提取动作标签。
具身智能之心
www.zdjszx.com
Neural Discrete Representation Learning

Genie
Latent Action Model (LAM): 从视频中提取动作标签。
LAM的编码器抽取动作, 解码器在编码器学完后抛弃。
LAM提取的动作是离散的。
• 基于Vector-Quantize(VQ)层。
• 限制动作的数量,比如 |A|=8。
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
La
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
La
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
La
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
La
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

Genie
La
具身智能之心
www.zdjszx.com
Genie: Generative Interactive Environments

具身智能之心
打造行业领先的
技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
开源知识库社区
全栈、开源具身知识分享
视频号
技术视频一站式分享
小红书
行业最新动态分享
知识星球
海量图文教程和
PAPER
分享

<!-- course-full-migration:phyai:具身世界模型算法与实战教程-412009b1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260320-具身世界模型算法与实战教程 · 第二章

具身世界模型—第二章
主 讲:王逸奇
公众号:具身智能之心

序列决策
术语:
st   在t时刻, 环境与智能体的状态。 st ∈ S。
at   在t时刻, 智能体的动作。 at ∈ A。
rt   在t时刻, 智能体得到的奖励。 rt ∈ R。
st+1~p(∙| st , at) 系统转变动力学
具身智能之心
www.zdjszx.com

序列决策
术语:
xt   在t时刻, 智能体对环境的观测。 xt ∈ X
st   在t时刻, 环境与智能体的状态。 st ∈ S。
at   在t时刻, 智能体的动作。 at ∈ A。
rt   在t时刻, 智能体得到的奖励。 rt ∈ R。
st+1~p(∙| st , at) 系统转变动力学
xt~h(∙| st)  观测模型。
具身智能之心
www.zdjszx.com

序列决策
术语:
xt   在t时刻, 智能体对环境的观测。 xt ∈ X
st   在t时刻, 环境与智能体的状态。 st ∈ S。
at   在t时刻, 智能体的动作。 at ∈ A。
rt   在t时刻, 智能体得到的奖励。 rt ∈ R。
st+1~p(∙| st , at) 系统转变动力学
xt~h(∙| st)  观测模型。
具身智能之心
www.zdjszx.com

序列决策
术语:
st   在t时刻, 环境与智能体的状态。 st ∈ S。
at   在t时刻, 智能体的动作。 at ∈ A。
rt   在t时刻, 智能体得到的奖励。 rt ∈ R。
st+1~p(∙| st , at) 系统转变动力学。
T   范围, 0≤t ≤ T。
γ   折扣因子。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
模仿学习(Imitation Learning)
• 收集专家数据(状态st/观测xt ,动作at ,奖励rt )。
• 学习策略模型:at~π (∙|st) (MDP) 或 at~π (∙|xt) (POMDP)
模仿学习: 高维观测(图片)→动作。
监督学习:高维输入(图片)→类别。
区别?模仿学习应用与序列决策,容易受分布漂移影响。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
在序列决策类型的任务上, 分布漂移会随着之前的错误扩大。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
在序列决策类型的任务上, 分布漂移会随着之前的错误扩大。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
模仿学习的分布漂移, 会随着之前的错误扩大。
• 由于模仿学习往往只使用专家数据, 缺乏从之前的错误中恢复的能力。
如何避免?
• 收集从错误中恢复的数据(数据增强, Dagger算法)。
• 更好的模型(更少的错误, 扩散策略模型)。
• 模拟错误(世界模型)。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
具身智能之心
www.zdjszx.com

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
模仿学习的分布漂移, 会随着之前的错误扩大。
• 由于模仿学习往往只使用专家数据, 缺乏从之前的错误中恢复的能力。
如何避免?
• 收集从错误中恢复的数据(数据增强, Dagger算法)。
• 更好的模型(更少的错误, 扩散策略模型)。
• 模拟错误(世界模型)。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散模型
https://erdem.pl/2023/11/step-by-step-visual-introduction-to-diffusion-models

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散策略模型
• 通过去噪, 把任意时刻标准正态分布中采样的噪声变成动作。
• at:t+h~π (∙|st)。
• 预测一小段动作at:t+h也可以被称作plan (计划)。

序列决策—模仿学习
具身智能之心
www.zdjszx.com
扩散策略模型
Diffusion Policy

序列决策—模仿学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。
Planning with Diffusion For Flexible Behavior Synthesis

序列决策—模仿学习
分布飘移(distribution shift):模型训练数据分布与模型部署时的数据分布存在
差异, 导致性能下降。
模仿学习的分布漂移, 会随着之前的错误扩大。
• 由于模仿学习往往只使用专家数据, 缺乏从之前的错误中恢复的能力。
如何避免?
• 收集从错误中恢复的数据(数据增强, Dagger算法)。
• 更好的模型(更少的错误, 扩散策略模型)。
• 模拟错误(世界模型)。
具身智能之心
www.zdjszx.com

序列决策—模仿学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com
Diffuser(基于轨迹的扩散模型)
• 通过去噪, 将从标准正态分布中采样的噪声轨迹变成轨迹(状态+动作)。

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com
P一般接近1, 比如p=0.99.
(控制目标模型更新速度慢一点)

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—强化学习
具身智能之心
www.zdjszx.com

序列决策—控制
具身智能之心
www.zdjszx.com

序列决策—控制
具身智能之心
www.zdjszx.com

序列决策—控制
具身智能之心
www.zdjszx.com

序列决策—控制
具身智能之心
www.zdjszx.com

序列决策—控制
具身智能之心
www.zdjszx.com

序列决策—总结
具身智能之心
www.zdjszx.com

具身智能之心
打造行业领先的
技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
开源知识库社区
全栈、开源具身知识分享
视频号
技术视频一站式分享
小红书
行业最新动态分享
知识星球
海量图文教程和
PAPER
分享

<!-- course-full-migration:phyai:具身世界模型算法与实战教程-3b62df8e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260320-具身世界模型算法与实战教程 · 第五章_笔记

具身世界模型—第五章
主 讲:王逸奇
公众号:具身智能之心

自监督学习与世界模型
世界模型
• (状态)表征学习。
• (基于状态的)动力学模型。
具身智能之心
www.zdjszx.com

自监督学习与世界模型
世界模型
• (状态)表征学习。
• (基于状态的)动力学模型。
简单
具身智能之心
www.zdjszx.com

自监督学习与世界模型
世界模型
• (状态)表征学习。
• (基于状态的)动力学模型。
简单     难
具身智能之心
www.zdjszx.com

自监督学习与世界模型
世界模型
• (状态)表征学习。
• (基于状态的)动力学模型。
监督学习: 数据 → 标注
自监督学习: 数据 → 伪标注(来自数据本身)
• 通过预测数据本身的构造,来理解数据。
具身智能之心
www.zdjszx.com

自监督学习与世界模型
世界模型
• (状态)表征学习。
• (基于状态的)动力学模型。
监督学习: 数据 → 标注
自监督学习: 数据 → 伪标注(来自数据本身)
• 通过预测数据本身的构造,来理解数据。
• 从海量数据中学习可迁移的表征。
基于自监督学习的表征,打造世界模型!
具身智能之心
www.zdjszx.com

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
BERT
具身智能之心
www.zdjszx.com
Ref: https://www.geeksforgeeks.org/machine-learning/understanding-bert-nlp/

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
MAE
具身智能之心
www.zdjszx.com
Ref: Masked Autoencoders Are Scalable Vision Learners

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
DINO
具身智能之心
www.zdjszx.com
Ref: Emerging Properties in Self-Supervised Vision Transformers

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
DINO
具身智能之心
www.zdjszx.com
Ref: Emerging Properties in Self-Supervised Vision Transformers

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
DINOv2
具身智能之心
www.zdjszx.com
Ref: DINOv2: Learning Robust Visual Features without Supervision

自监督学习与世界模型
自监督学习: 通过预测数据本身的构造,来理解数据, 学习表征。
DINOv2
具身智能之心
www.zdjszx.com
Ref: IMAGE BERT PRE-TRAINING WITH ONLINE TOKENIZER

自监督学习与世界模型
DINO-WM: 1) 基于DINOv2提取状态表征, 2) 动力学模型。
具身智能之心
www.zdjszx.com
Ref: DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning

自监督学习与世界模型
DINO-WM: 1) 基于DINOv2提取状态表征, 2) 动力学模型。
具身智能之心
www.zdjszx.com
Ref: DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning

自监督学习与世界模型
DINO-WM: 1) 基于DINOv2提取状态表征, 2) 动力学模型。
如何提取动作? 交叉熵规划算法
具身智能之心
www.zdjszx.com
Ref: DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning

自监督学习与世界模型
DINO-WM: 1) 基于DINOv2提取状态表征, 2) 动力学模型。
如何提取动作? 交叉熵规划算法
具身智能之心
www.zdjszx.com
Ref: DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning

自监督学习与世界模型
DINO-WM利用自监督学习大幅简化训练:
Dreamer:
TD-MPC:
具身智能之心
www.zdjszx.com
Ref:

自监督学习与世界模型
DINO-WM利用自监督学习大幅简化训练:
Dreamer:
TD-MPC:
具身智能之心
www.zdjszx.com
Ref:

自监督学习与世界模型
DINO-WM利用自监督学习大幅简化训练:
Dreamer:
TD-MPC:
具身智能之心
www.zdjszx.com
Ref:

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA
具身智能之心
www.zdjszx.com
Ref: Revisiting Feature Prediction for Learning Visual Representations from Video

自监督学习与世界模型
V-JEPA
具身智能之心
www.zdjszx.com
Ref: Revisiting Feature Prediction for Learning Visual Representations from Video

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2: Droid数据集微调, 零样本实验。
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2: Droid数据集微调, 零样本实验。
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2: Droid数据集微调, 零样本实验。
具身智能之心
www.zdjszx.com
Ref: V-JEPA2: Self-Supervised Video Models Enable Understanding, Prediction and Planning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
• 更密集的预测
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
• 更密集的预测。
• 更深的监督
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
• 更密集的预测。
• 更深的监督。
• 多模态编码。
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
• 更密集的预测。
• 更深的监督。
• 多模态编码。
• 更多数据。
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

自监督学习与世界模型
V-JEPA2 → V-JEPA2.1
具身智能之心
www.zdjszx.com
Ref: V-JEPA2.1: Unlocking Dense Features in Video Self-Supervised Learning

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
具身智能之心
www.zdjszx.com
Ref:

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
具身智能之心
www.zdjszx.com
Ref: GR00T

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
具身智能之心
www.zdjszx.com
Ref: GR00T

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
具身智能之心
www.zdjszx.com
Ref: GR00T

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
具身智能之心
www.zdjszx.com
Ref: GR00T

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref: Open X-Embodiment: Robotic Learning Datasets and RT-X Models

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref: EpicKitchen
EK100: 100小时人类视频

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref: Ego4D
Ego4D: 3670小时人类视频

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref:

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref:

可扩展性
当我们提供更多的数据,可以得到更好的具身智能吗?
来自不同的实体的数据有实体差异(embodiment gaps)。
具身智能之心
www.zdjszx.com
Ref:

可扩展性
在多实体数据上(预)训练 → 有实体依赖的模型。
新实体?可能需要大量数据来微调模型。
具身智能之心
www.zdjszx.com
Ref:

可扩展性
在多实体数据上(预)训练 → 有实体依赖的模型。
新实体?可能需要大量数据来微调模型。
如果在预训练时降低模型对实体的依赖, 就能更好的适应新实体!
具身智能之心
www.zdjszx.com
Ref:

可扩展性
在多实体数据上(预)训练 → 有实体依赖的模型。
新实体?可能需要大量数据来微调模型。
如果在预训练时降低模型对实体的依赖, 就能更好的适应新实体!
具身智能之心
www.zdjszx.com
Ref:

可扩展性
光流(Optical Flow): 连续图像帧中物体、表面或边缘因运动而引起的像素移
动矢量场,反映物体或相机的真实运动轨迹。
具身智能之心
www.zdjszx.com
Ref: GMFlow

可扩展性
光流(Optical Flow)即视觉动作。
光流使不同的实体(机器人, 人类)共享相同的动作空间!
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
通过与世界模型的端到端训练, 将光流(2个通道的照片)压缩为向量。
• 去除噪音。
• 去除冗余信息 (实体/物体的具体形状等)。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
Latent Policy Steering (LPS):
1) 不依赖实体的世界模型预训练
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
Latent Policy Steering (LPS):
1) 不依赖实体的世界模型预训练, 2)目标实体微调
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
Latent Policy Steering (LPS):
1) 不依赖实体的世界模型预训练, 2)目标实体微调, 3) 部署。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
Latent Policy Steering (LPS)的部署:
1) 针对目标实体, 收集一个专家数据集。
2) 用模仿学习训练扩散策略模型。
3) 世界模型对专家数据集微调。
• 丢弃光流, 使用机器人动作。
• 训练健壮的价值函数。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models
LPS推理过程:
1) 从策略模型采样N个样本。
2) 通过世界模型和价值函数评价样本。
3) 执行最好的样本。

可扩展性
依赖与不依赖实体的预训练对性能的影响?
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
依赖与不依赖实体的预训练对性能的影响?
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
可扩展性:
• 更多实体→更多数据→更好的模型/性能。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
世界模型+价值函数展示纠错。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
光流的优点:
• 计算简单。
• 不同实体共享。
光流的缺陷:
• 仅适用于固定视角。
• 相同实体在不同视角下呈现不同的光流。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
不同动作对扩展性的影响。
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models
性质 \ 种类 普通动作 潜动作 光流
计算/学习难度 无 难 (需要训练) 简单
实体共享 否 是 是
一致性 是 否 否
意义 明确 (位移旋转) 不明确 (VQ-VAE) 明确 (矢量场)

可扩展性
如何利用无动作标注的视频?
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets
ID:
OOD:

可扩展性
Unified World Model (UWM)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
• 统一训练方式: 扩散。
• 灵活利用有/无动作标签的数据。
• 数据↑ → 模型性能↑ 。
UWM部署时是以策略模型的形式部署的。
• 与视频预测相关的任务更像是辅助损失(auxiliary loss)。
具身智能之心
www.zdjszx.com
Ref: Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets

可扩展性
Unified World Model (UWM)。
• 统一训练方式: 扩散。
• 灵活利用有/无动作标签的数据。
• 数据↑ → 模型性能↑ 。
UWM部署时是以策略模型的形式部署的。
• 与视频预测相关的任务更像是辅助损失(auxiliary loss)。
DreamZero:
• 部署时: 即预测视频也预测动作。
• 策略学习=视频预测 + 逆动力学预测。
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies
k 为一段动作的时间点, zk, ak共享tk ∈[0, 1] (流匹配的时间参数)。

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
学习策略:学习视频预测+学习逆动力学。
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
学习策略:学习视频预测+学习逆动力学。
利用视频生成模型作为先验, “简化”策略学习!
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

可扩展性
DreamZero:
学习策略:学习视频预测+学习逆动力学。
利用视频生成模型作为先验, “简化”策略学习!
缺点:
• 视频包含大量与动作执行无关的细节。
• 视频预测错 → 动作错。
• 效率。
具身智能之心
www.zdjszx.com
Ref: World Action Models are Zero-shot Policies

具身智能之心
打造行业领先的
技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
开源知识库社区
全栈、开源具身知识分享
视频号
技术视频一站式分享
小红书
行业最新动态分享
知识星球
海量图文教程和
PAPER
分享

<!-- course-full-migration:phyai:具身世界模型算法与实战教程-7d4ab0af -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20260320-具身世界模型算法与实战教程 · 第四章_笔记

具身世界模型—第四章
主 讲:王逸奇
公众号:具身智能之心

VLA
D
具身智能之心
www.zdjszx.com

VLA
D
具身智能之心
www.zdjszx.com
BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning

VLA
D
具身智能之心
www.zdjszx.com
BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning

VLA
D
具身智能之心
www.zdjszx.com
BC-Z: Zero-Shot Task Generalization with Robotic Imitation Learning

VLA
D
具身智能之心
www.zdjszx.com
RT-1: Robotics Transformer for real-world control at scale

VLA
D
具身智能之心
www.zdjszx.com
RT-1: Robotics Transformer for real-world control at scale

VLA
D
具身智能之心
www.zdjszx.com
RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

VLA
D
具身智能之心
www.zdjszx.com
RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

VLA
D
具身智能之心
www.zdjszx.com
RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

VLA
D
具身智能之心
www.zdjszx.com
RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control

VLA
D
具身智能之心
www.zdjszx.com
Open X-Embodiment: Robotic Learning Datasets and RT-X Models

VLA
D
具身智能之心
www.zdjszx.com
Open X-Embodiment: Robotic Learning Datasets and RT-X Models

VLA
D
具身智能之心
www.zdjszx.com
Open X-Embodiment: Robotic Learning Datasets and RT-X Models

VLA
D
具身智能之心
www.zdjszx.com
OpenVLA: An Open-Source Vision-Language-Action Model

VLA
D
具身智能之心
www.zdjszx.com
OpenVLA: An Open-Source Vision-Language-Action Model

VLA
D
具身智能之心
www.zdjszx.com
π0.5 : a Vision-Language-Action Model with Open-World Generalization

VLA
D
具身智能之心
www.zdjszx.com
π0.5 : a Vision-Language-Action Model with Open-World Generalization

VLA
D
具身智能之心
www.zdjszx.com
π0.5 : a Vision-Language-Action Model with Open-World Generalization

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref:

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref:

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
TD-MPC的推理过程
具身智能之心
www.zdjszx.com
Ref: Temporal Difference Learning for Model Predictive Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Scalable, Robust World Models for Continuous Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Scalable, Robust World Models for Continuous Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Scalable, Robust World Models for Continuous Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Scalable, Robust World Models for Continuous Control

世界模型—推理规划
D
具身智能之心
www.zdjszx.com

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref:

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref:

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Steering Your Generalists: Improving Robotic Foundation Models via Value Guidance

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: From Foresight to Forethought: VLM-In-the-Loop Policy Steering via Latent Alignment

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: From Foresight to Forethought: VLM-In-the-Loop Policy Steering via Latent Alignment

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: Latent Policy Steering with Embodiment-Agnostic Pretrained World Models

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref:

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

世界模型—推理规划
D
具身智能之心
www.zdjszx.com
Ref: A Smooth Sea Never Made a Skilled SAILOR: Robust Imitation via Learning to Search

具身智能之心
打造行业领先的
技术与产业交流平台
公众号
干货每日放送
B站
不定期直播
+
最新视频
开源知识库社区
全栈、开源具身知识分享
视频号
技术视频一站式分享
小红书
行业最新动态分享
知识星球
海量图文教程和
PAPER
分享

