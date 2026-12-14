+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "运动控制"
skill_id = "motion-control"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 5
description = "运动控制：伺服控制与 PID、阻抗/导纳控制、力控制、全身控制 WBC（QP 力分配），含控制律推导、对比表、代码与面试追问链。"
math = true
+++

# 运动控制

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`motion-control`

## 技能概述

运动控制把高层的期望运动（位置/速度/力）转成关节力矩或电机指令。三个层次：**底层伺服**（关节级 PID 跟踪）、**交互控制**（阻抗/导纳控制，调节机器人与环境的力交互）、**全身控制 WBC**（多任务优先级 + QP 力分配）。对机器人尤其是接触任务（抓取、装配、足式），"控制好力"比"控制好位置"更关键。

```mermaid
flowchart TD
    A[期望: 位置/速度/力] --> B[关节伺服<br/>PID + 前馈]
    A --> C[交互控制<br/>阻抗/导纳/力控制]
    A --> D[全身控制 WBC<br/>任务优先级 + QP]
    B & C & D --> E[关节力矩/电机指令]
    E --> F[机器人本体]
    F -->|力/位置反馈| B & C & D
```

## 伺服控制

关节级最基础的是 PID：
$$\tau = K_p(q_d-q)+K_d(\dot q_d-\dot q)+K_i\int(q_d-q)\,dt + \tau_{ff}$$
前馈项 $\tau_{ff}$（重力补偿、动力学前馈）能显著提升跟踪精度。工程要点：积分饱和、微分噪声滤波、采样频率（见 `rt-loop`）。

## 阻抗与导纳控制

两者都用于调节机器人与环境接触时的柔顺性，但"因果"相反：
- **阻抗控制**：给定位置输入，通过控制律让机器人表现出期望的"质量-阻尼-刚度"动态（输出力响应）。适合环境位置已知、要控制接触力。
- **导纳控制**：给定力输入，让机器人表现出期望的柔顺运动（输出位置响应）。适合力控末端、要控制运动响应。

| 控制方式 | 输入 | 输出 | 适用 |
|---|---|---|---|
| 位置控制 | 目标位置 | 力矩 | 无接触/弱接触 |
| 力控制 | 目标力 | 力矩 | 恒力接触（打磨） |
| 阻抗控制 | 位置 | 表现出期望阻抗（力响应） | 已知环境的力调节 |
| 导纳控制 | 力 | 表现出期望导纳（位置响应） | 拖拽示教、柔顺 |

## 全身控制（WBC）

人形/四足机器人有多个任务同时要满足（保持平衡、跟踪末端轨迹、维持姿态），且受接触力/摩擦锥/关节限位约束。WBC 把这些写成带优先级的二次规划（QP）：
$$
\min_{\ddot q,\,f}\ \sum_i w_i\lVert J_i\ddot q+\dot J_i\dot q-\ddot x_i^{des}\rVert^2
$$
$$\text{s.t.}\quad M\ddot q + C = S^\top\tau + J_c^\top f,\quad f\in\mathcal{K}\ (\text{摩擦锥}),\quad \tau_{min}\le\tau\le\tau_{max}$$

高优先级任务（平衡/接触）作为硬约束或大权重，低优先级任务（姿态美观）用小权重——这是层次化 QP（HQP）思想。

## 代码：关节 PD + 重力补偿

```python
def joint_pd_with_gravity(q, qd, q_des, qd_des, M, g, Kp, Kd):
    e = q_des - q
    ed = qd_des - qd
    tau_ff = g(q)                     # 重力补偿前馈
    tau = Kp @ e + Kd @ ed + tau_ff
    return np.clip(tau, -TAU_MAX, TAU_MAX)   # 力矩限位
```

## 面试追问链

- **Q：阻抗控制和导纳控制的区别？** → 阻抗控制输入位置、输出表现为期望阻抗（力响应）；导纳控制输入力、输出表现为期望导纳（位置响应）；二者互为对偶。
- **Q：为什么接触任务不能只用位置控制？** → 位置控制会让机器人"硬顶"环境，力可能失控；需力/阻抗控制调节柔顺性。
- **Q：WBC 为什么用 QP？** → 多任务、多约束（动力学/摩擦锥/限位）下要实时求一个折中最优的关节力矩，QP 能高效求解且可编码优先级。
- **Q：什么是摩擦锥约束？** → 接触力必须落在摩擦锥内（切向力 ≤ μ×法向力），否则足端打滑；WBC 必须显式加这个约束。
- **Q：前馈在伺服里为什么重要？** → 重力/动力学前馈提供大部分所需力矩，反馈只需修正误差，能显著提升跟踪精度与响应速度。

<!-- course-full-migration:foundation-of-embodied-ai -->
## 具身智能运动控制强化学习

| 项目 | 说明 |
|---|---|
| 主题 | 运动控制强化学习 |
| 修订日期 | 2026-10-30 |
| 前置知识 | 机器人动力学、底层控制与入门强化学习 |
| 许可 | CC BY-NC-SA 4.0 · Xiong Zeng and contributors |

### 1. 什么是运动控制强化学习？

#### 1.1 运动控制 RL 在机器人系统中的位置

机器人通常需要三个相互协作的层次：高层决定**做什么**（任务规划、VLA 等）；运动层决定**怎样运动**（运动规划、Motion Tracking、RL）；底层决定**如何执行**（PD、阻抗控制、逆运动学、驱动器）。运动控制 RL 主要学习中间层的反馈策略，也可以根据动作接口直接学习力矩控制。它不是对传统控制的替代，而是与已有控制器组合。

对于目标条件控制器：

$$
a_t=\pi_\theta(o_t,c_t),
$$

其中 $o_t$ 是可获得的传感器观测，$c_t$ 是目标速度、目标位姿或参考运动，$a_t$ 是策略动作。**动作不是电机必然直接接收的指令**；它通常先经限幅、IK/PD 或执行器接口变换。

```mermaid
%% DIAGRAM:control_loop
flowchart LR
  O[传感器观测与目标] --> P[RL 运动策略]
  P --> S[限幅与安全检查]
  S --> L[PD / IK / 执行器]
  L --> R[机器人及环境]
  R --> E[传感器与状态估计]
  E --> O
```

上述闭环中，状态估计器可能根据相机和历史观测提供估计值，而非真实状态。控制系统通常存在**不同的时钟**：策略推理频率 $f_\pi$、底层控制频率 $f_c$、物理积分或执行器更新频率 $f_{\mathrm{phys}}$；三者不必相等。实际部署要验证命令保持、延迟及时间戳一致性，不能仅复制网络权重。

#### 1.2 与具身基础模型 RL 后训练的区别

| 对比维度 | 运动控制 RL | VLA/WAM 等基础模型后训练 |
|:--|:--|:--|
| 典型起点 | 新建或已有低层运动策略 | 已预训练的感知—动作模型 |
| 主要目标 | 稳定性、轨迹精度、接触与恢复 | 提高复杂任务的成功率、适应新条件 |
| 常见观测 | 关节、IMU、局部目标或估计位姿 | 图像、语言、本体感知等 |
| 常见动作 | 关节目标、力矩、末端命令 | 动作序列、末端命令或关节动作 |

二者边界并不绝对。高层 VLA 可以输出目标，低层 RL 负责稳定执行；低层运动策略也可以作为基础模型的动作执行模块。本教程重点研究**物理交互驱动的闭环运动控制**。

#### 1.3 用两类任务贯穿全文

**案例 A：Unitree G1 速度跟踪**。给定前进、侧移和转向指令，让双足机器人保持平衡并跟踪速度。核心难点是地面接触、抗扰与身体稳定。

**案例 B：Tron2 + Revo3 螺丝刀操作**。从桌面变化的初始位姿抓取螺丝刀，搬运至目标区域并完成指定旋转（不涉及拧螺钉），同时应对滑动与扰动。核心难点是臂手协同、多接触、视觉估计和恢复。

腿式、全身动作跟踪、机械臂操作和灵巧手操作是**任务类别**，不是彼此竞争的算法。

<a id="motion-section-02"></a>

### 2. 如何定义一个运动控制 RL 任务？

最基本的任务接口包括 **Observation、Command/Goal、Action、Reward、Reset、Termination、Dynamics**。决定训练能否成功的第一步，通常不是选择更复杂的网络，而是把这些接口定义清楚。

#### 2.1 Observation：策略真正知道什么？

一个常见的本体感知观测为：

$$
o_t=[q_t,\dot q_t,\omega_t,\hat g_t,a_{t-1},c_t],
$$

其中 $q_t,\dot q_t$ 表示关节状态，$\omega_t$ 表示机身角速度，$\hat g_t$ 表示机身坐标系中的重力方向，$a_{t-1}$ 是前一步动作。对于灵巧操作，还可加入视觉估计的物体位姿 $\hat T_{\mathrm{obj},t}$ 和目标 $T_{\mathrm{goal}}$。

| 观测设计问题 | G1 行走 | Tron2 + Revo3 操作 |
|:--|:--|:--|
| 关键可部署信息 | 编码器、IMU、速度命令 | 臂/手编码器、头/腕相机、任务目标 |
| 部分可观测量 | 地面摩擦、真实接触、外部扰动 | 物体接触、滑动、遮挡下的 6D 位姿 |
| 常见补救 | 观测历史、状态估计、适应模块 | 时间滤波、视觉重定位、观测历史 |

**重要边界**：仿真器提供的真实摩擦、接触力、物体速度等可能只适合教师或 Critic。部署 Actor 不应依赖真机无法测得的“特权状态”。若使用观测历史，记为 $h_t=(o_{t-k},\ldots,o_t)$，可交由 MLP、GRU 等模块编码。

#### 2.2 Action：策略输出什么？

腿式运动常用**关节位置目标**：

$$
a_t=\pi_\theta(o_t,c_t),\qquad
q_t^{\mathrm{target}}=q^{\mathrm{default}}+s_a a_t.
$$

底层 PD 可进一步转为力矩命令：

$$
\tau_t=K_p(q_t^{\mathrm{target}}-q_t)
       +K_d(\dot q_t^{\mathrm{target}}-\dot q_t),
$$

其中 $K_p,K_d$ 是控制增益；若目标速度取零，则退化为常见的 $-K_d\dot q_t$。需要核对执行器是否真的接受关节目标，及其内部是否已有控制环。

机械臂可以输出笛卡尔位姿增量 $\Delta x_t$，再通过 IK 或操作空间控制转换为关节命令；灵巧手可输出手指关节目标。**策略动作空间、控制器输入空间和驱动器命令空间可以不同**。

#### 2.3 Reward：如何定义“做得好”？

先写清任务目标，再增加必要的稳定性与代价约束：

$$
r_t=r_t^{\mathrm{task}}+r_t^{\mathrm{stability}}-r_t^{\mathrm{cost}}.
$$

例如，G1 的速度跟踪奖励可写成：

$$
r_t^{v}=\exp\!\left(-\frac{\|v_t-v_t^{\mathrm{cmd}}\|^2}{\sigma_v^2}\right),\qquad
r_t^{\mathrm{smooth}}=-\|a_t-a_{t-1}\|^2.
$$

平衡、足部滑动、关节限位和能耗项是补充约束；不要因为“速度奖励高”就容许跌倒或异常摆腿。对于螺丝刀任务，可分别设置抓取、抬起、搬运、旋转和稳定性信号，但**最终成功率**始终应独立于训练奖励报告。所有权重必须经任务验证，不能把示例数值当作现成参数。

#### 2.4 Reset 与 Termination：从哪里学习，何时结束？

普通行走可从站立姿态开始；复杂动作与多阶段操作若总从初始状态出发，策略很难遇到中途恢复情形。**Reference State Initialization（RSI）**从参考轨迹的不同时刻初始化：

$$t_0\sim\mathrm{Uniform}(0,T).$$

进一步可对接触建立、足部落地、物体滑移等困难事件**加权采样**（event-biased RSI）。前提是重置后的状态满足运动学与接触一致性，不能把物体凭空置于不可实现的稳定接触状态。

Termination 应明确区分：任务成功、碰撞或跌倒失败、对象掉落、安全越界和时间超时。若过早结束训练，可能让策略学会规避困难状态，而不是恢复。

<a id="motion-section-03"></a>

### 3. 如何训练运动控制策略？

#### 3.1 首先区分三种不同的“选择”

| 层次 | 回答的问题 | 典型选项 |
|:--|:--|:--|
| **学习起点** | 从哪里获得行为？ | 从零探索、参考动作、已有控制器加残差 |
| **优化器** | 如何用数据更新策略？ | PPO、SAC、Model-Based RL |
| **部署方式** | 真机观测不足怎么办？ | Asymmetric Actor-Critic、Teacher–Student、RMA |

因此“PPO vs Residual RL”是一个错误的二选一：可以**用 PPO 训练残差动作**，也可以**用 PPO 训练 Motion Tracking 教师，再蒸馏成学生**。

#### 3.2 从零学习、Motion Tracking 与 Residual RL

**从零 RL**只利用任务反馈，适合能够探索到奖励信号的任务，例如基础速度控制；难点是稀疏奖励和高维接触探索。

**Motion Tracking RL**给出目标运动 $m_t^{\mathrm{ref}}$，策略通过与动力学环境交互，学习在外部扰动和物理约束下跟踪运动。它是**任务/训练目标**，不是一种独立的优化器。

**Residual RL**在已有控制器或参考命令上进行局部修正：

$$
u_t=\operatorname{Shield}\!\left(\nu_t^{\mathrm{base}}+\alpha\,\Delta\nu_\theta(o_t),\,o_t\right).
$$

其中 $\nu$ 表示发送给下一级控制器的命令；$\alpha$ 与 Shield 分别限制残差范围与执行约束。Shield 在这里只表示工程限幅或校验逻辑，**不意味着形式化安全保证**。Motion Tracking 可以输出全量关节目标，也可以与 Residual RL 组合；二者不能画等号。

#### 3.3 PPO、SAC 与 Model-Based RL 分别适合什么？

| 优化方法 | 有利条件 | 主要限制 |
|:--|:--|:--|
| PPO（on-policy） | 大量并行仿真、稳定训练基线、动作跟踪 | 采样更新后需要新轨迹；数据复用有限 |
| SAC（off-policy） | 连续动作、回放池可复用、交互成本较高 | Critic 偏差、回放分布与接触任务稳定性 |
| Model-Based RL | 可学习足够准确的短时动力学并用于规划或梯度优化 | 模型误差累积、接触不连续和模型偏差 |

这里不重复 PPO、GAE、SAC 或 Q-learning 的数学推导。**选型原则**：先检查任务是否可被探索、数据如何获得、能否可靠批量仿真，再决定优化器；并行程度并不自动决定最终策略的好坏。

#### 3.4 一条合理的学习路线

对于 G1，先选择“从零 + PPO + 本体感知 Actor”；加入扰动和随机化后评估鲁棒性。对于螺丝刀操作，若已有遥操作轨迹或传统控制器，通常更适合从“参考跟踪或残差 + RL”出发，并使用可部署观测训练学生策略。两者最终都要通过独立测试集评价，不能仅观察训练 reward 曲线。

<a id="motion-section-04"></a>

### 4. 如何从人类动作学习机器人运动？

#### 4.1 从演示到可执行的参考运动

```mermaid
%% DIAGRAM:motion_pipeline
flowchart LR
  D[人体动捕 / 视频 / 遥操作] --> M[动作重建与重定向]
  M --> R[机器人参考动作]
  R --> P[Motion Tracking RL]
  P --> F[物理仿真与反馈]
  F --> P
```

人类手指、机械臂与人形机器人的自由度和关节限位不同。**Motion Retargeting**需要对齐运动语义与末端接触，同时检查机器人工作空间、速度、碰撞和接触可行性。重定向轨迹只是训练目标，通常不能直接逐帧回放在真实机器人上。

#### 4.2 Behavior Cloning 不是 Motion Tracking RL

Behavior Cloning（BC）通过监督学习拟合演示动作：

$$
\mathcal L_{\mathrm{BC}}(\theta)
=\mathbb E_{(o,a^{\mathrm{demo}})}\!\left[\|\pi_\theta(o)-a^{\mathrm{demo}}\|^2\right].
$$

Motion Tracking RL 则优化闭环的累计跟踪回报：

$$
\max_\theta\;\mathbb E_{\pi_\theta}\left[\sum_{t=0}^{T}\gamma^t
r_{\mathrm{track}}(s_t,m_t^{\mathrm{ref}})\right].
$$

BC 直接拟合动作标签，可能因分布偏移积累误差；Motion Tracking RL 可以在物理交互中探索纠偏行为。不过，若重定向参考本身不可行，RL 也不能凭空创造有效接触。BC 预训练 + RL 改进也是合理组合。

#### 4.3 如何设计跟踪奖励与参考条件？

典型跟踪奖励由关节、根部、末端和接触误差组成，例如：

$$
r_t^{\mathrm{track}}
=w_q\exp\!\left(-\frac{\|q_t-q_t^{\mathrm{ref}}\|^2}{\sigma_q^2}\right)
+w_e\exp\!\left(-\frac{\|p_{e,t}-p_{e,t}^{\mathrm{ref}}\|^2}{\sigma_e^2}\right).
$$

实际任务还需要根部姿态、目标完成、稳定性和动作平滑等项。注意用统一坐标系计算误差，明确采用世界坐标还是机器人局部坐标；不要让 Actor 偷看真机无法获得的全球真值。向策略提供短时**未来参考窗口**时，还要考虑实时可用的参考信息与命令延迟。

#### 4.4 DeepMimic、AMP 与 RSI 解决不同问题

**DeepMimic [2]**：用逐帧参考动作奖励加物理交互学习复杂动作；说明“模仿运动”并非机械回放。

**AMP [3]**：用判别器从动作数据学习运动风格奖励，不要求严格跟踪给定时刻的一条轨迹；适合关注动作分布而非精确相位同步的情况。

**RSI**：通过不同参考相位的初始化增加训练覆盖；对落地、接触变化等关键事件可偏置采样。RSI 是初始化策略，不是模仿奖励，也不是优化算法。

这三者不应被排列成完全互斥的算法；DeepMimic 风格的跟踪任务可以与更合理的重置和任务课程共同使用。

#### 4.5 SuperMimic：改变的是优化效率，不是任务定义

**SuperMimic [7]**针对大规模人形 Motion Tracking，使用从仿真器转移数据拟合的**共享可微世界模型**，在短时想象轨迹上通过 BPTT 将梯度传播至控制策略。与在真实/高精度仿真器中反复采样并用 model-free RL 更新相比，它尝试提高策略学习效率。

它与 SONIC 的关键区别在于**动力学是否通过学习的可微模型辅助优化**，不是“是否属于 Motion Tracking”。可微模型可能在强接触或未见状态处产生偏差；训练效率与真机鲁棒性必须分别验证，不能仅凭模型内回报判断部署效果。

<a id="motion-section-05"></a>

### 5. 如何从单一动作扩展到通用运动控制？

#### 5.1 通用性的核心是命令空间与训练覆盖

单条轨迹控制器主要回答“跟上这段动作”。通用运动控制器还需要理解多种条件：目标速度、根部姿态、头手目标、关节片段、运动 token 等。可写为：

$$a_t=\pi_\theta(o_{\le t},c_t,z_t),$$

其中 $c_t$ 是任务命令，$z_t$ 可以是历史编码或适应变量。需要处理不同目标模式的**语义、掩码、单位、坐标系和切换时的连续性**，而不是简单把网络做大。

#### 5.2 三个代表性方向

| 工作 | 核心贡献 | 对教程的启示 |
|:--|:--|:--|
| **HOVER [4]** | 多种全身控制模式的统一命令表示与策略蒸馏 | 共享策略可以通过 mode mask 支持不同控制目标 |
| **BeyondMimic [5]** | 高质量动作跟踪基元 + 引导式扩散来生成/组合下游动作 | 低层跟踪能力与上层运动生成是不同模块 |
| **SONIC [6]** | 大规模动作跟踪训练与统一运动 token 接口 | 数据规模、运动覆盖与统一接口可支持多类上层指令 |

**不要混淆**：HOVER 着重多控制模式，BeyondMimic 引入生成式动作组合，SONIC 着重扩展跟踪数据与控制覆盖；SuperMimic 则主要研究怎样**更高效地训练**运动跟踪器。它们不是同一指标下的一条单向演进链。

#### 5.3 什么才算“通用”？

至少分开报告：（1）训练集中未见运动的跟踪误差与完成率；（2）未见目标/命令及切换时的稳定性；（3）摩擦、载荷和感知误差变化时的性能；（4）扰动恢复；（5）实际闭环延迟。一个能复现大量训练轨迹的模型，不自动具备跨本体泛化、视觉任务规划或高层推理能力。

<a id="motion-section-06"></a>

### 6. 如何实现 Sim-to-Real？

#### 6.1 仿真与真实世界究竟差在哪里？

| 不确定性 | 例子 | 优先处理方式 |
|:--|:--|:--|
| 动力学差异 | 质量、惯量、摩擦、执行器响应 | 标定、系统辨识、合理随机化 |
| 感知差异 | IMU 噪声、遮挡、物体位姿误差 | 状态估计、历史观测、重定位 |
| 时间差异 | 推理、通信、执行器延迟 | 统一时间戳、时延建模与频率验证 |
| 几何/接口差异 | 零位、关节方向、TCP、相机外参 | **先修复校准**，不能只依赖 RL 补偿 |
| 未覆盖状态 | 侧滑、失抓、外力冲击 | 扰动训练、事件采样、恢复策略 |

**Sim-to-Real 不是单一算法**；它是模型、估计、训练分布、控制频率与安全工程共同组成的链路。

#### 6.2 Asymmetric Actor-Critic、Teacher–Student 与 RMA

**Asymmetric Actor-Critic**：Actor 只读真机可用观测 $o_t$，Critic 在训练阶段可利用更完整的仿真状态 $s_t$，以改善价值估计。**不需要有第二个要蒸馏的 Actor**。

**Teacher–Student**：先训练可使用额外信息的教师 $\pi_T(s_t)$，再由只看部署观测的学生 $\pi_S(h_t)$ 学习其行为：

$$\mathcal L_{\mathrm{distill}}=\mathbb E\left[\|\pi_S(h_t)-\pi_T(s_t)\|^2\right].$$

学生需要在自身访问到的状态分布上得到检查或再训练，否则单纯监督蒸馏会出现闭环分布偏移。

**RMA [8]**：通过历史观测估计隐含环境/动力学信息，结合基础策略进行快速适应。它关注的是**随时间变化的隐变量估计与控制适应**，不是 Teacher–Student 的别名。

#### 6.3 Domain Randomization 与 Sim-to-Sim

将质量、摩擦、接触、传感器噪声、延迟等参数记为 $\xi$，训练时从经校准的分布中采样：

$$\xi\sim p_{\mathrm{train}}(\xi),\qquad
\max_\theta\;\mathbb E_{\xi}\left[J(\pi_\theta;\xi)\right].$$

随机化范围应被硬件规格和测量结果约束，**不是越大越好**。可在 Isaac Lab 训练后用 MuJoCo 进行 Sim-to-Sim 检查，重点排查控制接口、接触参数与数值差异；跨仿真器成功也**不等于**真机可安全部署。

#### 6.4 闭环恢复比“只会成功的一次执行”更重要

真实控制应形成“观测 → 估计 → 动作 → 反馈 → 误差修正”的循环。对螺丝刀任务，头/腕相机提供物体位姿估计，编码器提供机器人状态；若存在遮挡或估计失效，需要置信度门限、短时预测、重新观测或安全停止。接触滑动、抓取松动和物体掉落是**不同事件**，对应不同的恢复选择：增大接触稳定性、重新抓取或终止重置。

恢复不是奖励函数里加一项就自动出现的能力；训练还要覆盖偏离参考轨迹的状态，并避免让策略借助仿真特权信息预测不可观测的未来。

#### 6.5 部署前的最小核验

确认关节顺序、正负号、单位、坐标系、相机外参和目标定义一致；确认动作比例、控制周期、底层增益、执行器限位和延迟与训练假设一致；定义推理超时、通信失联、异常碰撞和紧急停止处理；从低风险条件逐步扩大工作范围。所有实机接触任务必须具备硬件与软件保护，不能将“RL 策略已经收敛”等同于安全性证明。

<a id="motion-section-07"></a>

### 7. 两个贯穿案例与评价方法

#### 7.1 案例 A：G1 速度跟踪

**任务**：给定 $c_t=(v_x^{\mathrm{cmd}},v_y^{\mathrm{cmd}},\omega_z^{\mathrm{cmd}})$，保持直立、跟踪速度并应对适度扰动。

| 设计要素 | 建议基线 | 关键检查 |
|:--|:--|:--|
| Observation | 关节状态、IMU、重力方向、历史动作、速度命令 | 不输入真机无来源的精确接触真值 |
| Action | 关节位置目标 + 底层 PD | 关节映射、速率、目标保持 |
| Reward | 线/角速度跟踪 + 姿态稳定 + 平滑约束 | 避免高速摆腿、滑动和异常摔倒 |
| Reset/失败 | 站立起步；跌倒、碰撞、超时终止 | 扰动后的恢复应专门测试 |
| 训练起点 | 从零 RL + PPO | 扩展目标速度与地形分布 |

训练逻辑：首先让策略在平地实现基本速度跟踪，再扩展转向/变速命令；之后引入推力、地面摩擦和负载变化。**更复杂的随机化只应在基线可靠后加入**。评价时报告速度跟踪误差、跌倒率、扰动恢复率、足部滑动与推理延迟，而不只是 Reward。

#### 7.2 案例 B：Tron2 + Revo3 螺丝刀操作

**任务顺序**：从变化的桌面位姿拾取螺丝刀 → 保持可靠抓取 → 移至目标区域 → 旋转指定角度 → 在扰动后保持或恢复。这里的“旋转”指操纵工具自身，不包含真实螺纹啮合或拧紧扭矩控制。

```mermaid
%% DIAGRAM:dex_loop
flowchart TD
  V[头/腕相机 + 关节编码器] --> E[物体估计与任务目标]
  E --> P[臂手闭环策略]
  P --> S[安全限幅 / 异常检测]
  S --> A[机械臂 IK / 关节控制]
  S --> H[手指关节控制]
  A --> O[Tron2 + Revo3 与物体接触]
  H --> O
  O --> V
```

| 设计要素 | 具体建议 |
|:--|:--|
| Observation | 臂/手关节状态、头/腕相机的估计物体位姿、目标、历史动作；无触觉硬件时不要假设有真实接触力 |
| Action | 机械臂末端增量或关节目标 + 手指关节目标；必要时加入有界残差 |
| Reward | 抓取、抬起、目标位置、旋转角度、稳定性和动作平滑；完整任务成功单独统计 |
| Reset | 随机物体位姿、夹持状态及可行的关键接触阶段；对滑动/释放事件加权采样 |
| Failure/Recovery | 视觉失效、接触丢失、碰撞、越界、掉落；采取重定位、重抓或安全终止 |

三种训练路线对应不同起点：**从零 RL**不依赖演示但接触探索困难；**Motion Tracking RL**利用人手/遥操作重定向参考降低探索难度；**Residual RL**在 IK、轨迹跟踪或已有抓取策略上学习有限接触修正。它们可以串联，不必互斥。优先保证重定向轨迹的物理可行性与真机执行频率一致，再引入更复杂的视觉闭环和扰动恢复。

#### 7.3 用统一的评估框架比较两类任务

| 维度 | G1 速度控制 | 螺丝刀操作 |
|:--|:--|:--|
| 任务表现 | 速度/转向误差、目标保持时间 | 完整成功率、目标位姿/旋转误差 |
| 稳定性 | 摔倒率、滑动、姿态误差 | 掉落率、异常接触、动作平滑度 |
| 泛化 | 未见速度、地形、负载 | 未见物体位姿、接触摩擦、遮挡 |
| 恢复 | 推力后恢复率及恢复时间 | 滑动/丢失目标后的恢复率及时间 |
| 部署 | 频率、推理延迟、接口一致性 | 视觉延迟、重定位次数、安全停机率 |

评估集应与训练随机化分布和演示轨迹**明确隔离**；结果至少区分已见/未见任务、无扰动/有扰动条件及仿真/真机。报告样本数与失败类型，避免以平均跟踪误差掩盖少量严重失败。

#### 7.4 核心结论

**一条主线**：定义任务 → 设计闭环观测与执行接口 → 选择学习起点与优化器 → 引入参考运动/通用命令 → 处理真实世界差异 → 独立评估成功、泛化与恢复。


<a id="motion-section-08"></a>

### 参考阅读与开源入口

**基础与动作学习**：

1. [Rudin et al. — Learning to Walk in Minutes (CoRL 2022)](https://proceedings.mlr.press/v164/rudin22a.html)：并行运动控制 RL 与课程学习。
2. [Peng et al. — DeepMimic (2018)](https://arxiv.org/abs/1804.02717)：参考动作、物理跟踪与恢复。
3. [Peng et al. — AMP (2021)](https://arxiv.org/abs/2104.02180)：对抗式运动先验。
4. [He et al. — HOVER (ICRA 2025)](https://arxiv.org/abs/2410.21229)：多模式统一全身控制。
5. [Liao et al. — BeyondMimic](https://arxiv.org/abs/2508.08241)：动作跟踪基元与引导式扩散。
6. [Luo et al. — SONIC (Science Robotics, 2026)](https://nvlabs.github.io/GEAR-SONIC/)：大规模运动跟踪与统一运动接口。
7. [Liao et al. — SuperMimic (CoRL 2026)](https://arxiv.org/abs/2610.28480)：共享可微世界模型与 BPTT。
8. [Kumar et al. — RMA (RSS 2021)](https://arxiv.org/abs/2107.04034)：腿式机器人的在线动力学适应。

**工具入口（这里只提供入口，不讲安装命令）**：

- [Isaac Lab 官方文档](https://isaac-sim.github.io/IsaacLab/main/index.html)；[RSL-RL 官方文档](https://leggedrobotics.github.io/rsl_rl/)。
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground)；[Unitree RL Lab](https://github.com/unitreerobotics/unitree_rl_lab)。

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-d7bf071c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L3 Autonomous Vehicle

Autonomous Vehicle
Planning and Control
Wu Ning

Session 3  Vehicle Lateral control

Outline
1. Lateral vehicle dynamics
a. Kinematic bicycle model
b. Ackermann steering geometry
c. Limitation of bicycle model
2. Modern control review
a. Problem of classical control
b. Modern control: State space
c. Controllability, observability
d. State space system stability
3. Vehicle lateral control with geometric model
a. Pure Pursuit and its tuning
b. Stanley Method and its tuning

Lateral Vehicle Dynamics

The bicycle model is derived assuming both front and rear wheels can be steered.
Assumption:
• The vehicle’s motion is restricted to the X-Y plane i.e. There is no “up & down” movement taken into
consideration.
• Same left and right wheel steer motion; the left and right wheels are lumped together into a single wheel.
• Ignore wheel‘s slip angle. the velocity vectors at points A and B are in the direction of the orientation of the
front and rear wheels respectively.
• Ignore the load shift;
• Assume the vehicle is rigid body
Kinematic Model of Lateral Vehicle Motion

Input:
• Steer angle δδ
• Throttel/brake: acceleration aa = ̇vv
State:
• Vehicle position (xx, yy);
• Velocity; velocity rate (accel)
• Yaw; yaw rate ψ, ̇ψψ
Kinematic Model of Lateral Vehicle Motion
The bicycle model is derived assuming both front and rear wheels can be steered.

1. Apply the sine rule to triangle OCA and OCB;
2.
3.
Kinematics Bicycle of lateral vehicle motion
tan δf cos β − sin ββ = llff RR
sin ββ − tan δr cos β = llrr RR
Kinematic Model of Lateral Vehicle Motion

3.
4. ttaatt δδff − ttaatt δδrr cccccc ββ =
llff+llrr
RR
5. For low speed motion, the rate of change of
orientation of the vehicle must be equal to the
angular velocity of the vehicle.
̇ψψ ≈ rr = VV RR = VV � 1 RR = VV � ttaatt δδff − ttaatt δδrr cccccc ββ llff + llrr
= VVcccccc ββ llff + llrr ttaatt δδff − ttaatt δδrr
Kinematics Bicycle of lateral vehicle motion
tan δf cos β − sin ββ = llff RR
sin ββ − tan δr cos β = llrr RR
Kinematic Model of Lateral Vehicle Motion

The overall equations of motion:
• Global X axis coordinate: ̇XX = VVcccccc ψψ + ββ
• Global Y axis coordinate: ̇YY = VVccVVtt ψψ + ββ
• Yaw angle (Orientation): ̇ψψ = VVVVVVVV ββ llff+llrr ttaattδδff − ttaattδδrr
• Slip angle: ββ = ttaatt−1 llff ttttttδδrr +llrr ttttttδδff
llff+llrr
Kinematics Bicycle of lateral vehicle motion
Kinematic Model of Lateral Vehicle Motion

The overall equations of motion:
• Let the above equations equals each other:
• Slip angle:
Kinematics Bicycle of lateral vehicle motion
llrr × (tan δf cos β − sin ββ ) = llffllrr RR
llff × (sin ββ − tan δr cos β ) = llffllrr RR
Kinematic Model of Lateral Vehicle Motion

Assume the slip angle ββ is small, the yaw motion can be approximated as
̇ψψ = rr = VVVVVVVV ββ llff+llrr (tan δδff − tan(δδrr))
LL = llff + llrr
• Yaw Motion: ̇ψψ = VV RR ≈ VV δδ LL
• Average Steering: δδ ≈
LL
RR
• Outer turning: δδVV =
LL
RR+llww/2
• Inner turning: δδii =
LL
RR−llww/2
Ackerman turning geometry
Ackerman turning geometry

Assume left and right steering angles are same. But actually no.
• Outer turning: δδVV =
LL
RR+llww/2
• Inner turning: δδii =
LL
RR−llww/2
• The average steer: δδ = (δδii + δδVV)/2
• Difference: δδii − δδVV =
LLllww
RR2−llww2 /4
∵ llww2 is much smaller than RR2
∴ δδii −δδVV ≈ LL � lww RR2 = δδ2 lww LL
Differential steer from a trapezoidal tie-rod arrangement
The difference in the steering angles of the two front wheels is proportional to
the square of the average steering angle.
Limitation of "bicycle" model

Due to the assumption we made for deriving the kinematic bicycle model, it is more suitable for the
following situation (like parking in slow speed):
• Slow driving
• Moderate turn
Break down scenarios:
• High speed
• Very tight turn
Scenarios to use kinematic bicycle model

Modern Control Theory Background​

A SISO system with proper rational transfer function G(s) is BIBO stable if and only if all the poles of G(s) are in
the open left-half s-plane or, equivalently, all the poles of G(s) have negative real parts.
Proof: If G(s) is a proper transfer function, it can be expressed as
GG cc = γγ + � ββiiii
cc − λλii ii
This means that the impulse response gg(tt) is a sum of finite number of terms ttii−1eeλλiitt and possibly the δδ function
(corresponding to the inverse Laplace of a constant.) Since terms like ttii−1eeλλiitt is absolutely integrable
(i.e., ∫0
∞
gg tt ddtt ≤ kk < ∞) if and only if λλii has negative real part. Hence, we conclude that the system is BIBO
stable if and only all the poles of GG(cc) have negative real parts. If the transfer function has at least one pole
with zero or positive real part, then the system is not BIBO stable.
Stability (SISO) based on Transfer Function

Consider the system:
• Where the plant is unstable given by:
• Compensator(controller) is chosen to be:
The system is stable?
The problem with Classical Control

Convert the system back into ODE first:
YY(VV)
UU(VV) =
1
VV−1  ̇yy − yy = uu and
UU VV
VV(VV) =
s−1
VV+1  ̇uu + uu = ̇vv − vv
Then take Laplace transform without assuming zero initial condition
yy tt = eettyy 0 + 1 2 eett − ee−tt uu 0 + � 0 tt e−ttvv tt − ττ dττ
Because of the term eett, we can see that the system is stable only of the initial condition is 0, which what
transfer function assumes.
Conclusion:
• The internal behavior of a system is more complicated than is indicated by the external behavior.
• It was the state equation analysis in the examples that first clarified these and related questions.
The problem with Classical Control

The Laplace Transform are:
ccXX cc − xx 0 = AAXX cc + BBUU cc
YY cc = CCXX cc + DDUU cc
Let's consider the system whose transfer function:
YY cc
UU cc = GG cc
This system may be represented in state space by the following equations:
̇xx = AAxx + BBuu
yy = CCxx + DDuu
Notice that is equal to the characteristic polynomial of GG cc . In other words, the eigenvalues of AA are
identical to the poles of GG cc .
State space equation
⇒
GG cc = CC ccss − AA −1BB + DD
GG cc = QQ cc ccII − AA

Let's look at a classic mass-spring-damper system and apply Newton Second law, we get
mm ̈yy + bb ̇yy + kkyy = uu
where AA(tt) is called the state matrix, BB(tt) the input matrix, CC(tt) the output matrix, and DD(tt)
the direct transmission matrix
Rearranging the equation and let xx = yy ̇yy
We have:
̇xx = AAxx + BBuu
yy = CCxx + DDuu
Where
AA =
0 1
− kk mm − bb mm , BB =
0
1
mm
, CC = 1 0 , DD = 0
Linear State Space

Given that
̇xx = AAxx + BBuu
yy = CCxx + DDuu
If the system is asymptotically stable, all the eigenvalues of the matrix AA have negative real parts.
We know that the poles of GG(cc) are eigenvalues of AA.
Then asymptotic stability implies BIBO (Bounded-input-bounded-output) stable
Hence, it follows that all poles of GG(ss) have negative real parts. So the system is BIBO stable.
Note that the converse of this theorem is not true in general; i.e., BIBO stability does not always imply
asymptotic stability.
Stability based on State Space Equation
GG cc = CC ccss − AA −1BB + DD
GG cc = QQ cc ccII − AA

e.g. For the following system
̇xx1
̇xx2 = 1 0 0 −2 xx1 xx2 + 0 1 uu
yy = −1 1 xx1 xx2
1. Is the system asymptotically stable? Answer: No, since eigenvalues of AA are 1 and –2.
2. Is the system BIBO stable? Answer: yes, since the transfer function is
GG cc = CC ccII − AA −1BB + DD = −1 1
1
cc − 1 0
0 1 cc + 2
0
1 = 1 cc + 2
All its poles, i.e. the pole at –2 has negative real part
Once again, it proves the limitation of transfer function
Stability based on State Space Equation

In modern control theory, systems are analyzed in state-space, a time domain representation of the system.
What is the state of a system?
State at present: The information needed to predict the future assuming the current and all the future inputs are known.
Modern Control vs Classical Control
Classical Control Modern Control
single-input, single-output system. multiple-input, multiple-output system
linear linear or nonlinear
Time invariant Time invariant or time varying,
a complex frequency-domain approach essentially time-domain approach and
frequency domain approach

Controllability and Observability are unique features of state-space analysis. These ideas were first
introduced by E.G.Gilbert and R.F. Kalman in the early 1960s.
They give a clear explanation as to why cancellation of unstable poles are undesirable even if perfect
cancellation is possible. Basically, these 2 concepts tell us that:
• Can we drive x(t) wherever we want using u?
• Can we cause x(t) to follow a given path?
• Can the measurement of y(t) tell us what x(t0) was?
• Can we track x(t) by observing y(t)?
Controllability and Observability
https://link.springer.com/chapter/10.1007/978-94-011-5654-
7_9#:~:text=Controllability%20measures%20the%20ability%20of,the%20states%20of%20the%20system.

Definition : A Linear Time-invariant system (1) or the pair (A,B) is said to be controllable if there exists
an input, uu(tt), 0 ≤ tt ≤ tt1 that drives the system from any initial state xx(0) = xx0 to any other state
xx(tt1) = xx1 in a finite time tt1. Otherwise, (1) or (A,B) is said to be uncontrollable.
Theorem: The system is controllable if the controllability matrix has full row rank, where the
controllability matrix is defined as
UU = BB AABB ⋯ AAtt−1BB
e.g. Let's look at the following system. Assuming there is a force f acting
on both cars besides the spring, and the cars have initial position x1 and
x2.
It is well known from the law of physics that we can control the relative
position of the 2 cars by controlling the force f.
However, can we control x1 and x2 Independently?
Controllability

The equations of motion of the system can be
shown to be
̇xx1 = xx3
̇xx2 = xx4
̇xx3 = − kk mm1 xx1 − xx2 − ff mm1
̇xx4 = − kk mm2 xx2 − xx1 + ff mm2
where
BB =
0
0
−
1
mm1
1
mm2
Clearly it is not a full rank matrix.
Therefore, the system is uncontrollable.
Controllability
UU = BB AABB ⋯ AAtt−1BB
2
1 1 12
2
2 12 2
2
1 1 12
2
2 12 2
100
100
1 00
1 00
−+

−−

−+

−−

kk
m m mm
kk
m mm mU= kk
m m mm
kk
m mm m

Definition : A linear time-invariant system is observable if every unknown initial state xx(0) can be
determined from the knowledge of uu(tt) and the observation of yy(tt) over a finite time interval. Otherwise,
the LTI system is said to be unobservable.
Theorem: The system is observable if the observability matrix has full column rank, where the
observability matrix is defined as
OO =
CC
CCAA
⋮
CCAAtt−1
Observability
https://link.springer.com/chapter/10.1007/978-94-011-5654-
7_9#:~:text=Controllability%20measures%20the%20ability%20of,the%20states%20of%20the%20system.

Consider this simple system
�
̇xx1 = xx2
̇xx2 = 0
yy = xx2
The above shows that yy(tt) will always be a constant. Hence, observing yy(tt) does not tell us what xx1 is doing.
Represent the system in state space equation, we have:
The observability matrix is:
which is not a full column rank, and therefore the system is unobservable.
Observability

Controllability and Observability are unique features of state-space analysis. These ideas were first
introduced by E.G.Gilbert and R.F. Kalman in the early 1960s.
They give a clear explanation as to why cancellation of unstable poles are undesirable even if perfect
cancellation is possible. Basically, these 2 concepts tell us that:
• Can we drive x(t) wherever we want using u?
• Can we cause x(t) to follow a given path?
• Can the measurement of y(t) tell us what x(t0) was?
• Can we track x(t) by observing y(t)?
Controllability and Observability

Lateral control based on
Vehicle Geometric Model

Pure Pursuit

A common simplification of an Ackerman steered vehicle used for geometric path tracking is the bicycle
model.
tan δδ = LL RR
This model approximates the motion of a car reasonably well at low speeds and moderate steering
angles.
Geometric Bicycle Model
where
• δδ is the steering angle of the front wheel,
• LL is the distance between the front axle and rear
axle (wheelbase),
• RR is the radius of the circle that the rear axle will
travel along at the given steering angle.
Pure Pursuit

The pure pursuit method:
• The curvature of a circular arc that connects the rear axle location
to a goal point on the path ahead of the vehicle.
• The goal point is determined from a look-ahead distance ldd from
the current rear axle position to the desired path.
Pure Pursuit geometry
Pure Pursuit

The vehicle’s steering angle δδ can be determined using only the goal point location and the angle αα
between the vehicle’s heading vector and the look-ahead vector.
Pure Pursuit geometry
Pure pursuit is a proportional controller of the steering angle operating on a cross track error.
some look-ahead distance in front of the vehicle and having a gain of
2LL
ldd 2 .
Pure Pursuit
ldd
ccVVtt 2αα = RR ccVVtt ππ 2 − αα ⇒ ldd 2ccVVtt αα cccccc αα = RR cccccc αα ⇒ ldd ccVVtt αα = 2RR
1
RR = 2ccVVtt αα ldd
tan δδ = LL RR ⇒ δδ = ttaatt−1 LL RR ⇒ δδ tt = ttaatt−1 2LLccVVtt αα tt ldd
ccVVtt αα =
eeldd
ldd
⇒ δδ tt = ttaatt−1 2LL ldd 2 eeldd (tt)

Basic procedures:
• Determine the current location of the vehicle;
• Find the path point closest to the vehicle;
• Find the goal point GG;
• Transform the goal point to the vehicle coordinate;
• Calculate the curvature and request the vehicle to set the steering
to that curvature δδ tt = ttaatt−1 2LL ldd 2 eeldd (tt) ;
• Update the vehicle’s position.
Pure Pursuit geometry
Pure Pursuit

Most common way:
• Scaling the look-ahead distance (lldd) with speed;
• With set up a range: [min, max];
Characteristic:
1. A short look-ahead distance provides more accurate tracking while a longer distance provides
smoother tracking.
2. kk value that is too small will cause instability and a kk value that is too large will cause poor
tracking.
3. High level of robustness: e.g. good handling on the discontinuity in the path.
δδ tt = tan−1 2LL sin αα tt lldd
= tan−1 2LL sin αα tt iivvxx tt
Pure Pursuit Tuning

• Care should be taken to prevent over tuning Pure Pursuit to a specific course since changing
the look-ahead distance simply changes the radius of curvature that the vehicle will travel and
therefore can compensate for the increased (compared to the kinematic bicycle
model prediction) radius that results from the understeer gradient of the vehicle. If tuned to
insure stability, performance can be greatly reduced by cutting corners on the path due to a
longer look-ahead distance.
• Steady state error in curves also becomes a problem as speed increases.
Challenges of Pure Pursuit
Pure Pursuit geometry
• How to pick the best look-ahead distance. Varying the look-ahead distance
with speed is a common approach, but it makes sense that the look-ahead
distance could be a function of path curvature and maybe even cross track
error in addition to longitudinal velocity.

Stanley Controller

The Stanley method is the path tracking approach used by Stanford University’s autonomous vehicle
entry in the DARPA Grand Challenge, Stanley.
Stanley Method
• Uses the center of the front axle as a
reference point
• Look at both the error in heading and the
error in position relative to the closet point on
the path
• Define an intuitive steering law to
• Correct heading error
• Correct position error
• Obey max steering angle bounds

(ccxx, ccyy)
Essentially, it is combined three requirements:
• Steer to align heading with desired heading (proportional to heading error): θθee
δδ tt = θθee tt
• Steer to eliminate cross track error: ee
• Essentially proportional to error
• Inversely proportional to speed
• Limit effect for large error with the inverse tan
• Gain k determined experimentally
δδ tt = δδee(tt)= ttaatt−1 iiee tt vvff tt
• Max and min steering angles:
δδ tt ∈ [δδmmiitt, δδmmttxx]
Stanley method geometry
Stanley Method

(ccxx, ccyy)
• Stanley control law
• If there is no heading error, large cross track error
case. Steering angle will be capped by both δδmmttxx
and ttaatt−1(tt) ∈ (− ππ 2 , ππ 2)
Stanley Method
δδ tt = θθee tt + ttaatt−1 iiee tt vvff tt , δδ tt ∈ [δδmmiitt, δδmmttxx]

• For large heading error, steer in opposite direction
• The larger the heading error, the larger the steering correction
• Fixed at limit beyond maximum steering angle, assuming no cross
track error
• For large positive cross track error
• ttaatt−1 iiee tt vvff tt ≈ ππ 2 → δδ tt ≈ θθee tt + ππ 2
• As heading changes due to the steering angle, the heading
correction counteracts the cross track correction, and drives the
steering angle back to zero
• The vehicle approaches the path, cross track error drops, and
steering command stars to correct heading alignment.
Stanley Method
θθee
θθee
θθee

The error dynamics when not at max steering angle are:
̇ee tt = −vvff tt sin δδee = −vvff tt sin(tan−1 kkee tt vvff tt )
=
−iiee(tt)
(1+ kkkk tt vvff
2
)
For the small cross track error, leads to exponential decay
characteristics
̇ee tt ≈ −kkee(tt)
Stanley controller analysis
Phase portrait of the system

1. Low speed operation
• Inverse speed can cause numerical instability
• Add positive softening constant to controller
δδ tt = θθee tt + ttaatt−1 kkee tt kkVV + vvf tt
2. Extra damping on heading
• Becomes an issue at higher speed in real vehicle
3. Steer into constant radius curves
• Improves tracking on curves by adding a feedforward term on heading
Stanley Method Adjustment

• the Stanley method is more intuitive to tune when compared to Pure Pursuit, but it
suffers from similar pitfalls when tuning.
• The Stanley tracker can be over-tuned to a specific course in a similar manner
because the only way it can overcome dynamic effects is with a high gain that may
lead to instability on other paths.
• In contrast to Pure Pursuit, a well-tuned Stanley tracker will not ”cut corners” but
rather overshoot turns. This effect can be attributed to not having a look-ahead.
• Similar to the Pure Pursuit method, steady state errors in curves at moderate
speeds become significant.
Stanley Method Summary

感谢聆听
Thanks for Listening

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-7840ab6d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L2 Vehicle Longitudinal Control

Autonomous Vehicle
Planning and Control
Wu Ning

Vehicle Longitudinal Control
Session 2

Outline
• Longitudinal vehicle dynamics
• Aerodynamic drag force
• Vehicle longitudinal tire force
• Rolling resistance
• Classical feedback control
• Transfer Function
• Open loop VS closed loop
• PID controller and it’s tuning
• Cruise control
• Adaptive cruise control

Longitudinal vehicle dynamics

Longitudinal force
A force balance along the vehicle longitudinal axis yields:
mm ̈xx = FFxxxx+FFxxrr − FFaaaarraa − RRxxxx − RRxxrr − mmmm sin(θθ)
where
FFxxxx is the longitudinal tire force at the front tires,
FFxxrr is the longitudinal tire force at the rear tires,
FFaaaarraa is the equivalent longitudinal aerodynamic drag force,
RRxxxx is the force due to rolling resistance at the front tires,
RRxxrr is the force due to rolling resistance at the rear tires,
mm is the mass of the vehicle,
mm is the acceleration due to gravity,
θθ is the angle of inclination of the road on which the vehicle is traveling.

Aerodynamic drag force
Aerodynamic drag is the force needed to overcome these miniature forces when an object moves through
air at a certain velocity.
where
• ρρ is the mass density of air,
• CCdd is the aerodynamic drag coefficient,
• AAFF is the frontal area of the vehicle, which is the projected
area of the vehicle in the direction of travel,
• VVxx is the longitudinal vehicle velocity,
• VVwwwwwwdd is the wind velocity (positive for a headwind and
negative for a tailwind).
Drag coefficient of airfoil type vehicle (left), and change in drag
coefficient through years proportional to the body of the vehicle (right)
FFaaaarraa = 1 2 ρρCCddAAFF(VVxx+ VVwwwwwwdd)2

Longitudinal tire force
The longitudinal tire forces FFxxxx and FFxxrr are friction forces from the ground that act on
the tires, which is generated by each tire depends on
1. the slip ratio.
2. the normal load on the tire (vertical force FFzzxx, FFzzrr )
• comes from a portion of the weight of the vehicle
• is influenced by the location of the c.g., vehicle longitudinal
acceleration, aerodynamic drag forces and grade of the road
3. the friction coefficient of the tire-road interface.

Longitudinal slip ratio
AccelerationDeceleration

Longitudinal slip ratio
σσxx =
rraaxxxxωωww − VVxx
VVxx
during braking
rraaxxxxωωww − VVxx
rraaxxxxωωww
during acceleration
​Slip ratio σσxx is defined as
Wheels are skidding, this happens
during deceleration of vehicle, during
normally braking.
Wheels are spinning, this happens
in acceleration, especially in low
friction driving (icy road)
Wheels are locked, this happens during
heavy or panic braking where the
vehicle loses its desired traction.
rraaxxxxωωww < VVxx
rraaxxxxωωww > VVxx
rraaxxxxωωww = 0

Longitudinal tire force
​The tire force in this small-slip region can then be modeled as:
FFxxxx = CCσσxxσσxxxx
FFxxrr = CCσσrrσσxxrr
σσxx =
rraaxxxxωωww − VVxx
VVxx
during braking
rraaxxxxωωww − VVxx
rraaxxxxωωww
during acceleration
where CCσσxx and CCσσrr are called the longitudinal tire stiffness
parameters of the front and rear tires respectively
Longitudinal tire force as a function of slip ratio

Rolling resistance
Typically, the rolling resistance is modeled as being roughly proportional to the normal force on each set of
tires i.e.
where ff is the rolling resistance coefficient.  A value of 0.015 is typical for passenger cars with radial tires
(Wong, 2001). And FFzzxx, FFzzrr are the normal load (vertical force) on the tire.
RRxxxx + RRxxrr = ff(FFzzxx + FFzzrr)

Rolling resistance
Typically, the rolling resistance is modeled as being roughly proportional to the normal force on each set of
tires i.e. RRxxxx + RRxxrr = ff(FFzzxx + FFzzrr)
FFzzxx = −FFaaaarraahaaaarraa − mm ̈xxh − mmmmh sin θθ + mmmmlrr cos(θθ) lxx + lrr
FFzzrr = FFaaaarraahaaaarraa + mm ̈xxh + mmmmh sin θθ + mmmmlxx cos(θθ) lxx + lrr
FFzzxx lxx + lrr + FFaaaarraahaaaarraa + mmmmh sin θθ − mmmmlrr cos θθ + mm ̈xxh = 0
• h is the hight of c. g
• haarraaaa is the hight of FFaaaarraa
FFzzrr lxx + lrr − FFaaaarraahaaaarraa − mmmmh sin θθ − mmmmlf cos θθ − mm ̈xxh = 0

Summary of Vehicle Longitudinal control
● Longitudinal tire force:
● Rolling resistance:
● Primary vehicle dynamic:
● Aerodynamic drag force:
mm ̈xx = FFxxxx+FFxxrr − FFaaaarraa − RRxxxx − RRxxrr − mmmm sin(θθ)
FFxxxx = CCσσxxσσxxxx FFxxrr = CCσσrrσσxxrr
RRxxxx + RRxxrr = ff(FFzzxx+ FFzzrr)
FFaaaarraa = 1 2 ρρCCddAAFF(VVxx + VVwwwwwwdd)2
FFzzxx = −FFaaaarraahaaaarraa − mm ̈xxh − mmmmh sin θθ + mmmmlrr cos(θθ) lxx + lrr
FFzzrr = FFaaaarraahaaaarraa + mm ̈xxh + mmmmh sin θθ + mmmmlxx cos(θθ) lxx + lrr
σσxx =
rraaxxxxωωww − VVxx
VVxx
during braking
rraaxxxxωωww − VVxx
rraaxxxxωωww
during acceleration

Vehicle Longitudinal control
"Longitudinal controller" is typically used in referring to any control system that controls the longitudinal
motion of the vehicle.
Control state: longitudinal velocity, acceleration or its longitudinal distance
Control input: (the actuators used to implement longitudinal control): throttle and brakes
Actual implementation:
• Adaptive cruise control
• Collision avoidance
• Automated highway systems

Background
Classical feedback control

What is a controller?
• A controller is a device that generates an output signal based on the input signal it receives.
• The input signal is often an error signal, which is the diff between the measured variable and the desired
value (set point).
Temperature
Transmitter
Heat Exchanger
Cold Oil
In
Cold Water
Out
Hot Oil
In
T TT CControl
Volve
Hot Water
In Temperature
Controller
Setpoint Control
Action
Measured
Variable
Summing
Junction
Error
Output to
Control
Valve
Setpoint
Controller

Classical Control
• A Physical system can be modeled in the "time domain", where the response of a given system is a function of
the various inputs, the previous system values, and time. As time progresses, the state of the system and its
response change. However, time-domain models for systems are frequently modeled using high-order
differential equations which can become impossibly difficult for humans to solve and some of which can even
become impossible for modern computer systems to solve efficiently.
Laplace Transform
• To counteract this problem, classical control theory uses the Laplace transform to change an
Ordinary Differential Equation (ODE) in the time domain into a regular algebraic polynomial in the frequency
domain. Once a given system has been converted into the frequency domain it can be manipulated with greater
ease.
What is Classical Control and why?

• Definition of Laplace Transform:
FF ss = ∫0
∞
ff tt ee−ssssddtt, ss = σσ + jjωω
• Time-domain differentiation: if there is LL ff tt = FF (ss)
LL fff tt = ssFF ss − ff(0)
LL fff tt = ss2FF ss − ssff 0 − fff(0)
∴ LL ffww tt = sswwFF ss − �
kk−1
ww
sskk−1ffww−kk(0)
• Time-domain Integration: if there is LL ff tt = FF (ss)
LL{�
0
ss
ff ττ ddττ} = 1 ss FF (ss)
What is Laplace Transform?

Common Laplace Transform
Function Time domain S domain
Unit impulse δδ(tt) 1
Delay impulse δδ(tt − ττ) ee−τss
Unit step uu(tt) 1
ss
Delay step uu(tt − ττ) 1
ss ee−ττss
Unit ramp tt 1
ss2
Exponential ee−aass 1
ss + aa
Time multiplied Exponential ttwwee−aass nn!
ss + aa ww

What is Transfer function?
The transfer function of a linear, time-invariant, differential equation system is defined as the ratio of the
Laplace transform of the output (response function) to the Laplace transform of the input (driving function)
under the assumption that  all initial conditions are zero.
Consider the linear time-invariant system defined by the following differential equation:
aa0
ddnnyy
ddss + aa1
ddnn−1yy
ddss +··· +aaww−1
ddyy
ddss + aawwyy = bb0
ddmmxx
ddss + bb1
ddmm−1xx
ddss +··· +bbmm−1
ddxx
ddss + bbmmxx (nn ≥ mm)
where yy is the output of the system and xx is the input. The transfer function of this system is the ratio of
the Laplace transformed output to the Laplace transformed input when all initial conditions are zero
YY(ss)
XX(ss) = bb0ssmm + bb1ssmm−1 +··· +bbmm−1ss + bbmm aa0ssww + aa1ssww−1 +··· +aaww−1ss + aaww
GG(ss) = L oouuttoouutt L iinnoouutt |zzaarraa wwwwwwsswwaaii ccaawwddwwsswwaawwss

Open loop system
The equation for the load elements is
JJ ̈cc + BB ̇cc = TT
where TT is the torque, c is the rotation angle.
By taking Laplace transforms of both sides of this last equation,
assuming the zero initial conditions, we obtain
JJssJCC(ss) + BBssCC(ss) = TT(ss)
Therefore, the open loop transfer function between CC(ss) and TT(ss)
is:
CC(ss)
TT(ss)=
1
ss(JJs+BB)

Closed loop system
Open loop transfer function
GGaaoo ss =
CC(ss)
TT(ss)=
1
ss(JJs+BB)
Closed loop transfer function between CC(ss) and reference RR(ss) is:
GGccii(ss) = CC ss RR ss
CC ss = RR ss − CC ss KK 1 ss JJss + BB
CC ss
RR ss =
KK
ss JJss + BB
1 + KK ss JJss + BB = K JJss2 + BBss + K
Rewrite it into the following form:
CC ss
RR ss = ωωww2 ss2 + 2ζζωωwwss + ωωww 2
where ζζ =
BB
2 JJJJ is called damping ratio, ωωww =
JJ
JJ is natural frequency

• Underdamped case (0 < ζζ < 1)
Faster reaches steady state, however will
oscillate
• Overdamped case (ζζ > 1)
Takes a long time to reach steady state, no
overshoot
• Critically damped case (ζζ = 1)
Reaches steady state with fairly short time
without oscillation
Step Response of a Second Order System
GG ss = ωωww2
ss2 + 2ζζωωwwss + ωωww2

It consists of two graphs:
Logarithm of the magnitude of a sinusoidal transfer
function:
20 log10 |GG(jjω)|
Phase angle:
⦞GG jjω = φφ = tan−1 iimmaammiinnaarrtt ooaarrtt ooff GG(jjω)| rreeaarr ooaarrtt ooff GG(jjω)|
Bode plot: Graphical forms representation of system frequency response
characteristics
GG ss = ωωww2
ss2 + 2ζζωωwwss + ωωww 2

PID Controller

Why PID Control?
Below set point-> on

Why PID Control?
Above set point-> off

Why PID Control?
On/Off controller
Bang Bang controller

Why PID Control?

Why PID Control?

Why PID Control?

PID Control

PID Control
• "Textbook" version of PID algorithm in transfer function representation:
• It is also known as non-interacting (parallel) form PID controller.
• A slightly different version (series or interacting form) commonly found in commercial controllers is given
by
GG ss = U ss EE(ss) = KKPP + KKII ss + ssKKDD
GG′ s = KKPP ′ + KKII ′ ss 1 + ssKKDD ′
uu tt = KKPPee tt + KKII �
0
ss
ee ττ ddττ + KKDD
ddee tt
ddtt
PP
II
DD
Σee uu
II
PP Σ uuΣ
DD
ee
(a) Non-interacting form
(b) Interacting form

• For the pure proportional control, the control law:
• There will be always a steady state error in proportional control. The error will decrease with increasing gain,
but the tendency towards oscillation will also increase. Let's design a PP controller for the following system:
• The closed loop transfer function will be:
• Steady state:
Proportional Action
uu = KKPP rr − cc + uubbwwaass KKPP ssyysstteemm+ - + + rr c
uubbwwaass
GG ss = 1 ss2 + ss + 1 HH ss = KKPP
GGcc ss = GG ss HH ss 1 + GG ss HH ss = KKPP ss2 + ss + 1 + KKPP
GGcc 0 = KKPP 1 + KKPP
• Damping ratio:
ζζ = 1 2 1 + KKoo

• The proportional part creates immediate output change to reposition the final control element within
relatively short period of time in response to the error and the integral part continuously reposition final
control element until the error is reduced to 0.
• The main disadvantage of the integral mode is that the controller output does not immediately direct
the final control element to a new position in response to an error signal.
• The controller output changes at a defined rate of change, and the time is needed for the final control
element to be repositioned.
Integral Action: PI controller

• Steady state: GGcc 0 = 1
• Given KKPP is fixed, we can see that the higher the KKII,
the faster the output converges to the set point.
(can be seen from red and orange line in the right plot )
• However, it creates more oscillations into the system.
Let's design a PI controller for the following system
Effect of KKII
GG ss = 1 ss2 + ss + 1 HH ss = KKPP + KKII ss
GGcc ss = GG ss HH ss 1 + GG ss HH ss = KKPPss + KKII ss3 + ss2 + (1 + KKPP)ss + KKII

• The higher the error signal rate of change, the sooner the final control element is positioned to the
desired value.
• The added derivative action reduces initial overshoot of the measured variable, and therefore aids in
stabilizing the process sooner.
• This control mode is called proportional plus rate (PD) control because the derivative section responds
to the rate of change of the error signal.
Derivative Action: PD controller

• Steady state: GGcc 0 =
JJPP
1+JJPP
• Given KKPP is fixed, we can see that the higher the KKDD, the
less the oscillations .
• However, it will result in slower convergence to the set point.
Let's design a PD controller for the following system
Effect of KKDD
GG ss = 1 ss2 + ss + 1 HH ss = KKPP + KKDDss
GGcc ss = GG ss HH ss 1 + GG ss HH ss = KKDDss + KKPP ss2 + (1 + KKDD)ss + (1 + KKPP)

Modifications of the PID algorithm
Derivative approximation
ddaa(ss)
ddss requires differentiation of a the error signal which in many cases can be very noisy. Such noise will result in
large control signal especially when noise is in high frequency. Therefore, it is essential to limit the gain in high
frequency region. This can be done by implementing the derivative term as:
DD = ssKDD
1
KKDD
NN ss + 1
Consider a PD controller in in the following format, where KKww = 0:
GG ss = KKPP + KKII ss + ssKKDD
uu tt = KKPPee tt + KKII �
0
ss
ee ττ ddττ + KKDD
ddee tt
ddtt
This can be seen as a the ideal derivative ssKKdd filtered by a first-
order system with the time constant KKDD/NN. The approximation
acts as a derivative for low-frequency signal components.

Modifications of the PID algorithm
• All actuators have limitations: a motor has limited speed, a valve cannot be more than fully opened or
fully closed, etc. For a control system with wide range of operating conditions, it may happen that control
variable reaches the actuator limits.
• When this happens the feedback path will be broken, because the actuator will remain saturated even if
the process output changes.
• If the controller with integrating action is used, the error will continue to be integrated. This means that
the integral term may become very large or is “winds up”: integrator windup.
• It is then required that error has opposite sign for a long period before things return to normal. The
consequence is that any controller with integral action may give large transients when the actuator
saturates.
Integrator Windup

Modifications of the PID algorithm
• Setpoint Limitation
Introduce limiters on the setpoint variables so that the controller output will never reach the actuator bounds. Does not work
for windup causes by disturbances, another problem is limitations on controller performance.
• Clamping
Limit the upper and lower bound of integration
• Back-calculation
Windup is avoided by inhibiting the integration whenever the output saturates. This method is equivalent to
back‐calculation. It is also easy to limit the rate of change of the control signal
Integrator Windup: how to avoid?
Kd
Kp
s
Kp
1
ss
ΣΣΣΣ
Actuator
Model Actuator
ΣΣ
Ku
ΣΣ
-
+
y
r
-+
+
+
+
-
+

Common methods of PID tuning
Example: Ziegle-Nichols(Z-N) Oscillation Method​
Zero KKII and KKDD, set KKPP low.
Set command to zero.
Raise KKPP to KKMMMMMM , the minimum value that causes sustained oscillation.
Note ff0, the frequency of oscillation.
Set control law.
KKPP = 0.5KKMMMMMM
KKII = 0
KKDD = 0
KKPP = 0.45KKMMMMMM
KKII = 2ff0
KKDD = 0
KKPP = 0.6KKMMMMMM
KKII = 2ff0
KKDD = 0.125/ff0
Done
P control PI control PID control

Other PID Tuning Techniques
Pros Cons
heuristic tuning
• It’s a quick and easy way to obtain a
reasonable result.
• It has an intuitive approach, i.e. no (explicit)
assumptions are made about the process.
• Little process knowledge is required.
• It’s time-consuming. It takes a long time to achieve good
performance.
• It doesn’t guarantee reaching a robust and stable solution. This
can represent a risk for the entire plant.
Ziegler-Nichols
tuning method
• It’s simple, intuitive and you get a reasonable
performance for simple loops.
• Little process knowledge is required.
• Results in an oscillatory closed loop response (max overshoot
at 25%).
• Only suitable for small dead time processes (dead time is
smaller than the process time constant)
• High proportional gains (due to the 25% overshoot design
specification), low integral action with too low damping of the
closed loop system and too low robustness against changes in
the process dynamics, including non-linearities.
• It can’t define control objectives or closed loop performance
requirements.
Cohen-Coon
tuning method
• Same advantages as Ziegler-Nichols.
• Additionally, works well specifically for
systems with a larger time delay.
• Same disadvantages as Ziegler-Nichols

Other PID Tuning Techniques
Pros Cons
Kappa-
Tau tuning
method
• Less oscillatory response.
• Originally designed for load disturbance response. It can also deal
with setpoint tracking by using setpoint weighting.
• Results in optimal disturbance rejection with no overshoot.
• The tuning parameter for the design is the sensitivity of the
controller towards process disturbances. Allows choosing
between faster or slower response.
• It can’t define control objectives or closed
loop performance requirements.
Lambda tuning
method
• Enables choosing a desired closed-loop time constant, i.e. how
fast the controller responds.
• Works well specifically for systems with a large time delay (dead
time is close to the process time constant).
• Results in high robustness against changes in the process
dynamics, including non-linearities.
• Results in a response with no overshoot.
• Results in a slow rejection of disturbances, especially
for slow systems.
• It can’t define control objectives and is limited in
closed loop performance requirements.
• Only suited for PI controller tuning. The parameter
derivative cannot be taken into consideration.
Model-based
tuning
• Allows a structured tuning method that considers both
your process behavior and your control needs.
• Enables a balance between the engineering
objectives’ performance and robustness.
• It’s a flexible method. It will search for the optimal solution close
to your requirements. You can compare and test scenarios.
• You need to follow a strict workflow. The method
requires making explicit how you want the process
to behave in closed loop.
• Requires you to identify a sufficiently accurate
model, otherwise you will never get the right loop
tuning.

Cruise Control

In a standard cruise control system, the speed of the vehicle is controlled to a desired value using the
throttle control input.
Input:
• Speed set point (target speed)
Output:
• Desired acceleration=> Throttle/brake
46
Upper Controller
Lower Controller
speed set point
desired acceleration
throttle/brake
Cruise Control

Upper level PI controller
When designing upper level, we will consider the imperfection of the lower level controller due to finite
bandwidth. Therefore, we will assume a 1st order system to model the response in lower level controller:
̈XX = 1 ττss + 1 ̈XXddaass
The plant model for the upper controller is the transfer function between desired acceleration and actual
vehicle speed
Since ̈xx =
1
ττss+1 ̈xxddaass, or  sVV ss =
1
ττss+1 AAddaass(ss)
P s = VVxx(ss) AAddaass ss = 1 ss(ττss + 1)

Upper level PI controller
A typical algorithm used for the upper controller is PI control using error in speed as the
feedback signal:
The PI controller is  CC ss = kkoo +
kkii
ss , P s =
1
ss(ττss+1)
the closed-loop transfer function is
VVxx
VVddaass
= PPCC 1 + PPCC = kkooss + kkww ττss3 + ss2 + kkooss + kkww
uu(tt) = −kkoo ̇xx− ̇xxddaass − kkII(xx − xxddaass)
uu(tt) = − kkoo VVxx − VVrraaxx − kkII �
0
ss
VVxx − VVrraaxx ddtt

Lower level controller
In the lower controller, the throttle input is calculated so as to track the desired acceleration determined
by the upper controller.
The key is finding the relationship between acceleration and throttle/brake.
Approaches:
1. Vehicle model
2. Look up table

Lower level controller
Vehicle model:
• Assume the vehicle speed directly to the engine speed ̇xx = rraaxxxxωωww ; ̈xx = rraaxxxxRR ̇ωωaa
where ωωe is the angular speed of the engine output and R is the gear ratio.
• The vehicle longitudinal dynamic model: mm ̈xx = FFxx − RRxx − FFaaaarraa;
FFxx = mmrraaxxxxRR ̇ωωaa + RRxx + FFaaaarraa
• From wheel rotational dynamics, transmission dynamics, and engine rotational dynamics, and
assumption of FFaaaarraa aass FFaaaarraa = ccaa rraaxxxxRRωωaa
2
(since FFaaaarraa is  quadratic function of vehicle velocity and
can also be expressed in terms of a quadratic in ωωaa ), we can get the relationship of torque and ̈xxwwddaass.

Lower level controller
Vehicle model:
• The net torque:
• The dynamics relating engine acceleration ̇ωωe to the pseudo-inputs “net combustion torque”  TTwwaass can
be modelled by the single first-order ode ( ordinary differential equation)
where JJaa = IIaa + mmrraaxxxx 2 + IIωω RR2 is the effective inertia reflected on the engine side, RR is the gear ratio
and rraaxxxx the tire radius.
TTwwaass = JJaa RRreff ̈xxwwddaass + ccaaRR3rraaxxxx 3ωωaa2 + RR(rraaxxxxRRxx)

Adaptive Cruise Control

What is ACC?
Adaptive cruise control (ACC) is an available cruise control advanced driver-assistance
system for road vehicles that automatically adjusts the vehicle speed to maintain a safe distance from
vehicles ahead by using certain sensors, such as Radar.
Input:
• Driver-set velocity (VVssaass: similar as cruise control's target speed)
• Velocity of the ego car VVaaeeaa
• Relative distance to the lead car (preceding vehicle in the same lane)
• Relative velocity of the lead car
• Time gap
Output: Acceleration of ego car =>Throttle/Brake (same as Cruise control)
Ego car Lead car
VVaaeeaa VViiaaaadd
Relative distance

ACC
ACC system have two modes of steady state operation:
• Speed control: The ego car travels at a driver-set speed.
• Spacing control (i.e. Vehicle following): The ego car maintains a safe distance from the lead car.
Basic Principle: Switch between
• Too close: Spacing control, The control goal is to maintain the safe distance
• Further away: Speed control, The control goal is to track the driver-set velocity

Why time gap not constant distance?
Steady state spacing control is called vehicle following. In the vehicle following mode, the longitudinal
controller must ensure that the following two properties are satisfied:
1. Individual vehicle stability, in which spacing error converges to zero if the preceding vehicle travels at
constant velocity
2. String stability, in which spacing error does not amplify as it propagates towards the tail of a string of
vehicles.
The constant time-gap spacing policy in which the desired spacing is proportional to speed should be
used. With the constant time-gap spacing policy, both string stability and individual vehicle stability can
be ensured in an autonomous manner.

ACC
• The safe distance between the lead car and the ego car is a function of the ego car velocity,
• The ACC can be summaried as:
• DDddaaxxaaddiiss is the standstill default spacing
• TTeeaaoo is the time gap between the vehicles
DDrraaii<DDssaaxxaa, ̈xxddaass tt = −kkoo(DDrraaii − DDssaass)−kkww �
0
ss
(DDrraaii − DDssaass) dt
DDrraaii ≥ DDssaaxxaa, ̈xxddaass tt = −kkoo(VVaaeeaa − VVssaass)−kkww �
0
ss
(VVaaeeaa − VVssaass) dt

Summary
In this session, we have learned:
• Vehicle dynamics in longitudinal direction
• Classical control theory and its application
• Modeling of a mechanical system
• PID controller and its usage in real application
• Cruise Control
• Upper level control and lower level control
• Adaptive Cruise Control: time gap

感谢聆听
Thanks for Listening

## 推荐学习资源

- [Modern Robotics：控制章节](https://modernrobotics.northwestern.edu/)
- [人类友好机器人的阻抗控制综述](https://ieeexplore.ieee.org/document/8208388)

## 关联技能点

→ `ro-control`、`rt-loop`、`mpc`、`contact-mech`、`zmp`、`humanoid-wholebody`

