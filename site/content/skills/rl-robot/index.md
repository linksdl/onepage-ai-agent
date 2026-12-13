+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器人强化学习"
skill_id = "rl-robot"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:04"
version = 3
description = "机器人强化学习：Sim2Real 迁移、奖励设计、异步训练架构与真机安全，含方法、对比表与面试追问链。"
math = true
+++

# 机器人强化学习

> **等级**：进阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`rl-robot`

## 技能概述

把强化学习用到真机器人上，比游戏/仿真难得多——试错成本高、不能摔坏机器、仿真与真实有差距（reality gap）。核心工程是：**在仿真里大规模训练（见 `isaac`）→ 奖励设计与域随机化 → 安全迁移真机 → 异步训练/真机微调**。它和模仿学习（`il`）互补：RL 能超越示范、探索新行为，IL 样本效率高、启动快。

主线：**为什么难 → 仿真训练 → 奖励设计 → Sim2Real → 真机安全与异步架构**。

```mermaid
flowchart TD
    A[仿真环境<br/>Isaac/Gazebo] --> B[RL 训练<br/>PPO/SAC 见 rl-ppo]
    B --> C[奖励设计<br/>任务目标+约束]
    B --> D[域随机化<br/>物理/视觉/噪声]
    D --> E[Sim2Real 迁移]
    E --> F[真机微调<br/>少量真实数据]
    F --> G[真机部署<br/>安全层 policy-iface]
    G -->|数据回传| A
    H[异步架构<br/>采样/训练分离] --> B
```

## 为什么难

- **样本效率**：真机每次试错耗时且磨损，不可能像仿真跑百万步；
- **安全**：探索期可能摔机/伤人，必须有安全约束；
- **Reality gap**：仿真动力学/摩擦/延迟/视觉与真实不符，策略迁移失败；
- **奖励设计**：复杂行为难写奖励，易 reward hacking（钻奖励漏洞）。

## 仿真训练与奖励设计

在 GPU 仿真（见 `isaac`）大规模并行训练是主流。奖励设计要点：
- **稀疏 → 稠密**：加 shaping 项（接近目标给奖励）加速学习，但要保证不改变最优策略（potential-based shaping）；
- **多目标权衡**：任务完成 + 能耗/平滑/安全惩罚项加权；
- **课程学习**：从易到难（先站立再行走）；
- **可验证奖励**：可测量的目标（速度/位姿）优先，避免主观。

## Sim2Real 迁移

缩小 reality gap 的手段：
- **域随机化**：训练时随机化质量、摩擦、阻尼、光照、纹理、传感器噪声、通信延迟，让策略鲁棒（见 `isaac`）；
- **系统辨识**：标定仿真参数贴近真机；
- **真机微调**：少量真实数据继续训练（见 `il`/`lerobot`）；
- **经典控制兜底**：RL 输出高层目标，底层用 PID/MPC 保证稳定（见 `dyn-lib`/`ad-control`）。

## 异步训练架构

真机 RL 常用异步架构解耦：
- **采样 worker**（真机/仿真）收集数据 → 回放缓冲；
- **训练 worker** 从缓冲取数据更新网络；
- **参数同步** 定期把新策略推给采样端；
- 这样真机持续运行不必等训练，训练可批量高效。还要处理策略滞后（见 `a2c`/`impala` 的 V-trace 思路）与数据回传带宽。

## 真机安全

部署必须有**独立安全层**（不依赖学习策略）：关节/速度/力矩限幅、工作空间约束、碰撞检测、急停、异常回退（见 `policy-iface`/`anomaly-det`）。RL 策略只在安全边界内发挥作用。

| 手段 | 解决 |
| --- | --- |
| 域随机化 | reality gap |
| 奖励塑形 | 稀疏奖励 |
| 异步架构 | 采样/训练效率 |
| 安全层 | 真机风险 |

## 面试追问链

- **Q：真机 RL 最大挑战？** → 样本效率、安全、Sim2Real 差距。
- **Q：为什么先在仿真训练？** → 真机试错成本高/危险，仿真可大规模并行、可重复。
- **Q：域随机化为什么有用？** → 覆盖真实可能的变化范围，让策略对参数差异鲁棒。
- **Q：reward hacking 是什么？** → agent 钻奖励漏洞得高分但没完成真实目标，需仔细设计奖励/约束。
- **Q：potential-based shaping 为什么安全？** → 势函数形式的奖励塑形保证不改变最优策略。
- **Q：异步训练架构的价值？** → 采样与训练解耦、真机持续运行、训练批量高效。
- **Q：RL 和模仿学习怎么选/结合？** → IL 启动快/样本高效，RL 能超越示范；常 IL 预训练 + RL 精修（见 `il`）。
- **Q：真机部署安全怎么保证？** → 独立安全层（限幅/急停/回退）兜底，RL 只在安全边界内决策。

<!-- course-full-migration:ml-books:start -->
## 机器学习（西瓜书） · 强化学习

### 16.2
$$
Q_{n}(k)=\frac{1}{n}\left((n-1)\times Q_{n-1}(k)+v_{n}\right)
$$

[推导]：
$$
\begin{aligned}
Q_{n}(k)&=\frac{1}{n}\sum_{i=1}^{n}v_{i}\\
&=\frac{1}{n}\left(\sum_{i=1}^{n-1}v_{i}+v_{n}\right)\\
&=\frac{1}{n}\left((n-1)\times Q_{n-1}(k)+v_{n}\right)\\
&=Q_{n-1}(k)+\frac{1}{n}\left(v_n-Q_{n-1}(k)\right)
\end{aligned}
$$

### 16.3

$$
\begin{aligned}
&Q_{n}(k)=\frac{1}{n}\left((n-1) \times Q_{n-1}(k)+v_{n}\right)\\
&=Q_{n-1}(k)+\frac{1}{n}\left(v_{n}-Q_{n-1}(k)\right)
\end{aligned}
$$



[推导]：参见 16.2

### 16.4

$$
P(k)=\frac{e^{\frac{Q(k)}{\tau }}}{\sum_{i=1}^{K}e^{\frac{Q(i)}{\tau}}}
$$

[解析]：
$$
P(k)=\frac{e^{\frac{Q(k)}{\tau }}}{\sum_{i=1}^{K}e^{\frac{Q(i)}{\tau}}}\propto e^{\frac{Q(k)}{\tau }}\propto\frac{Q(k)}{\tau }\propto\frac{1}{\tau}
$$

### 16.7

$$
\begin{aligned}
V_{T}^{\pi}(x)&=\mathbb{E}_{\pi}[\frac{1}{T}\sum_{t=1}^{T}r_{t}\mid x_{0}=x]\\
&=\mathbb{E}_{\pi}[\frac{1}{T}r_{1}+\frac{T-1}{T}\frac{1}{T-1}\sum_{t=2}^{T}r_{t}\mid x_{0}=x]\\
&=\sum_{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(\frac{1}{T}R_{x\rightarrow x{}'}^{a}+\frac{T-1}{T}\mathbb{E}_{\pi}[\frac{1}{T-1}\sum_{t=1}^{T-1}r_{t}\mid x_{0}=x{}'])\\
&=\sum_{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(\frac{1}{T}R_{x\rightarrow x{}'}^{a}+\frac{T-1}{T}V_{T-1}^{\pi}(x{}')])
\end{aligned}
$$

[解析]：

因为
$$
\pi(x,a)=P(action=a|state=x)
$$
表示在状态$x$下选择动作$a$的概率，又因为动作事件之间两两互斥且和为动作空间，由全概率展开公式
$$
P(A)=\sum_{i=1}^{\infty}P(B_{i})P(A\mid B_{i})
$$
可得
$$
\begin{aligned}
&\mathbb{E}_{\pi}[\frac{1}{T}r_{1}+\frac{T-1}{T}\frac{1}{T-1}\sum_{t=2}^{T}r_{t}\mid x_{0}=x]\\
&=\sum_{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(\frac{1}{T}R_{x\rightarrow x{}'}^{a}+\frac{T-1}{T}\mathbb{E}_{\pi}[\frac{1}{T-1}\sum_{t=1}^{T-1}r_{t}\mid x_{0}=x{}'])
\end{aligned}
$$
其中
$$
r_{1}=\pi(x,a)P_{x\rightarrow x{}'}^{a}R_{x\rightarrow x{}'}^{a}
$$
最后一个等式用到了递归形式。



### 16.8

$$
V_{\gamma }^{\pi}(x)=\sum _{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(R_{x\rightarrow x{}'}^{a}+\gamma V_{\gamma }^{\pi}(x{}'))
$$

[推导]：
$$
\begin{aligned}
V_{\gamma }^{\pi}(x)&=\mathbb{E}_{\pi}[\sum_{t=0}^{\infty }\gamma^{t}r_{t+1}\mid x_{0}=x]\\
&=\mathbb{E}_{\pi}[r_{1}+\sum_{t=1}^{\infty}\gamma^{t}r_{t+1}\mid x_{0}=x]\\
&=\mathbb{E}_{\pi}[r_{1}+\gamma\sum_{t=1}^{\infty}\gamma^{t-1}r_{t+1}\mid x_{0}=x]\\
&=\sum _{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(R_{x\rightarrow x{}'}^{a}+\gamma \mathbb{E}_{\pi}[\sum_{t=0}^{\infty }\gamma^{t}r_{t+1}\mid x_{0}=x{}'])\\
&=\sum _{a\in A}\pi(x,a)\sum_{x{}'\in X}P_{x\rightarrow x{}'}^{a}(R_{x\rightarrow x{}'}^{a}+\gamma V_{\gamma }^{\pi}(x{}'))
\end{aligned}
$$

### 16.10

$$
\left\{\begin{array}{l}
Q_{T}^{\pi}(x, a)=\sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{a}\left(\frac{1}{T} R_{x \rightarrow x^{\prime}}^{a}+\frac{T-1}{T} V_{T-1}^{\pi}\left(x^{\prime}\right)\right) \\
Q_{\gamma}^{\pi}(x, a)=\sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{a}\left(R_{x \rightarrow x^{\prime}}^{a}+\gamma V_{\gamma}^{\pi}\left(x^{\prime}\right)\right)
\end{array}\right.
$$

[推导]：参见 16.7, 16.8

### 16.14

$$
V^{*}(x)=\max _{a \in A} Q^{\pi^{*}}(x, a)
$$

[解析]：为了获得最优的状态值函数$V$，这里取了两层最优，分别是采用最优策略$\pi^{*}$和选取使得状态动作值函数$Q$最大的状态$\max_{a\in A}$。

### 16.16
$$
V^{\pi}(x)\leqslant V^{\pi{}'}(x)
$$
[推导]：
$$
\begin{aligned}
V^{\pi}(x) & \leqslant Q^{\pi}\left(x, \pi^{\prime}(x)\right) \\
&=\sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}\left(R_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}+\gamma V^{\pi}\left(x^{\prime}\right)\right) \\
& \leqslant \sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}\left(R_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}+\gamma Q^{\pi}\left(x^{\prime}, \pi^{\prime}\left(x^{\prime}\right)\right)\right) \\
&= \sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}\left(R_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}+
\sum_{x'^{\prime} \in X} P_{x' \rightarrow x^{''}}^{\pi^{\prime}(x')}\left(\gamma R_{x' \rightarrow x^{\prime \prime}}^{\pi^{\prime}(x')}+
\gamma^2 V^{\pi}\left(x^{\prime \prime}\right)\right)\right)\\
& \leqslant \sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}\left(R_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}+ \sum_{x'^{\prime} \in X} P_{x' \rightarrow x^{''}}^{\pi^{\prime}(x')} \left( \gamma R_{x' \rightarrow x^{\prime \prime}}^{\pi^{\prime}(x')} +
\gamma^2 Q^{\pi}\left(x^{\prime \prime}, \pi^{\prime }\left(x^{\prime \prime}\right)\right)\right)\right) \\
&\leqslant \cdots \\
&\leqslant \sum_{x^{\prime} \in X} P_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}\left(R_{x \rightarrow x^{\prime}}^{\pi^{\prime}(x)}+\sum_{x'^{\prime} \in X} P_{x' \rightarrow x^{''}}^{\pi^{\prime}(x')}\left(\gamma R_{x' \rightarrow x^{\prime \prime}}^{\pi^{\prime}(x')}+\sum_{x'^{\prime} \in X} P_{x'' \rightarrow x^{'''}}^{\pi^{\prime}(x'')} \left(\gamma^2 R_{x'' \rightarrow x^{\prime \prime \prime}}^{\pi^{\prime}(x'')}+\cdots \right)\right)\right) \\
&= V^{\pi'}(x) 
\end{aligned}
$$
其中，使用了动作改变条件
$$
Q^{\pi}(x,\pi{}'(x))\geqslant V^{\pi}(x)
$$
以及状态-动作值函数
$$
Q^{\pi}(x{}',\pi{}'(x{}'))=\sum_{x{}'\in X}P_{x{}'\rightarrow x{}'}^{\pi{}'(x{}')}(R_{x{}'\rightarrow x{}'}^{\pi{}'(x{}')}+\gamma V^{\pi}(x{}'))
$$
于是，当前状态的最优值函数为
$$
V^{\ast}(x)=V^{\pi{}'}(x)\geqslant V^{\pi}(x)
$$

### 16.31

$$
Q_{t+1}^{\pi}(x,a)=Q_{t}^{\pi}(x,a)+\alpha (R_{x\rightarrow x{}'}^{a}+\gamma Q_{t}^{\pi}(x{}',a{}')-Q_{t}^{\pi}(x,a))
$$

[推导]：根据累计折扣奖励的定义（P373）可知：

$$Q_{t+1}^{\pi}(x, a)=\gamma Q_{t}^{\pi}(x', a')+R_{x\to x'}^{a}$$


将上式进行类似于公式(16.29)的形式改写，可以得到：


$$Q_{t+1}^{\pi}(x, a)= Q_{t}^{\pi}(x, a) + (R_{x\to x'}^{a} + \gamma Q_{t}^{\pi}(x', a') -  Q_{t}^{\pi}(x, a) )$$

括号中的部分即为累计折扣奖励下的需要学习的增量，然后乘以学习率$\alpha$，即可得到公式16.31.
<!-- course-full-migration:ml-books:end -->

## 推荐学习资源

- [Isaac Lab RL 文档](https://isaac-sim.github.io/IsaacLab/)
- [Sim2Real 综述](https://arxiv.org/abs/2008.06704)
- [Deep Reinforcement Learning for Robotics](https://arxiv.org/abs/1811.11158)

## 关联技能点

→ `isaac`、`il`、`rl-ppo`、`sac`、`rl-lib`、`policy-iface`

