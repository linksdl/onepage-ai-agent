+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "鲁棒控制"
skill_id = "robust-ctrl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "LQG/H∞、滑模控制、自适应控制的鲁棒性设计与不确定性建模。"
math = true
+++

# 鲁棒控制

> **等级**：高阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`robust-ctrl`

## 技能概述

真实系统总有模型误差、外部扰动和传感器噪声。鲁棒控制研究"在最坏情况下仍能稳定并满足性能"的控制器：LQG 把 LQR 与 Kalman 滤波组合起来处理高斯噪声；$H_\infty$ 控制直接限制扰动到输出的诱导范数；滑模控制用不连续切换把状态压到滑模面；自适应控制在线估计未知参数。它们与强化学习、安全过滤和仿真迁移共同构成可靠机器人控制的基础。

主线：**不确定性建模 → 鲁棒稳定判据 → 控制器设计 → 抖振/保守性权衡 → 实机验证**。

```mermaid
flowchart TD
    A[模型误差/扰动/噪声] --> B[LQG: LQR + Kalman]
    A --> C[H∞: 最坏情况增益约束]
    A --> D[滑模: 切换项抵消扰动]
    A --> E[自适应: 在线参数估计]
    B --> F[闭环稳定与性能]
    C --> F
    D --> F
    E --> F
    F --> G[Lyapunov/诱导范数验证]
```

## 核心机制

### 1. LQG

LQG 组合：
- LQR：全状态反馈最优控制，最小化 $\int(x^\top Qx+u^\top Ru)dt$。
- Kalman Filter：在高斯噪声下估计状态。
- 分离原理：线性高斯情形下，控制律和估计器可独立设计。

缺点是没有显式鲁棒裕度，模型误差大时可能失效。

### 2. $H_\infty$ 控制

目标是限制从扰动 $w$ 到性能输出 $z$ 的诱导范数：
$$
\|T_{zw}\|_\infty<\gamma
$$

直觉：无论扰动如何进入，最坏放大倍数都小于 $\gamma$。它比 LQG 更保守，但提供明确的鲁棒界。

### 3. 滑模控制

定义滑模变量：
$$
s=C e
$$

控制律由等效项与切换项组成：
$$
u=u_{\mathrm{eq}}-k\,\mathrm{sgn}(s)
$$

设计 $\dot V=s\dot s\le -\eta|s|$ 保证有限时间到达滑模面。实际系统用 $\tanh(s/\phi)$ 或饱和函数替代符号函数以减小抖振。

### 4. 自适应控制

对未知参数 $\theta$ 用估计值 $\hat\theta$ 替代，并设计更新律：
$$
\dot{\hat\theta}=\Gamma\varphi(x)e
$$

通过 Lyapunov 函数同时证明跟踪误差与参数误差有界。自适应控制适合负载变化、摩擦参数未知，但需防止参数漂移。

## 代码骨架：滑模控制

```python
def sliding_mode_control(e, de, model, k=2.0, phi=0.1):
    # s = de + lambda * e
    lam = 1.5
    s = de + lam * e
    u_eq = model.nominal_control(e, de)
    u_sw = k * np.tanh(s / phi)   # 平滑切换，减小抖振
    return u_eq - u_sw
```

工程要点：
- 切换增益过大会激发未建模高频动态。
- 滤波器会引入相位滞后，可能破坏鲁棒稳定性。
- 自适应律要加入 dead-zone 或投影，避免噪声积分导致漂移。
- 实机验证必须覆盖负载变化、接触冲击和传感器丢帧。

## 对比表

| 方法 | 主要假设 | 鲁棒性来源 | 典型问题 |
|---|---|---|---|
| LQR | 模型准确、全状态 | 二次代价最优 | 对模型误差敏感 |
| LQG | 线性高斯 | 状态估计 + 最优控制 | 鲁棒裕度无保证 |
| $H_\infty$ | 扰动能量有界 | 最坏情况约束 | 保守、求解复杂 |
| 滑模 | 扰动有界 | 不连续切换 | 抖振、高频激发 |
| 自适应 | 参数结构已知 | 在线参数更新 | 漂移与瞬态振荡 |

## 面试追问链

- **Q：LQG 为什么鲁棒性不如 $H_\infty$？** → LQG 只优化平均高斯性能，不保证最坏扰动下的增益界。
- **Q：滑模为什么对匹配扰动鲁棒？** → 切换控制项可以抵消进入同一通道的有界扰动，使状态保持在线。
- **Q：抖振如何缓解？** → 用饱和/tanh 连续近似、边界层、观测器估计扰动，但会降低精度。
- **Q：自适应控制和鲁棒控制差别？** → 自适应在线学参数，鲁棒控制假设有界不确定性并设计最坏情况性能。
- **Q：什么时候选择 $H_\infty$？** → 对安全边界和最坏情况性能有明确要求，且能接受较高保守性时。
- **Q：鲁棒控制与仿真到实机迁移的关系？** → 鲁棒性可以吸收部分模型误差，但不能替代系统辨识与安全兜底。

## 推荐学习资源

- [Modern Robotics: Control 章节](http://modernrobotics.us/)
- [Zhou, Doyle & Glover: Robust and Optimal Control](https://www.cs.cmu.edu/~442/)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)

## 关联技能点

→ `ro-control`、`ro-probopt`、`math-opt`、`ad-control`、`rl-robot`、`quadruped-rl`、`sim2real`、`safety-layer`、`model-rl`
