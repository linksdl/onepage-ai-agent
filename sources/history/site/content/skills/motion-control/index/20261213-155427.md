+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "运动控制"
skill_id = "motion-control"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [Modern Robotics：控制章节](https://modernrobotics.northwestern.edu/)
- [Robotics, Vision and Control (Corke)](https://link.springer.com/book/10.1007/978-3-642-201799-5)
- [人类友好机器人的阻抗控制综述](https://ieeexplore.ieee.org/document/8208388)

## 关联技能点

→ `ro-control`、`rt-loop`、`mpc`、`contact-mech`、`zmp`、`humanoid-wholebody`

