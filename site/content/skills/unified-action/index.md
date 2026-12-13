+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "统一动作空间"
skill_id = "unified-action"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "统一动作空间：跨具身维度规范化、离散化 token 化与可执行反解。"
math = true
+++

# 统一动作空间

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`unified-action`

## 技能概述

不同机器人的自由度、关节顺序、夹爪形态和控制接口各不相同，直接把动作向量喂给模型会导致"同语义不同数值"。统一动作空间把各类本体动作规范到共同表示：末端位姿 + 夹爪/接触、关节增量、或离散 token。目标是让同一策略/模型能跨本体迁移，同时保留反解到具体机器人控制器的能力。

主线：**本体差异抽象 → 维度规范化 → 连续/离散编码 → 跨本体训练 → 反解执行**。

```mermaid
flowchart TD
    A[机器人 A 动作] --> B[语义动作表示]
    C[机器人 B 动作] --> B
    D[人类示教动作] --> B
    B --> E[归一化与维度对齐]
    E --> F{表示类型}
    F -->|连续| G[统一向量 action chunk]
    F -->|离散| H[动作 token / 分箱编码]
    G --> I[策略模型]
    H --> I
    I --> J[目标本体反解]
    J --> K[安全过滤与执行]
```

## 核心机制

### 1. 表示选择

- **关节空间**：精确但跨本体难对齐。
- **末端位姿**：跨臂式机器人更通用，需 IK。
- **task space**：围绕任务的位姿/接触目标，最抽象。
- **动作 chunk**：未来若干步动作序列，降低高频决策压力。
- **离散 token**：把连续维度分箱，便于 Transformer 建模。

### 2. 规范化

常用相对量而非绝对量：
$$
\Delta x_t=x_{t+1}-x_t,\qquad \Delta q_t=q_{t+1}-q_t
$$

对位置、旋转、夹爪宽度分别按本体运动范围缩放，避免大范围维度支配损失。旋转可用旋转向量或四元数增量，需统一坐标系。

### 3. 离散 token 化

把每个动作维度分成 bins：
$$
k=\mathrm{clip}\Big(\Big\lfloor\frac{a-a_{\min}}{\Delta}\Big\rfloor,0,B-1\Big)
$$

优点是可直接复用语言模型 token 空间；缺点是分辨率受限，需精细分箱或多 token 组合。

### 4. 反解与约束

统一动作必须反解到目标本体：
- 末端位姿 → IK → 关节角。
- 速度指令 → 控制器接口。
- 夹爪动作 → 开合宽度/力。
- 每步都要做关节限位、碰撞和力矩检查。

## 代码骨架

```python
def encode_action(raw_action, spec):
    # spec 定义每个维度的 min/max 与坐标系
    normalized = (raw_action - spec.lo) / (spec.hi - spec.lo)
    return np.clip(normalized * 2 - 1, -1, 1)

def decode_action(uniform_action, target_spec):
    raw = (uniform_action + 1) / 2
    action = target_spec.lo + raw * (target_spec.hi - target_spec.lo)
    return target_spec.safety_filter(action)
```

工程要点：
- 坐标系约定必须写入 spec，避免静默错误。
- 不同自由度数量用 padding + mask 处理。
- 离散化前先确定任务所需精度。
- 统一空间不消除动力学差异，仍需本体适配与安全层。

## 对比表

| 表示 | 跨本体 | 精度 | 反解难度 |
|---|---:|---:|---:|
| 关节角 | 低 | 高 | 低 |
| 末端位姿 | 高 | 高 | 中 |
| 相对位移 | 高 | 中高 | 中 |
| 离散 token | 高 | 中 | 中 |
| 任务参数 | 最高 | 取决于任务 | 高 |

## 面试追问链

- **Q：为什么统一动作空间有用？** → 让策略和模型在不同本体间共享语义，提高数据复用与迁移。
- **Q：关节空间和末端空间怎么选？** → 同构本体可用关节空间，异构臂式/多本体更适合末端或任务空间。
- **Q：离散 token 的缺点？** → 量化误差和分箱设计敏感，精细操作可能需要更多 token。
- **Q：为什么用相对动作？** → 减少绝对坐标差异，提升跨场景泛化。
- **Q：统一空间能否替代本体控制器？** → 不能，仍需 IK、动力学控制和安全过滤。
- **Q：如何评估统一动作空间？** → 看跨本体训练后的迁移成功率、反解误差和安全违反率。

## 推荐学习资源

- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [RT-2 论文 (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)
- [LeRobot 项目](https://github.com/huggingface/lerobot)
- [Modern Robotics: Manipulation 章节](http://modernrobotics.us/)

## 关联技能点

→ `vla`、`e2e-vla`、`policy-iface`、`retarget`、`dexterous`、`tactile`

