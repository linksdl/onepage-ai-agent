+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "安全层与动作护栏"
skill_id = "safety-layer"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "机器人安全护栏：动作钳位、速度/力矩限制、急停状态机与最后一道防线。"
math = false
+++

# 安全层与动作护栏

> **等级**：高阶 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`safety-layer`

## 技能概述

安全层是机器人系统的最后一道防线：它不负责"做得聪明"，只负责"不能出事"。无论上层是策略网络、VLA、人类遥操作还是规划器，最终动作都要经过钳位、限速、限力矩、碰撞检查、看门狗和急停状态机。LEASH 类方案强调把安全约束放在网络/控制器之前的策略动作空间上，使学习策略的探索不会直接变成危险动作。

主线：**动作输入 → 约束投影 → 风险判定 → 降级/急停 → 执行反馈确认**。

```mermaid
flowchart TD
    A[上层动作指令] --> B[时效检查: timestamp/seq]
    B --> C[动作钳位: 位置/速度/加速度]
    C --> D[力矩与摩擦约束]
    D --> E[碰撞/距离/安全集检查]
    E --> F{安全?}
    F -->|是| G[发送给控制器]
    F -->|否| H[投影到安全动作]
    H --> I[降级/减速/保持]
    I --> J[急停条件?]
    J -->|是| K[Emergency Stop]
    G --> L[执行反馈确认]
```

## 核心机制

### 1. 动作钳位

对上层输出的连续动作做硬限制：
$$
a_{\mathrm{safe}}=\mathrm{clip}(a,a_{\min},a_{\max})
$$

更进一步应限制速度、加速度与 jerk，避免"位置合法但轨迹不可跟踪"。

### 2. 力矩与接触约束

- 力矩限制：关节力矩不超过额定值。
- 摩擦锥：接触力必须在摩擦锥内。
- 末端刚度：接触时限制等效刚度，避免微小误差导致大力。
- 人机协作：功率/力限制与碰撞能量限制。

### 3. 急停状态机

典型状态：
- `NORMAL`：正常执行。
- `DEGRADED`：限速/降自由度。
- `HOLD`：保持当前安全位姿。
- `ESTOP`：切断驱动输出或进入安全转矩关闭。
- `RECOVERY`：显式确认后逐步恢复。

恢复必须要求：
- 危险条件解除。
- 传感器一致性检查通过。
- 上层重新握手，而不是自动恢复。

### 4. 时效与撤销

- 每条指令带 source、sequence、timestamp。
- 过期指令直接丢弃。
- 高优先级急停可抢占所有控制命令。
- "取消成功"必须以执行器反馈验证。

## 代码骨架：安全过滤

```python
def safety_filter(action, state, limits):
    if action.age_ms() > limits.max_age_ms:
        return hold_action(state)

    a = np.clip(action.values, limits.a_min, limits.a_max)
    a = rate_limit(a, state.last_action, limits.max_delta)

    predicted = dynamics.rollout_short(state, a)
    if predicted.collides() or predicted.torque_exceeds(limits.tau_max):
        a = project_to_safe_set(a, state, limits)

    if critical_violation(state, predicted):
        return estop_action()

    return a
```

工程要点：
- 安全过滤器要与主控制链路独立部署，最好在不同线程/进程/控制器。
- 所有安全事件必须记录触发原因与状态快照。
- 安全参数需版本化，禁止运行时随意修改。
- 定期做故障注入测试，验证急停真的有效。

## 对比表

| 机制 | 防护对象 | 响应速度 | 代价 |
|---|---|---:|---|
| 动作钳位 | 越界动作 | 快 | 可能限制能力 |
| 速率限制 | 突变指令 | 快 | 轨迹变慢 |
| 力矩限制 | 过载/碰撞伤害 | 快 | 跟踪误差增大 |
| 安全集投影 | 碰撞/失稳 | 中 | 需模型与计算 |
| 急停 | 严重危险 | 最快 | 任务中断 |

## 面试追问链

- **Q：安全层和控制器有什么区别？** → 控制器追求跟踪性能，安全层只保证不越界，可以覆盖控制器输出。
- **Q：为什么不能只训练一个安全的策略？** → 学习策略在 OOD 场景仍可能输出危险动作，必须有外部硬约束。
- **Q：动作钳位足够安全吗？** → 不够。还要考虑速度、加速度、接触力、碰撞和恢复语义。
- **Q：急停后能否自动恢复？** → 不能，必须危险条件解除并经过显式确认。
- **Q：如何处理上层指令延迟？** → 使用时间戳和 sequence，过期指令丢弃并进入 hold/降级。
- **Q：LEASH 类方法的核心思想？** → 在学习策略动作空间施加可验证的安全约束，使探索受限于安全动作集。

## 推荐学习资源

- [ROS 2 Control 官方文档](https://control.ros.org/)
- [MoveIt 2 官方文档](https://moveit.picknik.ai/)
- [Safe Learning in Reinforcement Learning 相关综述](https://arxiv.org/abs/2004.04382)
- [Modern Robotics: Control 章节](http://modernrobotics.us/)

## 关联技能点

→ `risk-pred`、`rt-loop`、`ros2`、`motion-control`、`ro-control`、`ad-control`、`hri-safety`、`safety-align`、`policy-iface`
