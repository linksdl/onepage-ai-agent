+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "移动操作"
skill_id = "nav-manip"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "移动操作：导航-操作协同、全身移动操作（Mobile Manipulation）架构、基座-机械臂联合规划、长程任务的分层与记忆，含架构、对比表、代码与面试追问链。"
math = false
+++

# nav-manip

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`nav-manip`

## 技能概述

移动操作（Mobile Manipulation）把"能走的底盘"和"能抓的机械臂"组合起来，让机器人能在大范围空间里导航到目标再操作物体。难点不在单个能力，而在**导航与操作的协同**：底盘位姿影响臂的可达性，操作时的接触反作用力会推动底盘，需要全身联合规划与控制。

主线：**本体建模 → 基座-臂联合规划 → 全身控制 → 长程任务分层**。

```mermaid
flowchart TD
    A[任务: 去某处拿物体] --> B[导航到目标附近<br/>考虑臂可达性]
    B --> C[基座-臂联合规划<br/>整体轨迹]
    C --> D[全身控制<br/>接触反力补偿]
    D --> E[操作: 抓取/放置]
    E --> F[长程任务: 状态记忆与恢复]
```

## 核心难点

- **可达性感知的导航**：底盘停的位置要让臂能够到目标，不能只按"离目标最近"导航。
- **接触反力耦合**：臂推/拉物体时反作用力传给底盘，可能让底盘位移导致操作失败；需要全身动力学补偿或主动支撑。
- **协同规划**：底盘（慢、大范围）与臂（快、精细）的时间尺度不同，需分层协调。

## 架构对比

| 架构 | 思路 | 适用 |
|---|---|---|
| 先停后操作 | 导航到位→固定底盘→操作 | 简单、解耦，忽略反力 |
| 全身联合规划 | 底盘+臂一起优化轨迹 | 精确、计算重 |
| 分层 WBC | 高层任务+底层全身控制 | 兼顾灵活与实时 |
| 学习式 | RL 端到端学导航+操作 | 长程任务、数据驱动 |

## 代码：可达性约束的导航目标筛选

```python
def pick_nav_goal(target_obj, candidates, arm_reach=0.8):
    """从候选停靠点里选一个臂够得到目标的"""
    valid = []
    for g in candidates:
        dist = np.linalg.norm(g[:2] - target_obj[:2])
        if dist <= arm_reach:
            valid.append((dist, g))
    if not valid:
        return None
    return min(valid)[1]   # 选最近的 reachable 点
```

## 面试追问链

- **Q：移动操作比单独导航或操作难在哪？** → 底盘位姿与臂可达性耦合、接触反力会推动底盘、两个子系统时间尺度不同需协同。
- **Q：为什么要"可达性感知的导航"？** → 底盘停的位置直接决定臂能否够到目标；只看导航最近点可能导致臂不可达。
- **Q：接触反力怎么处理？** → 全身控制里把底盘作为支撑、用动力学模型补偿反力，或主动锁定底盘/调整姿态增强稳定性。
- **Q：分层 vs 端到端怎么选？** → 分层可解释、易调试、适合结构化任务；端到端学习适合复杂长程任务但需大量数据与仿真。
- **Q：长程移动操作为什么需要记忆？** → 多步任务（去多个地方取放）需要记住已完成子目标、物体位置与环境变化，支持失败恢复。

## 推荐学习资源

- [Mobile ALOHA: Learning Bimanual Mobile Manipulation](https://mobile-aloha.github.io/)
- [Modern Robotics 教材](https://modernrobotics.northwestern.edu/)
- [ROS2 Navigation + MoveIt 集成文档](https://navigation.ros.org/)

## 关联技能点

→ `mobile-robots`、`manipulation`、`path-planning`、`slam`、`motion-control`、`teleop`

