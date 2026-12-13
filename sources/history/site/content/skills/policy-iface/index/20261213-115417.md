+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "策略-控制接口设计"
skill_id = "policy-iface"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "策略-控制接口设计：模型输出到执行器的映射、动作空间归一化、平滑滤波与安全限幅、控制频率与延迟处理，含代码与面试追问链。"
math = true
+++

# 策略-控制接口设计

> **等级**：进阶 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`policy-iface`

## 技能概述

训练好的策略（模型输出）要真正驱动机器人，中间隔着一层**策略-控制接口**——把网络的数字输出映射成执行器能接受的指令，并保证平滑、安全、实时。这是"算法到真机"最容易翻车的环节：模型每步输出抖动、频率与控制周期不匹配、超出物理限幅，都会让机器人抽搐甚至损坏。核心：**动作映射 → 归一化反解 → 平滑 → 安全限幅 → 频率/延迟对齐**。

主线：**动作空间 → 反归一化 → 平滑滤波 → 安全约束 → 控制周期与延迟 → 状态机**。

```mermaid
flowchart TD
    A[策略输出 action<br/>归一化张量] --> B[反归一化<br/>映射到物理量]
    B --> C[平滑<br/>低通/EWA/轨迹插值]
    C --> D[安全限幅<br/>位置/速度/力矩上限]
    D --> E[频率对齐<br/>策略Hz→控制Hz]
    E --> F[下发执行器<br/>见 robot-sdk]
    A --> G[动作分块 chunk<br/>ACT/DP 多步]
    G --> C
    F --> H[状态机<br/>空闲/执行/急停/回退]
    H --> A
```

## 动作空间与映射

策略输出可能是：关节位置目标、关节速度、力矩、末端位姿（6D）、或 delta 动作（相对当前位姿的增量）。接口要把它转成控制器接受的形式（见 `robot-sdk` 的 ros2_control）。**绝对 vs 增量**：增量动作需累加到当前状态，易漂移；绝对动作更稳但要求策略输出完整目标。

训练时动作通常归一化（min-max 或 mean-std），部署要**反归一化**回物理单位：
$$a_{\text{real}}=a_{\min}+\hat a\,(a_{\max}-a_{\min}) \quad \text{或}\quad a_{\text{real}}=\mu+\hat a\,\sigma$$

## 平滑与限幅

**动作分块（action chunking）**：像 ACT/Diffusion Policy 一次输出多步动作（见 `lerobot`），执行时按序取用，减少逐步抖动。**时间平滑**用 EMA 或低通滤波：
$$\bar a_t=\alpha a_t+(1-\alpha)\bar a_{t-1}$$
**轨迹插值**在关键点间平滑过渡。

**安全限幅**必须硬编码（不能只靠模型）：位置/速度/加速度/力矩上下限、关节限位、工作空间边界。超限直接截断或触发急停。

## 控制频率与延迟

策略推理频率（如 10-50Hz）与控制周期（如 1kHz）常不匹配：用**插值/保持**把策略输出铺到控制周期，或控制层跑高频伺服、策略层给低频目标（分层）。延迟（推理耗时、通信）要测并补偿——高频控制下延迟会导致振荡，需时间戳对齐与预测。

## 状态机与安全

接口应是一个状态机：**空闲 → 执行 → 完成/超时/急停 → 回退**。异常时（策略输出 NaN、通信中断、检测到碰撞）要安全降级：停止、保持、或回退到安全位姿。真机必须有硬件急停兜底。

## 代码：平滑与限幅

```python
import numpy as np

class ActionInterface:
    def __init__(self, lo, hi, alpha=0.3):
        self.lo, self.hi, self.alpha = np.array(lo), np.array(hi), alpha
        self.prev = np.zeros_like(self.lo)

    def __call__(self, a_norm):      # 策略输出 [-1,1]
        a = self.lo + (a_norm + 1) / 2 * (self.hi - self.lo)   # 反归一化
        a = np.nan_to_num(a, nan=0.0)                           # NaN 防护
        a = np.clip(a, self.lo, self.hi)                        # 硬限幅
        a = self.alpha * a + (1 - self.alpha) * self.prev       # 平滑
        a = np.clip(a, self.lo, self.hi)
        self.prev = a
        return a                                                # 下发执行器
```

## 面试追问链

- **Q：为什么策略输出不能直接下发？** → 网络输出有抖动/超物理限、频率不匹配，需映射、平滑、限幅保安全。
- **Q：绝对动作和增量动作区别？** → 绝对给完整目标更稳；增量相对当前位姿累加、灵活但易漂移。
- **Q：为什么要反归一化？** → 训练时动作被缩放到 [-1,1] 或均值方差，部署要还原成物理单位。
- **Q：action chunking 为什么能减抖？** → 一次预测多步动作，执行连续片段，减少逐步独立预测的抖动与累积误差。
- **Q：策略频率和控制频率不匹配怎么办？** → 插值/零阶保持把低频目标铺到高频控制，或分层（高频伺服+低频目标）。
- **Q：延迟为什么危险？** → 高频控制里延迟造成相位滞后、振荡甚至失稳，需测量与补偿。
- **Q：为什么要硬限幅？** → 模型可能输出异常大值，软件硬限 + 硬件急停是安全底线。
- **Q：接口状态机为什么重要？** → 明确执行/异常/急停/回退流程，异常时安全降级防损机伤人。

## 推荐学习资源

- [ROS2 控制文档](https://control.ros.org/)
- [MoveIt2 文档](https://moveit.picknik.ai/)
- [ACT 论文（action chunking）](https://arxiv.org/abs/2304.13705)

## 关联技能点

→ `robot-sdk`（本体控制接口）、`lerobot`（策略模型）、`il`（模仿学习）、`ad-control`（控制基础）、`proprio-fusion`（状态感知）、`anomaly-det`（异常检测）
