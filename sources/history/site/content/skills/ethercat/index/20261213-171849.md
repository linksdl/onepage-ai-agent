+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时总线"
skill_id = "ethercat"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "实时总线：EtherCAT/CANopen 实时通信原理、伺服驱动集成与运动控制，含对比表与面试追问链。"
math = false
+++

# 实时总线

> **等级**：进阶 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`ethercat`

## 技能概述

机器人的关节/传感器通过**实时现场总线**与控制器的连接：控制周期常要求 1ms 级、抖动微秒级，普通以太网/USB 难以满足。**EtherCAT** 用"飞过读取"（flight reading）机制实现极高实时性与同步精度，是工业机器人主流；**CANopen** 基于 CAN 总线，简单可靠、成本低，广泛用于移动机器人/低速场景。伺服驱动集成把上层轨迹/力矩指令转成电机运动。这是把规划控制算法真正落到硬件执行的关键（见 `ros`、`ad-control`、`ad-hw`、`can-tools`）。

主线：**实时性需求 → EtherCAT 原理 → CANopen → 伺服驱动集成 → 选型与调试**。

```mermaid
flowchart TD
    A[运动控制器] --> B{总线}
    B -->|EtherCAT| C[飞过读取<br/>主从环形]
    B -->|CANopen| D[CAN 帧 + 对象字典]
    C --> E[伺服驱动器]
    D --> E
    E --> F[电机 + 编码器反馈]
    F --> A
```

## 实时性需求

- **周期**：运动控制周期常 1kHz（1ms）甚至更高，控制指令与状态反馈必须严格按时；
- **抖动（jitter）**：周期波动要极小（微秒级），否则控制不稳、轨迹抖动；
- **同步**：多轴需同步采样/同步输出（分布时钟），否则协同运动出错（见 `ad-control` 的多轴协调）。

## EtherCAT 原理

- **飞过读取（Processing on the fly）**：主站发一帧以太网电报，依次"飞过"每个从站节点，节点在帧经过时**读取发给自己的数据、写入自己的状态**，无需逐节点转发处理——一帧遍历所有节点，效率与实时性极高；
- **主从结构**：主站（控制器）调度，从站（伺服/IO）执行，支持环形拓扑；
- **分布时钟（DC）**：各从站时钟精确同步（微秒级），实现同步采样与同步动作；
- **协议栈**：CoE（CANopen over EtherCAT）、SoE（伺服 over EtherCAT）等。

## CANopen 与其它总线

- **CANopen**：基于 CAN 总线，用**对象字典**（Object Dictionary）组织数据、SDO（配置）/PDO（实时数据）通信，简单可靠、抗干扰强、成本低；带宽与实时性不如 EtherCAT，适合移动机器人/低速/成本敏感场景（见 `can-tools` 的车载 CAN）；
- **其它**：EtherCAT、PROFINET、Mechatrolink、Modbus 等。

| 总线 | 实时性 | 同步 | 成本 | 适用 |
| --- | --- | --- | --- | --- |
| EtherCAT | 极高（µs 抖动） | 分布时钟精确 | 中高 | 多轴工业机器人 |
| CANopen | 中（ms 级） | 一般 | 低 | 移动机器人/低速 |
| 普通以太网 | 低 | 差 | 低 | 非实时通信 |

## 伺服驱动集成

- **控制模式**：位置环/速度环/力矩环（三环），上层控制器给定目标、驱动器闭环跟踪；
- **反馈**：编码器（增量/绝对）回传位置/速度，形成闭环（见 `proprio-fusion`）；
- **整定**：PID 参数整定（见 `ad-control`）、前馈、陷波滤波抑制机械共振；
- **安全**：STO（安全转矩关闭）、限位、急停（见 `ad-guardrail` 的降级思想）；
- **与 ROS 集成**：ros2_control 提供实时控制循环与硬件接口抽象（见 `ros`）。

## 面试追问链

1. **Q**：EtherCAT 的"飞过读取"为什么实时性高？
   **A**：主站发一帧电报依次经过所有从站，每个节点在数据帧经过时直接读取/写入自己的数据，无需逐节点存储转发或单独应答。一帧完成所有节点通信，延迟低、抖动小、同步精确。
2. **Q**：EtherCAT 和 CANopen 怎么选？
   **A**：EtherCAT 实时性与同步精度极高（µs 级）、带宽大，适合多轴协同的工业机器人；CANopen 简单可靠、成本低、抗干扰强，适合移动机器人/低速/成本敏感场景。
3. **Q**：为什么多轴运动需要分布时钟（DC）？
   **A**：多轴协同要求各轴同步采样与同步输出，若各节点时钟不同步，动作时序错乱会破坏轨迹精度甚至损坏机械。DC 让各从站时钟微秒级同步。
4. **Q**：伺服三环是什么？
   **A**：位置环→速度环→力矩环（由外到内）。上层给位置目标，位置环算速度目标，速度环算力矩目标，力矩环驱动电机；内环带宽最高。分层让控制稳定、响应快（见 `ad-control` 的 PID）。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：通信与实时系统（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 19「通信与实时系统」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`机器人通信与实时系统：从 ROS 2 到电机驱动`、`1. 为什么需要单独学习机器人通信`、`2. 通信栈：ROS、SDK 与物理总线`、`3. CAN / CAN-FD 与 EtherCAT`、`3.1 核心比较`、`3.2 粗略带宽预算`、`3.3 什么时候研究协议细节`、`4. ROS 2、DDS、QoS 与 ros2_control`、`5. 时间同步、观测新鲜度与数据对齐`、`6. 实时调度：频率不等于确定性`、`7. 多频率闭环与异步策略推理`、`8. 通信故障与独立安全机制`、`9. 可复现的验证任务与自测`

完整推导、公式与案例见课程原文：[通信与实时系统 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [EtherCAT 技术协会官网](https://www.ethercat.org/)
- [ROS2 Control 文档](https://control.ros.org/)
- [CANopen 介绍 (CiA)](https://www.can-cia.org/canopen/)
- [Modern Robotics 教材](https://modernrobotics.northwestern.edu/)

## 关联技能点

→ `ad-control`、`ad-hw`、`can-tools`、`proprio-fusion`、`coord`、`deploy-codesign`
