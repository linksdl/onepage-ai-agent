+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ROS2"
skill_id = "ros2"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "ROS2 中间件：话题/服务/动作、DDS QoS、生命周期节点、Action 取消语义与 Zenoh 互联。"
math = false
+++

# ROS2

> **等级**：基础 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`ros2`

## 技能概述

ROS2 是机器人系统常用的分布式中间件。它基于 DDS 提供发布-订阅、服务、动作等通信原语，用 QoS 显式描述可靠性、持久性和截止时间；用生命周期节点管理启动、配置、激活与关闭；用 Action 支持长时间可取消任务。理解 ROS2 的关键不是背 API，而是掌握"异步通信 + 时间语义 + 生命周期 + 可观测性"如何组成可靠系统。

主线：**节点与图 → 通信原语 → QoS/时间 → 生命周期/动作 → 观测与跨网互联**。

```mermaid
flowchart TD
    A[Node] --> B[Topic Pub/Sub]
    A --> C[Service Request/Response]
    A --> D[Action Goal/Feedback/Result]
    B --> E[DDS QoS]
    C --> E
    D --> E
    A --> F[Lifecycle Node]
    F --> G[configure/activate/deactivate]
    D --> H[Goal 取消: 确认 != 已停止]
    E --> I[rosbag / 日志 / 监控]
    E --> J[Zenoh 互联: 桥接或 rmw_zenoh]
```

## 核心机制

### 1. 三种通信原语

| 原语 | 模式 | 是否有反馈 | 典型场景 |
|---|---|---|---|
| Topic | 发布-订阅 | 无 | 传感器流、状态广播 |
| Service | 请求-响应 | 一次性 | 参数查询、简单命令 |
| Action | 目标-反馈-结果 | 持续 | 导航、抓取、长时间任务 |

Topic 适合高频连续数据；Service 不能被取消；Action 必须有 feedback 和 terminal state。

### 2. DDS QoS

常见 QoS 策略：
- Reliability：`best_effort` 与 `reliable`。
- Durability：`volatile` 与 `transient_local`。
- History：`keep_last` 与 `keep_all`。
- Deadline / Lifespan：超过期限视为异常。
- Liveliness：判断发布者是否存活。

传感器视频流常用 best_effort + keep_last 避免堆积；任务状态用 reliable + transient_local 保证后加入节点拿到最新状态。

### 3. 生命周期节点

生命周期状态包括 unconfigured、inactive、active、finalized。好处是：
- 启动顺序可控。
- 配置失败不会直接进入运行态。
- 资源可以被显式释放。

### 4. Action 取消语义

**取消请求被接受，不等于动作已经停止。** 客户端必须等待服务端返回 `CANCELED` terminal state，并确认执行器真正停稳。工程上常见错误是发完 cancel 就认为安全，导致机械臂仍在运动。

### 5. Zenoh 互联

跨网络/跨机器人互联有两条路径：
- DDS 桥接：保留现有 DDS 图，通过桥接转发选定 topic。
- `rmw_zenoh`：替换 RMW 层，用 Zenoh 做传输，改变拓扑与发现机制。

前者迁移小，后者更云原生但需重新评估 QoS 与调试工具链。

## 代码骨架：Action 取消

```python
from rclpy.action import ActionClient

def cancel_goal_safely(client: ActionClient, goal_handle):
    future = client.cancel_goal_async(goal_handle)
    ack = future.result()
    if not ack.accepted:
        return False

    # 必须等待 terminal state，不可把 ack 当成已停止
    result_future = goal_handle.get_result_async()
    result = result_future.result()
    return result.status == GoalStatus.STATUS_CANCELED
```

工程要点：
- 给关键 topic 明确设置 QoS，不要全用默认。
- 所有消息带 stamp，统一时钟源。
- 用 rosbag 做可回放日志，避免只打文本日志。
- Executor 与 callback group 决定并发行为，长回调会阻塞其他回调。
- `use_sim_time` 必须与仿真/回放时间源一致。

## 对比表

| 机制 | 同步性 | 可取消 | 数据特点 |
|---|---|---|---|
| Topic | 异步 | 不适用 | 连续流 |
| Service | 同步阻塞 | 否 | 短请求 |
| Action | 异步长任务 | 是，但需确认终态 | 有反馈与结果 |
| Parameter | 配置态 | 否 | 静态/动态配置 |
| Lifecycle | 状态机 | 通过状态迁移 | 启动与资源 |

## 面试追问链

- **Q：什么时候用 Action 而不是 Service？** → 任务耗时长、需要进度反馈或需要取消时使用 Action。
- **Q：cancel 返回 accepted 后是否安全？** → 不安全。必须确认收到 CANCELED 终态并验证执行器停稳。
- **Q：为什么传感器 topic 常用 best_effort？** → 高频流中旧帧比丢帧更危险，堆积会造成延迟和网络拥塞。
- **Q：transient_local 解决什么问题？** → 后加入的订阅者能拿到发布者保留的最新状态，适合地图、配置、模式切换。
- **Q：生命周期节点价值？** → 把配置、激活、关闭显式化，避免半初始化节点进入控制闭环。
- **Q：Zenoh 两条互联路径怎么选？** → 想保留现有 DDS 生态选桥接；想统一跨广域传输与云原生部署可评估 `rmw_zenoh`。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：ROS 2 基础（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 14「ROS 2 基础」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`机器人学习中的 ROS 2 完整教程`、`一、ROS 是什么？为什么机器人学习需要 ROS？`、`1.1 ROS 的定义`、`1.2 一个典型的机器人学习系统`、`1.3 机器人学习一定需要 ROS 吗？`、`二、ROS 1 与 ROS 2，以及发行版选择`、`2.1 ROS 1 与 ROS 2 的主要区别`、`2.2 2026 年该选哪个 ROS 版本？`、`三、ROS 2 的核心概念`、`3.1 Node：节点`、`3.2 Topic：发布 / 订阅`、`3.3 Message：消息格式`、`3.4 Service：请求 / 响应`、`3.5 Action：需要进度反馈的长任务`、`3.6 Parameter：节点配置`、`3.7 TF2：机器人坐标系管理`、`3.8 QoS：通信质量配置`、`四、Ubuntu 24.04 安装 ROS 2 Jazzy`、`4.1 检查系统、添加软件源`、`4.2 安装 ROS 2 和开发工具`、`4.3 配置环境并验证`、`4.4 第一个 ROS 通信测试`、`4.5 必须掌握的 ROS 命令`、`五、实操：用 Python 编写机器人学习策略节点`

**讲义核心判断**：
- 实用判断：高吞吐量的仿真训练环路通常不放进 ROS；真实机器人的传感器、状态估计、控制接口、数据记录和部署，则适合使用 ROS 2。

完整推导、公式与案例见课程原文：[ROS 2 基础 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [ROS 2 官方文档](https://docs.ros.org/en/rolling/)
- [MoveIt 2 官方文档](https://moveit.picknik.ai/)
- [ROS 2 Design: Quality of Service](https://design.ros2.org/articles/qos.html)
- [Zenoh 官方文档](https://zenoh.io/docs/)

## 关联技能点

→ `robot-sdk`、`moveit`、`gazebo`、`isaac`、`rt-loop`、`rt-pipeline`
