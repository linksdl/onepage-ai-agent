+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时控制回路"
skill_id = "rt-loop"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "高频控制器与低频策略分层、时间尺度解耦、本地保护时延与决策时延分离。"
math = false
+++

# 实时控制回路

> **等级**：高阶 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`rt-loop`

## 技能概述

机器人系统必须由不同频率的回路组成：高层策略/规划按事件或低频运行，控制器以几十到几百赫兹跟踪轨迹，底层伺服在千赫兹级完成电流/力矩闭环。关键设计原则是：**本地保护绝不等待上层决策**。安全刹车、限位保护、看门狗和低层稳定控制必须在本地以最短路径执行，否则一次网络抖动或模型推理超时就可能造成事故。

主线：**时间尺度分层 → 低延迟观测入环 → 本地保护优先 → 决策与保护时延分离**。

```mermaid
flowchart TD
    A[事件级任务规划 1-10Hz] --> B[轨迹/行为决策 10-50Hz]
    B --> C[控制器 20-100Hz]
    C --> D[伺服回路 1000Hz+]
    D --> E[执行器]
    E --> F[传感器/编码器]
    F --> G[状态估计]
    G --> C
    F --> H[本地安全监控]
    H -->|立即介入| D
    H -->|上报| A
```

## 时间尺度

| 层级 | 典型频率 | 职责 | 超时后果 |
|---|---:|---|---|
| 任务规划 | 事件触发 / 1-10Hz | 目标拆解、任务切换 | 任务停滞 |
| 行为决策 | 10-50Hz |  trajectory 选择 | 行为过时 |
| 控制 | 20-100Hz | 轨迹跟踪、MPC/PID | 跟踪误差扩大 |
| 伺服 | 500-5000Hz | 电流/位置/力矩环 | 不稳定或损坏硬件 |
| 安全保护 | 独立硬实时 | 急停、限位、碰撞停机 | 事故 |

## 核心机制

### 1. 决策时延与保护时延分离

决策允许慢：大模型规划、VLA 推理、全局路径搜索都可在百毫秒级运行。保护必须快：一旦检测到越界、碰撞风险或通信丢失，底层控制器应立即进入安全状态，不等上层确认。

实现手段：
- 安全监控运行在独立线程/独立 MCU。
- 控制指令带 timestamp 与 sequence number，过期指令直接丢弃。
- watchdog 超时触发 hold/brake，而不是继续跟踪旧目标。
- 安全状态恢复必须由显式握手完成。

### 2. 低延迟观测入环

观测到动作的延迟包括采集、传输、预处理、推理、序列化和执行。优化原则：
- 时间戳统一，避免使用到达时间替代采集时间。
- 必要时用状态预测补偿延迟。
- 高频反馈信号（编码器、IMU）走最短路径。
- 大模型输出只作为目标/先验，不直接进入高频伺服环。

### 3. 调度与抖动

平均延迟低不代表实时。必须关注 p99/p999 延迟和抖动：
- 使用优先级调度与 CPU 隔离。
- 避免在控制线程分配内存或打日志。
- 队列长度有界，超限时丢旧帧。
- 对超时执行降级而非阻塞等待。

## 代码骨架：双回路与看门狗

```python
def control_loop(state, cmd_queue):
    while True:
        cmd = cmd_queue.latest()
        if cmd is None or cmd.age_ms() > 100:
            cmd = safe_hold_command()

        torque = low_level_controller(state, cmd)
        if safety_monitor.violation(state, torque):
            torque = safety_monitor.emergency_action(state)

        send_torque(torque)
        sleep_until_next(period=0.01)

def policy_loop(state, target_queue):
    while True:
        state_snapshot = state.latest()
        cmd = policy.infer(state_snapshot)
        target_queue.push(cmd)
```

工程要点：
- `latest()` 语义比 FIFO 更适合控制指令队列。
- 安全动作必须由本地规则生成，不依赖模型推理。
- 策略和控制之间用带时间戳的接口解耦。
- 所有超时都要有明确降级行为。

## 对比表

| 架构 | 优点 | 风险 |
|---|---|---|
| 单一大循环 | 简单 | 任一慢模块拖垮全局 |
| 多层频率回路 | 稳定、可分析 | 接口与时间戳复杂 |
| 事件驱动 + 本地守护 | 资源高效 | 可观测性要求高 |
| 全云端闭环 | 算力集中 | 网络延迟不可接受 |

## 面试追问链

- **Q：为什么大模型不应直接进伺服环？** → 大模型推理延迟高且抖动大，伺服需要确定性的低延迟反馈。
- **Q：cancel/停止命令为什么要确认执行器状态？** → 控制层收到命令不等于本体已停，必须以编码器/力矩反馈验证。
- **Q：如何衡量实时性？** → 看 deadline miss 率和 p99/p999 延迟，而不是平均延迟。
- **Q：过期指令应排队还是丢弃？** → 控制场景通常丢弃旧帧、使用最新帧，避免延迟累积。
- **Q：本地保护为什么不能等上层？** → 上层可能因网络、推理或调度失败而延迟，保护必须在最近执行端闭环。
- **Q：如何设计安全恢复？** → 明确状态机、人工确认、传感器一致性检查与分级恢复，不允许自动无监督复位。

## 推荐学习资源

- [ROS 2 官方文档](https://docs.ros.org/en/rolling/)
- [MoveIt 2 官方文档](https://moveit.picknik.ai/)
- [ROS 2 Control 官方文档](https://control.ros.org/)
- [Real-Time Systems 相关课程资料](https://www.cs.cmu.edu/~410/)

## 关联技能点

→ `ros2`、`rt-pipeline`、`robot-overview`、`ro-control`、`safety-layer`、`latency-tuning`

