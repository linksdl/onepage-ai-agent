+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时控制回路"
skill_id = "rt-loop"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 3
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

<!-- merge:rt-loop -->

## 并入：策略-控制接口设计

### 技能概述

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

### 动作空间与映射

策略输出可能是：关节位置目标、关节速度、力矩、末端位姿（6D）、或 delta 动作（相对当前位姿的增量）。接口要把它转成控制器接受的形式（见 `robot-sdk` 的 ros2_control）。**绝对 vs 增量**：增量动作需累加到当前状态，易漂移；绝对动作更稳但要求策略输出完整目标。

训练时动作通常归一化（min-max 或 mean-std），部署要**反归一化**回物理单位：
$$a_{\text{real}}=a_{\min}+\hat a\,(a_{\max}-a_{\min}) \quad \text{或}\quad a_{\text{real}}=\mu+\hat a\,\sigma$$

### 平滑与限幅

**动作分块（action chunking）**：像 ACT/Diffusion Policy 一次输出多步动作（见 `lerobot`），执行时按序取用，减少逐步抖动。**时间平滑**用 EMA 或低通滤波：
$$\bar a_t=\alpha a_t+(1-\alpha)\bar a_{t-1}$$
**轨迹插值**在关键点间平滑过渡。

**安全限幅**必须硬编码（不能只靠模型）：位置/速度/加速度/力矩上下限、关节限位、工作空间边界。超限直接截断或触发急停。

### 控制频率与延迟

策略推理频率（如 10-50Hz）与控制周期（如 1kHz）常不匹配：用**插值/保持**把策略输出铺到控制周期，或控制层跑高频伺服、策略层给低频目标（分层）。延迟（推理耗时、通信）要测并补偿——高频控制下延迟会导致振荡，需时间戳对齐与预测。

### 状态机与安全

接口应是一个状态机：**空闲 → 执行 → 完成/超时/急停 → 回退**。异常时（策略输出 NaN、通信中断、检测到碰撞）要安全降级：停止、保持、或回退到安全位姿。真机必须有硬件急停兜底。

### 代码：平滑与限幅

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

### 面试追问链

- **Q：为什么策略输出不能直接下发？** → 网络输出有抖动/超物理限、频率不匹配，需映射、平滑、限幅保安全。
- **Q：绝对动作和增量动作区别？** → 绝对给完整目标更稳；增量相对当前位姿累加、灵活但易漂移。
- **Q：为什么要反归一化？** → 训练时动作被缩放到 [-1,1] 或均值方差，部署要还原成物理单位。
- **Q：action chunking 为什么能减抖？** → 一次预测多步动作，执行连续片段，减少逐步独立预测的抖动与累积误差。
- **Q：策略频率和控制频率不匹配怎么办？** → 插值/零阶保持把低频目标铺到高频控制，或分层（高频伺服+低频目标）。
- **Q：延迟为什么危险？** → 高频控制里延迟造成相位滞后、振荡甚至失稳，需测量与补偿。
- **Q：为什么要硬限幅？** → 模型可能输出异常大值，软件硬限 + 硬件急停是安全底线。
- **Q：接口状态机为什么重要？** → 明确执行/异常/急停/回退流程，异常时安全降级防损机伤人。

### 推荐学习资源

- [ROS2 控制文档](https://control.ros.org/)
- [MoveIt2 文档](https://moveit.picknik.ai/)
- [ACT 论文（action chunking）](https://arxiv.org/abs/2304.13705)

### 关联技能点

→ `robot-sdk`、`lerobot`、`il`、`ro-control`、`proprio-fusion`、`anomaly-det`
