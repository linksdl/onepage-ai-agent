+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实时感知规划流水线"
skill_id = "rt-pipeline"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "车端 pipeline 延迟预算、多任务调度、时间同步与端到端可观测性。"
math = false
+++

# 实时感知规划流水线

> **等级**：高阶 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`rt-pipeline`

## 技能概述

实时流水线关注"从传感器采集到控制执行"这条路径能否在确定预算内完成。车端 pipeline 通常由感知、预测、定位、规划、控制多阶段组成，任一阶段超时或队列积压都会让系统基于过时世界状态决策。核心工作是拆分延迟预算、设置优先级与背压策略、统一时间基准、监控端到端 p99，并对超时做可验证的降级。

主线：**采集时间戳 → 阶段预算 → 调度与零拷贝 → 背压降级 → 端到端度量**。

```mermaid
flowchart TD
    A[相机/雷达/IMU] --> B[时间同步与预处理]
    B --> C[感知: 检测/跟踪/分割]
    C --> D[融合与状态估计]
    D --> E[预测]
    E --> F[规划]
    F --> G[控制]
    G --> H[执行器]
    B --> I[延迟监控]
    C --> I
    D --> I
    E --> I
    F --> I
    I --> J{超预算?}
    J -->|是| K[丢帧/降级/保守策略]
    J -->|否| H
```

## 延迟预算

以 100ms 端到端预算为例：

| 阶段 | 预算 | 关键风险 |
|---|---:|---|
| 采集与同步 | 5ms | 传感器时钟漂移 |
| 预处理/搬运 | 10ms | 拷贝与格式转换 |
| 感知推理 | 35ms | GPU 抖动、batch 变化 |
| 融合/跟踪 | 10ms | 多源时间对齐 |
| 预测与规划 | 20ms | 搜索耗时不稳定 |
| 控制输出 | 5ms | 抖动导致跟踪误差 |
| 余量 | 15ms | 留给异常与重试 |

预算不是平均值承诺，而是 deadline。需要监控每阶段 p50/p95/p99 与 deadline miss 率。

## 核心机制

### 1. 时间同步

- 统一 master clock，记录 sensor timestamp 与 receive timestamp。
- 用硬件触发/时间戳减少采集端不确定。
- 对齐多模态数据时按采集时间而非到达时间。
- 对延迟数据使用状态预测或缓冲区重放。

### 2. 多任务调度

- 周期任务用固定优先级或 rate-monotonic。
- 偶发任务用 EDF 时需清晰的最坏执行时间估计。
- GPU 推理流与 CPU 后处理要解耦，避免互相阻塞。
- 控制线程独占核心，避免与日志/可视化竞争。

### 3. 背压与降级

当队列积压：
- 丢最旧 sensor frame，而不是让延迟无限增长。
- 降低非关键检测类别或分辨率。
- 降低规划搜索广度，保留安全约束。
- 进入保守驾驶/低速/停车策略。

### 4. 零拷贝与可观测性

- 共享内存、引用计数 buffer 减少图像搬运。
- 结构化 trace span 标记每阶段开始/结束。
- 在线火焰图与离线 trace 结合定位长尾。
- 每次降级都要记录原因、触发条件和恢复时间。

## 代码骨架：有界队列与超时降级

```python
class LatestQueue:
    def __init__(self, maxsize=3):
        self.q = deque(maxlen=maxsize)

    def push(self, item):
        self.q.append((time.monotonic(), item))

    def pop_fresh(self, max_age=0.1):
        while self.q:
            ts, item = self.q.popleft()
            if time.monotonic() - ts <= max_age:
                return item
        return None

def planning_stage(q):
    frame = q.pop_fresh(max_age=0.05)
    if frame is None:
        return conservative_plan()
    return planner.plan(frame)
```

工程要点：
- `deque(maxlen=...)` 的语义是自动丢旧，适合软实时数据流。
- 安全相关路径不能因队列空而阻塞等待。
- 降级策略必须由安全评审定义，不能由单个算法临时决定。
- 端到端 trace id 需要从采集贯穿到控制输出。

## 对比表

| 策略 | 作用 | 代价 |
|---|---|---|
| 零拷贝 | 降低搬运开销 | 生命周期管理复杂 |
| 固定优先级 | 可分析性强 | 灵活性差 |
| 动态批处理 | 提升吞吐 | 延迟抖动变大 |
| 丢旧帧 | 保持状态新鲜 | 信息损失 |
| 冗余计算 | 抗单点超时 | 资源成本增加 |

## 面试追问链

- **Q：为什么平均延迟达标但系统仍不安全？** → p99/p999 长尾和 deadline miss 才是风险来源。
- **Q：为什么按到达时间对齐数据不对？** → 到达时间包含传输与排队延迟，应统一使用采集时间戳。
- **Q：队列越长越好吗？** → 不是。无界队列会累积延迟，实时系统需要明确丢弃策略。
- **Q：如何定位长尾？** → 分阶段 trace、硬件计数器、GPU profile 和日志关联。
- **Q：降级策略如何设计？** → 按安全等级定义可降级模块，安全约束永远不降级。
- **Q：端到端可观测性需要哪些字段？** → trace id、采集时间、阶段耗时、队列长度、降级原因、策略版本和执行反馈。

## 推荐学习资源

- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [Apollo 开源自动驾驶平台](https://apollo.auto/)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [ROS 2 官方文档](https://docs.ros.org/en/rolling/)

## 关联技能点

→ `rt-loop`、`ros2`、`latency-tuning`、`edge-infer`、`observability`、`ad-percep-lib`、`traj-pred`、`planning`、`ad-control`、`eval-protocol`
