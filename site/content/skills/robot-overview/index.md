+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "机器人学概述"
skill_id = "robot-overview"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "感知-决策-执行闭环、机器人分类、五大子系统与四大坐标系。"
math = false
+++

# 机器人学概述

> **等级**：基础 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`robot-overview`

## 技能概述

机器人系统不是单个算法，而是感知、估计、决策、规划、控制和硬件执行组成的闭环。不同本体（机械臂、轮式底盘、四足、人形、自动驾驶载具）任务不同，但系统骨架高度相似：传感器产生观测，状态估计给出自身与环境状态，决策层选择目标，规划层生成轨迹，控制层把轨迹变成力矩或速度，执行层再改变世界并产生新观测。

主线：**本体与坐标系 → 五大子系统 → 时间尺度分层 → 数据闭环与安全兜底**。

```mermaid
flowchart TD
    A[传感器: 相机/IMU/雷达/编码器] --> B[感知与状态估计]
    B --> C[世界模型 / 地图]
    C --> D[任务决策]
    D --> E[运动规划]
    E --> F[轨迹控制]
    F --> G[执行器与本体]
    G --> H[环境变化]
    H --> A
    B --> I[定位: 自身坐标系]
    C --> J[建图: 世界坐标系]
```

## 机器人分类

| 类型 | 典型自由度 | 核心难点 | 常见应用 |
|---|---:|---|---|
| 机械臂 | 6-7 | 精度、碰撞、抓取 | 装配、搬运、医疗 |
| 轮式移动机器人 | 2-3 | 定位、避障、路径跟踪 | 配送、巡检 |
| 四足机器人 | 12+ | 平衡、接触、地形适应 | 巡检、救援 |
| 人形机器人 | 20-50+ | 全身协调、拟人操作 | 服务、遥操作 |
| 自动驾驶载具 | 车辆动力学 | 安全、预测、规控一体 | 出行、物流 |

## 五大子系统

1. **感知与状态估计**：检测、跟踪、深度估计、定位、建图。
2. **决策与任务规划**：把高层指令拆成可执行子任务。
3. **运动规划**：在约束下生成可行、平滑、安全的轨迹。
4. **控制与执行**：轨迹跟踪、力控、底层伺服、执行器状态监测。
5. **系统工程**：通信中间件、时间同步、日志、诊断、安全监控。

系统闭环的关键是状态一致性：每个模块都应对"当前状态是什么"有共同理解，否则规划和控制会基于不同世界假设。

## 四大坐标系

- **世界系（World / Map）**：全局固定参考。
- **基体系（Base）**：机器人本体中心，随机器人运动。
- **连杆系（Link / Joint）**：附着在具体关节或连杆上。
- **工具系（Tool / Camera / Sensor）**：末端执行器或传感器坐标系。

坐标变换常用齐次矩阵 $T_{ab}$ 表示，从 b 系到 a 系的点和速度都依赖同一套变换约定。混乱的坐标约定是机器人系统 bug 的高发来源。

## 代码骨架：最小系统循环

```python
def robot_loop(robot):
    while not robot.shutdown:
        obs = robot.sense()
        state = robot.estimate(obs)
        goal = robot.decide(state)
        traj = robot.plan(state, goal)
        cmd = robot.control(state, traj)
        robot.safety_filter(cmd, state)
        robot.execute(cmd)
        robot.log(state, traj, cmd)
```

工程要点：
- 高层决策频率低，底层控制频率高，二者必须用时间尺度分层解耦。
- 安全过滤器必须独立于决策模块存在。
- 所有模块都需要时间戳，延迟比算法精度更容易导致事故。
- 日志与回放系统是调试闭环的的基础设施。

## 对比表

| 视角 | 关注点 | 典型问题 |
|---|---|---|
| 算法视角 | 单模块最优 | 传感器噪声、规划约束 |
| 系统视角 | 模块间一致性 | 坐标系混乱、延迟、状态不同步 |
| 数据视角 | 反馈闭环 | 数据偏差、长尾场景、回放缺失 |
| 安全视角 | 失效兜底 | 感知错误、执行器故障、降级策略 |

## 面试追问链

- **Q：为什么机器人是闭环系统？** → 执行会改变环境，新观测必须重新进入估计与决策，形成感知-行动循环。
- **Q：五大子系统中哪个最容易出系统性问题？** → 系统工程。坐标约定、时间同步和通信延迟经常被单模块测试忽略。
- **Q：为什么要有独立安全过滤层？** → 决策或规划模块可能产生不安全指令，安全层在最后一道关口做硬约束。
- **Q：不同本体能共用同一框架吗？** → 能共用骨架，但状态空间、约束和频率分层不同。
- **Q：坐标系约定为什么重要？** → 变换方向或旋转顺序错误会导致"看起来对、实际错"的隐蔽 bug。
- **Q：如何设计可调试的机器人系统？** → 统一时间戳、结构化日志、可视化状态、录制回放与分级降级策略。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：具身 Agent：统一机器人架构（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 22「具身 Agent：统一机器人架构」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`具身智能 Agent（三）：具身 Agent：统一机器人架构`、`Part III. 具身 Agent：统一机器人架构`、`21. 从 General Agent 到 Embodied Agent`、`把已经学会的 Agent 模块换成机器人版本`、`与 VLA 的关系`、`22. 统一的 Embodied Agent Harness`、`如何理解 HexaShell 的设计动机？`、`23. Episode、Session 与 Robot API`、`一条具身 Episode 的开始与结束`、`任务协议`、`高层回合与底层控制步`、`24. CodeAct 与机器人代码运行时`、`从 robot.goto() 到环境反馈，逐层追踪`、`通用 Robot API`、`一次真实执行链的抽象`、`25. 视觉感知与 Spatial Grounding`、`把“看见一个物体”和“知道怎么移动”分开`、`26. 三维几何与 Perception Tools`、`反投影公式为什么这样写？`、`27. Motion Planning、IK 与底层控制`、`为什么高层 Agent 不应该代替 Controller？`、`从目标位姿到轨迹`、`28. Robot Adapter 与跨本体迁移`、`一套上层 API，多个底层实现`

完整推导、公式与案例见课程原文：[具身 Agent：统一机器人架构 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [ROS 2 官方文档](https://docs.ros.org/en/rolling/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Probabilistic Robotics](http://www.probabilistic-robotics.org/)

## 关联技能点

→ `robot-sdk`、`ros2`、`coord`、`kinematics`、`ro-kin`、`ro-dyn`
