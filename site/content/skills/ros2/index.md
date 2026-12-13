+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ROS2"
skill_id = "ros2"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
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
## 课程精讲整合：ROS 2 基础（整合自《具身智能基础》主题 14，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 14「ROS 2 基础」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

### 1.1 ROS 的定义
- ROS（Robot Operating System）虽然叫“机器人操作系统”，但并不是 Ubuntu、Windows 这样的传统操作系统。它是机器人软件开发框架及其生态系统，核心作用是让机器人中的不同软件模块通信、共享数据并协作运行。
- 一套机器人通常包含相机、机械臂、物体位姿估计器、神经网络策略和底层控制器。它们可能用不同语言开发、运行在不同进程中，甚至分布在不同计算机上。ROS 通过统一的消息、通信和工具链连接这些组件。

### 1.2 一个典型的机器人学习系统
- **结论：ROS 负责“集成与通信”，学习框架负责“训练与推理”，控制器负责“执行”。** 三者互补，而非相互替代。

### 1.3 机器人学习一定需要 ROS 吗？
- **实用判断**：高吞吐量的仿真训练环路通常不放进 ROS；真实机器人的传感器、状态估计、控制接口、数据记录和部署，则适合使用 ROS 2。

### 2.1 ROS 1 与 ROS 2 的主要区别
- ROS 1 是早期生态，ROS 2 面向现代机器人系统重新设计，在分布式发现、QoS、生命周期管理、跨平台和实时控制集成方面提供了更完整的基础设施。
- 需要澄清：ROS 2 并非所有情况下都“自动实时”；它提供有利于实时系统集成的机制，真正的确定性仍取决于操作系统、控制线程、驱动和部署设计。

### 2.2 2026 年该选哪个 ROS 版本？
- 截至 **2026 年 10 月**，ROS 2 **Lyrical Luth** 已于 2026 年 5 月 22 日发布；但应当按当前 Ubuntu 系统和机器人驱动的兼容性选型。
- **本教程使用 Ubuntu 24.04 + ROS 2 Jazzy。** 如果厂商驱动只支持指定发行版，必须优先核对驱动兼容性。

### 3.1 Node：节点
- Node 是 ROS 的基本计算单元，可以理解为一个独立的软件功能模块。节点并不必然等于独立进程；多个节点也可以被组合在同一进程中。

### 3.2 Topic：发布 / 订阅
- **Topic 的核心用途就是在感知、Observation 构建、Policy 和控制器之间传输数据。** 实际 Topic 名取决于驱动及命名空间。

### 3.3 Message：消息格式
- **不要只凭数组下标假定不同设备的关节顺序一致。**

### 3.4 Service：请求 / 响应
- 典型操作有机器人 Reset、查询设备信息、切换控制模式、开始标定。Service 类似远程函数调用，但网络与服务端执行仍可能失败或超时。

### 3.5 Action：需要进度反馈的长任务
- Action 适合“提交任务 → 反馈进度 → 返回最终结果”的过程，例如执行机械臂轨迹、导航到指定位置、完成抓取技能。Action 支持取消目标。
- 对于 50 Hz 之类的周期性闭环动作指令，通常采用 Topic 或直接进程内接口，而不是每个周期都新建一个 Action。

### 3.7 TF2：机器人坐标系管理
- **坐标变换：** `T(B,O) = T(B,C) × T(C,O)`
- 这里 `B` 表示机器人基座，`C` 表示相机，`O` 表示物体。TF2 允许查询相应坐标系之间、相应时间戳上的变换关系。
- **关键注意：TF2 本身不负责相机标定。** 必须通过 URDF、手眼标定、外参测量等获得正确的 `T(B,C)`，然后 TF2 才能维护与使用这一关系。Tron2 头部相机、腕部相机、yaw/pitch 关节中心都涉及这一问题。

### 3.8 QoS：通信质量配置
- 传感器图像经常使用 `Best Effort`，避免追传过时帧；一些关键状态或控制指令可能使用 `Reliable`，但仍需避免旧指令积压。发布者和订阅者的 QoS 不兼容时，可能出现 Topic 存在却收不到数据的现象。

### 四、Ubuntu 24.04 安装 ROS 2 Jazzy
- 下面是基于官方 **Jazzy Ubuntu deb 包安装文档**的示例。安装命令需要联网、管理员权限，建议先确认机器尚未安装冲突的 ROS 发行版。

### 4.5 必须掌握的 ROS 命令
- 以上节点、Topic 和 frame 名均为示例。真机调试时，优先掌握 `ros2 topic list`、`echo`、`hz`、`info -v`，以确认消息内容、频率与 QoS。

### An illustrative mapping, not a trained RL policy
- 这个演示策略为 `a_t = 0.5 q_t`，展示如何从 Observation 到 Action，不是安全的机器人控制策略。`Float64MultiArray` 也只用于快速演示；真实设备必须定义关节顺序、动作模式、单位、限位及命令超时处理。

### 5.7 替换成 PPO / SAC 网络推理
- 实际部署需要加载权重、构造正确 Observation、归一化、关节顺序映射、Action Scaling、处理设备和 dtype、限幅以及失败回退。
- 50 Hz 仅为示例，真实频率由模型推理时间、设备能力和任务决定。接收回调中无条件执行推理，可能引起频率漂移、消息积压和延迟。

### 6.2 什么是 rosbag2？
- rosbag2 是 ROS 2 的消息记录与回放工具。它可以保存 Topic 消息及相关元数据，常见后端包括 SQLite3 和 MCAP。rosbag2 尤其适合重现数据采集过程，排查传感器和算法问题。

### 6.3 记录与回放数据
- **安全提示**：回放 rosbag 可能重新发布原有控制命令。带有真实机械臂的系统应隔离控制 Topic 或断开执行通道，避免无意运动。

### 6.5 多频率同步与数据集转换
- 需要选择参考时间轴，对状态插值、对图像选择对应帧或按具体策略进行时序堆叠。**不能只根据消息到达顺序进行同步；应优先使用有意义的消息时间戳，并考虑硬件时钟偏差。**

### 7.2 URDF 与 TF2 的关系
- **URDF 是结构描述；TF2 是带时间关系的坐标变换系统。**
- 在 Tron2 项目中，这一流程适合检查机械臂末端、头部相机及腕部相机的位置关系。URDF 外参错误不会被 TF2 自动修复。

### 7.3 RViz 2：可视化工具
- RViz 能显示 Robot Model、TF、相机图像、点云、关节状态、姿态标记和运动轨迹。对于 FoundationPose 结果，可以同时检查物体 Pose 与机器人基座的相对关系。

### 7.4 ros2_control：连接高层命令与硬件
- Hardware Interface 将读写硬件能力映射为控制框架接口；Controller 则执行轨迹、位置、速度或其他控制逻辑。
- **重要：安装 ros2_control 本身不代表已经具备 Tron2 的硬件适配。** 必须找到兼容 Hardware Interface，或基于厂商 SDK 编写适配器。也可以在不使用 ros2_control 的情况下封装独立 ROS 2 驱动节点。

### 8.1 仿真训练通常不需要 ROS
- 上面是概念示意，不对应所有 Gymnasium / Isaac Lab 版本的真实返回签名。大量并行环境需要高吞吐量，因此通常不把每个仿真步都转换为 ROS Topic。

### 8.4 控制频率与延迟
- Python 的 ROS 2 节点不是天然硬实时系统。为减少延迟与提高稳定性，可分离 GPU 推理与伺服控制，使用 C++ / 实时线程完成关键控制，防止控制线程阻塞，并设置命令超时、限位和急停。

### 九、Tron2 项目架构
- 任务：**机器人从桌面拿起螺丝刀，移动到指定位置，完成旋转。** 系统包含 Tron2、头部 RGB-D、腕部 RGB、FoundationPose 和 PPO/SAC 策略。

### 9.2 推荐 Workspace 组织
- 这是建议的工程目录，不代表厂商提供同名官方 Package。如果厂商只提供 Python/C++ SDK，可以编写 ROS Wrapper 转换为统一的消息接口。

### 9.4 FoundationPose 的 ROS 接入
- 位姿估计模块可以独立于控制器开发，只需保证输出的 PoseStamped 时间戳与 frame_id 准确，必要时考虑遮挡、估计丢失后的重置与时间滤波。

### 10.1 ROS 2 与 Conda 的关系
- 机器人学习经常在 Conda 环境中使用 PyTorch、CUDA、Isaac Lab 和 RL 框架；而通过 apt 安装的 `rclpy` 通常面向 Ubuntu 系统 Python。直接在任意 Conda 环境里 `import rclpy` 可能遇到 ABI 或动态库问题。

### 10.2 与真实机器人相关的安全边界
- 学习策略的输出不是可直接信任的底层电机命令。真实系统至少需要：关节限位、速度与加速度约束、命令超时、停止与急停、通信失联回退，以及在初始调试时从低速、无负载、无接触场景开始。ROS 本身不会替代这些安全机制。

### 十一、推荐学习路线
- 对于已经有机器人学习、控制和 Python 基础的研究者，不必从 ROS 的每个组件入手，应围绕 **数据采集 → 策略部署 → 可复现实验** 逐步学习。

完整推导、公式与配套实验见课程原文：[ROS 2 基础 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [ROS 2 官方文档](https://docs.ros.org/en/rolling/)
- [MoveIt 2 官方文档](https://moveit.picknik.ai/)
- [ROS 2 Design: Quality of Service](https://design.ros2.org/articles/qos.html)
- [Zenoh 官方文档](https://zenoh.io/docs/)

## 关联技能点

→ `robot-sdk`、`moveit`、`gazebo`、`isaac`、`rt-loop`、`rt-pipeline`
