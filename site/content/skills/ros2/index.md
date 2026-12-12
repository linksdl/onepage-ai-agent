+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ROS2"
skill_id = "ros2"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "机器人中间件：话题/服务/动作、DDS、生命周期节点、Action 取消终态语义（取消确认≠已停止）、Zenoh 互联两路径（DDS 桥接 vs rmw_zenoh）"
math = false
source = "sources/content/skills/ros2.md"
+++

# ROS2

> **等级**：基础 ｜ **子领域**：系统与部署 ｜ **技能 ID**：`ros2`

## 技能概述

机器人中间件：话题/服务/动作、DDS、生命周期节点、Action 取消终态语义（取消确认≠已停止）、Zenoh 互联两路径（DDS 桥接 vs rmw_zenoh）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | ROS2Learn.pdf | PDF |
| AutoDrive/03-规划控制与预测 | introduction.ipynb | IPYNB |
| AutoDrive/03-规划控制与预测 | requirements.txt | TXT |
| Learning/03-规划控制与预测 | introduction.ipynb | IPYNB |
| Learning/03-规划控制与预测 | requirements.txt | TXT |
| AI Basics/动手学计算机视觉 | 15-action-recognition.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition-checkpoint.ipynb | IPYNB |
| LLMs/llm-cookbook | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Robot Operating System 2 (ROS 2).
- As introduced by Zamalloa et al.
- Kronecker-Factored Trust Region (ACKTR).
- In the evaluation of Wu et.
- The approach of Tobin et.
- Robotic Arm (MARA) robot1.
- We will denote the current time step by k.
- Table I: Summary of the terms used within the article.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/docs/carla_ad_demo.md`（sha `c582c8d72803`）· Scenario execution

To execute the demo with a predefined scenario, run the following command after you have started a CARLA server:

```sh
# ROS1
roslaunch carla_ad_demo carla_ad_demo_with_scenario.launch

# ROS2
ros2 launch carla_ad_demo carla_ad_demo_with_scenario.launch.py
```

Select the example scenario "FollowLeadingVehicle" within the RVIZ Carla Plugin and press "Execute". The ego vehicle gets repositioned and the scenario is processed.

```launch
  <node pkg="rostopic" type="rostopic" name="publish_scenarios"
    args="pub /carla/available_scenarios carla_ros_scenario_runner_types/CarlaScenarioList '{ 'scenarios':
      [
        {
          'name': 'FollowLeadingVehicle',
          'scenario_file': '$(find carla_ad_demo)/config/FollowLeadingVehicle.xosc'
        }
      ]
    }' -l"/>
```

---

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/CHANGELOG.md`（sha `47c0c8ad2108`）· CARLA-ROS-Bridge 0.9.11

*   Added static markers for carla environment objects.
*   Added hybrid ROS1/ROS2 bridge.
*   Added passive mode. Wordl configuration and ticking are performed by other clients.
*   Support spawning of pseudo-actors through service
*   Use new spawning service to combine carla_infrastructure and carla_ego_vehicle into carla_spawn_objects
*   Reworked ROS topics
*   rework tf in sync mode to represent attachment of sensors to a vehicle
*   Updated debian packaging pipeline

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/44-1Project5：策略部署与摩擦补偿.pdf`（sha `b7b8fe4a6bb3`）· 第11页

xfrc_applied  MuJoCo外⼒接⼝，⽤于向机体施加推⼒/⼒矩
11扩展思考
完成基础实验后，可思考以下问题：
1. MATRiX平台部署：如果将本项⽬的控制器通过ROS2连接到MATRiX，⼯作流如何？（提⽰：
MATRiX发布 /matrix/joint_states ，订阅⼒矩指令，物理由MATRiX内置MuJoCo引擎驱
动）
2. ⾃适应补偿：固定前馈假设摩擦不变。如果摩擦随温度/磨损变化，能否设计在线⾃适应算法？
3. 端到端vs模块化：是否可以在训练时直接随机化 frictionloss （在DR中加⼊关节摩擦随机
化），让策略⾃⾝学会处理摩擦，从⽽省去辨识和前馈？
4. 补偿精度与模型复杂度：简单Coulomb+Viscous模型能解释多少⽐例的摩擦效应？更复杂的模型
（LuGre,神经⽹络）是否值得？

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第8章 实机部署与案例分析/50-1第8章 实机部署与案例分析-课件.pdf`（sha `e55619af3ac8`）· 第15页

基础设施：MATRiX 联合仿真平台
引擎 职责
MuJoCo 高 精 度 接 触 动 力 学 → 运 动 策 略
（sim2sim 可迁移）
UE5 影视级渲染 → RGB/深度/LiDAR 感知数
据
ZENOH 兼容原生 ROS2，仿真话题与真机同构
场景库
内置城市/野外/仓库/森林/月球/火星，支持按需下载与
UGC 建造——可快速搭出与赛道近似的地形。
为什么双引擎必需
冠军系统同时依赖运动（MuJoCo 强）与感
知（UE5 强）：
· 只有物理引擎 → YOLO/AprilTag 无法有
意义地测试
· 只有渲染引擎 → RL 学到的接触行为失真
一套平台喂饱两条管线。
开源：github.com/zsibot/matrix
深度融合 MuJoCo 物理＋ UE5 渲染。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第8章 实机部署与案例分析/50-1第8章 实机部署与案例分析-课件.pdf`（sha `e55619af3ac8`）· 第18页

可迁移的部分：整条方法论主线
课程能力 四足形态 人形（几乎直接复用）
浮动基座动力学 12 DoF 四腿 同一 SE(3) 浮动基＋更多 DoF
系统辨识 关节摩擦/转子惯量 同框架，参数更多、耦合更强
PPO ＋并行训练 MJX 数千环境 同算法、同基础设施
DR ＋课程＋地形 高度场随机化 同思想，课程更长
Sim-to-Real 前馈＋在线辨识＋安全 同接口，安全阈值更严
导航系统集成 /cmd_vel 速度解耦 同分层，升级为全身运动接口
可复用的不是策略权重，而是基础设施
真正高价值的是：验证过的辨识流程、稳定的训练管线、成熟的 DR ＋课程配方、打通的部署接口、以
ZENOH/ROS2 统一的系统集成骨架。把四足经验迁到人形，等于把” 从零搭一套具身研发体系” 的成本降低
一个数量级。

