+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CARLA"
skill_id = "carla"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "自动驾驶仿真、传感器与场景批量生成"
math = false
source = "sources/content/skills/carla.md"
+++

# CARLA

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`carla`

## 技能概述

自动驾驶仿真、传感器与场景批量生成

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/03-规划控制与预测 | introduction.ipynb | IPYNB |
| AutoDrive/03-规划控制与预测 | requirements.txt | TXT |
| AutoDrive/05-仿真开发 | Carla-Autoware联合仿真实战（视频+答疑）.pdf | PDF |
| AutoDrive/05-仿真开发 | 国内首个面向工业级的Carla仿真项目小班课（视频+答疑）.pdf | PDF |
| Learning/03-规划控制与预测 | introduction.ipynb | IPYNB |
| Learning/03-规划控制与预测 | requirements.txt | TXT |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Carla-Autoware联合仿真实战（视频+答疑）
- 国内⾸个⾯向⼯业级的⾃动驾驶仿真教程！
- 基于Carla-Autoware框架开发
- 随着⾃动驾驶技术的不断发展，研发技术⼈员开始⾯对⼀系列复杂挑战，特别是在确保系统安全性、处理复杂交
- 这些挑战中，尤其突出的是所谓的“⻓尾问题”，即那些在实际道路测试中难以
- 这些问题暴露了实⻋测试的局限性，如成本⾼昂、效率低下、⽆法全⾯覆盖所有潜
- 因此，越来越多的研发⼈员开始注重⾃动驾驶仿真技术。
- 通过在控制的虚拟环境中模拟⻓尾场景，
- 仿真技术不仅可以提供更全⾯的测试覆盖率，还能在安全的环境中加速算法的开发和验证，从⽽有效提⾼⾃动驾
- 然⽽搭建⼀套⾃动驾驶闭环仿真测试系统是⼀项复杂⽽全⾯的⼯程任务。
- 传感器建模与感知、⻋辆动⼒学的理解，还需要掌握算法与仿真平台之间的中间件、仿真引擎以及前端开发技
- 更重要的是，开发⼈员需要具备灵活的问题解决能⼒，能够在必要时通过开源算法弥补系统中的不⾜，确保
- 例如，如果被测对象仅是⾃动驾驶功能框架中的⼀部分，开发⼈员应能利⽤开源算法补全
- 因此，⽆⼈驾驶仿真评测开发⼈员需要具备⼴泛的技术知识，虽然不必精通每⼀种算法，
- 这种综合性的技术理解和应⽤能⼒，是进⼊这⼀领域的关键。
- 在探讨这⼀话题时，可能我们会感到很棘⼿。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/CHANGELOG.md`（sha `47c0c8ad2108`）· CARLA-ROS-Bridge 0.9.10.1

*   Support noetic and python 3
*   Have all sensor types in sensors.json
*   Update ad-demo rviz config to visualize more sensor types
*   Remove CarlaRadarMeasurement message publishing (radar data is published as PointCloud2 only)
*   Remove sensors.json from carla_ad_demo. Use example from carla_ego_vehicle instead
*   Add radar PointCloud2 publisher
*   Add DVS camera sensor
*   Fix rgb camera attributes
*   Add intensity value to point cloud message
*   Fixed wrong TF for ego_vehicle
*   Improve version check
*   Fix cleanup
*   Rework tf frame names
*   ObjectSensor: Fix object twist
*   Support loading OpenDRIVE map
*   Traffic Lights: Only publish to /carla/traffic_lights on change
*   Traffic Lights: Publish /carla/traffic_lights_info, containing the location and the trigger volume
*   Added ROS Parameter to set the CARLA client timeout value for all nodes consistently

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/CHANGELOG.md`（sha `47c0c8ad2108`）· CARLA-ROS-Bridge 0.9.6

*   remove launchfile check from rqt_carla_control
*   Add roslaunch check to all nodes
*   support kinetic and melodic
*   added possibility to connect to an existing ego vehicle
*   support different ego vehicle rolenames in pclrecorder
*   publish odometry for all traffic participants
*   support drawing markers in CARLA
*   replace /carla/map (msg: CarlaMapInfo) by /carla/world_info (msg: CarlaWorldInfo)
*   added option to reload the CARLA world
*   added node to spawn infrastructure sensors
*   rename /carla/vehicle_marker to /carla/marker (and include walkers)
*   support walkers
*   create rqt plugin to control synchronous mode
*   support synchronous mode
*   publish CarlaStatus
*   remove global_id mapping
*   publish /carla/actor_list
*   carla_ego_vehicle: support sensor_tick within camera/lidar definition
*   support twist_cmd to set velocity of ego vehicle (without respecting the vehicle constraints)

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/docs/carla_ad_agent.md`（sha `79fc4f977139`）· Subscriptions

| Topic | Type | Description |
|-------|------|-------------|
| `/carla/<ROLE NAME>/vehicle_info` | [carla_msgs/CarlaEgoVehicleInfo](ros_msgs.md#carlaegovehicleinfomsg) | Identify the CARLA actor id of the ego vehicle |
| `/carla/traffic_lights/status` | [carla_msgs/CarlaTrafficLightStatusList](ros_msgs.md#carlatrafficlightstatuslistmsg) | Get the current state of the traffic lights |
| `/carla/traffic_lights/info` | [carla_msgs/CarlaTrafficLightInfoList](ros_msgs.md#carlatrafficlightinfolistmsg) | Get info about traffic lights |

<br>

### 来源：`AutoDrive/03-规划控制与预测/深蓝学院-规划控制实战-ok/第二章：车辆纵向控制/Project1 PID ROS2/carla-ros-bridge/src/ros-bridge/docs/carla_ad_demo.md`（sha `c582c8d72803`）· Random route

To start a demo where the ego vehicle follows a randomly generated route, run the following command after you have started a CARLA server:

```sh
# ROS 1
roslaunch carla_ad_demo carla_ad_demo.launch

# ROS 2
ros2 launch carla_ad_demo carla_ad_demo.launch.py
```

You can also spawn additional vehicles or pedestrians by executing the following command in another terminal:

```sh
cd <CARLA_PATH>/PythonAPI/examples/

python3 spawn_npc.py
```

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

