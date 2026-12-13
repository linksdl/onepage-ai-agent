+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CARLA"
skill_id = "carla"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "CARLA 自动驾驶仿真：服务端/客户端架构、地图与天气、传感器套件、Actor 与自动驾驶Agent、场景批量生成、传感器同步与数据录制，含代码与面试追问链。"
math = false
+++

# CARLA

> **等级**：进阶 ｜ **子领域**：仿真平台 ｜ **技能 ID**：`carla`

## 技能概述

CARLA 是基于 Unreal Engine 的开源自动驾驶仿真器，提供逼真的城市/乡村场景、可配置的天气光照、丰富的传感器（相机/激光雷达/雷达/GNSS/IMU）以及可控的交通流与行人。它解决的核心问题是：**自动驾驶算法不可能只在真实道路training——成本高风险大、长尾场景难复现**。仿真让算法在安全环境中大规模、可重复、可标注地训练和评估。

主线：**架构（Server/Client）→ 世界与地图 → 传感器数据采集 → Actor 控制 → 场景/批生成 → 与真实数据闭环**。

```mermaid
flowchart TD
    A[CARLA Server<br/>Unreal Engine 渲染+物理] <-->|RPC 端口2000| B[Python Client]
    B --> C[World 世界<br/>地图/天气/时间]
    B --> D[Blueprint 库<br/>车辆/行人/传感器]
    D --> E[Sensor 传感器<br/>RGB/Depth/LiDAR/Radar/GNSS]
    E --> F[数据 + 真值<br/>image / pointcloud / bbox]
    B --> G[Actor 控制<br/>vehicle.apply_control]
    G --> H[Autopilot 或 自定义Agent]
    F --> I[感知/端到端训练]
    H --> J[闭环评估 route/collision]
```

## 架构与核心概念

CARLA 采用 **服务端-客户端**架构：Server 是 Unreal Engine 进程负责渲染与物理仿真，Client 通过 Python API（RPC，默认端口 2000）发送指令、读取传感器数据。核心对象：
- **World**：当前世界，管理地图、天气 (`set_weather`)、固定时间步；
- **BlueprintLibrary**：Actor 模板库，生成车辆、行人、传感器；
- **Actor**：世界中的实体（ vehicle/walker/sensor），可 `set_transform`、`apply_control`；
- **Sensor**：挂载到 vehicle 上，注册 `listen(callback)` 异步或 `get_data` 同步取数；
- **Spectator**：观察者相机。

**同步模式**很关键：默认异步（各组件自由跑），做数据采集时用同步模式（`world.tick()` 手动推进 + 传感器 `waiting_for_tick()`），保证多传感器严格时间对齐、帧一致——这对多传感器融合训练至关重要。

## 传感器与真值

CARLA 强大之处在于传感器输出自带**真值标注**：
- `sensor.camera.rgb` / `depth` / `semantic_segmentation`：图像、深度、语义分割；
- `sensor.lidar.ray_cast`：点云（可加 `ray_cast_semantic` 得到逐点语义）；
- `sensor.other.radar` / `gnss` / `imu`：雷达、定位、惯导；
- `sensor.other.collision` / `lane_invasion`：碰撞与压线事件（评估用）。

每帧传感器数据附带 `frame` 编号，且可拿到场景中所有 Actor 的 3D 包围盒（经 `world.get_actors()`），自动生成 2D/3D 检测标注，省去人工标注成本。

## 场景批量生成

大规模训练需要**批量、多样、可复现**的场景生成：
- 用 `carla.Config` 设置地图、天气、交通流密度、种子；
- 随机化生成点（spawn points）、Actor 的颜色/车型、天气组合（雨/雾/夜）、交通行为；
- `carla.Transform` 设定位姿，用随机种子保证可复现；
- 用 **ScenarioRunner** 定义交通场景（切车、行人横穿、前方急刹）做闭环评估；
- 批量导出为数据集（图像 + 点云 + 标注 + 车辆状态），供离线训练。

工程要点：渲染是最贵的一环，批量生成时用多进程、无渲染模式（`--no-rendering`）配合传感器输出，或降低分辨率；注意数据落盘 I/O 与存储成本。

## 代码：采集相机 + 真值

```python
import carla, queue

client = carla.Client("localhost", 2000)
client.set_timeout(10.0)
world = client.get_world()

# 开同步模式，保证多传感器帧对齐
settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

blueprints = world.get_blueprint_library()
ego = world.spawn_actor(blueprints.filter("vehicle.tesla.model3")[0],
                        world.get_map().get_spawn_points()[0])

cam_bp = blueprints.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", "640")
cam_bp.set_attribute("image_size_y", "360")
cam = world.spawn_actor(cam_bp, carla.Transform(carla.Location(1.5, 0, 2)),
                        attach_to=ego)

q = queue.Queue()
cam.listen(q.put)          # 异步回调：每帧把图像放进队列
world.tick()               # 推进一帧
image = q.get()            # image.frame / image.raw_data
print("frame:", image.frame)

cam.destroy(); ego.destroy()
```

## 面试追问链

- **Q：为什么自动驾驶需要仿真？** → 长尾/危险场景难在真实道路复现，仿真安全、可重复、可批量、自带真值。
- **Q：CARLA 同步模式为什么重要？** → 手动 tick 推进，多传感器严格帧对齐，避免异步导致的数据错位。
- **Q：CARLA 相比真实数据的优势与局限？** → 优势是标注免费、场景可控；局限是 sim2real gap（渲染/物理与真实有差异）。
- **Q：如何缩小 sim2real 差距？** → 域随机化（天气/光照/纹理扰动）、更真实渲染、真实数据微调、风格迁移。
- **Q：CARLA 怎么做闭环评估？** → 用 ScenarioRunner 定义路线与事件（碰撞/压线/闯红灯），统计成功率与违规次数。
- **Q：批量生成场景如何提效？** → 多进程、无渲染模式、随机种子可复现、并行落盘、控制分辨率。
- **Q：CARLA 传感器如何与训练管线衔接？** → 导出图像/点云+真值，转成 COCO/KITTI 等格式喂给感知/端到端模型（见 `cv-det`/`e2e-ad`）。
- **Q：CARLA 与真实采集如何配合？** → 仿真预训练 + 真实验证/微调，形成数据闭环，仿真覆盖长尾、真实保证分布一致。

## 推荐学习资源

- [CARLA 官方文档](https://carla.readthedocs.io/)
- [CARLA GitHub](https://github.com/carla-simulator/carla)
- [ScenarioRunner 文档](https://carla-scenariorunner.readthedocs.io/)

## 关联技能点

→ `sensors`（传感器硬件）、`e2e-ad`（端到端驾驶）、`cv-det`（感知）、`ad-safety`（功能安全）、`ad-datasets`（数据集）、`data-aug`（域随机化/数据增强）
