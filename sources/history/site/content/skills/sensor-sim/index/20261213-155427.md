+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "传感器仿真"
skill_id = "sensor-sim"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "传感器仿真：相机-LiDAR 联合生成、多视角同步、噪声模型与时间偏移建模。"
math = true
+++

# 传感器仿真

> **等级**：进阶 ｜ **子领域**：数字孪生与仿真 ｜ **技能 ID**：`sensor-sim`

## 技能概述

传感器仿真不是"渲染一张好看的图"，而是生成与真实传感器具有相同几何、噪声、时间特性和失效模式的观测。相机需要考虑曝光、运动模糊、镜头畸变与色彩响应；LiDAR 需要射线投射、回波强度、遮挡和雨雾衰减；多传感器还要统一时钟与外参。仿真传感器的可信度直接决定 Sim2Real 的结论是否有效。

主线：**真值场景 → 传感器模型 → 噪声/失效注入 → 时间同步 → 与真机分布对比**。

```mermaid
flowchart TD
    A[场景真值: 几何/材质/光照] --> B[相机模型]
    A --> C[LiDAR 射线模型]
    A --> D[毫米波/IMU/GNSS 模型]
    B --> E[畸变/曝光/运动模糊]
    C --> F[回波强度/遮挡/衰减]
    D --> G[噪声/漂移/多径]
    E --> H[时间同步与外参投影]
    F --> H
    G --> H
    H --> I[合成数据集]
    I --> J[与真机分布对比]
```

## 核心机制

### 1. 相机模型

针孔投影：
$$
u=f_x\frac{X_c}{Z_c}+c_x,\qquad v=f_y\frac{Y_c}{Z_c}+c_y
$$

畸变模型常用径向与切向系数。更真实的仿真还包括：
- 曝光时间与运动模糊。
- HDR tonemapping 和色彩响应。
- rolling shutter 行间时间差。
- 镜头污渍、雨滴、强光眩光。

### 2. LiDAR 模型

LiDAR 通过射线与场景求交得到距离与强度：
- 射线方向由扫描线、水平角与外参决定。
- 回波强度受材质反射率、入射角和距离影响。
- 雨雾会产生虚假回波与能量衰减。
- 遮挡与多回波决定点云密度。

### 3. 多视角同步

关键不是所有传感器同一时间戳，而是知道每个采样的真实采集时刻：
- 全局时钟与硬件触发。
- rolling shutter 每行时间戳。
- LiDAR 扫描不是瞬时完成，需扫掠时间补偿。
- 外参 $T_{\text{sensor}}^{\text{base}}$ 与内参分开管理。

### 4. 噪声建模

噪声应分层：
- 传感器固有噪声：高斯、泊松、读出噪声。
- 环境噪声：雨雾、光照、多径。
- 系统噪声：时间抖动、标定误差、丢帧。
- 退化模式：饱和、遮挡、脏镜头。

## 代码骨架：LiDAR 射线采样

```python
def simulate_lidar(scene, lidar_pose, rays):
    points = []
    for ray_local in rays:
        ray_world = transform_ray(lidar_pose, ray_local)
        hit = scene.raycast(ray_world, max_range=120.0)
        if hit is None:
            continue
        intensity = material_reflectance(hit.material) / (hit.distance ** 2)
        points.append((hit.position, intensity, ray_local.timestamp))
    return np.asarray(points)
```

工程要点：
- 传感器真值与噪声数据分开保存，便于消融实验。
- 逐传感器输出时间戳和坐标系 ID。
- 与真机数据做分布对比，而不是只看图像相似度。
- 失效模式要可开关，避免污染普通训练数据。

## 对比表

| 传感器 | 关键仿真参数 | 主要失效 |
|---|---|---|
| 相机 | 内参、曝光、色彩、畸变 | 过曝、模糊、眩光 |
| LiDAR | 线数、角度、强度、雨雾 | 稀疏、假回波、遮挡 |
| 毫米波 | 波束、多径、RCS | 多径鬼影、分辨率低 |
| IMU | 噪声密度、零偏、随机游走 | 漂移、饱和 |
| GNSS | 卫星几何、遮挡、多径 | 丢锁、跳变 |

## 面试追问链

- **Q：为什么传感器仿真要建模时间偏移？** → 高速运动下毫秒级时间差会造成明显空间错位。
- **Q：相机内参和外参分别是什么？** → 内参描述成像几何，外参描述传感器相对基座/世界的位姿。
- **Q：LiDAR 强度为什么不能直接当颜色？** → 强度受材质、角度、距离和天气影响，需要校准与归一化。
- **Q：如何验证传感器仿真可信？** → 对比真机统计分布、标定模式、点密度和下游任务表现。
- **Q：rolling shutter 为什么重要？** → 各行曝光时刻不同，快速运动会产生几何倾斜。
- **Q：噪声越大越真实吗？** → 不是。噪声要匹配真机分布，否则只是增加无意义难度。

## 推荐学习资源

- [NVIDIA Isaac Sim 传感器文档](https://docs.nvidia.com/isaac-sim/)
- [Gazebo Sensors 文档](https://gazebosim.org/docs)
- [CARLA 传感器文档](https://carla.readthedocs.io/)
- [Probabilistic Robotics](http://www.probabilistic-robotics.org/)

## 关联技能点

→ `sensors`、`sim2real`、`domain-rand`、`synthetic-data`、`s2r-gap`、`cv-feature`

