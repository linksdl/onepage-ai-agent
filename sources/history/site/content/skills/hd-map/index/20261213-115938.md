+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "高精地图"
skill_id = "hd-map"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "高精地图：OpenDRIVE/Lanelet2/Apollo 格式、重地图与轻地图/无地图路线（HDMapNet/MapTR）、地图构建与定位应用，含对比表与面试追问链。"
math = false
+++

# 高精地图

> **等级**：进阶 ｜ **子领域**：定位 ｜ **技能 ID**：`hd-map`

## 技能概述

高精地图（HD Map）是自动驾驶的"先验知识底座"——厘米级精度记录车道、路口、交通标志、可行驶区域，供定位与规划使用。传统方案依赖**重地图**（离线采集、先验制作），近年在向**轻地图/无地图**（在线实时建图、感知即地图）演进。核心：地图格式标准、构建流程、以及"重 vs 轻"的技术路线之争。

主线：**地图内容 → 格式标准 → 构建流程 → 重地图 vs 轻/无地图 → 定位与规划应用**。

```mermaid
flowchart TD
    A[高精地图] --> B[地图内容<br/>车道/路口/标志/可行驶区]
    A --> C[格式标准]
    C --> C1[OpenDRIVE]
    C --> C2[Lanelet2]
    C --> C3[Apollo Map]
    A --> D[构建]
    D --> D1[采集车 众包]
    D --> D2[众包数据自动更新]
    A --> E{技术路线}
    E --> E1[重地图<br/>先验+匹配定位]
    E --> E2[轻地图/无地图<br/>HDMapNet/MapTR 在线建图]
    E1 & E2 --> F[定位 ad-localization + 规划]
```

## 地图内容与格式

HD Map 记录厘米级元素：车道中心线/边界、车道连接拓扑、路口、停止线、交通灯、限速、可行驶区域。三种主流格式：
- **OpenDRIVE**：工业标准（ASAM），用路段/车道/参考线描述，被 CARLA/仿真广泛支持；
- **Lanelet2**：ROS 生态常用，基于"lanelet"（可行驶车道片段）+ 关系，拓扑查询友好；
- **Apollo Map**：百度 Apollo 的格式（base map + routing map），适配其自动驾驶栈。

## 构建流程

传统重地图：采集车（激光雷达+相机+GNSS/IMU）采集 → 点云拼接/SLAM（`slam`）→ 自动/人工标注车道等元素 → 质检 → 发布更新。成本高、更新慢，难覆盖长尾变化。众包方案用量产车数据自动发现变化、更新地图。

## 重地图 vs 轻/无地图

- **重地图**：依赖高精度先验地图 + 地图匹配定位，定位准、规划有先验；但制作维护昂贵、覆盖受限、新鲜度差；
- **轻地图/无地图**：用感知模型在线识别车道/路沿并实时构图（**HDMapNet** 从 BEV 特征生成矢量地图、**MapTR** 用 Transformer 端到端输出车道线矢量），结合惯导定位，摆脱对先验地图依赖，成本与泛化更好；难点是实时性、精度与遮挡鲁棒性。

| 路线 | 优点 | 缺点 |
| --- | --- | --- |
| 重地图 | 定位准、有先验 | 贵、更新慢、覆盖有限 |
| 轻/无地图 | 成本低、泛化好 | 依赖感知、遮挡挑战 |

## 定位与规划应用

地图为**定位**提供匹配基准（把车的位置匹配到车道，见 `ad-localization`/`slam`），为**规划**提供车道拓扑、限速、路口结构（见 `decision`/`path-planning`）。无地图方案把这部分能力转移到在线感知 + 拓扑推理（见 `bev`/`lane-det`）。

## 面试追问链

- **Q：高精地图和普通导航地图区别？** → 精度（厘米 vs 米）、内容（车道级/交通元素 vs 道路级），服务于车辆控制而非人导航。
- **Q：为什么要 HD Map？** → 提供超视距先验、精确车道信息与定位基准，辅助规划决策。
- **Q：OpenDRIVE/Lanelet2/Apollo 区别？** → 数据模型与生态不同：OpenDRIVE 工业标准、Lanelet2 ROS 友好、Apollo 适配百度栈。
- **Q：重地图的痛点？** → 制作/维护成本高、更新慢、覆盖有限、新鲜度难保证。
- **Q：MapTR/HDMapNet 做什么？** → 从车载传感器/BEV 特征在线生成矢量地图元素，实现轻/无地图。
- **Q：无地图方案的挑战？** → 遮挡/恶劣天气下感知退化、实时性、拓扑推理准确度。
- **Q：地图在定位中怎么用？** → 把传感器感知的地标/车道与地图匹配，纠正里程计累积误差（见 `slam`）。
- **Q：地图和 BEV 感知的关系？** → BEV 提供在线环境表征，可替代或更新静态地图（见 `bev`/`lane-det`）。

## 推荐学习资源

- [ASAM OpenDRIVE 标准](https://www.asam.net/standards/detail/opendrive/)
- [Lanelet2 文档](https://github.com/fzi-forschungszentrum-informatik/Lanelet2)
- [MapTR 论文](https://arxiv.org/abs/2208.14437)
- [Apollo 开源平台](https://apollo.auto/)

## 关联技能点

→ `ad-localization`（定位）、`slam`（建图匹配）、`bev`（BEV 感知）、`lane-det`（车道线）、`decision`/`path-planning`（规划）、`sensors`（采集）
