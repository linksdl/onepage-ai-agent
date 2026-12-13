+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "智驾数据集与开源框架"
skill_id = "ad-datasets"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "智驾数据集与开源平台：KITTI/nuScenes/Waymo/Argoverse2/nuPlan/ONCE、Apollo/Autoware、CARLA 闭环评估，含对比表与面试追问链。"
math = false
+++

# 智驾数据集与开源框架

> **等级**：基础 ｜ **子领域**：数据与仿真 ｜ **技能 ID**：`ad-datasets`

## 技能概述

自动驾驶的进步高度依赖**大规模、标注完善、协议统一的数据集**与**开源平台**。数据集按任务分化：3D 检测（KITTI/nuScenes/Waymo）、轨迹预测（Argoverse2）、规划仿真（nuPlan）、中国场景（ONCE）；开源平台 Apollo/Autoware 提供从感知到控制的完整栈；CARLA 等仿真器支持**闭环评估**（不只看离线分数，而是在交互环境中跑完整任务）。选型要理解各数据集的传感器配置、标注类型、评估协议与地域差异。

主线：**数据集（感知/预测/规划）→ 标注与协议 → 开源全栈平台 → 仿真闭环评估**。

```mermaid
flowchart TD
    A[智驾数据] --> B[感知数据集<br/>KITTI/nuScenes/Waymo]
    A --> C[预测数据集<br/>Argoverse2]
    A --> D[规划数据集<br/>nuPlan]
    A --> E[中国场景<br/>ONCE]
    B & C & D & E --> F[开源平台<br/>Apollo/Autoware]
    F --> G[CARLA 仿真闭环评估]
    G --> H[离线指标 + 在线成功率]
```

## 主流数据集对比

| 数据集 | 侧重 | 传感器 | 特点 |
| --- | --- | --- | --- |
| KITTI | 检测/跟踪/里程计 | 相机+LiDAR | 鼻祖，规模小，城市场景 |
| nuScenes | 3D 检测/跟踪/预测 | 相机×6+LiDAR+雷达 | 360° 覆盖，NDS 指标，多模态（见 `ad-percep-lib`） |
| Waymo Open | 感知/预测 | 多相机+LiDAR | 规模大、标注精细，高质量 |
| Argoverse2 | 轨迹预测/日志仿真 | 相机+LiDAR+高精地图 | 预测与地图结合 |
| nuPlan | 规划/闭环仿真 | 真实驾驶日志 | 大规模规划基准，闭环评估 |
| ONCE | 3D 检测 | LiDAR+相机 | 中国场景，大规模 |

理解每个数据集的**坐标系、类别定义、评估范围、时距**对正确复现与公平比较至关重要（见 `eval-protocol`）。

## 标注与评估协议

- **标注类型**：3D 框、跟踪 ID、语义分割、车道线、可行驶区域、地图要素、未来轨迹；
- **开环 vs 闭环**：开环在固定日志上算指标（如位移误差 minFDE），闭环在仿真里让自车真正驾驶看是否碰撞/违规。开环分数好不代表闭环好（分布偏移问题，见 `distribution-shift`）；
- **指标**：检测 mAP/NDS、预测 minADE/minFDE、规划 L2 误差与碰撞率、闭环成功率。

## 开源平台

- **Apollo（百度）**：模块化全栈（感知/定位/规划/控制/HD Map），有 Dreamview 可视化，工业界参考实现；
- **Autoware**：基于 ROS 2 的开源自动驾驶栈，社区驱动，模块化程度高（对 ROS 见 `ros`）；
- **CARLA**：高保真城市仿真器，支持传感器仿真、天气/交通控制、闭环评测，是 sim2real 与主客观结合验证的关键工具（见 `simd`、`domain-rand`）；
- 其它：Waymo Sim Agents、nuPlan DevKit、NVIDIA DRIVE Sim。

## 工程要点

- **数据闭环**：采集 → 标注 → 训练 → 仿真评估 → 挖掘 corner case → 回灌，是数据驱动迭代的核心（见 `data-quality`、`auto-labeling`、`mlops`）；
- **格式统一**：不同数据集转统一中间格式（如 nuScenes 格式）便于多数据集训练；
- **仿真保真度**：仿真与现实的 gap（传感器噪声、交通参与者行为）影响 sim2real 效果。

## 面试追问链

1. **Q**：开环评估和闭环评估的区别，为什么两者都要？
   **A**：开环在固定日志上算误差，快速可比但分布固定；闭环在仿真里实际驾驶，能暴露自车行为改变后的分布偏移与安全问题。开环提供细粒度诊断，闭环验证真实可用性。
2. **Q**：为什么 nuScenes 用 6 个相机 + 360° 覆盖？
   **A**：自动驾驶需要环视感知，单/双目有盲区。多相机拼接覆盖全周，配合 LiDAR/雷达实现近远距、明暗条件下的互补。
3. **Q**：Waymo/nuScenes/KITTI 比较模型时为什么不能直接比分数？
   **A**：它们的类别、评估范围、距离阈值、传感器配置、划分都不同，指标定义也不同（mAP vs NDS），必须在同一数据集同一协议下比较才有意义。
4. **Q**：CARLA 在自动驾驶研发中的角色？
   **A**：提供可控、可复现、安全的仿真环境，支持闭环测试、极端场景生成和 sim2real 训练，弥补真实路测成本高、corner case 难复现的不足。

## 推荐学习资源

- [nuScenes 数据集](https://www.nuscenes.org/)
- [Waymo Open Dataset](https://waymo.com/open/)
- [Argoverse 数据集](https://www.argoverse.org/)
- [nuPlan 平台](https://www.nuscenes.org/nuplan)
- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [Baidu Apollo 开源平台](https://apollo.auto/)

## 关联技能点

`ad-percep-lib`（3D 感知框架）、`ad-filter`（状态估计）、`ad-control`（车辆控制）、`ad-hw`（计算平台）、`simd`（仿真）、`domain-rand`（域随机化）、`eval-protocol`（评测协议）、`data-quality`（数据质量）。
