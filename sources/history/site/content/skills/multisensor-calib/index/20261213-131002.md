+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多传感器标定"
skill_id = "multisensor-calib"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "多传感器标定：相机内参与畸变、雷达-相机/激光-相机外参、手眼标定、产线标定间与在线自标定、标定精度评估与量产量检，含方法对比、代码与面试追问链。"
math = true
+++

# 多传感器标定

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`multisensor-calib`

## 技能概述

传感器标定是把"传感器各自测量的数据"统一到同一个坐标系的过程。装车后的安装误差会直接污染下游感知、定位融合——标不准，后面的 detect/跟踪/建图全错。多传感器标定覆盖：单相机内参与畸变、相机-相机外参（环视/鱼眼）、雷达/LiDAR-相机外参、传感器-车体标定，以及量产场景的产线标定间与在线自标定。

主线：**内参 → 两两外参 → 传感器-车体 → 在线精修 → 精度量检**。

```mermaid
flowchart TD
    A[相机内参标定<br/>焦距/主点/畸变] --> D[两两外参标定]
    B[LiDAR-相机外参<br/>targetless / 标定板] --> D
    C[雷达-相机外参<br/>3D/4D 雷达] --> D
    D --> E[传感器→车体标定<br/>外参矩阵]
    E --> F[在线自标定<br/>运动激励下的精修]
    F --> G[精度评估<br/>重投影/融合一致性/量检]
```

## 标定分类

| 维度 | 类型 | 说明 |
|---|---|---|
| 内参 | 相机内参/畸变 | 焦距、主点、径向/切向畸变（针孔 + 鱼眼模型） |
| 外参 | 相机-相机 | 双目、环视、鱼眼环视的位姿关系 |
| 外参 | LiDAR-相机 | 点云与图像对齐，target-based 或 targetless |
| 外参 | 雷达-相机 | 3D/4D 雷达点云到图像投影 |
| 外参 | 传感器-车体 | 传感器系到车体/基座系 |
| 方式 | 离线/在线 | 标定间产线标定 vs 运行中的自标定 |

## 目标法与无目标法

- **Target-based（标定板）**：用棋盘格/AprilTag，精度高、可复现，适合产线与初始标定；需布置标定物、采集多姿态。
- **Targetless（无目标）**：利用自然场景的几何/强度/运动一致性优化外参，适合在线自标定与现场快速标定；对场景与激励有要求。

LiDAR-相机外参的经典做法：提取点云边缘/平面与图像边缘，最小化投影残差；或用互信息（强度图与图像灰度）最大化对齐。

## 产线标定与在线自标定

- **产线标定间**：受控环境、标定板/标定塔、自动化流程，保证量产一致性；标定精度直接进入量检指标。
- **在线自标定**：运行中利用运动激励（转向、加减速）持续优化外参，检测漂移并告警。核心是"激励足够"——纯直线匀速无法解外参。

## 代码：相机-激光外参的投影验证

```python
import numpy as np
# T_cam_lidar: LiDAR 点到相机像素的 3x4 投影矩阵（内参 K 与外参 T_cam_lidar 组合）
def project_lidar_to_image(points_xyz, K, T_cam_lidar):
    pts_h = np.hstack([points_xyz, np.ones((len(points_xyz), 1))])
    cam = (T_cam_lidar @ pts_h.T).T          # Nx3 in camera frame
    cam = cam[:, :3] / cam[:, 3:4]
    uv = (K @ cam.T).T
    uv = uv[:, :2] / uv[:, 2:3]
    return uv

# 用标定板角点的 3D 与 2D 观测计算重投影误差，迭代优化外参
reprojection_err = np.linalg.norm(projected_uv - observed_uv, axis=1).mean()
```

## 精度评估要点

- **重投影误差**：3D 点投影回图像的像素残差，是最常用的外参指标。
- **融合一致性**：标定后检测框/点云与图像对齐程度，端到端验证下游任务。
- **量检指标**：量产时设阈值，超出即判不合格，追溯安装误差。

## 面试追问链

- **Q：为什么装车后必须标定？** → 安装带来位置/角度误差，不标定会让多源数据 misinterpret，直接污染感知与定位。
- **Q：内参和外参区别？** → 内参是传感器自身参数（焦距/畸变），外参是传感器之间或到车体的相对位姿。
- **Q：targetless 标定的前提？** → 场景要有足够几何/纹理/运动激励，否则外参不可观测、易退化。
- **Q：为什么在线自标定需要运动激励？** → 外参的可观测性依赖视角/运动变化，静止或匀速直线运动难以约束外参。
- **Q：重投影误差小就一定标得好吗？** → 不一定；局部最优或过拟合标定板会导致误差小但泛化差，需用融合任务端到端验证。

## 推荐学习资源

- [OpenCV 相机标定文档](https://docs.opencv.org/4.x/dc/dbb/tutorial_py_calibration.html)
- [Autoware 传感器标定文档](https://autowarefoundation.github.io/autoware-documentation/main/how-to-guides/calibration/)
- [张正友平面标定法论文](https://ieeexplore.ieee.org/document/4509374)

## 关联技能点

→ `sensors`（传感器特性）、`ad-projgeo`（射影几何与 PnP）、`coord`（坐标变换）、`hand-eye-calib`（手眼标定）、`mm-fusion`（多模态融合）、`ad-localization`（组合导航）
