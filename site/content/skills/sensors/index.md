+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "传感器与标定"
skill_id = "sensors"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "相机、LiDAR、毫米波特性，内外参标定、时间同步与多传感器融合基础。"
math = true
+++

# 传感器

> **等级**：基础 ｜ **子领域**：感知 ｜ **技能 ID**：`sensors`

## 技能概述

机器人和自动驾驶系统依赖相机、LiDAR、毫米波雷达、IMU、GNSS 等传感器互补感知。相机会提供丰富纹理但受光照影响；LiDAR 给精确几何但稀疏且受天气影响；毫米波对速度敏感、全天候但角分辨率低；IMU 高频但漂移。理解传感器特性、内外参标定和时间同步，是做融合、建图和定位的前提。

主线：**传感器物理 → 内参/外参 → 时间同步 → 标定验证 → 融合接口**。

```mermaid
flowchart TD
    A[相机/LiDAR/毫米波/IMU] --> B[内参建模]
    B --> C[外参标定: 传感器到基座]
    C --> D[时间同步与延迟补偿]
    D --> E[数据预处理]
    E --> F[融合/建图/定位]
    F --> G[在线一致性检查]
    G --> C
```

## 核心机制

### 1. 主要传感器特性

| 传感器 | 优势 | 弱点 | 典型输出 |
|---|---|---|---|
| 相机 | 纹理、颜色、语义丰富 | 光照敏感、深度不直接 | 图像/视频 |
| LiDAR | 几何精确、距离稳定 | 稀疏、雨雾影响、成本高 | 点云 |
| 毫米波 | 全天候、测速好 | 角分辨率低、多径 | 径向速度/点 |
| IMU | 高频、自包含 | 零偏积分漂移 | 角速度/加速度 |
| GNSS | 全局绝对定位 | 遮挡/多径/城市峡谷 | 经纬高 |

### 2. 内参与外参

- 内参：传感器自身成像/测量模型，如相机 $K$、畸变系数、LiDAR 线数和角度偏移。
- 外参：传感器相对基座或其他传感器的刚体变换 $T_{\text{base}}^{\text{sensor}}$。

三维点投影：
$$
\lambda\begin{bmatrix}u\\v\\1\end{bmatrix}
=K\,[R|t]\begin{bmatrix}X\\Y\\Z\\1\end{bmatrix}
$$

### 3. 标定

- 相机内参：棋盘格/AprilTag，估计 $K$ 与畸变。
- 相机-LiDAR 外参：点到像素重投影误差最小化。
- LiDAR-LiDAR 外参：点云配准（ICP、NDT）。
- IMU 标定：零偏、尺度因子、轴对准、噪声密度。
- 在线标定：利用运动激励估计时间偏移和外参漂移。

### 4. 时间同步

必须区分：
- 采样时刻：真实世界被感知的时刻。
- 到达时刻：数据到达计算系统的时刻。
- 处理时刻：算法使用的时刻。

多传感器融合必须使用采样时刻，并对运动补偿。硬件触发优于软件时间戳。

## 代码骨架：重投影误差

```python
def reprojection_error(points_3d, pixels, K, T_cam_base, dist_coeff):
    points_cam = transform_points(T_cam_base, points_3d)
    projected, _ = cv2.projectPoints(points_cam, np.eye(3), np.zeros(3),
                                     K, dist_coeff)
    return np.linalg.norm(projected[:, 0, :] - pixels, axis=1)
```

工程要点：
- 标定覆盖率不足会导致外参在特定距离/视角误差大。
- 时间偏移常表现为"高速转弯时重投影误差增大"。
- 标定结果应带置信度与版本，支持运行时校验。
- 传感器故障要能被检测，而不是让融合模块吞掉异常。

## 对比表

| 标定对象 | 常用方法 | 关键指标 |
|---|---|---|
| 相机内参 | 棋盘格/AprilTag | 重投影误差 |
| 相机-LiDAR | 标定板/自然特征 | 点到像素误差 |
| LiDAR-LiDAR | ICP/NDT | 点云配准残差 |
| IMU | 静置+激励运动 | 零偏/噪声参数 |
| 时间偏移 | 互信息/运动一致性 | 时间差估计 |

## 面试追问链

- **Q：相机和 LiDAR 为什么常融合？** → 相机提供语义与纹理，LiDAR 提供精确距离和几何，互补性强。
- **Q：外参错误会怎样表现？** → 点云投影与图像边缘错位，融合特征错位，定位建图出现系统性偏差。
- **Q：IMU 漂移如何抑制？** → 与视觉/雷达/GNSS 融合，使用滤波或因子图优化。
- **Q：为什么时间同步这么重要？** → 本体运动时不同传感器看到的不是同一时刻的世界，错位会造成融合错误。
- **Q：毫米波为什么适合恶劣天气？** → 毫米波对雨雾和光照不敏感，但角分辨率较低且多径严重。
- **Q：如何判断标定结果可信？** → 用独立验证集看重投影/配准残差，并在不同距离和运动状态下检查一致性。

## 推荐学习资源

- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [Apollo 开源平台](https://apollo.auto/)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [Multiple View Geometry in Computer Vision](https://www.robots.ox.ac.uk/~vgg/hzbook/)

## 关联技能点

→ `coord`、`multisensor-calib`、`sensor-sim`、`bev`、`radar`、`pointcloud`

