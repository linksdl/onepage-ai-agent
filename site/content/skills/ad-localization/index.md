+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "高精度定位"
skill_id = "ad-localization"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "高精度定位：GNSS/RTK/PPP-RTK、组合导航、VIO、LiDAR 定位（ICP/NDT/Scan Context），含对比表与面试追问链。"
math = false
+++

# 高精度定位

> **等级**：基础 ｜ **子领域**：定位 ｜ **技能 ID**：`ad-localization`

## 技能概述

自动驾驶需要**厘米级、连续、全局一致**的定位：知道自车在世界/地图中的精确位姿。单一传感器各有缺陷——GNSS 单次米级精度且易被遮挡/多路径干扰，IMU 漂移、视觉尺度不确定、LiDAR 在无结构场景退化。实践中用**组合导航**（GNSS+IMU 经卡尔曼滤波）+ **视觉/lijdar 相对定位**（VIO/LIO）+ 地图匹配实现互补。RTK/PPP-RTK 提供绝对高精度，VIO/LiDAR 提供高频平滑相对位姿。这些与状态估计（`ad-filter`）、SLAM（`slam`）紧密关联。

主线：**卫星定位（GNSS/RTK/PPP）→ 组合导航 → 视觉里程计 VIO → LiDAR 定位与地图匹配 → 多源融合**。

```mermaid
flowchart TD
    A[GNSS 卫星] --> B[RTK/PPP-RTK 厘米级]
    C[IMU] --> D[组合导航<br/>GNSS+IMU 滤波]
    B --> D
    E[相机] --> F[VIO 视觉惯性里程计]
    C --> F
    G[LiDAR] --> H[LiO 定位<br/>ICP/NDT/Scan Context]
    D & F & H --> I[多源融合位姿]
    I --> J[地图匹配 + 全局一致]
```

## 卫星定位

| 技术 | 精度 | 特点 |
| --- | --- | --- |
| GNSS 单点定位 | 米级 | 覆盖广，精度低，易受多路径/遮挡 |
| RTK（实时动态） | 厘米级 | 需基准站差分数据，近距离高精度，遮挡易失锁 |
| PPP | 分米~厘米级 | 用精密星历/钟差，无需本地基准站，收敛慢 |
| PPP-RTK | 厘米级 | 融合 PPP 与 RTK，广域快速收敛 |

**局限**：城市峡谷、隧道、树荫下卫星信号弱或失锁，不能单独依赖，必须与惯性/视觉/lijdar 组合。

## 组合导航

GNSS 提供**全局绝对位置但低频/易丢**，IMU 提供**高频相对运动但漂移**，两者用卡尔曼滤波（见 `ad-filter`）互补：

- **松耦合**：GNSS 算位置速度，再与 IMU 融合；
- **紧耦合**：直接用 GNSS 伪距/多普勒观测与 IMU 联合估计，卫星数少时更鲁棒；
- IMU 零偏（bias）在线估计是关键，否则长时间漂移。

## VIO 与 LiDAR 定位

- **VIO（视觉惯性里程计）**：相机 + IMU 融合，IMU 提供尺度与高频、视觉提供约束抑制漂移。分紧耦合（特征直接进优化，如 VINS-Mono）与松耦合；难点是尺度、初始化、快速运动模糊（见 `slam`、`ad-filter`）；
- **LiDAR 定位**：把当前扫描与高精地图配准：
  - **ICP（迭代最近点）**：点到点/点到面迭代配准；
  - **NDT（正态分布变换）**：把地图体素拟合成正态分布，匹配更鲁棒高效；
  - **Scan Context**：把点云编码成旋转/平移不变的环形描述子，用于**回环检测与全局重定位**（见 `slam`）；
- LiDAR 在几何丰富场景精度高，但在长直走廊、空旷场地等退化场景易失效。

## 地图匹配与全局一致

- **高精地图**：车道级矢量地图 + 点云/特征地图，定位结果匹配到地图得到车道级位置；
- **全局一致性**：里程计相对位姿会累积漂移，需用 GNSS 绝对锚点、回环检测、地图匹配做全局校正（见 `slam` 的图优化）；
- **坐标系**：注意 GNSS（WGS84/ENU）、车体、地图、相机/LiDAR 各坐标系转换与时间同步（见 `coord`、`ad-filter`）。

## 面试追问链

1. **Q**：为什么自动驾驶定位要组合多种传感器？
   **A**：GNSS 精度高但易遮挡失锁、频率低；IMU 高频但漂移；视觉/LiDAR 相对定位平滑但无全局绝对参考。组合后互补，实现高精度、连续、全局一致的定位。
2. **Q**：RTK 和 PPP 的区别？
   **A**：RTK 依赖附近基准站的差分改正，近距离厘米级、需数据链；PPP 用全局精密星历/钟差、无需本地基准站但收敛慢。PPP-RTK 结合两者优势。
3. **Q**：ICP 和 NDT 配准的区别？
   **A**：ICP 迭代找最近点最小化距离，直观但受初始值影响、对离群点敏感；NDT 把地图拟成正态分布、匹配点到分布，抗噪更好、收敛更快。
4. **Q**：VIO 为什么需要 IMU 配合视觉？
   **A**：单目视觉尺度不确定、快速运动易模糊；IMU 提供绝对尺度线索和高频姿态补全，两者紧耦合能稳定初始化并抑制漂移。

## 推荐学习资源

- [Probabilistic Robotics（Thrun 等）](https://www.probabilistic-robotics.org/)
- [VINS-Mono (arXiv:1708.02552)](https://arxiv.org/abs/1708.02552)
- [Scan Context 论文 (arXiv:1808.00692)](https://arxiv.org/abs/1808.00692)
- [LIO-SAM 论文 (arXiv:1907.01470)](https://arxiv.org/abs/1907.01470)
- [Baidu Apollo 开源平台](https://apollo.auto/)

## 关联技能点

`slam`（SLAM）、`ad-filter`（状态估计）、`coord`（坐标变换）、`ad-projgeo`（射影几何）、`hd-map`（高精地图）、`radar`（毫米波雷达）、`ad-datasets`（数据集与仿真）。
