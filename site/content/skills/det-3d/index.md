+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "3D 目标检测"
skill_id = "det-3d"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "3D 目标检测：DETR3D/PETR 多视角相机路线、时序融合、LiDAR 体素路线（VoxelNet/SECOND/PointPillars），含对比表与面试追问链。"
math = false
+++

# 3D 目标检测

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`det-3d`

## 技能概述

3D 目标检测要输出物体在三维空间的**框（位置+尺寸+朝向）**，是自动驾驶感知核心。两大技术路线：**相机路线**（多视角图像 → BEV 特征 → 检测，代表 DETR3D/PETR/BEVDet）与 **LiDAR 路线**（点云 → 体素/柱编码 → 稀疏卷积 → 检测，代表 VoxelNet/SECOND/PointPillars），以及**多模态融合**（见 `ad-percep-lib` 的 BEVFusion）。相机便宜、语义丰富但深度不准；LiDAR 几何精确但稀疏昂贵。多视角与**时序融合**（利用历史帧）是提升关键（见 `bev`、`ad-projgeo`、`depth-est`）。

主线：**输入模态 → LiDAR 体素路线 → 相机 BEV 路线 → 时序融合 → 多模态与评测**。

```mermaid
flowchart TD
    A[传感器] --> B[LiDAR 点云]
    A --> C[多视角相机]
    B --> D[体素化/柱编码]
    D --> E[稀疏卷积 backbone]
    C --> F[图像特征 → BEV 变换]
    F --> G[DETR3D/PETR 检测]
    E --> H[3D 框]
    G --> H
    I[历史帧时序融合] --> E & G
    B & C --> J[多模态融合 BEVFusion]
    J --> H
```

## 技术路线对比

| 路线 | 代表 | 表征 | 特点 |
| --- | --- | --- | --- |
| LiDAR 体素 | VoxelNet、SECOND | 体素网格 + 稀疏卷积 | 几何精确，计算/显存受 voxel_size 影响 |
| LiDAR 柱状 | PointPillars | 竖直柱（pillar）编码 | 快、适合实时，精度略低 |
| 相机 BEV | DETR3D、PETR、BEVDet | 图像→BEV 特征 | 便宜、语义强，深度/Q 不准 |
| 多模态 | BEVFusion | BEV 层融合 | 精度最高，复杂度高 |

**VoxelNet** 把点云切成 3D 体素用 PointNet 编码，**SECOND** 用稀疏卷积加速，**PointPillars** 用竖直柱代替 3D 体素大幅提速。相机路线靠**视角变换**（LSS 深度分布或 Transformer query，见 `bev`）把图像特征提升到 BEV，DETR3D/PETR 用 3D query 直接检测。

## 关键技术点

- **体素大小（voxel_size）**：越小精度越高但计算/显存越大（见 `ad-percep-lib` 的权衡）；
- **BEV 变换**：相机特征到鸟瞰图的映射，依赖深度估计（`depth-est`）与标定（`ad-projgeo`），深度误差会直接传递到检测结果；
- **时序融合**：把多帧信息对齐到当前帧（利用自车运动补偿，见 `ad-localization`、`coord`），提升远距离/遮挡物体检测（BEVDet4D、PETRv2）；
- **多模态融合**：在 BEV 特征层融合相机语义与 LiDAR 几何（见 `mm-fusion`、`ad-percep-lib`）。

## 评测与工程

- **指标**：3D mAP、BEV mAP、nuScenes NDS（见 `ad-percep-lib`、`eval-protocol`）；
- **坐标系**：框的 yaw 定义、尺寸顺序、坐标系转换是高频 bug 来源（见 `ad-percep-lib`、`coord`）；
- **实时性**：车规部署要控制延迟，稀疏卷积/量化/共设计（见 `deploy-codesign`、`edge-infer`）；
- **数据**：nuScenes/KITTI/Waymo（见 `ad-datasets`）。

## 面试追问链

1. **Q**：LiDAR 体素路线和相机 BEV 路线各有什么优劣？
   **A**：LiDAR 体素几何精确、深度可靠，但点云稀疏、成本高、计算受 voxel_size 制约；相机 BEV 便宜、语义丰富、覆盖远，但深度估计不准影响定位。多模态融合结合两者。
2. **Q**：PointPillars 为什么比 VoxelNet 快？
   **A**：PointPillars 用竖直柱（2D 网格）代替 3D 体素，把点云编码成伪图像后用标准 2D 卷积处理，避免稀疏 3D 卷积的开销，速度大幅提升，精度略降。
3. **Q**：为什么要做时序融合？
   **A**：单帧信息有限（远距离点稀疏、遮挡），融合历史帧能积累信息、提升检测距离与稳定性；需用车体运动把历史帧对齐到当前坐标系（见 `coord`、`ad-localization`）。
4. **Q**：相机 BEV 检测为什么依赖深度估计？
   **A**：把图像特征"提升"到 3D/BEV 需要知道每个像素的深度。深度估计误差会导致特征落在错误的空间位置，直接影响 3D 框精度（见 `depth-est`、`ad-projgeo`）。

## 推荐学习资源

- [VoxelNet 论文 (arXiv:1711.08496)](https://arxiv.org/abs/1711.08496)
- [SECOND 论文 (arXiv:1808.02532)](https://arxiv.org/abs/1808.02532)
- [PointPillars 论文 (arXiv:1812.05712)](https://arxiv.org/abs/1812.05712)
- [PETR 论文 (arXiv:2212.10559)](https://arxiv.org/abs/2212.10559)
- [OpenPCDet 框架](https://github.com/open-mmlab/OpenPCDet)

## 关联技能点

`ad-percep-lib`（3D 感知框架）、`bev`（BEV 表征）、`depth-est`（深度估计）、`ad-projgeo`（射影几何）、`mm-fusion`（多模态融合）、`ad-datasets`（数据集）、`deploy-codesign`（部署共设计）、`coord`（坐标变换）。
