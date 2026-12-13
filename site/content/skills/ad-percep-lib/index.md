+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "3D 感知开源框架"
skill_id = "ad-percep-lib"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "3D 感知开源框架：MMDetection3D、OpenPCDet、detectron2、BEVFusion 的定位、数据格式、配置化训练与多模态融合，含对比表与面试追问链。"
math = false
+++

# 3D 感知开源框架

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`ad-percep-lib`

## 技能概述

自动驾驶的 3D 感知（检测、分割、跟踪）工程落地高度依赖成熟的开源框架。它们把**数据加载 → 模型构建 → 训练调度 → 评测可视化**标准化，让你专注于模型本身而不是重复造轮子。主流框架各有侧重：`MMDetection3D` 统一了多数据集多模型，`OpenPCDet` 专精点云，`detectron2` 是 2D/实例分割的基石，`BEVFusion` 代表多模态融合方向。选型的关键是**传感器模态（相机 / 激光雷达 / 融合）**与**部署生态**。

主线：**任务与模态 → 坐标系和数据格式 → 框架选型 → 配置化训练 → 评测与可视化**。

```mermaid
flowchart TD
    A[传感器数据] --> B[相机图像]
    A --> C[点云 LiDAR]
    B & C --> D[BEV 特征融合]
    B --> E[detectron2<br/>2D检测/分割]
    C --> F[OpenPCDet<br/>点云检测]
    B & C --> G[MMDetection3D<br/>统一框架]
    D --> H[BEVFusion<br/>多模态SOTA]
    E & F & G & H --> I[评测: mAP/NDS<br/>可视化/部署]
```

## 坐标系与数据格式

这是 3D 感知最容易踩坑的地方，框架间约定不完全一致：

- **坐标系**：相机系（x 右 / y 下 / z 前）、LiDAR 系（x 前 / y 左 / z 上）、BEV 网格系，以及世界系。必须清楚每个框（box）落在哪个坐标系；
- **框表示**：7 自由度 `(x, y, z, w, l, h, yaw)`，注意 `yaw` 的定义（绕哪个轴、角度方向）以及尺寸是 `w×l` 还是 `l×w`；
- **标注格式**：nuScenes 用 JSON + 属性表，KITTI 用纯文本 label，Waymo 用 protobuf。框架通过 dataset class 统一封装成内部标准结构；
- **数据增强**：3D 框与图像/点云必须**同步变换**（翻转、旋转、缩放要作用到框上），否则标签错位。

## 主流框架定位对比

| 框架 | 主模态 | 核心优势 | 典型模型 | 生态 |
| --- | --- | --- | --- | --- |
| MMDetection3D | 相机 / 点云 / 多模态 | 统一配置、模型最多、模块化 | PointPillars、CenterPoint、BEVDet | OpenMMLab（mmcv/mmengine） |
| OpenPCDet | 纯点云 | 点云检测专精、代码清晰 | SECOND、PV-RCNN、PointRCNN | 独立、研究友好 |
| detectron2 | 2D 图像 | 实例分割/检测工业标准 | Mask R-CNN、Faster R-CNN | PyTorch Meta |
| BEVFusion | 相机 + LiDAR | 统一 BEV 表征融合、SOTA | BEVFusion | 多模态融合代表 |

**选型建议**：快速对比大量模型、需要与 2D 检测复用 → MMDetection3D；纯点云深入研究 → OpenPCDet；2D 检测/分割基线 → detectron2；追求多模态融合精度 → BEVFusion（常作为 MMDetection3D 的一个模型集成）。

## 配置化训练范式

OpenMMLab 系（MMDetection3D）用**配置驱动**一切：一个 python 配置文件声明 `model / data / train_cfg / test_cfg / optimizer / schedule`。

```python
# MMDetection3D 配置片段（示意）
model = dict(
    type='CenterPoint',
    pts_voxel_encoder=dict(type='HardVoxelize', voxel_size=[0.1, 0.1, 0.2]),
    pts_backbone=dict(type='SECOND'),
    pts_head=dict(type='CenterPointHead'),
)
train_pipeline = [
    dict(type='LoadPointsFromFile'),
    dict(type='PointsRangeFilter'),
    dict(type='RandomFlip3D'),
    dict(type='DefaultFormatBundle3D'),
]
```

- **继承与覆盖**：`_base_ = [...]` 复用基础配置，只改需要变的部分（数据集路径、类别数、输入模态）；
- **registry 机制**：模块通过注册器按 `type` 字符串实例化，方便替换组件而不改主流程；
- **分布式训练**：`torchrun` / `dist_train.sh` 启动，注意 `sync_bn` 与学习率随 batch 缩放。

OpenPCDet 同样用 yaml 配置（`cfgs/`），detectron2 用 `CfgNode` + `@configurable` 装饰器。

## 评测指标

- **3D mAP**：在 BEV / 3D / 2D 上按 IoU 阈值计算平均精度；nuScenes 用 **NDS**（NuScenes Detection Score）综合 mAP 与平移/尺度/朝向/速度误差；
- **难度分档**：KITTI 分 easy/moderate/hard；
- **注意点**：不同数据集的类别、距离阈值、评估范围不同，**跨论文比较必须对齐协议**（见 `eval-protocol`）。

## 面试追问链

1. **Q**：相机和 LiDAR 检测各有什么优缺点，为什么要做 BEV 融合？
   **A**：相机语义丰富但缺深度、受光照影响；LiDAR 有精确几何深度但稀疏、无纹理。BEV 提供统一鸟瞰坐标系，融合两者互补信息。
2. **Q**：voxelization 的 voxel_size 调大调小有什么影响？
   **A**：调小精度高但计算量和显存暴涨、点更稀疏；调大快但丢失细节。需在精度与实时性间权衡。
3. **Q**：为什么 3D 框的 yaw 这么容易出错？
   **A**：不同数据集/框架的旋转轴定义和角度范围不同，类别尺寸约定（长宽顺序）也不同，转换时若不统一会导致框方向错乱。
4. **Q**：BEVFusion 相比早期 point-level 融合好在哪？
   **A**：在 BEV 特征层融合，避免逐点对齐的语义损失，且相机分支可用成熟的 BEV 转换（如 LSS），效率和精度兼顾。

## 推荐学习资源

- [MMDetection3D 官方文档](https://mmdetection3d.readthedocs.io/)
- [OpenPCDet GitHub](https://github.com/open-mmlab/OpenPCDet)
- [detectron2 文档](https://detectron2.readthedocs.io/)
- [BEVFusion 论文 (arXiv:2205.13542)](https://arxiv.org/abs/2205.13542)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [KITTI 3D 检测基准](https://www.cvlibs.net/datasets/kitti/)

## 关联技能点

`bev`（BEV 表征）、`lane-det`（车道线检测）、`hd-map`（高精地图）、`radar`（毫米波雷达）、`occ-flow`（占用与光流）、`eval-protocol`（评测协议）、`model-merge`（模型融合）、`latency-tuning`（时延吞吐调优）。
