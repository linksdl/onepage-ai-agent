+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Occupancy"
skill_id = "occupancy"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Occupancy 占用网络：类别无关障碍物表达、体素/Tpv/高斯表示演进、时序世界模型化，含表示对比、架构、代码与面试追问链。"
math = false
+++

# occupancy

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`occupancy`

## 技能概述

Occupancy Network（占用网络）把 3D 空间切成体素，预测每个体素是否被占用（以及语义类别），用"类别无关的障碍物表达"取代固定检测框。它不依赖预定义类别，能描述任意形状障碍物（异形、碎片、路面凸起），是自动驾驶感知从"检测框"走向"稠密理解"的关键一步。

主线：**体素化 → 占用预测 → 表示演进（TPV/稀疏/高斯）→ 时序融合 → 下游规控**。

```mermaid
flowchart TD
    A[多相机/雷达特征] --> B[BEV/体素特征]
    B --> C[占用预测头<br/>每个体素 occupied?]
    C --> D[表示演进]
    D --> D1[稠密体素]
    D --> D2[TPV 三平面]
    D --> D3[稀疏/自适应分辨率]
    D --> D4[高斯表示 + Mamba 骨干]
    D1 & D2 & D3 & D4 --> E[时序融合/世界模型化]
    E --> F[下游: 规划/占用流/可视化]
```

## 占用表达

- **体素表达**：把空间离散成 $H\times W\times D$ 网格，每个体素输出占用概率与语义。
- **类别无关**：核心优势——不枚举类别，输出"是否有障碍"，对长尾/未知物体鲁棒。
- **损失**：占用用 BCE，语义用 CE，配合类别不平衡处理（前景体素远少于背景）。

## 表示演进

| 表示 | 特点 | 权衡 |
|---|---|---|
| 稠密体素 | 直观、精度高 | 内存/计算随分辨率立方增长 |
| TPV 三平面 | 三个正交平面分解 3D | 压缩高效、保留 3D 结构 |
| 稀疏 / 自适应分辨率 | 只在有物体的地方细划分 | 省算力、近处精细远处粗 |
| 高斯表示 | 3D Gaussian 表达占用 | 连续、可微、渲染友好 |
| Mamba 骨干 | 线性复杂度序列建模 | 替代注意力、长序列高效 |

## 时序与世界模型化

占用序列天然带时序：把多帧占用对齐到自车坐标系，形成"占用流（Occupancy Flow）"，预测未来体素如何变化——这就是从感知走向时序世界模型。下游规控直接用占用网格做碰撞检查，比检测框更精细。

## 代码：占用预测头骨架

```python
import torch
import torch.nn as nn
class OccupancyHead(nn.Module):
    def __init__(self, feat_dim, num_classes, grid=(200, 200, 16)):
        super().__init__()
        self.grid = grid
        self.occ = nn.Conv3d(feat_dim, 1, kernel_size=1)      # 占用
        self.sem = nn.Conv3d(feat_dim, num_classes, kernel_size=1)  # 语义

    def forward(self, bev_volume):
        occ_logits = self.occ(bev_volume)      # (B,1,H,W,D)
        sem_logits = self.sem(bev_volume)      # (B,C,H,W,D)
        return occ_logits, sem_logits

# 损失：占用 BCE + 语义 CE，前景加权
loss = bce_with_logits(occ_logits, occ_gt, pos_weight=fg_weight) + ce(sem_logits, sem_gt)
```

## 面试追问链

- **Q：占用网络相对检测框的优势？** → 不依赖预定义类别、能表达任意形状障碍物（异形/碎片）、对长尾物体鲁棒、规划可直接用占据网格做碰撞。
- **Q：为什么占用网络计算量大？** → 3D 体素数量随分辨率立方增长；TPV/稀疏表示/自适应分辨率就是为了缓解这个问题。
- **Q：什么是 TPV 表示？** → 用三个正交平面（三视图）分解 3D 体素，把 3D 计算降到近似 2D，同时保留空间结构。
- **Q：占用流（Occupancy Flow）是什么？** → 预测占用体素随时间的运动，把静态占用扩展为动态时序表达，用于预测与规划。
- **Q：类别无关表达如何用于语义任务？** → 在占用头上再加语义分类分支，兼顾"是否有障碍"的鲁棒性与"是什么"的语义信息。

## 推荐学习资源

- [Occupancy Networks (CVPR 2019)](https://arxiv.org/abs/1812.03828)
- [OpenOccupancy 基准](https://arxiv.org/abs/2306.02858)
- [BEVDet/Occupancy 类工作综述](https://github.com/OpenDriveLab/Occupancy-Gradients)

## 关联技能点

→ `bev`、`det-3d`、`pointcloud`、`gs`、`traj-pred`、`sensors`

