+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "点云处理与学习"
skill_id = "pointcloud"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "点云处理与学习：PointNet 系、EdgeConv 动态图、Point Transformer、三维对比预训练、ICP/NDT 配准、下采样与几何特征，含架构对比、代码与面试追问链。"
math = true
+++

# pointcloud

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`pointcloud`

## 技能概述

点云是 3D 感知的原始数据（LiDAR/深度相机），无序、稀疏、不规则，不能直接套用图像 CNN。点云学习从 PointNet 开创的直接处理点集开始，发展到层级化（PointNet++）、动态图（DGCNN）、Transformer（Point Transformer）。核心挑战：置换不变性、稀疏性、计算效率。

```mermaid
flowchart TD
    A[点云 N×3] --> B{处理方法}
    B -->|逐点 MLP| C[PointNet<br/>对称函数保证置换不变]
    B -->|层级聚合| D[PointNet++<br/>局部邻域]
    B -->|动态图| E[DGCNN/EdgeConv]
    B -->|注意力| F[Point Transformer]
    C & D & E & F --> G[分类/分割/检测]
    H[配准 ICP/NDT] --> I[点云对齐/建图]
```

## 关键架构

- **PointNet**：逐点 MLP + 最大池化（对称函数保证置换不变性），但缺局部结构。
- **PointNet++**：分层采样 + 邻域聚合，捕捉局部几何。
- **DGCNN（EdgeConv）**：动态构建 kNN 图，边特征聚合，捕捉局部关系。
- **Point Transformer**：自注意力用于点云，向量注意力 + 位置编码。

## 方法对比

| 方法 | 机制 | 局部结构 | 适用 |
|---|---|---|---|
| PointNet | 逐点+池化 | 弱 | 分类/简单分割 |
| PointNet++ | 层级邻域 | 中 | 分割 |
| DGCNN | 动态图 | 强 | 细粒度分割 |
| Point Transformer | 注意力 | 强 | 大规模/复杂 |

## 配准与几何特征

- **ICP**：迭代最近点，最小化对应点距离；初值敏感。
- **NDT**：正态分布变换，把点云拟合成高斯分布再匹配，鲁棒性更好。
- **下采样**：体素栅格/FPS；几何特征：法线、曲率、FPFH 描述子。

## 代码：PointNet 核心骨架

```python
import torch
import torch.nn as nn
class PointNetCls(nn.Module):
    def __init__(self, k=40):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv1d(3,64,1), nn.ReLU(),
                                 nn.Conv1d(64,128,1), nn.ReLU(),
                                 nn.Conv1d(128,1024,1))
        self.fc = nn.Linear(1024, k)
    def forward(self, x):
        feat = self.mlp(x)
        global_feat = feat.max(dim=2)[0]
        return self.fc(global_feat)
```

## 面试追问链

- **Q：点云为什么不能用普通 CNN？** → 点云无序、稀疏、不规则网格，CNN 需规则网格与固定顺序。
- **Q：PointNet 如何保证置换不变性？** → 用最大池化等对称函数聚合所有点特征，输出与输入顺序无关。
- **Q：PointNet 的局限？** → 缺乏局部结构建模；PointNet++ 用层级邻域弥补。
- **Q：DGCNN 的动态图是什么意思？** → 每层根据当前特征重新计算 kNN 邻居建图，边特征随深度动态变化。
- **Q：ICP 的初值敏感怎么解决？** → 用粗配准（FPFH + RANSAC）给初值，或用 NDT/全局优化方法。

## 推荐学习资源

- [PointNet (arXiv:1612.00593)](https://arxiv.org/abs/1612.00593)
- [Dynamic Graph CNN (DGCNN)](https://arxiv.org/abs/1901.00508)
- [Point Transformer](https://arxiv.org/abs/2012.09164)

## 关联技能点

→ `gs`、`nerf`、`det-3d`、`sensors`、`coord`、`depth-est`

