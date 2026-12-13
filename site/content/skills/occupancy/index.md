+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Occupancy"
skill_id = "occupancy"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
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

## 关联技能点

→ `bev`、`det-3d`、`pointcloud`、`gs`、`traj-pred`、`sensors`

<!-- merge:occupancy -->

## 并入：占用流预测

### 技能概述

传统 3D 检测只用框描述目标，遇到异形障碍物（散落物、施工锥、植物）就无能为力。**占用栅格（Occupancy）**把空间体素化，预测每个体素是否被占据，能描述任意形状；**占用流（Occupancy Flow）**进一步预测每个体素未来会往哪移动（3D 流场），从而推断未来时刻的占用分布。这是纯视觉/激光方案里"通用障碍物 + 运动预测"的前沿方向（见 `bev`/`traj-pred`）。

主线：**占用栅格 → 场景流/Occupancy Flow → 时序演化预测 → 应用与评估**。

```mermaid
flowchart TD
    A[传感器输入<br/>多相机/LiDAR] --> B[BEV/体素特征]
    B --> C[Occupancy 预测<br/>每个体素占据概率+语义]
    B --> D[Flow 预测<br/>每个体素3D运动矢量]
    C & D --> E[占用流<br/>推动体素 → 未来占用]
    E --> F[未来时序占用序列]
    F --> G[应用<br/>可行驶空间/碰撞预警/规划]
    F --> H[评估<br/>IoU/未来占用精度]
```

### 占用栅格

把 3D 空间划成体素网格，模型预测每个体素的**占据概率**（有的还预测语义类别）。相比 3D 框：
- 能表示任意形状障碍物（不依赖框假设）；
- 细粒度描述可行驶空间；
- 输出量大（体素数多），计算与存储昂贵。

代表工作：Occupancy Networks、MonoScene（单目）、BEVDet-Occ（见 `bev`）。

### 场景流与 Occupancy Flow

**场景流（Scene Flow）**：每个点/体素的 3D 运动矢量 $(v_x,v_y,v_z)$，描述"这个东西在往哪动"。Occupancy Flow 把 occupancy 与 flow 结合：给当前占据的体素预测流矢量，把体素按流"推"到未来位置，得到未来占用分布。这样既知道"现在哪里被占"，也知道"未来哪里会被占"。

数学上，体素中心 $\mathbf{p}$ 经流 $\mathbf{f}$ 移到 $\mathbf{p}+\Delta t\cdot\mathbf{f}$，聚集所有移动后的体素得到未来 occupancy。

### 时序演化与应用

- **多步预测**：递归应用 flow 或直接预测多帧 occupancy，得到未来时空占用序列；
- **可行驶空间**：未来占用为空的区域即安全可行驶区（见 `path-planning`）；
- **碰撞预警**：结合自车轨迹（见 `traj-pred`）判断未来是否与占用区域冲突；
- **端到端规划**：占用表征直接喂给规划器（见 `e2e-ad`）。

| 方法 | 输出 | 特点 |
| --- | --- | --- |
| 3D 检测 | 框 | 紧凑、只覆盖规则目标 |
| Occupancy | 体素占据 | 任意形状、细粒度 |
| Occupancy Flow | 占据+运动 | 未来演化预测 |

评估：occupancy IoU、未来占用预测精度、场景流 end-point-error（EPE）、以及对规划的下游增益。

### 代码：流推动体素概念

```python
import numpy as np
# 概念：当前占据体素 + 流矢量 → 未来占用
occ = np.random.rand(20, 20, 8) > 0.7     # 当前占用体素网格 [x,y,z]
flow = np.zeros((*occ.shape, 3))          # 每个体素的3D流
flow[occ] = np.random.randn(occ.sum(), 3) * 0.1
dt = 1.0
future_occ = np.zeros_like(occ)
idx = np.argwhere(occ)
for p in idx:
    q = np.round(p + dt * flow[tuple(p)]).astype(int)   # 推动到未来位置
    if all(0 <= q[i] < occ.shape[i] for i in range(3)):
        future_occ[tuple(q)] = True
print("当前占用:", occ.sum(), "未来占用:", future_occ.sum())
```

### 面试追问链

- **Q：Occupancy 比 3D 框的优势？** → 描述任意形状障碍物、细粒度可行驶空间，不依赖框假设。
- **Q：Occupancy Flow 是什么？** → 给每个占据体素预测3D运动流，推动体素得到未来占用分布。
- **Q：场景流怎么表示？** → 每个点/体素的3D速度矢量，描述运动方向与大小。
- **Q：为什么需要预测未来占用？** → 规划需要知道未来哪里安全，提前避让（见 `traj-pred`/`path-planning`）。
- **Q：Occupancy 的代价？** → 输出量大、计算/存储昂贵，分辨率与成本权衡。
- **Q：纯视觉能否做 occupancy？** → 可以（MonoScene/BEVDet-Occ），但深度/遮挡带来精度挑战。
- **Q：怎么评估 occupancy flow？** → occupancy IoU、未来占用精度、场景流 EPE、下游规划增益。
- **Q：Occupancy 和端到端驾驶的关系？** → 作为统一环境表征直接喂给规划器（见 `e2e-ad`）。

### 推荐学习资源

- [Occupancy Networks 论文](https://arxiv.org/abs/1905.04610)
- [MonoScene 论文](https://arxiv.org/abs/2206.00651)
- [nuScenes Occupancy 任务](https://www.nuscenes.org/)

### 关联技能点

→ `bev`、`cv-det`、`traj-pred`、`e2e-ad`、`path-planning`、`cv-seg`
