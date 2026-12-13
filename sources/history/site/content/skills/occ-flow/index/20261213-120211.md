+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "占用流预测"
skill_id = "occ-flow"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "占用流预测：Occupancy Grid 与 Occupancy Flow、时序占用演化、场景流与可行驶空间预测，含对比表与面试追问链。"
math = true
+++

# 占用流预测

> **等级**：进阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`occ-flow`

## 技能概述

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

## 占用栅格

把 3D 空间划成体素网格，模型预测每个体素的**占据概率**（有的还预测语义类别）。相比 3D 框：
- 能表示任意形状障碍物（不依赖框假设）；
- 细粒度描述可行驶空间；
- 输出量大（体素数多），计算与存储昂贵。

代表工作：Occupancy Networks、MonoScene（单目）、BEVDet-Occ（见 `bev`）。

## 场景流与 Occupancy Flow

**场景流（Scene Flow）**：每个点/体素的 3D 运动矢量 $(v_x,v_y,v_z)$，描述"这个东西在往哪动"。Occupancy Flow 把 occupancy 与 flow 结合：给当前占据的体素预测流矢量，把体素按流"推"到未来位置，得到未来占用分布。这样既知道"现在哪里被占"，也知道"未来哪里会被占"。

数学上，体素中心 $\mathbf{p}$ 经流 $\mathbf{f}$ 移到 $\mathbf{p}+\Delta t\cdot\mathbf{f}$，聚集所有移动后的体素得到未来 occupancy。

## 时序演化与应用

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

## 代码：流推动体素概念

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

## 面试追问链

- **Q：Occupancy 比 3D 框的优势？** → 描述任意形状障碍物、细粒度可行驶空间，不依赖框假设。
- **Q：Occupancy Flow 是什么？** → 给每个占据体素预测3D运动流，推动体素得到未来占用分布。
- **Q：场景流怎么表示？** → 每个点/体素的3D速度矢量，描述运动方向与大小。
- **Q：为什么需要预测未来占用？** → 规划需要知道未来哪里安全，提前避让（见 `traj-pred`/`path-planning`）。
- **Q：Occupancy 的代价？** → 输出量大、计算/存储昂贵，分辨率与成本权衡。
- **Q：纯视觉能否做 occupancy？** → 可以（MonoScene/BEVDet-Occ），但深度/遮挡带来精度挑战。
- **Q：怎么评估 occupancy flow？** → occupancy IoU、未来占用精度、场景流 EPE、下游规划增益。
- **Q：Occupancy 和端到端驾驶的关系？** → 作为统一环境表征直接喂给规划器（见 `e2e-ad`）。

## 推荐学习资源

- [Occupancy Networks 论文](https://arxiv.org/abs/1905.04610)
- [MonoScene 论文](https://arxiv.org/abs/2206.00651)
- [nuScenes Occupancy 任务](https://www.nuscenes.org/)

## 关联技能点

→ `bev`（鸟瞰表征）、`cv-det`（3D 检测）、`traj-pred`（轨迹预测）、`e2e-ad`（端到端驾驶）、`path-planning`（规划）、`cv-seg`（分割）
