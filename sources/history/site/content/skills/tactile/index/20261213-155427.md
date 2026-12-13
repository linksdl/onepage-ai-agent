+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "触觉传感"
skill_id = "tactile"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "视触传感：GelSight/DIGIT 接触形变、力估计、滑移检测与视触融合策略。"
math = true
+++

# 触觉传感

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`tactile`

## 技能概述

视觉告诉机器人"物体在哪里"，触觉告诉它"接触是否真的发生、力有多大、是否要滑落"。GelSight/DIGIT 类视触传感器用内窥相机观察弹性胶层变形，从图像反推接触区域、法向力、切向力和滑移趋势。它特别适合透明物体、遮挡抓取、插孔装配和柔软物体操作。

主线：**接触成像 → 形变估计 → 力/滑移推断 → 视触融合 → 控制与策略学习**。

```mermaid
flowchart TD
    A[弹性胶层接触物体] --> B[内部相机采集形变图像]
    B --> C[标定基线/光照校正]
    C --> D[光流/形变场估计]
    D --> E[接触区域与深度图]
    E --> F[法向力/切向力/滑移估计]
    F --> G[与视觉/本体状态融合]
    G --> H[抓取控制/策略输入]
```

## 核心机制

### 1. 视触传感原理

- 弹性胶层接触物体后发生形变。
- 内部相机观察标记点或纹理变化。
- 通过图像差与光流估计接触区域与形变场。
- 由形变场反推接触几何、力大小与滑动趋势。

典型传感器如 GelSight、DIGIT 提供高分辨率局部接触图像，比单纯力矩传感器更接近"指尖视觉"。

### 2. 可估计量

- 接触区域与中心。
- 接触法向与剪切方向。
- 力大小近似（需标定）。
- 接触面朝向与物体局部几何。
- 微滑移 incipient slip。

### 3. 标定

- 已知力/位移下的响应标定。
- 接触几何标定：用标准压头建立形变-深度映射。
- 温度与老化补偿。
- 与相机/机器人基座的外参标定。

### 4. 视触融合

视觉负责全局目标与规划，触觉负责接触瞬间：
$$
a_t=\pi(o_{\mathrm{vis}}, o_{\mathrm{tactile}}, q, \dot q)
$$

触觉信息可用于：
- 抓取稳定性判断。
- 滑移检测与重抓。
- 插入/旋拧等接触丰富任务。
- 力控闭环与 damage avoidance。

## 代码骨架

```python
def tactile_features(tactile_img, baseline):
    flow = optical_flow(baseline, tactile)
    contact_mask = deformation_magnitude(flow) > threshold
    force_est = calibrate_force(flow, calibration_matrix)
    slip_score = temporal_variance(flow)
    return {"mask": contact_mask, "force": force_est, "slip": slip}
```

工程要点：
- 触觉图像对光照和老化敏感，需定期重新标定。
- 仿真触觉仍然困难，真实数据通常不可替代。
- 与视觉对齐需要明确传感器外参。
- 滑移检测应触发重抓或降速，而不是只作为日志。

## 对比表

| 传感器 | 输出 | 优势 | 局限 |
|---|---|---|---|
| GelSight | 高分辨率形变图像 | 接触几何清晰 | 标定复杂、易磨损 |
| DIGIT | 紧凑视触图像 | 易集成 | 力估计需校准 |
| 力/力矩传感器 | 六维力 | 直接测量 | 空间分辨率低 |
| 关节电流 | 间接力估计 | 成本低 | 摩擦/惯性影响大 |
| 电容阵列 | 压力分布 | 薄型 | 布线与标定复杂 |

## 面试追问链

- **Q：视触传感器为什么适合抓取？** → 它能提供接触区域形状、法向和滑移线索，弥补视觉遮挡。
- **Q：触觉和力传感器如何互补？** → 触觉分辨率高，力传感器量纲明确；融合能同时获得局部接触和整体力。
- **Q：滑移如何检测？** → 观察接触图案的时间变化、剪切变形和高频振动。
- **Q：触觉仿真为什么难？** → 接触形变、材质和光场耦合复杂，真实感与计算成本冲突。
- **Q：触觉策略如何训练？** → 真实数据采集 + 自监督/模仿学习，或用简化触觉仿真预训练后真机微调。
- **Q：触觉信号如何进策略？** → 编码为图像 patch、力向量或 latent token 与视觉/本体状态融合。

## 推荐学习资源

- [GelSight 项目主页](https://gelsight.csail.mit.edu/)
- [DIGIT 触觉传感器项目](https://digit.berkeley.edu/)
- [Tactile Learning 相关综述](https://arxiv.org/abs/2203.14329)
- [Modern Robotics: Manipulation 章节](http://modernrobotics.us/)

## 关联技能点

→ `contact-mech`、`grasp-6dof`、`dexterous`、`sensors`、`multisensor-calib`、`ro-control`

