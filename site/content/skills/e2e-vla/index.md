+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "端到端 VLA 自驾"
skill_id = "e2e-vla"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "端到端 VLA 自驾：感知到控制一体化、UniAD/VAD/UAD 模块化端到端、驾驶 VLA 与世界模型路线、数据格式与闭环评测，含架构对比、代码与面试追问链。"
+++

# 端到端 VLA 自驾

> **等级**：进阶 ｜ **子领域**：端到端与学习范式 ｜ **技能 ID**：`e2e-vla`

## 技能概述

传统自动驾驶是"感知-预测-规划-控制"分模块串联，模块间靠人工定义的接口传递，信息逐层损失、误差逐层累积。端到端方案把从传感器数据到驾驶动作（或轨迹）做成一个可训练的整体，用数据驱动替代手工规则。这条线经历了：**模块化端到端（UniAD/VAD）→ 完全端到端（传感器直达控制）→ 驾驶 VLA / 世界模型**（把大模型的推理与生成能力引入驾驶）。

```mermaid
flowchart TD
    A[原始传感器<br/>多相机/雷达/LiDAR] --> B[模块化端到端<br/>UniAD/VAD/UAD<br/>感知→预测→规划联合]
    A --> C[完全端到端<br/>传感器直达轨迹/控制]
    B --> D[驾驶 VLA<br/>视觉-语言-动作<br/>ORION/ReCogDrive 类]
    C --> D
    D --> E[世界模型路线<br/>生成式仿真 + 闭环]
    E --> F[数据闭环 + 影子模式评测]
```

## 技术路线对比

| 路线 | 代表 | 特点 | 权衡 |
|---|---|---|---|
| 模块化端到端 | UniAD / VAD / UAD | 保留中间表征、任务联合训练、可解释性较好 | 仍是 pipeline，接口人为定义 |
| 完全端到端 | 传感器直达控制 | 信息无损、结构简单 | 可解释性差、数据需求大 |
| 驾驶 VLA | ORION / OccLLaMA / ReCogDrive | 引入语言推理与大模型先验 | 实时性与车端算力挑战 |
| 世界模型 | 生成式驾驶仿真 | 预测未来、闭环评估 | 保真度与可控性 |

- **UniAD**：统一把感知、建图、跟踪、预测、规划放进一个 Transformer 骨架，任务间用 query 交互。
- **VAD**：用矢量化的场景表征（vectorized scene representation）做端到端规划，比栅格化更紧凑。
- **驾驶 VLA**：把驾驶动作当作"语言 token"生成，借助 VLM 的世界知识与推理能力处理长尾场景。

## 数据格式与评测

- **数据**：多相机环视 + 自车状态 + 导航指令 → 输出未来轨迹/控制量；数据集如 nuScenes、nuPlan、OpenScene。
- **评测**：开环（轨迹拟合 L2 误差）与闭环（仿真中碰撞率、路线完成度）结合；开环指标易被"拟合平均值"欺骗，闭环才是真实驾驶能力。
- **闭环**：影子模式回放、CARLA/nuPlan 闭环仿真，衡量安全性与舒适度。

## 代码：端到端规划输出骨架

```python
def e2e_plan(bev_features, nav_cmd, planner):
    # bev_features: BEV 编码器输出的多尺度特征
    # nav_cmd: 高层导航指令（转弯/直行）
    ego_future = planner(bev_features, nav_cmd)   # (T, 3): x, y, yaw
    # 后处理：平滑 + 动力学可行性检查
    traj = smooth_and_check(ego_future)
    return traj

# 训练：模仿专家轨迹 + 闭环 DAgger 式数据聚合
loss = traj_l2(pred, expert) + collision_penalty + comfort_reg
```

## 面试追问链

- **Q：什么是端到端自动驾驶？** → 从传感器输入直接学驾驶输出（轨迹/控制），用一条可优化网络替代感知-预测-规划-控制的手工流水线。
- **Q：端到端的优势与风险？** → 优势是信息无损传递、全局优化；风险是可解释性差、长尾安全难保证、数据需求大。
- **Q：UniAD/VAD 的核心思想？** → 用统一 query/token 表征串联感知与规划，让各任务共享特征、端到端联合优化。
- **Q：驾驶 VLA 和普通 VLA 的区别？** → 面向驾驶场景，输入多相机时序 + 导航意图，输出轨迹/控制，强调安全、实时与闭环评测。
- **Q：为什么需要闭环评测？** → 开环只看单帧拟合，无法反映策略对自身误差的累积与交互后果；闭环在仿真中实测完成率与安全性。

## 推荐学习资源

- [UniAD: Planning-oriented Autonomous Driving](https://arxiv.org/abs/2212.10156)
- [VAD: Vectorized Scene Representation for Efficient Autonomous Driving](https://arxiv.org/abs/2303.12077)
- [OpenDriveLab 端到端自动驾驶综述](https://github.com/OpenDriveLab/Awesome-End-to-End-Autonomous-Driving)

## 关联技能点

→ `e2e-ad`（端到端自驾基础）、`driving-fm`（驾驶基础模型）、`vla`（VLA 范式）、`world-model`（世界模型）、`traj-pred`（轨迹预测）、`ad-control`（车辆控制）、`ad-datasets`（数据集与闭环评测）
