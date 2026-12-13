+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "物理理解评测"
skill_id = "physics-eval"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "物理理解评测：物理常识一致性、Physics-IQ 类基准、世界模型物理保真度评估、反事实与因果推理测试，含基准对比与面试追问链。"
math = false
+++

# physics-eval

> **等级**：进阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`physics-eval`

## 技能概述

世界模型/视频生成模型"看起来真实"不等于"懂物理"。物理理解评测专门检验模型是否学到物理规律：物体是否遵循重力、碰撞、守恒，是否理解因果与反事实。Physics-IQ 等基准通过对比生成视频与真实物理过程的吻合度打分，是评估世界模型物理保真度的关键。

```mermaid
flowchart TD
    A[初始场景 + 动作] --> B[世界模型生成未来]
    A --> C[真实物理模拟/视频]
    B --> D[对比: 物体轨迹/碰撞/状态]
    C --> D
    D --> E[物理一致性得分]
    E --> F[反事实测试: 改变条件看预测]
    F --> G[因果理解评估]
```

## 评测维度

| 维度 | 检验内容 | 方法 |
|---|---|---|
| 常识一致 | 重力/支撑/碰撞是否合理 | 生成视频 vs 真实对比 |
| 守恒律 | 动量/能量是否守恒 | 轨迹物理量统计 |
| 反事实 | 改变初始条件预测是否正确 | 干预实验 |
| 因果 | 是否理解因果而非相关 | 因果基准 |

## Physics-IQ 类基准

给模型看物理场景初始状态，让它预测后续演化，与真实物理视频/模拟对比。指标包括帧级相似度、物体轨迹误差、事件检测（碰撞/落地时刻）。关键是区分"视觉像"和"物理对"——画面清晰但物体违反重力依然得低分。

## 代码：物理一致性评估骨架

```python
def physics_consistency_score(pred_frames, real_frames, detector):
    visual = lpips(pred_frames, real_frames).mean()
    pred_traj = detector.track(pred_frames)
    real_traj = detector.track(real_frames)
    traj_err = trajectory_mse(pred_traj, real_traj)
    event_err = event_timing_diff(pred_frames, real_frames)
    return {'visual': visual, 'traj': traj_err, 'event': event_err}
```

## 面试追问链

- **Q：为什么要专门评测物理理解？** → 视觉真实感指标（FID/清晰度）无法反映模型是否遵守物理规律；世界模型价值在于正确预测物理世界。
- **Q：反事实测试为什么重要？** → 检验模型是否学到因果机制而非表面相关；改变条件后正确预测才说明真懂。
- **Q：如何区分"看起来真"和"物理对"？** → 对比物体轨迹、碰撞时刻、守恒量等物理量，而不只看像素相似度。
- **Q：物理评测的难点？** → 真实物理真值难获取、生成随机性大、速度/力等细粒度量难从视频估计。
- **Q：物理保真度和下游任务的关系？** → 高保真世界模型能作为仿真器训练策略、做规划，物理错误会误导下游决策。

## 推荐学习资源

- [Physics-IQ 基准](https://arxiv.org/search/?query=Physics-IQ+benchmark&searchtype=all)
- [World Model 评测综述](https://arxiv.org/search/?query=world+model+evaluation+physical&searchtype=all)
- [视频生成物理一致性研究](https://arxiv.org/search/?query=video+generation+physics+consistency&searchtype=all)

## 关联技能点

→ `wfm`、`world-model`、`eval-protocol`、`video-tokenizer`、`video-curation`、`wm-rollout-drift`

