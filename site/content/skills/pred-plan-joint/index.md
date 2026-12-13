+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "预测规划联合"
skill_id = "pred-plan-joint"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "预测-规划联合优化：交互建模、博弈论决策、多模态预测与规划的端到端联合，含框架、对比表与面试追问链。"
math = true
+++

# pred-plan-joint

> **等级**：高阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`pred-plan-joint`

## 技能概述

传统自动驾驶把"预测他车未来轨迹"和"规划自车轨迹"分开做，但二者互相影响——自车规划会改变他车反应（交互）。预测-规划联合优化把两者放进一个框架：预测考虑自车意图的影响，规划考虑他车的不确定性，用博弈论/联合优化建模交互。这是从被动预测走向主动交互决策的关键。

```mermaid
flowchart TD
    A[场景: 自车+他车] --> B[交互建模<br/>博弈/注意力]
    B --> C[多模态轨迹预测<br/>他车可能怎么走]
    C --> D[联合优化<br/>自车轨迹 + 预测]
    D --> E[考虑不确定性/风险]
    E --> F[输出规划轨迹]
    F -.影响.-> B
```

## 交互建模

- **博弈论**：把驾驶看成多人博弈，纳什均衡/Stackelberg 博弈建模交互决策。
- **注意力机制**：用 Transformer 注意力建模自车与他车交互关系（Wayformer 等）。
- **多模态预测**：输出他车多条可能轨迹 + 概率，规划时考虑所有可能（风险/不确定性）。

## 方法对比

| 方法 | 交互建模 | 特点 |
|---|---|---|
| 分离式 | 无 | 简单、忽略交互影响 |
| 联合注意力 | Transformer 交互 | 端到端、表达力强 |
| 博弈论 | 均衡求解 | 理论清晰、计算复杂 |
| 规划引导预测 | 自车意图条件 | 预测更贴合规划 |

## 代码：联合优化目标骨架

```python
def joint_objective(ego_traj, pred_trajs, pred_probs, w):
    plan_cost = comfort(ego_traj) + efficiency(ego_traj)
    risk = sum(p * collision_cost(ego_traj, pt)
               for pt, p in zip(pred_trajs, pred_probs))
    return plan_cost + w['risk'] * risk
```

## 面试追问链

- **Q：为什么要预测-规划联合？** → 分离式忽略自车规划对他车的影响；联合建模能产生更交互感知、更安全的决策。
- **Q：博弈论在驾驶里怎么用？** → 把多车交互建模为博弈，求均衡解作为各车策略，捕捉"你让我也让"的交互行为。
- **Q：多模态预测为什么重要？** → 未来不确定，单一轨迹丢失可能性；多模态+概率让规划能权衡风险。
- **Q：联合优化的挑战？** → 计算复杂、多模态组合爆炸、交互建模难验证；需采样/近似。
- **Q：规划如何"引导"预测？** → 把自车意图作为预测条件，预测"如果我这样走，他车会怎样"，让规划贴合实际反应。

## 推荐学习资源

- [Wayformer: Motion Forecasting via Attention](https://arxiv.org/abs/2207.05844)
- [博弈论交互规划研究](https://arxiv.org/search/?query=game+theoretic+interactive+planning+autonomous+driving&searchtype=all)
- [端到端自动驾驶综述](https://github.com/OpenDriveLab/Awesome-End-to-End-Autonomous-Driving)

## 关联技能点

→ `traj-pred`、`mpc`、`ad-control`、`e2e-ad`、`ad-trajopt`、`metrics`

