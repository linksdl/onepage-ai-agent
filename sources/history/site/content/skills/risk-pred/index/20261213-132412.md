+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "风险预测"
skill_id = "risk-pred"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "轨迹风险评估：碰撞概率、TTC、可达集、不确定性传播与风险敏感决策。"
math = true
+++

# 风险预测

> **等级**：高阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`risk-pred`

## 技能概述

风险预测回答的是"这条轨迹有多危险"，而不是"未来会发生什么"。它把预测轨迹、障碍物不确定性、交通/人类行为和后果严重度合并成可决策的风险分数，用于屏蔽危险动作、触发减速、选择保守轨迹或做安全评测。典型 RoboRisk 类方法会同时考虑碰撞概率和碰撞后果，避免只看最近距离造成误判。

主线：**状态预测 → 不确定性建模 → 风险场/碰撞概率 → 严重度加权 → 决策门控**。

```mermaid
flowchart TD
    A[传感器观测] --> B[目标状态预测]
    B --> C[轨迹分布 / 可达集]
    C --> D[碰撞概率估计]
    D --> E[后果严重度估计]
    E --> F[风险分数 R]
    F --> G{超过阈值?}
    G -->|是| H[减速/重规划/接管]
    G -->|否| I[执行轨迹]
```

## 核心机制

### 1. 风险的形式

一条候选轨迹 $\tau$ 的风险可写为期望损失：
$$
R(\tau)=\mathbb{E}_{o\sim p(o\mid h)}\big[C(\tau,o)\,\mathbf{1}\{\min_t d(x_t,o_t)<d_{\mathrm{safe}}\}\big]
$$
其中 $o$ 是其他交通参与者或人的未来状态，$C$ 是后果严重度。工程上常拆成：
- 发生概率 $P_{\mathrm{coll}}$。
- 严重度 $S$，与相对速度、质量、碰撞部位有关。
- 时间折扣，越近的碰撞权重越高。

### 2. 常用指标

- **TTC（Time to Collision）**：保持当前相对运动时多久碰撞。直观但对未来机动敏感。
- **PET（Post Encroachment Time）**：两主体先后占用同一区域的时间差。
- **可达集**：用微分包含或保守动力学边界判断是否存在碰撞可能。
- **风险场**：把障碍物的速度、朝向、道路结构映射成空间风险势能。
- **学习式风险**：从数据中学危险度，覆盖复杂交互，但要额外验证泛化。

### 3. 不确定性来源

- 感知噪声：检测框、深度、跟踪 ID 切换。
- 预测多模态：左转/右转/急刹均有可能。
- 模型误差：自车控制误差与环境变化。
- 交互耦合：自车动作会改变他人行为。

因此风险分数应提供置信区间或分位数，而不是单点值：
$$
R_{q}=\mathrm{Quantile}_q\big(C\cdot \mathbf{1}_{\mathrm{collision}}\big)
$$

## 代码骨架

```python
def time_to_collision(ego_traj, obj_traj, radius=1.5):
    for t, (e, o) in enumerate(zip(ego_traj, obj_traj)):
        if np.linalg.norm(e[:2] - o[:2]) < radius:
            return t * DT
    return float("inf")

def trajectory_risk(ego_traj, predicted_modes, severe_weight):
    risks = []
    for mode, prob in predicted_modes:
        ttc = time_to_collision(ego_traj, mode.trajectory)
        collision = 1.0 if ttc < HORIZON else 0.0
        severity = severe_weight / max(ttc, 0.5)
        risks.append(prob * collision * severity)
    return sum(risks)
```

工程要点：
- 对多模态预测按概率加权，不能只取最可能轨迹。
- 对近距离高风险使用硬约束，不要只依赖软分数。
- 风险阈值要按场景分层：高速、人行横道、倒车、狭窄空间不同。
- 记录触发原因，便于事故复盘和回归测试。

## 对比表

| 方法 | 可解释性 | 覆盖不确定性 | 计算成本 | 典型问题 |
|---|---:|---:|---:|---|
| 最小距离/TTC | 高 | 弱 | 低 | 对静止障碍过保守，对交互变化过敏 |
| 风险场 | 中高 | 中 | 中 | 参数需调，难覆盖复杂博弈 |
| 可达集 | 高 | 强 | 高 | 过于保守，维度高时难实时 |
| 学习式风险 | 中 | 取决于数据 | 中 | OOD 场景失效，需安全兜底 |
| 风险敏感 POMDP | 中 | 强 | 很高 | 状态与动作空间受限 |

## 面试追问链

- **Q：风险预测和轨迹预测的区别？** → 轨迹预测输出未来状态分布，风险预测把分布映射到决策所需的危险程度。
- **Q：为什么最近距离不等于风险？** → 高速接近、行人横穿、碰撞角度都会改变后果；距离相同但严重度不同。
- **Q：如何避免风险模型过于保守？** → 区分"可达但概率极低"与"高概率危险"，使用概率阈值和场景化代价权重。
- **Q：如何处理预测多模态？** → 对每条模态计算风险并按概率加权，同时保留最大风险模态作为安全兜底。
- **Q：RoboRisk 类方法的价值是什么？** → 把概率与严重度统一进可比较的风险指标，便于轨迹选择和安全评测。
- **Q：风险阈值怎么标定？** → 用回放数据、corner case 集和实车接管记录做分层标定，并对误报/漏报分别设指标。

## 推荐学习资源

- [CommonRoad 轨迹规划基准](https://commonroad.in.tum.de/)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [Sutton & Barto: Reinforcement Learning](http://incompleteideas.net/book/the-book-2nd.html)
- [OpenAI Spinning Up: Safety and Exploration 相关章节](https://spinningup.openai.com/en/latest/)

## 关联技能点

→ `ad-safety`、`hri-safety`、`safety-layer`、`traj-pred`、`pred-plan-joint`、`ad-guardrail`、`eval-protocol`、`planning`、`ad-control`
