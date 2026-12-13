+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界模型 rollout 漂移"
skill_id = "wm-rollout-drift"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "世界模型长时程 rollout 漂移：误差累积、理论界与漂移控制。"
math = true
+++

# 世界模型 rollout 漂移

> **等级**：高阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`wm-rollout-drift`

## 技能概述

世界模型自回归 rollout 时，每一步预测误差都会成为下一步输入，误差可能指数放大或缓慢漂移。短程预测看起来很准，长程却产生物体变形、状态偏移和因果错乱。理解漂移来源、建立粗略误差界，并用重锚定、混合真实观测和短程规划控制漂移，是世界模型可用于决策的前提。

主线：**单步误差 → 自回归累积 → 状态分布偏移 → 漂移度量 → 重锚定与短程化**。

```mermaid
flowchart TD
    A[真实状态 s_t] --> B[模型预测 f_hat]
    B --> C[预测状态 s_hat_t+1]
    C --> D[误差 δ_t]
    D --> E[下一步输入 s_hat_t+1]
    E --> B
    F[真实观测重锚定] --> E
    G[短程 horizon 限制] --> B
```

## 核心机制

### 1. 误差累积

若模型一步转移为 $\hat f$，真实转移为 $f$，局部误差有界：
$$
\|\hat f(s)-f(s)\|\le \epsilon
$$

若系统 Lipschitz 常数为 $L$，经过 $H$ 步粗略有：
$$
\|s_H-\hat s_H\|\lesssim \epsilon\frac{L^H-1}{L-1}
$$

当 $L>1$ 时误差指数放大；当 $L<1$ 时系统具有收缩性，漂移较小。这个界很粗，但解释了为什么接触/碰撞等不稳定动态最难预测。

### 2. 漂移来源

- 模型函数误差：结构或参数不准。
- 观测误差：初始状态不完整。
- 分布偏移：预测状态离开训练分布。
- 隐状态误差： latent 变量累积偏差。
- 动作条件误差：动作执行与预测假设不一致。

### 3. 度量

- 状态误差：MAE/RMSE，按时间步画出漂移曲线。
- 分布误差：FVD、MMD 或特征距离。
- 任务指标： rollout 生成轨迹的成功率是否下降。
- 临界事件：接触、碰撞、状态切换发生的时间是否偏移。

### 4. 控制策略

- 缩短 rollout horizon，频繁用真实观测重锚定。
- Observation-conditioned rollout：每步以真实观测校正。
- Teacher forcing 与 scheduled sampling 结合训练。
- 误差模型/残差校正。
- 在规划中只使用短程预测，长程用搜索/记忆补全。

## 代码骨架

```python
def rollout_with_reanchor(model, obs, actions, horizon, reanchor_every=3):
    pred = []
    state = obs
    for t, a in enumerate(actions[:horizon]):
        if t > 0 and t % reanchor_every == 0:
            state = get_real_observation()  # 重锚定
        state = model.predict_next(state, a)
        pred.append(state)
    return pred
```

工程要点：
- 先画误差-步数曲线，再决定 horizon。
- 对接触事件单独统计时间偏移。
- 长程生成好看不代表可用于规划。
- 真机闭环验证是最终判据。

## 对比表

| 策略 | 漂移控制 | 成本 | 适用 |
|---|---:|---:|---|
| 短 horizon | 强 | 低 | 在线规划 |
| 重锚定 | 强 | 中 | 真机闭环 |
| Scheduled sampling | 中 | 中 | 训练阶段 |
| 残差校正 | 中高 | 中 | 模型偏差稳定 |
| 长程自回归 | 弱 | 低 | 生成演示 |

## 面试追问链

- **Q：为什么世界模型会漂移？** → 自回归把上一步误差带入下一步，且预测状态可能离开训练分布。
- **Q：Lipschitz 常数说明什么？** → 系统对扰动放大或收缩的速度，决定误差累积趋势。
- **Q：哪些动态最容易漂移？** → 接触、碰撞、摩擦切换和欠驱动平衡。
- **Q：FVD 低就说明可规划吗？** → 不一定，还要看状态误差、因果事件和任务成功率。
- **Q：重锚定为什么有效？** → 定期用真实观测替换预测状态，切断误差累积链。
- **Q：如何选择 rollout horizon？** → 用误差-步数曲线和下游任务指标确定可接受长度。

## 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Learning to Model the World (arXiv:2002.05180)](https://arxiv.org/abs/2002.05180)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Model-Based RL 综述](https://arxiv.org/abs/1809.01515)

## 关联技能点

→ `world-model`、`wfm`、`model-rl`、`s2r-gap`、`sim2real`、`closed-loop-eval`

