+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界模型"
skill_id = "world-model"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "世界模型：视频生成式场景合成与隐式规划，自驾与具身通用，扩散/自回归两条路线。"
math = true
+++

# 世界模型

> **等级**：高阶 ｜ **子领域**：端到端与学习范式 ｜ **技能 ID**：`world-model`

## 技能概述

世界模型学习环境如何随时间变化，并在内部模拟"如果采取某个动作，未来会怎样"。在自驾与具身智能中，它既可以用于生成式场景合成，也可以作为隐式规划器：模型根据候选动作 rollout 未来，选择结果更好的动作。主流实现有扩散式和自回归两条路线，前者擅长连续视频/状态生成，后者便于统一 token 建模和长序列推理。

主线：**观测编码 → 动作条件化 → 未来生成/状态预测 → 候选评估 → 隐式规划**。

```mermaid
flowchart TD
    A[当前观测与历史] --> B[世界模型编码器]
    B --> C{生成路线}
    C -->|扩散| D[Video DiT / Diffusion]
    C -->|自回归| E[Token Transformer]
    D --> F[未来视频/状态 rollout]
    E --> F
    G[候选动作] --> B
    F --> H[结果评分/规划]
    H --> I[执行动作]
```

## 核心机制

### 1. 模型目标

给定历史观测 $o_{\le t}$ 与动作 $a_t$，预测未来：
$$
\hat o_{t+1:t+H}=f_\theta(o_{\le t},a_{t:t+H})
$$

可以是像素/视频生成，也可以是 latent state 转移。评测重点不只是图像质量，还包括动作条件响应、状态预测误差和任务成功率。

### 2. 扩散路线

扩散世界模型通过去噪生成未来视频或 latent：
- 擅长连续、多模态未来。
- 能建模接触和视觉细节。
- 采样成本和长程漂移是主要问题。

Video DiT 类模型常把视频压缩到 token/latent，再用 diffusion transformer 生成。

### 3. 自回归路线

自回归模型把未来离散成 token 序列逐步预测：
- 与语言模型架构统一。
- 适合长程计划和符号化状态。
- 量化误差和误差累积更明显。

### 4. 隐式规划

世界模型可作为规划器：对每个候选动作 rollout 未来，用价值模型、规则或 verifier 评估，再选最优动作。它不同于显式规划器，不枚举完整符号状态空间，而是在 learned latent space 中搜索。

## 代码骨架

```python
def world_model_plan(world, obs, candidate_actions, scorer, horizon=8):
    best = None
    for actions in candidate_actions:
        future = world.rollout(obs, actions, horizon)
        score = scorer.score(future, actions)
        if best is None or score > best[0]:
            best = (score, actions)
    return best[1]
```

工程要点：
- rollout 误差随 horizon 累积，规划应使用短程和重锚定。
- 生成式世界模型必须验证物理一致性，不能只看画面。
- 候选动作数量受延迟限制。
- 输出动作仍需控制器与安全层。

## 对比表

| 维度 | 扩散世界模型 | 自回归世界模型 |
|---|---|---|
| 输出 | 视频/latent | token 序列 |
| 生成质量 | 高 | 中高 |
| 长程一致性 | 需控制漂移 | 误差累积明显 |
| 架构统一 | 中 | 高 |
| 规划适配 | 短程 rollout | token 搜索 |

## 面试追问链

- **Q：世界模型和视频生成模型的区别？** → 世界模型强调动作条件、状态转移和可规划性；视频生成主要追求视觉质量。
- **Q：世界模型如何用于规划？** → 对候选动作 rollout 未来，评估哪个未来更符合任务目标。
- **Q：扩散和自回归路线如何选？** → 看重连续视觉质量和多模态未来选扩散；看重统一 token 与长序列建模选自回归。
- **Q：世界模型为什么适合自驾？** → 可以预测他车/行人交互和不同驾驶动作的未来风险。
- **Q：世界模型为什么适合具身？** → 能模拟动作后果，减少真机试错。
- **Q：最大风险是什么？** → 预测看起来合理但物理上错误，导致规划基于幻觉。

## 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [Model-Based Reinforcement Learning 综述](https://arxiv.org/abs/1809.01515)

## 关联技能点

→ `wfm`、`cosmos`、`video-tokenizer`、`diffusion`、`planning`、`model-rl`、`embodied-world-model`、`sim2real`
