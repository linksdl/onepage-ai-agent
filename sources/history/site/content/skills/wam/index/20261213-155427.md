+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界动作模型（WAM）"
skill_id = "wam"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "世界动作模型：联合建模环境动态与动作生成，级联式与 Video DiT + Action DiT 多流耦合。"
math = false
+++

# 世界动作模型（WAM）

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`wam`

## 技能概述

世界动作模型把"世界会怎样变化"和"机器人应该怎么做"放进同一个具身基座模型。相比先预测未来再单独规划动作，WAM 让动作生成受到环境动态约束，也让世界预测理解动作的条件分布。架构上分级联式（先生成视频/未来，再生成动作）与联合式（Video DiT + Action DiT 多流耦合）。

主线：**多模态观测 → 世界动态建模 → 动作流生成 → 联合/级联耦合 → 闭环执行**。

```mermaid
flowchart TD
    A[视觉/语言/本体状态] --> B[共享表征]
    B --> C{架构}
    C -->|级联| D[Video DiT 预测未来]
    D --> E[Action DiT 生成动作]
    C -->|联合| F[Video DiT + Action DiT 多流耦合]
    F --> G[未来与动作联合去噪]
    E --> H[动作执行]
    G --> H
    H --> I[新观测回流]
```

## 核心机制

### 1. 为什么联合建模

机器人动作的效果取决于环境动态：推、拉、碰撞、支撑关系都决定下一步观测。将世界动态与动作生成解耦会丢失这种耦合；联合训练让动作头理解"这个动作会导致什么未来"，提升长程操作与规划一致性。

### 2. 级联式

级联式先预测未来视频/状态，再以预测结果为条件生成动作：
- 优点：模块清晰，视频生成可独立预训练。
- 缺点：预测误差会传给动作，延迟较高。

### 3. 联合式多流

Video DiT 与 Action DiT 在共享 transformer 中并行或交替去噪：
- 视频流建模像素/latent 未来。
- 动作流建模连续 action chunk。
- 通过 cross-attention 或共享 token 交换信息。
- 采样时同步生成未来与动作。

### 4. 训练与评测

训练目标通常包含：
- 视频重建/扩散损失。
- 动作扩散或 flow matching 损失。
- 语言对齐损失。
- 一致性约束：生成的动作应解释预测未来。

评测要看动作成功率、未来预测误差、闭环稳定性和延迟，不能只看视频生成质量。

## 代码骨架

```python
def wam_forward(obs, instruction, noisy_video, noisy_action, t):
    v_tokens = video_dit(noisy_video, t, cond=(obs, instruction))
    a_tokens = action_dit(noisy_action, t, cond=(obs, instruction))
    fused = cross_attend(v_tokens, a_tokens)
    pred_video = video_head(fused)
    pred_action = action_head(fused)
    return pred_video, pred_action
```

工程要点：
- 视频 token 过多会压垮动作流训练，需要压缩。
- 动作流必须经过安全过滤后才能执行。
- 世界预测准确不等于动作正确，需要闭环验证。
- 联合模型的推理延迟要匹配机器人控制频率。

## 对比表

| 架构 | 耦合 | 优点 | 风险 |
|---|---:|---|---|
| 世界模型 + 规划器 | 低 | 模块化 | 误差逐级传递 |
| 级联式 WAM | 中 | 易训练 | 延迟与误差累积 |
| 联合多流 WAM | 高 | 动态-动作一致 | 训练复杂 |
| 端到端 VLA | 中 | 直接优化任务 | 缺少显式未来 |

## 面试追问链

- **Q：WAM 和普通 VLA 的区别？** → WAM 显式建模未来环境动态，并让动作生成与世界变化耦合。
- **Q：级联式为什么会有误差传递？** → 视频预测的小误差会改变动作条件的世界状态。
- **Q：Video DiT + Action DiT 如何耦合？** → 通过共享注意力、cross-attention 或统一 token 流在去噪过程中交换信息。
- **Q：联合训练的风险？** → 多损失尺度冲突、视频 token 主导训练、推理延迟高。
- **Q：如何评测 WAM？** → 闭环任务成功率、动作平滑度、未来预测误差和延迟分层看。
- **Q：WAM 能否替代仿真器？** → 可以辅助预测和规划，但不能替代严格物理仿真与安全验证。

## 推荐学习资源

- [RT-2: Vision-Language-Action Models (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)
- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [Physical Intelligence / π0](https://www.physicalintelligence.company/)
- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)

## 关联技能点

→ `world-model`、`embodied-world-model`、`vla`、`e2e-vla`、`unified-ugp`、`video-tokenizer`

