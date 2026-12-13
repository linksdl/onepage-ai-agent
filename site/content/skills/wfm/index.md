+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界基础模型（WFM）"
skill_id = "wfm"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "世界基础模型：面向物理 AI 的全模态 WFM、后训练、仿真与合成数据。"
math = false
+++

# 世界基础模型（WFM）

> **等级**：高阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`wfm`

## 技能概述

世界基础模型（World Foundation Model）面向物理 AI，学习通用的环境动态：物体如何移动、接触如何发生、动作如何改变未来。与世界模型相比，WFM 强调大规模预训练、全模态输入（视频、文本、动作、深度/姿态）和可迁移到仿真、合成数据、规划等多个下游。NVIDIA Cosmos 类工作展示了 WFM 在物理 AI 数据生成与后训练中的基础作用。

主线：**海量物理视频 → 全模态预训练 → 后训练适配 → 仿真/合成数据/规划下游**。

```mermaid
flowchart TD
    A[海量视频与动作数据] --> B[数据策展与 token 化]
    B --> C[WFM 预训练]
    C --> D1[后训练: 物理一致性]
    C --> D2[下游: 世界仿真]
    C --> D3[下游: 合成数据]
    C --> D4[下游: 规划/预测]
    D2 --> E[策略训练与评测]
    D3 --> E
    D4 --> E
```

## 核心机制

### 1. 全模态输入

WFM 不只吃视频，还会融合：
- 文本描述与任务指令。
- 机器人动作或人类动作。
- 深度、光流、分割、位姿等几何信号。
- 多视角与传感器数据。

这让模型能学习"在动作条件下的未来变化"，而不是无条件视频生成。

### 2. 预训练目标

- 视频/潜变量扩散或自回归损失。
- 文本-视频对齐。
- 动作条件化损失。
- 物理一致性约束：接触、碰撞、物体恒存。
- 多任务权重平衡。

### 3. 后训练

通用视频生成器并不天然懂物理。后训练通过：
- 高质量物理数据微调。
- 规则/verifier 反馈。
- 仿真一致性损失。
- 真机失败样本回流。

把"看起来像"推向"物理上对"。

### 4. 下游用途

- 世界仿真：快速生成可交互环境。
- 合成数据：产出带标注的视频/轨迹。
- 策略预训练：让 agent 在 learned world 中练习。
- 规划评估： rollout 候选动作的未来。

## 代码骨架

```python
def wfm_rollout(wfm, initial_frame, actions, horizon):
    context = {"frame": initial_frame, "text": task_text}
    frames = []
    for a in actions[:horizon]:
        next_latent = wfm.predict(context, action=a)
        frame = wfm.decode(next_latent)
        frames.append(frame)
        context = {"frame": frame, "text": task_text}
    return frames
```

工程要点：
- rollout 会漂移，短程使用更可靠。
- 合成数据必须经过物理有效性和下游任务验证。
- 全模态训练要处理缺失模态与时间戳对齐。
- WFM 不能替代真实世界安全验证。

## 对比表

| 类型 | 目标 | 优势 | 局限 |
|---|---|---|---|
| 视频生成模型 | 视觉真实 | 画面质量高 | 物理一致性弱 |
| 世界模型 | 状态转移 | 可规划 | 数据/本体受限 |
| WFM | 通用物理动态 | 可迁移多任务 | 训练成本极高 |
| 物理仿真器 | 精确动力学 | 可控可验证 | 覆盖与真实感有限 |

## 面试追问链

- **Q：WFM 和普通视频生成模型区别？** → WFM 显式强调动作条件、物理动态和下游迁移，不只追求视觉真实。
- **Q：为什么需要全模态？** → 物理动态常由动作、语言、几何和视觉共同决定。
- **Q：WFM 如何用于合成数据？** → 在动作/语言条件下生成带上下文的视频轨迹，再配标签训练策略。
- **Q：WFM 的 rollout 为什么漂移？** → 自回归误差累积和物理约束不完整。
- **Q：后训练解决什么？** → 把通用生成偏好校正到物理一致和任务相关分布。
- **Q：如何评测 WFM？** → 看物理一致性、动作条件响应、下游策略提升和长程漂移，而不只看 FVD。

## 推荐学习资源

- [NVIDIA Cosmos 论文 (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [视频数据策展与 Cosmos 数据管线](https://developer.nvidia.com/cosmos)

## 关联技能点

→ `cosmos`、`world-model`、`unified-ugp`、`video-tokenizer`、`synthetic-data`、`sim2real`

