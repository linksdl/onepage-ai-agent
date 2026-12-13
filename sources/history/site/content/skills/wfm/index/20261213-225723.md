+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界基础模型（WFM）"
skill_id = "wfm"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 5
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

→ `cosmos`、`world-model`、`wfm`、`video-tokenizer`、`synthetic-data`、`sim2real`

<!-- merge:wfm -->

## 并入：世界模型原生预训练

### 技能概述

世界模型有两种构建范式：一是从一开始就用动作条件、物理一致的数据做原生预训练；二是拿通用视频生成器做后训练改造。前者更贴近具身任务，但数据和算力门槛高；后者复用成熟生成模型，但容易保留"视觉好看、物理不准"的偏见。Kairos 类工作强调原生预训练对具身基础模型的重要性。

主线：**范式选择 → 数据构成 → 目标函数 → 物理先验 → 迁移效率与成本权衡**。

```mermaid
flowchart TD
    A[范式选择] --> B{原生预训练}
    A --> C{视频生成器后训练}
    B --> D[动作/状态条件数据]
    B --> E[物理一致性目标]
    B --> F[具身任务对齐]
    C --> G[复用视觉生成先验]
    C --> H[物理数据微调]
    C --> I[纠正生成偏见]
    D --> J[世界基础模型]
    G --> J
```

### 核心机制

#### 1. 原生预训练

数据从一开始就包含：
- 动作条件与状态转移。
- 接触/碰撞/支撑等物理事件。
- 多视角与时间连续性。
- 机器人或人类交互轨迹。

目标不只要重建像素，还要学到可泛化的动态规律。

#### 2. 后训练改造

从视频扩散/自回归模型出发：
- 复用图像质量和语义先验。
- 加入动作 token 或条件分支。
- 用物理数据微调。
- 用 verifier/仿真反馈修正。

优势是起点强，缺点是模型已有偏好难彻底改掉。

#### 3. 权衡维度

| 维度 | 原生预训练 | 后训练改造 |
|---|---|---|
| 数据要求 | 需大量具身数据 | 可借通用视频 |
| 物理一致性 | 更可能内建 | 需纠正 |
| 训练成本 | 高 | 较低 |
| 视觉质量 | 需专门优化 | 通常较好 |
| 下游迁移 | 更贴近机器人 | 取决于适配质量 |

#### 4. 评测判据

- 动作条件响应是否准确。
- 预测未来是否遵守基本物理。
- 长程 rollout 漂移速度。
- 下游策略相对基线的提升。
- 对新物体/场景的泛化。

### 代码骨架

```python
def train_objective(batch, model, mode):
    if mode == "native":
        # 动作条件 + 状态一致性 + 视频重建
        return (video_loss + lambda_action * action_cond_loss
                + lambda_phys * physics_consistency_loss(batch))
    else:
        # 后训练：保留生成损失，加物理与动作适配
        return video_loss + lambda_adapt * action_adapt_loss
```

工程要点：
- 原生路线数据策展比模型结构更关键。
- 后训练路线要防止模型用视觉捷径完成任务。
- 两条路线都需真机 heldout 任务验证。
- 物理一致性 loss 的设计决定模型能否用于规划。

### 对比表

| 场景 | 推荐路线 | 原因 |
|---|---|---|
| 有大规模真机/仿真交互数据 | 原生预训练 | 动态先验更准确 |
| 数据少但视觉生成资源丰富 | 后训练改造 | 起点强、成本低 |
| 关注视觉合成质量 | 后训练改造 | 生成先验好 |
| 关注闭环控制与规划 | 原生预训练 | 动作条件更内建 |

### 面试追问链

- **Q：原生预训练的核心优势？** → 从数据与目标函数层就把动作和物理动态内建，而不是事后适配。
- **Q：后训练改造为什么保留视觉偏见？** → 通用视频生成目标更偏好视觉真实，未必遵守物理因果。
- **Q：Kairos 类工作强调什么？** → 具身世界模型应从预训练范式上考虑动作条件与物理一致性。
- **Q：物理一致性 loss 怎么设计？** → 约束接触、物体恒存、运动连续性和动作-结果因果。
- **Q：两条路线能否融合？** → 可以，用通用模型初始化再做原生式动作条件预训练与后训练校正。
- **Q：如何判断哪条路线更适合？** → 看数据规模、下游任务、物理一致性要求和算力预算。

### 推荐学习资源

- [Kairos 相关论文与项目](https://arxiv.org/abs/2410.13827)
- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)

### 关联技能点

→ `wfm`、`wfm`、`cosmos`、`world-model`、`video-tokenizer`、`video-curation`

<!-- merge:wfm -->

## 并入：WFM 下游定制

### 技能概述

世界基座模型具备通用物理动态先验，但落到具体机器人、场景和任务时仍需后训练：把通用"会生成合理未来"的能力，收窄为对特定本体动作、接触规律和任务目标可靠的世界模型。Post-trained WFM 的价值在于用较小数据成本获得专用预测器、仿真器或策略训练环境，而不是从零训练一个世界模型。

主线：**通用 WFM → 场景/本体数据收集 → 条件化微调 → 物理一致性校正 → 下游验证**。

```mermaid
flowchart TD
    A[通用世界基座模型] --> B[下游数据: 场景/动作/任务]
    B --> C[条件化微调]
    C --> D[物理一致性校正]
    D --> E{专用 WFM}
    E --> F1[策略训练环境]
    E --> F2[预测与规划]
    E --> F3[合成数据生成]
    F1 --> G[真机/仿真验证]
    F2 --> G
    F3 --> G
```

### 核心机制

#### 1. 为什么要后训练

- 通用 WFM 见过大量视频，但未必懂特定夹爪、轮胎或人形关节。
- 任务关心的物理细节不同：抓取看接触，驾驶看交互，人形看平衡。
- 通用生成目标偏好视觉真实，下游需要动作条件和状态一致性。

#### 2. 微调数据

需要覆盖：
- 目标本体动作与状态轨迹。
- 场景中的物体、材质、光照和布局。
- 成功/失败样本，尤其接触与恢复片段。
- 统一的动作、相机和时间戳定义。

数据规模不必与预训练同量级，但必须命中下游分布。

#### 3. 微调策略

- 全量微调：表达力强但成本高、易灾难遗忘。
- LoRA/Adapter：低成本注入场景/本体适配。
- 条件 token：显式加入 robot id、task id、scene id。
- 多目标：扩散重建 + 动作一致性 + 短程状态预测。
- 课程：先静态场景，再动态交互和接触。

#### 4. 验证

- 预测误差：短程/长程状态误差。
- 动作条件响应：不同动作是否产生合理未来差异。
- 物理一致性：接触、物体恒存、稳定性。
- 下游收益：策略在真实或高保真仿真中的成功率。

### 代码骨架

```python
def posttrain_wfm(base_wfm, data, adapter="lora"):
    model = attach_adapter(base_wfm, adapter)
    for batch in data:
        cond = build_condition(batch.obs, batch.action, batch.task_id)
        loss = model.diffusion_loss(batch.future, cond=cond)
        loss += physics_consistency_loss(model, batch)
        loss.backward()
        optimizer.step()
    return model
```

工程要点：
- 后训练数据必须保持动作/状态/时间戳严格一致。
- Adapter 版本要和本体/场景版本绑定。
- 长程 rollout 漂移要单独评测。
- 后训练模型输出到控制链路前仍需安全过滤。

### 对比表

| 策略 | 成本 | 适配强度 | 风险 |
|---|---:|---:|---|
| Prompt/条件工程 | 低 | 低 | 难改物理规律 |
| LoRA/Adapter | 中 | 中高 | 需管理多适配器 |
| 部分微调 | 高 | 高 | 遗忘通用能力 |
| 全量微调 | 最高 | 最高 | 成本与过拟合 |

### 面试追问链

- **Q：通用 WFM 为什么不直接可用？** → 它缺乏特定本体动作和场景接触规律的校准。
- **Q：LoRA 为什么适合 WFM 下游定制？** → 以较低成本注入领域适配，同时保留基座能力。
- **Q：如何避免灾难遗忘？** → 混少量通用数据、冻结主干、使用正则和早停。
- **Q：后训练数据需要失败样本吗？** → 需要，尤其恢复和临界接触场景。
- **Q：如何判断后训练成功？** → 看短/长程预测误差和下游策略成功率，而不只看视频质量。
- **Q：WFM 输出能直接控制机器人吗？** → 不能，应作为预测/规划辅助，最终动作经控制器与安全层。

### 推荐学习资源

- [NVIDIA Cosmos 论文 (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [LoRA (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685)

### 关联技能点

→ `wfm`、`wfm`、`cosmos`、`world-model`、`sft-data`、`synthetic-data`

<!-- merge:wfm -->

## 并入：理解-生成-预测统一架构

### 技能概述

统一架构试图在一个模型里同时完成理解、生成和预测：理解任务输出语言/标签，生成任务输出图像或视频，预测任务推断未来状态。传统做法是多个专用模型拼接，而 Mixture-of-Transformers（MoT）和统一 token 空间让不同模态/任务共享主干，同时保留任务特定参数路径。目标是获得更强的跨任务迁移与一致的 world model。

主线：**统一 token 化 → 多任务混合训练 → MoT 参数隔离/共享 → 统一推理接口**。

```mermaid
flowchart TD
    A[文本/图像/视频/动作] --> B[统一 tokenizer]
    B --> C[共享 Transformer 主干]
    C --> D1[理解头: 问答/检测]
    C --> D2[生成头: 图像/视频]
    C --> D3[预测头: 未来状态/动作]
    D1 --> E[统一任务路由]
    D2 --> E
    D3 --> E
    F[MoT 专家/参数子集] --> C
```

### 核心机制

#### 1. 统一 token 空间

把文本、图像 patch、视频帧、动作和状态都映射到同一 token 序列：
- 理解：输入图像/文本，输出语言或结构化标签。
- 生成：输入条件，输出图像/视频 token。
- 预测：输入历史状态，输出未来状态或动作 token。

统一带来共享表征，但也带来任务冲突：不同目标的梯度方向可能相互干扰。

#### 2. Mixture-of-Transformers

MoT 在共享注意力/主干中保留模态或任务特定的参数子集：
- 共享层学通用结构和跨模态对齐。
- 特定层/专家处理模态特有统计。
- 路由方式可以是显式模态 id，也可以是 learned routing。

相比全共享，MoT 降低负迁移；相比完全独立，仍保留知识共享。

#### 3. 训练目标

- 语言/理解：交叉熵。
- 图像/视频：扩散损失或 token 交叉熵。
- 预测：未来状态回归或动作 token CE。
- 多任务权重：按 loss 尺度、梯度冲突或任务优先级调整。

#### 4. 推理与评测

统一模型通过任务 token/指令路由到不同输出头。评测不能只看单一任务指标，还要看：
- 跨任务迁移是否发生。
- 是否出现任务干扰。
- 生成与预测的一致性。
- 推理成本是否可控。

### 代码骨架

```python
def forward_unified(batch):
    tokens = tokenizer.encode_multimodal(batch)
    hidden = transformer.forward(tokens, expert_mask=batch.modality_mask)
    if batch.task == "understanding":
        return understanding_head(hidden)
    if batch.task == "generation":
        return diffusion_head(hidden)
    if batch.task == "prediction":
        return future_head(hidden)
```

工程要点：
- tokenizer 设计决定统一的上限。
- 多任务 loss 尺度差异大，需要监控每任务梯度。
- MoT 参数隔离能缓解冲突，但增加显存和路由复杂度。
- 统一模型不一定优于专用模型，要结合部署成本评估。

### 对比表

| 架构 | 共享程度 | 优点 | 风险 |
|---|---:|---|---|
| 多模型拼接 | 低 | 各任务最优 | 无统一表征 |
| 全共享单模型 | 高 | 迁移强 | 负迁移/冲突 |
| MoT | 中 | 平衡共享与隔离 | 实现复杂 |
| MoE | 可变 | 容量大 | 负载均衡难 |

### 面试追问链

- **Q：统一模型的最大收益是什么？** → 共享表征与任务间迁移，减少多套系统割裂。
- **Q：统一 token 空间难点？** → 不同模态信息密度和目标不同，token 化会损失结构。
- **Q：MoT 和 MoE 的区别？** → MoT 通常按模态/任务组织参数路径，MoE 按 token 动态选择专家。
- **Q：多任务为什么会互相伤害？** → 梯度方向冲突、loss 尺度差异和数据分布不一致。
- **Q：如何判断统一是否有效？** → 对比专用模型基线与跨任务迁移增益，观察是否出现任务退化。
- **Q：世界基座模型和普通多模态模型的区别？** → 前者显式建模状态转移与未来预测，而不仅是静态理解/生成。

### 推荐学习资源

- [World Models (arXiv:1803.10122)](https://arxiv.org/abs/1803.10122)
- [NVIDIA Cosmos (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie: Generative Interactive Environments (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)
- [Mixture-of-Transformers 相关工作](https://arxiv.org/abs/2402.07871)

### 关联技能点

→ `world-model`、`embodied-world-model`、`cosmos`、`vlm`、`video-underst`、`t2v`
