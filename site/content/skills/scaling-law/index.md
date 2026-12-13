+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "缩放定律"
skill_id = "scaling-law"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "缩放定律：Kaplan/Chinchilla 尺度律、数据-参数-算力配比、过训练与最优计算分配、涌现能力，含公式与面试追问链。"
math = true
+++

# 缩放定律

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`scaling-law`

## 技能概述

缩放定律（Scaling Laws）描述模型性能随**参数量、数据量、算力**增长的规律——训练损失通常随规模按**幂律**下降。它回答一个昂贵但关键的问题：给定算力预算，参数和 token 该怎么配才能最优？Chinchilla 修正了早期"重参数轻数据"的配比，指出**数据和参数应等比例增长**。

主线：**幂律形式 → Kaplan vs Chinchilla → 最优配比 → 过训练 → 涌现与局限**。

```mermaid
flowchart TD
    A[算力预算 C] --> B{如何分配}
    B --> C[Kaplan<br/>重参数 轻数据]
    B --> D[Chinchilla<br/>参数与token等比例]
    C --> E[L = aN^-α + bD^-β + c]
    D --> E
    E --> F[N参数 D数据 C≈6ND]
    F --> G[最优: N∝C^0.5, D∝C^0.5]
    F --> H[过训练<br/>小模型多数据]
    E --> I[涌现能力]
```

## 幂律形式

经验发现，测试损失随参数 $N$、数据 $D$、算力 $C$ 呈幂律下降：
$$L(N)=aN^{-\alpha}+c,\qquad L(D)=bD^{-\beta}+c$$
在对数坐标下近似直线。这意味着性能提升可预测——用小规模实验拟合曲线，外推大模型表现，指导巨额训练决策。算力近似 $C\approx 6ND$（每参数每 token 约 6 次浮点运算）。

## Kaplan vs Chinchilla

- **Kaplan 等（2020）**：结论偏"**优先增大参数**"，建议参数随算力增长快于数据；
- **Chinchilla（DeepMind 2022）**：重新拟合发现之前**严重低估了数据需求**——最优是**参数与 token 近似等比例增长**：$N_{\text{opt}}\propto C^{0.5}$，$D_{\text{opt}}\propto C^{0.5}$，即每参数约 **20 个 token**。Chinchilla-70B（用 1.4T token）以 1/4 参数量超过了 280B 的 Gopher。

| 结论 | 参数:数据 | 代表 |
| --- | --- | --- |
| Kaplan | 偏重参数 | GPT-3 时代 |
| Chinchilla | 等比例（~20 token/参数） | Chinchilla-70B |

## 过训练（Over-training）

Chinchilla 最优是"给定算力算出来的"，但实际应用（尤其推理成本敏感）常用**过训练**：把小模型用远超 Chinchilla 最优的 token 训练（如 7B 模型训 10T token）。这样**单 token 推理成本大幅下降**，且对固定推理预算，小模型常优于"Chinchilla 最优但更大"的模型。Llama-2/3、Qwen 都偏过训练路线。

## 涌现能力

某些能力（few-shot、链式推理、工具使用）在规模超过阈值后**突然出现**，小模型几乎没有——称为涌现（emergent abilities）。但也有研究认为部分是指标不连续造成的假象。涌现让" scaling 能否持续带来质变"成为核心问题。

## 局限与实践

- 幂律外推依赖数据质量，低质数据会破坏规律（见 `embodied-data`）；
- 高质量数据可能枯竭，"数据墙"推动合成数据（见 `data-synth`）与更优配比；
- 推理算子、架构（MoE）、训练技巧也影响有效算力；
- 实际训练用 scaled 实验做 loss 预测，但要结合下游验证。

## 代码：Chinchilla 配比估算

```python
# 概念：给定算力 C (FLOPs)，估算最优参数量与 token 数（Chinchilla 近似）
def chinchilla_opt(C, params_per_token=20):
    # 根据 N_opt ∝ C^0.5 的相对关系估算（常数为示意）
    N_opt = (C / 6) ** 0.5          # 参数量（数量级示意）
    D_opt = params_per_token * N_opt  # token 数
    return N_opt, D_opt

N, D = chinchilla_opt(1e23)
print(f"参数约 {N:.2e}, token 约 {D:.2e}")
```

## 面试追问链

- **Q：缩放定律说什么？** → 损失随参数/数据/算力按幂律下降，可预测地外推大模型性能。
- **Q：Chinchilla 纠正了什么？** → 之前低估数据量；最优是参数与 token 等比例增长（~20 token/参数）。
- **Q：算力 C≈6ND 怎么理解？** → 训练每参数每 token 约 6 次浮点运算（前反向），估算训练成本。
- **Q：为什么要过训练？** → 降低推理成本：小模型多训 token，固定推理预算下更划算。
- **Q：什么是涌现能力？** → 规模过阈值后突然出现的能力（few-shot/CoT），小模型没有。
- **Q：数据质量对 scaling 的影响？** → 幂律依赖高质量数据，低质数据使规律失效，需清洗/配比（见 `embodied-data`）。
- **Q：数据墙是什么？** → 高质量文本接近耗尽，推动合成数据/更好数据利用。
- **Q：MoE 如何改变 scaling？** → 用更少激活参数换更大总容量，改变"参数-算力"关系（见 `llm-system`）。

## 推荐学习资源

- [Scaling Laws（Kaplan）](https://arxiv.org/abs/2001.08361)
- [Chinchilla 论文](https://arxiv.org/abs/2203.15556)
- [ Emergent Abilities 论文](https://arxiv.org/abs/2206.07682)

## 关联技能点

→ `dist-train`、`embodied-data`、`synthetic-data`、`slm`、`llm-system`、`pt-data`

