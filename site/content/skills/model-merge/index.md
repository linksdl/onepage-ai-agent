+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型融合"
skill_id = "model-merge"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "模型融合：权重平均、Task Arithmetic、TIES/DARE、mergekit 与 LoRA 合并，含公式、对比表与面试追问链。"
math = true
+++

# 模型融合

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`model-merge`

## 技能概述

模型融合（Model Merging）不训练新模型，而是**把多个已有模型的权重叠加起来**得到一个新模型，兼具多个模型的能力——零额外训练成本、无需原始数据。它基于"同一预训练基座微调出的模型在权重空间有线性mode连通性"的发现。代表方法：权重平均、Task Arithmetic、TIES/DARE、SLERP，工具是 mergekit。

主线：**为什么能融合 → 权重平均/SLERP → Task Arithmetic → TIES/DARE → 实践与局限**。

```mermaid
flowchart TD
    A[同基座多微调模型] --> B{融合方法}
    B --> C[简单平均<br/>Model Soup]
    B --> D[SLERP<br/>球面插值]
    B --> E[Task Arithmetic<br/>θ+λ·Σtask vector]
    B --> F[TIES/DARE<br/>稀疏化+去冗余合并]
    C & D & E & F --> G[融合模型<br/>多能力 零训练]
    G --> H[评测各任务能力]
```

## 为什么能融合

从同一预训练模型微调出的不同模型，通常落在**同一损失盆地**（mode connectivity），权重间近似线性连通，直接插值不会掉进高损失区。于是权重的线性组合往往保留甚至增强各模型能力（"模型汤 Model Soup"）。

## 融合方法

**权重平均 / Model Soup**：对多个微调模型权重取平均 $\bar\theta=\frac1n\sum_i\theta_i$，常能提升鲁棒性与泛化。

**SLERP（球面线性插值）**：在两个权重向量间沿球面插值（而非直线），更好保持权重范数与语义，适合两模型融合：
$$\theta=\frac{\sin((1-t)\Omega)}{\sin\Omega}\theta_1+\frac{\sin(t\Omega)}{\sin\Omega}\theta_2$$

**Task Arithmetic**：把微调相对基座的变化当**任务向量** $\tau_i=\theta_i-\theta_{\text{base}}$，融合时叠加：$\theta=\theta_{\text{base}}+\lambda\sum_i\tau_i$。$\lambda$ 控制叠加强度，可用正负向量做能力增删。

**TIES / DARE**：直接叠加任务向量会有**参数干扰**（不同任务向量符号冲突）。TIES 裁剪小值、解决符号冲突、只合并同号；DARE 随机丢弃大部分参数增量再缩放，减少冗余冲突。

| 方法 | 思路 | 特点 |
| --- | --- | --- |
| 平均/Soup | 权重均值 | 简单、鲁棒 |
| SLERP | 球面插值 | 保范数、两模型 |
| Task Arithmetic | 叠加任务向量 | 可增删能力 |
| TIES/DARE | 稀疏去冲突 | 多任务更稳 |

## 实践与工具

**mergekit** 是主流工具，支持上述方法、分层配置融合系数、`merge` 不同架构（需同基座/兼容）。常用来：合并多个领域微调模型（数学+代码+中文）、合并 LoRA（见 `lora`）、移除不需要的能力（负向 task vector）。融合后必须**全面评测**各任务，防止能力互相覆盖（见 `llm-eval`）。

**局限**：依赖同基座/相近架构；融合系数需搜索；能力可能冲突此消彼长；对差异过大的模型无效。

## 代码：Task Arithmetic 概念

```python
# 概念：task vector 叠加融合
# theta_base, theta_a, theta_b 为同基座微调后的权重字典
def task_arithmetic(base, models, lam=0.5):
    merged = {}
    for k in base:
        tv = sum(m[k] - base[k] for m in models)      # 累加任务向量
        merged[k] = base[k] + lam * tv
    return merged

# SLERP 两模型插值（概念）
# merged = slerp(theta_a, theta_b, t=0.5)
```

## 面试追问链

- **Q：模型融合为什么可行？** → 同基座微调模型在同一损失盆地、权重近似线性连通，插值不掉坑。
- **Q：Task Arithmetic 的核心思想？** → 把微调增量视为任务向量，叠加/相减实现能力组合/移除。
- **Q：TIES/DARE 解决什么？** → 多任务向量直接叠加有参数干扰/符号冲突，稀疏化去冗余更稳。
- **Q：SLERP 比线性插值好在哪？** → 沿球面插值保持权重范数，语义更合理。
- **Q：模型融合的成本优势？** → 零训练、无需原始数据，只做权重运算。
- **Q：融合的局限？** → 需同基座/相近架构、系数要调、能力可能冲突、差异大模型无效。
- **Q：mergekit 做什么？** → 标准化多种融合方法与分层配置，一键合并模型。
- **Q：怎么验证融合效果？** → 在多个任务基准上全面评测，确认能力保留/提升（见 `llm-eval`）。

## 推荐学习资源

- [Task Arithmetic 论文](https://arxiv.org/abs/2212.06793)
- [TIES 论文](https://arxiv.org/abs/2311.03099)
- [mergekit GitHub](https://github.com/arcee-ai/mergekit)
- [Model Soups 论文](https://arxiv.org/abs/2203.05485)

## 关联技能点

→ `lora`（LoRA 合并）、`sft`（微调来源）、`distill`（对比）、`llm-eval`（融合评估）、`hf-stack`（模型托管）、`slm`（小模型组合）
