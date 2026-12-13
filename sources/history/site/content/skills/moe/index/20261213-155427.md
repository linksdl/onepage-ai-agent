+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MoE"
skill_id = "moe"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "混合专家 MoE：稀疏门控路由、Top-k 选择、专家负载均衡、稀疏推理与训练稳定性，含公式、对比表与面试追问链。"
math = true
+++

# MoE（混合专家）

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`moe`

## 技能概述

混合专家（Mixture of Experts）用**稀疏激活**替代稠密计算：把 FFN 换成多个"专家"子网络，每个 token 只路由到少数专家（Top-k），模型总参数可以很大但每个 token 的计算量很小——**用参数换算力**。GPT-4（传闻）、Mixtral、DeepSeek 等大模型都采用 MoE。核心：路由机制、负载均衡、稀疏通信。

主线：**稀疏激活思想 → 门控路由 → 负载均衡 → 稀疏训练/推理 → 与稠密模型对比**。

```mermaid
flowchart TD
    A[输入 token] --> B[门控网络 Router<br/>给每个专家打分]
    B --> C[Top-k 选择专家<br/>如 Top-2]
    C --> D1[专家 1]
    C --> D2[专家 2]
    D1 & D2 --> E[加权合并输出]
    E --> F[下一层]
    B --> G[负载均衡损失<br/>避免专家塌缩]
    H[稀疏 MoE] --> I[总参数大 激活参数小]
```

## 稀疏激活

稠密 Transformer 的 FFN 对每个 token 都算全部参数。MoE 把 FFN 替换成 $E$ 个专家 $\{f_i\}$ 加一个门控网络：
$$\mathbf{y}=\sum_{i=1}^{E} g_i(\mathbf{x})\cdot f_i(\mathbf{x})$$
门控 $g_i$ 稀疏（多数为 0），只激活 Top-k 个（k=1/2）。这样总参数 $E\times$ 大，但每 token FLOPs 接近稠密模型的小 FFN——**参数量与计算量解耦**（见 `scaling-law`）。

## 路由与负载均衡

**门控路由**：线性层给每个专家打分，softmax 后取 Top-k 归一化作权重。路由是离散选择、不可微，靠门控分数传梯度。

**负载均衡**是关键难点：若不约束，路由会塌缩到少数专家（富者愈富）。做法：
- **辅助损失（load balancing loss）**：鼓励专家被均匀使用；
- **容量因子（capacity factor）**：限制每个专家处理的 token 数，超出的 token 被 drop 或溢出路由；
- **噪声注入**：给路由分数加噪声促均衡；
- **专家并行（EP）**：不同专家放不同 GPU，all-to-all 通信分发 token。

## 训练与推理

- **训练**：稀疏激活 + 专家并行，通信（all-to-all）是瓶颈；负载不均导致 GPU 空等（掉队专家）；需容量与均衡调优；
- **推理**：只激活部分专家，速度快、显存需装下全部专家（或用专家卸载）；
- **与稠密对比**：同等算力 MoE 能承载更多参数/知识，但显存占用大、通信复杂、训练不稳。

| 维度 | 稠密模型 | MoE |
| --- | --- | --- |
| 每 token 计算 | 全部参数 | Top-k 专家 |
| 总参数 | = 计算量相关 | 远大于激活量 |
| 显存 | 装全部参数 | 装全部专家（大） |
| 训练 | 简单稳定 | 通信/均衡复杂 |

代表：Switch Transformer（Top-1）、Mixtral 8x7B（Top-2）、DeepSeekMoE（细粒度专家+共享专家）。

## 代码：Top-k 路由概念

```python
import torch, torch.nn.functional as F
def moe_route(x, router, experts, k=2):
    # x: [T, d] token; router: 线性门控; experts: 专家列表
    scores = router(x)                          # [T, E]
    topk_v, topk_i = torch.topk(scores, k, dim=-1)     # 选 Top-k 专家
    gates = F.softmax(topk_v, dim=-1)           # 归一化权重
    out = torch.zeros_like(x)
    for j in range(k):
        idx = topk_i[:, j]
        for e in range(len(experts)):
            mask = (idx == e)
            if mask.any():
                out[mask] += gates[mask, j:j+1] * experts[e](x[mask])
    return out
```

## 面试追问链

- **Q：MoE 的核心思想？** → 稀疏激活：多个专家但每 token 只用 Top-k，参数量与计算量解耦。
- **Q：MoE 为什么能"参数多但算力省"？** → 每个 token 只算少数专家，总参数大但单 token FLOPs 小。
- **Q：为什么要负载均衡？** → 防止路由塌缩到少数专家（富者愈富），保证所有专家被充分利用。
- **Q：辅助损失怎么工作？** → 惩罚专家使用不均，鼓励 token 均匀分配到各专家。
- **Q：容量因子是什么？** → 限制每个专家处理的 token 上限，超出的丢弃或溢出，防过载。
- **Q：MoE 训练的瓶颈？** → 专家并行 all-to-all 通信、负载不均导致 GPU 空等、训练不稳。
- **Q：MoE 推理显存为什么大？** → 虽然每 token 只激活少数专家，但所有专家参数都要驻留显存。
- **Q：MoE 和稠密模型怎么选？** → 追求参数/知识容量用 MoE；追求训练简单、显存有限用稠密（见 `scaling-law`）。

## 推荐学习资源

- [Switch Transformer 论文](https://arxiv.org/abs/2101.03961)
- [Mixtral 8x7B 论文](https://arxiv.org/abs/2401.04088)
- [ST-MoE 论文](https://arxiv.org/abs/2202.08906)

## 关联技能点

→ `scaling-law`、`transformer`、`dist-train`、`llm-system`、`slm`

