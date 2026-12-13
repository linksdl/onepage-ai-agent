+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "自回归解码策略"
skill_id = "decode-strategy"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "自回归解码策略：Greedy/Beam Search、Temperature/Top-k/Top-p 采样、Repetition Penalty，确定性与多样性权衡调参，含对比表与面试追问链。"
math = false
+++

# 自回归解码策略

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`decode-strategy`

## 技能概述

LLM 逐 token 生成时，**解码策略**决定每一步如何从词表概率分布中选下一个 token，直接影响输出的**确定性/多样性、质量/创造性**。两大流派：**确定性搜索**（Greedy、Beam Search）总选最可能的，适合事实性/结构化任务；**随机采样**（Temperature、Top-k、Top-p/Nucleus）引入随机性，适合创意/开放生成。还有 Repetition Penalty 等抑制重复。调参本质是**在确定性与多样性间权衡**——太确定则呆板重复，太随机则胡言乱语。它与推理参数、提示工程（`prompt-eng`）配合影响输出（见 `llm-system`）。

主线：**概率分布 → 确定性搜索 → 随机采样 → 重复抑制 → 场景化调参**。

```mermaid
flowchart TD
    A[模型输出 logits] --> B[softmax → 概率分布]
    B --> C{解码方式}
    C -->|确定性| D[Greedy / Beam Search]
    C -->|随机| E[Temperature 缩放]
    E --> F[Top-k 截断]
    F --> G[Top-p Nucleus 截断]
    G --> H[采样]
    D & H --> I[Repetition/Frequency Penalty]
    I --> J[输出 token → 下一步]
```

## 确定性搜索

- **Greedy**：每步选概率最高的 token。简单快速，但容易陷入局部最优、重复、缺乏多样性；
- **Beam Search**：每步保留 top-B 条候选序列（beam width B），按累积对数概率保留最优 B 条，最后选总分最高。B 越大越可能找到全局更优序列，但更慢且可能生成通用/无聊的高概率文本；
- **长度惩罚**：Beam 的分数随长度累积，需对长度归一化避免偏好短句。

## 随机采样

| 参数 | 作用 | 效果 |
| --- | --- | --- |
| Temperature | 缩放 logits（$p_i\propto e^{z_i/T}$） | T→0 近似 greedy，T↑ 分布更平（更多样） |
| Top-k | 只在概率最高的 k 个 token 中采样 | k 小更聚焦，k 大更多样 |
| Top-p（Nucleus） | 在累积概率达 p 的最小 token 集合中采样 | 动态候选数，比固定 k 更自适应 |
| Repetition Penalty | 降低已出现 token 的概率 | 抑制重复（但过高会生僻） |
| Frequency/Presence Penalty | 按频率/是否出现过惩罚 | 控制重复与话题 |

**Temperature** 作用于 softmax 前：$z_i/T$，T<1 让分布更尖锐（高概率更突出），T>1 更平缓。**Top-p** 通常比 Top-k 更鲁棒（候选数随分布自适应），实践中常 Temperature + Top-p 组合。

## 确定性与多样性权衡

| 任务 | 推荐策略 |
| --- | --- |
| 事实问答/代码/抽取 | Greedy 或低 Temperature、小 Top-p |
| 翻译/摘要 | Beam Search（适度 B） |
| 创意写作/头脑风暴 | 高 Temperature、Top-p 0.9 |
| 对话 | 中等 Temperature + Top-p + 重复惩罚 |

**注意**：采样不提升模型的"知识正确性"，只改变从已有分布中怎么取——幻觉问题要靠 RAG/工具/训练解决（见 `prompt-eng`、`eval-protocol`）。重复/退化往往是模型或解码参数问题（Beam 更易重复，可加 penalty）。

## 采样与推理效率

- 采样策略影响不了单步计算量（都要算完整分布），但 Beam Search 的 B 倍序列会放大计算；
- **投机解码**（speculative decoding）用小模型草拟、大模型验证，不改变输出分布但加速（见 `llm-system`）；
- 批处理时不同采样参数需分组（见 `latency-tuning`）。

## 面试追问链

1. **Q**：Temperature 如何影响生成？
   **A**：Temperature 缩放 logits（除以 T）后再 softmax。T<1 使分布尖锐、输出更确定（接近 greedy）；T>1 使分布平缓、更多样。T→0 等价于贪心。
2. **Q**：Top-k 和 Top-p 的区别？
   **A**：Top-k 固定只在概率最高的 k 个 token 中采样；Top-p（nucleus）在累积概率达到 p 的最小集合中采样，候选数随分布自适应。Top-p 通常更鲁棒，二者常与 Temperature 组合。
3. **Q**：Beam Search 为什么可能产生无聊/重复文本？
   **A**：它总选高概率路径，而高概率往往是安全通用的表达（"非常好""众所周知"），导致输出缺乏创造性、重复套话。创意任务更适合采样。
4. **Q**：采样参数能解决幻觉吗？
   **A**：不能根本解决。采样只决定"从模型已有概率分布里怎么取"，不增加知识正确性。幻觉需靠 RAG 注入事实、工具验证、训练数据质量等手段（见 `prompt-eng`、`eval-protocol`）。

## 推荐学习资源

- [Hugging Face 生成策略文档](https://huggingface.co/docs/transformers/main/en/generation_strategies)
- [Top-p 采样论文 (arXiv:1904.09751)](https://arxiv.org/abs/1904.09751)
- [Nucleus Sampling 讲解](https://arxiv.org/abs/1904.09751)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)

## 关联技能点

`llm-system`（推理系统）、`prompt-eng`（提示词工程）、`latency-tuning`（时延吞吐调优）、`eval-protocol`（评测协议）、`cost-ctrl`（成本治理）、`triton`（kernel 优化）。
