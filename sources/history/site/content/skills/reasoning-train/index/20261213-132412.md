+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "推理模型训练"
skill_id = "reasoning-train"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "CoT 蒸馏、test-time scaling 训练范式、R1 四阶段对齐、PRM vs ORM、安全与推理解耦。"
math = true
+++

# 推理模型训练

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`reasoning-train`

## 技能概述

推理模型训练的目标是让模型在给出最终答案前产生可检验的中间推理过程，并用 verifier、偏好反馈或可验证奖励把"想得更久"转化为"答得更准"。它不只是提示词技巧，而是一整套后训练管线：先获得高质量 CoT 数据，再通过 SFT/蒸馏建立推理行为，再用 RLVR、PRM/ORM 或 self-play 扩大推理搜索能力，最后把安全与有用性重新对齐到推理轨迹上。

主线：**示范轨迹 → 过程/结果验证 → 可验证强化 → 测试时搜索 → 安全解耦**。

```mermaid
flowchart TD
    A[高质量 CoT 示范] --> B[监督微调/蒸馏]
    B --> C[可验证问题集]
    C --> D{奖励信号类型}
    D -->|ORM| E[答案正确性奖励]
    D -->|PRM| F[步骤正确性奖励]
    E --> G[RLVR / GRPO 更新策略]
    F --> G
    G --> H[test-time scaling: 更长 CoT / 多路径搜索]
    H --> I[安全与有用性再对齐]
    I --> J[推理模型]
```

## 核心机制

### 1. CoT 蒸馏与冷启动

教师模型生成多条推理轨迹，经过答案校验、格式清洗、去冗余后作为学生模型的 SFT 数据。关键不是"复制老师"，而是保留**可迁移的推理骨架**：问题拆分、变量引入、中间检查、回溯修正。

冷启动阶段通常控制三件事：
- 轨迹长度分布：避免学生学到无意义的长文本。
- 正确性与可读性：答案正确但推理不可信的样本需要过滤。
- 难度覆盖：把简单题、竞赛题、代码题按能力梯度混合。

### 2. test-time scaling

测试时扩展不再只靠增大参数，而是增加推理阶段计算量。常见形态：
- 单链延长：模型生成更完整的逐步推导。
- 多路径采样：采样 $k$ 条 CoT，按 verifier 或自一致性投票选择。
- 搜索增强：MCTS、beam search、反思重试。
- 工具调用：把计算、检索、代码执行外包给外部工具。

若答案后验写作：
$$
p(y\mid x)=\sum_z p_\theta(z\mid x)\,p(y\mid z,x)
$$
则显式建模 $z$ 的价值在于用搜索或验证逼近高价值推理路径，而不是只学一个直接答案映射。

### 3. R1 式四阶段管线的抽象

可以把 DeepSeek-R1 类方案抽象为四个阶段：

| 阶段 | 目标 | 主要数据/信号 | 风险 |
|---|---|---|---|
| 冷启动 SFT | 建立可读 CoT 格式 | 人工/强模型筛选的推理示范 | 容易过拟合教师风格 |
| 推理 RL | 提升数学/代码正确率 | 可验证答案、规则奖励 | 长度膨胀、 reward hacking |
| 拒绝采样 SFT | 稳定分布、提纯轨迹 | RL 模型中筛出的正确轨迹 | 分布变窄、多样性下降 |
| 全场景再对齐 | 恢复安全与有用性 | 偏好数据、安全约束 | 可能削弱推理深度 |

### 4. PRM 与 ORM

- **ORM（Outcome Reward Model）**：只给最终答案打分，稀疏但容易验证。
- **PRM（Process Reward Model）**：给每一步推理打分， Credit Assignment 更细，但标注和误判成本更高。

RL 目标可写为：
$$
J(\theta)=\mathbb{E}_{z\sim\pi_\theta}\big[r_\phi(z,y,x)\big]-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})
$$
其中 $z$ 是推理轨迹，$r_\phi$ 可以是 ORM、PRM 或规则 verifier。

## 代码骨架：可验证奖励更新

```python
def verify(prompt, completion, answer):
    # 数学题: 符号等价; 代码题: 单测通过率; 逻辑题: 规则验证
    return verifier.check(prompt, completion, answer)

def build_batch(batch):
    items = []
    for x, gold in batch:
        traces = [policy.sample(x) for _ in range(G)]
        rewards = [float(verify(x, t, gold)) for t in traces]
        items.append((x, traces, rewards))
    return items

def train_step(batch):
    items = build_batch(batch)
    loss = grpo_loss(policy, ref_policy, items, beta=0.02)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## 对比表

| 方法 | 监督粒度 | 优点 | 主要缺陷 |
|---|---|---|---|
| CoT SFT | 整条轨迹 | 简单稳定，冷启动快 | 受教师上限约束 |
| CoT 蒸馏 | 教师分布/轨迹 | 可迁移强模型能力 | 风格依赖、版权与覆盖问题 |
| RLVR | 最终结果可验证 | 奖励客观，可扩展 | 只适用于可验证任务 |
| PRM 训练 | 步骤级 | 反馈密集，定位错误 | 标注贵，步骤评价有主观性 |
| test-time search | 推理阶段计算 | 不改权重也能提升正确率 | 延迟与成本显著增加 |

## 面试追问链

- **Q：推理模型和普通 Chat 模型的区别是什么？** → 前者显式训练中间推理过程，并把更多测试时计算用于搜索/验证；后者主要优化直接回答的分布。
- **Q：为什么 RLVR 在数学和代码上特别有效？** → 因为答案或单测可被客观验证，奖励噪声低；开放写作任务缺乏稳定 verifier。
- **Q：PRM 一定优于 ORM 吗？** → 不一定。PRM 反馈更细，但错误步骤标注会引入偏差；ORM 稀疏但实现简单，很多任务配合采样即可取得强基线。
- **Q：推理变长是不是一定更好？** → 不是。长度增长常与难题相关，但也可能来自重复、绕圈或未收敛的搜索，需要长度惩罚和正确性过滤。
- **Q：如何避免推理训练削弱安全性？** → 把安全数据混入各阶段，在最终阶段对有用性、安全与推理能力做多目标对齐，并对推理轨迹本身做安全审计。
- **Q：test-time scaling 与 scaling-law 的关系？** → 前者扩展推理时计算，后者通常讨论训练时参数/数据/算力扩展；两者可以叠加，但成本模型不同。

## 推荐学习资源

- [Chain-of-Thought Prompting Elicits Reasoning in Large Language Models (arXiv:2201.11903)](https://arxiv.org/abs/2201.11903)
- [Tree of Thoughts (arXiv:2305.10601)](https://arxiv.org/abs/2305.10601)
- [Let's Verify Step by Step (arXiv:2305.20050)](https://arxiv.org/abs/2305.20050)
- [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [STaR: Self-Taught Reasoner (arXiv:2203.11135)](https://arxiv.org/abs/2203.11135)

## 关联技能点

→ `sft`、`sft-data`、`distill`、`rlvr`、`grpo`、`rlhf`、`llm-eval`、`safety-align`、`prompt-eng`、`scaling-law`
