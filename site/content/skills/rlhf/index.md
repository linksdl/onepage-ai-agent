+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RLHF"
skill_id = "rlhf"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "RLHF 基于人类反馈的强化学习：SFT→奖励模型→PPO 三阶段，把模型输出对齐到人类偏好。含偏好数据与奖励建模、PPO 采样/反馈/学习循环与四模型、对齐税、RLAIF/Constitutional AI、DPO/GRPO 等无 RM/免 critic 替代路线，以及从 InstructGPT 到 DeepSeek-R1 的对齐演化。"
math = true
+++

# RLHF 基于人类反馈的强化学习

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`rlhf`

## 技能概述

RLHF（Reinforcement Learning from Human Feedback）是把语言模型输出**对齐到人类偏好与价值观**的核心技术。SFT 教会模型"按格式作答"，但回答得好不好、是否符合人类期望，还需要引入人类的偏好信号来进一步优化——这就是 RLHF 要做的事。

经典 RLHF 是一个三阶段流水线：**先 SFT，再Train一个奖励模型（RM）学习人类偏好，最后用 PPO 按 RM 给的分更新策略模型**。它催生了 InstructGPT、ChatGPT 等一系列对话模型，是"对齐"这门工程的起点。

一句话记住 RLHF：**人类对多个回答排序 → 训一个打分器 → 让模型学着拿高分**。

近两年 RLHF 的边界被不断改写：DPO 直接消掉了奖励模型，GRPO 又去掉了 PPO 里的 critic，RLAIF 用 AI 反馈替代人工标注，DeepSeek-R1 甚至用可验证规则奖励做纯 RL 训练。理解这些变体各自省掉了经典流水线里的哪一环，是面试的高频考法。

## 三阶段经典流水线

InstructGPT 确立的 RLHF 标准流程分三步，每一步的产物都是下一步的输入：

```mermaid
flowchart LR
  A[预训练底座] --> B[① SFT<br/>人工示范问答]
  B --> C[② 奖励模型 RM<br/>人类对多回答排序]
  C --> D[③ PPO 强化学习<br/>RM 打分驱动更新]
  D --> E[对齐后的模型]
  style A stroke-dasharray: 5 5
```

1. **SFT**：收集一批 prompt 及人工写的高质量回答，监督微调预训练底座，得到能遵循指令的初始策略模型 $\pi^{\text{SFT}}$。
2. **奖励建模**：对每个 prompt 让 SFT 模型生成 4–9 个回答，标注员按偏好排序；把 SFT 模型的输出接一个单值回归层，训练成奖励模型 $r_\phi(x, y)$，输出一个标量分数代表"人类有多喜欢这个回答"。
3. **PPO 强化学习**：以 RM 的分数为奖励信号，用 PPO 更新策略模型，同时用 KL 散度约束它不要偏离参考模型太远，防止"钻奖励空子"（reward hacking）。

奖励模型为什么常从 SFT 模型初始化？因为它已经懂语言、懂指令，只需在其上接一个打分头学偏好，比从零训练一个打分器高效得多。一个常见追问是"RM 需要和底座一致吗"——实践里通常同源，因为 RM 要评的就是同一分布下生成的回答。

## 奖励模型怎么学偏好

奖励模型吃的是"排序"而非"绝对分数"。给定同一个 prompt 下的一批回答及人类排序，训练目标是让 RM 给更优回答 $y_c$ 的分数高于较差回答 $y_r$，常用成对排序损失：

$$
\mathcal{L}_{\text{RM}} = -\log\,\sigma\!\left(r_\phi(x, y_c) - r_\phi(x, y_r)\right)
$$

Llama 2 在此基础上做了三点改造，是很好的追问素材：

- **Margin Loss**：标注时不再给 4–9 个回答全排序，而是每次只看一对，并额外标注"显著更好 / 略好"，用一个可变的 margin $m(r)$ 放大显著偏好的梯度。
- **两个 RM**：一个管有用性（helpfulness）、一个管安全性（safety），最终奖励是两者分数的线性组合。
- **拒绝采样**：模型一次采样 K 个回答，挑 RM 分最高的那个更新梯度（比 PPO 单样本更新更稳），并与 PPO 交替迭代出多个版本。

## PPO：采样 / 反馈 / 学习三步循环

PPO 阶段的本质是一个"模型自己出题、自己试答、按分改进"的循环，伪代码只有三层：

```python
policy_model = load_model()          # 即 SFT 模型
for step in range(20000):
    prompts = sample_prompt()        # 采样：模型按 prompt 生成回答
    data = respond(policy_model, prompts)

    rewards = reward_func(reward_model, data)   # 反馈：RM 打分

    for epoch in range(4):           # 学习：PPO 更新策略
        policy_model = train(policy_model, prompts, data, rewards)
```

PPO 的采样策略由两个角色构成：**Actor（演员）** 就是待训练的策略模型，输入上下文输出下一个 token 的概率分布；**Critic（评论家）** 是辅助模型，估计从当前 token 往后的期望收益（价值函数）。优势 $\hat{A}_t$ 衡量"实际拿到的奖励比预期好多少"，PPO 用带裁剪的目标函数限制策略更新幅度，避免一次更新步子太大把模型训崩：

$$
L^{\text{CLIP}} = \mathbb{E}_t\left[\min\!\left(r_t \hat{A}_t,\ \text{clip}(r_t, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_t\right)\right],\quad r_t = \frac{\pi_\theta}{\pi_{\text{old}}}
$$

这个阶段同时要加载 **4 个模型**：policy（训练）、reference（冻结，算 KL 约束）、reward（推理）、value/critic（训练）——两个训练、两个推理。这正是经典 RLHF 资源开销大的根源，也是后续 DPO、GRPO 要重点优化的对象。

## 对齐税与 RLHF 的三大痛点

对齐并不免费。经过 RLHF 后，模型在有用性/安全性上更符合要求，但在某些基准任务上的原始能力可能下降，这种"对齐带来的能力损失"被称为**对齐税**（alignment tax）。

工程实践中 RLHF 有三座大山，面试常按"问题 → 解法流派"来问：

| 痛点 | 解决思路 | 代表方法 |
| --- | --- | --- |
| 人工偏好数据贵、难量产 | AI 反馈替代人工 | RLAIF、Constitutional AI |
| 三阶段链条长、迭代慢 | 只要好数据、砍掉 RM/PPO | LIMA（浅层对齐假说）、Less-is-More |
| PPO 要 4 个模型、太吃资源 | 改造训练过程 | RAFT、DPO |

**浅层对齐假说（LIMA）** 尤其值得记住：模型的知识和能力几乎全在预训练阶段获得，对齐只是教它"以什么风格、格式跟用户交互"，因此少量高质量样本就够——这与 SFT 阶段"学行为不学知识"的判断一脉相承。

## 免人工标注：RLAIF 与 Constitutional AI

**RLAIF** 的核心是把偏好标注员从人换成 AI：从模型采样回答，让另一个 AI 评估器打分形成偏好数据集，再训奖励模型驱动 RL。研究表明 RLAIF 模型在约一半案例里被人偏爱，与 RLHF 差距不大，且都明显优于纯 SFT。

**Constitutional AI**（Anthropic）更进一步：给出一份"宪法"式规则清单，让模型对自身输出做自我批评与修正（自我对齐阶段），再用 AI 反馈做 RL（红队对抗阶段），从而大幅减少对人工有害性标注的依赖。

## DPO：消掉奖励模型

DPO（Direct Preference Optimization）洞察到：RLHF 那个"在 KL 约束下最大化奖励"的目标有闭式解

$$
\pi^*(y\mid x) \propto \pi_{\text{ref}}(y\mid x)\,\exp\!\left(\frac{r(x,y)}{\beta}\right)
$$

把这个式子反解出 $r$、代回偏好排序损失，**奖励模型就被消掉了**，直接在偏好对 $(y_w, y_l)$ 上做监督式优化：

$$
\mathcal{L}_{\text{DPO}} = -\log\sigma\!\left(\beta\left[\log\frac{\pi(y_w\mid x)}{\pi_{\text{ref}}(y_w\mid x)} - \log\frac{\pi(y_l\mid x)}{\pi_{\text{ref}}(y_l\mid x)}\right]\right)
$$

直觉上就是"拉大 chosen 相对参考模型的对数概率、压低 rejected 的"。它只需 policy + 冻结的 ref 两个模型，没有采样循环，训练稳定性接近 SFT。缺点是偏离线，数据分布漂移时不如在线 RL；于是有了迭代 DPO、IPO/KTO 等变体继续修补。

## GRPO：去掉 critic 的在线 RL

PPO 里的 critic 要和 policy 同等规模、又难训，是很大的开销。GRPO（DeepSeekMath 提出、DeepSeek-R1 使用）的做法是**直接不要 critic**：对同一个 prompt 采样一组 G 个回答，用组内奖励的归一化作为优势

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r)}{\operatorname{std}(r)}
$$

策略损失沿用 PPO 的裁剪形式，再加一项对参考模型的 KL 正则。因为组内相对比较天然提供了基线，去掉 critic 也不会训崩，显存降到 PPO 的量级的一半。R1 用的是基于规则的奖励（答案正确性 + 格式），呼应了"可验证奖励强化学习（RLVR）"这条新路线。

把近几年的演化串成一条线，面试的体系题就不慌了：

```
RLHF / PPO（2022 InstructGPT）
  ├─ 离线简化：DPO(2023) → IPO/KTO → 迭代 DPO(2024)
  ├─ 免 critic 在线：RLOO → GRPO(2024) → DAPO(2025)
  ├─ AI 反馈：RLAIF / Constitutional AI
  └─ 可验证奖励：RLVR → DeepSeek-R1 纯 RL（2025）
```

DeepSeek-R1 的训练流程是这条线的最新注脚：base 模型 → 冷启动 SFT → 推理 RL（GRPO + 规则奖励）→ 拒绝采样再 SFT + 全场景 RL，"aha moment" 与长思维链的自发涌现是其标志性现象。

## 常见陷阱与面试追问链

- **手撕高频**：写出 DPO loss（一行）、GRPO 组优势归一化（两行）、PPO 的 clip 目标。
- **四模型追问**：为什么 PPO 要 4 个模型（policy + ref + reward + value），DPO/GRPO 各省掉了哪个。
- **体系题**："从 InstructGPT 到 R1 讲一遍对齐演化"——按上面的演化线串起来讲。
- **概念辨析**：RLHF 对齐的是偏好而非知识（对齐税就是代价）；RM 给的是标量分数而非绝对真理，会被 reward hacking；KL 约束正是为了防止策略跑偏。
- **频次参考**：2025–26 面经中 GRPO、DPO、RLHF 流程都是强化学习/对齐类的高频考点，务必能从原理讲到工程取舍。

## 推荐学习资源

- [InstructGPT 论文（RLHF 奠基）](https://arxiv.org/abs/2203.02155)
- [DeepSeek-R1 论文（GRPO + 纯 RL）](https://arxiv.org/abs/2501.12948)
- [Hugging Face RLHF 教程](https://huggingface.co/learn/llm-course/chapter12/1)
- [Constitutional AI 论文](https://arxiv.org/abs/2212.08073)

## 关联技能点

→ `sft`、`dpo`、`safety-align`、`rlvr`
