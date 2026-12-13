+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可验证奖励 RL"
skill_id = "rlvr"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "可验证奖励强化学习：数学/代码 verifier、GRPO、拒绝采样与 STaR/ReST 数据飞轮。"
math = true
+++

# 可验证奖励 RL

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`rlvr`

## 技能概述

RLVR（Reinforcement Learning with Verifiable Rewards）把奖励定义为可由规则、单测或符号等价检查的客观结果，从而在数学、代码、逻辑推理等任务上摆脱人工偏好标注。它通常与 GRPO、拒绝采样、STaR/ReST 数据飞轮组合：模型生成多条候选，verifier 筛选正确答案，再把正确轨迹用于监督或强化更新。

主线：**生成候选 → verifier 判定 → 组内相对优势 → 策略更新 → 正确轨迹回流 SFT**。

```mermaid
flowchart TD
    A[问题 x] --> B[策略采样 G 条解答 y_i]
    B --> C[Verifier 给出 r_i]
    C --> D[组内归一化优势 A_i]
    D --> E[GRPO/PPO 更新策略]
    E --> F[收集正确轨迹]
    F --> G[拒绝采样 SFT / STaR 迭代]
    G --> B
```

## 核心机制

### 1. 可验证奖励

对问题 $x$ 和答案 $y$：
$$
r(x,y)=\mathbf{1}[\mathrm{Verify}(x,y)=1]
$$

- 数学题：符号等价、数值精度、证明步骤检查。
- 代码题：单测通过率、编译状态、运行时约束。
- 逻辑题：规则引擎或形式化求解器。
- Agent 任务：环境状态是否达成目标。

可验证不等于无噪声：verifier 覆盖不全、答案格式错误、单测过弱都会产生假阳性/假阴性。

### 2. GRPO 的组内相对优势

GRPO 对同一个问题采样一组答案 $\{y_1,\dots,y_G\}$，用组内奖励均值与标准差归一化：
$$
\hat A_i=\frac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)+\epsilon}
$$

它不需要单独训练 critic，适合奖励稀疏但可批量验证的场景。目标仍保留 KL 正则：
$$
J(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_i \hat A_i\Big]-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})
$$

### 3. STaR / ReST 数据飞轮

- **STaR**：模型给出推理，正确则保留；错误时补充提示再生成 rationale，迭代自举。
- **ReST**：采样多个响应，筛选高奖励响应做 SFT，再重复采样与筛选。
- **拒绝采样 SFT**：用当前策略大量采样，只保留 verifier 通过的轨迹微调。

三者共同点是：把验证器变成数据筛选器，使模型能力逐步滚雪球。

## 代码骨架

```python
def reward_fn(problem, completion):
    if problem.type == "math":
        return float(math_verifier.equal(completion.answer, problem.answer))
    if problem.type == "code":
        return code_verifier.pass_rate(completion.code, problem.tests)
    raise ValueError("unsupported task")

def grpo_group_advantages(rewards, eps=1e-6):
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)

def rlvr_step(policy, ref_policy, problems, group_size=8):
    for p in problems:
        samples = [policy.sample(p.prompt) for _ in range(group_size)]
        rewards = [reward_fn(p, s) for s in samples]
        adv = grpo_group_advantages(rewards)
        yield policy.grpo_loss(samples, adv, ref_policy, beta=0.02)
```

工程注意：
- 同题组内采样要保证温度足够高，否则奖励全 0 或全 1 时优势信号消失。
- 对格式错误做单独诊断，避免模型能力被解析失败掩盖。
- 保留难度分层，过简单题对梯度贡献有限。
- 持续监控 verifier 误判率，防止 reward hacking。

## 对比表

| 方法 | 奖励来源 | 标注成本 | 适用任务 | 主要风险 |
|---|---|---:|---|---|
| SFT | 示范答案 | 高 | 通用任务 | 上限受数据限制 |
| RLHF | 人类偏好 | 高 | 开放生成 | 偏好噪声、奖励误泛化 |
| RLVR | 自动验证器 | 低到中 | 数学/代码/规则任务 | verifier 覆盖不足 |
| DPO | 偏好对 | 中 | 对齐任务 | 离线分布约束 |
| GRPO | 组内可验证奖励 | 低到中 | 推理任务 | 全对/全错组无梯度 |

## 面试追问链

- **Q：RLVR 为什么在推理任务上有效？** → 正确性可以自动验证，奖励噪声低，能大规模采样并筛出高质量推理轨迹。
- **Q：RLVR 和 RLHF 的核心区别？** → RLVR 依赖客观 verifier，RLHF 依赖人类偏好或奖励模型。
- **Q：GRPO 为什么不需要 critic？** → 它用同一问题组内奖励的相对优势估计 baseline，减少价值网络训练成本。
- **Q：一组样本全对或全错怎么办？** → 优势接近零，应过滤或调整采样温度/题目难度，避免浪费计算。
- **Q：STaR/ReST 为什么能持续改进？** → 正确轨迹回流 SFT 提升策略，策略再采样出更多正确轨迹，形成正反馈。
- **Q：如何防止 verifier hacking？** → 多 verifier 交叉验证、隐藏测试、过程检查、人工抽检与对抗样本。

## 推荐学习资源

- [STaR: Self-Taught Reasoner (arXiv:2203.11135)](https://arxiv.org/abs/2203.11135)
- [ReST: Reinforced Self-Training for Language Modeling (arXiv:2308.08998)](https://arxiv.org/abs/2308.08998)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Let's Verify Step by Step (arXiv:2305.20050)](https://arxiv.org/abs/2305.20050)

## 关联技能点

→ `reasoning-train`、`grpo`、`rlhf`、`sft-data`、`distill`、`rl-ppo`、`llm-eval`、`agent-eval`、`safety-align`
