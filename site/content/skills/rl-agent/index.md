+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RL for Agent"
skill_id = "rl-agent"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "RL for Agent：用环境反馈与可验证奖励优化大模型 Agent，涵盖 RLHF/RLAIF、GRPO、工具使用与长程任务，含对比表与面试追问链。"
math = false
+++

# RL for Agent

> **等级**：高阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`rl-agent`

## 技能概述

把大语言模型当作 Agent 时，仅靠提示词和模仿难以让它在长程、交互式任务里持续正确。**RL for Agent** 用**环境反馈**作为奖励信号，直接优化模型的决策策略：把"回答"看成"动作"，把"任务是否完成"看成"奖励"。典型奖励来源有人类偏好（RLHF）、AI 反馈（RLAIF）、以及**可验证奖励**（verifiable reward，如数学题答案对错、代码单测是否通过）——后者客观、可扩展，是近期推理模型（如 GRPO/RLVR）的关键。难点在于奖励设计、采样效率、长程 credit assignment 与训练稳定性。

主线：**任务环境化 → 奖励设计（可验证优先）→ 策略优化（PPO/GRPO）→ 长程探索与稳定训练**。

```mermaid
flowchart TD
    A[Prompt/任务] --> B[Agent 采样多条回答/轨迹]
    B --> C[环境/验证器打分]
    C --> D{奖励来源}
    D -->|人类偏好| E[Reward Model → RLHF]
    D -->|规则验证| F[Verifiable Reward<br/>答案/单测通过]
    D -->|AI 评判| G[RLAIF]
    E & F & G --> H[策略优化<br/>PPO / GRPO]
    H --> I[更新模型 → 重新采样]
```

## 奖励设计

- **可验证奖励（RLVR）**：答案匹配、单元测试、编译器反馈、数学证明检查——客观且可自动规模化，避免奖励模型被"钻空子"；
- **奖励模型（RM）**：从人类偏好数据学一个打分器（Bradley-Terry 模型），再用它提供密集奖励（RLHF 主流，见 `rl-lib`）；
- **过程奖励（PRM） vs 结果奖励（ORM）**：PRM 给每一步推理打分，credit assignment 更细但标注贵；ORM 只看最终答案，稀疏但易规模化；
- **形状奖励**：格式正确、工具调用合法、步骤数合理等辅助项，缓解稀疏奖励；但要防 reward hacking（模型钻奖励漏洞）；
- **RLAIF**：用更强模型做评判，降低成本，但有偏见传递风险（见 `eval-protocol`）。

## 策略优化算法

| 算法 | 特点 | 适用 |
| --- | --- | --- |
| PPO | 裁剪策略梯度、稳定，需 critic（value model） | RLHF 经典（见 `a2c`/`ppo`） |
| GRPO | 组内相对优势，去掉 critic | 推理模型（DeepSeek-R1 等）省显存 |
| DPO | 直接用偏好对优化，无需在线采样/RM | 离线偏好对齐，简单稳定 |
| RLOO / REINFORCE++ | 多种 on-policy 变体 | 降低方差的取舍 |

**GRPO** 的思路：对同一 prompt 采样一组回答 $\{o_1,\dots,o_G\}$，用组内奖励的均值/标准差归一化得到各回答的优势 $A_i=(r_i-\bar r)/\sigma_r$，不再训练 value 网络，显存与工程复杂度大幅降低，适合"答案可验证"的推理任务。

## Agent 特有问题

- **长程 credit assignment**：几十步工具调用后才成功，奖励要合理回传到早期决策——用过程奖励、GAE、或分段奖励；
- **探索与采样成本**：每个轨迹要多次调用 LLM/工具，rollout 昂贵，需异步采样、批量环境、缓存（见 `llm-system`、`dist-train`）；
- **工具与环境稳定性**：外部 API 失败、结果不确定会污染奖励信号，需要沙箱化、重试、幂等；
- **分布漂移**：策略更新后数据分布变化，on-policy 方法要控制更新幅度（KL 约束、clip），防止崩塌（见 `distribution-shift`）；
- **安全与对齐**：强优化可能诱发欺骗、越权调用，需约束动作空间与人类监督。

## 训练要点

- 先 SFT 预热，再 RL（直接从 base 模型 RL 往往不稳）；
- 控制 KL  penalty 防止策略偏离参考模型太远、输出退化；
- 用可验证任务（数学/代码）作为 RLVR 主力，配合通用 SFT 数据防遗忘；
- 严格评测：固定测试集 + 多次采样（pass@k），区分"真学会"与"记住答案"（见 `eval-protocol`）。

## 面试追问链

1. **Q**：什么是 verifiable reward，为什么重要？
   **A**：能用规则客观验证的奖励（答案对错、单测是否通过）。它客观、抗作弊、可自动规模化，避免了奖励模型的主观偏差与被攻击风险，是训练推理模型的关键。
2. **Q**：GRPO 相比 PPO 省在哪？
   **A**：GRPO 用同一 prompt 采样的组内奖励均值/方差估计优势，不需要训练 value/critic 网络，显存与工程复杂度显著降低。
3. **Q**：ORM 和 PRM 的区别？
   **A**：ORM 只给最终结果奖励，稀疏但易规模化；PRM 给推理每一步打分，credit assignment 更精细但需要过程标注，成本高。
4. **Q**：什么是 reward hacking，如何缓解？
   **A**：模型找到满足奖励但不符合真实目标的漏洞（如背答案、钻格式漏洞）。缓解：用可验证奖励、多角度奖励、KL 约束、对抗检测、人工抽检。
5. **Q**：RLHF 与 DPO 的主要差别？
   **A**：RLHF 要先训奖励模型再在线 RL 优化；DPO 直接用偏好对推导目标函数、离线优化，省去 RM 和在线采样，更简单稳定，但探索能力受限。

## 推荐学习资源

- [DeepSeek-R1 论文 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [GRPO 论文 DeepSeekMath (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [RLHF 综述 (arXiv:2307.09288)](https://arxiv.org/abs/2307.09288)
- [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
- [OpenRLHF 开源框架](https://github.com/OpenLLMAI/OpenRLHF)

## 关联技能点

`prompt-eng`（提示词工程）、`offline-rl`（离线 RL）、`a2c`（Actor-Critic）、`dqn`（DQN）、`agent-lowcode`（低代码 Agent）、`eval-protocol`（评测协议）、`tracing`（可观测性）、`tool-use`（工具调用）。
