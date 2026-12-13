+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "微调与 RL 训练工具"
skill_id = "ft-tools"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "微调与 RL 训练工具：LLaMA-Factory/Axolotl/unsloth 微调框架、veRL/OpenRLHF 强化对齐、Rollout 引擎与权重同步、Reward 服务化，含对比表与面试追问链。"
math = false
+++

# 微调与 RL 训练工具

> **等级**：进阶 ｜ **子领域**：大模型工具链 ｜ **技能 ID**：`ft-tools`

## 技能概述

大模型微调与 RL 对齐（SFT→RLHF/DPO）涉及一堆专门工具：**微调框架**（LLaMA-Factory/Axolotl/unsloth）、**RL 训练框架**（veRL/OpenRLHF/TRL）、**Rollout 引擎**（vLLM/SGLang 生成采样）、**权重同步**（训练与推理引擎间的参数更新）、**Reward 服务化**（奖励模型/规则奖励单独部署）。掌握它们才能把对齐训练真正跑起来。

主线：**微调框架 → RL 对齐框架 → Rollout 生成 → 权重同步 → Reward 服务 → 训练-生成-打分闭环**。

```mermaid
flowchart TD
    A[微调框架] --> A1[LLaMA-Factory<br/>统一配置 多模型多方法]
    A --> A2[Axolotl<br/>YAML配置 SFT/LoRA]
    A --> A3[unsloth<br/>显存优化 快速微调]
    B[RL对齐框架] --> B1[veRL<br/>混合引擎 高效PPO/GRPO]
    B --> B2[OpenRLHF<br/>分布式RLHF]
    B --> B3[TRL<br/>轻量 SFT/DPO/PPO]
    B1 & B2 & B3 --> C[训练闭环]
    C --> D[Rollout引擎<br/>vLLM/SGLang 采样生成]
    D --> E[Reward<br/>模型/规则 服务化]
    E --> C
    C --> F[权重同步<br/>训练引擎→Rollout引擎]
```

## 微调框架

- **LLaMA-Factory**：统一 WebUI/CLI，支持上百模型与 SFT/LoRA/QLoRA/DPO/PPO 多种方法，配置化训练，上手最快；
- **Axolotl**：YAML 配置驱动，灵活、社区活跃，适合批量实验；
- **unsloth**：重写 kernel 让 LoRA/QLoRA 微调更快更省显存（单卡可微调大模型），追求效率。

三者都基于 `transformers`/`peft`/`trl`（见 `hf-stack`/`lora`），只是封装层次与优化侧重不同。

## RL 对齐框架

RLHF/RLVR 训练涉及"训练-生成-打分"多引擎协同，比 SFT 复杂得多：
- **veRL**：混合引擎设计（训练与 rollout 用不同引擎、权重高效同步），支持 PPO/GRPO 等，效率高，是当前主流；
- **OpenRLHF**：分布式 RLHF，分离 actor/critic/reward/reference 模型到不同 GPU；
- **TRL**：HF 生态轻量实现（SFTTrainer/DPOTrainer/PPOTrainer），适合入门与小规模。

## Rollout 引擎与权重同步

RL 训练中 policy 要大量**生成采样**（rollout），这是瓶颈。用 **vLLM/SGLang** 这类高吞吐推理引擎做 rollout（见 `llm-system`）。难点是**权重同步**：训练引擎（FSDP/Megatron）更新参数后要同步到 rollout 引擎——有 parameter server 广播、NCCL 组播、或共享内存（Colocate）等方案，veRL 的 3D-HybridEngine 专门优化这点。**训推一致性**（精度/layout 差异）也需处理。

## Reward 服务化

奖励来自规则（可验证任务如数学/代码，见 RLVR/GRPO）或**奖励模型（RM）**。把 reward 计算**服务化**（独立部署 RM，用 gRPC/HTTP 调用）能解耦训练与打分、支持多训练框架共享、弹性扩缩。规则奖励（如答案匹配、单元测试）无需模型、成本低、不易 hack。

## 对比表

| 工具 | 类别 | 特点 |
| --- | --- | --- |
| LLaMA-Factory | 微调 | 统一配置、方法全、WebUI |
| unsloth | 微调 | 快、省显存、单卡友好 |
| veRL | RL | 混合引擎、权重同步高效 |
| OpenRLHF | RL | 分布式、多模型分离 |
| TRL | RL/SFT | 轻量、HF 集成 |

## 面试追问链

- **Q：为什么 RL 训练比 SFT 复杂？** → 涉及训练/生成/打分多引擎协同、权重同步、rollout 吞吐瓶颈。
- **Q：veRL 的"混合引擎"是什么？** → 训练引擎与 rollout 引擎分离，各用最优方案（FSDP 训练 + vLLM 生成），高效同步权重。
- **Q：为什么 rollout 用 vLLM/SGLang？** → 高吞吐生成（PagedAttention + 连续批处理），RL 需要海量采样。
- **Q：权重同步的难点？** → 训练引擎与推理引擎参数布局/精度不同、跨节点同步开销大、需保持训推一致。
- **Q：Reward 服务化好处？** → 解耦训练与打分、多框架共享、弹性扩展、支持规则与模型奖励混合。
- **Q：GRPO 和 PPO 在工程上的区别？** → GRPO 去掉 critic、用组内相对优势，省显存、更简洁（见 `rlhf`）。
- **Q：unsloth 为什么快？** → 手写优化 Triton kernel、减少显存分配与梯度中间量，加速 LoRA 微调。
- **Q：LoRA 微调保存什么？** → 只保存低秩适配器（adapter）权重，几十 MB，可热切换（见 `lora`）。

## 推荐学习资源

- [LLaMA-Factory GitHub](https://github.com/hiyouga/LLaMA-Factory)
- [veRL 文档](https://verl.readthedocs.io/)
- [OpenRLHF GitHub](https://github.com/OpenRLHF/OpenRLHF)
- [unsloth 文档](https://docs.unsloth.ai/)

## 关联技能点

→ `sft`（监督微调）、`rlhf`（RLHF）、`dpo`（偏好对齐）、`lora`（高效微调）、`hf-stack`（HF 生态）、`dist-train`（分布式）、`llm-system`（推理引擎）
