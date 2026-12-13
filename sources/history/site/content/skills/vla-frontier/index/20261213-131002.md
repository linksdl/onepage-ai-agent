+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "前沿 VLA 变体"
skill_id = "vla-frontier"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "前沿 VLA 变体：CoT-VLA 视觉思维链、SmolVLA 轻量高效、ForceVLA 力感知 MoE、TLA/VTLA 触觉语言动作、VLA 蒸馏与 action head 对比，含谱系、对比表、代码与面试追问链。"
+++

# 前沿 VLA 变体

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla-frontier`

## 技能概述

基础 VLA（RT-2/OpenVLA/π0）验证了"视觉-语言-动作"端到端范式后，2025 年涌现出一批前沿变体，各自解决一个具体短板：加思维链增强推理（CoT-VLA）、变小变便宜（SmolVLA）、加力/触觉做接触密集任务（ForceVLA/TLA/VTLA）、把大模型能力蒸馏到小模型（VLA 蒸馏）、替换动作解码头（flow matching / FAST / dense policy）。本技能梳理这条快速演进的谱系。

```mermaid
flowchart TD
    A[基础 VLA<br/>RT-2 / OpenVLA / π0] --> B[推理增强<br/>CoT-VLA 视觉思维链]
    A --> C[轻量化<br/>SmolVLA / MiniVLA]
    A --> D[接触感知<br/>ForceVLA / TLA / VTLA]
    A --> E[能力迁移<br/>Refined Policy Distillation]
    A --> F[动作头替换<br/>flow matching / FAST / dense]
    B & C & D & E & F --> G[按任务选型与组合]
```

## 主要变体对比

| 变体 | 核心创新 | 解决什么 |
|---|---|---|
| CoT-VLA | 生成视觉思维链再出动作 | 复杂任务的空间推理与规划 |
| SmolVLA | 小参数量（0.2B 级）高效 VLA | 低成本部署、边缘设备 |
| ForceVLA | 力感知 MoE 混合专家 | 接触密集任务（插拔、装配） |
| TLA | 触觉-语言-动作 | 需要接触反馈的操作 |
| VTLA | 视觉-触觉-语言-动作 + 偏好学习 | 插入类精细任务 |
| 蒸馏（Refined Policy Distillation） | 从 VLA 通才蒸馏到 RL 专家 | 通才能力 + 专精性能 |

## 关键机制

- **视觉思维链**：先让模型生成中间推理（如目标位置、动作计划），再解码动作；把隐式决策显式化，提升长程与空间任务表现。
- **动作头（action head）**：VLA 的输出层决定动作分布建模方式——flow matching（π0）、dense policy、FAST（自回归离散化）、CARPs 等，不同任务有不同偏向。课程作业里常把 OpenVLA-OFT 的 head 换成 flow matching/FAST 做对比实验。
- **上下游结合**：VLM 基座（Qwen-VL/Florence-2）与 policy head 的耦合方式（早融合/晚融合）影响性能；RoDoRA/双系统架构让模型同时接实时感知做上下半身分工。
- **触觉/力觉注入**：ForceVLA 用 MoE 处理力信号，TLA/VTLA 把触觉 token 与视觉/语言 token 一起送入，配合偏好学习优化插入策略。

## 代码：切换 VLA 动作头的实验骨架

```python
# 基于 OpenVLA-OFT 做动作头对比实验
ACTION_HEADS = {
    'flow_matching': FlowMatchingHead(action_dim=7, horizon=10),
    'dense':         DensePolicyHead(action_dim=7),
    'fast':          FASTHead(action_dim=7, codebook_size=512),
}

for name, head in ACTION_HEADS.items():
    model = OpenVLA(backbone='MiniVLA', action_head=head)
    model.finetune(libero_dataset, epochs=20)
    success = model.eval(libero_tasks)
    print(f'{name}: success_rate={success:.3f}')
# 维度：基座选择(Qwen-VL/Florence-2) × 是否robot微调 × 动作头 × 结合方式
```

## 面试追问链

- **Q：CoT-VLA 为什么能提升性能？** → 把隐式动作决策拆成显式推理步骤，给模型更多计算与中间表征，利于空间/长程任务。
- **Q：SmolVLA 靠什么变小还不掉点太多？** → 紧凑 VLM 基座 + 高效微调 + 针对性蒸馏，保留关键表征能力。
- **Q：为什么要给 VLA 加力/触觉？** → 纯视觉在遮挡与接触密集任务（插拔、装配）信息不足，力/触觉提供接触状态反馈。
- **Q：action head 为什么重要？** → 它决定动作分布的建模与解码方式，影响多模态动作表达与执行精度；不同任务偏好不同。
- **Q：VLA 蒸馏的价值？** → 通才 VLA 能力全面但对具体任务未必最优；蒸馏到专精策略可兼得泛化与性能。

## 推荐学习资源

- [OpenVLA 项目主页](https://openvla.github.io/)
- [π0 / Flow Matching 策略相关研究](https://www.physicalintelligence.company/blog/pi0)
- [CoT-VLA: Visual Chain-of-Thought Reasoning for VLA](https://arxiv.org/abs/2503.19989)

## 关联技能点

→ `vla`（基础 VLA 谱系）、`vla-rl`（VLA 强化学习）、`vla-efficient`（高效 VLA）、`dp`（Diffusion Policy）、`tactile`（触觉传感）、`contact-mech`（接触力学）、`distill`（蒸馏）
