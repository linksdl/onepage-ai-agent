+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MoE"
skill_id = "moe"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "路由机制、专家负载均衡、稀疏推理"
math = false
source = "sources/content/skills/moe.md"
+++

# MoE

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`moe`

## 技能概述

路由机制、专家负载均衡、稀疏推理

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 80-MOE（Mixture-of-Experts）篇.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec4_2_drivemoe.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | ForceVLA_Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation.pdf | PDF |
| Learning/LLMs | 80-MOE（Mixture-of-Experts）篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2024年01月27日 19:14
- 一、为什么需要 MOE（Mixture-of-Experts）？
- 二、MOE（Mixture-of-Experts）的思路是什么样的？
- MOE（Mixture-of-Experts） 作为一种基于稀疏 MoE 层的深度学习模型架构，能够将大模型拆分成多个小模型
- (专家，expert)， 然后在每轮迭代过程中，根据样本数量决定激活一定量的专家用于计算，实现节省计算资源的
- 目的； 同时，MOE（Mixture-of-Experts） 引入可训练并确保稀疏性的门( gate )机制，以保证计算能力的优化。
- 与密集模型不同，MoE 将模型的某一层扩展为多个具有相同结构的专家网络( expert )，并由门( gate )网络决定
- 激活哪些 expert 用于计算，从而实现超大规模稀疏模型的训练。
- 以下图为例，模型包含 3 个模型层，如(a)到(b)所示，将中间层扩展为具有 n 个 expert 的 MoE 结构，并引入
- Gating network 和 Top_k 机制，MoE 细节如下图(c)所示。
- • 一、为什么需要 MOE（Mixture-of-Experts）？
- • 二、MOE（Mixture-of-Experts）的思路是什么样的？
- • 三、介绍一下 MOE（Mixture-of-Experts）分布式并行策略？
- • 六、MoE为什么可以实现更大模型参数、更低训练成本？
- • 七、MoE如何解决训练稳定性问题？
- • 八、MoE如何解决Fine-Tuning过程中的过拟合问题？

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
