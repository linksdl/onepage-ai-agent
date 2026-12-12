+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "统一动作空间"
skill_id = "unified-action"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "跨具身维度规范化、离散化 token 化"
math = false
source = "sources/content/skills/unified-action.md"
+++

# 统一动作空间

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`unified-action`

## 技能概述

跨具身维度规范化、离散化 token 化

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| LLMs/llm-cookbook | 2.语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.ipynb | IPYNB |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| LLMs/LLMs | 57-LLMs Tokenizer 篇.pdf | PDF |
| AI Basics/动手学自然语言处理 | 第2章-文本规范化.ipynb | IPYNB |
| AI Basics/动手学自然语言处理 | 第2章-文本规范化-checkpoint.ipynb | IPYNB |
| Learning/LLMs | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| Learning/LLMs | 2.语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第五章/5-4.pdf`（sha `1bbdaf6ed555`）· 第5页

文章的动机和贡献
• 提出Robotics Diffusion Transformer（RDT）——首个基于扩散模型的双臂操控基础模型，采
用扩散变换器架构，能够有效表示双臂动作的多模态分布；
• 设计了物理可解释的统一动作空间（Physically Interpretable Unified Action Space），将不同
机器人的动作空间映射到一个共享且保留物理意义的高维向量空间，以便在异构多机器人
数据上进行预训练；
• 在包括46个数据集、超过1M轨迹的多机器人数据集上进行大规模预训练，并在自建的6K+
轨迹多任务双臂数据集上进行微调，最终在真实双臂机器人上实现了对未见物体、未见场
景和新指令的零样本泛化，以及1∼5示范的少样本学习能力。
面向双臂操控的基础模型，通过模仿学习实现语言条件下的视觉运动策略，提升机器
人在多场景、多任务下的通用性与可迁移性。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第五章/5-4.pdf`（sha `1bbdaf6ed555`）· 第7页

Overview of RDT-1B
• 扩散建模以表达双臂动作多模态
• 扩散变换器（Diffusion Transformer, DiT）为骨干：在标准 DiT 基础上，针对机器人数据的非线性、高频变化
与数值不稳定性，设计了 QK 归一化（QKNorm）、RMS 归一化（RMSNorm）、非线性 MLP 解码器，以及交
替条件注入（Alternating Condition Injection）机制，以更好地融合图像、语言和物理量等异构模态信息。
• 物理可解释的统一动作空间：将各类双臂及单臂机器人的本地动作空间映射到一个公共向量空间，其每个
维度均对应明确的物理量（如关节角度、末端执行器姿态等），在保持原始物理语义的同时，实现跨机器
人数据的有效融合与知识迁移。
• 预训练 + 微调范式：在46个包含21TB数据、超过1M轨迹的多机器人数据集上预训练 RDT（规模可达1.2B参
数），随后在自建的包含300+任务、6K+轨迹的双臂数据集上进行微调，使模型既具备跨机器人物理先验，
又能针对目标双臂机器人快速适配并提升操控能力。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第五章/5-4.pdf`（sha `1bbdaf6ed555`）· 第9页

物理可解释的统一动作空间
• 对于每种机器人，先将其关节或末端执行器的本地动作与 proprioception 合并到一个高维
向量空间，确保其动作子集可通过 proprioception 表示。
• 构建一个通用向量空间，包含大多数带爪手臂机器人的主要物理量（如关节角度、末端执
行器位姿、夹爪状态等），不同机器人将其原始动作向量“填充”到对应物理维度位置，其
余维度补零，从而在同一空间内对齐各机器人数据，既保留原始物理语义，又实现跨机器
人知识共享。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第五章/5-4.pdf`（sha `1bbdaf6ed555`）· 第10页

数据与训练策略
预训练数据：收集并整合了来自46个不同机器人、共计1M+轨迹、约21TB数据的多机器人数
据集，通过上述统一动作空间进行预处理并在扩散变换器上训练1.2B参数模型，训练耗时约
1个月，使用48块 H100 80GB GPU。
微调数据：针对目标双臂机器人（ALOHA双臂系统），自主采集了一个多任务双臂数据集，
包含6K+样本、300+任务（如捡起并倒水、衣物折叠、手递物）、100+不同物体、15+种场景
与多种光照条件，并借助 GPT-4-Turbo 扩充指令文本多样性。微调阶段使用相同GPU在目标
数据集上训练约130K步，耗时3天。

