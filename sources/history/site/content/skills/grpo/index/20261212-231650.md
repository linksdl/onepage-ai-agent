+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GRPO"
skill_id = "grpo"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "组相对策略优化、LLM 推理强化（R1 路线）、DAPO/GSPO/VAPO/Dr.GRPO/CISPO 改进"
math = false
source = "sources/content/skills/grpo.md"
+++

# GRPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`grpo`

## 技能概述

组相对策略优化、LLM 推理强化（R1 路线）、DAPO/GSPO/VAPO/Dr.GRPO/CISPO 改进

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 大模型学习路线.pdf | PDF |
| Learning/LLMs | 大模型学习路线.pdf | PDF |
| Learning/LLMs-Interview | 01-大模型学习路线.pdf | PDF |
| Learning/LLMs-Interview | 02-学习指南.pdf | PDF |
| Learning/LLMs-Git | 第一章 NLP基础概念.md | MD |
| LLMs-Re/Transformer专题.pdf | Transformer专题.pdf | PDF |
| LLMs-Re/LLMs 面试之模型基础专题.pdf | LLMs 面试之模型基础专题.pdf | PDF |
| LLMs-Re/LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 案例：如何优雅地在阿里云私有部署开源大模型
- GoT-让大模型学会思考-AGI新赛道
- AIagent实战，使用搜索引擎大模型
- AI智能体在虚拟场景中实现人类交互任务
- StableDiffusion图像处理实战
- 算法模型y=ax+b是如何实现线性预测的
- 揭秘Transformer的真实面目
- 一个极简案例通俗理解Transformer
- 使用Transformer拆解和输出案例，直观了解Transformer工作原理
- Tokenization-把对话内容变成Token
- 空间的稀疏、稠密、距离、数学逻辑关系
- OpenAIClip-文字与图片的多模态Encoder
- Encoder-更好的理解你的指令
- Decoder-更精准的回答你的问题
- 基于循环神经网络的Encoder&Decoder
- 什么是训练/预训练/微调/轻量化微调

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/学习与环境准备.md`（sha `dfdcf5ed8b96`）· 5.3 推荐实践顺序

| 模块 | 建议入口 | 额外准备 |
| --- | --- | --- |
| GRPO | [`./chapter8/grpo/README.md`](./chapter8/grpo/README.md) | 先运行同步版一步试验；GSM8K 会在首次运行时下载 |
| OPD | [`./chapter8/opd/README.md`](./chapter8/opd/README.md) | 先使用一个 DeepMath 分片，并确认 Student 与 Teacher 模型当前可用 |
| Search-R1 | [`./chapter8/search-r1/README.md`](./chapter8/search-r1/README.md) | 先准备数据并使用无需 API Key 的 Wikipedia 后端验证多轮搜索链路 |
| ReTool | [`./chapter8/retool/README.md`](./chapter8/retool/README.md) | 先准备数据和隔离执行环境，再运行一步 PPO 训练 |

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.1.在线强化学习.pdf`（sha `d033d0f6abe9`）· 第21页

r
具身智能之心
训练稳定：TGRPO：轨迹级和步骤级Advantage融合的GRPO论文解读
首先，计算组内轨迹之间的相对优势，以获得轨迹级优势。
鉴于所有轨迹同时终止，因此长度相同，依据每一步之间的reward，以获得step级优势
然后利用grpo的方式训练（唯一不同的是advantage计算方式）

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.5-DeepSeek.pdf`（sha `2723ff445612`）· 第4页

2.5 DeepSeek
自动驾驶之心
• 主流LLM的训练模式
• 预训练
• RLHF
• 基于预训练得到的LLM
海量数据 LLM 预训练Loss Next word prediction
精筛数据
人造数据 LLM 人工打分 人工排序 Reward RL 训练 PPOSFT GRPO
MTP

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.5-DeepSeek.pdf`（sha `2723ff445612`）· 第6页

2.5.2 GRPO
自动驾驶之心
• GRPO: Group Relative Policy Optimization
• 当前主流PPO
• 策略网络、价值网络、参照网络、Reward网络一起训练，特别前三个，在PPO设定下，结
构基本一样，内存占用极大
• GRPO能少训一个，对于action value的估计，放弃使用value model，改用让模型反复回
答同一问题，然后计算所有回答的平均reward
• 原本PPO设计value model的目的就是为了准确估计一条动作序列的价值，是牺牲内存追求
value估计准确率的做法
• GRPO是反向为保内存选择以采样代替网络估计的做法，有一些研究工作仍在比对二者的优
劣

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/3.3-Plan-R1.pdf`（sha `2b269183995d`）· 第3页

Plan-R1: Safe and Feasible Trajectory Planning as Language Modeling
• 沿用了轨迹离散化+Next token prediction的做法
• 加入了RLHF微调
• 轨迹离散化：
• 使用K-Dist，将相邻轨迹点之间的位置偏移、
角度偏移聚类成固定数量
• 一条轨迹即可转化成一个起始位置+一个聚类
ID序列的形式
• Next token prediction
• 效仿LLM，用一个类NLP的transformer网络，
输入感知结果和历史轨迹，输出对下一个时刻
的聚类ID的预测
• 以自回归预测方式反复推理直至规划完成
• 预训练
• 采用真实驾驶轨迹作为gt，对模型进行预训练
• RLHF
• 手写一些规则，从抵达、安全、舒适等角度约
束模型行为，形成reward
• 用GRPO进行微调
自动驾驶之心

