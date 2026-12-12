+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频生成"
skill_id = "t2v"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "文生视频、时序一致性与长视频扩展"
math = false
source = "sources/content/skills/t2v.md"
+++

# 视频生成

> **等级**：高阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`t2v`

## 技能概述

文生视频、时序一致性与长视频扩展

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/Interview-for-Algorithm-Engineer | 视频生成基础知识.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 视频生成典型模型与架构.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/010.第五讲课件.pdf`（sha `72c86dc79390`）· 第9页

背景
自动驾驶之心
提出新的方案: GAIA-1
• 结合worldmodel 和视频生成各自的优势
• 分成两部分
• Scene high-level的信息建模 (world model)
• Video diffusion decoder 出高质量的数据

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/017.第九讲课件.pdf`（sha `8d8f92e57d93`）· 第23页

实验
自动驾驶之心
Ablation Study for multiview Video Generation
Unified condition
• Layout 对于模型的能力
有很大影响
• 时序信息对于视频生成
质量也很有帮助
Model design
• Temp layers & view
layers都对一致性的提
升有微弱的影响.
Factorized multiview generation
• KPM from 45.8% to 94.4%; 充分说明
factorized的有效性

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20260101-世界模型与自动驾驶小班课（视频+答疑）/世界模型与自动驾驶小班课（视频+答疑）/一、世界模型介绍/一、世界模型概述.pdf`（sha `1d17b415554a`）· 第15页

基于视频生成的世界模型
• LLM / VLM / MLLM: Next token prediction is all you need
• 任何形态的信息，只要能通过特定的形式token化，则一切信息形态的生成任务都可以用
next token prediction的方式较好的呈现
• 人话：只要你能把信息序列化，像文本一样扔进LLM，那么LLM就能生成出符合信息内容
的新的信息
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20260101-世界模型与自动驾驶小班课（视频+答疑）/世界模型与自动驾驶小班课（视频+答疑）/一、世界模型介绍/一、世界模型概述.pdf`（sha `1d17b415554a`）· 第19页

基于Occupancy的世界模型
• 基于感知结果的世界模型
• 预测未来时刻的感知结果，例如：动态bbox的轨迹，UniAD，VAD，……
• 好处
• 更好做，网络体量比视频生成要轻
• 避免了感知->生成->再感知的二次误差
• 只不过，bbox轨迹预测的历史较为悠久，而occupancy和世界模型几乎是同时被炒热的，所以将
occupancy比作世界模型，较容易被理解
• 但并不代表世界模型就不能是bbox轨迹预测
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20260101-世界模型与自动驾驶小班课（视频+答疑）/世界模型与自动驾驶小班课（视频+答疑）/二、世界模型的基础知识/2.0-世界模型基础概述.pdf`（sha `1bf6b0db0ea3`）· 第4页

2.0 世界模型基础概述
• 2.1 大语言模型
• MLLM
• 2.2 BEV感知
• Occupancy
• 2.3 扩散模型
• 视频生成
• 轨迹生成
• 2.4 NeRF & 3DGS
• 神经隐式表征
• Occupancy
• 2.5 其他AI生成算法
自动驾驶之心
AI技术
视觉三维重建
计算机图形学

