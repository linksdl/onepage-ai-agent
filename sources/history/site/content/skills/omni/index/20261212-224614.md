+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "全模态模型"
skill_id = "omni"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "文本/视觉/音频统一建模"
math = false
source = "sources/content/skills/omni.md"
+++

# 全模态模型

> **等级**：高阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`omni`

## 技能概述

文本/视觉/音频统一建模

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 53 5.5_OmniDrive.pdf | PDF |
| AutoDrive/08-3D场景重建 | OmniRe.pdf | PDF |
| LLMs/llm-cookbook | 6. 文本转换 Transforming.md | MD |
| LLMs/llm-cookbook | 4. 文本概括 Summarizing.md | MD |
| LLMs/LLMs | 89-文本摘要常见面试篇.pdf | PDF |
| LLMs/LLMs | 88-文本分类常见面试篇.pdf | PDF |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 8-stitch-notebook.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- ➢ 传统方法局限于 2D 空间：缺乏有效的方法将MM-LLMs在 2D 上的理解与推理能力，拓展到复杂的 3D 空间
- ➢ 多视角高分辨率的视频输入处理困难：缺乏能高效表示 3D 视觉特征的MM-LLMs架构
- ➢ 基准测试的缺陷：现有的基准测试多采用开环设置，依赖专家轨迹，无法有效评估模型在复杂现实场景中的性能。
- • 利用cross-attention压缩视觉信息
- • 同时将3D信息编码到查询中(query-based decoder)， 以此获取 3D 空间理解能力
- ➢ OmniDrive-nuScenes：引入反事实推理任务，利用模拟决策和轨迹来推断潜在后果
- • Dense Bev：重建得到的BEV特征相比于Range View(RV)特征可能有信息损失
- • Sparse 3D Queries ：Query可以和RV特征直接在Decoder中交互并预测3D结果，无需显式的空间变换
- • Dense Bev：每个像素点都会参与BEV特征的重建，计算量更大
- • Sparse 3D Queries ：针对不同任务定义稀疏的Query，计算量更小
- ➢ 离线数据集构建 - prompt：
- ➢ 离线数据集构建 - conversation：
- General Conversation(物体计数、颜色、相对位置和 OCR 类型的任务)
- • 训练参数：Q-Former2D 模块
- • 目标：保留2D语义信息 + 增强3D定位能力
- OmniDrive的性能对比与消融实验

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
