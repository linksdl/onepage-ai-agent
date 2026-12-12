+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "参数初始化"
skill_id = "init"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Xavier/Kaiming/正交初始化、预训练即初始化"
math = false
source = "sources/content/skills/init.md"
+++

# 参数初始化

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`init`

## 技能概述

Xavier/Kaiming/正交初始化、预训练即初始化

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | numerical-stability-and-init_origin.md | MD |
| AI Basics/动手学深度学习 | numerical-stability-and-init.md | MD |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | translate_Initialization_answer.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | 1.Initialization.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Indeed, this problem used to plague deep network training.
- This is more than just a theoretical nuisance.
- Thus, after gradient-based iteration (e.
- In the previous sections, e.
- Now consider backpropagation.
- Note that the uniform distribution $U(-a, a)$ has variance $\frac{a^2}{3}$.
- Great care in parameter initialization is required to ensure that gradients and parameters remain well controlled.
- This can accelerate convergence.
- Can you design other cases where a neural network might exhibit symmetry requiring breaking besides the permutation symmetry in an MLP's layers?
- Can we initialize all weight parameters in linear regression or in softmax regression to the same value?
- Look up analytic bounds on the eigenvalues of the product of two matrices.
- What does this tell you about ensuring that gradients are well conditioned?
- If we know that some terms diverge, can we fix this after the fact?
- Look at the paper on layer-wise adaptive rate scaling for inspiration :cite:`You.
- 到目前为止，我们实现的每个模型都是根据某个预先指定的分布来初始化模型的参数。
- 有人会认为初始化方案是理所当然的，忽略了如何做出这些选择的细节。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
