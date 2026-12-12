+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "残差连接"
skill_id = "residual"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Skip Connection、Pre-Activation、DenseNet、梯度高速路"
math = false
source = "sources/content/skills/residual.md"
+++

# 残差连接

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`residual`

## 技能概述

Skip Connection、Pre-Activation、DenseNet、梯度高速路

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Interview | 05-ResiDual Transformer with Dual Residual Connections.pdf | PDF |
| LLMs/LLMs | 05-Transformer with Dual Residual.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2015 - Deep Residual Learning for Image Recognition.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2016 - Identity Mappings in Deep Residual Networks.pdf | PDF |
| Learning/LLMs | 05-Transformer with Dual Residual.pdf | PDF |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Residual Networks-v2-answer.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Residual Networks-v2.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Pre-LN together, and inherits their advantages while avoids their limitations.
- Transformer (Vaswani et al.
- Post-LN variant applies layer normalization (LN) operations after the output of each residual block.
- This variant is used in several prominent models such as BERT (Devlin et al.
- Therefore, the higher blocks will have little contribution to the model capacity.
- Figure 1: Overview of Post-LN, Pre-LN, and ResiDual.
- See Section 2 for more details.
- Adam (Kingma and Ba, 2014) optimizer.
- We will also discuss the shortcomings of each architecture.
- Gradient Vanish of Post-LN This Post-LN architecture is shown in Figure 1 (a).
- The fk can be a self-attention, cross-attention, or feed-forward with parameter wk.
- Finally, the output y is computed by y = xln N +1 = LN(xa N ).
- Intuitively, the xf k is normalized N −k times, so does the gradients of wk.
- Therefore, the gradients of lower blocks will be small.
- Similarly, the model output is y = LN(xa N +1) = LN(∑N k=1 xf k).
- Thus, Pre-LN do not have the gradient vanish issue.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
