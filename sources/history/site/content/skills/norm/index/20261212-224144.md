+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "归一化层"
skill_id = "norm"
level = "入门"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "BN/LN/RMSNorm、训练稳定性与分布对齐"
math = false
source = "sources/content/skills/norm.md"
+++

# 归一化层

> **等级**：入门 ｜ **子领域**：深度学习 ｜ **技能 ID**：`norm`

## 技能概述

BN/LN/RMSNorm、训练稳定性与分布对齐

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| LLMs/LLMs | 2-Layer normalization 篇.pdf | PDF |
| AI Basics/动手学深度学习 | batch-norm.md | MD |
| AI Basics/动手学深度学习 | batch-norm_origin.md | MD |
| Learning/LLMs | 2-Layer normalization 篇.pdf | PDF |
| Learning/LLMs | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| Learning/LLMs-Interview | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| PnC_Codes/PythonRobotics-master | normal_vector_estimation_main.rst | RST |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Learning, Vienna, Austria, PMLR 108, 2020.
- The Transformer (Vaswani et al.
- Layer normalization (Lei Ba et al.
- Pre-LN Transformer both theoretically and empirically.
- Zeiler, 2012; Duchi et al.
- Transformer layers (Vaswani et al.
- Residual connection (He et al.
- Multi-head(xi, [x1,.
- Transformer models.
- 宁静致远 2023年09月29日 12:37
- 1 Layer Norm 的计算公式写一下？
- 1 RMS Norm 的计算公式写一下？
- 2 RMS Norm 相比于 Layer Norm 有什么特点？
- RMS Norm 简化了 Layer Norm ，去除掉计算均值进行平移的部分。
- 对比LN，RMS Norm的计算速度更快。
- Deep Norm方法在执行Layer Norm之前，up-scale了残差连接 (alpha>1)；另外，在初始化阶段down-scale了模

## 学习路径

结合上表本地课程与论文实战，按「入门」难度循序渐进；相关技能见同子领域其它技能点。
