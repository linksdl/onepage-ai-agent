+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Attention"
skill_id = "tf-attention"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "注意力公式推导、多头注意力、变体（MQA/GQA/FlashAttention/MLA、稀疏 NSA/DSA、混合线性注意力）"
math = false
source = "sources/content/skills/tf-attention.md"
+++

# Attention

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-attention`

## 技能概述

注意力公式推导、多头注意力、变体（MQA/GQA/FlashAttention/MLA、稀疏 NSA/DSA、混合线性注意力）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Interview | 10-FlashAttention Fast and Memory-Efficient Exact Attention with IO-Awareness.pdf | PDF |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| LLMs/LLMs | 04-Attention Is All You Need.pdf | PDF |
| AI Basics/动手学强化学习 | 深度强化学习中稀疏奖励问题研究综述_杨惟轶.caj | CAJ |
| AI Basics/动手学深度学习 | transformer.md | MD |
| AI Basics/动手学深度学习 | index_origin.md | MD |
| AutoDrive/08-3D场景重建 | 3_3 稀疏视角渲染-PixelSplat.pdf | PDF |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 2D图像分割.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Tri Dao†, Daniel Y.
- Right: Speedup over the PyTorch implementation of attention on GPT-2.
- FlashAttention does not read and write the large 𝑁×𝑁 attention matrix to HBM, resulting in an 7.
- Our main goal is to avoid reading and writing the attention matrix to and from HBM.
- We open-source FlashAttention to make it easier to build on this primitive.
- FlashAttention trains Transformer models faster in wall-clock time.
- We also describe the standard implementation of attention.
- We focus here on GPUs.
- Performance on other hardware accelerators are similar [46, 48].
- The GPU memory hierarchy (Fig.
- Thus exploiting fast SRAM becomes more important.
- Each kernel loads inputs from HBM to registers and SRAM, computes, then writes outputs to HBM.
- Performance characteristics.
- Examples include most other operations: elementwise (e.
- Compilers can automatically fuse many elementwise operations [53, 65, 75].
- Standard attention implementations materialize the matrices S and P to HBM, which takes 𝑂(𝑁 2) memory.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
