+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CUDA"
skill_id = "cuda"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GPU 并行线程模型、显存优化、Nsight 调优（JD P0）"
math = false
source = "sources/content/skills/cuda.md"
+++

# CUDA

> **等级**：基础 ｜ **子领域**：工程优化 ｜ **技能 ID**：`cuda`

## 技能概述

GPU 并行线程模型、显存优化、Nsight 调优（JD P0）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/01-感知与融合 | 1_第一章课件 并行处理、GPU体系架构与课程简介.pdf | PDF |
| AutoDrive/01-感知与融合 | 代码地址.txt | TXT |
| PhyAI-shenlan/21-CUDA入门与深度神经网络加速 | 3-CUDA C编程及GPU基本知识.pdf | PDF |
| LLMs/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| Learning/LLMs | 83-自定义 CUDA 函数的轻量级包装器 —— bitsandbytes篇.pdf | PDF |
| PhyAI-shenlan/21-CUDA入门与深度神经网络加速 | 1-CUDA入门与深度神经网络加速 第一期 开课仪式.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| Learning/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- - 2022年在早稻田大学取得Ph.
- - 在日本某自动驾驶头部企业从事深度学习研发
- Chapter 1: 并行处理与GPU体系架构
- • 通过docker与Dockerfile进行环境搭建
- • vscode与neovim编辑器的环境搭建
- • 理解CUDA中的Grid和Block的概念
- cpp的相互引用以及如何构建Makefile
- • 使用Error handler进行快速的错误排查
- 3 共享内存以及Bank Conflict
- • 理解何时发生bank conflict以及其缓解策略
- • TensorRT的工作流、优化极限介绍
- 4 分析如何生成TensorRT推理引擎
- • 使用nsys以及trtexec的日志学习TensorRT的优化
- Chapter 4: TensorRT模型部署优化
- • 1x1 conv和 depthwise conv的部署缺点
- • concat和shortcut对memory的不友好

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
