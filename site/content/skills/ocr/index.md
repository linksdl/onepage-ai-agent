+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "OCR"
skill_id = "ocr"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "检测识别、版面分析与多语言"
math = false
source = "sources/content/skills/ocr.md"
+++

# OCR

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`ocr`

## 技能概述

检测识别、版面分析与多语言

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/Interview-for-Algorithm-Engineer | OCR高频知识点.md | MD |
| LLMs/llm-cookbook | 2. 语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.md | MD |
| LLMs/llm-cookbook | 2.语言模型，提问范式与 Token Language Models, the Chat Format and Tokens.ipynb | IPYNB |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| LLMs/LLMs | 58-怎么让英文大语言模型支持中文？（一） —— 构建中文tokenization.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.1-大语言模型.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.1-大语言模型-vit-clip-llava.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 自然语言处理高频知识点.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 简要介绍下OCR文字识别的一般流程？
- 端到端OCR识别主流的技术路径有哪些，有什么区别？
- 介绍一下Attention机制的原理?
- 对于中文行文本识别，CTC和Attention哪种更优？
- 对于图片中的密集文字，有什么好的处理办法吗？
- 介绍一下TPS和它的应用场景](#13.
- 单张图上多语种并存识别（如单张图印刷和手写文字并存），应该如何处理？
- OCR（Optical Character Recognition），即光学字符识别，是一种利用计算机自动识别和解析图像中的文字信息的技术。
- 它能够将纸质文档、图片、照片等载体上的文字信息转化为计算机可编辑和处理的文本数据。
- 文字识别过程一般由图像输入、预处理、文本检测、文本识别、结果输出等环节组成。
- 其中文本检测、文本识别是最核心的环节。
- CRNN模型，即将CNN与RNN网络结合，共同训练。
- 主要用于在一定程度上实现端到端（end-to-end）地对不定长的文本序列进行识别，不用先对单个文字进行切割，
- 而是将文本识别转化为时序依赖的序列学习问题，就是基于图像的序列识别。
- 整个CRNN网络结构包含三部分，从下到上依次为：
- - CNN（卷积层）：使用深度 CNN，对输入图像提取特征，得到特征图；

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
