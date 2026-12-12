+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LLM"
skill_id = "llm"
level = "进阶"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "预训练-微调-对齐全流程；VLA/VLN 的语言底座"
math = false
source = "sources/content/skills/llm.md"
+++

# LLM

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`llm`

## 技能概述

预训练-微调-对齐全流程；VLA/VLN 的语言底座

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| Learning/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| Learning/LLMs-Interview | 07-预训练与数据工程.md | MD |
| Learning/LLMs-Interview | 07-预训练与数据工程.pdf | PDF |
| LLMs-Re/大模型微调.pdf | 大模型微调.pdf | PDF |
| LLMs/llm-cookbook | 2. 为什么要微调 Why finetune.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 指令微调 Instruction finetuning.ipynb | IPYNB |
| LLMs/LLMs | 34-基于lora的llama2二次预训练.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- （三） —— 对预训练模型进行指令微调
- 宁静致远 2023年09月29日 12:32
- 一、为什么需要对预训练模型进行指令微调？
- 在之前讲过的继续预训练之后，我们应该对数据处理到训练、预测的整个流程有所了解，其实，基本上过程是差
- 比如chatglm、llama、bloom等，要想使用它，得了解三个方面：
- 输入数据的格式、tokenization、模型的使用方式。
- 二、对预训练模型进行指令微调 数据 如何处理？
- 数据的输入的话，一般情况下我们要在模型的官方代码上找到数据输入的那部分，或者说找到其它的一些开源的
- 找一份小的数据集，将这部分单独拿出来运行一下，看一下输出是什么。
- 比如一般看一下input_ids里面的特殊标记，labels是怎么构造的。
- 里面需要额外传入span和length，与一般的不同只需要传入input_ids和labels。
- 这里我们看下chatglm的数据格式是怎么样的，在test_dataset.
- 指令数据一般由三部分组成：instruction(instruct)、input(query)、output(answer)，分别表示提示指令、文本、
- 构造的时候一般是instruction和input进行拼接，当然input可能是为空的，最终对output进行预测。
- 需要注意的是，除了instruction之外，可能还有特殊的prompt，不同模型的prompt是不一样的，比如：
- 我们在构造的时候最好想之前预训练模型那样构造样本。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。
