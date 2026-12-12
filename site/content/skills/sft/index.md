+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SFT"
skill_id = "sft"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "指令数据构造、全参微调流程、损失掩码"
math = false
source = "sources/content/skills/sft.md"
+++

# SFT

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`sft`

## 技能概述

指令数据构造、全参微调流程（效果上限最高、数据充足/7B 以下首选）、损失掩码

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 41-大模型（LLMs）LLM生成SFT数据方法面.pdf | PDF |
| Learning/LLMs | 41-大模型（LLMs）LLM生成SFT数据方法面.pdf | PDF |
| Learning/LLMs-Interview | 08-SFT与微调.md | MD |
| Learning/LLMs-Interview | 08-SFT与微调.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 大模型（LLMs）LLM生成SFT数据方法面
- 宁静致远 2023年12月23日 12:23
- SFT数据集构建通常有两种方法：人工标注和使用LLM（比如GPT-4）来生成的，人工标注对于构
- 建垂直领域比较合适，可以减少有偏数据，但是成本略高；使用LLM生成，可以在短时间内生成大
- SFT数据集构建以及SFT微调Pipeline如下图所示：
- 10560）：一个通过预训练语言模型自己引导自己来提高
- • 步骤1：作者从 175个种子任务中随机抽取 8 条自然语言指令作为示例，并提示InstructGPT生
- • 步骤2：作者确定步骤1中生成的指令是否是一个分类任务。
- 如果是，他们要求 InstructGPT 根
- 据给定的指令为输出生成所有可能的选项，并随机选择特定的输出类别，提示 InstructGPT 生
- 对于不属于分类任务的指令，应该有无数的“输出”选项。
- 入优先”策略，首先提示 InstructGPT根据给定的“指令”生成“输入”，然后根据“指令”和生成的“输
- • 步骤3：基于第 2 步的结果，作者使用 InstructGPT 生成相应指令任务的“输入”和“输出”，采用
- • 步骤4：作者对生成的指令任务进行了后处理(例如，过滤类似指令，去除输入输出的重复数
- 回译在传统的机器学习中是一种数据增强方法，比如从中文翻译成英文，再从英文翻译会中文，这
- 样生成的中文与原来的中文在语义上是一致的，但是文本不同；然而SFT数据生成的回译

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第3页

'PSPOMJOFJOGPSNBUJPOBOEPSEFSJOHPGUIJTBOEPUIFS.BOOJOHCPPLT
QMFBTFWJTJU
XXXNBOOJOHDPN5IFQVCMJTIFSPGGFSTEJTDPVOUTPOUIFTFCPPLTXIFOPSEFSFEJORVBOUJUZ
'PSNPSFJOGPSNBUJPO
QMFBTFDPOUBDU
4QFDJBM4BMFT%FQBSUNFOU
.BOOJOH1VCMJDBUJPOT$P
#BMEXJO3PBE
10#PY
4IFMUFS*TMBOE
/:
&NBJM&SJO5XPIFZ
DPSQTBMFT!NBOOJOHDPN
¥CZ.BOOJOH1VCMJDBUJPOT$P"MMSJHIUTSFTFSWFE
/PQBSUPGUIJTQVCMJDBUJPONBZCFSFQSPEVDFE
TUPSFEJOBSFUSJFWBMTZTUFN
PSUSBOTNJUUFE
JO
BOZGPSNPSCZNFBOTFMFDUSPOJD
NFDIBOJDBM
QIPUPDPQZJOH
PSPUIFSXJTF
XJUIPVUQSJPSXSJUUFO
QFSNJTTJPOPGUIFQVCMJTIFS
.BOZPGUIFEFTJHOBUJPOTVTFECZNBOVGBDUVSFSTBOETFMMFSTUPEJTUJOHVJTIUIFJSQSPEVDUTBSF
DMBJNFEBTUSBEFNBSLT8IFSFUIPTFEFTJHOBUJPOTBQQFBSJOUIFCPPL
BOE.BOOJOH
1VCMJDBUJPOTXBTBXBSFPGBUSBEFNBSLDMBJN
UIFEFTJHOBUJPOTIBWFCFFOQSJOUFEJOJOJUJBMDBQT
PSBMMDBQT
3FDPHOJ[JOHUIFJNQPSUBODFPGQSFTFSWJOHXIBUIBTCFFOXSJUUFO
JUJT.BOOJOHTQPMJDZUPIBWF
UIFCPPLTXFQVCMJTIQSJOUFEPOBDJEGSFFQBQFS
BOEXFFYFSUPVSCFTUFGGPSUTUPUIBUFOE
3FDPHOJ[JOHBMTPPVSSFTQPOTJCJMJUZUPDPOTFSWFUIFSFTPVSDFTPGPVSQMBOFU
.BOOJOHCPPLT
are printed on paper that is at least 15 percent recycled and processed without the use of
elemental chlorine.
Manning Publications Co.
20 Baldwin Road Technical
PO Box 761
Shelter Island, NY 11964
Cover designer: Leslie Haimes
ISBN: 9781617297120
Printed in the United States of America
1 2 3 4 5 6 7 8 9 10 - EBM - 24 23 22 21 20 19

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第15页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)：
• 目的：对齐X-模态与Text模态+position，且不失去预训练的知识
• MM Understation： Input Projector
• MM generation： Input Projector + Output Projector + Modality Generator
• 可训练参数/总参数的比例：约2%
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第16页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)：
• 任务：caption
• 损失函数：cross-entropy loss
• 公开数据集：
• 示例：
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第17页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)：
• 目的：教导模型理解用户指令，并完成所要求的任务(+特殊任务的Token)
• 示例：
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第18页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)：
• vs Pretrain-finetune：无需改变模型的参数，就能提升zero-shot的性能
• 多任务学习的新范式
• 公开数据集：
➢ 对齐微调(Alignment tuning)
多模态大模型的训练范式

