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

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第6章、占用网络前沿探索/36_第六章PPT-part2.pdf`（sha `0039be4b83ce`）· 第8页

Occupancy Networks和自动驾驶前沿
自动驾驶之心
基本概念 典型案例 定义
端到端自动驾驶 上海AILab的
UniAD，
鉴智机器人的
GraphAD
端到端自动驾驶是一个使用深度学习直接从输入传感器数据（如相
机、雷达和激光雷达）到控制命令（如转向、加速和制动）映射的
自动驾驶系统设计方法。这种方法尝试通过一个单一的复杂网络
（通常是一个深度神经网络）学习整个驾驶任务，而不是将驾驶任
务分解为不同的子任务（检测、规划、控制等）。
World Models Wayve在
CVPR2023的
workshop上展
示的GAIA-1
世界模型（World models）在自动驾驶的上下文中，指的是车辆试图
构建其周围环境的内部模型。它使用来自车辆传感器的数据来理解
和预测环境中其他参与者的行为，以及路况的变化。这些模型试图
捕捉环境的复杂动态，以便可以在不确定的、实时的情况下做出合
适的决策。
Foundation Models OpenAI的
chatGPT
Foundation model特指被大量数据预训练，且能在很多不同任务上进
行微调的模型。它们通常是大型的深度学习模型，例如GPT-3或BERT，
它们在NLP（自然语言处理）任务中非常受欢迎。Foundation model
因为其广泛的适用性和强大的泛化能力而受到关注。这类模型训练
成本很高，但一旦训练完成，可以适用于多种不同的下游任务。
LLM（Large Language Models）是foundation models的一个子集。

### 来源：`AutoDrive/01-感知与融合/20240610-BEV模型部署全栈教程（3D检测+车道线+Occ）/18.BEV模型部署全栈教程(3D检测+车道线+Occ)/0. 资料/pdf/第六章/6.2.1 BEV障碍物自动化标注思考.pdf`（sha `011c25738060`）· 第7页

BEV障碍物自动化标注思考
自动驾驶之心
www.zdjszx.com
参考论文:
UniSim: A Neural Closed-Loop Sensor Simulator
DriveDreamer: Towards Real-world-driven World Models for Autonomous Driving
DriveDreamer-2: LLM-Enhanced World Models for Diverse Driving Video Generation
MagicDrive: Street View Generation with Diverse 3D Geometry Control
MagicDrive3D: Controllable 3D Generation for Any-View Rendering in Street Scenes

### 来源：`AutoDrive/07-论文带读/20231220-国内首个大模型与自动驾驶应用论文带读教程（视频+答疑）/国内首个大模型与自动驾驶应用论文带读教程（视频+答疑）.pdf`（sha `9ce83994aa83`）· 第2页

LLM因其卓越的性能⽽引起了⼴泛的关注，越来越多的研究⼈员开始探索和利⽤LLM强⼤的语⾔理解、解
释、分析和推理能⼒来解决以前难以甚⾄不可能解决的问题。以CLIP为代表的Vision-Language Models
(VLMs)同样为多模态领域带来了⾰命性的变⾰，对图像和⽂本进⾏联合学习的能⼒颠覆了以往的单模态学
习⽅式，使得模型能够对图像和⽂本的关系有更深⼊的理解。随着LLM的兴起，⼈们越来越关注探索如何
有效地将视觉模块纳⼊LLM以执⾏多模态任务即Multimodal Large Language Models（MLLM）。
⾃动驾驶的⽬标是开发⽆需⼈⼯⼲预、减少事件和提⾼交通效率的⻋辆。由汽⻋⼯程师协会定义的从L0级
(⽆⾃动化)到L5级(完全⾃动化)驾驶⾃动化级别。随着⾃主性的增加，⼈⼯⼲预减少，⽽⻋辆理解周围环境
的需求增加。这种理解环境的需求促使⾃动驾驶系统不断演进和发展，涉及诸如计算机视觉、传感技术和
决策制定等多个领域的创新。⼤语⾔模型（LLM）已经证明了包括理解上下⽂、逻辑推理和⽣成答案在内
的能⼒。⼀个⾃然的想法是利⽤这些能⼒来增强⾃动驾驶的能⼒，⽬前可以结合的任务类型如下图所示：

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/001.第一讲课件.pdf`（sha `73908aefbfc7`）· 第17页

总结
自动驾驶之心
• 无论是业界还是学界, 现在对于world model的研究都非常火热.
• World Model
• 能够生成图片、视频(单目, 多view)、Lidar、Occupancy ……
• 能够预测action、waypoints、
• 能够和LLM相结合
• 涉及的知识面比较宽
• CV、bev感知、Occupancy
• 多模态
• 轨迹预测
• GPT
• Diffusion
• LLM

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/015.第八讲课件.pdf`（sha `5c57a2837be5`）· 第5页

题目&摘要
自动驾驶之心
Motivation
方法
优点
- MLLM & Diffusion
- 提供一种新思路
- 提出Adrivier-I
- 以vision-action
pairs作为输入
- 自回归地预测
控制信号
- 然后再用预测
的控制信号作
为condition 预
测将来的桢。
- ……
- Adriver-I achieves
the autonomous
driving in the world
created by itself.
- 在nuScenes和私有
数据集上表现很好

