+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "位置编码"
skill_id = "tf-pos"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "正弦编码、可学习 PE、RoPE、ALiBi"
math = false
source = "sources/content/skills/tf-pos.md"
+++

# 位置编码

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`tf-pos`

## 技能概述

正弦编码、可学习 PE、RoPE、ALiBi

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | Cho 等。 - 2014 - On the Properties of Neural Machine Translation E.pdf | PDF |
| LLMs/llm-cookbook | 2.高级RAG管道 Advanced RAG Pipeline.ipynb | IPYNB |
| LLMs/llm-cookbook | 5. 推断 Inferring.ipynb | IPYNB |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | GPT-3- Its Nature, Scope, Limits, and Consequences.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | OpenDriveVLA.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec4_1_opendrivevla.pdf | PDF |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- October 25, 2014, Doha, Qatar.
- Recently, in (Cho et al.
- Glh(t) j−1 + Grh(t) j )] k .
- Economic growth has slowed down in recent years .
- La croissance économique a ralenti ces dernières années .
- Similarly, the authors of (Cho et al.
- Before (Sutskever et al.
- Decoder (RNNenc)(Cho et al.
- Recently, the authors of (Sutskever et al.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/Project1-摘要生成Part1.pdf`（sha `c86b009511d6`）· 第6页

3. 连续块注意力，这些各自的处理帮助模型有效捕捉序列中的长距离和短距离依
赖。在计算完块内注意力后，再在这些块之间应用注意力机制，以捕捉整个文
本的上下文关系
旋转位置嵌入（RoPE） ：RoPE 提出的一种能够将相对位置信息依赖集成到 self-
attention 中并提升 transformer 架构性能的位置编码方式。而目前很火的
LLaMA、GLM 模型也是采用该位置编码方式。其核心思想是“通过绝对位置编码
的方式实现相对位置编码”，可以说是具备了绝对位置编码的方便性，同时可以表
示不同 token 之间的相对位置关系。不同于原始 Transformers 论文中，将 pos
embedding 和 token embedding 进行相加，RoPE 是将位置编码和 query （或
者 key） 进行相乘。如果深入对RoPE感兴趣，可以参考十分钟读懂旋转编码
（RoPE） - 知乎 (zhihu.com)
YARN 机制 ：YaRN (Yet another RoPE extensioN method)用于重新调整注意力
权重，同时相比于rope改成了位置编码差值。YARN的核心思想是对注意力权重进
行重新缩放，以便在不牺牲性能的情况下，更好地处理更长的上下文。这种方法通
过调整注意力权重，使得模型能够更有效地捕捉长距离依赖关系，同时减少计算复
杂度和内存消耗。YARN机制的特点包括：

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/20 3.2_Qwen2-VL.pdf`（sha `ec4eaae5d8e2`）· 第3页

 现有方法的局限性与解决思路：
➢ 固定图像输入大小的限制：对不同尺度和细节的捕获不足
➢ 依赖静态的、冻结的CLIP风格视觉编码器：预训练模型产生的视觉表示可能不够：
➢ 缺少理解视频内容的能力
➢ 模型和数据规模增加如何影响性能的定律研究不足
 Qwen2-VL的解决思路：
➢ 原始动态分辨率(Naive Dynamic Resolution)：将不同分辨率的图像动态处理为不同数量的视觉tokens
➢ 多模态旋转位置嵌入(M-RoPE)：将位置编码分解为时间、高度和宽度，更好地建模多模态输入的位置信息
➢ 统一图像和视频的理解：图像和视频数据混合训练
➢ 研究不同参数量的模型：2B、8B和72B
Qwen2-VL的创新点/思路
自动驾驶之心

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter4/第四章 大语言模型.md`（sha `253d53706baf`）· （2）长文本处理

由于能够处理多长的上下文文本，在一定程度上决定了模型的部分能力上限，LLM 往往比传统 PLM 更看重长文本处理能力。相对于以 512 token 为惯例的传统 PLM（如 BERT、T5等模型的最大上下文长度均为 512），LLM 在拓宽最大上下文长度方面可谓妙计频出。由于在海量分布式训练集群上进行训练，LLM 往往在训练时就支持 4k、8k 甚至 32k 的上下文长度。同时，LLM 大部分采用了旋转位置编码（Rotary Positional Encoding，RoPE）（或者同样具有外推能力的 AliBi）作为位置编码，具有一定的长度外推能力，也就是在推理时能够处理显著长于训练长度的文本。例如，InternLM 在 32k 长度上下文上进行了预训练，但通过 RoPE 能够实现 200k 长度的上下文处理。通过不断增强长文本处理能力，LLM 往往能够具备更强的信息阅读、信息总结能力，从而解决诸如要求 LLM 读完《红楼梦》并写一篇对应的高考作文的“世纪难题”。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/10 多模态大模型的基础模块.pdf`（sha `e929c5396a6f`）· 第17页

视频编码器-ViT
 Visual Encoder
➢ 架构：采用 Vision Transformer (ViT) 架构
➢ 初始化：使用 Openclip 的 ViT-bigG 预训练权重
➢ 处理过程：
• 视频抽帧+缩放至特定分辨率+conv实现image patch
• 压缩Visual Feature Fequence
• (将Visual Feature Fequence按顺序与Text embedding放在一起)
 Position-Aware Vision-Language Adapter
➢ 目的：缓解长图像特征序列带来的效率问题
➢ 模块构成：Single-Layer Cross-Attention Module，随机初始化
➢ 机制：
• Query： Learnable Query Embs
• Key/Value：From Image Features
• 位置编码：引入2D绝对位置编码，以减少压缩过程中的位置细节损失
• Result：将Visual Feature Sequence压缩至固定长度256
 自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/24 3.4_MiniCPM-V.pdf`（sha `50dc15389b59`）· 第10页

MiniCPM-V的主体结构
 自适应视觉编码(Adaptive Visual Encoding)：
➢ LLaVA-UHD的解决步骤：
1. 微调切分前的图片长宽，确保图片可被patch_size整除
2. 计算大致的切分次数，再遍历得到所有可能的候选切分方案
3. 根据得到的所有候选切分方案，找到切分后子图的长宽比和
视觉编码器ViT预训练长宽比差异最小的方案
4. 将切分后的子图+原图缩略图输入视觉编码器ViT进行编码
5. 加入2D位置编码
6. Compression Layer对Token进行压缩
7. 加入<slice> and <\slice> 区分切分后的每个子图
 自动驾驶之心

