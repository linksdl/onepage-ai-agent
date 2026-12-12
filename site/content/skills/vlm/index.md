+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLM"
skill_id = "vlm"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "视觉编码器 + 投影层 + LLM 的组合设计"
math = false
source = "sources/content/skills/vlm.md"
+++

# VLM

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`vlm`

## 技能概述

视觉编码器 + 投影层 + LLM 的组合设计

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7&8 sec4 LLM&VLM for planning.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec3_2_TS-VLM.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec3_DynRsl-VLM.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Large VLM-based Vision-Language-Action Models for Robotic Manipulation A Survey.pdf | PDF |
| LLMs-Re/Transformer专题.pdf | Transformer专题.pdf | PDF |
| LLMs-Re/LLMs 面试之模型基础专题.pdf | LLMs 面试之模型基础专题.pdf | PDF |
| LLMs-Re/LLMs 面试之Langchain专题.pdf | LLMs 面试之Langchain专题.pdf | PDF |
| LLMs-Re/大模型微调.pdf | 大模型微调.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Pick up the drink; 3.
- Bring it to me; 4.
- Pick up the snack; 6.
- Bring it to me; 7.
- 设计一个 “轻量级、高效率” 的视觉语言模型（TS-VLM），让它能聪明地
- 融合多摄像头数据，用自然语言回答自动驾驶相关的问题（比如 “车后右侧
- ”），同时模型要小、计算要快，能直接装在
- 以轻量高效的技术设计，实现自动驾驶多视图视觉问答，解决自动驾驶多模态
- 传统模块化系统 模块独立，易于调试，可解释 易出现级联错误，泛化能力差
- 端到端系统 联合优化，性能更强 黑盒决策，缺乏可解释性
- 早期VLMs（如CLIP、BLIP） 支持视觉-语言对齐，零样本 能力强 缺乏多视图融合机制，计算量 大
- • Q0:端到端模型的“黑箱”问题：缺乏可解释性，难以满足安全关键场景需求。
- • Q2:模型笨重，计算成本高，无法实时部署
-  构建可解释性的端到端系统，生成的答案能对应场景逻辑。
-  高效融合多视图传感器数据，准确完成自动驾驶相关的 “视觉问答任务”。
-  效率与性能平衡：设计轻量化模型，在保证多视图推理精度的同时降低计算开销，适配实时部

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/18 3.1_Video-LLaVA.pdf`（sha `820111db27d5`）· 第3页

Video-LLaVA的创新点/思路
 现有方法的局限性：
• 单一模态处理：大多数LVLMs只能处理单一视觉模态
(图像-语言或视频-语言)
• 统一表示的困难：尝试使用共享视觉编码器处理图像和
视频，但性能远不如专门的视频模型(如Video-
ChatGPT)
 解决思路：
• X-LLM/Macaw-LLM：为每种模态分配特定的编码器，
通过投影层使LLMs理解图像或视频
• ImageBind-LLM：通过预对齐将不同模态转换到共同
特征空间，但间接对齐可能导致性能下降
• Video-LLaVA：在投影前对齐图像和视频的表示，使用
共享投影层将统一的视觉表示映射给LLM + 联合训练
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/24 3.4_MiniCPM-V.pdf`（sha `50dc15389b59`）· 第4页

MiniCPM-V的主体结构
 MiniCPM-V的模块组成：
➢ 视觉编码器：SigLIP
• 核心思想：用sigmoid代替对比学习损失中的softmax
➢ 输入投影：
• 浅层投影(Qwen-VL)：单层cross-attention
• 深层投影(CogVLM)
➢ LLM主干：8.5B-Llama3 | 2.8B-MiniCPM
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/24 3.4_MiniCPM-V.pdf`（sha `50dc15389b59`）· 第5页

MiniCPM-V的主体结构
 MiniCPM-V的模块组成：
➢ 视觉编码器：SigLIP
➢ 输入投影：
• 浅层投影(Qwen-VL)：单层cross-attention
• 深层投影(CogVLM)：MLP Adapter，QKV，FFN
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/第一章课件.pdf`（sha `58070989693b`）· 第12页

VLA算法历史必要性
自动驾驶之心
www.zdjszx.com
（2）基于VLM的自动驾驶方案
• 融合视觉编码器+语言模型
⇒ 场景标注, 场景问答（QA）, 高级别操作
• 优点:
零样本→稀有对象
生成人类可读的解释
• 缺点:
动作执行存在GAP
推理延迟、缺乏场景的空间理解
大语言模型的幻觉风险
• 迈向交互式、可解释驾驶系统的第一步
基于VLM的自动驾驶系统流程图

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/自动驾驶VLA课程-Sec3_2_TS-VLM.pdf`（sha `c8a6fb0c5c34`）· 第8页

背景
www.zdjszx.com
 TS-VLM贡献
 提出 Text-Guided SoftSort Pooling（TGSSP）模块 → 解决 RQ1
      动态多视图融合：提出基于文本语义的视图优先级排序机制，实现查询感知的特征聚
合。
 提出轻量级模型 TS-VLM，采用 MobileViTv2 轻量级视觉编码器 → 解决 RQ2
大幅削减参数规模，同时保留足够的场景表征能力，支持实时推理。
 基于 DriveLM 基准的全面验证→ 解决 RQ3
选择自动驾驶专用的 DriveLM-nuScenes 数据集，用 BLEU-4、METEOR 等自
然语言生成指标评估，证明模型性能超越现有 SOTA 方案。

