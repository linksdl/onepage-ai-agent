+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MoE"
skill_id = "moe"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "路由机制、专家负载均衡、稀疏推理"
math = false
source = "sources/content/skills/moe.md"
+++

# MoE

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`moe`

## 技能概述

路由机制、专家负载均衡、稀疏推理

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 80-MOE（Mixture-of-Experts）篇.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 自动驾驶VLA课程-Sec4_2_drivemoe.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | ForceVLA_Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation.pdf | PDF |
| Learning/LLMs | 80-MOE（Mixture-of-Experts）篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 宁静致远 2024年01月27日 19:14
- 一、为什么需要 MOE（Mixture-of-Experts）？
- 二、MOE（Mixture-of-Experts）的思路是什么样的？
- MOE（Mixture-of-Experts） 作为一种基于稀疏 MoE 层的深度学习模型架构，能够将大模型拆分成多个小模型
- (专家，expert)， 然后在每轮迭代过程中，根据样本数量决定激活一定量的专家用于计算，实现节省计算资源的
- 目的； 同时，MOE（Mixture-of-Experts） 引入可训练并确保稀疏性的门( gate )机制，以保证计算能力的优化。
- 与密集模型不同，MoE 将模型的某一层扩展为多个具有相同结构的专家网络( expert )，并由门( gate )网络决定
- 激活哪些 expert 用于计算，从而实现超大规模稀疏模型的训练。
- 以下图为例，模型包含 3 个模型层，如(a)到(b)所示，将中间层扩展为具有 n 个 expert 的 MoE 结构，并引入
- Gating network 和 Top_k 机制，MoE 细节如下图(c)所示。
- • 一、为什么需要 MOE（Mixture-of-Experts）？
- • 二、MOE（Mixture-of-Experts）的思路是什么样的？
- • 三、介绍一下 MOE（Mixture-of-Experts）分布式并行策略？
- • 六、MoE为什么可以实现更大模型参数、更低训练成本？
- • 七、MoE如何解决训练稳定性问题？
- • 八、MoE如何解决Fine-Tuning过程中的过拟合问题？

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/自动驾驶VLA课程-Sec4_2_drivemoe.pdf`（sha `3d656caf282b`）· 第7页

背景
www.zdjszx.com
 研究挑战
➢ RQ1：如何动态选择关键摄像头视角？
需设计轻量级路由机制，基于驾驶上下文（如目标车道、障碍物位置）精准筛选高价
值视角，同时保留空间结构。
➢ RQ2：如何实现驾驶技能的专家专业化？
需避免专家间干扰，确保每个专家专注特定行为（如超车、紧急制动），同时平衡专
家负载，防止“专家崩溃”。
RQ1 (视觉选择)
 Vision MoE
RQ2 (技能冲突)
 Action MoE

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/自动驾驶VLA课程-Sec4_2_drivemoe.pdf`（sha `3d656caf282b`）· 第11页

方法
www.zdjszx.com
 场景专精视觉 MoE (Scene-Specialized Vision MoE)
1. 核心直觉
模拟人类注意力+去冗余：“注视前方 (Fixed) + 按需扫视 (Dynamic)” 策略，摒弃多余。
2. 路由机制
• 轻量化决策输入：仅依赖 前视特征+ 导航目标，计算开销低 。
• Top-K 动态激活：实时计算视角重要性，仅激活 Top-k 关键视角进入 VLM 。
3. 监督策略 ：显式监督，引入基于规则的几何重要性标注，运用交叉熵损失函数。
最终输入流：2 帧固
定前视+ k 帧动态视
角 (补充空间盲区)

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/1.0-第一章课件.pdf`（sha `5c8390484132`）· 第18页

一段式端到端
• 自动驾驶中的VLA: DriveMoE
• 仍将动作（Action）描述为规划出的点序列（x, y）
• 点序列转化成方向盘、刹车、加速动作的过程仍由后处理完成
• 未来的VLA必然会尝试直接输出驾驶动作
自动驾驶之心
单视角特征提取 VLM对齐多模态信息
可学习的带权重的
视角特征提取器
可学习的带权重的
分场景动作规划专家模型

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.5-DeepSeek.pdf`（sha `2723ff445612`）· 第9页

2.5.4 DeepSeek MoE
自动驾驶之心
• MoE: Mixture of Experts, 混合专家模型
• 参数量小，更低成本达到和大模型相当的效果
T x D
T x D
Multi-Head
Attention
Add & Norm
FFN
Add & Norm
Transformer的Encoder
T x D
T x D
Multi-Head
Attention
Add & Norm
Multi-FFN
Add & Norm
MoE版Encoder
Router
FFN
1
FFN
2
FFN
3
FFN
4

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.5-DeepSeek.pdf`（sha `2723ff445612`）· 第10页

2.5.4 DeepSeek MoE
自动驾驶之心
• 共享Experts和Routed Experts共存
• 共享：每次必用。Routed：由router选择
• Expert的load balance问题
• 只有超大规模训练才需要解决，负载失衡会导致一些experts一直被调用，进而导致另一部
分机器长时间空闲

