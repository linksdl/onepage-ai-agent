+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Diffusion Policy"
skill_id = "dp"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "扩散策略动作去噪、多模态动作分布、动作分块与滚动时域控制（JD P0）"
math = false
source = "sources/content/skills/dp.md"
+++

# Diffusion Policy

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`dp`

## 技能概述

扩散策略动作去噪、多模态动作分布、动作分块与滚动时域控制（JD P0）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 39 4.5_DPO代码实战.pdf | PDF |
| AI Basics/动手学强化学习 | 第13章-DDPG算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | DP.pdf | PDF |
| AutoDrive/03-规划控制与预测 | ModelPredictiveControl_TheoryandPracticeaSurveyGarca1989.pdf | PDF |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | Diffusion Policy算法与实战教程（视频课）.pdf | PDF |
| PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok | Diffusion Policy算法与实战教程（视频课）.pdf | PDF |
| PhyAIs/20241101-具身智能算法与实战课程-ok | diffusion policy原理.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- • 保持训练模型与reference model的分布一致
- ➢ 含义：KL散度通常用于比较一个概率分布与另一个参考概率分布的接近程度
- ➢ 假设我们有两个概率分布 P 和 Q，其中 P 是真实分布，而 Q 是模型或估计分布。
- • 非负性：KL散度总是非负的，即 DKL(P∣∣Q)≥0；
- • 零值条件：只有当 P 和 Q完全相同时，KL散度才等于零，即 DKL(P∣∣Q)=0，当且仅当 P=Q；
- • 不对称性：KL散度不是距离度量，因为它不满足对称性和三角不等式。
- • 假设有两个离散的概率分布 P 和 Q，它们分别定义为P={0.
- • 可以将这些概率分布看作是三个可能事件的发生概率，
- • 那么分布 P 和 Q 之间的差异程度为0.
- • 简单版本：将KL散度带入RLHF的目标函数
- 可以求解出最优策略，再将最优策略的公
- ➢ Bradley-Terry model是一种用于比较和排序多个项目或实体的统计模型。
- 它最初由Ralph Bradley和Milton Terry在
- 1952年提出，主要用于体育比赛中的胜负预测。
- • 每个项目或实体都有一个潜在的能力值，这个值反映了该项目在与其他项目比较时获胜的概率；
- • 每个项目 i 有一个潜在的能力值 αi，当项目 i 和项目 j 进行比较时，项目 i 获胜的概率为：

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/Diffusion Policy算法与实战教程（视频课）.pdf`（sha `9029e52d809e`）· 第6页

在学术界和⼯业界，扩散策略都已展现出丰富的应⽤。学术界的MIT、UC Berkeley、Stanford等顶尖实验室正在
积极推进扩散策略的理论研究和算法创新；⽽在⼯业界，从Boston Dynamics、Toyota Research等机器⼈公司到
Google、Meta等科技巨头，扩散策略已经在机械臂控制、⼯业⾃动化、精密装配等领域展现出巨⼤潜⼒。它不仅
提⾼了机器⼈动作的精确度，还⼤⼤提升了系统的鲁棒性和适应性。
这种技术正在改变传统⼯业⾃动化的⾯貌，为智能制造注⼊新的活⼒。这⼀技术⽅向已经且预计在未来5年内保持
⾼速发展，成为连接AI⼤模型与实体机器⼈的关键桥梁，有望解锁更多复杂机器⼈操作任务，推动具身智能进⼊
新的发展阶段。
⾸个Diffusion Policy算法与实战课程
Diffusion Policy的知识体系较为庞⼤，范式多，很多⼩⽩想⼊⻔并不是那么简单，甚⾄会踩很多坑。如果没有⼀
个完整的知识体系⽀撑，往往半年都难找到正确的学习⽅法。具身智能之⼼联合业内知名算法专家，⾃研了⼀套
国内⾸个⾯向具身智能diffusion policy的算法与实战课程。
本课程将基于RoboTwin这⼀先进的双臂机器⼈数字孪⽣仿真环境进⾏实践。通过这个平台，学员能够直观地理解
和实现各类扩散策略算法，从⽽掌握扩散策略在实际机器⼈控制中的应⽤⽅法。让⼤家从0到1真正掌握扩散策略

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程（视频课）.pdf`（sha `3669b54f92ef`）· 第5页

这种技术正在改变传统⼯业⾃动化的⾯貌，为智能制造注⼊新的活⼒。这⼀技术⽅向已经且预计在未来5年内保持
⾼速发展，成为连接AI⼤模型与实体机器⼈的关键桥梁，有望解锁更多复杂机器⼈操作任务，推动具身智能进⼊
新的发展阶段。
⾸个Diffusion Policy算法与实战课程
Diffusion Policy的知识体系较为庞⼤，范式多，很多⼩⽩想⼊⻔并不是那么简单，甚⾄会踩很多坑。如果没有⼀
个完整的知识体系⽀撑，往往半年都难找到正确的学习⽅法。具身智能之⼼联合业内知名算法专家，⾃研了⼀套
国内⾸个⾯向具身智能diffusion policy的算法与实战课程。
本课程将基于RoboTwin这⼀先进的双臂机器⼈数字孪⽣仿真环境进⾏实践。通过这个平台，学员能够直观地理解
和实现各类扩散策略算法，从⽽掌握扩散策略在实际机器⼈控制中的应⽤⽅法。让⼤家从0到1真正掌握扩散策略
与具身机器⼈的各种技巧，助⼒科研和求职。课程⼤纲如下：

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第3章ppt.pdf`（sha `1aa38c5b33ec`）· 第21页

为什么需要Diffusion Policy – 多模态动作分布
具身智能之心
www.zdjszx.com
在机器人操作中，下一步动作并非唯一（可以绕左边或右边去抓），如果使用传统的前馈
神经网络进行训练，为了最小化损失函数，模型可能会倾向于选择这两条路径的中间值，
这样就会导致模型学习到完全错误的策略
仅学到了一个模态 震荡杂乱的

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第六次课/Dataset.pdf`（sha `4250c923fcb2`）· 第22页

VLM/LLM Planning + Visuomotor Policy
LLM Planning as code generator
LLM Planning as sub-tasks planner
ACT: VAE based visuomotor policy
(3D) Diffusion Policy

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第四次课/L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf`（sha `ee49686f237c`）· 第3页

VLA: Vision-Language-Action Model
Visuomotor policy
• For 1 or a few tasks (skills)
• Could work with language (with modifications)
• Not able to reason complex instructions
• Focus on skill-level learning, generalize to same task
(or similar task) with different scenarios
• Examples:
• ACT, Diffusion Policy, Behavior transformer and their
variants
• Training with hundred level of data
VLA
• For general purpose robotic tasks, usually many tasks
• Work with language
• Able to reason complex instructions,
• Able to generalize to: New tasks; New scenarios; New
robots
• Examples:
• RT1, RT2, Octo, OpenVLA, RDT, Pi0, GR2, and etc
• Very large size data pre-training, and optional
finetuning
Visuomotor Policy + VLM&LLM Planning ≈ VLA

