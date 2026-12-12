+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模仿学习"
skill_id = "il"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "BC/Diffusion Policy、动作表征、多模态、数据效率"
math = false
source = "sources/content/skills/il.md"
+++

# 模仿学习

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`il`

## 技能概述

BC/Diffusion Policy、动作表征、多模态、数据效率

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Refined Policy Distillation From VLA Generalists to RL Experts.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf | PDF |
| LLMs/llm-cookbook | 4.检查输入-监督 Moderation.ipynb | IPYNB |
| LLMs/llm-cookbook | 5.处理输入-思维链推理 Chain of Thought Reasoning.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 3-filter-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 3-filter-notebook-checkpoint.ipynb | IPYNB |
| AI Basics/动手学强化学习 | IL&DRL_ERIC.pptx | PPTX |
| AI Basics/动手学强化学习 | dyna.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- OpenVLA variants fine-tuned for ManiSkill3.
- ManiSkill3 to evaluate RPD.
- The camera perspectives shown in Fig.
- ManiSkill3 calls this the human camera.
- Diffusion Policy unstable.
- Middle: Increase depth could be harmful to the model performance.
- Diffusion Policy in Robotics.
- Diffusion Policy in transformer architecture fails to scale up.
- Policy, we leverage MetaWorld as our testbed.
- Top: Overview of Our ScaleDP.
- Bottom: Details of our ScaleDP block.
- Cross-attention block.
- Adaptive Layer Norm (AdaLN) block.
- Non-causal Attention.
- ScaleDP-S, ScaleDP-B, ScaleDP-L, and ScaleDP-H.
- Table I gives details of the configs.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第四章/4-1.pdf`（sha `fe0fec80a7dd`）· 第5页

Contributions of 3D Diffusion Policy
• 提出DP3，将稀疏点云编码为紧凑3D特征并作为扩散模型条件，显著减少示范数量。
• 在72个模拟任务和4个真实机器人任务上进行大规模评测，DP3在模拟中以10条示范即超越
基线24.2%（相对提升），真实环境中仅40条示范下成功率达85%。
• 对比多种3D表示与点云编码器，系统性地验证了简单点云+轻量MLP的优势。
• 观察到DP3在真实部署中几乎无安全违规，突显3D信息对避免硬件碰撞的帮助。
如何在离线模仿学习中，以最少的人类示范数据获得鲁棒且具泛化能力的机器人技能
将简单高效的3D视觉表示与扩散策略相结合，大幅提升数据效率与泛化能力，并在模
拟与真实环境中均取得显著性能与安全性提升。

### 来源：`PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑）/第1章. VLN基础介绍 (2小节)/1_VLN基础介绍.pdf`（sha `afa05d1ba2ae`）· 第19页

算法如何学习？ www.zdjszx.com
具身智能之心
模仿学习 强化学习
• 需要示范数据：最短路径，人类标注
• 监督信号：是否和示范路径一致
• 训练速度快
• 存在错误的累积风险
• 通过与环境的交互来学习，获取奖励
• 监督信号：奖励的最大化。 巴普洛夫的狗
• 数据效率低
• 可以学习自我纠正

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/Diffusion Policy算法与实战教程（视频课）.pdf`（sha `9029e52d809e`）· 第1页

⾃动驾驶之⼼
进店逛逛
Diﬀusion Policy算法与实战教程（视频课）
国内⾸个⾯向具身智能领域的Diﬀusion Policy算法与实战教程，更多欢迎咨询微信AIDriver004
￥ 799 ￥1299
有效期：365 天
⽴即购买
 ⼿机观看
扩散策略：重新定义机器⼈智能控制的未来
具身智能，作为机器⼈学习与⼈⼯智能紧密交织的前沿交叉领域，正以⼀种颠覆性的姿态重新诠释着智能机器⼈
与环境之间的交互模式。在这⼀领域中，扩散策略通过将扩散模型的创新性原理引⼊运动控制，开创了⼀种全新
的范式。其核⼼机制是通过精妙的逐步去噪过程，⽣成精确的机器⼈动作序列。这⼀过程恰似⼀位技艺精湛的⼯
匠，从⼀块粗糙的原⽯开始，经过精⼼雕琢，逐渐使其成为⼀件精美的艺术品。在复杂任务的执⾏中，扩散策略
的独特优势展露⽆遗。例如，当机器⼈需要在复杂的迷宫环境中规划路径，或机械臂需要将物体精准放置到指定
位置等强调终点约束的任务中，扩散策略能够⼀次性⽣成完整的运动轨迹，既保证了路径的连续性，⼜确保了终
点的精确性，充分体现了其在⽬标导向控制⽅⾯的卓越性能。正因如此，扩散策略已毫⽆争议地成为模仿学习
（Imitation Learning）领域中最具潜⼒与发展前景的⽅法之⼀。
详情 ⽬录
/g0
课程
登录视频课程 具身智能 公开课系列 综述学习 讲师招聘 关于我们 我的已购练习记录
学习记录
 搜索

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程（视频课）.pdf`（sha `3669b54f92ef`）· 第1页

⾃动驾驶之⼼
进店逛逛
视频课程 具身智能 公开课系列 综述学习 讲师招聘 关于我们
 我的已购学习记录
 搜索
Diﬀusion Policy算法与实战教程（视频课）
国内⾸个⾯向具身智能领域的Diﬀusion Policy算法与实战教程，更多欢迎咨询微信AIDriver004
拼团价 ¥ 879 ¥999
40 ⼈订阅
有效期：365 天
发起拼团
单独购买
 ⼿机观看
扩散策略：重新定义机器⼈智能控制的未来
具身智能，作为机器⼈学习与⼈⼯智能紧密交织的前沿交叉领域，正以⼀种颠覆性的姿态重新诠释着智能机器⼈
与环境之间的交互模式。在这⼀领域中，扩散策略通过将扩散模型的创新性原理引⼊运动控制，开创了⼀种全新
的范式。其核⼼机制是通过精妙的逐步去噪过程，⽣成精确的机器⼈动作序列。这⼀过程恰似⼀位技艺精湛的⼯
匠，从⼀块粗糙的原⽯开始，经过精⼼雕琢，逐渐使其成为⼀件精美的艺术品。在复杂任务的执⾏中，扩散策略
的独特优势展露⽆遗。例如，当机器⼈需要在复杂的迷宫环境中规划路径，或机械臂需要将物体精准放置到指定
位置等强调终点约束的任务中，扩散策略能够⼀次性⽣成完整的运动轨迹，既保证了路径的连续性，⼜确保了终
点的精确性，充分体现了其在⽬标导向控制⽅⾯的卓越性能。正因如此，扩散策略已毫⽆争议地成为模仿学习
（Imitation Learning）领域中最具潜⼒与发展前景的⽅法之⼀。
2⼈拼团更优惠 距离活动结束仅剩 3 天 07  : 19  : 18
详情 ⽬录
/g0
课程

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.3 测试时VLA-RL.pdf`（sha `1cae23ba8805`）· 第6页

具身智能之心
VLA-RL中的价值指导： V-GPS方法详解
Value-Guided Policy Steering (V-GPS)
首个将预训练的强化学习表征作用于VLA测试阶段的工作
解决的问题及核心贡献：
1. 通过离线强化学习来优化模仿学习带来的较差泛化性和对
数据的强拟合
2. 以二阶段的方式直接部署价值头在VLA后端，无需微调且
保持部署效率

