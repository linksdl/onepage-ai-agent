+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "世界模型"
skill_id = "world-model"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "视频生成式场景合成与隐式规划，自驾与具身通用"
math = false
source = "sources/content/skills/world-model.md"
+++

# 世界模型

> **等级**：高阶 ｜ **子领域**：端到端与学习范式 ｜ **技能 ID**：`world-model`

## 技能概述

视频生成式场景合成与隐式规划，自驾与具身通用；扩散式/自回归两条路线

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | 3d-vla A 3d vision-language-action generative world model.pdf | PDF |
| PhyAIs/20260320-具身世界模型算法与实战教程 | 第四章_笔记.pdf | PDF |
| PhyAIs/20260320-具身世界模型算法与实战教程 | 大作业.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 世界模型与自动驾驶小班课（视频+答疑）.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 4.3 基于世界模型的一段式端到端.pdf | PDF |
| AI Basics/动手学强化学习 | 第4章-动态规划算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | 基于深度强化学习的机械臂轨迹规划仿真_郑钧天.caj | CAJ |
| AutoDrive/03-规划控制与预测 | 轨迹预测理论与实战课程（视频+答疑）.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Taking a step forward, recent works (Huang et al.
- What should I do next?
- Detect the knife with 3D B-box.
- Describe the task with 3D B-box.
- This[locationtokens]is?
- Pick up the red cup.
- Push the blue block into the drawer.
- What will happen if <action> ?
- Examples from our 3D Embodied Instruction Tuning Dataset.
- User: <scene>[embed]</scene> Executenow.
- User: The initial scene is <scene>[embed]</scene> Findsome snacks for me.
- Overview of our 3D-VLA pipeline.
- The left part shows our goal-generation capability.
- This generated goal state can then be fed back to our model to guide the robot control.
- Our data are curated from various sources.
- Robot Datasets: We select 12 datasets (Brohan et al.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（视频+答疑）.pdf`（sha `e70eb27a31e4`）· 第1页

⾃动驾驶之⼼
进店逛逛
视频课程 具身智能 公开课系列 综述学习 讲师招聘 关于我们
 我的已购学习记录
 搜索
世界模型与⾃动驾驶论⽂带读课程（视频+答疑）
世界模型与⾃动驾驶论⽂带读课程，⼀览⾃动驾驶前沿！
¥ 419 ¥499
88 ⼈订阅
有效期：365 天
⽴即购买
 ⼿机观看
在CVPR 2023 WAD Workshop上，Tesla⾃动驾驶团队⼜丢出⼀个重磅炸弹，world model！短短⼏个⽉已经快速
席卷了国内整个智驾圈！
详情 ⽬录
/g0
课程

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（视频+答疑）.pdf`（sha `e70eb27a31e4`）· 第2页

何为世界模型？具体来说world model凭借⾃动驾驶⻋辆采集的⼤量实景视频数据，利⽤⽣成模型⽣成未来场景，
并和真实的未来时刻数据对⽐，从⽽构建损失，这样就可以不依赖标注信息对模型进⾏训练！！！汽⻋⼈嗅到了
⼀丝未来⾃动驾驶的味道~显⽽易⻅世界模型可以⽤作仿真⼯具来⼤规模⽣成仿真数据，尤其是极其罕⻅的Corner
Case，这往往是⾃动驾驶能⼒上限的关键核⼼。更何况world model的⽣成式架构可以很灵活地嵌⼊到诸如⾃动驾
驶感知、⼤语⾔模型等其他框架中！
⾃动驾驶的⽬标是开发⽆需⼈⼯⼲预、减少事件和提⾼交通效率的⻋辆。随着国内智能驾驶的⼤规模铺开和智能
汽⻋⾃主性的不断增加，⾃动驾驶⻋辆需要对环境有着越来越深刻的理解。⽽world model正是打开⾃动驾驶未来
⼤⻔的钥匙！

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（视频+答疑）.pdf`（sha `e70eb27a31e4`）· 第3页

特别是近⼏⽉，world model瞬间引爆了学术界和⼯业界的热情，后续⼯作如⾬后春笋般不断涌现，相信明年将会
是world model发⼒的关键⼀年。⾃动驾驶公司/机器⼈公司/互联⽹公司，都在争抢相关⼈才...可以预⻅，明年各
⼤公司将会争抢世界模型的相关⼈才！！！
新兴赛道想快速切⼊？
世界模型的爆发也就这⼏个⽉的时间，从最基础的⽣成未来场景开始，近期⼜出现了世界模型和OCC的结合，世
界模型和轨迹预测、Planning的结合，可以预⻅世界模型即将席卷整个⾃动驾驶感知领域，占坑要趁早啊！
世界模型结合⾃动驾驶作为新兴技术领域，展现着巨⼤的潜⼒和影响。这种前沿技术对于快速学习和深⼊理解提
出了挑战。因此，⾃动驾驶之⼼推出了国内⾸个世界模型论⽂带读课程。该课程旨在为⼤家提供⼀个系统化的学
习平台，梳理了多篇经典论⽂，特别关注了它们在⾃动驾驶领域的应⽤。这个课程的⽬的是帮助学习者更好地理
解这些新兴技术，为其进⼀步地发展和应⽤打下扎实的基础，课程⼤纲如下：

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/3.3 过度建模.pdf`（sha `025083b3cbdb`）· 第14页

14
14
S 0
S 1
S n
World Model
Training Data
World Model
World Model Training
• Collect data in real-world to train world model, which is used to train RFM with physics-aware feedback.
S 0
S 1
Physics-aware
World Model
World
Model
a 0
a 1
. . .
Pull
a 0
Reward
14具身智能之心
Real-to-Sim 世界模型训练

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/4.1.在线强化学习.pdf`（sha `d033d0f6abe9`）· 第22页

r
具身智能之心
训练稳定：World-Env：Worldmodel+Online RL论文解读
世界模型当虚拟训练场+ VLM 作为rewardmodel
Worldmodel利用来几何特征、action、memory，提升预测能力
低成本，在worldmodel中训练，但存在模型幻觉问题（生成式固有问题）
但仍然存在sim2realgap问题

