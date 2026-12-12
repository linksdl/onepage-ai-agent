+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "OTA"
skill_id = "ota-fleet"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "车队学习：影子模式、数据回流与持续迭代"
math = false
source = "sources/content/skills/ota-fleet.md"
+++

# OTA

> **等级**：高阶 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`ota-fleet`

## 技能概述

车队学习：影子模式、数据回流与持续迭代

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | The Annotated Transformer.pdf | PDF |
| AI Basics/动手学深度学习 | index_origin.md | MD |
| AI Basics/动手学深度学习 | index.md | MD |
| PhyAIs/20260310-VLA+RL算法与实战课程-ok | sarm_subtask_annotation_code_explained_zh.md | MD |
| Learning/LLMs | The Annotated Transformer.pdf | PDF |
| Learning/LLMs-Interview | The Annotated Transformer.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第14章 人体姿态估计/.ipynb_checkpoints/14-human-pose-estimation-checkpoint.ipynb`（sha `151c8a662b97`）· 14-human-pose-estimation-checkpoint

参考文献[5]认为，这种方法有两个优点：（1）深度神经网络具有捕获全局上下文信息的能力，每一个关节的回归器都用到整张图像的信息；（2）比起以往的图模型方法，这种表示方法更加简单，不需要设计人体部分的特征表示或者检测器，也不需要设计人体关节之间的拓扑模型和交互。
<!--   -->
整个DeepPose架构分为初始阶段（initial stage）和后续的精化阶段（refinement stage）。如图 14-3 所示，DeepPose首先将整张图像作为输入，使用卷积神经网络进行全局特征提取，从而初步估计出人体关节点。在这一阶段主要是最小化预测和真实姿态向量之间的$L_2$距离。
$$
\arg \min _{\theta} \sum_{(\boldsymbol{I}, y) \in {D_{N}}}~\sum_{i = 1}^{k}\left\|\boldsymbol{y}_{i}^{(n)}-\psi_{i}(\boldsymbol{I}^{(n)} ; \theta)\right\|_{2}^{2}
$$
上式中，$k$是需要预测的肢体总数，$\theta$是网络模型的参数，$\boldsymbol{y}_{i}^{(n)}$是第$i$个节点的真值姿态向量，$\psi_{i}(\boldsymbol{I}^{(n)} ; \theta)$是网络预测的姿态向量。

<div style="text-align:center;">
    <!-- 图像 A -->
    <div style="display: inline-block; margin-bottom: 10px;">
        <img style="border-radius: 0.3125em;"
        <div style="color:orange;
        display: block;
        color: #999;
        padding: 2px;">(a) 初始阶段示意图</div>
    </div>
    <br>
    <!-- 图像 B -->
    <!-- (您可以在这里插入另一个图像元素，就像上面的示例一样) -->
    <div style="display: inline-block; margin-top: 10px;">
        <img style="border-radius: 0.3125em;"
        <div style="color:orange;
        display: block;
        color: #999;
        padding: 2px;">(b) 精化阶段示意图</div>
    </div>
    图14-3 DeepPose流程（插图来自参考文献[5]）
</div>

由于初始阶段网络的输入尺寸固定为220 $\times$ 220，网络难以兼顾细节信息和全局信息，因此作者设计了精化阶段。在这一阶段，作者通过多阶段优化前一阶段的预测结果，也就是初步的节点坐标，然后在原始图像中根据该坐标选择一定的局部区域作为候选框，达到扩充数据，增加细节的效果，从而提高了回归精度。

总的来说，DeepPose相对于以往的方法有如下创新点：
1. 对于如何使用全局观点获得关节点的坐标的问题，作者提出了使用卷积神经网络作为全局特征提取，将整张图像作为输入的方法。
2. 人体关节点本身存在分布规律，而关节点的坐标在图像

### 来源：`AutoDrive/00-产品与开发/20250110-自动驾驶产品经理全栈教程（视频+答疑）/自动驾驶产品经理全栈教程/第10章. 功能定义/001.第十章PPT.pdf`（sha `6f09e1193aee`）· 第12页

10 功能定义
功能实例--自适应巡航ACC
52
 传感器配置：前视摄像头+前向毫米波雷达，实现对前方交通参与者种类、数量的识别以及距离、速度的探测
 设计运行条件：细分为道路/场地、交通设施、交通参与者、气象条件、车辆状态与驾驶员状态
ODC项 ODC范围
道路
地理区域 半开放道路、全开放道路、封闭场地道路
道路结构 无要求
车道特征 无要求
地面特征 地面无明显反光，不会大幅降低摄像头的检测效果
附属物 无要求
障碍物 无要求
交通设施
固定交通设施 无要求
可变交通设施 无要求
交通参与者 种类、数量、属性 无要求
气象条件
天气条件 好天气、轻度坏天气（阴天、小雨、小雪）
光照条件 白天、夜晚有路灯
ODC项 ODC范围
车辆状态
启动状态 车辆已启动，电动车上电、燃油车点火
门盖状态 车辆的四门两盖关闭，充电口或加油口关闭
制动状态 无制动
车速 ［0，130］km/h
档位 D档
系统状态 软件、硬件均正常工作，无故障和异常
OTA状态 不处于OTA升级状态
关联功能 无要求
驾驶员状态
生理状态 无疲劳和注意力分散，有随时接管车辆的能力
驾驶行为 在座位上，系好安全带，不脱手

### 来源：`AutoDrive/00-产品与开发/20250110-自动驾驶产品经理全栈教程（视频+答疑）/自动驾驶产品经理全栈教程/第7章. 产品设计理念/001.第七章PPT.pdf`（sha `41cde559ffa7`）· 第9页

7 产品设计理念
跨行业融合
 智能驾驶是跨学科、跨行业的新兴方向，是人工智能与车辆工程深度结合的新生事物，涉及计算机视觉、机器学习、车辆工程、人机工程、电子
工程、信息工程、大数据等多门学科，同时包含科技行业、互联网行业和传统汽车行业的内容与方法论
 智能驾驶是多学科交叉、多领域协同的产品，兼具互联网产品和传统汽车产品的双重属性：一方面涉及先进的算法、海量的数据、无穷无尽的场
景，需通过迭代，打造极致的用户体验，必须融入互联网思维模式；一方面作为汽车整体的一部分，需保证安全性、可靠性，容易工程化落地、
批量生产，应该融入工程化思维模式
• 与整车的生产制造强相关的硬件部分，应该严格按工程化的方式开发，在设计初期就考虑到
   全生命周期的各种情况，形成可靠的平台化方案
• 底层操作系统是软件开发的基础和框架，应该在初期就全面考虑，使其具备通用性，尽量减
   少后期的变更；可以在操作系统的某些模块中，预留一些接口，保留更多的可能性
• 上层应用算法通常是模块化的软件，其单独的变更不影响整体的系统架构，在满足安全要求
   的前提下，可以快速迭代，通过OTA的方式逐步升级，允许一定的试错成本
9

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第3章、占用网络的应用/14_第三章PPT.pdf`（sha `aa30dea9cd91`）· 第16页

移动机器人/自动驾驶
自动驾驶之心
Occupancy - Occupancy networks语义补全
的一篇比较出名的论文是旷视科技的
OccDepth。
本项工作借鉴了“人类使用双眼能比单
眼更好地感知3D世界中的深度信息”的
思想，提出了名为 OccDepth 的语义场景
补全⽅法。它分别显式和隐式地利⽤图
像中含有的深度信息，以帮助恢复良好
的 3D ⼏何结构。
在 SemanticKITTI 和 NYUv2 等数据集上的
⼤量实验表明，与当前基于纯视觉的 SSC
⽅法相⽐，提出的 OccDepth ⽅法均达到
了 SOTA，在 SemanticKITTI 上整体实现了
+4.82% mIoU 的提升，其中+2.49% mIoU
的提升来⾃隐式的深度优化，+2.33%
mIoU 提升来⾃于显式的深度蒸馏。 在
NYUv2 数据集上，与当前基于纯视觉的
SSC ⽅法相⽐， OccDepth 实现了+4.40%
mIoU 的提升。 甚⾄相⽐于所有 2.5D 、
3D 的⽅法， OccDepth 仍然实现了
+1.70% mIoU 的提升。

### 来源：`AutoDrive/01-感知与融合/20240528-Occupancy数据生成与模型实战教程（视频+答疑）/22.Occupancy数据生成与模型实战教程（视频+答疑）/第六章 自监督OCC方法/001.OCC第六章 PPT.pdf`（sha `c1601fe2e10b`）· 第7页

SelfOcc 模型
自动驾驶之心
SelfOcc的贡献
◼ 首个基于三维表示的环视自监督占有预测方法
使用三维表示建模三维空间、多视角一致性
◼ 提出了更稳定更有效的自监督深度估计损失
改善了在线NeRF在自动驾驶场景的收敛性质
◼ 在多个自监督占有预测和深度估计任务上取得SOTA结果
nuScenes、SemanticKITTI、KITTI-360
www.zdjszx.com

