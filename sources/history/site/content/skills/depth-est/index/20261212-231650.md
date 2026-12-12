+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "深度估计"
skill_id = "depth-est"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "单目/双目深度、Metric3D 类几何自适应、Depth Anything 半监督数据引擎（伪标签+强增强）、DPT ViT 密集预测、扩散先验（Marigold）"
math = false
source = "sources/content/skills/depth-est.md"
+++

# 深度估计

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`depth-est`

## 技能概述

单目/双目深度、Metric3D 类几何自适应、Depth Anything 半监督数据引擎（伪标签+强增强）、DPT ViT 密集预测、扩散先验（Marigold）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/AI-Agents-in-Depth-zh-CN.pdf | AI-Agents-in-Depth-zh-CN.pdf | PDF |
| LLMs/LLMs | 26-YOUR VIT BUT FASTER.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.1-大语言模型-vit-clip-llava.pdf | PDF |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |
| AutoDrive/01-感知与融合 | 单目3D与单目BEV全栈教程（视频+答疑）.pdf | PDF |
| AutoDrive/01-感知与融合 | 001.第一章 单目3D检测介绍PPT.pptx | PPTX |
| Learning/LLMs | 26-YOUR VIT BUT FASTER.pdf | PDF |
| Learning/LLMs | Reference.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/01-感知与融合/20230420-国内首个BEV感知全栈系列学习教程/7.国内首个BEV感知全栈系列学习教程/第4章、基于环视Camera的BEV感知算法/019.基于环视Camera的BEV感知算法PPT.pdf`（sha `8ddfb7e1a8cb`）· 第13页

BEVDetph主体结构
自动驾驶之心
Li et al., BEVDepth: Acquisition of Reliable Depth for Multi-view 3D Object Detection
 主体结构：核心内容围绕深度估计展开
➢ 包括图像特征提取模块，视角转换模块，BEV特征编码模块和检测模块

### 来源：`AutoDrive/01-感知与融合/20230820-多模态融合3D目标检测教程（视频+答疑）/5.多模态融合3D目标检测教程（视频 答疑）/一、多模态感知基础介绍/1_多模态感知基础介绍PPT.pdf`（sha `be2e69b7b8f8`）· 第20页

相机传感器
20
相机安装位置 功能
前视（单目/双目） 交通标志识别、车道线检测、防撞预警以及3D目标检测等
后视 倒车影像
侧视 盲点监测
环视 实现全景感知
车内主驾驶位 驾驶员疲劳及注意力监测
优点：成本低，部署相对简单
双目
多目（环视）
单目
缺点：难以实现准确的深度估计，从而导致定位精度低
优点：深度估计准确，定位精度高
缺点：立体匹配算法计算量大，对系统要求较高
优点：感知范围大，安全性较高
缺点：对系统的配置（安装位置及计算资源）要求较高

### 来源：`AutoDrive/01-感知与融合/20230910-Occupancy从入门到精通全栈课程/10.Occupancy从入门到精通全栈课程（视频 答疑）/第6章、占用网络前沿探索/35_第六章PPT-part1.pdf`（sha `f0e23674f1c9`）· 第18页

NeRF监督Occupancy Networks
自动驾驶之心
method - multi frame photometric loss：
其实最直接的对预测的occupancy进行自监督学习的方式是NeRF原始的方式，即用渲染得到的
RGB图片与训练图片之间计算loss。但不幸的，通过实验我们发现这种朴素的方式效果并不好，
可能是因为训练视角太少，并且大范围室外场景本身也对NeRF不友好。而自监督深度估计是比
较成熟的技术，可以很好的学出geometry信息。
为了得到每一视角下的深度图，我们需要体素渲染（volume rendering）。NeRF中的采样方式是
在欧式三维空间中的一条射线上均匀采样。但这种方式显然在我们的方法中不适用，在相机位
置距离坐标系原点比较近的假设下，我们首先在参数化空间中进行均匀采样。我们固定了采样
距离，由于内外空间边界处是各向异性的，所以每条射线上的采样点数都不同。最后我们再将
这些采样点反变换到原始欧氏空间得到真实的采样距离，从而计算深度值。

### 来源：`AutoDrive/01-感知与融合/20230925-单目3D与单目BEV全栈教程/单目3D与单目BEV全栈教程（视频+答疑）.pdf`（sha `edb7e8812a06`）· 第3页

纯视觉3D的学习路线
当前纯视觉3D⽅案主要包括多⽬BEV⽅案和单⽬3D/BEV⽅案。通常认为，视觉3D检测的发展路径是：2D⻋
轮检测+地平假设->单⽬3D检测->BEV检测和occupancy检测。
如果想要更全⾯学习和理解纯视觉3D检测，需要认真将整个流程⾛⼀遍。
2D⻋轮检测+地平假设，需要了解成熟的2D检测器，faster rcnn和CenterNet等，以及图像坐标系到相
机坐标系再到⻋身坐标系的转换。
单⽬3D检测，需要学习CenterNet3D,FCOS3D和DD3D等单⽬3D检测算法，单⽬3D的核⼼是如何通
过相机的⼏何投影模型和3D投影点等先验，得到准确深度估计。另外，像DD3D等算法，借助lidar数
据预训练使得模型具有深度感知能⼒。
单⽬BEV检测，需要学习PETR,BEVDET和CaDNN等算法，学习如何把2D特征3D化，像CaDDN和
BEVDET是借助深度估计⽹络。⽽PETR和BEVFormer是借助transformer来隐式做特征转换。
单⽬Occupancy检测。需要学习VoxFormer, FB-OCC和MonoNeRD等算法。Occupancy模型输出3D空
间的每个⽹格是否被占⽤。由于是在3D空间做运算，计算量⼤，如何设计轻量化的Occupancy⽹络值
得研究。另外，现在的occupancy的标签是通过⾼线速的激光雷达，通过多帧叠加⽣成的，难以⼤规模

### 来源：`AutoDrive/01-感知与融合/20240528-Occupancy数据生成与模型实战教程（视频+答疑）/22.Occupancy数据生成与模型实战教程（视频+答疑）/第一章 OCC 感知算法介绍/001.OCC第一章 PPT.pdf`（sha `49b1fe8a044e`）· 第9页

3D 分割与 2D 分割有什么不同
自动驾驶之心
www.zdjszx.com
pOCC感知是深度估计的3D扩展
p深度估计
p输入：图片
p输出：每个2D像素的深度
p3D占用预测
p输入：图片
p输出：每个3D体素是否被占有
p3D占用可以被转化为深度
p深度估计只预测了3D占用在相机可
视范围内的表面占用情况

