+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "触觉传感"
skill_id = "tactile"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GelSight/DIGIT 视触融合策略（JD P1）"
math = false
source = "sources/content/skills/tactile.md"
+++

# 触觉传感

> **等级**：进阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`tactile`

## 技能概述

GelSight/DIGIT 视触融合策略（JD P1）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | TLA_Tactile-language-action model for contact-rich manipulation.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | VTLA_Vision-tactile-language-action model with preference learning for insertion manipulation.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Multimodal Artificial Intelligence Systems.
- Internet-scale video dataset into the VLA.
- In this task, the robot equipped with GelStereo 2.
- The process of the peg-in-hole task is described as follows.
- Otherwise, the task fails.
- Architecture of Tactile-Language-Action model.
- Given the tactile images and text instruction, TLA predicts the 3-dimensional robot actions.
- An example of TLA Dataset.
- An example of the TLA data is shown in Fig.
- Action model, as shown in Fig 2.
- Figure 1: Overview of VTLA.
- This restriction hinders their applicability in contact-rich manipulation scenarios.
- The technical contributions of VTLA are twofold.
- Figure 2: The data collection diagram and data examples of the VTLA dataset.
- Vision-Language-Action (VLA) paradigm.
- OpenVLA, adopt similar methods.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第2章ppt.pdf`（sha `5332306bb0a7`）· 第7页

1.2 仿真环境
具身智能之心
www.zdjszx.com
1. 传感器
RGB-D相机、力/触觉传感器、Lidar
2. 碰撞检测
重置仿真环境到初始状态（常用于 episode 开始）
3. 约束条件
固定约束、铰链、滑轨等，常用于绑定物体或关节限制
4. 渲染与可视化
可视化调试（坐标轴、轨迹线、调试滑块）
5. 环境参数
物体属性（摩擦系数、质量、贴图、光照）

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第一章：具身基础介绍.pdf`（sha `9f0a53b3e7eb`）· 第12页

具身智能之心
www.zdjszx.com
具身智能的核心挑战：传感器噪声
Ø 多源感知噪声：视觉、触觉、力觉等各类传感器普遍存在噪声与延迟
Ø 特殊物体识别困难：对透明、反光或微小物体的感知常常不稳定，容易出现深度缺失
Ø 部分可观测性：目标可能被遮挡，且环境动态变化不可完全预测，使得感知结果不完备
透明的物体
 深度图噪声 & 遮挡的点云
无深度区域 遮挡场景
重点：面试某大厂具身部门时被问到触觉传感器很难完全模拟人类真实交互时的“触感体验”怎么办？

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第五章ppt.pdf`（sha `3eb8269c8d6d`）· 第8页

机器人的多模态感知
www.zdjszx.com
*触觉传感器 GelSight
触觉传感器 DM-Tac W
如果相机是机器人眼睛，那触觉与力觉就是手的知觉
力传感器 → 反映受力与扭矩
触觉传感器作用：
• 判断是否接触、接触位置
• 控制抓取力度
• 检测滑动 / 摩擦变化
有触觉传感器需求的话首选GelSight！

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第五章ppt.pdf`（sha `3eb8269c8d6d`）· 第9页

力触数据形式
www.zdjszx.com
timestamp, Fx, Fy, Fz, Tx, Ty, Tz
0.000, 1.24, -0.31, 9.81, 0.02, -0.01, 0.00
0.005, 1.30, -0.28, 9.75, 0.02, -0.01, 0.00
...
文件格式：通常用numpy文件保存
触觉传感器（如 GelSight、DIGIT等）通常会把接触信息转化为视觉图像
• 当物体接触传感器表面时，柔性硅胶或弹性膜会发生形变；
• 传感器内部的摄像头与照明系统捕捉这些形变；
• 结果输出就是一张 RGB 图像，每个像素的颜色和形变深度有关。
文件格式：通常用RGB图片 .png (H, W, 3)保存

