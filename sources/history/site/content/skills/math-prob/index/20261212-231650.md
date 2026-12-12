+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "概率与统计"
skill_id = "math-prob"
level = "入门"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "贝叶斯定理、分布族、期望方差、MLE/MAP、假设检验、指数族、CLT"
math = false
source = "sources/content/skills/math-prob.md"
+++

# 概率与统计

> **等级**：入门 ｜ **子领域**：数学基础 ｜ **技能 ID**：`math-prob`

## 技能概述

贝叶斯定理、分布族、期望方差、MLE/MAP、假设检验、指数族、CLT

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 20-Harmlessness from AI Feedback.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2016 - Identity Mappings in Deep Residual Networks.pdf | PDF |
| Learning/LLMs | 20-Harmlessness from AI Feedback.pdf | PDF |
| Learning/LLMs-Interview | 20-Harmlessness from AI Feedback.pdf | PDF |
| PnC_Codes/PythonRobotics-master | mapping_main.rst | RST |
| PnC_Codes/PythonRobotics-master | visibility_road_map_planner_main.rst | RST |

## 学习路径

结合上表本地课程与论文实战，按「入门」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/09-机器人学中的状态估计/6、第六章/第6讲矩阵李群-gyr-2020.4.25.pdf`（sha `0e2a35e17c8d`）· 第3页

State Estimation for Robotics: a Matrix Lie Group Approach
2020/5/23 3
内容回顾
• 上节课介绍了
• 三维空间中旋转与姿态的表达方法
• 对应的运动学
• 本节课的内容
• 三维空间对应的李群李代数
• 运动学、动力学
• 李群李代数上的概率与统计
机器人学中的状态估计
注意点：
• 与十四讲循序渐进的介绍方式不同，在本书中你会看到很
多“空降”的概念，初学者可能摸不着头脑
• 例如李代数会直接给出定义而不介绍其背景，伴随也会直
接给出定义而没有物理背景
• 我会在课程中稍加补充，但还是请读者习惯这种说话方式
• 本节课重点内容放在1,3部分，第2部分实用性较弱，我会
酌情略去一些内容
• 对于复杂的公式，理解其结论和意义即可

