+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "路径规划"
skill_id = "path-planning"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "图搜索（Dijkstra/A*/D*）、采样规划（RRT/RRT*/PRM）、反应式避障（DWA/势场）"
math = false
source = "sources/content/skills/path-planning.md"
+++

# 路径规划

> **等级**：基础 ｜ **子领域**：规划与控制 ｜ **技能 ID**：`path-planning`

## 技能概述

图搜索（Dijkstra/A*/D*）、采样规划（RRT/RRT*/PRM）、反应式避障（DWA/势场）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 35.作业 实践：基于A_和DWA的路径规划与避障 (1).pdf | PDF |
| AI Basics/动手学深度学习 | hardware.md | MD |
| AI Basics/动手学深度学习 | hardware_origin.md | MD |
| AutoDrive/03-规划控制与预测 | 第八章优秀作业分享-dazhou.pdf | PDF |
| AutoDrive/03-规划控制与预测 | 第八章作业思路提示-朱助教.pdf | PDF |
| AutoDrive/01-感知与融合 | CUDA与TensorRT部署实战课程V1.1.pdf | PDF |
| AutoDrive/01-感知与融合 | CUDA与TensorRT部署实战课程.pdf | PDF |
| Learning/03-规划控制与预测 | 第八章优秀作业分享-dazhou.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 4实践：基于A*和DWA的路径规划与避障
- 在Gazebo仿真环境中完成室内场景下的2D导航图制作、全局路径规划和局部避障，掌握A*和DWA的
- 实现流程以及参数调优，理解路径规划的底层实现。
- 下载基于Gazebo的G1机器⼈室内仿真环境：
- 注意：代码是2个⼯作空间，不要放⼀起，会冲突，分别编译即可
- 在⾃⼰构建的地图中实现基于A*和DWA的规划算法
- • 处理⾃⼰的3D点云，补全pcd2pgm，⽣成2D导航图
- • 补全和完善A*算法，实现全局路径规划
- • 补全和完善DWA算法，优化参数，实现局部避障
- • 优化DWA和posization_control的逻辑，合并为localplanner
- 代码运⾏（完成作业后，才能运⾏成功）
- 下载Gazebo仿真环境robocup_g1后，按照robocup_g1中的readme进⾏编译和运⾏
- • 提交代码补充说明和实际运⾏效果说明⽂档
- • 建议提交markdowm格式⽂件压缩包，⽂件⼤⼩不超过100M

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。
