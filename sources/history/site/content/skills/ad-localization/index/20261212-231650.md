+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "高精度定位"
skill_id = "ad-localization"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "GNSS/RTK/PPP-RTK、组合导航、VIO、LiDAR 定位（ICP/NDT/Scan Context）"
math = false
source = "sources/content/skills/ad-localization.md"
+++

# 高精度定位

> **等级**：基础 ｜ **子领域**：定位 ｜ **技能 ID**：`ad-localization`

## 技能概述

GNSS/RTK/PPP-RTK、组合导航、VIO、LiDAR 定位（ICP/NDT/Scan Context）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 24 实践：宇树 G1 人形机器人激光雷达建图与定位.pdf | PDF |
| PhyAI-shenlan/38-人形机器人系统：理论与实践第五期 | 19. 人形机器人的建图与定位（第二期）_扫描版.pdf | PDF |
| LLMs/LLMs | How Contextual are Contextualized Word Representations.pdf | PDF |
| LLMs/LLMs | What Makes Good In-Context Examples for GPT-3.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 24 3.4_MiniCPM-V.pdf | PDF |
| AI Basics/动手学强化学习 | Modeling Purposeful Adaptive Behavior with.pdf | PDF |
| AI Basics/动手学强化学习 | Robust Imitation of Diverse Behaviors.pdf | PDF |
| AutoDrive/03-规划控制与预测 | The Scenario Approach for Stochastic Model Predictive Control with Bounds on Closed-Loop Constraint Violations.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 3实践：宇树G1⼈形机器⼈激光雷达建图与定
- 通过在Gazebo仿真环境中进⾏室内、室外场景下的建图和定位实践，包括仿真环境运⾏、算法执
- ⾏、数据录取等详细的实践过程，掌握本章节所学的建图和定位算法在不同场景中的实际效果与差
- 下载基于Gazebo的G1机器⼈室内、室外仿真环境：
- 下载基于FastLIO的建图算法和基于NDT、GICP的定位算法：
- 注意：代码是2个⼯作空间，不要放⼀起，会冲突，分别编译即可。
- 下载Gazebo仿真环境robocup_g1后，按照robocup_g1中的readme进⾏编译和运⾏。
- launch后出现以下场景，说明启动成功：
- ⿏标缩放、转换、平移视⻆可以看到机器⼈：
- 进⼀步缩放调整视⻆可以看到全局场景：
- launch所在终端，修改gazebo.
- 按照robocup_g1的readme控制机器⼈站⽴进⼊运控模式后，
- 下载适配仿真环境的建图和定位算法程序，执⾏catkin_ws的readme的编译和运⾏。
- 按robocup_g1的代码⾥readme控制机器⼈落地⾏⾛后，启动建图程序后可以看到如下的indoor或
- 接下来通过xbox控制漫游室内或室外场景，⼀边漫游⼀边建图。
- rosbagrecord/livox/lidar/livox/imu可以录制建图数据bag⽂件。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第8章 实机部署与案例分析/50-1第8章 实机部署与案例分析-课件.pdf`（sha `e55619af3ac8`）· 第9页

算法 ￿ ・定位 Localization
算法描述：视觉–LiDAR 描述子匹配＋多传感器融合
综合利用 LiDAR 几何特征、视觉描述子、IMU 状态传播
与历史地图进行位姿估计；长时间运行中通过重定位与回
环检测抑制累计漂移，实现稳定、连续的高精度定位。
五个阶段
地图加载：读入定位地图（点云），构建全局参考几何
场景识别：观测与地图匹配，坐标系粗对齐（初值）
递推预测：IMU 运动模型短时平滑
观测校正：scan-to-map 精配准，修正预测
状态发布：odom / tf 供导航调用
滤波视角
它解决的是——在已有地图条件下，当前位姿最可信的
解释：
p
(
xk | z1:k, M
)
特点
· 厘米级定位精度
· 支持鲁棒重定位（被搬动/飘移后恢复）
· 支持长期运行（回环抑制漂移）
赛场关键 稳定位姿流是全系统基准；且感知精度受
定位精度制约。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/第二章课件.pdf`（sha `0f9c1b06dff2`）· 第12页

地图要素检测
自动驾驶之心
www.zdjszx.com
➢自动驾驶地图是什么？
 自动驾驶对地图的精度和丰富度提出了更高要求，需要厘米级车道信息（如道路几何、车道边
界、交通信号、语义地标等），以支持高精度定位、增强感知系统、辅助预测模型和实现规划。
Maps for Autonomous Driving: Full-process Survey and Frontiers

