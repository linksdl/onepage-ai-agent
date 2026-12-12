+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可观测性"
skill_id = "observability"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "OpenTelemetry、指标/日志/追踪体系、指令级关联（task_id/command_id/世界版本）、关键时间点记录、五类故障来源区分"
math = false
source = "sources/content/skills/observability.md"
+++

# 可观测性

> **等级**：高阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`observability`

## 技能概述

OpenTelemetry、指标/日志/追踪体系、指令级关联（task_id/command_id/世界版本）、关键时间点记录、五类故障来源区分

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 3.评估RAG应用的指标 RAG Traid of Metrics.ipynb | IPYNB |
| AI Basics/动手学强化学习 | AVID Learning Multi-Stage Tasks viaPixel-Level Translation of Human Videos.pdf | PDF |
| Learning/LLMs | 3.评估RAG应用的指标 RAG Traid of Metrics.ipynb | IPYNB |
| Learning/LLMs-Interview | 3.评估RAG应用的指标 RAG Traid of Metrics.ipynb | IPYNB |
| LLMs/llm-cookbook | 2. 提示原则 Guidelines.md | MD |
| LLMs/LLMs | 05-Transformer with Dual Residual.pdf | PDF |
| LLMs/LLMs | 07-Pre-training of Deep Bidirectional Transformers for.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 53 5.5_OmniDrive.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Email: smithlaura@berkeley.
- Algorithmic details are provided in Algorithm 1.
- Learning multi-stage tasks.
- Learning from human demonstrations.
- Lcyc(G,F ) = E[‖x−F (G(x))‖1 + ‖y−G(F (y))‖1] .

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/40-人形机器人运动控制/第2章 感知与执行系统（RL观测空间与动作空间设计）/16-1实践3：人形机器人动作空间 HoST Sim2Sim 部署.pdf`（sha `a4771dafd471`）· 第4页

q_t  joint_positions_for_obs  23 关节位置（已缩放）
q_dot_t  joint_velocities_for_obs  23 关节速度（已缩放）
a_{t-1}  previous_policy_action  23 上⼀时刻策略输出
s_a  action_scale （来⾃g1.yaml） 1 动作缩放系数
站起任务具有部分可观测性（POMDP）——单帧观测不⾜以推断完整状态（例如⽆法直接感知地⾯
接触情况）。因此策略的输⼊不是 o_t ，⽽是最近6步观测的拼接：
式(2)
代码块
O_t = [ o_t,  o_{t-1},  o_{t-2},  o_{t-3},  o_{t-4},  o_{t-5} ]    （维度：456
= 76 × 6）
其中 o_t 按式(1)构建， s_a 作为标量嵌⼊每帧 o_t 的末位。策略⽹络接收 O_t ，输出当前动
作 a_t 。
代码对应：
式(1)→TODO2build_single_observation()；
式(2)→TODO3update_observation_history()。
3.4 控制架构：策略输出与PD控制
在HoST中，策略输出的是关节空间动作 a ，⽽⾮直接输出⼒矩。动作⾸先被映射为关节位置⽬标
q* ，再由底层PD控制器计算执⾏⼒矩：
式(3)
代码块
τ = Kp * (q* - q) + Kd * (q_dot* - q_dot)
其中：
•
q ：当前关节⻆
•
q_dot ：当前关节⻆速度
•
q_dot* = 0 ：⽬标关节速度恒为零
•
Kp 、 Kd ：PD增益，已在 configs/g1.yaml 中配置，⽆需修改
1
1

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

