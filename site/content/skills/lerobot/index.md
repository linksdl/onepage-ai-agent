+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LeRobot"
skill_id = "lerobot"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "HF 机器人开源库、数据格式事实标准、ACT/DP 训练管线"
math = false
source = "sources/content/skills/lerobot.md"
+++

# LeRobot

> **等级**：高阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`lerobot`

## 技能概述

HF 机器人开源库、观测-动作交错数据格式事实标准、ACT/DP 训练管线（Cosmos Framework 适配）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive/03-规划控制与预测 | ModelPredictiveControl_TheoryandPracticeaSurveyGarca1989.pdf | PDF |
| Learning/03-规划控制与预测 | ModelPredictiveControl_TheoryandPracticeaSurveyGarca1989.pdf | PDF |
| LLMs/llm-cookbook | 4. 协同推理和行动 ReAct.ipynb | IPYNB |
| LLMs/llm-cookbook | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| LLMs/LLMs | 10-Fast and Memory-Efficient Exact Attention.pdf | PDF |
| LLMs/LLMs | 12-Harnessing the Power of LLMs in Practice A Survey on ChatGPT and Beyond.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 39 4.5_DPO代码实战.pdf | PDF |
| AI Basics/动手学计算机视觉 | 15-action-recognition.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Printed in Great Britain.
- Quadratic Control is examined.
- Based Control which was held in Atlanta, Georgia, U.
- Headington Hill Hall, Oxford OX3 0BW, U.
- Technology, Pasadena, CA 91125, U.
- Prett and Garcia, 1988).
- In 1978 Richalet et al.
- The MPC concept has a long history.
- It became known as "Open Loop Optimal Feedback".
- Setpoint) offer MPC software.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程PPT/3.2.奖励信号设计与优化（代码实战）.pdf`（sha `0fbe89187aa1`）· 第26页

r
具身智能之心
SARM代码解读（重点）
1.从LeRobot数据集读取视频episode；
2. 用Qwen3-VL 对每个episode 进行时间段标注（subtask 起止时间）；
3.把标注写回数据集parquet；
4. 计算子任务时长先验（temporal proportions），先算平均再归一化；
5. 可视化并可选push 到Hub
src/lerobot/data_processing/sarm_annotations/subtask_annotation.py
/meta/episodes/chunk-000/file-000.parquet：
新增文件：
Json样例：

### 来源：`PhyAIs/20260310-VLA+RL算法与实战课程-ok/课程配套资料/3.2课程配套资料/sarm_subtask_annotation_code_explained_zh.md`（sha `c09928eec9b7`）· 1. 这个脚本整体在做什么

脚本目标是：

1. 从 LeRobot 数据集读取视频 episode；
2. 用本地 GPU 上的 Qwen3-VL 对每个 episode 进行时间段标注（subtask 起止时间）；
3. 把标注写回数据集 parquet；
4. 计算子任务时长先验（temporal proportions）；
5. 可视化并可选 push 到 Hub。

对应说明见文件头注释：`src/lerobot/data_processing/sarm_annotations/subtask_annotation.py:16`。

---

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/一、遥操作概述与基础/机器人遥操作技术与实践_第一章.pdf`（sha `5b08c87ad2e1`）· 第6页

3.1 关节同构遥操作原理
SO-100 硬件系统与主从映射机制
3.2 LeRobot 框架介绍
架构设计、数据集标准与安装
3.3 驱动层代码详解
Feetech 电机总线、寄存器与校准
3.4 遥操作数采实战
数据流、控制脚本与质量控制
>
>
>
>
第三章：教学大纲

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/一、遥操作概述与基础/机器人遥操作技术与实践_第一章.pdf`（sha `5b08c87ad2e1`）· 第8页

4.1 TCP映射遥操作原理
绝对位姿 vs 增量(差分)位姿控制
4.2 自研手持夹爪 "Ringo"
复合视角硬件设计、传感器选型与组装
4.3 基于 "Ringo" 的遥操作实现
LeRobot框架改造、坐标系对齐与运动学平滑
>
>
>
第四章：教学大纲

### 来源：`PhyAIs/20260130-具身数采与遥操算法全栈课程（课程+答疑）/三、关节同构遥操作/机器人遥操作技术与实践_第三章.pdf`（sha `14250eb30ed1`）· 第13页

分块存储 (Chunking)： 优化大规模数据读写。
Parquet： 列式存储，高效查询与压缩。
视频分离： 图像以 MP4 格式存储，显著减小体积。
>
>
>
3.2.2 LeRobot 数据集结构
目录/文件 描述 位置
dataset_repo/ 数据集仓库的根目录。 根目录
info.json 包含数据集的定义和元信息。 根目录
tasks.jsonl 包含用于描述每个 episode 的语 言任务描述。 根目录
data/ 存储所有实际数据的目录。 根目录
data/stats.json 记录用于数据归一化的统计量。 data/ 下
data/chunk-000/ 一个数据分块目录。 data/ 下
data/chunk-
000/episode_000000.parquet
包含一个 episode 的轨迹数据
（通常是传感器读数、动作等）。 chunk-000/ 下
data/meta/ 存储额外的元数据文件。 data/ 下
data/videos/chunk-000/ 存储与 chunk-000 对应的视频 数据分块。 data/videos/ 下
data/videos/chunk-
000/observation.images.laptop/
存储特定观察源（例如笔记本相
机的图像）的视频。 视频分块下
data/videos/chunk-
000/.../episode_000000.mp4
对应 episode_000000.parquet
的视频文件。 相机目录

