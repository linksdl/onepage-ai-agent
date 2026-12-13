+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "空间推理"
skill_id = "spatial-reason"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "VLM 空间推理：坐标关系、距离判断、VSI-Bench、SpaceR 可验证奖励与分层空间认知。"
math = false
+++

# 空间推理

> **等级**：高阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`spatial-reason`

## 技能概述

空间推理要求模型理解"物体在哪里、相对彼此怎样、如何随视角变化、能否交互"。VLM 在这类任务上常出现语言流畅但空间错误的现象：说不清左右前后、误判距离、缺乏跨视角记忆。提升路径包括显式坐标监督、空间问答数据、可验证奖励 RL 和从几何到抽象的分层认知训练，最终服务机器人导航、操作和具身决策。

主线：**几何定位 → 物体关系 → 跨视角记忆 → 可验证推理 → 具身决策**。

```mermaid
flowchart TD
    A[图像/视频/深度] --> B[几何层: 坐标/距离/方向]
    B --> C[物体层: 位置/尺寸/可变性]
    C --> D[关系层: 前后左右/包含/支撑]
    D --> E[记忆层: 跨视角空间一致性]
    E --> F[抽象层: 路径/可达/操作后果]
    F --> G[可验证奖励 RL]
    G --> B
```

## 核心能力

### 1. 坐标与关系

常见任务：
- 判断 A 是否在 B 左侧/前方/上方。
- 估计两物体距离与相对尺寸。
- 根据相机位姿推断同一物体的空间一致性。
- 从多视角图像构建简化空间图。

难点是语言中的空间词依赖坐标系：观察者坐标系、物体自身坐标系和机器人基座坐标系必须区分。

### 2. 评测

VSI-Bench 类基准关注视觉空间智能与空间记忆：要求模型基于视频或多视图回答距离、方向和相对位置问题。评测要避免纯语言捷径，控制物体名称、画面统计偏差和文本线索。

### 3. SpaceR 类训练

用可验证奖励强化空间推理：
- 问题有明确答案：坐标、距离、方向、路线。
- verifier 做符号/数值校验。
- 奖励可来自答案正确性或空间图一致性。
- 结合 RLVR/GRPO 提升多步推理稳定性。

### 4. 分层空间认知

从低到高：
1. 几何：像素、深度、相机射线、坐标变换。
2. 物体：检测、分割、3D box、姿态。
3. 关系：相对位置、支撑、遮挡、包含。
4. 抽象：可达性、路径、操作顺序、物理后果。

高层推理必须能被低层证据支撑，否则模型会生成"看似合理"的空间幻觉。

## 代码骨架：空间关系验证

```python
def spatial_relation(objects, camera_pose, relation):
    # 将物体中心投影到统一的基座坐标系
    centers = {k: to_base(v.center_3d, camera_pose) for k, v in objects.items()}

    if relation.startswith("left_of"):
        a, b = parse_pair(relation)
        return centers[a][1] < centers[b][1]
    if relation.startswith("in_front_of"):
        a, b = parse_pair(relation)
        return centers[a][0] > centers[b][0]
    raise ValueError(relation)
```

工程要点：
- 训练样本要显式标注坐标系。
- 距离估计要区分欧氏距离、沿轴距离和屏幕距离。
- 多视角一致性检查能戳穿单帧幻觉。
- 与机器人接口相连时，语言答案必须落到可执行坐标。

## 对比表

| 层级 | 代表任务 | 验证方式 |
|---|---|---|
| 几何 | 深度/坐标估计 | 数值误差 |
| 物体 | 3D 检测/位姿 | IoU/姿态误差 |
| 关系 | 左右/前后/支撑 | 符号答案 |
| 记忆 | 跨视角定位 | 一致性/轨迹 |
| 决策 | 可达/操作顺序 | 仿真成功率 |

## 面试追问链

- **Q：VLM 为什么空间推理弱？** → 语言预训练缺乏几何监督，图像 token 也未显式编码深度和坐标系。
- **Q：为什么坐标系定义重要？** → "左边"在观察者、物体和机器人基座坐标系下可能不同。
- **Q：VSI-Bench 测什么？** → 视觉空间智能与空间记忆，强调多视图/视频中的距离和关系判断。
- **Q：SpaceR 类方法为什么有效？** → 空间问题可验证，用 RLVR 能直接优化正确率而非语言相似度。
- **Q：如何避免语言捷径？** → 控制文本线索、使用视觉反事实、要求输出坐标或可执行动作。
- **Q：空间推理和机器人操作的关系？** → 操作需要把"在哪、什么关系"转成真实坐标与运动约束。

## 推荐学习资源

- [VSI-Bench: Evaluating Visual Spatial Intelligence in Vision Language Models](https://arxiv.org/abs/2407.18213)
- [SpatialRGPT: Grounded Spatial Reasoning in Vision Language Models](https://arxiv.org/abs/2406.01584)
- [DeepSeekMath: GRPO 与可验证奖励背景 (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Multiple View Geometry in Computer Vision](https://www.robots.ox.ac.uk/~vgg/hzbook/)

## 关联技能点

→ `vlm`、`3d-llm`、`pointcloud`、`depth-est`、`bev`、`world-model`

