+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "多目标跟踪"
skill_id = "mot"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "多目标跟踪：检测驱动跟踪范式、数据关联（匈牙利/JPDA）、卡尔曼滤波轨迹预测、ReID 关联、ByteTrack 与 DeepSORT，含流程、对比表、代码与面试追问链。"
math = true
+++

# 多目标跟踪

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`mot`

## 技能概述

多目标跟踪（MOT）要在视频序列中保持每个目标的身份连续：把每帧的检测框与已有轨迹正确关联，处理遮挡、交叉、进出画面。主流是**检测后跟踪（Tracking-by-Detection）**：先用检测器找出每帧目标，再用数据关联把检测分配给轨迹。核心三件事：运动预测（轨迹下一步在哪）、外观特征（ReID）、关联策略（谁配谁）。

```mermaid
flowchart TD
    A[当前帧检测框] --> B[运动预测<br/>卡尔曼滤波预测轨迹位置]
    B --> C[相似度矩阵<br/>运动距离 + ReID 外观]
    C --> D[数据关联<br/>匈牙利/JPDA]
    D --> E[匹配成功 → 更新轨迹]
    D --> F[未匹配检测 → 新建轨迹]
    D --> G[未匹配轨迹 → 暂存/删除]
    E & F & G --> H[输出带 ID 的轨迹]
```

## 数据关联

- **匈牙利算法**：求代价矩阵的最小代价二分匹配，一对一分配（DeepSORT 用它）。
- **JPDA（联合概率数据关联）**：计算每个检测属于每条轨迹的概率，加权更新，适合密集场景。
- **代价矩阵**：结合运动相似度（预测框与检测框的 IoU/马氏距离）+ 外观相似度（ReID 特征余弦距离）。

## 卡尔曼滤波与 ReID

- **运动模型**：恒定速度模型，状态含位置/速度；卡尔曼滤波预测下一帧位置、用观测更新（详见 `ad-filter`）。
- **ReID**：用外观特征区分外观相似的目标，在遮挡后重新识别是关键；DeepSORT 用 CNN 提取 128 维特征做级联匹配。
- **ByteTrack**：关键洞察——低置信度检测也含正确目标（遮挡时），用两次关联（高置信度先匹配，低置信度再补匹配）显著提升效果，无需 ReID 也能很强。

## 方法对比

| 方法 | 关联依据 | 特点 |
|---|---|---|
| SORT | IoU + 卡尔曼 | 快，无外观，遮挡差 |
| DeepSORT | 运动 + ReID + 级联匹配 | 遮挡鲁棒，较重 |
| ByteTrack | 高低置信度两次关联 | 简单高效，SOTA 常用基线 |
| JPDA/概率 | 联合概率 | 密集场景理论完备 |

## 代码：匈牙利关联骨架

```python
from scipy.optimize import linear_sum_assignment
import numpy as np

def associate(dets, tracks, cost_matrix):
    """cost_matrix[i][j]: 第 i 条轨迹与第 j 个检测的代价"""
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches, unmatched_tracks, unmatched_dets = [], [], []
    for t, d in zip(row_ind, col_ind):
        if cost_matrix[t, d] < GATE_THRESHOLD:
            matches.append((t, d))
        else:
            unmatched_tracks.append(t); unmatched_dets.append(d)
    return matches, unmatched_tracks, unmatched_dets

# 代价 = 运动距离 + λ * 外观距离
cost = motion_dist + 0.5 * appearance_dist
```

## 面试追问链

- **Q：MOT 的主要难点？** → 遮挡导致检测丢失、目标交叉时的 ID 切换（IDSW）、密集场景关联歧义、进出画面管理。
- **Q：匈牙利算法在 MOT 里做什么？** → 把"轨迹-检测"的关联看成二分图最小代价匹配，一次性得到最优的一对一分配。
- **Q：为什么需要 ReID？** → 运动预测在遮挡/交叉时会失效，外观特征能在目标重现时正确恢复身份。
- **Q：ByteTrack 为什么有效？** → 低置信度检测常是遮挡目标，丢弃它们会造成轨迹断裂；分两次关联能有效捡回这些目标。
- **Q：卡尔曼滤波在跟踪里的作用？** → 用运动模型预测轨迹下一帧位置，提供运动相似度并平滑轨迹，减少抖动。

## 推荐学习资源

- [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://arxiv.org/abs/2110.06864)
- [Deep SORT: Simple Online and Realtime Tracking with a Deep Association Metric](https://arxiv.org/abs/1703.07402)
- [MOT 综述与 benchmark](https://www.motchallenge.net/)

## 关联技能点

→ `cv-track`（单目标跟踪）、`ad-filter`（卡尔曼滤波与状态估计）、`metrics`（MOTA/IDSW 指标）、`cv-det`（检测器）、`coord`（坐标变换）、`embedding`（ReID 特征学习）
