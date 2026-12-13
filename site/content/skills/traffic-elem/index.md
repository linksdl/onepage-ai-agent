+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "交通要素感知"
skill_id = "traffic-elem"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "交通要素感知：红绿灯识别与灯态判断、标志牌分类、标线与可行驶区域。"
math = false
+++

# 交通要素感知

> **等级**：进阶 ｜ **子领域**：感知 ｜ **技能 ID**：`traffic-elem`

## 技能概述

交通要素感知把道路上的规则性对象转成自动驾驶可直接使用的语义：红绿灯的灯色/箭头/倒计时、交通标志牌类别与含义、路面标线与可行驶区域。与普通目标检测不同，它对漏检极其敏感，需要在逆光、雨雾、遮挡、远距离小目标和复杂路口下保持高召回，并与地图和时序信息联合判断。

主线：**检测定位 → 分类识别 → 灯态/语义判断 → 地图与时序融合 → 决策接口**。

```mermaid
flowchart TD
    A[多相机图像] --> B[红绿灯/标志/标线检测]
    B --> C[分类与灯态识别]
    D[高精地图/先验] --> E[空间匹配]
    C --> E
    E --> F[时序平滑与多帧投票]
    F --> G[可行驶区域与规则约束]
    G --> H[规划与控制]
    C --> I[低置信/遮挡上报]
```

## 核心机制

### 1. 红绿灯

识别目标包括：
- 颜色状态：红/黄/绿。
- 箭头方向：左转、直行、右转、掉头。
- 倒计时与闪烁状态。
- 对应车道与停止线关系。

难点：
- 远距离小目标。
- 逆光、夜间、雨雾导致颜色漂移。
- 遮挡、施工灯、临时信号灯。
- 多灯组与多相位路口。

工程上常用多帧跟踪与地图位置绑定：先由地图预测应关注的灯组，再在图像中定位，最后按时序一致性判断灯态。

### 2. 标志牌与标线

标志牌识别要处理：
- 圆形/三角/矩形等形状与颜色。
- 限速、让行、禁止、指示等语义类别。
- 破损、倾斜、遮挡和反光。
- 同一区域多块标志的优先级。

标线与可行驶区域包括车道线、停止线、斑马线、导流区、路沿与施工锥桶。

### 3. 融合策略

- 视觉提供语义与灯色，地图提供位置先验与关联关系。
- 多相机覆盖不同视场，需做跨相机去重。
- 时序投票抑制单帧误检。
- 低置信时触发减速或请求接管，而不是硬判。

## 代码骨架：灯态融合

```python
def traffic_light_state(detections, map_lights, pose, history):
    matched = match_by_geometry(detections, map_lights, pose)
    votes = []
    for det in matched:
        if det.confidence > 0.6 and det.temporal_stable:
            votes.append(det.color)
    state = majority_vote(votes, window=5)

    if state is None or confidence(votes) < 0.7:
        return "unknown", "conservative_slowdown"
    return state, "ok"
```

工程要点：
- 交通要素感知追求高召回，漏检比误检更危险。
- 灯态结果应与地图相位和停止线位置联合判断。
- 对遮挡/逆光场景保留 unknown 状态，不要强行猜测。
- 所有识别结果要带置信度、时间戳和来源相机。

## 对比表

| 任务 | 主要挑战 | 融合信息 |
|---|---|---|
| 红绿灯 | 小目标、逆光、遮挡 | 地图位置、时序、多相机 |
| 标志牌 | 类别细、远距离小 | 地图先验、OCR |
| 车道线 | 磨损、遮挡、弯道 | BEV、定位、惯导 |
| 可行驶区域 | 施工/临时变化 | 语义分割、众包地图 |

## 面试追问链

- **Q：为什么灯态要结合地图？** → 视觉可能看到多个灯组，地图能确定当前应关注哪一组。
- **Q：如何降低逆光漏检？** → 多曝光成像、图像增强、多帧累积和红绿灯专用检测器。
- **Q：unknown 状态怎么处理？** → 保守减速或停车，而不是默认绿灯。
- **Q：标志牌识别为什么要高召回？** → 漏掉限速/禁令标志会导致严重违规。
- **Q：车道线与可行驶区域如何统一？** → 在 BEV 坐标系下融合视觉、地图和定位结果。
- **Q：如何评测交通要素感知？** → 按距离、天气、遮挡分层计算检测 mAP、灯态准确率和漏检率。

## 推荐学习资源

- [CARLA 仿真器文档](https://carla.readthedocs.io/)
- [Apollo 开源自动驾驶平台](https://apollo.auto/)
- [nuScenes 数据集](https://www.nuscenes.org/)
- [BDD100K 数据集](https://www.bdd100k.com/)

## 关联技能点

→ `ad-percep-lib`、`cv-track`、`hd-map`、`bev`、`lane-det`、`sensors`、`radar`、`traj-pred`、`ad-safety`、`data-quality`
