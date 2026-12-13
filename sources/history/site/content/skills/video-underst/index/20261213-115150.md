+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频理解"
skill_id = "video-underst"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "视频理解：时序建模（3D卷积/双流/ViViT）、动作识别、时序动作定位与视频问答，含对比表、代码与面试追问链。"
math = false
+++

# 视频理解

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`video-underst`

## 技能概述

视频理解让模型"看懂"视频里发生了什么——分类（这是什么动作）、时序动作定位（动作在哪个时间段）、视频问答、行为分析。相比图像，视频多了**时间维度的运动信息**，核心是时序建模：怎么高效捕捉帧间运动与长程依赖。主流从 3D 卷积、双流网络演进到 **Video Transformer（ViViT/TimeSformer）** 与多模态大模型。

主线：**任务分类 → 时序建模方法（3D卷积/双流/Transformer）→ 采样策略 → 应用（动作识别/定位/问答）**。

```mermaid
flowchart TD
    A[视频帧序列] --> B{时序建模}
    B --> C[3D 卷积<br/>I3D/3D ResNet<br/>时空卷积核]
    B --> D[双流网络<br/>RGB外观 + 光流运动]
    B --> E[Video Transformer<br/>ViViT/TimeSformer<br/>时空注意力]
    B --> F[时序差分/TDN<br/>高效运动表征]
    C & D & E & F --> G[任务头]
    G --> G1[动作识别 分类]
    G --> G2[时序动作定位 TAL]
    G --> G3[视频问答/描述]
```

## 任务类型

- **动作识别**：整段视频分类（如"打篮球"），UCF101/Kinetics 是标准数据集；
- **时序动作定位（Temporal Action Localization）**：在长视频里找出动作起止时刻（时刻检测），THUMOS/ActivityNet；
- **视频字幕/问答**：生成描述或回答关于视频的问题（见 `omni`/`t2v` 的图像侧对应）；
- **异常行为检测**：见 `anomaly-det`。

## 时序建模方法

**3D 卷积（I3D/3D ResNet）**：把 2D 卷积核扩成 3D（时间×高×宽），直接学时空特征。能捕捉局部运动，但参数量/计算量大。I3D 用 2D 预训练权重膨胀初始化。

**双流网络**：两个分支——RGB 流学外观、光流（optical flow）流学运动，最后融合。显式建模运动，效果好但光流计算贵。

**Video Transformer（ViViT/TimeSformer）**：把视频切成时空 patch 序列，用 Transformer 的时空注意力建模长程依赖。有**时空分离注意力**（先空间后时间，省算力）与联合注意力。表达强、可扩展。

**时序差分/TDN/TSM**：用相邻帧差分捕获运动、时序移位模块（TSM）用 2D CNN 近似时序建模，高效省算力。

| 方法 | 运动建模 | 计算 | 特点 |
| --- | --- | --- | --- |
| 3D 卷积 | 时空卷积 | 高 | 局部运动、经典 |
| 双流 | 光流显式 | 高（光流贵） | 运动明确 |
| Video Transformer | 时空注意力 | 高 | 长程依赖、强 |
| TSM/TDN | 差分/移位 | 低 | 高效 |

## 采样策略

视频帧数不定且很冗长，需采样：均匀采样固定帧数、稠密采样、多尺度采样（不同片段）。长视频用**分段采样 + 聚合**（TSN 思路），平衡覆盖与计算。帧采样决定了能看到的运动信息，是关键超参。

## 代码：时序平均特征骨架

```python
import torch, torch.nn as nn
# 概念示意：逐帧提特征 + 时序注意力聚合
class VideoCls(nn.Module):
    def __init__(self, backbone, d=512, ncls=10):
        super().__init__()
        self.backbone = backbone        # 2D CNN/ViT 逐帧提特征
        self.temporal = nn.MultiheadAttention(d, num_heads=8, batch_first=True)
        self.head = nn.Linear(d, ncls)
    def forward(self, video):           # [B,T,3,H,W]
        B,T = video.shape[:2]
        f = self.backbone(video.view(B*T,3,224,224)).view(B,T,-1)  # [B,T,d]
        h,_ = self.temporal(f,f,f)      # 时序注意力
        return self.head(h.mean(1))     # 时序池化 → 分类
```

## 面试追问链

- **Q：视频理解比图像难在哪？** → 多了时间维的 motion 信息，需建模帧间运动与长程时序依赖，计算量大。
- **Q：3D 卷积和 2D 卷积区别？** → 3D 卷积核含时间维，能直接学时空特征；2D 需配合时序聚合。
- **Q：双流网络的两流是什么？** → RGB 空间流学外观、光流时间流学运动，融合分类。
- **Q：ViViT/TimeSformer 怎么建模时序？** → 时空 patch + 注意力；TimeSformer 用时空分离注意力降低计算。
- **Q：为什么要采样帧？** → 视频帧数不定且冗余，采样固定帧数平衡信息覆盖与算力。
- **Q：时序动作定位和目标检测区别？** → 定位是在时间轴上找动作起止（1D 区间），检测是在空间找目标框（2D）。
- **Q：光流为什么贵？** → 需逐像素估计运动场，计算密集，常用 FlowNet/RAFT 加速。
- **Q：视频理解和视频生成的联系？** → 理解是从视频提取语义（判别），生成是从文本/条件造视频（生成，见 `t2v`），表征可互相借鉴。

## 推荐学习资源

- [Video Transformer 综述](https://arxiv.org/abs/2102.05095)
- [I3D 论文](https://arxiv.org/abs/1705.06950)
- [TimeSformer 论文](https://arxiv.org/abs/2102.05095)

## 关联技能点

→ `cv-det`（视觉基础）、`tf-attention`（注意力机制）、`t2v`（视频生成）、`omni`（多模态大模型）、`anomaly-det`（异常行为）、`mm-fusion`（多模态融合）
