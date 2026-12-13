+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频理解"
skill_id = "video-underst"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:02"
version = 3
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

<!-- course-full-migration:hcv:lesson15:start -->

## 动手学计算机视觉 · 第15章 动作识别

我们将开始动手实现一个C3D模型并在UCF101数据集上进行训练和测试。

```python
import torch.nn as nn

class C3D(nn.Module):
    """
    C3D，Convolution 3D，即三维卷积
    """

    def __init__(self):
        super(C3D, self).__init__()
        # 注意到核函数为三维，符合三维卷积的要求
        self.conv1 = nn.Conv3d(3, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))

        self.conv2 = nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.pool2 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv3a = nn.Conv3d(128, 256, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.conv3b = nn.Conv3d(256, 256, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.pool3 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv4a = nn.Conv3d(256, 512, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.conv4b = nn.Conv3d(512, 512, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.pool4 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2))

        self.conv5a = nn.Conv3d(512, 512, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.conv5b = nn.Conv3d(512, 512, kernel_size=(3, 3, 3), padding=(1, 1, 1))
        self.pool5 = nn.MaxPool3d(kernel_size=(2, 2, 2), stride=(2, 2, 2), padding=(0, 1, 1))

        self.fc6 = nn.Linear(8192, 4096)
        self.fc7 = nn.Linear(4096, 4096)
        self.fc8 = nn.Linear(4096, 487)

        self.dropout = nn.Dropout(p=0.5)

        self.relu = nn.ReLU()
        self.softmax = nn.Softmax()

    def forward(self, x):

        h = self.relu(self.conv1(x))
        h = self.pool1(h)

        h = self.relu(self.conv2(h))
        h = self.pool2(h)

        h = self.relu(self.conv3a(h))
        h = self.relu(self.conv3b(h))
        h = self.pool3(h)

        h = self.relu(self.conv4a(h))
        h = self.relu(self.conv4b(h))
        h = self.pool4(h)

        h = self.relu(self.conv5a(h))
        h = self.relu(self.conv5b(h))
        h = self.pool5(h)

        h = h.view(-1, 8192)
        h = self.relu(self.fc6(h))
        h = self.dropout(h)
        h = self.relu(self.fc7(h))
        h = self.dropout(h)

        logits = self.fc8(h)
        probs = self.softmax(logits)

        return probs
```

我们将基于C3D在UCF101数据集中实现视频动作识别。这里我们将直接调用已经完成的代码，你可以在GitHub链接中查看详细的项目。

```python
!git clone https://github.com/Niki173/C3D
```

在配置好UCF101数据集和模型预训练的权重之后，我们便可以进行C3D的训练。

```python
!python train.py
```

这里我们只展示部分训练流程。

<center>
    <img style="border-radius: 0.3125em;" 
    src="https://pic4.zhimg.com/80/v2-bd336d8be7e7f738db8e2ab5ae73005f_1440w.jpg" width=1000>
    <br>
    <div style="color:orange; 
    display: inline-block;
    color: #999;
    padding: 2px;"></div>
</center>

最后，我们在测试集上进行测试，准确率可达 96\%。

<center>
    <img style="border-radius: 0.3125em;" 
    src="https://pic3.zhimg.com/80/v2-6ef00350bc6f67a587ff4aca92e6f16e_1440w.jpg" width=1000>
    <br>
    <div style="color:orange; 
    display: inline-block;
    color: #999;
    padding: 2px;"></div>
</center>

<center>
    <img style="border-radius: 0.3125em;" 
    src="https://pic4.zhimg.com/80/v2-70f46ed956b35461b3539053311877c7_1440w.jpg" width=600>
    <br>
    <div style="color:orange; 
    display: inline-block;
    color: #999;
    padding: 2px;"></div>
</center>

<!-- 目前的困难：
1. 姿态估计的精确度问题：由于人体姿态估计系统使用的是多种视觉信息，如果它们不能够准确地追踪到人体的每个部位，那么估计出来的结果也会不准确。
1. 尺度不变性问题：尽管现有的人体姿态估计算法可以处理不同尺度的图像，但它们仍然存在尺度不变性问题，即当姿态发生变化时，估计的结果可能会受到影响。
1. 光照变化问题：由于光照变化会对视觉信息产生影响，因此人体姿态估计系统可能无法准确地识别不同光照环境下的人体部位。
1. 复杂背景问题：复杂的背景可能会干扰人体姿态估计系统的性能，使得它无法准确地识别人体部位。 -->

<!-- course-full-migration:hcv:lesson15:end -->

## 推荐学习资源

- [Video Transformer 综述](https://arxiv.org/abs/2102.05095)
- [I3D 论文](https://arxiv.org/abs/1705.06950)
- [TimeSformer 论文](https://arxiv.org/abs/2102.05095)

## 关联技能点

→ `cv-det`、`tf-attention`、`t2v`、`omni`、`anomaly-det`、`mm-fusion`

