+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "人体姿态估计"
skill_id = "human-pose"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:02"
version = 2
description = "人体姿态估计：从图像定位人体关键点并连成骨架，含自顶向下/自底向上两条路线、热力图回归与 3D 姿态提升。"
math = true
+++

# 人体姿态估计

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`human-pose`

## 技能概述

人体姿态估计（Human Pose Estimation）定位人体的关键关节点（头、肩、肘、腕、髋、膝、踝等）并连成骨架，是动作识别、人机交互、姿态驱动的基础。输出通常是每个关键点的坐标与置信度，2D 在图像平面、3D 在相机/世界坐标系。

```mermaid
flowchart TD
  A[输入图像] --> B{路线}
  B -->|自顶向下| C[先检测人框 → 单人关键点回归]
  B -->|自底向上| D[全图检测所有关键点 → 按亲和力分组到人]
  C --> E[热力图 Heatmap 回归每个关键点]
  D --> E
  E --> F[ argmax 得关键点坐标 → 连边成骨架]
```

## 关键公式

- **热力图监督**：对第 $k$ 个关键点，以真值位置为中心贴二维高斯 $H_k(x,y)=\exp\left(-\frac{(x-x_k)^2+(y-y_k)^2}{2\sigma^2}\right)$，网络逐通道回归，取 argmax 得坐标。
- **评估 PCK/OKS**：$PCK@\alpha$ 统计归一化误差小于阈值 $\alpha$ 的关键点比例；OKS 按人体尺度与关键点权重归一化误差。

## 两条路线对比

| 路线 | 代表 | 优点 | 局限 |
|---|---|---|---|
| 自顶向下 | HRNet + SimpleBaseline | 精度高、单人问题简单 | 依赖检测框，人多时开销线性增长 |
| 自底向上 | OpenPose | 一次前向、速度稳定 | 关键点分组易错，拥挤场景难 |

## 关联技能点

→ `cv-det`、`video-underst`、`pose-6d`


<!-- course-full-migration:hcv:lesson14:start -->

## 动手学计算机视觉 · 第14章 人体姿态估计

我们首先编写DeepPose的代码。

```python
import torch
import torch.nn as nn
import torchvision.models as models

class DeepPose(nn.Module):
    def __init__(self, num_keypoints=17, pretrained=True, num_stages=3):
        super(DeepPose, self).__init__()
        self.num_keypoints = num_keypoints
        self.num_stages = num_stages

        # 加载预训练的ResNet模型用于特征提取
        self.backbone = models.resnet50(pretrained=pretrained)
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

        # 为每个级联阶段定义回归层
        self.regression_layers = nn.ModuleList([
            self._make_regression_layer() for _ in range(num_stages)
        ])

        # 每个级联阶段的最终全连接层，用于关节点预测
        self.fc_layers = nn.ModuleList([
            nn.Linear(2048, num_keypoints * 2) for _ in range(num_stages)
        ])

    def _make_regression_layer(self):
        # 定义回归层，由几个卷积层组成
        return nn.Sequential(
            nn.Conv2d(2048, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 2048, kernel_size=1)
        )

    def forward(self, x):
        # 使用骨干网络提取特征
        features = self.backbone(x)

        # 初始化关节点预测为零
        keypoint_preds = torch.zeros(x.size(0), self.num_keypoints * 2).to(x.device)

        for i in range(self.num_stages):
            # 将关节点预测结果与特征图拼接
            keypoint_map = keypoint_preds.view(x.size(0), self.num_keypoints, 2, 1, 1)
            keypoint_map = keypoint_map.expand(-1, -1, -1, features.size(2), features.size(3))
            features_with_keypoints = torch.cat([features, keypoint_map.view(x.size(0), -1, features.size(2), features.size(3))], dim=1)

            # 通过回归层进行细化
            regression_output = self.regression_layers[i](features_with_keypoints)

            # 将回归输出展平并通过全连接层
            regression_output = regression_output.view(x.size(0), -1)
            keypoint_preds += self.fc_layers[i](regression_output)

        # 返回关节点的最终位置
        return keypoint_preds.view(x.size(0), self.num_keypoints, 2)
```

接着，我们在COCO上对其进行训练。我们先导入必要的仓库以及库函数。

```python
!git clone thttps://github.com/Naman-ntc/Pytorch-Human-Pose-Estimation.git
pip install -r requirements.txt
```

设置好模型设置和COCO数据集的路径，开始对模型进行训练。

```python
!python main.py -DataConfig conf/datasets/coco.defconf -ModelConfig conf/models/DeepPose.defconf
```

<div style="display: inline-block; margin-top: 10px;">
        <img style="border-radius: 0.3125em;" 
        src="https://pic3.zhimg.com/80/v2-4c76b584c3e5682a2153425c132f6b2e_1440w.webp" width=1000>
        <div style="color:orange; 
        display: block;
        color: #999;
        padding: 2px;"></div>
    </div>

由于训练输出较长，这里我们只展示开始训练的阶段。最后，我们在测试集上对模型进行测试，可发现最终的PCK可以达到57.5。

<div style="display: inline-block; margin-top: 10px;">
        <img style="border-radius: 0.3125em;" 
        src="https://pic3.zhimg.com/80/v2-4b53bd3a8785cba4762d37f18fee0f32_1440w.jpg" width=1000>
        <div style="color:orange; 
        display: block;
        color: #999;
        padding: 2px;"></div>
    </div>

<!-- 目前的困难：
1. 姿态估计的精确度问题：由于人体姿态估计系统使用的是多种视觉信息，如果它们不能够准确地追踪到人体的每个部位，那么估计出来的结果也会不准确。
1. 尺度不变性问题：尽管现有的人体姿态估计算法可以处理不同尺度的图像，但它们仍然存在尺度不变性问题，即当姿态发生变化时，估计的结果可能会受到影响。
1. 光照变化问题：由于光照变化会对视觉信息产生影响，因此人体姿态估计系统可能无法准确地识别不同光照环境下的人体部位。
1. 复杂背景问题：复杂的背景可能会干扰人体姿态估计系统的性能，使得它无法准确地识别人体部位。 -->

<!-- course-full-migration:hcv:lesson14:end -->
