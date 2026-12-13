+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "实例分割"
skill_id = "instance-seg"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:25"
version = 1
description = "实例分割：同时检测物体并分割每个实例的像素掩码，Mask R-CNN 在 Faster R-CNN 上加 mask 分支与 RoI Align，单阶段有 YOLACT/SOLO，评价用 Mask AP。"
math = true
+++

# 实例分割

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`instance-seg`

## 技能概述

实例分割（Instance Segmentation）要求不仅分出每个像素属于什么类别，还要**区分同类的不同个体**，相当于“目标检测 + 逐实例的语义分割”。Mask R-CNN 是代表性两阶段方案：在 Faster R-CNN 的每个候选框上加一个并行预测掩码的分支，并用 RoI Align 取代量化取整以保留空间精度。对速度敏感时可用 YOLACT、SOLO 等单阶段方法。

```mermaid
flowchart TD
  A[输入图像] --> B[骨干 + FPN 多尺度特征]
  B --> C[RPN 生成候选框 RoI]
  C --> D[RoI Align 双线性插值<br/>无量化提取特征]
  D --> E[分类头] 
  D --> F[框回归头]
  D --> G[掩码头: 每类一个 K×K 二值掩码]
  E --> H[实例掩码 + 类别 + 框]
  F --> H
  G --> H
```

## 关键公式

- **Mask RRCNN 多任务损失**：$\mathcal{L}=\mathcal{L}_{cls}+\mathcal{L}_{box}+\mathcal{L}_{mask}$，其中 $\mathcal{L}_{mask}=-\frac{1}{K^2}\sum_{ij}\left[y_{ij}\log\hat y_{ij}+(1-y_{ij})\log(1-\hat y_{ij})\right]$，只对真值类别对应的掩码通道计算。
- **RoI Align**：把大小 $wh$ 的 RoI 均分为 $K\times K$ 个格子，每格取 4 个采样点，每个点由相邻 4 个特征值双线性插值得到，避免 RoI Pooling 的两次取整误差。
- **Mask AP**：以 $\mathrm{IoU}_{mask}=\frac{|M_p\cap M_g|}{|M_p\cup M_g|}$ 阈值分档，按 PR 曲线下面积求得。

## 方法对比

| 方法 | 阶段 | 思路 | 特点 |
|---|---|---|---|
| Mask R-CNN | 两阶段 | 框内预测掩码 | 精度高，基线 |
| YOLACT / YOLACT++ | 单阶段 | 原型掩码 + 线性组合 | 实时 |
| SOLO / SOLOv2 | 单阶段 | 按位置直接出实例掩码 | 无需 NMS 的变体 |
| SAM | 提示式 | 大规模预训练可提示分割 | 零样本泛化 |

## 关联技能点

→ `cv-seg`、`semantic-seg`、`cv-det`、`human-pose`

<!-- course-full-migration:hcv:lesson13:start -->

## 动手学计算机视觉 · 第13章 实例分割

由于Mask R-CNN代码架构过于庞大，我们将直接调用相关接口进行效果展示。我们先导入必要的包。

```python
! git clone https://github.com/matterport/Mask_RCNN.git
! cd Mask_RCNN

import os
import sys
sys.path.append('Mask_RCNN')
os.chdir('./Mask_RCNN')
os.getcwd()

! python setup.py install

from mrcnn.config import Config
from mrcnn import model as modellib
from mrcnn import visualize
import cv2
import colorsys
import argparse
import imutils
import random
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
```

接着，我们导入模型。这里，模型使用MS COCO数据集进行预训练。

```python
class SimpleConfig(Config):
    # 设定名称
    NAME = "coco_inference"
    # 设定GPU个数，指定每张GPU运行的图像张数
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    # MS COCO数据集的类别数
    NUM_CLASSES = 81
    
    
config = SimpleConfig()
config.display()
model = modellib.MaskRCNN(mode="inference", config=config, model_dir=os.getcwd())
model.load_weights("mask_rcnn_coco.h5", by_name=True)
```

最后，便可以使用Mask R-CNN进行实例分割。先导入一张图像，并使用Mask R-CNN对其进行实例分割。

```python
class_names = ['BG', 'person', 'bicycle', 'car', 'motorcycle', 
               'airplane','bus', 'train', 'truck', 'boat', 
               'traffic light', 'fire hydrant', 'stop sign', 
               'parking meter', 'bench', 'bird', 'cat', 'dog', 
               'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 
               'giraffe', 'backpack', 'umbrella', 'handbag', 'tie',
               'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
               'kite', 'baseball bat', 'baseball glove', 'skateboard',
               'surfboard', 'tennis racket', 'bottle', 'wine glass', 
               'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 
               'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 
               'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 
               'potted plant', 'bed', 'dining table', 'toilet', 'tv', 
               'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 
               'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 
               'book', 'clock', 'vase', 'scissors', 'teddy bear', 
               'hair drier', 'toothbrush']

image = cv2.imread('1.png')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = imutils.resize(image, width=512)
# 进行前向传播，获得预测结果
print("[INFO] making predictions with Mask R-CNN...")
result = model.detect([image], verbose=1)

r1 = result[0]
visualize.display_instances(image, r1['ROIs'], r1['masks'], r1['class_ids'], class_names, r1['scores'])
```

可以观察到，Mask R-CNN可以捕捉到每一个独立的物体，并使用一个掩模来描述出该物体的具体形状。

<!-- course-full-migration:hcv:lesson13:end -->
