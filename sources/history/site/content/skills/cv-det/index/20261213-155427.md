+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "2D 目标检测"
skill_id = "cv-det"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "2D 目标检测：边界框与 IoU、锚框机制、两阶段 R-CNN 系（R-CNN/Fast/Faster/Mask）与单阶段 SSD/YOLO、多尺度预测、NMS，并延伸到 anchor-free 与 DETR 端到端检测。以动手学深度学习目标检测章节为主体，含公式、图与面试追问链。"
math = true
+++

# 2D 目标检测

> **等级**：基础 ｜ **子领域**：感知 ｜ **技能 ID**：`cv-det`

## 技能概述

目标检测要同时完成**分类**（这是什么）和**定位**（在哪里），输出每个物体的类别和边界框。它比分类难在：物体位置/尺度/数量未知。两条主线：**两阶段**（先生成候选框再分类回归，准确）和**单阶段**（直接在特征图上预测，快速）。动手学深度学习用边界框→锚框→SSD/R-CNN 铺开了这套体系。

```mermaid
flowchart TD
    A[输入图像] --> B[骨干网络提特征<br/>CNN backbone]
    B --> C{检测范式}
    C -->|两阶段| D[区域候选 RPN/选择性搜索]
    D --> E[候选框分类+框回归]
    C -->|单阶段| F[密集预测<br/>SSD/YOLO]
    F --> G[锚框/锚点 + 类别分数 + 框偏移]
    E --> H[NMS 非极大值抑制]
    G --> H
    H --> I[最终检测结果]
    J[IoU 交并比<br/>衡量框重合] -.-> H
    K[多尺度特征<br/>大小物体都顾及] -.-> F
```

## 边界框与 IoU

**边界框**用 $(x_{\min},y_{\min},x_{\max},y_{\max})$ 表示物体位置。预测框与真实框的重合度用 **IoU（交并比）** 衡量：

$$\mathrm{IoU}=\frac{|\text{预测框}\cap\text{真实框}|}{|\text{预测框}\cup\text{真实框}|}\in[0,1]$$

IoU 是检测的核心度量：既用于评价（mAP），也用于训练时把真实框**分配**给哪个预测框（IoU 最大的锚框负责预测它），还用于 NMS 去重。

## 锚框（Anchors）

**锚框**是预设在图像各位置、不同尺度/长宽比的参考框。模型不直接预测绝对坐标，而是预测"相对锚框的偏移"（编码），训练更稳定、收敛更快。在训练时，每个真实框按 IoU 分配给最匹配的锚框，其余锚框标为背景；只对正样本回归框偏移，偏移量常用 $\frac{x-x_a}{w_a}$ 这类归一化形式（见文档"标记类别和偏移量"）。

## 两阶段：R-CNN 系

- **R-CNN**：选择性搜索生成候选框 → 每个框单独过 CNN 提特征 → SVM 分类 + 框回归。慢（每张图约 2000 次 CNN）。
- **Fast R-CNN**：整图过一次 CNN 得特征图，候选框在特征图上裁剪（RoI Pooling），共享计算。
- **Faster R-CNN**：用**区域候选网络（RPN）**替代选择性搜索，让候选框生成也由网络学习，端到端、更快更准。
- **Mask R-CNN**：在 Faster R-CNN 上加分割分支，同时做检测与实例分割。

## 单阶段：SSD / YOLO

**SSD** 在多个尺度的特征图上密集铺锚框，每个锚框直接预测类别分数和框偏移，一次前向搞定——速度快。"多尺度预测"是关键：大特征图（浅层）检小物体，小特征图（深层）检大物体。

**YOLO** 把检测看成回归问题，将图像划网格，每格预测若干框和类别，速度极快、工业界实时检测首选。

**NMS（非极大值抑制）**：同物体会被多个框重复检测，按分数排序、保留最高分框、删除与它 IoU 过高的其它框，得到最终结果。

## 现代方向（延伸）

- **Anchor-free**：如 FCOS、CenterNet，不预设锚框，直接预测关键点/框，省去锚框超参。
- **DETR**：用 Transformer 做集合预测， bipartite matching 一对一分配，去掉 NMS 和锚框，端到端。
- **评估 mAP**：不同 IoU 阈值下精度-召回曲线下面积的均值，COCO 上用多阈值 mAP。

## 代码

```python
import torch, torch.nn.functional as F

def box_iou(boxes1, boxes2):
    # boxes: [N,4] (x1,y1,x2,y2)
    inter_lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    inter_rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    inter = (inter_rb - inter_lt).clamp(min=0).prod(dim=-1)
    area1 = (boxes1[:, 2]-boxes1[:, 0])*(boxes1[:, 3]-boxes1[:, 1])
    area2 = (boxes2[:, 2]-boxes2[:, 0])*(boxes2[:, 3]-boxes2[:, 1])
    return inter / (area1[:, None] + area2[None, :] - inter + 1e-6)

# NMS：按分数贪心保留
def nms(boxes, scores, iou_thresh=0.5):
    keep = []
    order = scores.argsort(descending=True)
    while order.numel() > 0:
        i = order[0].item(); keep.append(i)
        if order.numel() == 1: break
        ious = box_iou(boxes[i:i+1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thresh]
    return keep
```

## 面试追问链

- **Q：目标检测和分类区别？** → 检测要同时分类+定位（输出边界框），物体数量/位置/尺度未知。
- **Q：IoU 有什么用？** → 评价(mAP)、训练时分配真实框给锚框、NMS 去重。
- **Q：为什么用锚框？** → 把检测转成"相对参考框的偏移回归"，比直接预测绝对坐标更稳定易学。
- **Q：两阶段 vs 单阶段？** → 两阶段(R-CNN系)先候选再精修，准但慢；单阶段(SSD/YOLO)直接密集预测，快，工业实时首选。
- **Q：为什么要多尺度预测？** → 浅层大特征图保留细节检小物体，深层小特征图语义强检大物体。
- **Q：NMS 为什么必要？** → 消除同一物体的重复检测框，保留最高分的。
- **Q：DETR 的创新？** → Transformer 集合预测 + 二分匹配，去掉锚框和 NMS，端到端检测。

## 推荐学习资源

- [动手学深度学习：目标检测章节（在线版）](https://zh.d2l.ai/chapter_computer-vision/)
- [Faster R-CNN 论文 (arXiv:1506.01497)](https://arxiv.org/abs/1506.01497)
- [SSD 论文 (arXiv:1512.02325)](https://arxiv.org/abs/1512.02325)
- [DETR 论文 (arXiv:2005.12872)](https://arxiv.org/abs/2005.12872)

## 关联技能点

→ `cv-feature`、`cv-track`、`pointcloud`、`bev`、`depth-est`、`cv-seg`
