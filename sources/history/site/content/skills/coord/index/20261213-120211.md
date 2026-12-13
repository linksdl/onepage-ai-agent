+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "坐标变换与后处理"
skill_id = "coord"
level = "入门"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "坐标变换与后处理：欧拉角/四元数、齐次变换、3D 检测后处理（NMS/解码）、坐标系约定，含公式与面试追问链。"
math = true
+++

# 坐标变换与后处理

> **等级**：基础 ｜ **子领域**：感知 ｜ **技能 ID**：`coord`

## 技能概述

3D 感知里，一个检测结果从模型输出变成可用的目标，要经过**坐标变换**（把不同坐标系的量对齐，见 `ad-geo`）与**后处理**（解码锚点、非极大值抑制去重复）。这是感知 pipelines 的"最后一公里"——坐标搞错或 NMS 写错，前面模型再准也白搭。

主线：**旋转/齐次变换 → 坐标系约定 → 3D 框表示 → 解码 → NMS**。

```mermaid
flowchart TD
    A[旋转表示<br/>欧拉角/四元数/矩阵] --> B[齐次变换 T∈SE3]
    B --> C[坐标系<br/>相机/雷达/车体/世界]
    C --> D[变换链对齐]
    E[模型输出<br/>锚点/heatmap] --> F[解码<br/>还原3D框参数]
    F --> G[NMS<br/>去重复框]
    G --> H[最终3D检测框]
    D --> H
```

## 旋转与齐次变换

旋转矩阵 $R\in SO(3)$、欧拉角（roll/pitch/yaw）、四元数 $q=(w,x,y,z)$（详见 `ad-geo`）。齐次变换把旋转+平移统一成 4×4 矩阵：
$$T=\begin{bmatrix}R&\mathbf t\\0&1\end{bmatrix},\quad \begin{bmatrix}\mathbf x'\\1\end{bmatrix}=T\begin{bmatrix}\mathbf x\\1\end{bmatrix}$$
求逆 $T^{-1}=[R^\top,-R^\top\mathbf t]$，变换链从目标系到源系依次左乘。

## 坐标系约定

3D 感知常见坐标系：
- **相机系**：x 右、y 下、z 前（CV 惯例）；
- **LiDAR 系**：x 前、y 左、z 上（常见）；
- **车体系/世界系**：见 `ad-geo`。

不同模态/数据集约定不同（KITTI vs nuScenes），**外参标定**（见 `sensors`）把各系对齐。写错轴顺序/手性（左手/右手系）是最常见的 bug 来源。

## 3D 框表示

3D 检测框参数通常：中心 $(x,y,z)$、尺寸 $(l,w,h)$、航向角 $\theta$（绕竖轴 yaw）、类别、置信度。有的用 8 个角点或"中心+对角"。角度表示（sin/cos 编码避免周期性跳变）与 box 编码（相对锚点的 offset）要与模型训练一致。

## 解码与 NMS

**解码**：模型输出（heatmap 峰值 / anchor offset）→ 还原成 3D 框的绝对参数（反归一化、加锚点、角度解码）。

**NMS（非极大值抑制）**：去掉高度重叠的重复框。按置信度排序，取最高框，删除与其 IoU 超过阈值的其他框，重复。3D 用 **3D IoU**（或 BEV IoU，因俯视重叠更能反映重复）。变体：Soft-NMS（降权而非硬删）、DIoU/ CIoU-NMS（考虑中心距离）、类感知 NMS（不同类别不互抑）。

```python
import numpy as np
def nms(boxes, scores, iou_thr=0.5):
    # boxes: [N,4] 2D/BEV框 (x1,y1,x2,y2)；3D场景用BEV投影IoU
    order = scores.argsort()[::-1]; keep = []
    def iou(a, b):
        xx1, yy1 = np.maximum(a[:2], b[:2]); xx2, yy2 = np.minimum(a[2:], b[2:])
        inter = max(0, xx2-xx1)*max(0, yy2-yy1)
        area_a = (a[2]-a[0])*(a[3]-a[1]); area_b = (b[2]-b[0])*(b[3]-b[1])
        return inter/(area_a+area_b-inter+1e-6)
    while order.size:
        i = order[0]; keep.append(i)
        order = np.array([j for j in order[1:] if iou(boxes[i], boxes[j]) <= iou_thr])
    return keep
```

## 面试追问链

- **Q：为什么需要齐次变换？** → 把旋转和平移统一成矩阵乘法，方便组合变换链。
- **Q：不同坐标系约定的坑？** → 轴方向/手性不同，转换错会导致目标位置完全错误，需仔细对齐外参。
- **Q：3D 框的航向角为什么用 sin/cos 编码？** → 角度有周期性（0°≈360°），直接回归在边界跳变处难学，sin/cos 连续。
- **Q：NMS 的作用？** → 去除同一目标的多个重复检测框，保留置信度最高的。
- **Q：3D NMS 用什么 IoU？** → 常用 BEV（俯视）IoU 或 3D IoU，比图像 IoU 更反映真实重叠。
- **Q：Soft-NMS 解决什么？** → 硬 NMS 会误删密集场景中的真实目标，Soft-NMS 降权而非直接删。
- **Q：解码做了什么？** → 把模型输出（相对锚点偏移/heatmap）还原成绝对 3D 框参数。
- **Q：坐标变换和标定关系？** → 外参标定给出坐标系间的 T，变换链用 T 把各模态数据对齐（见 `sensors`/`ad-geo`）。

## 推荐学习资源

- [PointNet 论文](https://arxiv.org/abs/1612.00593)
- [OpenPCDet 开源框架](https://github.com/open-mmlab/OpenPCDet)
- [4D 自动标注与坐标变换（nuScenes）](https://www.nuscenes.org/)

## 关联技能点

→ `ad-geo`（旋转李群）、`cv-det`（3D 检测）、`sensors`（外参标定）、`bev`（鸟瞰坐标）、`slam`（位姿变换）、`coord`→`can-tools`（车体信号）
