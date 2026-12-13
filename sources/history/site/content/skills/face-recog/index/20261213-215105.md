+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "人脸识别与分析"
skill_id = "face-recog"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "人脸识别与分析：检测、对齐、特征嵌入、比对四个环节，Triplet Loss 与 ArcFace，以及评价指标。"
math = true
+++

# 人脸识别与分析

> **等级**：进阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`face-recog`

## 概念

人脸分析包含四个相关子任务：

- **人脸检测**：找出图像中人脸的位置。
- **人脸关键点检测**：定位眼睛、鼻子、嘴角等点，用于对齐。
- **人脸验证**：判断两张脸是否属于同一个人，是一对一的比较。
- **人脸识别**：在人脸库里找出这张脸对应的人，是一对多的检索。

```mermaid
flowchart LR
    A[输入图像] --> B[人脸检测]
    B --> C[关键点检测与对齐]
    C --> D[特征嵌入网络<br/>输出固定长度向量]
    D --> E{任务}
    E -- 验证 --> F[比较两张脸特征的余弦相似度<br/>是否超过阈值]
    E -- 识别 --> G[与人脸库特征比对<br/>取最相近的人]
```

## 特征嵌入与损失函数

现代方法把人脸映射到特征空间，让同一个人的特征距离近、不同人的距离远，训练时使用度量学习损失。

**Triplet Loss**：对锚样本 $a$、正样本 $p$、负样本 $n$，

$$
\mathcal{L}=\max\left(\lVert f(a)-f(p)\rVert_2^2-\lVert f(a)-f(n)\rVert_2^2+\alpha,\ 0\right)
$$

其中 $\alpha$ 是间隔。

**ArcFace**：在特征与最后一层分类权重之间的夹角 $\theta$ 上加入角度间隔 $m$，

$$
\mathcal{L}=-\frac{1}{N}\sum_{i=1}^{N}\log\frac{e^{s\left(\cos\theta_{y_i}+m\right)}}{e^{s\left(\cos\theta_{y_i}+m\right)}+\sum_{j\neq y_i}^{K} e^{s\cos\theta_j}}
$$

其中 $s$ 是缩放系数，$y_i$ 是样本 $i$ 的真实类别。

## 代码：提取特征并比对

```python
import cv2, numpy as np
from insightface.app import FaceAnalysis

app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

def embedding(path):
    faces = app.get(cv2.imread(path))
    assert faces, "未检测到人脸"
    return faces[0].normed_embedding      # 已归一化的特征向量

sim = float(np.dot(embedding("a.jpg"), embedding("b.jpg")))   # 归一化后点积即余弦相似度
print(round(sim, 3))      # 再与在自己的数据上标定的阈值比较，判断是否同一人
```

## 对照表

| 环节 | 常用做法 | 关注点 |
|---|---|---|
| 检测 | 单阶段检测器 | 小脸、侧脸、遮挡下的召回 |
| 对齐 | 按关键点做相似变换到模板 | 姿态差异 |
| 特征 | 卷积或 Transformer 网络，用 ArcFace 类损失训练 | 区分性与泛化 |
| 比对 | 特征归一化后计算余弦相似度 | 阈值选择、大规模检索速度 |

评价指标常用验证场景的 **TAR@FAR**（给定误识率下的通过率）和识别场景的 **Rank-1 准确率**。比对阈值必须在实际业务数据上标定。

## 参考来源

- [FaceNet: A Unified Embedding for Face Recognition and Clustering（arXiv 1503.03832）](https://arxiv.org/abs/1503.03832)
- [ArcFace: Additive Angular Margin Loss（arXiv 1801.07698）](https://arxiv.org/abs/1801.07698)
- [InsightFace 开源库](https://github.com/deepinsight/insightface)
