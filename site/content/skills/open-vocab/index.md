+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "开放词表感知"
skill_id = "open-vocab"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "开放词表感知：CLIP 文本-图像对齐、开放词表检测与分割（OWL-ViT/GroundingDINO/SAM+文本）、零样本迁移，含机制、对比表、代码与面试追问链。"
math = false
+++

# open-vocab

> **等级**：高阶 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`open-vocab`

## 技能概述

传统检测/分割只能识别训练时见过的固定类别。开放词表感知（Open-Vocabulary）借助 CLIP 这类视觉-语言模型的文本-图像对齐能力，用文本描述作为"类别"，实现任意类别的检测与分割——即使这些类别从未在检测数据里标注过。核心是**把视觉特征与文本 embedding 对齐到同一空间**。

```mermaid
flowchart TD
    A[类别文本描述] --> B[文本编码器 → text embedding]
    C[图像] --> D[视觉编码器 → 区域/像素特征]
    B --> E[相似度匹配]
    D --> E
    E --> F[开放词表检测<br/>OWL-ViT/GroundingDINO]
    E --> G[开放词表分割<br/>SAM + 文本提示]
    F & G --> H[零样本识别新类别]
```

## CLIP 对齐机制

CLIP 用对比学习在大规模图文对上训练：图像编码器和文本编码器把图文映射到同一向量空间，匹配的图文对相似度高、不匹配低。推理时把类别名（如 "a photo of a dog"）编码成 text embedding，与图像/区域特征算余弦相似度，最高的即预测类别。

## 方法对比

| 方法 | 任务 | 特点 |
|---|---|---|
| CLIP | 图文对齐 | 图像级分类、零样本 |
| OWL-ViT | 开放词表检测 | 文本查询定位物体 |
| GroundingDINO | 开放词表检测 | 强零样本、文本 grounding |
| SAM + 文本 | 开放词表分割 | 任意物体分割 |

## 代码：CLIP 零样本分类骨架

```python
import torch
import clip
model, preprocess = clip.load('ViT-B/32')
image = preprocess(img).unsqueeze(0)
labels = ['a cat', 'a dog', 'a car']
text = clip.tokenize(labels)

with torch.no_grad():
    image_features = model.encode_image(image)
    text_features = model.encode_text(text)
    logits = (image_features @ text_features.T) * 100
    probs = logits.softmax(dim=-1)
pred = labels[probs.argmax()]
```

## 面试追问链

- **Q：开放词表感知解决什么问题？** → 突破固定类别限制，用文本描述识别任意类别，支持零样本迁移到新类。
- **Q：CLIP 为什么能零样本分类？** → 对比学习把图文对齐到同一空间，类别文本可直接作为分类器权重，无需标注样本。
- **Q：prompt 工程对 CLIP 为什么重要？** → "a photo of a {class}" 这类模板能缩小训练-推理分布差距，显著提升零样本精度。
- **Q：开放词表检测和普通检测的区别？** → 普通检测输出固定类别集合；开放词表检测接受任意文本查询，能定位训练时未见过的类别。
- **Q：开放词表的局限？** → 细粒度/属性区分能力有限、对 prompt 敏感、领域偏移时性能下降、文本-视觉对齐可能有偏差。

## 推荐学习资源

- [CLIP: Learning Transferable Visual Models (arXiv:2103.00020)](https://arxiv.org/abs/2103.00020)
- [OWL-ViT: Simple Zero-shot Open-Vocabulary Object Detection](https://arxiv.org/abs/2205.06230)
- [Grounding DINO](https://arxiv.org/abs/2303.05499)

## 关联技能点

→ `vlm`、`cv-det`、`cv-seg`、`embedding`、`transformer`

