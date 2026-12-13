+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视觉 Token 化"
skill_id = "vis-token"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "视觉 token 化：patch/特征压缩、离散 token 与连续特征的表征选择。"
math = false
+++

# 视觉 Token 化

> **等级**：高阶 ｜ **子领域**：感知与表征 ｜ **技能 ID**：`vis-token`

## 技能概述

视觉 token 化决定模型"看见什么"：是把图像切成固定 patch，还是用预训练视觉编码器生成连续特征，或进一步量化成离散 token。不同选择影响语义密度、空间定位能力、上下文长度和跨模态对齐。VLM、世界模型和具身策略都依赖这一层，但各自偏好不同。

主线：**图像输入 → patch/特征编码 → 压缩/量化 → token 序列 → 下游对齐**。

```mermaid
flowchart TD
    A[图像/视频帧] --> B[Patchify / 视觉编码器]
    B --> C[连续特征 token]
    C --> D{是否量化?}
    D -->|否| E[连续特征输入 LLM/策略]
    D -->|是| F[VQ / FSQ 离散 token]
    E --> G[跨模态对齐]
    F --> G
    G --> H[理解/生成/预测任务]
```

## 核心机制

### 1. Patch token

ViT 把图像切成 patch，每个 patch 线性投影为 token：
$$
x_p=\mathrm{Flatten}(Patch_p)W
$$

优点：简单、保留空间网格；缺点：高分辨率下 token 数爆炸，局部语义弱。

### 2. 连续特征 token

用 CLIP/ViT/DINO 等编码器输出特征，再经 projector 对齐到语言空间：
$$
h=W\cdot \mathrm{Encoder}(I)
$$

优点：语义强、训练高效；缺点：细粒度定位和 OCR 信息可能丢失。

### 3. 离散视觉 token

VQ/FSQ 把视觉特征映射成码本 id，可直接进入自回归模型。适合统一文本-图像-动作 token 空间，但量化误差和码本覆盖是关键。

### 4. 选择依据

| 任务 | 偏好 | 原因 |
|---|---|---|
| 图像分类/问答 | 连续语义特征 | 语义密度高 |
| OCR/定位 | 高分辨率 patch | 保留细节 |
| 图像生成 | 离散/连续 latent | 适合生成建模 |
| 世界模型 | 时空压缩 token | 保留动态且控成本 |
| 机器人控制 | 视觉+状态融合 token | 需要可执行信息 |

## 代码骨架

```python
def image_to_tokens(image, encoder, projector=None, quantizer=None):
    feat = encoder(image)                # [B, N, C]
    if projector is not None:
        feat = projector(feat)
    if quantizer is not None:
        return quantizer.encode(feat)
    return feat
```

工程要点：
- 视觉 token 数直接影响上下文长度和推理成本。
- 高分辨率任务可用 token merging 或动态分辨率。
- 视觉特征与语言 embedding 的对齐层需要单独评测。
- 控制任务要保留空间位置信息，不能只取全局 pooled 特征。

## 对比表

| 方式 | 空间细节 | 语义 | 成本 | 适用 |
|---|---:|---:|---:|---|
| Patch token | 高 | 中 | 高 | 定位/OCR |
| 连续特征 | 中 | 高 | 中 | VLM 问答 |
| 离散 token | 中 | 中高 | 中 | 统一生成 |
| 全局 pooled | 低 | 高 | 低 | 粗粒度分类 |

## 面试追问链

- **Q：视觉 token 和文本 token 有什么不同？** → 视觉 token 有二维空间结构与冗余，文本 token 是离散符号序列。
- **Q：为什么高分辨率图像 token 成本高？** → patch 数随面积平方增长，上下文长度迅速增加。
- **Q：连续特征和离散 token 如何取舍？** → 理解任务常用连续特征，统一生成/自回归任务常用离散 token。
- **Q：如何保留空间定位能力？** → 保留位置编码、网格 token 或使用区域特征。
- **Q：视觉 token 压缩会丢什么？** → 小物体、文字、精细接触和快速运动细节。
- **Q：怎样评估视觉 token 质量？** → 看下游问答、定位、生成和具身控制任务表现，而非只看特征相似度。

## 推荐学习资源

- [ViT: An Image is Worth 16x16 Words (arXiv:2010.11929)](https://arxiv.org/abs/2010.11929)
- [CLIP (arXiv:2103.00020)](https://arxiv.org/abs/2103.00020)
- [Hugging Face Tokenizer 文档](https://huggingface.co/docs/transformers/tokenizer_summary)
- [DINOv2 (arXiv:2304.07193)](https://arxiv.org/abs/2304.07193)

## 关联技能点

→ `cv-feature`、`vit`、`vlm`、`embedding`、`video-tokenizer`、`spatial-reason`

