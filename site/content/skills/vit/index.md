+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ViT"
skill_id = "vit"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "视觉 Transformer：ViT/Swin/ConvNeXt 骨干、MAE/DINOv2 自监督预训练、位置编码与注意力复杂度优化，含公式与面试追问链。"
math = true
+++

# ViT

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`vit`

## 技能概述

ViT（Vision Transformer）把 Transformer 引入视觉：把图像切成 patch 序列，像 NLP 的 token 一样处理，用自注意力建模全局依赖。相比 CNN 的局部感受野，ViT 全局建模强，但需要大数据预训练。Swin 引入局部窗口与移位解决注意力平方复杂度，ConvNeXt 用现代训练策略让 CNN 追上 Transformer。MAE/DINOv2 是自监督视觉预训练的代表，产出强通用视觉表征。

主线：**ViT 原理 → 位置编码 → 复杂度优化（Swin）→ ConvNeXt → 自监督预训练（MAE/DINOv2）**。

```mermaid
flowchart TD
    A[图像 H×W×3] --> B[切 patch<br/>16×16 → token 序列]
    B --> C[加 class token + 位置编码]
    C --> D[Transformer Encoder<br/>多头自注意力]
    D --> E[分类头 / 表征]
    D --> F{优化}
    F --> F1[Swin<br/>局部窗口+移位]
    F --> F2[ConvNeXt<br/>现代化CNN]
    G[自监督] --> G1[MAE<br/>掩码重建]
    G --> G2[DINOv2<br/>自蒸馏]
    G1 & G2 --> D
```

## ViT 原理

把 $H\times W\times C$ 图像切成 $N=(H/P)\times(W/P)$ 个 $P\times P$ patch，每个 patch 展平后线性投影成 token 向量（patch embedding）。加特殊 **[CLS] token**（其输出作整图表示）和**位置编码**（补回空间信息，因为注意力本身无位置概念），送入标准 Transformer Encoder：
$$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\frac{QK^\top}{\sqrt d}V$$
多头注意力 + FFN + LayerNorm + 残差堆叠。分类时用 CLS token 接 MLP 头。

**数据需求**：ViT 归纳偏置弱（不像 CNN 有平移等变/局部性），小数据易过拟合，需大规模预训练（JFT/ImageNet-21k）或强正则。

## 位置编码

- **绝对位置编码**：可学习或正弦，加到 patch embedding；
- **相对位置编码/RoPE**：编码 token 间相对位置（见 `tf-pos`）；
- **2D 位置编码**：按 patch 的 (行,列) 编码，适配图像二维结构。

## 复杂度与 Swin

标准自注意力对 $N$ 个 token 复杂度 $O(N^2)$， patch 小/图像大时 $N$ 很大、算力爆炸。**Swin Transformer**：
- **局部窗口注意力**：只在非重叠窗口内算注意力，复杂度降到线性 $O(N)$；
- **移位窗口（shifted window）**：相邻层窗口交替平移，让跨窗口信息交流；
- **层次化特征图**：像 CNN 一样多尺度，适配检测/分割（见 `cv-det`/`cv-seg`）。

**ConvNeXt**：用 Transformer 的训练配方（大 kernel、LayerNorm、GELU、AdamW）改造 ResNet，证明纯 CNN 也能达到甚至超过 Swin，工程友好。

## 自监督预训练

- **MAE（Masked Autoencoder）**：随机遮盖大部分 patch（~75%），让编码器只处理可见 patch、解码器重建被遮盖像素。高效、学出强表征；
- **DINOv2**：自蒸馏——学生网络预测教师网络输出，无需标签，学出的特征在下游（分类/检索/分割）表现极强，是强大的通用视觉 backbone（见 `embedding`）。

| 模型 | 特点 |
| --- | --- |
| ViT | 全局注意力、需大数据 |
| Swin | 线性复杂度、层次化 |
| ConvNeXt | 现代 CNN、工程友好 |
| MAE/DINOv2 | 自监督、强表征 |

## 代码：ViT patch embedding 概念

```python
import torch, torch.nn as nn
# 概念：把图像切成 patch 并线性投影成 token
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, dim=768):
        super().__init__()
        self.n = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)  # 等价切块+投影
    def forward(self, x):                   # x: [B,3,224,224]
        return self.proj(x).flatten(2).transpose(1, 2)   # [B, N, dim]

# 加 CLS token + 位置编码 → Transformer → CLS 输出分类
```

## 面试追问链

- **Q：ViT 和 CNN 的本质区别？** → ViT 全局自注意力、归纳偏置弱；CNN 局部卷积、平移等变偏置强。
- **Q：为什么 ViT 需要大规模预训练？** → 缺乏 CNN 的归纳偏置，小数据易过拟合，大数据才能学出好表征。
- **Q：CLS token 的作用？** → 聚合全局信息作为整图表示，用于分类头。
- **Q：ViT 注意力复杂度？** → $O(N^2)$，N 是 patch 数，图像大时昂贵。
- **Q：Swin 怎么降低复杂度？** → 局部窗口注意力（线性）+ 移位窗口跨窗交流。
- **Q：MAE 为什么要遮盖 75%？** → 高遮盖率迫使模型学全局语义而非局部纹理，且只编码可见 patch 高效。
- **Q：DINOv2 的自蒸馏怎么工作？** → 学生预测教师（动量更新）输出，无标签学出强视觉表征。
- **Q：ViT 在 VLM 里的角色？** → 作视觉编码器把图像转视觉 token（见 `vlm`/`omni`）。

## 推荐学习资源

- [ViT 论文](https://arxiv.org/abs/2010.11929)
- [Swin Transformer 论文](https://arxiv.org/abs/2103.14030)
- [MAE 论文](https://arxiv.org/abs/2111.06377)
- [DINOv2 论文](https://arxiv.org/abs/2304.07193)

## 关联技能点

→ `tf-attention`（注意力机制）、`tf-pos`（位置编码）、`conv`/`dl-cnn`（CNN 对比）、`vlm`/`omni`（视觉编码器）、`cv-det`/`cv-seg`（下游任务）、`contrastive`（自监督）
