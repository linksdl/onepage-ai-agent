+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频词元化器"
skill_id = "video-tokenizer"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "视频词元化：连续/离散 latent 路线、时空压缩率与重建质量权衡。"
math = true
+++

# 视频词元化器

> **等级**：进阶 ｜ **子领域**：世界基座模型 ｜ **技能 ID**：`video-tokenizer`

## 技能概述

视频词元化器把像素级视频压缩成模型可处理的 token 序列，是世界模型、视频生成和具身预测的共同底座。两条主流路线是连续 latent（保留丰富细节，适合 diffusion/flow）与离散 token（可与语言模型统一建模，适合自回归）。核心权衡是压缩率：压缩越强训练和推理越便宜，但细节、运动和小物体越容易丢失。

主线：**视频切片 → 时空编码 → 量化/连续 latent → token 序列 → 重建与下游验证**。

```mermaid
flowchart TD
    A[视频片段] --> B[时间/空间下采样]
    B --> C[Encoder: 3D CNN / ViT]
    C --> D{表示路线}
    D -->|连续 latent| E[连续向量序列]
    D -->|离散| F[VQ / FSQ 量化]
    F --> G[离散 token ids]
    E --> H[Diffusion / Flow 模型]
    G --> I[自回归 Transformer]
    H --> J[Decoder 重建视频]
    I --> J
```

## 核心机制

### 1. 连续 latent

连续 latent 保留实值特征，通常由 VAE/Autoencoder 编码：
$$
z=E(x),\quad \hat x=D(z)
$$

训练目标包含重建损失、感知损失、对抗损失和 KL 正则。优点：细节和动态保留较好；缺点：不能直接复用离散 token 的 LM 接口。

### 2. 离散 token

VQ-VAE / FSQ 把连续特征映射到码本：
$$
k=\arg\min_c\|z-c\|_2
$$

优点：与文本 token 统一，可用自回归建模；难点：码本崩塌、量化误差和长视频序列长度。

### 3. 时空压缩率

压缩率由空间下采样倍数、时间下采样倍数和码本大小共同决定：
- 空间压缩过强：小物体、文字、纹理丢失。
- 时间压缩过强：快速动作和接触瞬间被抹掉。
- token 过多：上下文长度和推理成本爆炸。

### 4. 评测

不能只看 PSNR/SSIM：
- 重建质量：PSNR、SSIM、LPIPS、FVD。
- 下游质量：动作预测误差、世界模型 rollout 漂移。
- 信息保留：小物体、接触、运动边界是否可辨。
- 效率：每帧 token 数、编解码延迟。

## 代码骨架

```python
def encode_video(frames, encoder, quantizer=None):
    z = encoder(frames)                 # [B, T', H', W', C]
    if quantizer is None:
        return z                        # 连续 latent
    tokens, indices = quantizer(z)      # 离散 token
    return indices
```

工程要点：
- 先固定下游任务再选压缩率。
- 世界模型任务要特别关注接触和状态变化是否被保留。
- 编解码器版本要与生成模型一起版本化。
- 离散 token 的码本使用率要持续监控。

## 对比表

| 路线 | 表示 | 优点 | 局限 |
|---|---|---|---|
| 连续 latent | 实数向量 | 细节丰富、扩散友好 | 无法直接自回归 |
| 离散 VQ | token id | 与语言统一 | 量化误差、码本崩塌 |
| FSQ | 固定网格量化 | 简单稳定 | 码本结构受限 |
| 像素 patch | 原始 patch | 实现直接 | 序列过长 |

## 面试追问链

- **Q：为什么视频生成要先 token 化？** → 直接建模像素成本太高，token 化能压缩序列并复用 Transformer 架构。
- **Q：连续 latent 和离散 token 如何选择？** → 扩散/flow 路线偏连续，自回归统一 token 路线偏离散。
- **Q：压缩率越高越好吗？** → 不是。压缩过高会丢失接触、小物体和快速运动等关键信息。
- **Q：码本崩塌如何发现？** → 统计码本使用率与 token 分布熵。
- **Q：如何评估 tokenizer？** → 同时看重建指标、下游任务表现和 token 数成本。
- **Q：视频 tokenizer 与图像 tokenizer 的关键区别？** → 视频还要建模时间冗余和运动连续性。

## 推荐学习资源

- [Video Transformer 综述 (arXiv:2102.05095)](https://arxiv.org/abs/2102.05095)
- [VQ-VAE 论文 (arXiv:1711.00937)](https://arxiv.org/abs/1711.00937)
- [NVIDIA Cosmos 论文 (arXiv:2402.17177)](https://arxiv.org/abs/2402.17177)
- [Genie 论文 (arXiv:2402.15319)](https://arxiv.org/abs/2402.15319)

## 关联技能点

→ `video-underst`、`vis-token`、`cosmos`、`transformer`、`quant`、`embedding`

