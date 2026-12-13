+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视频生成"
skill_id = "t2v"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "文生视频与视频生成：扩散/自回归范式、时序一致性与运动建模、长视频扩展、Sora/可灵/视频编辑，含对比表与面试追问链。"
math = true
+++

# 视频生成

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`t2v`

## 技能概述

视频生成（Text-to-Video, T2V）按文本描述生成一段连贯视频，比图像生成多了一个**时间维度**——难在"时序一致性"（同一物体跨帧不能变形/闪烁）和"运动合理性"（物理运动要自然）。主流从扩散模型（视频扩散 transformer）与自回归两条路线演进，代表有 Sora、可灵、Runway、Luma。也衍生出图生视频（I2V）、视频编辑、视频配音等任务。

主线：**图像扩散基础 → 视频扩散（加时间维）→ 时序一致性机制 → 长视频扩展 → 评估与应用**。

```mermaid
flowchart TD
    A[文本提示] --> B[文本编码 T5/CLIP]
    B --> C[视频扩散模型]
    C --> C1[时空 latent<br/>压缩 时间+空间 VAE]
    C --> C2[时空注意力<br/>空间attn + 时间attn]
    C --> C3[去噪 DiT/U-ViT]
    C1 & C2 & C3 --> D[生成视频帧序列]
    D --> E{扩展}
    E --> E1[图生视频 I2V]
    E --> E2[长视频: 滑动窗口/关键帧]
    E --> E3[视频编辑/风格化]
    D --> F[评估<br/>FVD/一致性/物理合理]
```

## 从图像扩散到视频扩散

图像扩散（见 `diffusion`/`t2i`）在 latent 空间逐步去噪。视频扩散把数据从单张图扩成 $T$ 帧**时空张量**，用 3D VAE 压缩（空间下采样 + 时间下采样）到时空 latent，再在 latent 上做去噪。核心新增是**时间建模**：

- **时空注意力**：空间注意力（每帧内 patch 间）+ 时间注意力（跨帧同位置），让信息沿时间流动，保证一致性；
- **时空 patchify**：把视频切成 3D patch（tubelet），DiT（Diffusion Transformer）在时空 token 上去噪；
- **运动条件**：用光流/深度/姿态作为额外条件控制信号运动（可控生成）。

$$L=\mathbb{E}_{\epsilon,t}\|\epsilon-\epsilon_\theta(z_t,\,t,\,c_{\text{text}})\|^2$$
$z_t$ 是加噪的时空 latent，$c_{\text{text}}$ 是文本条件，$\epsilon_\theta$ 通常用时空 Transformer。

## 时序一致性

这是视频生成最难的点：
- **跨帧注意力**（temporal attention）让后续帧"看到"前面帧的内容；
- **共享噪声/潜变量**初始化，避免每帧独立生成导致闪烁；
- **光流/轨迹引导**约束物体运动路径；
- **一致性 regularization**（如帧间重建损失）。

无这些机制会出现物体变形、颜色漂移、背景抖动。Sora 用 "spacetime patch" 统一表示视频，能生成较长、较连贯的片段并模拟简单物理。

## 长视频扩展

直接生成长视频显存/算力爆炸（token 数与 $T$ 成正比）。做法：
- **滑动窗口 / 分块生成 + 重叠融合**：先生成短片段，再首尾衔接扩展；
- **关键帧 + 插值**：先稀疏生成关键帧，再帧插值补中间；
- **自回归续写**：以已生成帧为条件逐段生成（类似语言模型续写），配合记忆机制保持长期一致；
- **层次化**：先低帧率/低分辨率全局，再超分/插帧细化。

## 评估与应用

评估指标：**FVD**（Fréchet Video Distance，分布级）、**IS/CLIP 相似度**（文本对齐）、**时序一致性**（光流/特征连贯）、人工评测（物理合理性）。应用：创意视频、广告、影视预演、数据合成（为感知/自动驾驶造训练数据，见 `carla`/`data-synth`）、视频编辑（局部替换/风格化）。

| 范式 | 代表 | 特点 |
| --- | --- | --- |
| 视频扩散 | Sora/可灵/Runway | 质量高、一致性好、算力大 |
| 自回归 | 类 VideoGPT | 可无限续写、长期一致性挑战 |
| 图生视频 | I2V 模型 | 以首帧为条件、运动可控 |

## 代码：概念性视频扩散去噪步

```python
import torch
# B=批, C=latent通道, T=帧数, H/W=空间；时空 latent
z = torch.randn(B, C, T, H, W)          # 加噪 latent
text_emb = text_encoder(prompt)         # 文本条件 [B, L, D]

for t in reversed(timesteps):
    # 时空Transformer预测噪声：内部含空间attn + 时间attn
    eps_pred = dit(z, t, text_emb)
    z = scheduler.step(eps_pred, t, z)  # 逐步去噪

video = vae.decode(z)                   # 时空VAE解码回像素 [B,T,3,H,W]
```

## 面试追问链

- **Q：视频生成比图像生成难在哪？** → 多了时间维，要保证跨帧一致性与运动合理性，token 数与帧数线性增长、算力大。
- **Q：时序一致性怎么保证？** → 跨帧/时空注意力、共享 latent、光流/轨迹引导、一致性正则。
- **Q：视频扩散的时空注意力是什么？** → 空间 attn 建模每帧内结构，时间 attn 跨帧传递信息，二者交替。
- **Q：3D VAE 的作用？** → 同时压缩空间和时间维，降低 latent token 数、节省算力。
- **Q：长视频为什么难？怎么扩展？** → token 太多显存爆炸；用滑窗衔接、关键帧插值、自回归续写、层次化生成。
- **Q：FVD 衡量什么？** → 生成视频与真实视频在特征分布上的距离，评估整体真实性/多样性。
- **Q：图生视频和文生视频区别？** → I2V 给定首帧作强条件，运动更可控、一致性更好；T2V 完全由文本约束、自由度更高。
- **Q：视频生成有什么实际应用？** → 创意内容、影视预演、数据合成（造感知/驾驶训练数据）、视频编辑。

## 推荐学习资源

- [Sora 技术报告](https://openai.com/index/sora/)
- [Video Diffusion Models 综述](https://arxiv.org/abs/2402.17177)
- [Stable Video Diffusion 论文](https://arxiv.org/abs/2311.15127)

## 关联技能点

→ `diffusion`（扩散基础）、`t2i`（文生图）、`gan-vae`（VAE 压缩）、`tf-attention`（注意力机制）、`video-underst`（视频理解）、`data-synth`（数据合成）
