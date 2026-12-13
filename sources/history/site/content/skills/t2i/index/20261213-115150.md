+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "文生图"
skill_id = "t2i"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "文生图：扩散模型原理（DDPM/score）、DiT 架构、CLIP 文本对齐、Classifier-Free Guidance 与 ControlNet 可控生成，含公式与面试追问链。"
math = true
+++

# 文生图

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`t2i`

## 技能概述

文生图（Text-to-Image）按文本生成图像，是 AIGC 的核心。当前主流是**潜在扩散模型（Latent Diffusion）**：文本经 CLIP/T5 编码作条件，在压缩的 latent 空间里逐步去噪，再由 VAE 解码成图像。SDXL、FLUX 用 **DiT（Diffusion Transformer）** 替代 U-Net 作去噪骨干。关键概念：扩散/去噪、 classifier-free guidance、可控生成（ControlNet/IP-Adapter）。

主线：**扩散原理 → 潜在扩散 → 文本条件与 DiT → 采样与引导 → 可控生成**。

```mermaid
flowchart TD
    A[文本提示] --> B[文本编码<br/>CLIP/T5]
    A2[随机噪声] --> C[latent 去噪]
    B --> C
    C --> D{去噪骨干}
    D --> D1[U-Net<br/>SD1.5/SDXL]
    D --> D2[DiT<br/>FLUX/Sora]
    C --> E[Classifier-Free Guidance<br/>放大文本条件]
    E --> F[去噪 latent]
    F --> G[VAE 解码 → 图像]
    H[ControlNet/姿态/深度] --> C
```

## 扩散模型原理

**前向加噪**：逐步给真实图像 $x_0$ 加高斯噪声直到纯噪声 $x_T$：
$$q(x_t|x_{t-1})=\mathcal{N}(\sqrt{\alpha_t}\,x_{t-1},\,(1-\alpha_t)I)$$
**反向去噪**：训练网络 $\epsilon_\theta(x_t,t)$ 预测噪声，从 $x_T$ 逐步去噪回图像。训练目标：
$$L=\mathbb{E}_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2$$
score-based 视角则学 $\nabla_x\log p(x_t)$（分数），与去噪等价（见 `diffusion`/`gan-vae`）。

## 潜在扩散（LDM）

直接在像素空间扩散太慢。**Latent Diffusion** 先用 VAE 把图像压缩到低维 latent（如 512×512×3 → 64×64×4），在 latent 上去噪（快得多），最后 VAE 解码回像素。这是 Stable Diffusion 的核心设计。

## 文本条件与 DiT

文本用 **CLIP Text Encoder**（或 T5）编码成条件向量，通过**交叉注意力**注入去噪网络。近年 **DiT** 用 Transformer 替代 U-Net：把 latent 切成 patch 作为 token，与文本 token 一起做自/交叉注意力，扩展性更好（FLUX/Sora 路线）。

**Classifier-Free Guidance（CFG）**：同时算有条件与无条件预测，外推放大条件影响：
$$\hat\epsilon=\epsilon_{\text{uncond}}+s\big(\epsilon_{\text{cond}}-\epsilon_{\text{uncond}}\big)$$
$s>1$ 让图像更贴合提示、多样性下降。$s$ 是常用调节旋钮。

## 采样与可控生成

采样器（DDIM/DPM-Solver/UniPC）决定去噪步数与速度，DPM-Solver 可 20-30 步高质量出图。可控生成：
- **ControlNet**：给 U-Net 加一个可训练副本，接受姿态/深度/边缘等空间条件，精确控制构图；
- **IP-Adapter**：注入参考图像的 CLIP 特征做风格/主体保持；
- **LoRA**：高效微调风格/人物（见 `lora`）。

评估：FID（分布距离）、CLIP Score（图文匹配）、人工偏好。

## 代码：扩散去噪骨架

```python
import torch
# x_T: 纯噪声 latent [B,4,64,64]
z = torch.randn(B, 4, 64, 64)
text_emb = text_encoder(prompt)         # [B,77,768]

for t in scheduler.timesteps:
    eps = unet(z, t, encoder_hidden_states=text_emb).sample
    eps_uncond = unet(z, t, encoder_hidden_states=uncond_emb).sample
    eps = eps_uncond + guidance_scale*(eps - eps_uncond)   # CFG
    z = scheduler.step(eps, t, z).prev_sample

image = vae.decode(z / vae.config.scaling_factor).sample   # 解码成图
```

## 面试追问链

- **Q：扩散模型为什么能生成图像？** → 学习从噪声逐步去噪的逆过程，从纯噪声采样出符合数据分布的图像。
- **Q：为什么用 latent 扩散？** → 像素空间计算量大，VAE 压缩到低维 latent 后去噪快得多、质量损失小。
- **Q：DDPM 和 DDIM 区别？** → DDPM 随机采样需上千步；DDIM 确定性采样可少步快速生成。
- **Q：CLIP 在文生图里的作用？** → 把文本编码成条件向量，经交叉注意力引导图像生成，实现图文对齐。
- **Q：CFG 的原理？** → 有条件与无条件预测外推，放大文本条件影响，提高提示遵循度。
- **Q：DiT 相比 U-Net 优势？** → Transformer 扩展性更好、易于规模化，成为新一代骨干（FLUX/Sora）。
- **Q：ControlNet 怎么实现可控？** → 冻结原 U-Net，加可训练副本接收空间条件（姿态/深度），精确控制生成结构。
- **Q：FID 和 CLIP Score 各衡量什么？** → FID 衡量生成图分布与真实分布距离（真实性/多样性），CLIP Score 衡量图文匹配度。

## 推荐学习资源

- [DDPM 论文](https://arxiv.org/abs/2006.11239)
- [Latent Diffusion 论文](https://arxiv.org/abs/2112.10752)
- [DiT 论文](https://arxiv.org/abs/2212.09748)
- [HuggingFace Diffusers 文档](https://huggingface.co/docs/diffusers)

## 关联技能点

→ `diffusion`（扩散原理）、`gan-vae`（VAE 压缩）、`omni`（多模态）、`t2v`（视频生成）、`lora`（风格微调）、`embedding`（CLIP 对齐）
