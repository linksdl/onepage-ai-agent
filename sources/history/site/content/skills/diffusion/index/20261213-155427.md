+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "扩散模型"
skill_id = "diffusion"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "扩散模型：先系统性加噪再学反向去噪，从纯噪声一步步生成数据。含 DDPM 前向闭式解与反向建模、预测噪声的简化损失、DDIM 加速采样、Latent Diffusion 与 DiT、噪声调度与工程要点。"
math = true
+++

# 扩散模型

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`diffusion`

## 技能概述

扩散模型（Diffusion Model）是一类强大的生成模型，也是 Sora、DALL·E、Stable Diffusion 等系统的底层引擎。它的思路反直觉却优雅：**先把真实图像一点点加噪直到变成纯高斯噪声（前向过程，固定无需学习），再训练一个网络把这个过程反过来，从噪声一步步去噪重建出图像（反向过程，需要学习）**。

生成新样本时，只需从纯噪声出发，沿学到的反向过程倒着走一遍，就得到一张全新的图像。

一句话记住扩散模型：**把"一步生成"拆成无数个"只去掉一点噪声"的简单小问题**。

核心洞察是：前向加噪是已知的、无需学习；难的是反向去噪，而每一步噪声很小时，反向分布近似高斯，可以用神经网络拟合——这就是整套方法能成立的关键。

## 前向过程：把图像变成噪声

前向过程是一条固定的马尔可夫链：从真实图像 $x_0$ 出发，在 $T$ 步里逐步加高斯噪声。每一步把上一状态稍微缩小、再加一点噪声：

$$
q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\ \sqrt{1-\beta_t}\,x_{t-1},\ \beta_t \mathbf{I}\right)
$$

其中 $\beta_t$ 是预设的噪声调度（noise schedule），从很小逐渐变大。高斯相加仍是高斯，因此有个**关键技巧——可以跳过中间步，直接从 $x_0$ 算出任意时刻的 $x_t$**：

$$
x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon,\quad \epsilon\sim\mathcal{N}(0,\mathbf{I})
$$

其中 $\alpha_t = 1-\beta_t$，$\bar\alpha_t = \prod_{s=1}^{t}\alpha_s$ 是累乘系数，随 $t$ 单调递减到接近 0（此时 $x_t$ 趋于纯噪声）。

这个闭式解是扩散模型训练高效的关键：**训练时随机采样一个 $t$，一步就能构造出 $x_t$，不必真的逐步模拟 $T$ 次加噪**。缩放系数 $\sqrt{1-\beta_t}$ 保证方差不发散（variance preserving）。

## 反向过程：把噪声变回图像

真实的反向分布 $q(x_{t-1}\mid x_t)$ 无法直接计算，但每步噪声很小时它近似高斯，于是用一个网络输出高斯均值（和方差）来近似：

$$
p_\theta(x_{t-1}\mid x_t) = \mathcal{N}\!\left(x_{t-1};\ \mu_\theta(x_t, t),\ \Sigma_\theta(x_t, t)\right)
$$

一个重要事实：在**已知 $x_0$ 的条件下**，反向后验 $q(x_{t-1}\mid x_t, x_0)$ 是可以解析算出的高斯分布。训练就是让网络去拟合这个后验。DDPM 把方差固定（取 $\beta_t$ 或其变体），只学均值，大幅简化了训练。

```mermaid
flowchart LR
  X0[真实图像 x0] -->|逐步加噪 q| XT[纯噪声 xT]
  XT -->|网络逐步去噪 pθ| GEN[生成图像]
  X0 -.前向固定 无需学习.-> XT
  GEN -.反向学习.-> X0
```

## 训练目标：为什么只预测噪声

理论目标是最大化似然的变分下界（ELBO），但化简后可以变成一个极其简洁的回归任务：**给加噪后的图像 $x_t$ 和时间步 $t$，让网络预测当初加进去的噪声 $\epsilon$**，用 MSE 训练：

$$
\mathcal{L} = \mathbb{E}_{t,\,x_0,\,\epsilon}\left[\|\epsilon - \epsilon_\theta(x_t, t)\|^2\right]
$$

为什么预测噪声效果这么好？它与"去噪得分匹配"（denoising score matching）有深刻联系；直接预测噪声比预测均值或原始图像更稳定、更易优化。网络通常用 U-Net 架构，并用**时间嵌入**（正弦位置编码把时间步 $t$ 映射成向量）注入时间信息。

## DDIM 与加速采样

DDPM 的反向过程要一步步走完 $T$（常 1000 步）才能生成一张图，很慢。DDIM 提出了**非马尔可夫**的采样方式：可以跳过大量时间步，用远少于训练步数（如 20–50 步）就完成采样，速度提升一个数量级，且生成过程是确定性的（给定相同噪声得到相同结果）。这是采样加速的核心思路，也是后续蒸馏方法（如 consistency model、蒸馏到少步）的起点。

## 从像素空间到潜空间：LDM 与 DiT

- **Latent Diffusion（潜扩散，Stable Diffusion 的核心）**：不在高分辨率像素空间做扩散（太贵），而是先用 VAE 把图像压缩到低维潜空间，在潜空间里做扩散，最后用 VAE 解码回图像。大幅降低计算成本，让消费级显卡跑文生图成为可能。
- **DiT（Diffusion Transformer）**：把 U-Net 骨干换成 Transformer，验证了扩散模型的骨干也可以规模化 scaling，是 Sora 等视频生成模型的技术基础。
- **条件生成**：通过 cross-attention 或 classifier-free guidance（无分类器引导）注入文本等条件，实现文生图/图生图——引导强度越大越贴合条件，但多样性下降。

## 常见陷阱与面试追问链

- **前向 vs 反向**：前向固定无需学习、有闭式解；反向才需要网络学习。
- **必写公式**：前向闭式 $x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$；简化损失 $\|\epsilon-\epsilon_\theta\|^2$。
- **追问链**：扩散模型做什么（加噪+去噪）→ 前向为何能跳步（高斯叠加 + 闭式解）→ 反向怎么建模（近似高斯、拟合后验）→ 为什么预测噪声（稳定、等价得分匹配）→ 为什么慢 / 怎么加速（DDIM 跳步、潜空间、蒸馏）。
- **概念辨析**：DDPM 采样是随机马尔可夫链、步数多；DDIM 可跳步、确定性；LDM 在潜空间做扩散省算力。
- **工程要点**：噪声调度影响生成质量；时间嵌入必不可少；classifier-free guidance 权衡条件贴合度与多样性。

## 推荐学习资源

- [DDPM 论文：Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239)
- [DDIM 论文：Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02507)
- [Latent Diffusion 论文（Stable Diffusion）](https://arxiv.org/abs/2112.10752)
- [DiT 论文：Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)

## 关联技能点

→ `dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
