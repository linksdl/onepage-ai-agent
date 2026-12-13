+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "生成模型数学"
skill_id = "dl-gen"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "生成模型数学：ELBO 推导、重参数化、GAN 博弈、Flow Matching、扩散过程与 Score Matching、自回归 vs 扩散范式对比，含面试追问链。"
math = false
+++

# 生成模型数学

> **等级**：高阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-gen`

## 技能概述

生成模型要学数据分布 $p_{data}(x)$ 并能采样新样本。几大范式的数学核心：**VAE** 用变分推断最大化 ELBO + 重参数化技巧；**GAN** 是生成器与判别器的极小极大博弈；**Flow** 用可逆变换把简单分布变成复杂分布（Flow Matching 是高效训练法）；**扩散模型** 通过逐步加噪再学反向去噪（与 Score Matching 等价）；**自回归** 把联合分布分解为条件概率连乘。理解它们的推导、优劣与联系，是掌握 `t2i`、`t2v`、`dp`、`diffusion-rl` 的数学基础（见 `ad-proc`、`dl-tensor`）。

主线：**VAE/ELBO → GAN → Normalizing Flow/Flow Matching → 扩散/Score Matching → 自回归 vs 扩散**。

```mermaid
flowchart TD
    A[学数据分布 p_data] --> B[VAE: ELBO + 重参数化]
    A --> C[GAN: 极小极大博弈]
    A --> D[Flow: 可逆变换 + Flow Matching]
    A --> E[扩散: 加噪/去噪 + Score Matching]
    A --> F[自回归: 条件概率连乘]
    B & C & D & E & F --> G[采样新样本]
```

## VAE 与 ELBO

VAE 引入潜变量 $z$，最大化对数似然的下界：

$$\log p_\theta(x)\ \ge\ \mathbb{E}_{q_\phi(z|x)}\left[\log p_\theta(x|z)\right]-\mathrm{KL}\big(q_\phi(z|x)\,\|\,p(z)\big)$$

- **ELBO** = 重构项 - KL 正则；
- **重参数化技巧**：$z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon,\ \epsilon\sim\mathcal{N}(0,I)$，把随机采样变成可微计算，使梯度能回传到编码器；
- 局限：生成偏模糊（KL 过强 + 高斯假设）。

## GAN

生成器 $G$ 与判别器 $D$ 博弈：

$$\min_G\max_D\ \mathbb{E}_{x\sim p_{data}}[\log D(x)]+\mathbb{E}_{z\sim p(z)}[\log(1-D(G(z)))]$$

- 理想均衡：$G$ 生成分布 = 真实分布，$D$ 分不清（输出 0.5）；
- 优点：生成清晰、无需显式似然；缺点：训练不稳定（模式坍塌、梯度消失）。

## Flow 与 Flow Matching

- **Normalizing Flow**：用一系列**可逆且雅可比易算**的变换 $f$ 把简单先验变成数据分布，似然可精确计算：$p(x)=p(z)|\det \frac{\partial f^{-1}}{\partial x}|$；
- **Flow Matching**：不再直接最大化似然，而是直接回归一个把噪声"流"向数据的**连续向量场**（常沿最优传输路径），训练稳定、生成快（少步采样），是扩散的高效替代（见 `t2v`、`dp`）。

## 扩散与 Score Matching

- **前向加噪**：$x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon$，逐渐变成高斯噪声；
- **反向去噪**：训练网络预测噪声 $\epsilon_\theta(x_t,t)$（等价于估计 score $\nabla_x\log p_t(x)$），采样时从噪声逐步去噪回数据（DDPM/DDIM，见 `dp`、`dl-num`）；
- **Score Matching**：直接学 score 函数（对数密度梯度），与扩散的去噪目标等价（通过 Tweedie 公式联系）；
- **优势**：训练稳定、覆盖多模态、生成质量高；**劣势**：采样需多步（慢），可用蒸馏/一致性模型加速（见 `distill`）。

## 自回归 vs 扩散

| 维度 | 自回归 | 扩散 |
| --- | --- | --- |
| 分解 | $p(x)=\prod_t p(x_t|x_{<t})$ | 逐步去噪的潜过程 |
| 采样 | 顺序逐 token/像素 | 并行多步去噪 |
| 适用 | 文本、token 序列 | 图像、视频、连续信号 |
| 优势 | 建模离散序列自然 | 多模态、并行生成 |

文本因离散性多用自回归（见 `decode-strategy`），图像/视频/连续动作（见 `dp`）多用扩散，也有二者结合（自回归 + 扩散头）。

## 面试追问链

1. **Q**：ELBO 是什么，VAE 为什么优化它？
   **A**：ELBO 是对数似然 $\log p(x)$ 的下界。因边缘化潜变量 $p(x)=\int p(x|z)p(z)dz$ 难算，VAE 用变分后验 $q(z|x)$ 近似并优化 ELBO（重构 - KL），间接最大化似然。
2. **Q**：重参数化技巧解决什么问题？
   **A**：从 $q(z|x)$ 采样是不可微的随机操作，阻断梯度。重参数化写成 $z=\mu+\sigma\epsilon$ 把随机性移到与参数无关的 $\epsilon$，使采样对 $\mu,\sigma$ 可微，能反向传播训练编码器。
3. **Q**：扩散模型和 Score Matching 的关系？
   **A**：扩散训练网络预测噪声，等价于估计扰动分布的 score（$\nabla_x\log p_t(x)$，由 Tweedie 公式联系）；采样是从噪声沿 score 反向走（郎之万动力学/反向 SDE/ODE），二者是同一过程的不同视角。
4. **Q**：Flow Matching 相对扩散的优势？
   **A**：Flow Matching 直接回归连接噪声与数据的向量场（常沿最优传输路径），训练更稳定，且采样路径更直、步数更少（生成更快），不像扩散要遵循特定的加噪 schedule 多步去噪。

## 推荐学习资源

- [VAE 论文 (arXiv:1312.6114)](https://arxiv.org/abs/1312.6114)
- [GAN 论文 (arXiv:1406.2661)](https://arxiv.org/abs/1406.2661)
- [DDPM 论文 (arXiv:2006.11239)](https://arxiv.org/abs/2006.11239)
- [Flow Matching 论文 (arXiv:2210.02747)](https://arxiv.org/abs/2210.02747)
- [Score Matching 综述 (arXiv:2011.13456)](https://arxiv.org/abs/2011.13456)

## 关联技能点

`dp`（Diffusion Policy）、`diffusion-rl`（扩散策略 RL 微调）、`t2i`（文生图）、`t2v`（视频生成）、`dl-num`（数值方法）、`dl-tensor`（张量运算）、`ad-proc`（概率与随机过程）、`distill`（知识蒸馏）。
