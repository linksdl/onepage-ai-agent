+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GAN 与 VAE"
skill_id = "gan-vae"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "GAN 与 VAE：对抗训练、变分下界与重参数化、隐空间结构，以及 AE/去噪 AE/稀疏 AE/VAE/GAN 的取舍与稳定性工程。"
math = false
+++

# GAN 与 VAE

> **等级**：进阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`gan-vae`

## 技能概述

生成模型要回答一个问题：能否学习数据分布，并从中采样出新样本？GAN 与 VAE 是两条经典路线。GAN 用生成器与判别器做对抗博弈，不显式建模似然，样本往往更锐利；VAE 用编码器-解码器学习隐变量分布，最大化变分下界，训练更稳定且可解释，但样本常更模糊。AE、去噪 AE、稀疏 AE 则构成自编码器家族，主要学习重构与紧凑表示，不一定能直接作为合格生成模型。

主线是：**重构表示（AE/DAE/Sparse AE）→ 概率隐变量（VAE）→ 对抗分布匹配（GAN）→ 稳定性与评测**。

```mermaid
flowchart LR
    subgraph GAN
        Z1[随机噪声 z] --> G[生成器 G]
        G --> X1[生成样本]
        X1 --> D[判别器 D]
        X0[真实样本] --> D
        D -->|真假概率| G
    end
    subgraph VAE
        X2[输入 x] --> E[编码器 q(z|x)]
        E --> Z2[隐变量 z]
        Z2 --> DEC[解码器 p(x|z)]
        DEC --> X3[重构 x']
    end
```

## 关键要点（联网核实）

- GAN 由 Goodfellow 等 2014 年提出，目标是求解 `min_G max_D V(D,G)`，判别器输出样本来自真实分布的概率。
- VAE 由 Kingma 与 Welling 2013 年提出，用编码器近似后验 `q(z|x)`，用重参数化技巧让采样过程可反向传播。
- GAN 不提供显式数据似然，评测常依赖 FID、IS、Precision/Recall 等样本分布指标；VAE 可给出 ELBO，但仍需关注重构质量与后验坍缩。
- WGAN/WGAN-GP、谱归一化、label smoothing、TTUR 等方法是常见的 GAN 稳定化手段。
- VAE 的 `β` 权重来自 β-VAE，用来权衡重构项与 KL 项；KL 过强可能导致后验坍缩，KL 过弱则隐结构不规整。

## GAN：对抗训练

GAN 的价值函数可写成：

`V(D,G) = E_{x~p_data}[log D(x)] + E_{z~p(z)}[log(1 - D(G(z)))]`

- 判别器 D 尽量把真实样本判为真、生成样本判为假；
- 生成器 G 尽量骗过 D，让 `D(G(z))` 接近 1；
- 理想均衡时，生成分布逼近真实分布，D 无法区分，输出约 0.5。

实践上，生成器常用非饱和目标 `max_G E[log D(G(z))]`，避免早期梯度过小。

## VAE：变分下界与隐空间

VAE 假设数据由隐变量生成：`z ~ p(z)`，`x ~ p(x|z)`。由于真实后验 `p(z|x)` 难算，用 `qφ(z|x)` 近似，并最大化 ELBO：

`ELBO = E_{q(z|x)}[log p(x|z)] - KL(q(z|x) || p(z))`

重参数化是训练关键：

`z = μ(x) + σ(x) ⊙ ε`，其中 `ε ~ N(0, I)`

这样随机采样仍可反向传播到 μ 和 σ。隐空间通常取标准正态先验，方便采样与插值；β-VAE 通过加大 KL 权重鼓励解耦表示。

## 自编码器家族对比

| 方法 | 学习目标 | 是否概率生成 | 隐空间特征 | 优点 | 局限 |
| --- | --- | --- | --- | --- | --- |
| AE | 最小化重构误差 | 否 | 紧凑但可能不连续 | 简单、适合降维 | 随机采样可能无意义 |
| 去噪 AE | 从加噪输入重构原输入 | 否 | 学到鲁棒特征 | 抗噪、表示稳定 | 仍需额外采样设计 |
| 稀疏 AE | 重构 + 稀疏约束 | 否 | 可解释、低激活 | 特征选择、可解释 | 生成能力有限 |
| VAE | ELBO：重构 + KL | 是 | 连续、接近先验 | 训练稳定、可采样 | 样本偏模糊、后验坍缩 |
| GAN | 对抗分布匹配 | 是，隐式 | 通常无显式后验 | 样本锐利 | 训练不稳定、模式坍缩 |
| WGAN-GP | Wasserstein 距离近似 | 是，隐式 | 依赖批评器 | 训练更稳 | 仍需调参与评测 |

## 工程要点

- **GAN 稳定化**：使用 WGAN-GP/谱归一化约束判别器 Lipschitz 性质；label smoothing 防止 D 过度自信；TTUR 让 D/G 用不同学习率；监控 D loss 与生成样本而不仅是单条曲线。
- **模式坍缩**：生成器只产出少数模式。可通过 minibatch discrimination、unrolled GAN、增大噪声输入、改进损失或数据增强缓解。
- **VAE 后验坍缩**：解码器忽略 z，KL 接近 0。可尝试 KL annealing、free bits、降低解码器容量、检查 β 是否过大。
- **VAE 样本模糊**：像素级 MSE 倾向平均多种可能输出。可用感知损失、重要性采样、离散隐变量、层级先验，或转向扩散/流匹配方法（见 `flow-match`）。
- **隐空间评估**：不只看重构误差，还要看插值连续性、属性可控性、下游任务可用性和采样多样性。
- **评测指标**：GAN 常用 FID/IS；VAE 还要看 ELBO、重构误差和 KL；生成图像系统需结合人工评审与任务指标（见 `eval-ml`）。
- **与后续生成模型关系**：GAN/VAE 是理解扩散模型、流匹配、自回归生成的地基；很多稳定化技巧与表示学习思想会迁移到 `dl-gen`、`t2i` 等方向。

## 面试追问链

1. **Q**：GAN 为什么训练不稳定？
   **A**：GAN 是双人博弈而非单目标优化，D 太强会让 G 梯度消失，D 太弱又无法提供有效信号；非凸目标可能出现震荡和模式坍缩。常用 WGAN-GP、谱归一化、label smoothing、TTUR 等手段稳定。

2. **Q**：VAE 的 ELBO 为什么能优化生成模型？
   **A**：对数似然 `log p(x)` 难以直接最大化，ELBO 是其可计算的下界。最大化 ELBO 等价于同时提高重构质量和让近似后验接近先验，从而得到可采样的生成模型。

3. **Q**：为什么 VAE 样本通常比 GAN 模糊？
   **A**：VAE 常使用像素级重构损失，优化上倾向预测条件分布的平均值；多个合理细节被平均后会变糊。GAN 通过对抗判别更关注样本是否“像真的”，因此细节更锐利但训练更不稳。

4. **Q**：AE 为什么不一定能当生成模型？
   **A**：AE 只学习重构，隐空间没有显式先验约束，可能不连续或存在空洞；从随机 z 解码时可能得到无意义样本。VAE 通过 KL 约束隐分布接近先验，使随机采样更有意义。

5. **Q**：后验坍缩是什么，怎么排查？
   **A**：解码器忽略隐变量、直接学习数据均值，导致 `q(z|x)` 接近先验、重构不依赖 z。可检查 KL 是否接近 0、z 插值是否无变化，并用 KL annealing、free bits 或调整模型容量缓解。

## 推荐学习资源

- [Generative Adversarial Nets (arXiv:1406.2661)](https://arxiv.org/abs/1406.2661)
- [Auto-Encoding Variational Bayes (arXiv:1312.6114)](https://arxiv.org/abs/1312.6114)
- [Improved Training of Wasserstein GANs (arXiv:1704.00028)](https://arxiv.org/abs/1704.00028)
- [β-VAE (arXiv:1802.04922)](https://arxiv.org/abs/1802.04922)
- [FID 指标论文 (arXiv:1706.08500)](https://arxiv.org/abs/1706.08500)

## 关联技能点

`dl-gen`（生成模型）、`flow-match`（流匹配）、`t2i`（文生图）、`video-underst`（视频理解）、`contrastive`（对比学习）、`eval-ml`（机器学习评测）、`dl-tensor`（张量与训练基础）。
