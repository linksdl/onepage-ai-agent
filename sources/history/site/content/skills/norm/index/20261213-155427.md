+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "归一化层"
skill_id = "norm"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 14:07"
version = 2
description = "归一化层：把中间激活的尺度稳住，让深层网络可训练。含 BatchNorm/LayerNorm/RMSNorm 的统计维度差异与公式、为什么 LLM 不用 BN、RMSNorm 去掉中心化的直觉、Pre-Norm vs Post-Norm 的梯度流、PyTorch 实现与常见面试追问。"
math = true
+++

# 归一化层

> **等级**：入门 ｜ **子领域**：深度学习 ｜ **技能 ID**：`norm`

## 技能概述

归一化层（Normalization）的作用是把网络中间层的激活值拉回一个稳定、可控的尺度范围，让优化更平滑、深层网络更容易训练。各类归一化方法的**核心区别只有一个——在哪个维度上计算均值和方差**。

一句话记住：**BN 沿 batch 维统计、LN 沿特征维统计、RMSNorm 只算均方根不做中心化**。

```mermaid
flowchart TD
  A[归一化层] --> B[BatchNorm<br/>CNN 时代主流<br/>跨样本同一特征]
  A --> C[LayerNorm<br/>Transformer 标配<br/>单样本内特征维]
  C --> D[RMSNorm<br/>现代 LLM 主流<br/>去均值只缩放]
  C --> E[Pre-Norm / Post-Norm<br/>归一化放在残差的哪一侧]
```

## BatchNorm：跨样本统计

BatchNorm（BN）在**一个小批量的同一特征通道上**计算均值和方差，对每个输入做标准化，再用可学习参数 $\gamma$（缩放）和 $\beta$（平移）恢复表达能力：

$$
\mathrm{BN}(\mathbf{x}) = \boldsymbol{\gamma} \odot \frac{\mathbf{x} - \hat{\boldsymbol{\mu}}_\mathcal{B}}{\hat{\boldsymbol{\sigma}}_\mathcal{B}} + \boldsymbol{\beta}
$$

**BN 插在哪**：放在仿射变换与激活函数**之间**——$\mathbf{h}=\phi(\mathrm{BN}(\mathbf{W}\mathbf{x}+\mathbf{b}))$。两种层的统计粒度不同：

- **全连接层**：在小批量的同一特征维上算均值方差。
- **卷积层**：对每个输出通道**单独**算，在 $m$ 个样本 × $p\times q$ 个空间位置（共 $m\cdot p\cdot q$ 个元素）上聚合，每通道有自己的标量 $\gamma,\beta$。

BN 有几个关键特性：

- **依赖足够大的 batch**：batch=1 时减完均值全变成 0，学不到东西；中等 batch（约 50–100）效果最好。
- **训练与推理不一致**：训练时用当前 batch 统计量（含噪声），推理时用移动平均累积的 running stats 以求确定输出——这也是它的一大隐患。和 dropout 一样，BN 在训练/预测两种模式下计算不同。
- **有正则化副作用**：batch 统计的噪声反而带来轻微正则，减少对 dropout 的依赖。

BN 论文把它有效的原理归结为减少"内部协变量偏移"（internal covariate shift），但这个解释后来广受争议——该现象与严格定义的协变量偏移不同，且并未真正解释 BN 为何有效。这个"炼金术 vs 科学"的公案是面试加分素材。

## LayerNorm：单样本内统计

LayerNorm（LN）对每个样本的**特征维度**独立归一化，不依赖 batch，天然适合序列模型：

$$
\text{LayerNorm}(x) = \gamma \cdot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,\quad
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i,\ \sigma^2 = \frac{1}{d}\sum_{i=1}^{d}(x_i-\mu)^2
$$

对输入 `[batch, seq, hidden]`，LN 在最后一维 `hidden` 上算统计量（`x.mean(dim=-1)`），每个 token 各自独立。**训练与推理行为一致**，不受 batch 大小、序列长度变化影响——这正是 Transformer 选择它的原因。

一个代码细节：PyTorch 的 `var()` 默认无偏估计（除以 $n-1$），而 LN 原论文用的是有偏估计（除以 $n$）。要复现官方 `nn.LayerNorm`，必须写 `unbiased=False`。

## RMSNorm：去掉中心化的轻量版

RMSNorm 是 LN 的简化版：**去掉减均值的中心化步骤，只按均方根缩放**：

$$
\text{RMSNorm}(x) = \gamma \cdot \frac{x}{\text{RMS}(x) + \epsilon},\quad
\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2}
$$

直觉上，RMSNorm 把向量投影到单位球面再缩放，**只调整模长、保留方向**。实验发现 LN 的中心化对模型性能贡献不大、缩放才是关键，所以去掉它能省一次均值计算、少一组 bias 参数，速度约快 10–15%，且更易于算子融合。LLaMA、Mistral、DeepSeek 等现代 LLM 都用 RMSNorm。

三种归一化的对比一眼看清：

| 对比项 | BatchNorm | LayerNorm | RMSNorm |
| --- | --- | --- | --- |
| 统计维度 | batch 维（跨样本同特征） | 特征维（单样本内） | 特征维（单样本内） |
| 是否算均值 | 是 | 是 | **否** |
| 尺度统计量 | 方差 | 方差 | 均方根 |
| 依赖 batch | 是 | 否 | 否 |
| 训练/推理一致 | 否（running stats） | 是 | 是 |
| 典型应用 | CNN | Transformer/BERT | 现代 LLM（LLaMA 等） |

**为什么 LLM 不用 BatchNorm？** 三条：① 序列长度可变，BN 难处理；② LLM 常用小 batch，BN 统计量方差大、不稳定；③ 训练/推理统计不一致，带来偏差。

## Pre-Norm vs Post-Norm：位置决定梯度流

归一化放在残差连接的哪一侧，直接影响深层网络能否稳定训练：

```mermaid
flowchart LR
  subgraph POST[Post-Norm 原始 Transformer]
    direction TB
    P1[x] --> P2[Sublayer]
    P2 --> P3((+))
    P1 --> P3
    P3 --> P4[LayerNorm]
    P4 --> P5[输出]
  end
  subgraph PRE[Pre-Norm 现代 LLM]
    direction TB
    Q1[x] --> Q2[LayerNorm]
    Q2 --> Q3[Sublayer]
    Q3 --> Q4((+))
    Q1 --> Q4
    Q4 --> Q5[输出]
  end
  style P4 fill:#f9d976
  style Q2 fill:#9ae6b4
```

- **Post-Norm**：$x = \text{LayerNorm}(x + \text{Sublayer}(x))$，Norm 在残差之外。梯度回传要经过 LayerNorm，输出层附近梯度大、底层梯度小，**训练不稳定、需要 warmup**。
- **Pre-Norm**：$x = x + \text{Sublayer}(\text{LayerNorm}(x))$，Norm 在残差之内。残差主干有一条**恒等直通路径**，梯度能直接回传，训练更稳定、可用更大学习率、能堆更深——GPT、LLaMA、Qwen 等现代大模型普遍采用。

记忆口诀：**Pre-Norm 是"先归一化再进子层"，Post-Norm 是"出子层再归一化"**。Pre-Norm 的代价是最终输出前通常还要补一个额外 Norm，理论上表达能力略弱，但实践中影响可忽略。

## PyTorch 实现

RMSNorm 的核心实现只需几行，生产代码常用 `rsqrt` 避免两次开方，并在 FP32 下算方差保证混合精度稳定：

```python
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # 只有缩放，无 bias

    def forward(self, x):
        dtype = x.dtype
        x = x.float()                                  # FP32 下算更稳
        rms_inv = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * rms_inv * self.weight).to(dtype)
```

一个常见错误是 `mean()` 不指定维度——必须对最后一维（`dim=-1`）求统计量，否则会把整个张量混在一起归一化。

## 常见陷阱与面试追问链

- **一句话区分**：BN 跨样本、LN 跨特征、RMSNorm 跨特征但不减均值；Pre/Post 决定 Norm 在残差的哪一侧，与"怎么归一化"是正交的两个问题。
- **why LLM no BN**：序列变长、小 batch 不稳、训推不一致。
- **追问链**：归一化解决什么（稳定激活尺度）→ BN 原理与缺陷 → LN 为何适合 Transformer → RMSNorm 快在哪（去均值、少参数、易融合）→ Pre-Norm 梯度为何稳（残差恒等路径）。
- **Q：BN 插在网络什么位置？CNN 里怎么统计？** → 放在仿射/卷积之后、激活之前（$h=\phi(BN(Wx+b))$）；卷积里按输出通道各自统计，聚合 batch×高×宽（$m\cdot p\cdot q$）个元素，每通道独立的 $\gamma,\beta$。
- **Q：BN 训练和推理为何不同？** → 训练用当前 batch 均值方差（带噪声，也带来正则），推理用移动平均的 running stats，保证单样本预测输出确定。
- **概念辨析**：RMSNorm 不一定在所有任务都优于 LN；Pre-RMSNorm 只是"经过充分验证的默认起点"，不能替代合理的初始化、学习率、warmup 和数值精度控制。
- **代码追问**：`var(unbiased=False)` 才能对齐 PyTorch 官方 LN；`mean` 要指定 `dim=-1`。

## 推荐学习资源

- [Layer Normalization 论文](https://arxiv.org/abs/1607.06450)
- [RMSNorm 论文](https://arxiv.org/abs/1910.07467)
- [On Layer Normalization in the Transformer Architecture（Pre-LN 分析）](https://arxiv.org/abs/2002.04745)
- [动手学深度学习：批量归一化](https://zh.d2l.ai/chapter_convolutional-modern/batch-norm.html)

## 关联技能点

→ `dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`
