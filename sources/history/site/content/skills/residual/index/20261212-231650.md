+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "残差连接"
skill_id = "residual"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Skip Connection、Pre-Activation、DenseNet、梯度高速路"
math = false
source = "sources/content/skills/residual.md"
+++

# 残差连接

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`residual`

## 技能概述

Skip Connection、Pre-Activation、DenseNet、梯度高速路

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| Learning/LLMs-Interview | 05-ResiDual Transformer with Dual Residual Connections.pdf | PDF |
| LLMs/LLMs | 05-Transformer with Dual Residual.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2015 - Deep Residual Learning for Image Recognition.pdf | PDF |
| AI Basics/动手学深度学习 | He 等。 - 2016 - Identity Mappings in Deep Residual Networks.pdf | PDF |
| Learning/LLMs | 05-Transformer with Dual Residual.pdf | PDF |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Residual Networks-v2-answer.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | Residual Networks-v2.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Pre-LN together, and inherits their advantages while avoids their limitations.
- Transformer (Vaswani et al.
- Post-LN variant applies layer normalization (LN) operations after the output of each residual block.
- This variant is used in several prominent models such as BERT (Devlin et al.
- Therefore, the higher blocks will have little contribution to the model capacity.
- Figure 1: Overview of Post-LN, Pre-LN, and ResiDual.
- See Section 2 for more details.
- Adam (Kingma and Ba, 2014) optimizer.
- We will also discuss the shortcomings of each architecture.
- Gradient Vanish of Post-LN This Post-LN architecture is shown in Figure 1 (a).
- The fk can be a self-attention, cross-attention, or feed-forward with parameter wk.
- Finally, the output y is computed by y = xln N +1 = LN(xa N ).
- Intuitively, the xf k is normalized N −k times, so does the gradients of wk.
- Therefore, the gradients of lower blocks will be small.
- Similarly, the model output is y = LN(xa N +1) = LN(∑N k=1 xf k).
- Thus, Pre-LN do not have the gradient vanish issue.

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter2/第二章 Transformer架构.md`（sha `cca5dbbae859`）· 2.2.1 Seq2Seq 模型

Seq2Seq，即序列到序列，是一种经典 NLP 任务。具体而言，是指模型输入的是一个自然语言序列 $input = (x_1, x_2, x_3...x_n)$ ，输出的是一个可能不等长的自然语言序列 $output = (y_1, y_2, y_3...y_m)$ 。事实上，Seq2Seq 是 NLP 最经典的任务，几乎所有的 NLP 任务都可以视为 Seq2Seq 任务。例如文本分类任务，可以视为输出长度为 1 的目标序列（如在上式中 $m$ = 1）；词性标注任务，可以视为输出与输入序列等长的目标序列（如在上式中 $m$ = $n$ ）。

机器翻译任务即是一个经典的 Seq2Seq 任务，例如，我们的输入可能是“今天天气真好”，输出是“Today is a good day.”。Transformer 是一个经典的 Seq2Seq 模型，即模型的输入为文本序列，输出为另一个文本序列。事实上，Transformer 一开始正是应用在机器翻译任务上的。

对于 Seq2Seq 任务，一般的思路是对自然语言序列进行编码再解码。所谓编码，就是将输入的自然语言序列通过隐藏层编码成能够表征语义的向量（或矩阵），可以简单理解为更复杂的词向量表示。而解码，就是对输入的自然语言序列编码得到的向量或矩阵通过隐藏层输出，再解码成对应的自然语言目标序列。通过编码再解码，就可以实现 Seq2Seq 任务。

Transformer 中的 Encoder，就是用于上述的编码过程；Decoder 则用于上述的解码过程。Transformer 结构，如图2.5所示：

<div align="center">
  <p>图2.5 编码器-解码器结构</p>
</div>

Transformer 由 Encoder 和 Decoder 组成，每一个 Encoder（Decoder）又由 6个 Encoder（Decoder）Layer 组成。输入源序列会进入 Encoder 进行编码，到 Encoder Layer 的最顶层再将编码结果输出给 Decoder Layer 的每一层，通过 Decoder 解码后就可以得到输出目标序列了。

接下来，我们将首先介绍 Encoder 和 Decoder 内部传统神经网络的经典结构——前馈神经网络（FNN）、层归一化（Layer Norm）和残差连接（Residual Connection），然后进一步分析 Encoder 和 Decoder 的内部结构。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第13章 实例分割/.ipynb_checkpoints/13-instance-segmentation-checkpoint.ipynb`（sha `ba9b5e9703ac`）· 13-instance-segmentation-checkpoint

```python
class FPN(nn.Module):
    '''
    FPN需要初始化一个list，代表ResNet每一个阶段的Bottleneck的数量
    '''

    def __init__(self, layers):
        super(FPN, self).__init__()
        # 构建C1
        self.inplanes = 64
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # 自下而上搭建C2、C3、C4、C5
        self.layer1 = self._make_layer(64, layers[0])
        self.layer2 = self._make_layer(128, layers[1], 2) # c2->c3第一个bottleneck的stride=2
        self.layer3 = self._make_layer(256, layers[2], 2) # c3->c4第一个bottleneck的stride=2
        self.layer4 = self._make_layer(512, layers[3], 2) # c4->c5第一个bottleneck的stride=2

        # 对C5减少通道，得到P5
        self.toplayer = nn.Conv2d(2048, 256, 1, 1, 0)  # 1*1卷积

        # 横向连接，保证每一层通道数一致
        self.latlayer1 = nn.Conv2d(1024, 256, 1, 1, 0)
        self.latlayer2 = nn.Conv2d(512, 256, 1, 1, 0)
        self.latlayer3 = nn.Conv2d(256, 256, 1, 1, 0)

        # 平滑处理 3*3卷积
        self.smooth = nn.Conv2d(256, 256, 3, 1, 1)

    # 构建C2到C5
    def _make_layer(self, planes, blocks, stride=1, downsample = None):
        # 残差连接前，需保证尺寸及通道数相同
        if stride != 1 or self.inplanes != Bottleneck.expansion * planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, Bottleneck.expansion * planes, 1, stride, bias=False),
      

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程/自动驾驶VLA课程-Sec3_2_TS-VLM.pdf`（sha `c8a6fb0c5c34`）· 第10页

方法
www.zdjszx.com
 TS-VLM 图像编码器架构
1. 核心架构：基于MobileViTv2轻量化视觉骨干网络
2. 特征提取流程：
• 输入图像 → 卷积层降采样
• 多组MobileViTv2块（含深度可分离卷积+残差连接）
• MobileViTv2注意力块（全局依赖建模）
3. 输出：通过全局池化+线性投影生成视觉嵌入向量

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter2/第二章 Transformer架构.md`（sha `cca5dbbae859`）· 2.2.4 残差连接

由于 Transformer 模型结构较复杂、层数较深，​为了避免模型退化，Transformer 采用了残差连接的思想来连接每一个子层。残差连接，即下一层的输入不仅是上一层的输出，还包括上一层的输入。残差连接允许最底层信息直接传到最高层，让高层专注于残差的学习。

​例如，在 Encoder 中，在第一个子层，输入会先进行层归一化（Layer Norm），然后进入多头自注意力层，其输出会与原输入相加。在第二个子层也是一样。即：

$$
x = x + MultiHeadSelfAttention(LayerNorm(x))
$$

$$
output = x + FNN(LayerNorm(x))
$$

我们在代码实现中，通过在层的 forward 计算中加上原值来实现残差连接：

```python
# 注意力计算
h = x + self.attention.forward(self.attention_norm(x))
# 经过前馈神经网络
out = h + self.feed_forward.forward(self.fnn_norm(h))
```

在上文代码中，self.attention_norm 和 self.fnn_norm 都是 LayerNorm 层，self.attn 是注意力层，而 self.feed_forward 是前馈神经网络。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter3/第三章 预训练语言模型.md`（sha `3054a6d2b760`）· （2）模型架构——Encoder Only

BERT 的模型架构是取了 Transformer 的 Encoder 部分堆叠而成，其主要结构如图3.1所示：

<div align="center">
  <p>图3.1 BERT 模型结构</p>
</div>

BERT 是针对于 NLU 任务打造的预训练模型，其输入一般是文本序列，而输出一般是 Label，例如情感分类的积极、消极 Label。但是，正如 Transformer 是一个 Seq2Seq 模型，使用 Encoder 堆叠而成的 BERT 本质上也是一个 Seq2Seq 模型，只是没有加入对特定任务的 Decoder，因此，为适配各种 NLU 任务，在模型的最顶层加入了一个分类头 prediction_heads，用于将多维度的隐藏状态通过线性层转换到分类维度（例如，如果一共有两个类别，prediction_heads 输出的就是两维向量）。

模型整体既是由 Embedding、Encoder 加上 prediction_heads 组成：

<div align="center">
  <p>图3.2 BERT 模型简略结构</p>
</div>

输入的文本序列会首先通过 tokenizer（分词器） 转化成 input_ids（基本每一个模型在 tokenizer 的操作都类似，可以参考 Transformer 的 tokenizer 机制，后文不再赘述），然后进入 Embedding 层转化为特定维度的 hidden_states，再经过 Encoder 块。Encoder 块中是堆叠起来的 N 层 Encoder Layer，BERT 有两种规模的模型，分别是 base 版本（12层 Encoder Layer，768 的隐藏层维度，总参数量 110M），large 版本（24层 Encoder Layer，1024 的隐藏层维度，总参数量 340M）。通过Encoder 编码之后的最顶层 hidden_states 最后经过 prediction_heads 就得到了最后的类别概率，经过 Softmax 计算就可以计算出模型预测的类别。

> BERT 采用 WordPiece 作为分词方法。WordPiece 是一种基于统计的子词切分算法，其核心在于将单词拆解为子词（例如，"playing" -> ["play", "##ing"]）。其合并操作的依据是最大化语言模型的似然度。对于中文等非空格分隔的语言，通常将单个汉字作为原子分词单位（token）处理。

prediction_heads 其实就是线性层加上激活函数，一般而言，最后一个线性层的输出维度和任务的类别数相等，如图3.3所示：

<div align="center">
  <p>图3.3 prediction_heads 结构</p>
</div>

而每一层 Encoder Layer 都是和 Transformer 中的 Encoder Layer 结构类似的层，如图3.4所示：

<div align="center">
  <p>图3.4 Encoder Layer 结构</p>
</div>

如图3.5所示，已经通过 Embedding 层映射的 hidden_states 进入核心的 attention 机制，然后通过残差连接的机制和原输入相加，再经过一层 Intermediate 层得到最终输出。Intermediate 层是 BERT 的特殊称呼，其实就是一个线性层加上激活函数：

<div align="center">
 

