+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "归一化层"
skill_id = "norm"
level = "入门"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "BN/LN/RMSNorm、训练稳定性与分布对齐"
math = false
source = "sources/content/skills/norm.md"
+++

# 归一化层

> **等级**：入门 ｜ **子领域**：深度学习 ｜ **技能 ID**：`norm`

## 技能概述

BN/LN/RMSNorm、训练稳定性与分布对齐

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| LLMs/LLMs | 2-Layer normalization 篇.pdf | PDF |
| AI Basics/动手学深度学习 | batch-norm.md | MD |
| AI Basics/动手学深度学习 | batch-norm_origin.md | MD |
| Learning/LLMs | 2-Layer normalization 篇.pdf | PDF |
| Learning/LLMs | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| Learning/LLMs-Interview | 01-On Layer Normalization in the Transformer Architecture.pdf | PDF |
| PnC_Codes/PythonRobotics-master | normal_vector_estimation_main.rst | RST |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Learning, Vienna, Austria, PMLR 108, 2020.
- The Transformer (Vaswani et al.
- Layer normalization (Lei Ba et al.
- Pre-LN Transformer both theoretically and empirically.
- Zeiler, 2012; Duchi et al.
- Transformer layers (Vaswani et al.
- Residual connection (He et al.
- Multi-head(xi, [x1,.
- Transformer models.
- 宁静致远 2023年09月29日 12:37
- 1 Layer Norm 的计算公式写一下？
- 1 RMS Norm 的计算公式写一下？
- 2 RMS Norm 相比于 Layer Norm 有什么特点？
- RMS Norm 简化了 Layer Norm ，去除掉计算均值进行平移的部分。
- 对比LN，RMS Norm的计算速度更快。
- Deep Norm方法在执行Layer Norm之前，up-scale了残差连接 (alpha>1)；另外，在初始化阶段down-scale了模

## 学习路径

结合上表本地课程与论文实战，按「入门」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter5/第五章 动手搭建大模型.md`（sha `bf72347f83ce`）· 5.1.1 定义超参数

首先我们需要定义一些超参数，这些超参数包括模型的大小、层数、头数、词嵌入维度、隐藏层维度等等。这些超参数可以根据实际情况进行调整。

这里我们自定义一个`ModelConfig`类，来存储和记录我们的超参数，这里我们继承了`PretrainedConfig`类，这是`transformers`库中的参数类，我们可以通过继承这个类来方便的使用`transformers`库中的一些功能，也方便在后续导出Hugging Face模型。

```python
from transformers import PretrainedConfig

class ModelConfig(PretrainedConfig):
    model_type = "Tiny-K"
    def __init__(
            self,
            dim: int = 768, # 模型维度
            n_layers: int = 12, # Transformer的层数
            n_heads: int = 16, # 注意力机制的头数
            n_kv_heads: int = 8, # 键值头的数量
            vocab_size: int = 6144, # 词汇表大小
            hidden_dim: int = None, # 隐藏层维度
            multiple_of: int = 64,
            norm_eps: float = 1e-5, # 归一化层的eps
            max_seq_len: int = 512, # 最大序列长度
            dropout: float = 0.0, # dropout概率
            flash_attn: bool = True, # 是否使用Flash Attention
            **kwargs,
    ):
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.multiple_of = multiple_of
        self.norm_eps = norm_eps
        self.max_seq_len = max_seq_len
        self.dropout = dropout
        self.flash_attn = flash_attn
        super().__init__(**kwargs)
```

> 在以下代码中出现 `args` 时，即默认为以上 `ModelConfig` 参数配置。

我们来看一下其中的一些超参数的含义，比如`dim`是模型维度，`n_layers`是Transformer的层数，`n_heads`是注意力机制的头数，`vocab_size`是词汇表大小，`max_seq_len`是输入的最大序列长度等等。上面的代码中也对每一个参数做了详细的注释，在后面的代码

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter5/第五章 动手搭建大模型.md`（sha `bf72347f83ce`）· 5.1.5 LLaMA2 Decoder Layer

到这里，我们已经实现了`LLaMA2`模型的`Attention`模块和`MLP`模块，接下来我们就可以构建`LLaMA2`的`Decoder Layer`了。

```python
class DecoderLayer(nn.Module):
    def __init__(self, layer_id: int, args: ModelConfig):
        super().__init__()
        # 定义多头注意力的头数
        self.n_heads = args.n_heads
        # 定义输入维度
        self.dim = args.dim
        # 定义每个头的维度，等于输入维度除以头数
        self.head_dim = args.dim // args.n_heads
        # 定义LLaMA2Attention对象，用于进行多头注意力计算
        self.attention = Attention(args)
        # 定义LLaMAMLP对象，用于进行前馈神经网络计算
        self.feed_forward = MLP(
            dim=args.dim,
            hidden_dim=args.hidden_dim,
            multiple_of=args.multiple_of,
            dropout=args.dropout,
        )
        # 定义层的ID
        self.layer_id = layer_id
        # 定义注意力计算的归一化层
        self.attention_norm = RMSNorm(args.dim, eps=args.norm_eps)
        # 定义前馈神经网络计算的归一化层
        self.ffn_norm = RMSNorm(args.dim, eps=args.norm_eps)

    def forward(self, x, freqs_cos, freqs_sin):
        # 前向传播函数
        # 首先，输入x经过注意力归一化层，然后进行注意力计算，结果与输入x相加得到h
        # 然后，h经过前馈神经网络归一化层，然后进行前馈神经网络计算，结果与h相加得到输出
        h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        out = h + self.feed_forward.forward(self.ffn_norm(h))
        return out
```

`DecoderLayer`就是把我们上面完成的`Attention`模块和`MLP`模块组合在一起，实现了一个完整的`Transformer`模块。

同样大家可以使用下面的代码来对`DecoderLayer`模块进行测试，可以看到代码最终输出的形状为`torch.Size([1, 50, 768])`，与我们输入的形状一致，说明模块的实现是正确的。

```python
# 创建LLaMADecoderLayer实例
decoderlayer = DecoderLayer(0, 

### 来源：`AutoDrive/01-感知与融合/20230420-国内首个BEV感知全栈系列学习教程/7.国内首个BEV感知全栈系列学习教程/第2章、BEV感知算法基础模块讲解/009.BEV感知算法基础模块讲解PPT.pdf`（sha `0e621fe35b4c`）· 第5页

基础模块补充讲解：2D图像处理
 图像处理网络基本组成
➢ 卷积层和池化层
➢ 激活函数
 网络层数越深越好吗？
➢ 残差结构
➢ 归一化层
 BEV算法图像处理流程
➢ 多视角输入
➢ Backbone
➢ 多视角输出
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/35 4.3_LLaMA-Adapter-V1V2.pdf`（sha `1fb8edf6acad`）· 第15页

LLaMA-Adapter V2的原理
 可学习的参数：
➢ 可学习参数包括：
• LLaMA-Adapter中的learnable adaption prompts与门控因子
• 进一步解冻归一化层
• 修改预训练模型中的线性层linear layer
➢ 目的：LLaMA-Adapter V2指令跟随的能力显著提升
➢ 类似于零初始化注意力，将偏置和缩放因子分别初始化为0和1，以加强训练初期的稳定性
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/35 4.3_LLaMA-Adapter-V1V2.pdf`（sha `1fb8edf6acad`）· 第19页

 实验设置：
➢ 训练数据： 52K GPT4-LLM 单轮纯文本指令数据 + 567K COCO Caption 图文描述数据 + 80K ShareGPT纯文本对话数据
➢ 模型参数：
•  LLaMA-7B (32层transformer)，static adaption prompts insert last L = 31 layers
• 在第一层添加dynamic visual prompts
• 更新归一化层、线性层偏差和缩放参数
 语言指令跟随性能：
LLaMA-Adapter V2的性能对比
自动驾驶之心

