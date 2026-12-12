+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Transformer"
skill_id = "transformer"
level = "基础"
status = "planned"
date = "2026-11-26"
updated = "2026-11-26"
version = 1
description = "Transformer 与 Attention 系统学习指南：架构组件、完整架构、预训练微调范式、架构变体全景、高效训练推理、长上下文与 Attention 机制专题"
math = true
source = "sources/content/skills/transformer.md"
+++

# Transformer 与 Attention：从入门到深入

**本文定位**：系统覆盖 Transformer 架构与 Attention 机制的完整学习指南，从基础概念到前沿进展，面向深度学习学习者与研究者。内容分为三大模块——入门篇、深入篇、Attention 机制专题，并附学习资源与路径建议。站内关联技能点：`tf-attention`（注意力机制专题）、`tf-pos`（位置编码）、`norm`（归一化）、`tokenization`（分词）、`lm-objective`（预训练目标）、`decode-strategy`（解码策略）。

## 1. 主题简介

Transformer 是 2017 年由 Google 团队在论文 *Attention Is All You Need*（Vaswani et al.）中提出的序列建模架构。它完全基于自注意力机制（Self-Attention），摒弃了传统 RNN/LSTM 的循环结构，实现了真正的并行计算与长距离依赖建模。

Transformer 的意义远超 NLP 领域——它已成为计算机视觉（ViT）、语音识别（Whisper）、多模态学习（CLIP / GPT-4V）、具身智能（RT-2 / OpenVLA）、蛋白质结构预测（AlphaFold2）等众多领域的基础架构。理解 Transformer 和 Attention 机制，是进入现代深度学习研究的必经之路。

前置知识建议：线性代数（矩阵运算、特征分解）、概率论（贝叶斯基础）、Python 与 PyTorch 基础编程，可先参考站内技能库「数学基础」「编程语言」子领域与 `pytorch` 技能文档。

## 2. 第一部分：入门篇

### 2.1 Transformer 概述

#### 2.1.1 什么是 Transformer

Transformer 是一种基于注意力机制的编码器-解码器架构，其核心创新在于用 Self-Attention 替代了 RNN 的逐步传递信息方式。每个位置的 token 可以直接与序列中所有其他位置交互，计算复杂度从 O(n) 的路径长度降为 O(1)。

#### 2.1.2 为什么需要 Transformer

- RNN 的瓶颈：序列计算无法并行，长序列训练极慢；长距离依赖信息在逐步传递中衰减
- LSTM/GRU 的局限：虽然通过门控机制缓解了梯度消失，但仍未根本解决长距离依赖问题，且无法并行
- CNN 的不足：局部感受野限制了全局建模能力，需要堆叠多层才能捕获远距离关系
- Transformer 的优势：全连接的注意力图实现全局信息交互；并行计算大幅提升训练效率；位置编码保留序列顺序信息

#### 2.1.3 历史脉络

| 阶段 | 代表工作 | 关键贡献 |
| --- | --- | --- |
| Seq2Seq 时代 | Sutskever et al. 2014 | 编码器-解码器框架，奠定序列到序列任务范式 |
| Attention 引入 | Bahdanau et al. 2015 | 加性注意力机制，让解码器动态关注编码器不同位置 |
| Self-Attention | Cheng et al. 2016 | 序列内部自注意力，捕获内部依赖关系 |
| Transformer 诞生 | Vaswani et al. 2017 | 纯注意力架构，机器翻译 SOTA，开启新时代 |
| 预训练革命 | BERT 2018 / GPT 2018 | 大规模预训练 + 微调范式，NLP 全面突破 |
| 大模型时代 | GPT-3/4, LLaMA, Qwen | 规模定律验证，涌现能力，通用智能基座 |

#### 2.1.4 应用场景总览

- 自然语言处理：机器翻译、文本生成、问答、摘要、情感分析、代码生成
- 计算机视觉：图像分类（ViT）、目标检测（DETR）、图像生成（DiT）、视觉问答
- 语音处理：语音识别（Whisper）、语音合成（VALL-E）、音频理解
- 多模态：图文匹配（CLIP）、视觉问答、视频理解、图像/视频生成
- 科学研究：蛋白质结构预测（AlphaFold2）、分子生成、天气预报
- 具身智能：机器人操控（RT-2）、自动驾驶（DriveDreamer）、通用动作生成（Pi0）

### 2.2 Transformer 基础组件

#### 2.2.1 词嵌入（Token Embedding）

将离散的 token（词、子词或字符）映射为连续的低维稠密向量。Embedding 矩阵 E 的维度为 V×d，其中 V 是词表大小，d 是嵌入维度（通常 512~8192）。

- Subword Tokenization：BPE（GPT 系列）、WordPiece（BERT）、SentencePiece（T5 / LLaMA）解决 OOV 问题（详见站内 `tokenization`）
- 嵌入维度：决定了模型的表示能力上限，d 越大容量越强但计算代价更高

#### 2.2.2 位置编码（Positional Encoding）

Self-Attention 本身是置换不变的（permutation invariant），无法区分 token 顺序。位置编码为每个位置注入独特的信号（详见站内 `tf-pos`）。

- Sinusoidal 位置编码（原始 Transformer）：使用不同频率的正弦/余弦函数
- 可学习位置编码（BERT / GPT）：直接训练一个 Embedding 矩阵，更灵活但泛化性受限
- 旋转位置编码 RoPE（LLaMA / Qwen / Mistral）：通过旋转矩阵将位置信息编码到 Q/K 的点积中，支持更好的长度外推
- ALiBi（BLOOM）：直接在注意力分数上加线性偏置，无需显式位置向量

#### 2.2.3 Self-Attention 机制

Transformer 的核心计算。给定输入序列 X，通过三个线性变换得到 Query（Q）、Key（K）、Value（V）：

$$\text{Attention}(Q, K, V) = \mathrm{softmax}\!\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

- Q（Query）：当前位置"想要查找什么"
- K（Key）：每个位置"提供什么信息标识"
- V（Value）：每个位置"实际携带的信息内容"
- 缩放因子 $\sqrt{d_k}$：防止点积值过大导致 softmax 饱和（梯度消失）
- 计算复杂度：O(n·n·d)，其中 n 为序列长度，d 为维度——这是 Transformer 的主要瓶颈

#### 2.2.4 Multi-Head Attention（MHA）

将 Q/K/V 分别投影到 h 个不同的子空间，各自独立计算注意力后拼接：

$$\mathrm{MultiHead}(Q,K,V) = \mathrm{Concat}(\text{head}_1, \ldots, \text{head}_h)\,W^O$$

每个 head 可以关注不同类型的关系（如语法结构、语义关联、位置关系），增强了模型的表达能力。典型配置：d=512 时使用 8 个 head，每个 head 维度 64。

#### 2.2.5 残差连接与层归一化

- 残差连接（Residual Connection）：$\text{output} = x + \text{SubLayer}(x)$，缓解深层网络梯度消失，允许信息直接跨层传递（站内 `residual`）
- 层归一化（Layer Normalization）：对每个样本的特征维度做标准化，稳定训练过程（站内 `norm`）
- Pre-Norm vs Post-Norm：Pre-Norm（先归一化再计算）训练更稳定，为多数现代模型采用（GPT-2+、LLaMA）；Post-Norm（先计算再归一化）是原始 Transformer 的设计

#### 2.2.6 前馈网络（FFN）

每个 Transformer 层中的两层全连接网络，对每个位置独立施加相同的非线性变换：

$$\mathrm{FFN}(x) = \max(0,\, xW_1 + b_1)\,W_2 + b_2$$

- 中间维度通常为 d 的 4 倍（如 d=512 则 FFN 中间层 2048）
- 现代模型常用 SwiGLU 激活函数（LLaMA / PaLM）替代 ReLU，效果更好
- FFN 被认为是模型存储"知识"的主要位置（Geva et al. 2021）

#### 2.2.7 编码器与解码器

编码器（Encoder）：N 个相同的层堆叠（原始 Transformer N=6），每层包含 Multi-Head Self-Attention + FFN。编码器对所有位置做双向注意力，适合理解任务。

解码器（Decoder）：N 个相同的层堆叠，每层在编码器组件基础上增加 Masked Multi-Head Self-Attention（因果掩码，保证位置 i 只能关注不大于 i 的位置）和一个 Cross-Attention 层（关注编码器输出）。

### 2.3 Transformer 完整架构

#### 2.3.1 编码器-解码器结构

原始 Transformer 采用经典的 Encoder-Decoder 结构：

1. 输入序列经 Embedding + 位置编码后送入编码器
2. 编码器的 N 层逐层处理，输出上下文表示
3. 目标序列（右移一位）经 Embedding + 位置编码后送入解码器
4. 解码器每层先做 Masked Self-Attention，再通过 Cross-Attention 融合编码器信息，最后经 FFN 输出
5. 最终线性层 + Softmax 预测下一个 token

#### 2.3.2 训练范式

- Teacher Forcing：训练时用真实标签作为解码器输入，而非模型自身的预测，加速收敛
- 标签平滑（Label Smoothing）：将 one-hot 目标分布软化，提升泛化能力
- 学习率调度：Warmup + 余弦退火是标准做法，避免训练初期梯度过大

#### 2.3.3 推理与生成策略

- Greedy Search：每步取概率最高的 token，速度快但可能错过全局最优
- Beam Search：保留 top-k 条候选路径，质量更高但计算量倍增
- Temperature Sampling：控制输出分布的"温度"，低温更确定，高温更多样
- Top-p（Nucleus）Sampling：动态截取累积概率达 p 的最小 token 集合，平衡质量与多样性
- Repetition Penalty：惩罚已生成的 token，减少重复输出

（生成解码的系统展开见站内 `decode-strategy`）

### 2.4 预训练与微调范式

#### 2.4.1 预训练任务

| 任务类型 | 代表模型 | 机制说明 |
| --- | --- | --- |
| 掩码语言模型（MLM） | BERT / RoBERTa | 随机遮盖 15% 的 token，预测被遮盖的词，双向上下文理解 |
| 下一句预测（NSP） | BERT | 判断两个句子是否为相邻句，学习句间关系（后续研究认为效果有限） |
| 因果语言模型（CLM） | GPT 系列 / LLaMA | 从左到右自回归预测下一个 token，天然适合生成任务 |
| Span Corruption | T5 / BART | 遮盖连续 span，由解码器恢复，统一文本到文本框架 |

（详见站内 `lm-objective`）

#### 2.4.2 微调（Fine-Tuning）

- 全参数微调：更新所有模型参数，效果最好但成本高
- 参数高效微调（PEFT）：仅更新少量参数——LoRA（低秩适应）、Adapter、Prefix-Tuning、P-Tuning v2（站内 `lora`）
- 指令微调（Instruction Tuning）：用"指令-回答"格式数据微调，让模型遵循人类指令（FLAN / Alpaca）
- RLHF / DPO：基于人类反馈的强化学习或直接偏好优化，对齐人类偏好（InstructGPT / ChatGPT）（站内 `rlhf` / `dpo`）

#### 2.4.3 经典预训练模型

- BERT（Google, 2018）：双向编码器，12/24 层，NLP 理解任务里程碑
- GPT-1/2/3（OpenAI, 2018-2020）：自回归解码器，验证规模定律，GPT-3（175B）展现涌现能力
- T5（Google, 2019）：统一 Text-to-Text 框架，所有 NLP 任务统一为文本生成

### 2.5 入门实践

#### 2.5.1 最小实现

理解 Transformer 最好的方式是从零实现。推荐按以下顺序：

1. 实现 Scaled Dot-Product Attention（约 10 行 PyTorch）
2. 实现 Multi-Head Attention（在 Attention 外包一层投影和拼接）
3. 实现 Transformer Block（Attention + FFN + 残差 + LayerNorm）
4. 堆叠 Encoder / Decoder，加入 Embedding 和位置编码

推荐实践项目：Andrej Karpathy 的 nanoGPT（约 300 行核心代码实现完整 GPT），是入门 Transformer 实现的最佳起点。

#### 2.5.2 入门级实验建议

- 用小型翻译数据集（如 IWSLT de-en）训练一个 Encoder-Decoder Transformer
- 用 Shakespeare 文本训练一个字符级 GPT，观察生成质量随训练步数的变化
- 可视化 Attention Map，观察不同 head 学到的不同模式
- 对比不同位置编码（Sinusoidal vs Learned vs RoPE）在短序列上的效果差异

## 3. 第二部分：深入篇

### 3.1 架构变体全景

#### 3.1.1 Encoder-only 模型

适合理解型任务（分类、NER、语义相似度），双向注意力捕获全局上下文。

- BERT（2018）：开创性工作，MLM + NSP 预训练
- RoBERTa（2019）：移除 NSP，更大 batch size 和更多训练步数，性能提升
- ALBERT（2019）：参数共享 + Factorized Embedding，大幅减小参数量
- DeBERTa（2020/2021）：解耦注意力（内容与位置分离计算），v3 在 NLU 基准超越人类基线

#### 3.1.2 Decoder-only 模型

当前大模型的主流架构，自回归生成天然适合开放式任务，规模扩展后展现出惊人的涌现能力。

- GPT-2/3/4（OpenAI）：规模定律的验证者，GPT-3 175B 展示了 In-Context Learning
- LLaMA 1/2/3（Meta）：开源 LLM 标杆，引入 RoPE、SwiGLU、RMSNorm
- Qwen 系列（阿里巴巴）：中英双语大模型，Qwen2.5 性能对标 GPT-4
- Mistral / Mixtral（Mistral AI）：Sliding Window Attention + MoE，高效推理
- DeepSeek-V2/V3：Multi-Head Latent Attention（MLA），推理效率大幅提升

#### 3.1.3 Encoder-Decoder 模型

适合序列到序列任务（翻译、摘要、对话），编码器理解输入，解码器生成输出。

- T5 / mT5 / FLAN-T5（Google）：统一 Text-to-Text 框架
- BART（Meta）：去噪自编码预训练，生成任务表现优异

#### 3.1.4 Vision Transformer（ViT）

将 Transformer 引入计算机视觉，证明纯注意力架构在视觉任务上也能超越 CNN（站内 `vit`）。

- ViT（Dosovitskiy et al. 2020）：将图像切成 patch 作为 token，直接输入 Transformer
- DeiT（2021）：知识蒸馏 + 数据增强，在小数据集上训练 ViT
- Swin Transformer（2021）：引入层级结构和移位窗口注意力，支持多尺度特征
- MAE（2022）：掩码自编码器，随机遮盖 75% patch 进行自监督预训练
- DINOv2（2023）：自蒸馏视觉特征，无需标注数据即可获得强大的视觉表示

#### 3.1.5 多模态 Transformer

- CLIP（OpenAI, 2021）：对比学习对齐图像与文本表示，zero-shot 分类能力
- BLIP / BLIP-2（Salesforce）：Q-Former 桥接视觉编码器与 LLM
- LLaVA（2023）：简单的视觉投影层 + LLM，高效构建视觉语言模型
- Qwen-VL / InternVL：高性能开源多模态大模型

（站内 `vlm`）

#### 3.1.6 状态空间模型与混合架构

对 Transformer O(n²) 复杂度的挑战与替代方案（站内 `mamba`）：

- S4（2022）：结构化状态空间模型，线性复杂度建模长序列
- Mamba / Mamba-2（2023/2024）：选择性状态空间，在语言建模上接近 Transformer 性能
- Jamba（AI21, 2024）：Transformer + Mamba 混合架构，兼顾质量和效率
- Zamba / RecurrentGemma / Hymba：各种混合方案探索

#### 3.1.7 混合专家模型（MoE）

- 原理：每个 token 仅激活部分专家（Expert），总参数量大但每次推理计算量小（站内 `moe`）
- Mixtral 8x7B（Mistral AI）：8 个专家每次激活 2 个，等效 12B 参数的计算量达到 46B 参数的性能
- DeepSeek-MoE / DeepSeek-V3：细粒度专家 + 共享专家，训练效率极高
- 专家路由策略：Top-K、Expert Choice、Load Balancing Loss 等

### 3.2 高效训练技术

#### 3.2.1 混合精度训练

- FP16：半精度浮点，节省 50% 显存，但范围窄易溢出，需要 Loss Scaling
- BF16（Brain Float 16）：指数位更多，范围与 FP32 相同，不需 Loss Scaling，A100/H100 原生支持
- FP8（H100）：进一步压缩，需要精细的量化策略（per-tensor / per-channel）

（站内 `pt-amp`）

#### 3.2.2 分布式训练策略

| 策略 | 原理 | 适用场景 |
| --- | --- | --- |
| 数据并行（DDP） | 每张 GPU 持有完整模型副本，数据分片 | 模型能放入单卡 |
| ZeRO Stage 1/2/3 | 分片优化器状态 / 梯度 / 参数 | 模型较大，需节省显存 |
| FSDP | PyTorch 原生全分片数据并行 | 类 ZeRO-3，无需 DeepSpeed |
| 张量并行（TP） | 将单层内部矩阵运算拆分到多 GPU | 单层过大，需高速互联 |
| 流水线并行（PP） | 将不同层分配到多 GPU | 模型层数多，跨节点 |
| 序列并行（SP） | 沿序列维度分片，降低激活显存 | 超长序列训练 |

（站内 `dist-train`）

#### 3.2.3 显存优化

- Gradient Checkpointing：不保存中间激活值，反向传播时重新计算，用计算换显存
- CPU Offloading：将部分参数/优化器状态卸载到 CPU 内存
- Ring Attention：沿序列维度做环形通信，支持理论上无限长度的训练

### 3.3 高效推理技术

#### 3.3.1 KV Cache

自回归生成时，已生成的 token 的 Key/Value 无需重复计算，缓存起来供后续步骤复用。但 KV Cache 随序列长度线性增长，成为长文本推理的显存瓶颈（站内 `infer-kv`）。

#### 3.3.2 PagedAttention（vLLM）

借鉴操作系统虚拟内存的分页思想，将 KV Cache 分成固定大小的块，非连续存储，大幅减少内存碎片和浪费，提升 batch serving 吞吐量 2-4 倍（站内 `vllm`）。

#### 3.3.3 投机解码（Speculative Decoding）

用一个小型"草稿模型"快速生成多个候选 token，再用大模型并行验证，接受正确的部分。加速比通常 2-3x，且保证输出分布与原始大模型一致（站内 `spec-decode`）。

#### 3.3.4 量化技术

| 方法 | 精度 | 特点 |
| --- | --- | --- |
| GPTQ | INT4/INT3 | 训练后量化，基于近似二阶信息 |
| AWQ | INT4 | 保护显著权重，精度损失更小 |
| SmoothQuant | W8A8 | 将激活的量化难度迁移到权重 |
| GGUF (llama.cpp) | 多种 | CPU/边缘设备推理友好 |

（站内 `quant`）

#### 3.3.5 其他推理优化

- Continuous Batching：动态管理请求批次，新请求随时插入，完成的请求即时返回，避免 batch 内等待
- Prefix Caching：共享相同 system prompt 的请求复用 KV Cache
- 知识蒸馏：将大模型能力迁移到小模型（如 DistilBERT、LLaMA → 小模型）（站内 `distill`）
- FlashAttention：IO 感知的注意力计算，不改变数学结果但大幅减少 HBM 读写

### 3.4 长上下文技术

#### 3.4.1 位置编码扩展

- RoPE 线性插值：将位置索引按比例缩放，简单但短文本性能下降
- YaRN（Yet another RoPE extensioN）：按频率分层处理，低频维度插值、高频维度保持不变
- LongRoPE：学习非均匀的位置缩放系数
- NTK-aware 插值：基于 Neural Tangent Kernel 理论指导的位置编码扩展

#### 3.4.2 注意力机制扩展

- Sliding Window Attention：每个 token 只关注窗口内的 token（Mistral 采用）
- StreamingLLM：保留初始 token（Attention Sink）+ 滑动窗口，支持无限长度流式推理
- Landmark Attention：选择关键"地标"token 作为全局注意力锚点
- Sparse Attention：Longformer 的局部+全局稀疏模式

#### 3.4.3 记忆与压缩

- Compressive Transformer：将过去的激活值压缩为记忆向量
- Memorizing Transformer：使用外部记忆库存储和检索过去的表示
- Infini-Attention（Google, 2024）：在注意力中集成压缩记忆，实现 1M+ 上下文

（站内 `long-ctx`）

### 3.5 新兴方向

#### 3.5.1 扩散 Transformer（DiT）

将扩散模型的去噪网络替换为 Transformer，在图像和视频生成中取得 SOTA（站内 `dl-gen`）：

- DiT（Peebles & Xie, 2023）：首个纯 Transformer 扩散模型
- U-ViT：融合 UNet 跳跃连接与 ViT
- Sora（OpenAI）：视频生成背后的 DiT 架构

#### 3.5.2 世界模型 Transformer

用 Transformer 建模环境的动态变化，预测未来状态（站内 `world-model`）：

- GAIA-1（Wayve）：自动驾驶世界模型
- DriveDreamer / DriveWM：驾驶场景视频预测
- UniSim（Google）：通用交互式世界模拟器

#### 3.5.3 VLA Transformer

Vision-Language-Action 模型，将视觉理解、语言推理和动作生成统一（站内 `vla`）：

- RT-2（Google DeepMind）：将机器人动作 token 化，融入 VLM 框架
- OpenVLA / OpenVLA-OFT：开源 VLA 基座模型
- Octo：通用机器人策略的 Transformer 框架
- Pi0（Physical Intelligence）：基于 VLM 的通用机器人基础模型，55 维动作空间

## 4. 第三部分：Attention 机制专题

### 4.1 Attention 基础理论

#### 4.1.1 Scaled Dot-Product Attention 推导

Attention 的本质是加权求和——根据 Query 和 Key 的相似度，对 Value 进行加权聚合。

1. 计算相似度：$S = QK^T$，得到 n×n 的注意力分数矩阵
2. 缩放：$S' = S / \sqrt{d_k}$，避免大维度下 softmax 梯度消失
3. 掩码（如需要）：将不允许关注的位置设为 $-\infty$
4. 归一化：$A = \mathrm{softmax}(S')$，每行和为 1
5. 加权求和：$\text{Output} = AV$

#### 4.1.2 加性 Attention vs 乘性 Attention

| 类型 | 公式 | 特点 |
| --- | --- | --- |
| 加性（Bahdanau） | $\mathrm{score}(q,k) = v^T \tanh(W_q q + W_k k)$ | 表达能力更强，但计算更慢 |
| 乘性（Luong / Scaled Dot-Product） | $\mathrm{score}(q,k) = q^T k / \sqrt{d_k}$ | 计算更快（矩阵乘法），实践中更常用 |

#### 4.1.3 Self-Attention vs Cross-Attention

- Self-Attention：Q、K、V 来自同一序列，建模序列内部关系
- Cross-Attention：Q 来自一个序列（如解码器），K/V 来自另一个序列（如编码器），建模跨序列关系
- Causal Self-Attention：带因果掩码的 Self-Attention，位置 i 只能看到 ≤i 的位置

#### 4.1.4 掩码机制

- Padding Mask：遮蔽填充位置，避免对无意义的 padding token 计算注意力
- Causal Mask（Lookahead Mask）：上三角矩阵设为 $-\infty$，确保自回归生成的因果性
- Sliding Window Mask：仅允许关注窗口范围内的 token

### 4.2 Multi-Head Attention 系列

#### 4.2.1 MHA / MQA / GQA / MLA 对比

| 变体 | Key/Value Head 数 | KV Cache 大小 | 代表模型 |
| --- | --- | --- | --- |
| MHA（Multi-Head） | = Query Head 数 | 最大 | BERT / GPT-2 / ViT |
| MQA（Multi-Query） | 1（所有 Query 共享） | 最小（÷h） | PaLM / Falcon |
| GQA（Grouped-Query） | 中间值（如 h/8） | 中等 | LLaMA-2 70B / Mistral |
| MLA（Multi-Head Latent） | 低秩压缩的联合 K/V | 极小（压缩比 ~95%） | DeepSeek-V2/V3 |

选型建议：小模型（≤7B）用 MHA 即可；大模型（≥13B）推荐 GQA 平衡质量与推理效率；追求极致推理效率可考虑 MLA。

### 4.3 稀疏与高效 Attention

#### 4.3.1 问题：O(n²) 复杂度瓶颈

标准 Self-Attention 的时间和空间复杂度均为 O(n²·d)，当序列长度 n 增大时，成为主要瓶颈。尤其在长文档处理（32K+ tokens）、高分辨率图像（ViT 中 patch 数量多）场景下。

#### 4.3.2 稀疏 Attention 方案

- Longformer / BigBird：局部滑动窗口 + 全局 token + 随机注意力，复杂度 O(n)
- Linformer：将 K/V 投影到低维空间后再计算注意力，O(n) 复杂度
- Performer：使用随机特征近似 softmax kernel，实现线性复杂度
- Cluster Attention：对 token 聚类，只在簇内计算注意力

#### 4.3.3 FlashAttention 系列

不改变数学结果，而是从硬件 IO 效率角度优化：

- FlashAttention v1（Dao et al. 2022）：分块计算（tiling），将 Q/K/V 分块加载到 SRAM，避免完整 n×n 矩阵写入 HBM，速度提升 2-4x，显存从 O(n²) 降至 O(n)
- FlashAttention v2（2023）：优化线程块分配和循环顺序，在 A100 上达到理论 FLOPs 的 50-73%
- FlashAttention v3（2024）：针对 H100 的异步执行和低精度优化，FP8 下进一步加速

### 4.4 位置编码深入

#### 4.4.1 绝对位置编码

- Sinusoidal：固定不可学习，理论上可表示相对位置关系（不同频率的组合），但实际效果不如可学习版本
- Learned Absolute（BERT / GPT）：为每个位置训练独立向量，效果好但限制最大序列长度

#### 4.4.2 相对位置编码

- Transformer-XL（Dai et al. 2019）：在注意力中引入相对位置偏置项
- T5 偏置（Raffel et al. 2019）：学习距离相关的偏置值，按对数桶划分距离

#### 4.4.3 RoPE（旋转位置编码）

当前最主流的位置编码方案（LLaMA / Qwen / Mistral / DeepSeek 均采用）。核心思想：通过旋转矩阵将位置信息编码进 Query 和 Key，使得两个位置的注意力分数自然包含它们的相对距离信息。

数学形式：$f(q, m) \cdot f(k, n) = g(q, k, m-n)$，即旋转后的点积仅取决于相对位置 m-n。

#### 4.4.4 ALiBi（Attention with Linear Biases）

不使用位置向量，直接在注意力分数矩阵上加一个与距离成比例的线性惩罚：$\text{score}_{ij} = q_i^T k_j - m \cdot |i-j|$。无需任何可学习参数，天然支持长度外推。

### 4.5 Attention 变体与应用模式

#### 4.5.1 层级注意力（Hierarchical Attention）

用于文档级任务：先在句子级别做注意力，再在文档级别做注意力（HAN, Yang et al. 2016）。

#### 4.5.2 Cross-Attention 在多模态中的应用

- 视觉-语言：Q 来自文本，K/V 来自图像特征（或反之），实现跨模态对齐
- BLIP-2 Q-Former：使用可学习的 Query 向量通过 Cross-Attention 提取视觉信息
- Flamingo：在 LLM 层间插入 Gated Cross-Attention，融合视觉上下文

#### 4.5.3 Attention 在具身智能中的应用

- Action Attention：VLA 模型中对动作 token 的注意力建模（Pi0 / RynnVLA）
- 空间注意力：对 3D 场景中的不同区域分配注意力，辅助抓取/导航决策
- 多机器人注意力：在多智能体场景中，对不同机器人的状态做交叉注意力

### 4.6 可视化与可解释性

#### 4.6.1 Attention Map 可视化

将注意力权重矩阵可视化为热力图，观察模型关注了输入的哪些部分：

- 不同 head 往往学到不同的模式：有的关注局部上下文，有的关注长距离语法关系，有的关注特定 token（如 [CLS]）
- 深层的 Attention 往往更分散，浅层更集中

#### 4.6.2 分析工具

- BertViz：交互式可视化工具，支持 Head View / Model View / Neuron View
- TransformerLens（Neel Nanda）：机械化可解释性（Mechanistic Interpretability）框架，分析 Transformer 内部计算
- exBERT：交互式探索 BERT 的注意力模式
- Attention Rollout（Chefer et al. 2021）：逐层累积注意力权重，得到输入到输出的全局相关性

注意：Attention 权重不等于"重要性"或"解释性"。研究表明（Jain & Wallace, 2019），高注意力权重不一定意味着该位置对输出贡献最大。Attention Rollout 和梯度方法能提供更可靠的解释。

## 5. 推荐学习资源

### 5.1 经典论文

| 论文 | 年份 | 核心贡献 |
| --- | --- | --- |
| Attention Is All You Need (Vaswani et al.) | 2017 | 提出 Transformer 架构 |
| BERT (Devlin et al.) | 2018 | 双向预训练，NLU 里程碑 |
| GPT-2 (Radford et al.) | 2019 | 大规模自回归语言模型 |
| T5 (Raffel et al.) | 2019 | 统一 Text-to-Text 框架 |
| GPT-3 (Brown et al.) | 2020 | 175B 参数，In-Context Learning |
| ViT (Dosovitskiy et al.) | 2020 | 纯 Transformer 图像分类 |
| CLIP (Radford et al.) | 2021 | 图文对比学习，zero-shot 视觉 |
| RoPE (Su et al.) | 2021 | 旋转位置编码 |
| FlashAttention (Dao et al.) | 2022 | IO 感知的高效注意力 |
| LLaMA (Touvron et al.) | 2023 | 开源 LLM 标杆 |
| Mamba (Gu & Dao) | 2023 | 选择性状态空间，挑战 Transformer |
| Mixtral (Jiang et al.) | 2024 | 开源 MoE 标杆 |
| DeepSeek-V2/V3 | 2024/2025 | MLA 注意力，极致推理效率 |

### 5.2 教材与课程

- 《动手学深度学习》（d2l.ai）：李沐等编著，免费开源，含 Transformer 完整章节与 PyTorch 实现
- Stanford CS224N：自然语言处理深度学习，Manning 教授，涵盖 Transformer 原理与应用
- Stanford CS25：Transformers United，专门讨论 Transformer 在各领域的应用
- 李宏毅机器学习课程：台大教授，中文讲解，Transformer 部分讲解清晰直观
- Andrej Karpathy - Neural Networks: Zero to Hero：YouTube 系列视频，从零实现 GPT
- 《Deep Learning》（Goodfellow et al.）：深度学习经典教材，基础理论部分

### 5.3 经典博客与教程

- The Illustrated Transformer（Jay Alammar）：图文并茂的 Transformer 可视化讲解，入门必读
- The Illustrated GPT-2（Jay Alammar）：自回归 Transformer 的可视化解读
- Lilian Weng - Attention? Attention!：系统梳理 Attention 机制的发展历史
- 3Blue1Brown - But what is a GPT?：可视化讲解 Transformer 的内部运作
- Harvard NLP - The Annotated Transformer：逐行注释的 PyTorch 实现

### 5.4 实践项目与代码库

- nanoGPT（Karpathy）：~300 行实现完整 GPT 训练和推理，最佳入门实现参考
- Hugging Face Transformers：最全面的 Transformer 模型库，支持数百种预训练模型
- xformers（Meta）：高效注意力组件库，FlashAttention 等实现的集成
- vLLM：高性能 LLM 推理引擎，PagedAttention 实现
- llama.cpp：CPU 友好的 LLM 推理，支持多种量化格式
- minbpe（Karpathy）：BPE tokenizer 的最小实现，理解分词原理

### 5.5 论文跟踪

- arXiv：cs.CL（计算语言学）、cs.LG（机器学习）、cs.CV（计算机视觉）、cs.AI（人工智能）
- Papers with Code：论文 + 代码 + 基准排行榜
- Hugging Face Daily Papers：社区投票精选每日热门论文
- Semantic Scholar：AI 驱动的学术搜索引擎，引用网络分析

### 5.6 中文资源

- 机器之心：AI 前沿资讯，论文解读
- 新智元：AI 行业新闻与技术分析
- PaperWeekly：学术论文精选与深度解读
- 夕小瑶的卖萌屋：NLP 技术博客，论文解读质量高

> 本文中引用的外部课程 / 博客 / 开源项目等一手资源，已收录进站内「资源导航」页（`/resources`），技能文档页的「参考资源」区会自动展示与本文关联的条目。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第一章 课程概述与模型应用/Project1-摘要生成Part1.pdf`（sha `c86b009511d6`）· 第7页

1. 注意力权重重新缩放 ：通过调整注意力权重，YARN使得模型在处理长序列时
能够保持稳定的性能。
2. 长上下文支持 ：YARN机制使得模型能够有效处理超过训练时上下文长度的序
列，这对于需要处理长文本的应用场景尤为重要。
SwiGLU 激活函数 ：使用 SwiGLU 作为激活函数，以提高模型的非线性表达能
力。SwiGLU 是2019年提出的新的激活函数，它结合了 SWISH 和 GLU 两种者的
特点。SwiGLU 主要是为了提升Transformer 中的 FFN(feed-forward network)
层的实现,其公式如:
RMSNorm 和预归一化 ：使用 RMSNorm 和预归一化技术以增强训练稳定性。
为了提高训练的稳定性，对每个transformer层的输入进行归一化，而不是输出进
行归一化。同时，使用 RMS Norm (Root Mean Square layer normalization) ，
与layernorm RMS Norm的主要区别在于去掉了减去均值的部分，RMS Norm 的
作者认为这种模式在简化了Layer Norm 的计算，可以在减少约 7%∼64% 的计算
时间, 其公式如下:
同GPT一样，Qwen系列也属于因果语言模型 (causal Language Models)，也被称为自
回归语言模型 (autoregressive language models) 或仅解码器语言模型 (decoder-
only language models) ，是一种机器学习模型，旨在根据序列中的前导 token 预测下
一个 token 。换句话说，它使用之前生成的 token 作为上下文，一次生成一个 token
的文本。”因果”方面指的是模型在预测下一个 token 时只考虑过去的上下文（即已生
成的 token ），而不考虑任何未来的 token 。Qwen系列 有关于Qwen2-1.5b模型的结
构如下：
Ps: 除了GPT 这种自回归的模型 同时还包括序列到序列模型(encoder-decoder model)
以及 仅解码语言模型(encoder-only model)。
SwiGLU(x, W , V , b, c, β) = Swish  xW + b ⊗β ( ) (xV + c)
 =aˉ i  g  , whereRMS(a) =RMS(a) a

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/2.5-DeepSeek.pdf`（sha `2723ff445612`）· 第9页

2.5.4 DeepSeek MoE
自动驾驶之心
• MoE: Mixture of Experts, 混合专家模型
• 参数量小，更低成本达到和大模型相当的效果
T x D
T x D
Multi-Head
Attention
Add & Norm
FFN
Add & Norm
Transformer的Encoder
T x D
T x D
Multi-Head
Attention
Add & Norm
Multi-FFN
Add & Norm
MoE版Encoder
Router
FFN
1
FFN
2
FFN
3
FFN
4

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251020-自动驾驶VLA与大模型实战课程-OK/自动驾驶VLA与大模型实战课程.pdf`（sha `035d75feae09`）· 第4页

这⻔课程讲如何展开
第⼀章：⾃动驾驶VLA算法介绍
第⼀章主要是针对⾃动驾驶VLA概括性的内容讲解，这⼀章⽼师会带⼤家复盘⼀下VLA算法的概念及发展历史，并带⼤家拆
解⼀下⾃动驾驶VLA这个任务。随后详细介绍⽬前学术界和⼯业界有哪些开源的BenchMark和常⻅的评测指标。学完这⼀章
节，同学们将对⾃动驾驶VLA这个任务有个整体的了解，⽅便后续章节的深⼊学习。
第⼆章：VLA的算法基础
承接第⼀章，在对VLA有了概括性的了解后，⽼师将会带着⼤家学习VLA相关的算法基础：
视觉感知涉及的BEV感知/动静态检测/OCC及轨迹预测；
语⾔模型涉及的序列建模/Transformer，以及建⽴vision-language的模态对⻬的算法等；
动作模块的基础知识，判别式解码器和⽣成式解码器是如何输出action的；
前三个⼩节聚焦于Vision、Language和Action三个模块的基础知识，第四个⼩节将展开讲解⼤模型与⾃动驾驶VLA如何结
合，这个⼩节会讲到：
涉及prompt engineering和in-context learning的RAG和CoT技术；
监督微调SFT和强化学习RL如何应⽤到⾃动驾驶VLA中；
混合专家模型的技术原理及其在⾃动驾驶中的应⽤。

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/课程PPT汇总/课程PPT汇总/第五章ppt.pdf`（sha `3eb8269c8d6d`）· 第18页

背景知识：什么是混合专家模型（MoE）？
www.zdjszx.com
混合专家是一种模型，一种基于 Transformer 架构的模型，主要由两部分组成：
Ø 专家层（Experts）：替代了 Transformer 模型中的前馈网络 (FFN) 层，每个专家本身
是一个独立的神经网络，通常是MLP，但也可以是更复杂的网络
Ø 门控网络（GateNet/Router）：可学习的参数，决定哪些 token 被发送到哪个专家

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第7章-序列到序列模型.ipynb`（sha `2d2b173534d5`）· 第7章-序列到序列模型

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import sys
sys.path.append('./code')
from transformer import *

class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, max_len, hidden_size, num_heads,\
            dropout, intermediate_size):
        super().__init__()
        self.embedding_layer = EmbeddingLayer(vocab_size, max_len,\
            hidden_size)
        # 直接使用TransformerLayer作为编码层，简单起见只使用一层
        self.layer = TransformerLayer(hidden_size, num_heads,\
            dropout, intermediate_size)
        # 与TransformerLM不同，编码器不需要线性层用于输出

    def forward(self, input_ids):
        # 这里实现的forward()函数一次只能处理一句话，
        # 如果想要支持批次运算，需要根据输入序列的长度返回隐状态
        assert input_ids.ndim == 2 and input_ids.size(0) == 1
        seq_len = input_ids.size(1)
        assert seq_len <= self.embedding_layer.max_len

        # 1 * seq_len
        pos_ids = torch.unsqueeze(torch.arange(seq_len), dim=0)
        attention_mask = torch.ones((1, seq_len), dtype=torch.int32)
        input_states = self.embedding_layer(input_ids, pos_ids)
        hidden_states = self.layer(input_states, attention_mask)
        return hidden_states, attention_mask
```

