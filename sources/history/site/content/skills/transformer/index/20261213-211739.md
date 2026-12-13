+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Transformer"
skill_id = "transformer"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:11"
version = 2
description = "Transformer 与 Attention 系统学习指南：架构组件、完整架构、预训练微调范式、架构变体全景、高效训练推理、长上下文与 Attention 机制专题"
math = true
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

## 关联技能点

→ `tf-attention`、`tf-pos`、`norm`、`tokenization`、`lm-objective`、`decode-strategy`


<!-- course-full-migration:hnlp:lesson8:start -->

## 动手学自然语言处理 · 第8章 预训练语言模型

下面用代码展示BERT的基本用法。

下面展示给定输入为“The capital of China is \[MASK\]”的情况下，模型会如何预测被掩码的词。这里输出概率最高的5个词。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
from transformers import BertTokenizer, BertForMaskedLM
from torch.nn import functional as F
import torch

# 选用bert-base-uncased模型进行预测，使用相应的分词器
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForMaskedLM.from_pretrained('bert-base-uncased', return_dict=True)

# 准备输入句子“The capital of China is [MASK].”
text = 'The capital of China is ' + tokenizer.mask_token + '.'
# 将输入句子编码为PyTorch张量
inputs = tokenizer.encode_plus(text, return_tensors='pt')
# 定位[MASK]所在的位置
mask_index = torch.where(inputs['input_ids'][0] == tokenizer.mask_token_id)
output = model(**inputs)
logits = output.logits
# 从[MASK]所在位置的输出分布中，选择概率最高的5个并打印
distribution = F.softmax(logits, dim=-1)
mask_word = distribution[0, mask_index, :]
top_5 = torch.topk(mask_word, 5, dim=1)[1][0]
for token in top_5:
    word = tokenizer.decode([token])
    new_sentence = text.replace(tokenizer.mask_token, word)
    print(new_sentence)
```

下面展示如何微调BERT用于文本分类。这里使用第4章的Books数据集。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import sys
from tqdm import tqdm

# 导入前面实现的Books数据集
sys.path.append('./code')
from utils import BooksDataset

dataset = BooksDataset()
# 打印出类和标签ID
print(dataset.id2label)
print(len(dataset.train_data), len(dataset.test_data))

# 接下来使用分词器进行分词，并采样100条数据用于训练和测试
# 为防止运行时间过长，此处为了在CPU上顺利运行，只选用100条数据。
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-cased')

def tokenize_function(text):
    return tokenizer(text, padding='max_length', truncation=True)

def tokenize(raw_data):
    dataset = []
    for data in tqdm(raw_data):
        tokens = tokenize_function(data['en_book'])
        tokens['label'] = data['label']
        dataset.append(tokens)
    return dataset
        
small_train_dataset = tokenize(dataset.train_data[:100])
small_eval_dataset = tokenize(dataset.test_data[:100])
```

```python
# 加载bert-base-cased这个预训练模型，并指定序列分类作为模型输出头，
# 分类标签数为3类
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(\
    'bert-base-cased', num_labels=len(dataset.id2label))

# 为了在训练过程中及时地监控模型性能，定义评估函数，计算分类准确率
import numpy as np
# 可以使用如下指令安装evaluate
# conda install evaluate
import evaluate

metric = evaluate.load('accuracy')

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)

# 通过TrainingArguments这个类来构造训练所需的参数
# evaluation_strategy='epoch'指定每个epoch结束的时候计算评价指标
from transformers import TrainingArguments, Trainer
training_args = TrainingArguments(output_dir='test_trainer',\
    evaluation_strategy='epoch')

# transformers这个库自带的Trainer类封装了大量模型训练的细节，
# 例如数据转换、性能评测、保存模型等
# 可以调用Trainer类来非常方便地调用标准的微调流程，默认训练3个epoch
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=small_train_dataset,
    eval_dataset=small_eval_dataset,
    compute_metrics=compute_metrics,
)
```

```python
# 默认的微调流程使用wandb记录训练log，访问wandb官网了解如何使用
# 此处通过WANDB_DISABLED环境变量禁用wandb，减少不必要的网络访问
import os
os.environ["WANDB_DISABLED"] = "true"
trainer.train()
```

以上代码通过调用Trainer类来实现简单的微调流程，接下来展示如何自定义微调流程。

```python
import torch

del model
del trainer
# 如果你使用了GPU，清空GPU缓存
torch.cuda.empty_cache()

# 使用DataLoader类为模型提供数据
from torch.utils.data import DataLoader

# 将Python列表转为PyTorch张量
def collate(batch):
    input_ids, token_type_ids, attention_mask, labels = [], [], [], []
    for d in batch:
        input_ids.append(d['input_ids'])
        token_type_ids.append(d['token_type_ids'])
        attention_mask.append(d['attention_mask'])
        labels.append(d['label'])
    input_ids = torch.tensor(input_ids)
    token_type_ids = torch.tensor(token_type_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)
    return {'input_ids': input_ids, 'token_type_ids': token_type_ids,\
        'attention_mask': attention_mask, 'labels': labels}

train_dataloader = DataLoader(small_train_dataset, shuffle=True,\
    batch_size=8, collate_fn=collate)
eval_dataloader = DataLoader(small_eval_dataset, batch_size=8,\
    collate_fn=collate)

# 载入模型，准备优化器（用于优化参数），以及scheduler
# （在训练时调整学习率，以达到更好的微调效果）
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(\
    "bert-base-cased", num_labels=len(dataset.id2label))

from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=5e-5)

from transformers import get_scheduler
num_epochs = 3
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", optimizer=optimizer, num_warmup_steps=0,\
    num_training_steps=num_training_steps
)

import torch
# 自动判断是否有GPU可以使用，如果可用，将model移动到GPU显存中
device = torch.device("cuda") if torch.cuda.is_available()\
    else torch.device("cpu")
model.to(device)

# 训练流程
from tqdm.auto import tqdm
progress_bar = tqdm(range(num_training_steps))

for epoch in range(num_epochs):
    # 在每个epoch开始时将model的is_training设为True，
    # 该变量将会影响到dropout等层的行为（训练时开启dropout）
    model.train()
    for batch in train_dataloader:
        # 如果GPU可用，这一步将把数据转移到GPU显存中
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()

        optimizer.step()
        lr_scheduler.step()
        # 更新参数之后清除上一步的梯度
        optimizer.zero_grad()
        progress_bar.update(1)
progress_bar.close()
import evaluate

# 训练结束时对测试集进行评估，得到模型分数
model.eval()
metric = evaluate.load("accuracy")
for batch in eval_dataloader:
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.no_grad():
        outputs = model(**batch)

    logits = outputs.logits
    predictions = torch.argmax(logits, dim=-1)
    metric.add_batch(predictions=predictions, references=batch["labels"])
acc = metric.compute()
```

下面的代码演示了如何使用GPT-2进行训练。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import sys

# 导入第3章使用的《小王子》数据集
sys.path.append('../code')
from utils import TheLittlePrinceDataset

full_text = TheLittlePrinceDataset(tokenize=False).text
# 接下来载入GPT2模型的分词器并完成分词。
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')

full_tokens = tokenizer.tokenize(full_text.lower())
train_size = int(len(full_tokens) * 0.8)
train_tokens = full_tokens[:train_size]
test_tokens = full_tokens[train_size:]
print(len(train_tokens), len(test_tokens))
print(train_tokens[:10])
```

```python
import torch
from torch.utils.data import TensorDataset

# 将文本根据block_size分成小块
block_size = 128

def split_blocks(tokens):
    token_ids = []
    for i in range(len(tokens) // block_size):
        _tokens = tokens[i*block_size:(i+1)*block_size]
        if len(_tokens) < block_size:
            _tokens += [tokenizer.pad_token] * (block_size - len(_tokens))
        _token_ids = tokenizer.convert_tokens_to_ids(_tokens)
        token_ids.append(_token_ids)
    return token_ids

train_dataset = split_blocks(train_tokens)
test_dataset = split_blocks(test_tokens)
```

```python
# 创建一个DataCollator，用于在训练时把分词的结果转化为模型可以训练的张量
# 注意此时微调的任务是语言模型，而不是掩码语言模型
from transformers import DataCollatorForLanguageModeling

tokenizer.pad_token = tokenizer.eos_token
data_collator = DataCollatorForLanguageModeling(tokenizer=\
    tokenizer, mlm=False)

# 导入模型，准备训练参数，调用Trainer类完成训练
from transformers import AutoModelForCausalLM, TrainingArguments, Trainer

model = AutoModelForCausalLM.from_pretrained("gpt2")

training_args = TrainingArguments(
    output_dir="test_trainer",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    weight_decay=0.01,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    data_collator=data_collator,
)

trainer.train()

# 在测试集上测试得到困惑度
import math
eval_results = trainer.evaluate()
print(f"Perplexity: {math.exp(eval_results['eval_loss']):.2f}")
```

这里基于HuggingFace来展示如何使用GPT-2模型生成文本。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2',\
    pad_token_id=tokenizer.eos_token_id)
# 输入文本
input_ids = tokenizer.encode('I enjoy learning with this book',\
    return_tensors='pt')

# 输出文本
greedy_output = model.generate(input_ids, max_length=50)
print("Output:\n" + 100 * '-')
print(tokenizer.decode(greedy_output[0], skip_special_tokens=True))

# 通过束搜索来生成句子，一旦生成足够多的句子即停止搜索
beam_output = model.generate(
    input_ids, 
    max_length=50, 
    num_beams=5, 
    early_stopping=True
)

print("Output:\n" + 100 * '-')
print(tokenizer.decode(beam_output[0], skip_special_tokens=True))

# 输出多个句子
beam_outputs = model.generate(
    input_ids, 
    max_length=50, 
    num_beams=5, 
    no_repeat_ngram_size=2, 
    num_return_sequences=5, 
    early_stopping=True
)

print("Output:\n" + 100 * '-')
for i, beam_output in enumerate(beam_outputs):
    print("{}: {}".format(i, tokenizer.decode(beam_output,\
        skip_special_tokens=True)))
```

HuggingFace中集成了许多预训练语言模型。你可以直接通过具体的接口调用某一个预训练语言模型，但这种方式相对复杂，需要对具体模型和接口有所了解。或者，你也可以通过pipeline模块黑箱地使用这些模型，pipeline模块会根据指定的任务自动分配一个合适的预训练语言模型，你也可以通过参数指定一个预训练语言模型。下面演示pipeline模块处理不同任务的代码，你也可以在HuggingFace官网上了解HuggingFace支持哪些模型。

下面以情感分类为例演示文本分类任务上预训练语言模型的使用。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
from transformers import pipeline

clf = pipeline('sentiment-analysis')
print(clf('Haha, today is a nice day!'))

print(clf(['The food is amazing', 'The assignment is weigh too hard',\
           'NLP is so much fun']))

clf = pipeline('zero-shot-classification')
print(clf(sequences=['A helicopter is flying in the sky',\
                     'A bird is flying in the sky'],
   candidate_labels=['animal', 'machine']))
```

下面演示两种文本生成任务上预训练语言模型的使用。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
generator = pipeline('text-generation')
print(generator('In this course, we will teach you how to'))

unmasker = pipeline('fill-mask')
print(unmasker('This course will teach you all about <mask> models.'))
```

输入任务“question-answering”，pipeline会自动返回默认的问答预训练语言模型“distilbert-base-cased-distilled-squad”，输入问题和上下文，就能得到答案。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
question_answerer = pipeline('question-answering')
print(question_answerer(question='Where do I graduate from?', 
    context="I received my bachlor\'s degree at Shanghai"+\
        "Jiao Tong University (SJTU)."))
```

输入任务“summarization”，pipeline会自动返回默认的预训练语言模型“sshleifer/distilbart-cnn-12-6”，输入一段文本，就能得到摘要。

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
summarizer = pipeline('summarization')
print(summarizer(
    """
    The 2022 Winter Olympics (2022年冬季奥林匹克运动会), officially 
    called the XXIV Olympic Winter Games (Chinese: 第二十四届冬季奥
    林匹克运动会; pinyin: Dì Èrshísì Jiè Dōngjì Àolínpǐkè Yùndònghuì) 
    and commonly known as Beijing 2022 (北京2022), was an international 
    winter multi-sport event held from 4 to 20 February 2022 in Beijing, 
    China, and surrounding areas with competition in selected events 
    beginning 2 February 2022.[1] It was the 24th edition of the Winter 
    Olympic Games. Beijing was selected as host city in 2015 at the 
    128th IOC Session in Kuala Lumpur, Malaysia, marking its second 
    time hosting the Olympics, and the last of three consecutive 
    Olympics hosted in East Asia following the 2018 Winter Olympics 
    in Pyeongchang County, South Korea, and the 2020 Summer Olympics 
    in Tokyo, Japan. Having previously hosted the 2008 Summer Olympics, 
    Beijing became the first city to have hosted both the Summer and 
    Winter Olympics. The venues for the Games were concentrated around 
    Beijing, its suburb Yanqing District, and Zhangjiakou, with some 
    events (including the ceremonies and curling) repurposing venues 
    originally built for Beijing 2008 (such as Beijing National 
    Stadium and the Beijing National Aquatics Centre). The Games 
    featured a record 109 events across 15 disciplines, with big air 
    freestyle skiing and women's monobob making their Olympic debuts 
    as medal events, as well as several new mixed competitions. 
    A total of 2,871 athletes representing 91 teams competed in the 
    Games, with Haiti and Saudi Arabia making their Winter Olympic 
    debut. Norway finished at the top of the medal table 
    for the second successive Winter Olympics, winning a total of 37 
    medals, of which 16 were gold, setting a new record for the 
    largest number of gold medals won at a single Winter Olympics. 
    The host nation China finished third with nine gold medals and 
    also eleventh place by total medals won, marking its most 
    successful performance in Winter Olympics history.[4]
    """
))
```

<!-- course-full-migration:hnlp:lesson8:end -->
