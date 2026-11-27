# 素材记录：Transformer 技能文章（2026-11-26 投喂）

- **素材**：《Transformer 与 Attention：从入门到深入》——系统覆盖
  Transformer 架构与 Attention 机制的完整学习指南（用户全文投喂，
  三模块：入门篇 / 深入篇 / Attention 机制专题 + 学习资源）
- **处理（2026-11-26）**：
  - ① 落盘为技能文档 `sources/content/skills/transformer.md` v1
    （公式 KaTeX 化、math = true、站内技能点交叉引用、资源节站内化）
  - ② 抽取技能点：查重后新增 **decode-strategy**（自回归解码策略，
    进阶，大模型应用与工程;模型与推理——Greedy/Beam/Top-p/Temperature
    全文原查无对应点）；transformer note 补充完善（三谱系/Pre-Norm/
    SwiGLU/MoE/Teacher Forcing/nanoGPT）；long-ctx note 补
    StreamingLLM/Infini-Attention。**不提取**（已有覆盖）：MoE/ViT/
    mamba/vlm/dl-gen/world-model/vla（点已建）；MQA/GQA/FlashAttention/
    稀疏注意力（tf-attention note）；RoPE/ALiBi（tf-pos note）；
    FP16/BF16/FP8（pt-amp）；DDP/ZeRO/FSDP/TP/PP（dist-train）；
    KV Cache/PagedAttention（infer-kv/vllm）；投机解码（spec-decode）；
    GPTQ/AWQ（quant）；知识蒸馏（distill）；BPE/SentencePiece
    （tokenization）；CLM/MLM（lm-objective）；LoRA/RLHF/DPO；RMSNorm
    （norm）；ResNet 残差（residual）；Label Smoothing（loss-func）；
    BertViz/TransformerLens/exBERT（分析工具不建点）；S4/Jamba
    （mamba note 级）；中文资讯源（机器之心已在库，新智元/PaperWeekly/
    夕小瑶无一手链接不登记）
  - ③ 外链登记：20 条一手资源入 resources.md（课程 3 / 视频 2 / 博客 4 /
    学术 3 / 社区 2 / 开源项目 6 + 教材 1）
  - 计数：技能 376→377（进阶 152 / 待攻克 323），资源 43→63

---

以下为用户投喂原文（原样归档，公式为原始形态）：

# Transformer 与 Attention：从入门到深入

本文定位：系统覆盖 Transformer 架构与 Attention 机制的完整学习指南，从基础概念到前沿进展，面向深度学习学习者与研究者。内容分为三大模块——入门篇、深入篇、Attention 机制专题，并附学习资源与路径建议。

## 1. 主题简介

Transformer 是 2017 年由 Google 团队在论文 Attention Is All You Need（Vaswani et al.）中提出的序列建模架构。它完全基于自注意力机制（Self-Attention），摒弃了传统 RNN/LSTM 的循环结构，实现了真正的并行计算与长距离依赖建模。

Transformer 的意义远超 NLP 领域——它已成为计算机视觉（ViT）、语音识别（Whisper）、多模态学习（CLIP / GPT-4V）、具身智能（RT-2 / OpenVLA）、蛋白质结构预测（AlphaFold2）等众多领域的基础架构。理解 Transformer 和 Attention 机制，是进入现代深度学习研究的必经之路。

前置知识建议：线性代数（矩阵运算、特征分解）、概率论（贝叶斯基础）、Python 与 PyTorch 基础编程。可先参考 L0-数学基础、L0-编程基础相关文档。

## 2. 第一部分：入门篇

### 2.1 Transformer 概述

2.1.1 什么是 Transformer：基于注意力机制的编码器-解码器架构，核心创新在于用 Self-Attention 替代了 RNN 的逐步传递信息方式。每个位置的 token 可以直接与序列中所有其他位置交互，计算复杂度从 O(n) 的路径长度降为 O(1)。

2.1.2 为什么需要 Transformer：RNN 的瓶颈（序列计算无法并行、长距离依赖衰减）；LSTM/GRU 的局限（门控缓解梯度消失但未根治、无法并行）；CNN 的不足（局部感受野限制全局建模）；Transformer 的优势（全连接注意力图全局交互、并行训练、位置编码保留顺序）。

2.1.3 历史脉络：Seq2Seq（Sutskever 2014）→ Attention 引入（Bahdanau 2015）→ Self-Attention（Cheng 2016）→ Transformer 诞生（Vaswani 2017）→ 预训练革命（BERT/GPT 2018）→ 大模型时代（GPT-3/4、LLaMA、Qwen）。

2.1.4 应用场景总览：NLP（翻译/生成/问答/摘要/代码）；CV（ViT 分类/DETR 检测/DiT 生成）；语音（Whisper/VALL-E）；多模态（CLIP/视频理解）；科学（AlphaFold2/分子生成/天气预报）；具身智能（RT-2/DriveDreamer/Pi0）。

### 2.2 Transformer 基础组件

- 词嵌入：V×d 矩阵，BPE/WordPiece/SentencePiece 解决 OOV
- 位置编码：Sinusoidal / 可学习 / RoPE / ALiBi
- Self-Attention：Attention(Q,K,V) = softmax(QK^T/√d_k)V；Q/K/V 语义；缩放因子防 softmax 饱和；复杂度 O(n²d)
- Multi-Head Attention：h 个子空间独立计算后拼接；d=512 配 8 head×64 维
- 残差连接 + LayerNorm：Pre-Norm（现代主流）vs Post-Norm（原始）
- FFN：两层全连接、4×d 中间维度、SwiGLU（现代）、知识存储位置（Geva 2021）
- 编码器（双向）/解码器（Masked Self-Attention + Cross-Attention）

### 2.3 完整架构与训练推理

- Encoder-Decoder 五步数据流
- 训练：Teacher Forcing / 标签平滑 / Warmup+余弦退火
- 生成策略：Greedy / Beam / Temperature / Top-p / Repetition Penalty

### 2.4 预训练与微调范式

- 任务：MLM（BERT）/ NSP（效果有限）/ CLM（GPT）/ Span Corruption（T5/BART）
- 微调：全参 / PEFT（LoRA/Adapter/Prefix/P-Tuning v2）/ 指令微调 / RLHF/DPO
- 经典模型：BERT / GPT-1/2/3 / T5

### 2.5 入门实践

- 最小实现四步：SDPA → MHA → Block → 堆叠
- nanoGPT（Karpathy ~300 行）最佳起点
- 实验：IWSLT 翻译 / 字符级 GPT / Attention 可视化 / 位置编码对比

## 3. 第二部分：深入篇

### 3.1 架构变体全景

- Encoder-only：BERT / RoBERTa / ALBERT / DeBERTa（解耦注意力）
- Decoder-only（主流）：GPT / LLaMA（RoPE+SwiGLU+RMSNorm）/ Qwen / Mistral（SWA+MoE）/ DeepSeek（MLA）
- Encoder-Decoder：T5 / BART
- ViT：ViT / DeiT / Swin / MAE / DINOv2
- 多模态：CLIP / BLIP-2（Q-Former）/ LLaVA / Qwen-VL
- 状态空间与混合：S4 / Mamba / Jamba / Zamba / RecurrentGemma / Hymba
- MoE：Mixtral 8x7B / DeepSeek-MoE / 路由策略（Top-K/Expert Choice/LB Loss）

### 3.2 高效训练技术

- 混合精度：FP16（需 Loss Scaling）/ BF16 / FP8
- 分布式：DDP / ZeRO 1-2-3 / FSDP / TP / PP / SP
- 显存：Gradient Checkpointing / CPU Offloading / Ring Attention

### 3.3 高效推理技术

- KV Cache（线性增长瓶颈）
- PagedAttention（vLLM，吞吐 2-4×）
- 投机解码（2-3×，分布一致）
- 量化：GPTQ / AWQ / SmoothQuant / GGUF
- 其他：Continuous Batching / Prefix Caching / 蒸馏 / FlashAttention

### 3.4 长上下文技术

- 位置编码扩展：RoPE 线性插值 / YaRN / LongRoPE / NTK-aware
- 注意力扩展：SWA / StreamingLLM（Attention Sink）/ Landmark / Sparse
- 记忆与压缩：Compressive / Memorizing / Infini-Attention（1M+）

### 3.5 新兴方向

- DiT（DiT/U-ViT/Sora）
- 世界模型 Transformer（GAIA-1/DriveDreamer/UniSim）
- VLA Transformer（RT-2/OpenVLA/Octo/Pi0 55 维动作）

## 4. 第三部分：Attention 机制专题

### 4.1 基础理论

- SDPA 五步推导（相似度/缩放/掩码/归一化/加权求和）
- 加性（Bahdanau）vs 乘性（Luong）
- Self / Cross / Causal Self-Attention
- 掩码：Padding / Causal / Sliding Window

### 4.2 MHA 系列

MHA/MQA/GQA/MLA 对比表（KV Cache 从最大到极小 ~95% 压缩）；选型：≤7B MHA、≥13B GQA、极致效率 MLA。

### 4.3 稀疏与高效 Attention

- O(n²) 瓶颈
- 稀疏：Longformer/BigBird / Linformer / Performer / Cluster
- FlashAttention v1/v2/v3（IO 感知，tiling，A100 50-73% 理论 FLOPs）

### 4.4 位置编码深入

- 绝对：Sinusoidal / Learned
- 相对：Transformer-XL / T5 偏置
- RoPE：f(q,m)·f(k,n)=g(q,k,m-n)
- ALiBi：score_ij = q_i^T k_j − m·|i−j|

### 4.5 变体与应用模式

- 层级注意力（HAN）
- Cross-Attention 多模态（BLIP-2 Q-Former / Flamingo Gated XA）
- 具身：Action Attention（Pi0/RynnVLA）/ 空间注意力 / 多机器人

### 4.6 可视化与可解释性

- Attention Map（head 模式差异、深浅层分布）
- 工具：BertViz / TransformerLens / exBERT / Attention Rollout
- 注意：Attention ≠ 重要性（Jain & Wallace 2019）

## 5. 推荐学习资源

- 经典论文 13 篇：Attention Is All You Need / BERT / GPT-2 / T5 / GPT-3 / ViT / CLIP / RoPE / FlashAttention / LLaMA / Mamba / Mixtral / DeepSeek-V2/V3
- 教材课程：d2l（李沐）/ CS224N / CS25 / 李宏毅 / Karpathy Zero to Hero / Goodfellow
- 博客：Illustrated Transformer / Illustrated GPT-2 / Lilian Weng / 3Blue1Brown / Annotated Transformer
- 代码库：nanoGPT / HF Transformers / xformers / vLLM / llama.cpp / minbpe
- 论文跟踪：arXiv / Papers with Code / HF Daily Papers / Semantic Scholar
- 中文：机器之心 / 新智元 / PaperWeekly / 夕小瑶的卖萌屋
