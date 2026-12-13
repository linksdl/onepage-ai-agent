+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LoRA / QLoRA"
skill_id = "lora"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "LoRA / QLoRA 参数高效微调：冻结底座权重，用一对低秩矩阵拟合参数更新量，训练只动极小一部分参数、推理可合并零延迟。含低秩分解原理与初始化门道、rank/alpha/target_modules 选型、QLoRA 的 NF4+双重量化+分页优化器三件套、AdaLoRA/DoRA 等变体、PEFT 库实战与显存优化。"
math = true
+++

# LoRA / QLoRA 参数高效微调

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`lora`

## 技能概述

LoRA（Low-Rank Adaptation）是一类**参数高效微调**（PEFT, Parameter-Efficient Fine-Tuning）方法。它的核心主张是：全量微调时模型权重的实际变化量 $\Delta W$ 本身就具有很低的"内在秩"，所以不必更新整个 $d \times k$ 的大矩阵，只要用两个小矩阵 $B \in \mathbb{R}^{d \times r}$、$A \in \mathbb{R}^{r \times k}$（$r \ll d,k$）相乘去拟合这个变化量就够了。

训练时把预训练权重 $W_0$ 完全冻结，只更新 $A$ 和 $B$；推理时把学到的 $BA$ 加回 $W_0$，得到一个结构完全不变的模型——**既省了训练参数，又不增加任何推理延迟**。

一句话记住 LoRA：**冻结主干，旁路学增量，训完把增量折回去**。

QLoRA 则是在 LoRA 之上再加一层量化：把冻结的底座用 4-bit 精度装进显存，只让适配器保持高精度可训练，从而把微调大模型所需的显存再压低一个数量级——消费级单卡也能微调数十亿参数的模型。

## 为什么需要 PEFT

面对下游任务，全量微调（Full Fine-Tuning）要更新模型每一个参数，成本极高；而只冻结大部分层、微调最后几层，效果又往往不够。PEFT 就是在"效果"与"成本"之间找平衡：**冻结底座的绝大部分参数，只训练一小部分，用少量参数换取接近全量微调的效果**。

除了省显存、省存储，PEFT 还有一个常被追问的好处——**缓解灾难性遗忘**：底座参数不动，模型预训练阶段学到的通用知识就不容易被覆盖。

参数高效微调方法大体分四类，面试常要求归类：

| 类别 | 代表方法 | 做法 |
| --- | --- | --- |
| 增加额外参数 | Adapter、Prefix Tuning、Prompt Tuning | 在层间或输入侧插入可训练的小结构/软提示 |
| 选取部分参数更新 | BitFit | 只训练 bias 等极少量原有参数 |
| 引入重参数化 | **LoRA**、AdaLoRA、QLoRA | 用低秩分解重参数化权重增量 |
| 混合式 | MAM Adapter、UniPELT | 组合上述多种机制 |

在这几类里，LoRA 脱颖而出靠三点：**低秩的思想足够直观、很多场景下效果能打平全量微调、推理阶段可以完全合并而不引入额外计算**。相比之下，Adapter 和 Prefix/Prompt Tuning 因为要在前向路径里保留额外结构或占用序列长度，推理通常会变慢。

## LoRA 的核心：低秩分解

所谓"冻结主干、旁路学增量"，就是在原权重 $W_0$ 旁并一条支路：输入 $x$ 先经 $A$ 降维到 $r$，再经 $B$ 升维回原维度，两条路相加作为输出。

$$h = W_0 x + \Delta W x = W_0 x + \frac{\alpha}{r}\, B A x$$

其中 $W_0 \in \mathbb{R}^{d \times k}$ 冻结不动，$A \in \mathbb{R}^{r \times k}$、$B \in \mathbb{R}^{d \times r}$ 可训练，缩放系数 $\frac{\alpha}{r}$ 用来调节增量的量级。

```mermaid
flowchart LR
  X[输入 x] --> W0[冻结权重 W0]
  X --> A[降维矩阵 A<br/>k→r]
  A --> B[升维矩阵 B<br/>r→d]
  W0 --> PLUS((+))
  B --> PLUS
  PLUS --> H[输出 h]
  style W0 stroke-dasharray: 5 5
```

参数量的差距是数量级的。全量微调要训练 $d \times k$ 个参数，而 LoRA 只需 $r(d+k)$ 个：

$$
\frac{r(d+k)}{d \cdot k} \ll 1 \qquad (r \ll d,\,k)
$$

以 4096×4096 的注意力投影矩阵为例，$r=8$ 时 LoRA 只需约 6.5 万参数，是全量的 0.4% 左右。

**为什么低秩就够？** 关键洞察是"本征维度"（intrinsic dimension）假说：微调时真正起作用的参数变化落在一个低维子空间里，$\Delta W$ 的秩远小于其维度。论文把 $r$ 从 1 测到 64，发现 $r$ 在 4–8 之间效果就趋于饱和，继续加大秩几乎不再提升——这正是"增量低秩"的直接证据。

## 初始化的门道：为什么 B 必须全零

LoRA 的初始化不是随意选的：**$A$ 用高斯分布初始化，$B$ 初始化为全零矩阵**。这样训练一开始 $BA = 0$，旁路输出为零，模型行为与原始底座完全一致，不会在第一步就引入噪声破坏预训练知识。

这里有个经典追问——**为什么不把 A、B 都初始化为零，或都做高斯初始化？**

- 若 $A$、$B$ 全零：和深度网络全零初始化一样，所有神经元功能等价，梯度难以区分，容易梯度消失、学不动。
- 若 $A$、$B$ 都高斯：训练刚开始就可能产生一个过大的 $\Delta W$，引入大量噪声，模型难以收敛。
- 一高一零：既保证起点输出不变（增量为零），又让梯度能正常流动、真正开始学习后顺利收敛。

推理阶段则可以把 $W = W_0 + \frac{\alpha}{r}BA$ 预先合并成一个矩阵，前向时不再走旁路，**因此 LoRA 几乎不增加推理延迟**。合并后若要切换任务，只要减去旧的 $B_1A_1$、换上新的 $B_2A_2$ 即可——这就是所谓"可插拔"的多任务热切换，一个底座服务多个下游任务。

## rank、alpha 与目标矩阵怎么选

这是实战和面试最高频的一组问题，几个结论直接记住：

| 超参 | 结论 |
| --- | --- |
| rank $r$ | 单一下游任务常取 4–8 即可饱和；指令微调因任务分布更广，建议在 8 以上再测 |
| alpha $\alpha$ | 本质是缩放系数，作用类似学习率；经验做法是令 $\alpha = r$，只调 lr 以简化搜索 |
| target_modules | 不要把所有预算押在单个矩阵上；把可训练参数**平均分配到 $W_q$、$W_k$ 等多种矩阵**效果最好，即使 $r=4$ 也能学到足够信息 |
| 过拟合 | 减小 $r$、扩充数据、加大权重衰减或 LoRA 层的 dropout |

以 LLaMA 为例，若要覆盖注意力与 FFN 的全部投影，目标模块通常写成 `q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj`；不同模型命名不同，ChatGLM 里对应的注意力投影叫 `query_key_value`，照搬模块名会直接报错。

一个容易被问倒的细节：**LoRA 能改变知识吗？** 由于低秩约束，LoRA 更像是在"调风格、调行为"，很难对模型知识做决定性改写；真要注入大量新知识，还是要靠全量微调或继续预训练。数据量充足（如万条以上）且算力允许时，全量微调效果通常更稳。另外要注意，LoRA **不一定省训练时间**——它省的是显存和存储，反向传播仍要走完整底座。

## QLoRA：把显存再压一个量级

QLoRA 的思路是：把冻结的底座用 4-bit 量化后装进显存，只在量化权重上通过反向传播训练高精度的小适配器。它靠三件套实现"又省又稳"：

1. **4-bit NormalFloat（NF4）**：针对正态分布权重设计的 4-bit 数据格式，按分位数分桶，是信息论意义上的最优量化格式，比普通 INT4 更贴合模型权重的分布。
2. **双重量化（Double Quantization）**：对量化时产生的量化常数本身再做一次量化，平均每参数再省约 0.4 bit。
3. **分页优化器（Paged Optimizer）**：显存出现峰值时，把优化器状态自动换页到 CPU 内存，防止 OOM 崩溃。

效果口径上，单张 24G 显卡（如 4090）可微调数百亿参数的模型，48G 可上更大规模。代价是训练速度通常慢于普通 LoRA——量化/反量化的开销换来了显存的大幅下降。

显存占用可以拆成两部分来理解，优化手段也一一对应：

- **静态显存**：基本由模型参数量级决定 → 用 4-bit / 8-bit 量化压缩。
- **动态显存**：前向传播中为反向计算保存的激活值，随 batch size 和序列长度增长 → 用**梯度检查点**（gradient checkpointing）以时间换空间，配合缩短训练序列。

## AdaLoRA 与近两年新变体

标准 LoRA 给所有权重矩阵分配相同的秩，但不同矩阵的重要性并不一样，AdaLoRA 就是针对这点做的改进：它按**重要性评分动态分配参数预算**，给关键的增量矩阵更高的秩以捕捉任务特定信息，给不重要的矩阵降秩以防止过拟合、节省算力。

近两年面试里开始出现的新名词，能说出各自想解决什么问题即可：

| 变体 | 核心改进 |
| --- | --- |
| **DoRA** | 把权重增量拆成"幅度 + 方向"两部分，方向用 LoRA 更新、幅度单独学，弥补低秩在幅度调整上的损失 |
| **PiSSA** | 用底座权重主奇异分量来初始化 A、B，而非随机初始化，收敛更快 |
| **S-LoRA** | 面向服务的系统工程，支持海量 LoRA 适配器的高并发热切换与批处理 |

## 实战：PEFT 库配置与显存优化

Hugging Face 的 `peft` 库把上述机制封装好了，一个典型的 LoRA 配置如下：

```python
from peft import LoraConfig, get_peft_model

config = LoraConfig(
    r=8,                          # 秩
    lora_alpha=16,                # 缩放系数，常取 2*r 或直接等于 r
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",                  # none / all / lora_only
    task_type="CAUSAL_LM",
)
model = get_peft_model(model, config)
```

几个参数要点：`lora_alpha` 做 $\alpha/r$ 归一化，目的是改 $r$ 时不必重调学习率；`modules_to_save` 可以指定除 LoRA 外还需训练并保存的层；`bias` 控制 bias 是否参与训练。

若显存吃紧，可在加载底座时开 8-bit 量化并启用梯度检查点：

```python
model = AutoModel.from_pretrained(
    "THUDM/chatglm3-6b",
    load_in_8bit=True,            # 量化主要省静态显存
    torch_dtype=torch.float16,
    device_map="auto",
)
model = prepare_model_for_int8_training(model)  # LN/输出层保留 FP32 + 开梯度检查点
```

这里有个易混点：`load_in_8bit` 的量化主要用于省显存，而 8-bit 优化器（量化 optimizer state）是另一回事，别搞混。`prepare_model_for_int8_training` 会把 LayerNorm 和输出层保留 FP32，以保证训练稳定性与解码时的采样质量。

训练结束只需保存 $A$、$B$ 这几个小矩阵（通常几十 MB），而不是整份模型权重；加载时把它们挂回同一个底座即可。

## 常见陷阱与面试追问链

- **手撕前向**：能写出 $h = W_0x + \frac{\alpha}{r}BAx$，并解释 B 初始化为 0 是为了让训练起点等于原模型。
- **追问链**：为什么低秩有效（增量本征维度低）→ rank 取多大合适（4–8 饱和，指令微调上调）→ 为什么推理零延迟（BA 预合并进 $W_0$）→ QLoRA 为何还要双重量化（连量化常数也占显存）。
- **概念辨析**：LoRA 省的是显存/存储，不一定省训练时间；它改行为而非改知识；这些缺点全量微调都能补上，只是成本高。
- **继续训练**：已有 LoRA 想喂新数据，通常是把它与底座合并后继续训练，并在新数据里掺入部分旧数据以保留能力，而不是每次从头训。
- **多目标服务**：多个任务不要把权重合并成一份，应保持各套 LoRA 独立、前向时按需叠加，实现热切换。

## 推荐学习资源

- [LoRA 原论文：Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA 原论文：Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT 文档：LoRA](https://huggingface.co/docs/peft/conceptual_guides/lora)
- [AdaLoRA 原论文](https://arxiv.org/abs/2303.10512)

## 关联技能点

→ `sft`、`rlhf`、`dpo`、`safety-align`、`rlvr`、`quant`
