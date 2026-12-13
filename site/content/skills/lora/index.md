+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LoRA / QLoRA"
skill_id = "lora"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:15"
version = 4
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

<!-- course-full-migration:happy-llm:ch6-6.3 -->
## 第六章 大模型训练流程实践：6.3 高效微调

#### 6.3 高效微调

在前面几节，我们详细介绍了基于 Transformers 框架对模型进行 Pretrain、SFT 以及 RLHF 的原理和实践细节。但是，由于 LLM 参数量大，训练数据多，通过上述方式对模型进行训练（主要指 SFT 及 RLHF）需要调整模型全部参数，资源压力非常大。对资源有限的企业或课题组来说，如何高效、快速对模型进行领域或任务的微调，以低成本地使用 LLM 完成目标任务，是非常重要的。

#### 6.3.1 高效微调方案

针对全量微调的昂贵问题，目前主要有两种解决方案：

**Adapt Tuning**。即在模型中添加 Adapter 层，在微调时冻结原参数，仅更新 Adapter 层。

具体而言，其在预训练模型每层中插入用于下游任务的参数，即 Adapter 模块，在微调时冻结模型主体，仅训练特定于任务的参数，如图6.8所示。

![alt text](/img/happy-llm/6-images/3-1.png)

每个 Adapter 模块由两个前馈子层组成，第一个前馈子层将 Transformer 块的输出作为输入，将原始输入维度 $d$ 投影到 $m$，通过控制 $m$ 的大小来限制 Adapter 模块的参数量，通常情况下 $m << d$。在输出阶段，通过第二个前馈子层还原输入维度，将 $m$ 重新投影到 $d$，作为 Adapter 模块的输出(如上图右侧结构)。

LoRA 事实上就是一种改进的 Adapt Tuning 方法。但 Adapt Tuning 方法存在推理延迟问题，由于增加了额外参数和额外计算量，导致微调之后的模型计算速度相较原预训练模型更慢。

**Prefix Tuning**。该种方法固定预训练 LM，为 LM 添加可训练，任务特定的前缀，这样就可以为不同任务保存不同的前缀，微调成本也小。具体而言，在每一个输入 token 前构造一段与下游任务相关的 virtual tokens 作为 prefix，在微调时只更新 prefix 部分的参数，而其他参数冻结不变。

也是目前常用的微量微调方法的 Ptuning，其实就是 Prefix Tuning 的一种改进。但 Prefix Tuning 也存在固定的缺陷：模型可用序列长度减少。由于加入了 virtual tokens，占用了可用序列长度，因此越高的微调质量，模型可用序列长度就越低。

#### 6.3.2 LoRA 微调

如果一个大模型是将数据映射到高维空间进行处理，这里假定在处理一个细分的小任务时，是不需要那么复杂的大模型的，可能只需要在某个子空间范围内就可以解决，那么也就不需要对全量参数进行优化了，我们可以定义当对某个子空间参数进行优化时，能够达到全量参数优化的性能的一定水平（如90%精度）时，那么这个子空间参数矩阵的秩就可以称为对应当前待解决问题的本征秩（intrinsic rank）。

预训练模型本身就隐式地降低了本征秩，当针对特定任务进行微调后，模型中权重矩阵其实具有更低的本征秩（intrinsic rank）。同时，越简单的下游任务，对应的本征秩越低。（[Intrinsic Dimensionality Explains the Effectiveness of Language Model Fine-Tuning](https://arxiv.org/abs/2012.13255)）因此，权重更新的那部分参数矩阵尽管随机投影到较小的子空间，仍然可以有效的学习，可以理解为针对特定的下游任务这些权重矩阵就不要求满秩。我们可以通过优化密集层在适应过程中变化的秩分解矩阵来间接训练神经网络中的一些密集层，从而实现仅优化密集层的秩分解矩阵来达到微调效果。

例如，假设预训练参数为 $\theta^D_0$，在特定下游任务上密集层权重参数矩阵对应的本征秩为 $\theta^d$，对应特定下游任务微调参数为 $\theta^D$，那么有：

$$\theta^D = \theta^D_0 + \theta^d M$$

这个 $M$ 即为 LoRA 优化的秩分解矩阵。

想对于其他高效微调方法，LoRA 存在以下优势：

1. 可以针对不同的下游任务构建小型 LoRA 模块，从而在共享预训练模型参数基础上有效地切换下游任务。
2. LoRA 使用自适应优化器（Adaptive Optimizer），不需要计算梯度或维护大多数参数的优化器状态，训练更有效、硬件门槛更低。
3. LoRA 使用简单的线性设计，在部署时将可训练矩阵与冻结权重合并，不存在推理延迟。
4. LoRA 与其他方法正交，可以组合。

因此，LoRA 成为目前高效微调 LLM 的主流方法，尤其是对于资源受限、有监督训练数据受限的情况下，LoRA 微调往往会成为 LLM 微调的首选方法。

#### 6.3.3 LoRA 微调的原理

##### （1）低秩参数化更新矩阵

LoRA 假设权重更新的过程中也有一个较低的本征秩，对于预训练的权重参数矩阵 $W0 \in R^{d \times k}$ ($d$ 为上一层输出维度，$k$ 为下一层输入维度)，使用低秩分解来表示其更新：

$$W_0 + {\Delta}W = W_0 + BA \space\space  where \space B \in R^{d \times r}, A \in R^{r \times k}$$

在训练过程中，$W_0$ 冻结不更新，$A$、$B$ 包含可训练参数。

因此，LoRA 的前向传递函数为：

$$h = W_0 x + \Delta W x = W_0 x + B A x$$

在开始训练时，对 $A$ 使用随机高斯初始化，对 $B$ 使用零初始化，然后使用 Adam 进行优化。

训练思路如图6.9所示：

![alt text](/img/happy-llm/6-images/3-2.jpg)

##### （2）应用于 Transformer

在 Transformer 结构中，LoRA 技术主要应用在注意力模块的四个权重矩阵：$W_q$、$W_k$、$W_v$、$W_0$，而冻结 MLP 的权重矩阵。

通过消融实验发现同时调整 $W_q$ 和 $W_v$ 会产生最佳结果。

在上述条件下，可训练参数个数为：

$$\Theta = 2 \times L_{LoRA} \times d_{model} \times r$$

其中，$L_{LoRA}$ 为应用 LoRA 的权重矩阵的个数，$d_{model}$ 为 Transformer 的输入输出维度，$r$ 为设定的 LoRA 秩。

一般情况下，r 取到 4、8、16。

#### 6.3.4 LoRA 的代码实现

目前一般通过 peft 库来实现模型的 LoRA 微调。peft 库是 huggingface 开发的第三方库，其中封装了包括 LoRA、Adapt Tuning、P-tuning 等多种高效微调方法，可以基于此便捷地实现模型的 LoRA 微调。

本文简单解析 peft 库中的 LoRA 微调代码，简单分析 LoRA 微调的代码实现。

##### （1）实现流程

LoRA 微调的内部实现流程主要包括以下几个步骤：

1. 确定要使用 LoRA 的层。peft 库目前支持调用 LoRA 的层包括：nn.Linear、nn.Embedding、nn.Conv2d 三种。

2. 对每一个要使用 LoRA 的层，替换为 LoRA 层。所谓 LoRA 层，实则是在该层原结果基础上增加了一个旁路，通过低秩分解（即矩阵 $A$ 和矩阵 $B$）来模拟参数更新。

3. 冻结原参数，进行微调，更新 LoRA 层参数。

##### （2）确定 LoRA 层

在进行 LoRA 微调时，首先需要确定 LoRA 微调参数，其中一个重要参数即是 target_modules。target_modules 一般是一个字符串列表，每一个字符串是需要进行 LoRA 的层名称，例如：

```python
target_modules = ["q_proj","v_proj"]
```

这里的 q_proj 即为注意力机制中的 $W_q$， v_proj 即为注意力机制中的 $W_v$。我们可以根据模型架构和任务要求自定义需要进行 LoRA 操作的层。

在创建 LoRA 模型时，会获取该参数，然后在原模型中找到对应的层，该操作主要通过使用 re 对层名进行正则匹配实现：

```python
# 找到模型的各个组件中，名字里带"q_proj"，"v_proj"的
target_module_found = re.fullmatch(self.peft_config.target_modules, key)
# 这里的 key，是模型的组件名
```

##### （3）替换 LoRA 层

对于找到的每一个目标层，会创建一个新的 LoRA 层进行替换。

LoRA 层在具体实现上，是定义了一个基于 Lora 基类的 Linear 类，该类同时继承了 nn.Linear 和 LoraLayer。LoraLayer 即是 Lora 基类，其主要构造了 LoRA 的各种超参：

```python
class LoraLayer:
    def __init__(
        self,
        r: int, # LoRA 的秩
        lora_alpha: int, # 归一化参数
        lora_dropout: float, # LoRA 层的 dropout 比例
        merge_weights: bool, # eval 模式中，是否将 LoRA 矩阵的值加到原权重矩阵上
    ):
        self.r = r
        self.lora_alpha = lora_alpha
        # Optional dropout
        if lora_dropout > 0.0:
            self.lora_dropout = nn.Dropout(p=lora_dropout)
        else:
            self.lora_dropout = lambda x: x
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
        self.disable_adapters = False

```
nn.Linear 就是 Pytorch 的线性层实现。Linear 类就是具体的 LoRA 层，其主要实现如下：

```python
class Linear(nn.Linear, LoraLayer):
    # LoRA 层
    def __init__(
        self,
        in_features: int,
        out_features: int,
        r: int = 0,
        lora_alpha: int = 1,
        lora_dropout: float = 0.0,
        fan_in_fan_out: bool = False, 
        merge_weights: bool = True,
        **kwargs,
    ):
        # 继承两个基类的构造函数
        nn.Linear.__init__(self, in_features, out_features, **kwargs)
        LoraLayer.__init__(self, r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout, merge_weights=merge_weights)

        self.fan_in_fan_out = fan_in_fan_out
        # Actual trainable parameters
        if r > 0:
            # 参数矩阵 A
            self.lora_A = nn.Linear(in_features, r, bias=False)
            # 参数矩阵 B
            self.lora_B = nn.Linear(r, out_features, bias=False)
            # 归一化系数
            self.scaling = self.lora_alpha / self.r
            # 冻结原参数，仅更新 A 和 B
            self.weight.requires_grad = False
        # 初始化 A 和 B
        self.reset_parameters()
        if fan_in_fan_out:
            self.weight.data = self.weight.data.T

```

替换时，直接将原层的 weight 和 bias 复制给新的 LoRA 层，再将新的 LoRA 层分配到指定设备即可。

##### （4）训练

实现了 LoRA 层的替换后，进行微调训练即可。由于在 LoRA 层中已冻结原参数，在训练中只有 A 和 B 的参数会被更新，从而实现了高效微调。训练的整体过程与原 Fine-tune 类似，此处不再赘述。由于采用了 LoRA 方式，forward 函数也会对应调整：

```python
    def forward(self, x: torch.Tensor):
        if self.disable_adapters:
            if self.r > 0 and self.merged:
                self.weight.data -= (
                    transpose(self.lora_B.weight @ self.lora_A.weight, self.fan_in_fan_out) * self.scaling
                )
                self.merged = False

            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
        '''主要分支'''
        elif self.r > 0 and not self.merged:
            result = F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)
            if self.r > 0:
                result += self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
            return result
        else:
            return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

```
上述代码由于考虑到参数合并问题，有几个分支，此处我们仅阅读第二个分支即 elif 分支即可。基于 LoRA 的前向计算过程如前文公式所示，首先计算原参数与输入的乘积，再加上 A、B 分别与输入的乘积即可。

#### 6.3.5 使用 peft 实现 LoRA 微调

peft 进行了很好的封装，支持我们便捷、高效地对大模型进行微调。此处以第二节的 LLM SFT 为例，简要介绍如何使用 peft 对大模型进行微调。如果是应用在 RLHF 上，整体思路是一致的。

首先加载所需使用库：

```python
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from peft import get_peft_model, LoraConfig, TaskType, PeftModel
from transformers import Trainer
```

其次加载原模型与原 tokenizer，此处和第二节一致：

```python
# 加载基座模型
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModel.from_pretrained(
    MODEL_PATH, trust_remote_code=True
)
```

接着，设定 peft 参数：

```python
peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            r=8,
            lora_alpha=32,
            lora_dropout=0.1,
        )
```

注意，对不同的模型，LoRA 参数可能有所区别。例如，对于 ChatGLM，无需指定 target_modeules，peft 可以自行找到；对于 BaiChuan，就需要手动指定。task_type 是模型的任务类型，大模型一般都是 CAUSAL_LM 即传统语言模型。

然后获取 LoRA 模型：

```python
model = get_peft_model(model, peft_config)
```

此处的 get_peft_model 的底层操作，即为上文分析的具体实现。

最后使用 transformers 提供的 Trainer 进行训练即可，训练占用的显存就会有大幅度的降低：

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset= IterableWrapper(train_dataset),
    tokenizer=tokenizer
)
trainer.train()
```

如果是应用在 DPO、KTO 上，则也相同的加入 LoRA 参数并通过 `get_peft_model` 获取一个 LoRA 模型即可，其他的不需要进行任何修改。但要注意的是，LoRA 微调能够大幅度降低显卡占用，且在下游任务适配上能够取得较好的效果，但如果是需要学习对应知识的任务，LoRA 由于只调整低秩矩阵，难以实现知识的注入，一般效果不佳，因此不推荐使用 LoRA 进行模型预训练或后训练。

## 推荐学习资源

- [LoRA 原论文：Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [QLoRA 原论文：Efficient Finetuning of Quantized LLMs](https://arxiv.org/abs/2305.14314)
- [Hugging Face PEFT 文档：LoRA](https://huggingface.co/docs/peft/conceptual_guides/lora)
- [AdaLoRA 原论文](https://arxiv.org/abs/2303.10512)

## 关联技能点

→ `sft`、`rlhf`、`dpo`、`safety-align`、`rlvr`、`quant`
