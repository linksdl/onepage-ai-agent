+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SFT"
skill_id = "sft"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:14"
version = 17
description = "监督微调 SFT：用高质量指令-回答对教大模型「如何遵循指令、如何对话」，学的是行为格式而非知识注入。含预训练与 SFT 的区别、指令数据构建、损失掩码、灾难性遗忘、Base/Chat 底座选型、超参配置与 loss spike 排查。"
math = true
+++

# SFT 监督微调

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`sft`

## 技能概述

监督微调（Supervised Fine-Tuning，SFT）在大模型训练链路中处在**预训练之后、对齐之前**：用人工标注的高质量「指令—回答」对，教基础模型学会遵循指令、按人类期望的格式与语气作答。

一个最关键、最常被面试官追问的认知：**SFT 学的是"行为"，不是"知识"**。知识主要在预训练阶段注入；SFT 的作用是把模型已经具备的能力"解锁"出来、对齐到对话与任务格式上。抱着"灌注领域知识"的目的去做 SFT，往往适得其反——数据量太少，反而把模型"训傻"。

一句话记住 SFT：**预训练教会模型"懂什么"，SFT 教会模型"怎么答"**。

## SFT 在训练链路中的位置

完整的大模型训练通常分三段，SFT 是承上启下的中间环节：

```mermaid
flowchart LR
  A[预训练 Pretrain<br/>海量无监督文本<br/>注入知识] --> B[基础模型 Base]
  B --> C[SFT 监督微调<br/>高质量指令对<br/>解锁指令遵循能力]
  C --> D[对话模型 Chat]
  D --> E[对齐 RLHF/DPO<br/>人类偏好对齐]
  E --> F[最终模型]
```

- **预训练**：在海量无监督语料上做 Next Token Prediction，知识固化进参数。
- **SFT**：在有监督的问答对上继续训练，让通用知识与具体任务要求结合。
- **对齐**：用人类反馈（RLHF / DPO）进一步优化输出，使其更符合人类偏好。

面试常考的链路题："想让模型学某领域知识，该预训练还是微调？"——正解是**两者结合**：先用篇章数据做继续预训练（Continue Pretrain）获取广泛知识，再用问答数据做 SFT 教会它按任务作答；若样本集小、领域与底座分布接近，只做 SFT 也能注入一定知识。

## 预训练与 SFT 到底差在哪

两者底层都是 decoder-only 的语言模型训练、都在更新参数，差别在**数据构造**和**损失计算的范围**。

以"描述计算机主板的功能"为例：

- **预训练**：把问题和答案拼成连续文本，用前面的词预测后面的词，**问句和答句的 loss 都算**。
- **SFT**：构造成「输入：问题 `[BOS]` 答案 `[EOS]`」，计算损失时**只算答句部分，问句全部忽略**。

这正是损失掩码（loss mask）的由来——把 prompt 位置的标签设为 `-100`（PyTorch 交叉熵的忽略值），只在 answer token 上回传梯度：

$$
\mathcal{L}_{\text{SFT}} = -\frac{1}{|A|}\sum_{t \in A} \log\, P\big(y_t \mid x,\, y_{<t};\,\theta\big)
$$

其中 $x$ 是 prompt（instruction + input），$y$ 是回答，$A$ 是回答 token 的位置集合。多轮对话同理：所有问句的 loss 都被忽略，只对每一轮的答句计算。

## 指令数据怎么构建

数据质量决定 SFT 效果的上限——"数据的高度决定模型效果的高度"。构建时把握三条原则：

| 原则 | 要点 |
| --- | --- |
| 代表性 | 选择多个有代表性的任务，覆盖目标场景 |
| 数据量 | 每任务实例数不宜过多（数百量级），过多易过拟合；总量通常几千到几万 |
| 配比平衡 | 平衡不同任务比例，限制数据集容量，防止大任务压倒整体分布 |

一条指令样本通常由三部分组成：`instruction`（指令）、`input`（输入文本，可为空）、`output`（期望回答）。构造时把 instruction 与 input 拼接作为 source，把 output（前后加 BOS/EOS）作为 target。不同模型的 prompt 模板不同，务必遵循底座模型的官方格式：

```python
IGNORE_INDEX = -100

# 一条样本：prompt + answer
prompt = "解释什么是过拟合。"
answer = "过拟合指模型在训练集上表现很好，但在新数据上泛化能力下降……"

prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
answer_ids = tokenizer(answer + tokenizer.eos_token, add_special_tokens=False)["input_ids"]

input_ids = prompt_ids + answer_ids
# 关键：prompt 位置全部置 -100，只让模型学习 answer 部分
labels = [IGNORE_INDEX] * len(prompt_ids) + answer_ids
```

注意三个坑：① 特殊 token（BOS/EOS/GMASK 等）的使用因模型而异；② 除 `input_ids`/`labels` 外，个别模型还需额外输入（如 ChatGLM 的 `[gMASK]`、CPM-Bee 的 span/length）；③ 有的模型内部自动做 `logits=logits[:-1], labels=labels[1:]` 的错位，有的需要手动处理。

## 灾难性遗忘与缓解

用领域数据微调后，模型通用能力下降是常见现象——学了新知识，几乎彻底遗忘旧能力。

- **成因**：领域数据单一、量少、学习率过高，破坏底座原有参数分布。
- **缓解**：在领域训练时**混入通用数据**（replay），领域:通用比例常在 **1:5 ~ 1:10** 之间；同时把学习率调低（如 `2e-5` 或更小，不高于预训练学习率）。

另一种做法是把 SFT 数据拼成文档格式，在继续预训练阶段一起喂进去（多任务指令预训练 MIP），让模型在预训练时就理解下游任务，再做指令精调。

## Base 还是 Chat 做底座

这是资源选型题，判断标准是**数据量与算力**：

| 场景 | 建议底座 |
| --- | --- |
| 数据 < 10k、算力有限 | Chat 模型（已有指令遵循能力，少量数据即可适配） |
| 数据 ≈ 100k、算力充足 | Base 模型（可更充分拟合自己的数据，上限更高） |

在 Chat 模型上做 SFT 时，**必须遵循它原有的系统指令和数据输入格式**；且不建议全量参数训练，否则原始能力遗忘较多——这正是 LoRA 等参数高效微调的价值所在。

全参微调的显存可以粗估：n B 参数的模型，最低约需 **16~20 × n GB** 显存（不开 CPU offload）。7B 模型全参微调约需 8 卡 A100；改用 LoRA 后单张 3090 即可起步。

## 训练超参速查

| 超参 | 经验值 |
| --- | --- |
| 学习率 | 全参 SFT 常用 `1e-5 ~ 2e-5`，比预训练低一个量级 |
| 调度 | 先 warmup 线性增长，再余弦衰减到峰值的 10% |
| Epoch | 2~3 轮为主，过多轮次记忆训练集、损害泛化 |
| 优化器 | AdamW，weight decay 0.1（等价于 Adam + L2） |
| 梯度裁剪 | 通常裁剪到 1.0 |
| 精度 | 优先 bfloat16 而非 float16，更稳定 |
| Batch | 偏大（配合动态增大策略），但要警惕收益递减与显存 |

关于 batch size：太小则梯度方差大、更新方向全是噪声；太大则两组样本高度相似，增加 batch 几乎不改善梯度估计，只是徒增 FLOPs。存在一个临界点——在临界点之前增大 batch 能减少训练 step、加快收敛，越过之后收益递减。OpenAI 用**噪声尺度**描述这个临界点：

$$
B_{\text{noise}} \approx \frac{\sum_{i} \mathrm{Var}(g_i)}{\|\,\mathbf{g}\,\|}
$$

它等于各梯度分量方差之和除以梯度范数；据此可以预测模型的最优 batch size。前提始终是学习率调得足够好（"Learning rate as temperature"：学习率衰减时噪声尺度会放大）。

## loss spike：区分"背八股"与"真调过模型"

大模型（尤其 100B 以上）训练中，loss 突然暴涨的现象叫 **loss spike**。它会导致模型长时间回不到 spike 前的状态（pre-explosion），甚至再也无法收敛。

根因与 **Adam 优化器的非稳态**有关：理想情况下更新参数应逐步收敛到单峰稳态，但浅层参数长时间不更新、batch 过大导致梯度变化丧失独立性，会把系统推回非稳态的双峰振荡——本质是浅层梯度突变与深层当前状态形成连锁反应。经验上，loss spike 与**浅层梯度更新幅度、$\epsilon$ 大小、batch 大小**密切相关。

处理手段（从常规到治本）：

1. 找到 spike 前最近的 checkpoint，**更换其后的训练样本**（PaLM / GLM-130B 做法，成本高但有效）；
2. 减小 learning rate——治标不治本；
3. 减小甚至重新定义 Adam 的 $\epsilon$；GLM-130B 则对浅层梯度乘缩放系数 $\alpha$。

判断是否该挽救断点：loss scale > 0，且梯度 L2 范数小、波动平稳。

## 常见陷阱

- **把 SFT 当成知识注入**：数据量级（万级）远小于预训练，硬灌领域知识容易把模型训傻——知识靠预训练/继续预训练，SFT 管行为。
- **算错损失范围**：忘记 mask 掉 prompt，模型会学着"复述问题"，指令遵循能力反而变差。
- **忽略底座格式**：在 Chat 模型上用自造模板，破坏原有对话能力。
- **领域数据"Only"**：不混通用数据、学习率过高，触发灾难性遗忘。
- **只堆数据量**：LIMA 的 "Less is More" 表明 1K 条高质量数据即可对齐；质量远比数量重要。
- **复读机问题**：模型重复生成同一字/句/章节，源于数据偏差、训练目标与 induction head 机制。可用 repetition penalty、no-repeat-ngram、temperature、Top-P 采样，或用 unlikelihood training / contrastive search 在训练与推理两端缓解。


<!-- course-full-migration:foundation-of-embodied-ai -->
## 通用 Agent：训练原理与系统

**从通用 Agent 到可训练的 Robot-Use Agent**

**2026-12-11 · 第五版拆分修订**

[课程仓库](https://github.com/zengxiong111/Foundation_of_Embodied_AI) · [English](Embodied_AI_Agents_Part_02_EN.md) · [PDF](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_Part_02_ZH.pdf) · [原版讲义](https://zengxiong111.github.io/zengxiong.github.io/files/Embodied_AI_Agents_ZH.pdf)

原作：Xiong Zeng and contributors · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。基于 2026-12-10 第五版拆分，保留原章节编号并补充知识衔接。

[具身智能体课程目录](https://github.com/zengxiong111/Foundation_of_Embodied_AI/blob/main/syllabus/COURSE_MAP_ZH.md#embodied-agents) · [上一讲 20](Embodied_AI_Agents_Part_01_ZH.md) · [下一讲 22](Embodied_AI_Agents_Part_03_ZH.md)

### Part II. 通用 Agent：训练原理与系统

<a id="agents-chapter-12"></a>
#### 12. Agent 的序列决策建模

Part I 讨论如何运行 Agent；本部分讨论如何优化其中的模型。先用序列决策建立共同数学语言，再理解监督学习、蒸馏和强化学习的不同训练信号。

##### 从前面的 Agent Loop 到 Policy
先不要把强化学习中的 Action 理解为机器人的关节力矩。对于通用 Agent，Action 可以是 `read_stock("A")`，环境 State 是库存系统的真实状态，Observation 是工具实际返回的数字，Policy 是决定下一次生成内容的 LLM。比如当前只知道 A 仓有 3 件，是否继续查询 B 就是策略决策。

| 强化学习概念 | 对应 Agent 组件 |
|---|---|
| State | 外部环境真实状态（模型未必可见） |
| Observation | 工具返回的信息 |
| History | 任务、之前的决策与反馈 |
| Policy | 根据历史生成动作的 LLM |
| Action | 模型生成的代码或调用 |
| Reward | 独立验证器计算的任务结果 |

在环境层面，一次 Action 可能包含一段完整代码；在模型层面，它由多个 token 组成。这一层级关系解释了为什么后续 SFT 和 GRPO 优化 token 概率。

##### 任务、状态、观测、动作
把 Agent 建模为部分可观测的序列决策系统。任务 $\ell$ 描述目标，$s_k$ 是环境真实状态，$o_k$ 是可见观测，$h_k$ 是任务与历史的表示，$a_k$ 是模型生成的动作，$r_k$ 是环境奖励。模型是策略 $\pi_\theta$，Harness 决定哪些动作可以执行及哪些反馈可见。一般有：

$$a_k\sim\pi_\theta(\cdot\mid h_k,\ell),\quad s_{k+1}\sim P(\cdot\mid s_k,a_k),$$
$$o_{k+1}\sim O(\cdot\mid s_{k+1},a_k),\quad
h_{k+1}=\operatorname{Update}(h_k,a_k,o_{k+1}).$$

例如，Agent 只能看到查询接口返回的库存而非完整数据库状态。虽然 Checker 可以读取完整数据库计算奖励，但这不意味着模型可以读取它。定义决策回合中生成的动作 $a_k=(w_{k,1},\dots,w_{k,L_k})$，则：

$$\pi_\theta(a_k\mid h_k,\ell)=
\prod_{j=1}^{L_k}p_\theta(w_{k,j}\mid h_k,\ell,w_{k,<j}).$$

##### 改进 Agent 的两类变量
模型参数为 $\theta$，Harness 的设计为 $\phi$（工具、Prompt、观测、控制和评估契约）。完整系统的目标可抽象为：

$$J(\theta,\phi)=\mathbb E_{\tau\sim p_{\theta,\phi}}[R(\tau)].$$

固定模型改进 $\phi$ 是 Harness Engineering；固定主要执行契约优化 $\theta$ 是模型后训练。联合优化可以交替进行工程改进和梯度更新，并不要求 $\phi$ 可微。训练前必须有稳定的执行与评估基线。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer)。

<a id="agents-chapter-13"></a>
#### 13. Agent Trajectory 与训练数据构建

##### 一条 Trace 怎样变成多条训练样本？
例如 Teacher 先查 A，再查 B，最后给出正确答案。以下三个样本可以来自同一 Episode，但输入必须严格按时间切分。

| 样本 | 模型输入 | 专家监督标签 |
|---|---|---|
| 1 | 用户任务 | 查询 A |
| 2 | 用户任务、查询 A、返回 3 | 查询 B |
| 3 | 上述历史、查询 B、返回 4 | 回答总数 7 |

SFT 可以采用逐轮样本，也可以在完整多轮序列上监督若干 Assistant 区间。两种做法都不能让当前动作提前看到它尚未产生的工具结果。一次任务轨迹和一个训练样本不是同一个概念。

##### Trace 与监督样本
一次完整轨迹可写为 $\tau=(\ell,o_0,a_0,o_1,a_1,\ldots,a_T)$。普通 SFT 样本可能只有问题与答案，而 Agent 数据记录真实执行结果。一个数据集由多条独立 Episode 构成。每轮动作的训练输入只包含该动作之前可见的历史；后续工具结果不能提前出现在输入中。

```json
{"episode_id":"e01", "messages":[
  {"role":"user","content":"Verify stock >= 5"},
  {"role":"assistant","content":"read_stock(A)"},
  {"role":"tool","content":"3"},
  {"role":"assistant","content":"read_stock(B)"},
  {"role":"tool","content":"4"},
  {"role":"assistant","content":"Sufficient: 7"}],
 "reward":1, "success":true}
```

##### 数据产生与筛选
人工示范、强模型执行记录、历史真实任务、成功与恢复轨迹均可用于训练。Teacher 生成动作，工具实际执行，Checker 验证任务；不能让 Teacher 随意编造观察。保存任务、环境配置、模型版本和失败原因；去除格式错误、权限违规和数据泄漏，按 Episode 或任务类别划分训练/验证/测试，避免相邻回合跨集合。

```mermaid
flowchart TD
A[Tasks] --> B[Teacher agent]
B --> C[Execute in environment]
C --> B
C --> D[Episode trace]
D --> E[Independent checker]
E --> F[Filter and split]
F --> G[Training data]
```

参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-14"></a>
#### 14. Supervised Fine-Tuning 与 Loss Mask

第 13 章的专家轨迹记录了每个上下文中的行动。SFT 将这些上下文与动作转换成 token 级监督，不需要 Student 在每个训练步重新执行任务。

##### SFT 学会的是“看到什么时应该做什么”
假设训练数据中，Teacher 在 A 仓库存不足时选择查询 B。Student 不需要在每次训练迭代中真的访问数据库，而是读取已经记录的历史，学习产生 Teacher 的下一个动作。这与模仿学习的行为克隆思想相同。

```mermaid
flowchart LR
A[Expert task execution] --> B[Verified trace]
B --> C[Context and target action]
C --> D[SFT loss]
D --> E[Updated student]
```

交叉熵惩罚正确标签概率较低的情况：若正确动作的单个 token 概率从 0.2 提高到 0.8，其负对数概率从约 1.61 降至 0.22。真实训练对需要监督的多个 token 求平均，随后反向传播更新参数。Loss Mask 只决定哪些位置贡献损失，不会删除作为输入的工具反馈。

SFT 是模仿学习：给定专家曾经看到的上下文，最大化专家输出的概率。对一条序列 $w_1,\ldots,w_L$，令 $m_j=1$ 表示该 token 属于需要监督的 Assistant 输出，否则为 0。典型 masked cross-entropy 为：

$$\mathcal L_{\mathrm{SFT}}=-\frac{1}{\sum_j m_j}
\sum_{j=1}^{L}m_j\log p_\theta(w_j\mid w_{<j}).$$

| Token 来源 | 直接参与 Loss？ |
|---|---|
| System / User | 否 |
| Assistant 的目标代码与答案 | 是 |
| Tool 的结果与错误信息 | 否 |

工具反馈不直接计入 Loss，但仍作为条件输入影响下一步生成。不要训练模型伪造工具结果。实际模板应正确映射角色区间与自回归移位标签，Padding 和不需要学习的历史 Assistant span 也应按训练策略屏蔽。

**可运行 Python：** 人为设置 5 个位置的负对数概率，前 3 个为输入，后 2 个为标签。

```python
nll = [0.1, 0.2, 0.3, 1.0, 0.6]
mask = [0, 0, 0, 1, 1]
loss = sum(x*m for x, m in zip(nll, mask)) / sum(mask)
assert abs(loss - 0.8) < 1e-9
```

SFT 擅长学习调用格式、工具选择、标准流程和示范中的恢复行为，但 Student 一旦采取不同动作，就可能访问专家从未遇到的状态（distribution shift）。因此应评估完整 Episode，而不只是训练 loss。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C10](https://huggingface.co/docs/trl/sft_trainer)。

<a id="agents-chapter-15"></a>
#### 15. LoRA 与参数高效微调

##### LoRA 解决的是如何更新参数，而不是用什么数据学习
SFT 定义监督目标；LoRA 定义哪些矩阵参数可以更新。这两个概念是正交的。相同 Agent SFT 数据既可以用于全参数微调，也可以用于 LoRA 微调。LoRA 将输入经低秩矩阵 A、B 的输出加到冻结的原始线性层输出上；训练更新 A、B，而非原始 W。

```mermaid
flowchart LR
A[Input] --> B[Frozen W0]
A --> C[Trainable A]
C --> D[Trainable B]
B --> E[Add outputs]
D --> E
E --> F[Output]
```

全参数微调更新模型大部分或全部参数。LoRA 冻结基础权重 $W_0\in\mathbb R^{d\times k}$，训练低秩增量：

$$W=W_0+\frac{\alpha}{r}BA,\qquad
B\in\mathbb R^{d\times r},\quad A\in\mathbb R^{r\times k}.$$

当 $d=k=4096,r=16$ 时，一个矩阵的全参数数目为 16,777,216，LoRA 两矩阵共 131,072，约为 0.78%。这是单个矩阵的计算，不等于整体显存降低比例；激活、优化器、量化和序列长度也影响开销。

##### SFT 训练入口（依赖 TRL、PEFT、Datasets）
以下是通用教学模板，假定数据为与模型兼容的 `messages` JSONL，Chat Template 支持 assistant mask，且模型存在可训练线性层。需验证具体库版本、mask 与数据，未作为完整 GPU 实验执行。

```python
from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

ds = load_dataset("json", data_files="traces.jsonl",
                  split="train")
args = SFTConfig(output_dir="agent-sft",
                 assistant_only_loss=True,
                 max_length=4096,
                 learning_rate=1e-4,
                 num_train_epochs=2,
                 per_device_train_batch_size=2,
                 gradient_accumulation_steps=8)
trainer = SFTTrainer(
    model="Qwen/Qwen3-1.7B", args=args, train_dataset=ds,
    peft_config=LoraConfig(r=16, lora_alpha=32,
                          target_modules="all-linear",
                          task_type="CAUSAL_LM"))
trainer.train()
trainer.save_model()
```

先在小模型验证模板、标签和评估流程，再扩大模型规模。LoRA 只是参数化方法，并非 Agent 专属训练算法；不应将此示例当作 Fast-RUA 的实际训练配置。参考：[C10](https://huggingface.co/docs/trl/sft_trainer) [C11](https://huggingface.co/docs/peft/conceptual_guides/lora)。

<a id="agents-chapter-16"></a>
#### 16. Offline 与 On-policy Distillation

##### 为什么蒸馏有 Offline 和 On-policy 两种？
Teacher 正常执行任务时，可能总是正确查询 A。Student 在测试时却可能误查一个不存在的仓库 C。离线示范中没有这种上下文，Student 就未必知道如何恢复。On-policy Distillation 让 Student 自己先尝试，Teacher 再在 Student 真正遇到的错误上下文中提供监督，例如建议检查合法仓库。这比单纯模仿 Teacher 的成功轨迹更直接地覆盖 Student 自己的状态分布。

| 方法 | 谁产生上下文？ | 学习信号 |
|---|---|---|
| SFT / 离线硬标签蒸馏 | 专家或 Teacher | 专家输出 |
| Soft-label 蒸馏 | 离线或在线采样 | Teacher 概率分布 |
| On-policy 蒸馏 | 当前 Student | Teacher 在这些上下文上的监督 |
| Online RL | 当前 Student | 环境奖励 |

这些分类可以重叠：离线蒸馏可以用硬标签或软标签，On-policy 蒸馏也不限定某一种 KL 方向。

##### 离线蒸馏
Teacher 预先产生轨迹，Student 模仿其输出。若只使用生成的 token 作为硬标签，则 Sequence-level Distillation 可通过 SFT 完成。若 Teacher 提供完整输出概率分布、且词表与条件上下文对齐，则可以使用 soft-label 蒸馏，例如：

$$\mathcal L_{\mathrm{KD}}=D_{\mathrm{KL}}(p_T\Vert p_\theta).$$

Teacher 对 Search、Read、Finish 的概率为 (0.8,0.15,0.05)，Student 为 (0.3,0.4,0.3)。硬标签仅告诉 Student 选择 Search；软标签还提供其他选项的相对置信度。实际 LLM 通常在 token 分布层面计算距离，而不是在工具类别上直接计算。

##### On-policy Distillation
让 Student 自己执行，Teacher 在 Student 实际访问的上下文提供监督，减少离线训练分布与部署分布的差异。简化目标为：

$$\mathcal L_{\mathrm{OPD}}=\mathbb E_{h\sim d_{\pi_\theta}}
[D_{\mathrm{KL}}(p_T(\cdot\mid h)\Vert p_\theta(\cdot\mid h))].$$
```mermaid
flowchart TD
A[Task] --> B[Student rollout]
B --> C[Visited contexts]
C --> D[Teacher supervision]
D --> E[Distillation loss]
E --> F[Update student]
F --> B
```

这里 $d_{\pi_\theta}$ 是 Student 策略诱导的上下文分布；实际算法可能用反向 KL、混合目标或其他处理，并通常将采样过程与梯度计算分开。蒸馏依赖 Teacher 信号，不等于环境奖励驱动的 RL。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C12](https://huggingface.co/docs/trl/main/distillation_trainer)（课程扩展）。

<a id="agents-chapter-17"></a>
#### 17. Reinforcement Learning 与 Policy Gradient

与监督学习不同，强化学习不要求每一步都有专家标签，而是利用实际执行结果及奖励来更新策略。

##### 为什么不提供正确动作也能学习？
假设要训练 Coding Agent 解决编程题。SFT 需要参考代码；RL 可以让模型生成不同程序，再运行测试。通过所有测试的程序得 1，只通过一半得 0.5，全部失败得 0。模型不必知道标准解的每一行代码，也有优化方向。

```mermaid
flowchart LR
A[Programming task] --> B[Current policy]
B --> C[Generated code]
C --> D[Execute tests]
D --> E[Reward]
E --> F[Policy update]
F --> B
```

Policy Gradient 的直觉是：对于产生高奖励的轨迹，增加其动作的生成概率；对于低于基线的轨迹，降低相应概率。具体使用梯度而不是手动调整某个工具的概率。训练信号来自独立测试，模型自称“通过”不能作为奖励依据。

SFT 需要示范，而 RL 可只依靠执行结果。对于可自动验证的编程任务，运行测试用例，以通过比例作为 reward；不必标注每行代码。RL with Verifiable Rewards（RLVR）以可验证结果作为学习信号。目标为：

$$J(\theta)=\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_{k=0}^{T}\gamma^k r_k\right].$$

对于只有终局奖励的任务，可令 $J(\theta)=\mathbb E[R(\tau)]$。若环境转移与模型参数无直接依赖，利用 log-derivative trick：

$$\nabla_\theta J(\theta)=\mathbb E\left[
R(\tau)\sum_{k=0}^{T}\nabla_\theta\log\pi_\theta(a_k\mid h_k,\ell)\right].$$

可以减去与当前动作无关的 baseline 以降低方差，或者使用按回合估计的 Advantage $A_k$。对于语言模型，动作 log probability 是生成 token 的 log probability 之和。环境输出不是模型采样的动作，所以不应对其求策略梯度。

**直观例子。** 一项任务有两种策略：直接回答成功概率 0.2，先调用工具再回答成功概率 0.8。RL 的任务奖励倾向于增加后者的概率，即使没有逐步人工标签。若 reward 设计错误（如奖励调用次数而非正确结果），模型可能优化错误目标。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer)。

<a id="agents-chapter-18"></a>
#### 18. GRPO：从组内比较到策略更新

第 17 章的策略梯度需要相对好坏的信号；GRPO 用同组多次尝试估计优势，再结合新旧策略概率比率完成更新。优势和概率比率的职责不同。

##### 用四条轨迹理解整个 GRPO 过程
给定同一个任务，让当前模型独立尝试四次，得到两个成功和两个失败。GRPO 不需要事先提供专家动作；它利用同组其他回答作为相对比较的依据。

| Rollout | 终局奖励 | 组平均值 | 标准化优势（总体标准差） |
|---:|---:|---:|---:|
| 1 | 1 | 0.5 | +1 |
| 2 | 0 | 0.5 | -1 |
| 3 | 1 | 0.5 | +1 |
| 4 | 0 | 0.5 | -1 |

这里存在三个不同模型概率概念：采样时的旧策略负责产生训练轨迹；当前策略是正在优化的模型；参考策略（若使用）提供 KL 约束。先计算优势，再利用当前与旧策略对同一 token 的概率比率决定更新；不要把优势计算本身当作完整 GRPO。

以成功轨迹中一个 token 为例，旧概率 0.4，新概率 0.44，则比率为 1.1。如果新概率变成 0.52，比率为 1.3。当裁剪范围为 0.2 时，对正优势而言，目标不再因比率超过 1.2 而继续获得额外收益。对负优势的情况则相反：过度降低概率也不会增加裁剪目标。这解释了为何需要同时有 Advantage 和 Ratio，而不只是按 reward 对输出进行分类。

##### 组内优势
Group Relative Policy Optimization 为同一任务采样 $G$ 条响应或完整轨迹，比较各自的 reward。设第 $i$ 条 reward 为 $R_i$，定义常见的标准化优势：

$$A_i=\frac{R_i-\bar R}{\sigma_R+\varepsilon},\qquad
\bar R=\frac1G\sum_iR_i.$$

**可运行 Python。** 使用总体标准差作教学演示，实际实现可能用样本标准差或其他归一化方式。

```python
from statistics import mean, pstdev
R = [1, 0, 1, 0]
mu, sigma = mean(R), pstdev(R)
A = [(r-mu)/(sigma+1e-8) for r in R]
print([round(a, 2) for a in A])  # [1.0,-1.0,1.0,-1.0]
```

若组内 reward 完全相同（例如二值奖励下全部成功或全部失败），标准化组内优势为零。与使用独立 Critic 的典型 PPO 相比，GRPO 用组内比较估计相对优势，无需单独训练价值网络。

##### 概率比率、裁剪与 KL
采样策略记为 $\pi_{\theta_{\rm old}}$，当前更新策略记为 $\pi_\theta$。对第 $i$ 条轨迹的第 $j$ 个生成 token，$c_{i,j}$ 包含该位置之前的历史及当前已生成 token：

$$\rho_{i,j}=\frac{p_\theta(w_{i,j}\mid c_{i,j})}
{p_{\theta_{\rm old}}(w_{i,j}\mid c_{i,j})}.$$

记 $M_i$ 为模型生成且参与优化的 token 集合。一种典型的 token-level clipped GRPO 损失是（教学形式，非所有实现完全相同）：

$$\begin{aligned}
\mathcal L=-\frac1G\sum_{i=1}^G\frac1{|M_i|}\sum_{j\in M_i}
\big[&\min(\rho_{i,j} A_i,\,\operatorname{clip}(\rho_{i,j},1-\epsilon,1+\epsilon)A_i)\\
&-\beta D_{\rm KL}(p_\theta\Vert p_{\rm ref})_{i,j}\big].
\end{aligned}$$

旧策略提供采样概率基准；比率衡量当前概率的变化；裁剪抑制过大的有利更新；可选 KL 正则约束偏离参考模型。注意旧策略与固定参考策略不是同一概念。若 $A=1$、$\rho=1.3$、$\epsilon=0.2$，裁剪目标为 $\min(1.3,1.2)=1.2$；若 $A=-1$、$\rho=0.7$，目标为 $\min(-0.7,-0.8)=-0.8$。这种裁剪不是对参数变化的严格全局保证。

##### 更新流程
冻结采样策略版本 → 同任务生成多条轨迹 → 计算 reward 与组优势 → 保存旧 log probabilities → 对模型 token 计算损失并反向传播 → 将新参数用于下一批 Rollout。不同实现的长度归一化、KL 估计、重要性采样和 group filtering 应明确区分。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer)。

```mermaid
flowchart TD
A[One task and policy version] --> B[Rollout 1]
A --> C[Rollout 2]
A --> D[Rollout G]
B --> E[Group rewards and advantages]
C --> E
D --> E
E --> F[Masked clipped loss]
F --> G[Update policy]
G --> A
```

<a id="agents-chapter-19"></a>
#### 19. Multi-turn Agent Reinforcement Learning

##### 一次 Rollout 不等于一次模型调用
考虑一个数据分析 Agent：先查看文件目录，再读取 CSV，生成 Python，遇到列名错误后检查列名，重新执行，最后提交答案。以上可能包含六轮模型生成，但只有一条完整的 Episode。若独立验证器确认最终答案正确，终局 Reward 为 1。

| Turn | 模型 Action | 环境反馈 |
|---:|---|---|
| 1 | `list_files()` | `income.csv` |
| 2 | `read_csv(...)` | 列名和数据 |
| 3 | `run_python(...)` | `KeyError` |
| 4 | `inspect_columns()` | 正确列名 |
| 5 | `run_python(...)` | 平均收入 8500 |
| 6 | `submit_answer(8500)` | 通过验证 |

在普通单轮 RL 中，奖励通常对应一段 Completion；在多轮 Agent RL 中，奖励可能对应多段模型输出和中间的环境反馈。工具结果来自环境，不能像模型生成的动作一样计入策略梯度。错误恢复也可能是成功轨迹的一部分。

##### 单轮生成与多轮环境交互
单轮 RL 一次模型生成后评价结果；多轮 Agent RL 必须让模型、Harness、环境交替运行。每条 Episode 可包含多次生成和多个工具结果。环境应具有可重置的状态、独立 Checker、有限预算以及可复现的任务配置。

```mermaid
flowchart TD
A[Task and reset] --> B[Policy]
B --> C[Tool call]
C --> D[Environment]
D --> E[Observation]
E --> B
D --> F[Terminal reward]
F --> G[Policy update]
G --> B
```

**可运行 Python：** 最小训练环境（不调用语言模型），用于理解 reset、step 和 reward。

```python
class CounterEnv:
    def reset(self, target=5):
        self.x, self.target = 0, target
        return {"x": self.x, "target": target}

    def step(self, amount):
        if amount not in (1, 2):
            return {"x": self.x, "error": "invalid"}
        self.x += amount
        return {"x": self.x}

    def reward(self):
        return float(self.x == self.target)

env = CounterEnv()
env.reset()
for action in (2, 2, 1):
    env.step(action)
assert env.reward() == 1.0
```

##### 终局奖励与信用分配
若一条轨迹先调用错误工具，随后恢复并成功，终局奖励可能为 1。对整条轨迹赋同一 Advantage 不自动识别哪一个动作造成错误。这是 Credit Assignment Problem。可根据实际任务设计成功奖励、非法调用惩罚和时间成本，例如 $R=R_{\rm success}-\lambda_1 n_{\rm tool}-\lambda_2 n_{\rm invalid}$；过强惩罚可能诱导过早结束。安全约束应由执行端强制，不依赖奖励。

TRL 的环境接口（含 `environment_factory` 或 OpenEnv 集成）可组织工具和环境；具体签名随版本变化。参考：[C13](https://huggingface.co/docs/trl/grpo_trainer) [C14](https://huggingface.co/docs/trl/openenv)（课程扩展）。

<a id="agents-chapter-20"></a>
#### 20. Harness-based Training 与并行 Rollout

##### 如何把一个能运行的 Agent 变成一个能训练的 Agent？
假设单个 Agent 已经可以分析 CSV。要做在线 RL，需要同时运行多份互不影响的任务环境，记录每次模型生成的 token 和它们在采样时的 log probability，等独立 Checker 返回奖励后再构造训练批次。只保留用户可见的最后答案，无法重建多轮 GRPO 的训练信息。

| 系统 | 主要工作 |
|---|---|
| Agent Harness | 运行一个任务 |
| Rollout Manager | 组织多条独立任务轨迹 |
| Inference Server | 批量生成模型输出 |
| RL Trainer | 根据轨迹及奖励更新参数 |

例如两条轨迹不能同时修改同一个 CSV 副本，否则其中一个 Agent 的动作会改变另一个 Agent 的环境，导致奖励难以解释。独立 Sandbox 与 reset 是训练正确性的必要工程条件之一。

##### 从可部署 Harness 到可训练 Harness
部署与训练使用不同 Prompt、工具、反馈和状态管理时，模型可能无法适应真实运行分布。Harness-based Training 尽量保持主要接口契约一致，还必须提供可复现 reset、独立奖励、可训练的 token 记录及并行隔离。一个能完成任务的 Harness 不一定能训练模型。

```mermaid
flowchart TD
A[Task sampler] --> B[Rollout manager]
B --> C[Isolated agent workers]
D[Inference server] --> C
C --> D
C --> E[Trajectory buffer]
E --> F[Reward and advantage]
F --> G[Trainer]
G --> H[Weight synchronization]
H --> D
```

| Rollout 字段 | 用途 |
|---|---|
| Task / seed / episode ID | 重现任务及组别 |
| Context and generated token IDs | 重建训练输入与动作 |
| Observation / images | 条件上下文 |
| Model-token mask | 排除环境 token |
| Old log probabilities | 新旧策略比率 |
| Reward / termination | 优势、评估与过滤 |
| Policy version | 处理模型同步与策略滞后 |

Rollout Manager 分配任务与 Worker；Inference Server 批量生成；每个 Worker 持有独立的环境和 Python Session；Trainer 读取轨迹、计算 loss、更新权重。同步训练等待一批 Rollout 完成再更新；异步训练可将推理和训练重叠，但存在旧模型样本、policy lag 与权重同步问题，需要版本标记、过滤或适当的修正。不要将异步训练误解为无需保证采样概率一致性。

##### 何时需要训练？
若冻结模型已满足成功率、延迟和成本要求，可以不训练。否则先改善明显的接口问题，建立 baseline；SFT 解决调用格式与基本决策，蒸馏迁移 Teacher 能力，RL 优化可验证任务奖励。三者不必按固定顺序全部使用。

**阶段验收。** 能从 Trace 构造带 Mask 的监督样本，解释 SFT/蒸馏/RL 的区别，推导 GRPO 比率与组优势，并画出多轮 Rollout 与 Trainer 的数据流。参考：[C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) [C13](https://huggingface.co/docs/trl/grpo_trainer) [C15](https://huggingface.co/docs/trl/async_grpo_trainer)（并行、异步部分为扩展）。

<a id="agents-references"></a>
### 参考源码与资料

<a id="agents-references-general"></a>

#### 通用 Agent 与训练

- [C5](https://huggingface.co/learn/training-agents-course/unit0/introduction) HF Training Agents Course.
- [C10](https://huggingface.co/docs/trl/sft_trainer) TRL：SFTTrainer.
- [C11](https://huggingface.co/docs/peft/conceptual_guides/lora) PEFT：LoRA.
- [C12](https://huggingface.co/docs/trl/main/distillation_trainer) TRL：Distillation.
- [C13](https://huggingface.co/docs/trl/grpo_trainer) TRL：GRPO.
- [C14](https://huggingface.co/docs/trl/openenv) TRL：OpenEnv.
- [C15](https://huggingface.co/docs/trl/async_grpo_trainer) TRL：Async GRPO.

<!-- course-full-migration:llm-cookbook:选修-Finetuning-2 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · 2. 为什么要微调 Why finetune

### 2. 为什么要微调 Why finetune

在这节课中，我们将学习为什么要进行微调，微调到底是什么。将其与提示词工程进行比较，并通过实验比较一个经过微调的模型和一个非微调模型。

那么，为什么要对大模型进行微调呢?在我们讨论原因之前，让我们来认识一下“什么是微调”。微调就是把这些通用的东西像GPT-3这样的模型，并对它们进行专业化变成ChatGPT之类的东西，具体的聊天用例，使它能很好地聊天，或者使用GPT-4，将它变成一个专门的GitHub代码助手，自动完成补全代码。

### 目录

- 2.1 尝试一个没有经过微调的模型
- 2.2 比较一下经过微调的模型
- 2.3 与chatPT作比较

```python
from llama import BasicModelRunner
```

#### 2.1 尝试一个没有经过微调的模型

```python
non_finetuned = BasicModelRunner("meta-llama/Llama-2-7b-hf", config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(non_finetuned("Tell me how to train my dog to sit"))
```

```python
print(non_finetuned("What do you think of Mars?"))
```

```python
print(non_finetuned("taylor swift's best friend"))
```

```python
print(non_finetuned("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))
```

注：从以上的示例中可以看到，没有经过微调的大模型在面对一些很简单的问题的时候，也会出现胡言乱语的情况。

#### 2.2 比较一下经过微调的模型

```python
finetuned_model = BasicModelRunner("meta-llama/Llama-2-7b-chat-hf",config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(finetuned_model("Tell me how to train my dog to sit"))
```

```python
print(finetuned_model("[INST]Tell me how to train my dog to sit[/INST]"))
```

```python
print(non_finetuned("[INST]Tell me how to train my dog to sit[/INST]"))
```

```python
print(finetuned_model("What do you think of Mars?"))
```

```python
print(finetuned_model("taylor swift's best friend"))
```

```python
print(finetuned_model("""Agent: I'm here to help you with your Amazon deliver order.
Customer: I didn't get my item
Agent: I'm sorry to hear that. Which item was it?
Customer: the blanket
Agent:"""))
```

注：经过微调的大模型，回答的就比较好，最起码是回答了问题的内容。

#### 2.3 与chatPT作比较

```python
chatgpt = BasicModelRunner("chat-gpt", config={"production.key": "<YOUR-KEY-HERE>"})
```

```python
print(chatgpt("Tell me how to train my dog to sit"))
```

注：当然chatgpt可以做到更好。

<!-- course-full-migration:llm-cookbook:选修-Finetuning-3 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · 3.微调的应用场景 Where Finetuning Fits In

### 3.微调的应用场景 Where Finetuning Fits In  
在这一节中，我们会了解微调真正融入训练流程的地方。微调实际上是在“预训练”这一步骤后！

### 目录
- [ 3.1 - 实验前了解一些知识](#3.1)
- [ 3.2 - 实验](#3.2)
  - [3.2.1 - 查看预训练数据集](#3.2.1)
  - [3.2.2 - 我们将使用的公司微调数据对比](#3.2.2)
  - [3.2.3 - 不同格式化数据的方式](#3.2.3)
  - [3.2.4 - 储存数据的常见方式](#3.2.4)

<a name='3.1'></a>
### 3.1 实验前了解一些知识

这是微调发生之前的第一步。它一开始采用的是完全随机的模型。它对世界一无所知。所以所有的权值，如果我们熟悉权值的话，都是完全随机的。它根本不能构成英语单词。它还没有语言技能。它的学习目标是下一个 `token` 预测。或者，我们知道，在一个简化的意义上，它只是下一个词预测。所以我们看到了单词 `once`，所以我们现在想让它预测单词 `upon`。然后我们看到 LLM 只是 `sd!!@`，离 `upon` 这个词很远。  
  
这就是开始的地方。但它从一个巨大的数据语料库中获取和读取数据，这些数据通常是从整个网络上抓取的。我们通常称它为未标记的，因为它不是我们一起构建的。我们只是从网上得来的。这其中经历了很多很多的数据清洗过程。因此，要使这个数据集有效地用于模型预训练，还有很多手工工作要做。这通常被称为自监督学习，因为模型本质上是通过下一个 `token` 预测来监督自己。它所要做的就是预测下一个单词。除此之外并没有真正的标签。  

![1](/img/llm-cookbook/figures/FLLM-3-1.png)

现在，经过训练，我们可以看到这个模型现在能够预测单词 `upon`，或者标记 `upon`。这是习得的语言。它从网上学到了很多知识。

![2](/img/llm-cookbook/figures/FLLM-3-2.png)

这背后的实际理解和知识往往不是很公开。人们并不确切知道大公司的闭源模型的数据集是什么样的。但是 `Eleuther AI` 做了一个了不起的开源项目，其创建了一个叫做 `The Pile` 的数据集（`Deeplearning.AI` 原来在后面的代码中用到了这个数据集，但由于这个数据集移位，所以他们换了个数据集），我们会在后面代码里探索它。它是一组从整个互联网上搜下来的22个不同的数据集。这里你可以看到这个图，你知道，`four score and seven years`。这就是林肯的葛底斯堡演说。还有林肯的 `carrot cake` 菜谱。当然，也有从 `PubMed` 中抓取的有关于不同医学文献的信息。最后，这里还有来自GitHub的代码。所以这是一组非常聪明的数据集，这些数据集被整理在一起，为这些模型注入了知识。现在，这个预训练步骤是非常昂贵和耗时的。这实际上是很昂贵的，因为要让这个模型浏览所有这些数据，从绝对随机到理解其中的一些文本，要知道，它要一边写代码，一边了解医学和葛底斯堡演说。

![3](/img/llm-cookbook/figures/FLLM-3-3.png)

下图中，输入“墨西哥的首都是？”，输出却明显不对。

![4](/img/llm-cookbook/figures/FLLM-3-4.png)

正如我们所看到的，从聊天机器人界面的意义上看，它并不是真正有用的。那么，如何将信息导入聊天机器人界面呢?嗯，微调是让我们到达那里的方法之一。它应该是我们工具箱里的一个工具。所以预训练是获得基本模型的第一步。当我们加入更多的数据，实际上不是很多的数据，我们可以使用微调来得到一个微调的模型。实际上，即使是一个微调过的模型，我们也可以在之后继续添加微调步骤。所以微调是之后的一个步骤。我们可以使用相同类型的数据。实际上我们可以从不同的来源收集数据并将其整合在一起，我们会看到一点。这就是未标记的数据。但是，我们也可以自己管理数据，使其更加结构化，以供模型学习。我们认为将微调与预训练区分开来的一个关键是所需的数据要少得多。我们在这个已经学习了很多知识和基本语言技能的基本模型的基础上建立，我们只是把它带到下一个层次。我们不需要那么多数据。所以这确实是我们工具箱里的一个工具。如果你来自其他机器学习领域，这可以是对判别任务的微调。也许我们正在处理图像，并且对ImageNet进行了微调。我们会发现这里微调的定义有点松散。对于生成任务来说，它的定义不太好因为我们实际上是在更新整个模型的权重，而不仅仅是其中的一部分，这通常是对其他类型的模型进行微调的情况。所以我们的微调训练目标和这里的预训练目标是一样的，生成下一个 `token`。我们所做的就是改变数据，使它在某种程度上更加结构化。模型在输出和模拟该结构时可以更加一致。而且，还有更高级的方法来减少你想要更新这个模型的次数。

![5](/img/llm-cookbook/figures/FLLM-3-5.png)

那么微调对我们有什么好处呢？我们现在对它是什么有了一个感觉，但我们实际上可以用它做什么不同的任务呢？我喜欢考虑的一个大类是行为改变。我们在改变模型的行为。我们确切地告诉它，在这个聊天界面中，我们现在处于聊天设置中。这使得模型的反应更加一致。这意味着模型可以更好地聚焦。例如，这可能对适度 (`moderation`) 更好。它通常也只是在梳理自己的能力。所以在这里，它更擅长对话。所以它现在可以谈论各种各样的事情而不是以前我们必须做很多及时的工程来梳理这些信息。微调还可以帮助模型获得新的知识。所以这可能是围绕特定的主题不在基础预训练模型中。这可能意味着纠正以前不正确的信息。所以也许有更多最新的信息是我们想要模型实际注入的。当然，更常见的是，这两个模型都要用到。所以通常，我们在改变行为，我们想让它获得新的知识。

![6](/img/llm-cookbook/figures/FLLM-3-6.png)

微调要完成的任务可以是抽取文本信息，也可以是扩展文本，如根据我们提供的基础信息写邮件。当我们更清楚我们想要完成的任务是什么的时候，微调的效果会更好。

![7](/img/llm-cookbook/figures/FLLM-3-7.png)

如果这是你第一次微调模型，可以遵守下面的步骤：  
1. 通过 prompt 工程首先识别可以完成的任务
2. 寻找我们觉得大模型做的还不错的任务
3. 挑选一个任务
4. 获取对应任务的，可以是1000对输入输出（要比原先大模型表现要好）
5. 用这些数据微调一个小模型

![8](/img/llm-cookbook/figures/FLLM-3-8.png)

<a name='3.2'></a>
#### 3.2 实验  
接下来我们来看看原有大模型和微调后的效果区别：

```python
# 导入相应库
import jsonlines
import itertools
import pandas as pd
# pprint()函数作用是格式化打印输出对象，使输出更加规整美观
from pprint import pprint

import datasets
from datasets import load_dataset
```

<a name='3.2.1'></a>
##### 3.2.1 查看预训练数据集

```python
# 导入数据集  https://huggingface.co/datasets/allenai/c4/resolve/1ddc917116b730e1859edef32896ec5c16be51d0/en/c4-train.00000-of-01024.json.gz
pretrained_dataset = load_dataset("./c4-train.00000-of-01024.json/", "en", split="train", streaming=True)
```

```python
# 查看数据集（同时也是一个迭代器）的前n个元素
n = 5
print("Pretrained dataset:")
# 语法itertools.islice(iterable, start, stop, step) 并返回一个迭代器对象
top_n = itertools.islice(pretrained_dataset, n)
for i in top_n:
  print(i)
```

<a name='3.2.2'></a>
##### 3.2.2 和我们将使用的公司微调数据对比

```python
# .jsonl是一种常见的JOSN行格式化文件拓展名，即JOSN Lines。而且.jsonal是一种优化了的JSON格式，非常适合存储、读取大量结构化数据
# 读取.jsonl文件，并查看
filename = "lamini_docs.jsonl"
instruction_dataset_df = pd.read_json(filename, lines=True)
instruction_dataset_df
```

<a name='3.2.3'></a>
##### 3.2.3 不同格式化数据的方式

```python
# 使上述数据两列的“问题”和“答案”之间形成字典，并查看连接后的第一个文本
examples = instruction_dataset_df.to_dict()
text = examples["question"][0] + examples["answer"][0]
text
```

```python
# 将不同对应的“对子”连起来
if "question" in examples and "answer" in examples:
  text = examples["question"][0] + examples["answer"][0]
elif "instruction" in examples and "response" in examples:
  text = examples["instruction"][0] + examples["response"][0]
elif "input" in examples and "output" in examples:
  text = examples["input"][0] + examples["output"][0]
else:
  text = examples["text"][0]
```

```python
# 构造一个 prompt 模板（包含“问题”和“答案”）
prompt_template_qa = """### Question:
{question}

### Answer:
{answer}"""
```

```python
# 将第一个文本的“问题”和“答案”填进 prompt 模板
question = examples["question"][0]
answer = examples["answer"][0]

text_with_prompt_template = prompt_template_qa.format(question=question, answer=answer)
text_with_prompt_template
```

```python
# 构造一个 prompt 模板（仅包含“问题”）
prompt_template_q = """### Question:
{question}

### Answer:"""
```

```python
# 依据字典键值对长度，依次将“问题”和“答案”填充进两个模板中
num_examples = len(examples["question"])
finetuning_dataset_text_only = []
finetuning_dataset_question_answer = []
for i in range(num_examples):
  question = examples["question"][i]
  answer = examples["answer"][i]

  text_with_prompt_template_qa = prompt_template_qa.format(question=question, answer=answer)
  finetuning_dataset_text_only.append({"text": text_with_prompt_template_qa})

  text_with_prompt_template_q = prompt_template_q.format(question=question)
  finetuning_dataset_question_answer.append({"question": text_with_prompt_template_q, "answer": answer})
```

```python
# 打印查看文本模板下列表的第一个元素
pprint(finetuning_dataset_text_only[0])
```

```python
# 打印查看另一个模板下列表的第一个元素
pprint(finetuning_dataset_question_answer[0])
```

<a name='3.2.4'></a>
##### 3.2.4 储存数据的常见方式

```python
# 比如存储第二个模板下的内容为.jsonl格式，每一行都是json格式
with jsonlines.open(f'lamini_docs_processed.jsonl', 'w') as writer:
    writer.write_all(finetuning_dataset_question_answer)
```

```python
# 如果我们之前将数据上传至 Hugging Face，那么我们可以下面这样拉取数据
finetuning_dataset_name = "lamini/lamini_docs"
finetuning_dataset = load_dataset(finetuning_dataset_name)
print(finetuning_dataset)
```

<!-- course-full-migration:llm-cookbook:选修-Finetuning-4 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · 第四章 指令微调

### 第四章 指令微调

在这一课中，你将学习指令微调，这是微调的一种变体，它使 GPT-3 变成了聊天 GPT，并赋予了它聊天的能力。好了，让我们开始为所有模型赋予聊天功能吧。

让我们深入了解一下什么是指令微调。指令微调是微调的一种。你还可以完成其他各种任务，如推理、路由、copilot（即编写代码、聊天、创建不同的agents）。但具体来说，指令微调（可能也被人叫做指令调整或指令跟随 LLMs）可以让模型听从指令，表现得更像聊天机器人。

就像我们在聊天 GPT 中看到的那样，这是一个与模型交互的更好的用户界面。正是这种方法将 GPT-3 转变成了聊天 GPT，从而将人工智能的应用范围从像我这样的少数研究人员大幅扩大到了数百万人。

![What is instruction finetuning](/img/llm-cookbook/figures/What%20is%20instruction%20finetuning.png)

对于指令微调的数据集，你可以使用大量网上已有的或公司特有的数据。这些数据可能是常见问题解答、客户支持对话或 Slack 消息。

因此，这其实就是对话数据集或指令响应数据集。当然，如果你没有数据，也不存在问题。你也可以通过使用prompt模板，将数据转换成问答对格式或指令回复格式。在这里你可以看到一份README文件可能会被转换成一对问题答案。你也可以使用其他 LLM 来完成这项工作。斯坦福大学有一种名为 Alpaca 的技术，可以使用聊天 GPT 来完成这项工作。当然，你也可以使用不同开源模型的工作流来完成这项工作。

![LLM data generation](/img/llm-cookbook/figures/LLM%20data%20generation.png)

我认为微调最酷的一点是，它可以向模型传授新的行为。
你可能有关于法国首都是巴黎的微调数据。因为这些都是很容易得到的问答对。你也可以将问题解答的这一理念推广到数据上，可能没有给模型提供微调数据集，但模型已经在其已有的预训练步骤中学习到了这些数据，这可能就是代码的部分。这实际上是ChatGPT 论文中的发现，模型现在可以回答关于代码的问题，即使他们之前并没有学习过代码。尽管他们在指令微调时并没有关于代码的问题答案对。这是因为，让程序员去标注数据集，提出有关代码的问题，并为之编写代码，成本确实很高。

![Instruction finetuning generalization](/img/llm-cookbook/figures/Instruction%20finetuning%20generalization.png)

因此，微调的不同步骤概括起来就是数据准备、训练和评估。当然，在对模型进行评估后，还需要再次准备数据以改进模型。这是一个非常需要反复迭代的改进模型的过程。具体到指令微调和其他不同类型的微调，数据准备是真正产生差异的地方。这是你改变数据的地方。你要根据微调的具体类型、微调的具体任务来调整你的数据。训练和评估非常相似。

![Different types of finetuning](/img/llm-cookbook/figures/Different%20types%20of%20finetuning.png)

现在让我们进入实验，在这里你可以看到用于指令调整的Alpaca数据集。你还将再次比较经过指令调整和未经指令调整的模型。你还将看到不同大小的模型。

首先要导入几个库。最重要的还是`datasets`库中的`load_dataset`函数。

```python
# 导入itertools库，用于创建高效的迭代器
import itertools

# 导入jsonlines库，用于处理JSONL (JSON Lines) 格式文件
import jsonlines

# 导入datasets库的load_dataset函数，用于加载各种自然语言处理数据集
from datasets import load_dataset

# 导入pprint库，用于美观地打印Python对象
from pprint import pprint

# 导入llama库的BasicModelRunner类，用于简化模型运行
from llama import BasicModelRunner

# 导入transformers库的AutoTokenizer类，
# 用于自动选择和加载适用于特定模型的预训练分词器
from transformers import AutoTokenizer

# 导入transformers库的AutoModelForCausalLM类，
# 用于自动选择和加载适用于因果语言模型（Causal Language Model）的预训练模型
from transformers import AutoModelForCausalLM

# 导入transformers库的AutoModelForSeq2SeqLM类，
# 用于自动选择和加载适用于序列到序列任务（Sequence-to-Sequence）的预训练模型
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
```

#### 一、加载指令微调数据集

让我们加载这个指令调整数据集，也就是指定的 Alpaca 数据集。再次强调，我们使用流式处理，因为这实际上是一个庞大的微调数据集，当然还大的算不上成堆。我们将加载它。

```python
# 使用`load_dataset`函数从datasets库加载名为"tatsu-lab/alpaca"的数据集
# 设置split为"train"以加载训练数据，并启用流式(streaming)模式
instruction_tuned_dataset = load_dataset("tatsu-lab/alpaca", split="train", streaming=True)
```

就像之前一样，你将看到几个例子。与上一节不同的是，它不是没有结构化的文本。

```python
# 定义m，表示我们想要查看的记录数
m = 5

# 打印描述性消息
print("指令微调的数据集是：")

# 使用`itertools.islice`从数据集中切片前m条记录
# 并将其转化为列表top_m
top_m = list(itertools.islice(instruction_tuned_dataset, m))

# 遍历top_m列表并打印每一条记录
for j in top_m:
  print(j)
```

#### 二、两个prompt模板

这里更有条理一些。但也不像问答对那样一目了然。最棒的是，Alpaca 论文的作者实际上有两个prompt模板，因为他们希望模型能够处理两种不同类型的prompt和两种不同类型的任务。其中一个是指令，另一个是额外的输入。例如，指令可能是两个数字相加。输入可能是第一个数字是 3，第二个数字是 4。还有一种是没有输入的prompt模板，你可以在这些示例中看到。

```python
# 定义两个字符串模板：一个用于有输入字段的数据点，另一个用于没有输入字段的数据点
prompt_template_with_input = """下面是一条描述任务的指令，辅以一个提供进一步上下文的输入。请编写一个能合理完成请求的响应。

### Instruction:
{instruction}

### Input:
{input}

### Response:"""

prompt_template_without_input = """下面是一条描述任务的指令。编写一个能合理完成请求的响应。

### Instruction:
{instruction}

### Reponse:"""
```

#### 三、融合prompts（将数据加入prompts）

有时，输入并不重要。所以就没有输入。这些就是正在使用的prompt模板。同样，与之前的方法非常相似，你只需将这些prompt融合，然后在整个数据集上运行。我们先打印出一对问答，看看是什么样子。

```python
# 初始化一个空的列表，用于存放处理后的数据
processed_data = []

# 循环遍历top_m列表中的每一个元素j（你没有给出top_m的定义，我假设它是一个包含多个数据点的列表）
for j in top_m:
  # 判断当前元素j的“input”字段是否为空或不存在
  if not j["input"]:
    # 如果“input”字段为空或不存在，则使用没有输入字段的模板，用j中的“instruction”字段填充
    processed_prompt = prompt_template_without_input.format(instruction=j["instruction"])
  else:
    # 如果“input”字段存在且非空，则使用有输入字段的模板，用j中的“instruction”和“input”字段填充
    processed_prompt = prompt_template_with_input.format(instruction=j["instruction"], input=j["input"])

  # 创建一个新的字典，其中“input”字段是处理后的提示，而“output”字段是j中的“output”字段，并将其添加到processed_data列表中
  processed_data.append({"input": processed_prompt, "output": j["output"]})
```

```python
# 使用pprint函数打印processed_data列表的第一个元素，以美观的格式显示
pprint(processed_data[0])
```

这就是输入输出，你知道它是如何融合到prompt中的。它以`### Response`结束，然后在这里输出这个响应。

#### 四、jsonl数据存储

和之前一样，你可以将其写入 JSON 行文件。如果你愿意，可以把它上传到 Hugging Face Hub。实际上，我们已经把它加载到 Lamini/Alpaca 上，所以它很稳定。你可以去那里看看，也可以使用它。

```python
# 以写入模式打开一个名为'alpaca_processed.jsonl'的jsonl文件
with jsonlines.open(f'alpaca_processed.jsonl', 'w') as writer:
    # 使用writer的write_all方法将processed_data列表的所有元素写入到jsonl文件中
    writer.write_all(processed_data)
```

#### 五、比较未经指令微调和经过指令微调的模型

很好，既然你已经看到了指令数据集的样子，我想接下来要做的就是比较不同的模型如何回答“告诉我如何训练狗狗坐下”。

```python
# 从HuggingFace datasets库导入load_dataset函数
dataset_path_hf = "lamini/alpaca"          # 设置数据集路径为"lamini/alpaca"
dataset_hf = load_dataset(dataset_path_hf) # 加载数据集
print(dataset_hf)                          # 打印加载的数据集
```

第一个模型是 llama2 模型，它同样没有经过指令调整。我们将运行它。告诉我如何训练我的狗坐下。好的，它又是以这个句号开始，然后继续输出。

```python
# 初始化一个非指令调优的模型，模型路径为"meta-llama/Llama-2-7b-hf"
non_instruct_model = BasicModelRunner("meta-llama/Llama-2-7b-hf")
# 使用该模型生成关于如何训练狗坐下的响应
non_instruct_output = non_instruct_model("告诉我如何训练狗狗坐下")
print("Not instruction-tuned output (Llama 2 Base):", non_instruct_output) # 打印响应
```

请记住之前的结果，现在我们再把它与经过指令调整的模型进行比较。它表现得就好多了，实际上产生了不同的步骤。

```python
# 使用该模型生成关于如何训练狗坐下的响应
instruct_output = instruct_model("告诉我如何训练狗狗坐下")
print("Instruction-tuned output (Llama 2): ", instruct_output) # 打印响应
```

最后，我想再次分享一下 ChatGPT，这样你就能在这里进行比较了。

```python
# 初始化一个ChatGPT模型，模型名为"chat-gpt"
chatgpt = BasicModelRunner("chat-gpt")
# 使用该模型生成关于如何训练狗坐下的响应
instruct_output_chatgpt = chatgpt("告诉我如何训练狗狗坐下")
print("Instruction-tuned output (ChatGPT): ", instruct_output_chatgpt) # 打印响应
```

好的，这是一组更大的模型。与 llama2 模型相比，ChatGPT 的规模相当大。llama2 模型实际上有 70 亿个参数，而据说 ChatGPT 大概有 700 亿。所以模型非常庞大。你还将探索一些较小的模型。其中一个就是 7000 万参数模型。

#### 六、尝试更小的模型

我正在加载这些模型。这还不是很重要。稍后你们会对此进行更多探索。但我要加载两个不同的东西来处理数据，然后运行模型。你可以看到，我们这里的标签是 `EleutherAI/pythia-70m`。这是一个 7000 万参数模型，尚未经过指令调整。我要在这里粘贴一些代码。这是一个在文本上运行推理或基本运行模型的函数。在接下来的几个实验中，我们将详细介绍这个函数的不同部分。

```python
# 导入必要的模块
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m")
```

```python
# 定义推理函数
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Tokenize：将输入文本转换为Token IDs
  input_ids = tokenizer.encode(
          text,
          return_tensors="pt",  # 返回PyTorch张量
          truncation=True,  # 如果文本太长，进行截断
          max_length=max_input_tokens  # 输入文本的最大长度
  )

  # Generate：使用模型生成输出
  device = model.device  # 获取模型所在的设备（CPU或GPU）
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),  # 将输入数据移到相同的设备
    max_length=max_output_tokens  # 输出的最大长度
  )

  # Decode：将生成的Token IDs解码回文本
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Strip the prompt：移除输出中的输入文本，以得到纯粹的回应
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer  # 返回生成的文本
```

这个模型还没有经过微调。它不知道任何关于公司的具体信息。但我们可以再次加载之前的公司数据集。所以，我们要从这个数据集中给这个模型提一个问题。例如，可能只是测试集中的第一个样本。这样我们就可以在这里运行了。

```python
# 加载用于微调的数据集
finetuning_dataset_path = "lamini/lamini_docs"
finetuning_dataset = load_dataset(finetuning_dataset_path)
print(finetuning_dataset)  # 打印数据集信息
```

```python
# 获取测试样本
test_sample = finetuning_dataset["test"][0]
print(test_sample)  # 打印测试样本

# 使用基础模型进行推理
print(inference(test_sample["question"], model, tokenizer))
```

问题是，Lamini 能否为软件项目生成技术文档或用户手册？实际答案是肯定的，Lamini 可以为软件项目生成技术文档和用户手册。它一直在运行。但模型的答案是，我有一个关于以下方面的问题。如何让正确的文档发挥作用？回答是，I think you need to use the following code，等等。所以距离正确答案很远。

当然，它学过英语，它也理解了词汇documentation。所以，它也许能明白是在回答问题，因为用 A 表示答案。但这显然是不对的。因此，在知识方面，它不太理解这个数据集，也不理解我们期望它做出的行为。所以它不知道自己应该回答这个问题。

#### 七、与微调后的更小模型比较

现在，把它与我们为你微调过的模型进行比较，实际上你正要为下面的指令进行微调。加载这个模型，然后，我们可以通过这个模型运行同样的问题，看看它的效果如何。

```python
# 加载微调后的模型
instruction_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
```

```python
# 使用微调后的模型进行推理
print(inference(test_sample["question"], instruction_model, tokenizer))
```

结果显示，是的，Lamini 可以为软件项目等生成技术文档或用户手册。因此，这个模型要比之前的模型准确得多。它遵循了我们所期望的正确行为。

现在你已经看到了指令微调的具体做法，下一步就是学习tokenizer，如何预处理我们的数据，以便模型可以使用这些数据进行训练。

```python
# 如果你想知道如何将自己的数据集上传到 Huggingface
# 这是我们实现的方式

# !pip install huggingface_hub
# !huggingface-cli login

# import pandas as pd
# import datasets
# from datasets import Dataset

# finetuning_dataset = Dataset.from_pandas(pd.DataFrame(data=finetuning_dataset))
# finetuning_dataset.push_to_hub(dataset_path_hf)
```

<!-- course-full-migration:llm-cookbook:选修-Finetuning-5 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · 第五章 数据处理

### 第五章 数据处理

 - [一. 准备训练数据的重要因素](#一.-准备训练数据的重要因素)
 - [二. 数据处理步骤](#二.-数据处理步骤)
     - [2.1 文本 Token 化](#2.1-文本-Token-化)
         - [2.1.1 token 化一个文本](#2.1.1-token-化一个文本)
         - [2.1.2 一次 token 化多个文本](#2.1.2-一次-token-化多个文本)
         - [2.1.3 填充和截断](#2.1.3-填充和截断)
         - [2.1.4 准备指令数据集](#2.1.4-准备指令数据集)
         - [2.1.5 Token 化一个样本](#2.1.5-Token-化一个样本)
         - [2.1.6 Token 化指令数据集](#2.1.6-Token-化指令数据集)
     - [2.2 测试/训练数据集的切分](#2.2-测试/训练数据集的切分)
         - [2.2.1 一些数据集供您尝试](#2.2.1-一些数据集供您尝试)

在这门课程中，您将学习如何准备训练数据，为您的机器学习模型提供坚实的基础。我们将从数据收集开始，一步步地指导您完成数据预处理、token 化和模型训练的过程。让我们开始吧！

#### 一. 准备训练数据的重要因素

**1. 数据质量**
数据质量是数据准备的首要关注点。在微调和训练过程中，高质量的数据能够显著提升模型效果。在准备数据时，请确保提供高质量、准确的输入。有句名言：Garbage in, Garbage out（垃圾进，垃圾出）

**2. 数据多样性**
数据多样性是另一个至关重要的因素。如果训练数据过于单一，模型可能会过度记忆并在相似情境中重复输出。为了避免这种情况，确保训练数据覆盖各种用例和场景。多样性的数据集有助于让模型更好地理解不同的输入，并做出更准确的预测。

**3. 数据真实性**
尽管生成数据方法在一些场景中可行，但在大多数情况下，真实数据对于模型的训练和微调非常重要。生成的数据往往具有固定的模式，这可能限制模型的创造力和适应能力。在大多数情况下，拥有真实数据更有效和有帮助，特别是对于写作任务等应用。生成的数据中存在一定的模式。一些服务试图检测内容是否是由生成模型生成的，就是通过寻找生成数据中的模式和规律。

**4. 数据数量**
数据的数量对于训练模型的确非常重要。更多的数据通常可以帮助模型更好地泛化和适应不同的情境。预训练模型的引入在一定程度上缓解了数据数量的问题，因为它已经通过在互联网上的大量数据上进行预训练，建立了一定的基础理解。因此拥有更多的数据对模型有帮助，但不如前三名那么重要，而且绝对没有质量那么重要。

综上所述，准备训练数据时需要考虑数据质量、多样性、真实性和数量。这些因素将共同影响模型的性能和输出质量。接下来，让我们深入了解如何有效地准备训练数据。

#### 二. 数据处理步骤

**1. 收集指令-响应对**
从不同来源收集问答对或指令-响应对。这可以是来自用户的对话记录、已有的问答数据集等。

**2. 合并指令对（需要的话，添加 Prompt 模版）**
将收集到的指令和响应对进行合并，形成一个整体的数据集。在这一步，可以根据需要为每个指令或响应添加一些 Prompt 模版，以帮助模型更好地理解上下文。

**3. token 化**
将文本数据转换为数字表示。这一步通过使用分词器（tokenizer）来完成，分词器会将文本划分为词或子词，并为每个词或子词分配一个唯一的标识符，即 token。这样可以将文本转换为机器可以理解的形式，并为后续处理做好准备。在 token 化过程中，还需要进行填充（padding）或截断（truncation）操作，以确保所有文本长度相同，方便模型进行处理。

**4. 数据集划分**
将处理好的数据集划分为训练集和测试集。训练集用于训练模型的参数，而测试集用于评估模型的性能和泛化能力。

`ing` 是非常常见的一种字符。大部分动名词都存在这个字符。如 finetun**ing** , tokeniz**ing** 中都有 `ing`。这个例子中，`ing` 被编码 为 `278`。

当您使用相同的分词器对 token 进行解码时，它会被恢复成原始的文本。

每个模型都与特定的分词器相关联，并以此进行训练。如果选择错误的分词器，会导致模型认为不同的数字代表不同的字母集和单词，从而导致混乱和错误的结果。因此，使用正确的分词器至关重要。

![tokenizing.png](/img/llm-cookbook/figures/tokenizing.png)

```python
import pandas as pd
import datasets

from pprint import pprint
from transformers import AutoTokenizer
```

HuggingFace Transformers 库是一个非常强大和受欢迎的自然语言处理工具库。您只需指定所需的模型和名称，它将自动帮助您找到适当的分词器，并与模型进行匹配

##### 2.1 文本 Token 化

这里使用 70m pythia 模型对应的分词器

```python
tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
```

###### 2.1.1 token 化一个文本

```python
text = "Hi, how are you?"
```

```python
encoded_text = tokenizer(text)["input_ids"]
print(encoded_text)
```

```python
text = "嗨你好么"
```

```python
encoded_text = tokenizer(text)["input_ids"]
print(encoded_text)
```

分词器将这串文本编码成了不同的数字。
分词器输出一个字典，其中包含表示 token 的`input_ids`

现在将其解码回文本

```python
decoded_text = tokenizer.decode(encoded_text)
print("Decoded tokens back into text: ", decoded_text)
```

```python
decoded_text = tokenizer.decode(encoded_text)
print("将 token 解码为文本: ", decoded_text)
```

可以看出解码出的文本和最初的一致

###### 2.1.2 一次 token 化多个文本

有时候我们需要可以一次性对多个文本进行 token 化。

当处理批量输入时，可以将文本列表连接起来作为输入。

```python
list_texts = ["Hi, how are you?", "I'm good", "Yes"]
encoded_texts = tokenizer(list_texts)
print("Encoded several texts: ", encoded_texts["input_ids"])
```

```python
list_texts = ["嗨你好么", "我很好", "是"]
encoded_texts = tokenizer(list_texts)
print("编码多个文本: ", encoded_texts["input_ids"])
```

可以看到，分词器对不同长度的文本返回的长度也不一样。

###### 2.1.3 填充和截断

模型需要处理固定大小的张量，因此在批次中所有内容的长度必须相同。
填充是处理这些可变长度编码文本的策略。

填充时需要选择一个特定的数字作为填充 token 来代表填充。通常使用 `0` 来填充，这也是句子的结束token。

因此，当我们通过分词器运行 `padding = true` 时，您可以看到 `是(Yes)` 字符串右侧多了很多 `0` 以确保和 `嗨你好么（Hi, how are you?）` 的长度一致。

```python
tokenizer.pad_token = tokenizer.eos_token
encoded_texts_longest = tokenizer(list_texts, padding=True)
print("Using padding: ", encoded_texts_longest["input_ids"])
```

```python
tokenizer.pad_token = tokenizer.eos_token
encoded_texts_longest = tokenizer(list_texts, padding=True)
print("使用填充后的结果: ", encoded_texts_longest["input_ids"])
```

模型有着最大长度的限制，即模型可以处理和容纳的文本长度。因此，它并不适用于处理任意长度的文本数据。

之前您使用 Prompt 时可能已经注意到，存在着长度限制。这就是模型的截断策略，用于将编码文本截短以适应实际可接受的模型输入。

通过截断，我们可以将过长的文本修剪为适合模型处理的长度。这有助于缩短处理时间，因为长文本可能需要更长的处理时间。

这里将最大长度设置为 3，设置为截断（`truncation = True`）。可以发现`嗨你好么（Hi, how are you?）`短了很多，去掉了右边的所有内容。

```python
encoded_texts_truncation = tokenizer(list_texts, max_length=3, truncation=True)
print("Using truncation: ", encoded_texts_truncation["input_ids"])
```

```python
encoded_texts_truncation = tokenizer(list_texts, max_length=3, truncation=True)
print("使用截断: ", encoded_texts_truncation["input_ids"])
```

在实际应用中，比如您正在撰写一篇文章，可能在某个位置给出了一些 prompt，同时还有许多重要的内容需要考虑。保留右侧可能更重要，这保存了前文的重要信息，以保持上下文的连贯性。这时，将截断的一侧标定为左侧可能会更加合适。所以，最终的决定取决于您正在解决的具体问题和所需的结果。

```python
tokenizer.truncation_side = "left"
encoded_texts_truncation_left = tokenizer(list_texts, max_length=3, truncation=True)
print("Using left-side truncation: ", encoded_texts_truncation_left["input_ids"])
```

```python
tokenizer.truncation_side = "left"
encoded_texts_truncation_left = tokenizer(list_texts, max_length=3, truncation=True)
print("使用左侧截断: ", encoded_texts_truncation_left["input_ids"])
```

实际上，我们在处理输入时常常同时使用填充和截断这两种方法。我们设置截断和填充的参数都为 True。可以看到填充为 0 的内容被截断为三个。

```python
encoded_texts_both = tokenizer(list_texts, max_length=3, truncation=True, padding=True)
print("Using both padding and truncation: ", encoded_texts_both["input_ids"])
```

```python
encoded_texts_both = tokenizer(list_texts, max_length=3, truncation=True, padding=True)
print("同时使用填充和截断: ", encoded_texts_both["input_ids"])
```

###### 2.1.4 准备指令数据集

下面是上一个实验中的一些代码。

加载带有 "question" 和 "answer" 的数据集文件，将其放入 Prompt 中进行处理。

现在您可以在此处看到一个包含 "question" 和 "answer" 的数据。

我们在其中一个数据上运行这个 token 生成器。

```python
import pandas as pd

filename = "lamini_docs.jsonl"
instruction_dataset_df = pd.read_json(filename, lines=True)
examples = instruction_dataset_df.to_dict()

if "question" in examples and "answer" in examples:
  text = examples["question"][0] + examples["answer"][0]
elif "instruction" in examples and "response" in examples:
  text = examples["instruction"][0] + examples["response"][0]
elif "input" in examples and "output" in examples:
  text = examples["input"][0] + examples["output"][0]
else:
  text = examples["text"][0]

prompt_template = """### Question:
{question}

### Answer:"""

num_examples = len(examples["question"])
finetuning_dataset = []
for i in range(num_examples):
  question = examples["question"][i]
  answer = examples["answer"][i]
  text_with_prompt_template = prompt_template.format(question=question)
  finetuning_dataset.append({"question": text_with_prompt_template, "answer": answer})

from pprint import pprint
print("One datapoint in the finetuning dataset:") #微调数据集中的一个数据点
pprint(finetuning_dataset[0])
```

###### 2.1.5 Token 化一个样本

首先将该问题与该答案连接起来，然后通过分词器进行 token 化。

为了简单起见，这里只是将张量作为 NumPy 数组返回，并且进行填充操作。

```python
text = finetuning_dataset[0]["question"] + finetuning_dataset[0]["answer"]
tokenized_inputs = tokenizer(
    text,
    return_tensors="np",
    padding=True
)
print(tokenized_inputs["input_ids"])
```

因为不确定这些 token 的实际长度。

所以，将配置的最大长度设置为最大长度和 token 长度的最小值。

当然，您总是可以将填充长度设置为最大长度。

```python
max_length = 2048
max_length = min(
    tokenized_inputs["input_ids"].shape[1],
    max_length,
)
```

然后，再次对其进行 token 化，并将其截断为最大长度。

```python
tokenized_inputs = tokenizer(
    text,
    return_tensors="np",
    truncation=True,
    max_length=max_length
)
```

```python
print(tokenized_inputs["input_ids"])
```

###### 2.1.6 Token 化指令数据集

将上述过程包装成一个函数，便于在整个数据集上运行它。

```python
def tokenize_function(examples):
    """
    对输入进行 token 化，并进行填充和截断处理，返回经过处理后的 token 作为结果

    Args:
        examples (dict): 待 token 化的数据，可以是包含"question"和"answer"键的字典，或包含"input"和"output"键的字典，或包含"text"键的字典

    Returns:
        dict: 经过处理后的输入数据的 token，包含经过 token 化并进行填充和截断处理后的输入数据
    """

    # 合并指令对
    if "question" in examples and "answer" in examples:
      text = examples["question"][0] + examples["answer"][0]
    elif "input" in examples and "output" in examples:
      text = examples["input"][0] + examples["output"][0]
    else:
      text = examples["text"][0]

    # token 化
    tokenizer.pad_token = tokenizer.eos_token
    tokenized_inputs = tokenizer(
        text,
        return_tensors="np",
        padding=True,
    )

    max_length = min(
        tokenized_inputs["input_ids"].shape[1],
        2048
    )
    tokenizer.truncation_side = "left"
    tokenized_inputs = tokenizer(
        text,
        return_tensors="np",
        truncation=True,
        max_length=max_length
    )

    return tokenized_inputs
```

现在我们加载该数据集。

我们使用 map 方法将 token 化函数映射到该数据集。

我们将 batch_size 设置为1，这样可以进行分批处理。

将 drop_last_batch 设置为 True，以处理混合大小的输入，因为当数据长度不是  batch_size 的倍数时，最后一个 batch 的 size 会与 batch_size 不同。

```python
finetuning_dataset_loaded = datasets.load_dataset("json", data_files=filename, split="train")

tokenized_dataset = finetuning_dataset_loaded.map(
    tokenize_function,
    batched=True,
    batch_size=1,
    drop_last_batch=True
)

print(tokenized_dataset)
```

添加标签列，以便模型进行学习

```python
tokenized_dataset = tokenized_dataset.add_column("labels", tokenized_dataset["input_ids"])
```

##### 2.2 测试/训练数据集的切分

运行这个训练测试分割函数，将指定测试大小为数据的10%。

当然，您可以根据数据集的大小来更改此设置。

`shuffle=True` 为了随机化这个数据集的顺序。

现在可以看到数据集已分为训练集和测试集。

```python
split_dataset = tokenized_dataset.train_test_split(test_size=0.1, shuffle=True, seed=123)
print(split_dataset)
```

###### 2.2.1 一些数据集供您尝试

我们使用的数据可以直接通过 Hugging Face 加载。

该数据集是关于一家公司的专业数据集，也许这与您的公司相似。

您可以根据需要对其进行调整。

```python
finetuning_dataset_path = "lamini/lamini_docs"
finetuning_dataset = datasets.load_dataset(finetuning_dataset_path)
print(finetuning_dataset)
```

如果您觉得这个数据集有些无聊。

我们提供了一些更有趣的数据集供您选择。
1. `taylor_swift`的数据集，
2. 流行乐队 `BTS` 的数据集。
3. 实际的开源大型语言模型数据集。

```python
taylor_swift_dataset = "lamini/taylor_swift"
bts_dataset = "lamini/bts"
open_llms = "lamini/open_llms"
```

现在让我们来看看`taylor_swift`数据集中的一条数据，好的。

这些数据集同样可以通过 Hugging Face 获得。

```python
dataset_swiftie = datasets.load_dataset(taylor_swift_dataset)
print(dataset_swiftie["train"][1])
```

```python
# 以下是将自己的数据集推送到 Huggingface hub 的方法
# !pip install huggingface_hub
# !huggingface-cli login
# split_dataset.push_to_hub(dataset_path_hf)
```

我们已经准备好了所有的数据，并进行了 token 化。在接下来的实验中，我们将使用这些数据来训练我们的模型。

<!-- course-full-migration:llm-cookbook:选修-Finetuning-7 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · <a id='toc1_'></a>[第六章 评估](#toc0_)

### <a id='toc1_'></a>[第六章 评估](#toc0_)

<a id='toc0_'></a>    
   
- [一、评估方法及误差分析](#toc1_1_)    
  - [1.1 评估方法](#toc1_1_1_)    
  - [1.2 测试集标准](#toc1_1_2_)    
  - [1.3 误差分析](#toc1_1_3_)    
  - [1.4 微调实用技巧](#toc1_1_4_)    
- [二、代码实战](#toc1_2_)    
  - [2.1 加载测试集和模型](#toc1_2_1_)    
  - [2.2 定义函数](#toc1_2_2_)    
  - [2.3 运行模型，测试单个问题的回答效果](#toc1_2_3_)    
  - [2.4 在测试集上进行测试](#toc1_2_4_)    
  - [2.5 完整测试集](#toc1_2_5_)    
  - [2.6 总结](#toc1_2_6_)    

<!-- vscode-jupyter-toc-config
	numbering=false
	anchor=true
	flat=false
	minLevel=1
	maxLevel=6
	/vscode-jupyter-toc-config -->
<!-- THIS CELL WILL BE REPLACED ON TOC UPDATE. DO NOT WRITE YOUR TEXT IN THIS CELL -->

#### <a id='toc1_1_'></a>[一、评估方法及误差分析](#toc0_)
##### <a id='toc1_1_1_'></a>[1.1 评估方法](#toc0_)
评估一个生成式模型的好坏是相当困难的，因为大部分时候都是开放性问答，没有统一确定的答案，造成评分很难量化。目前来说，常见的评估方式有以下3种：
- 人工评估：人工评估是最为可靠的方案，但是很费时费力。
- 测试集评估：给模型一张试卷（即测试集），让模型去答题，最后计算得分。但测试集的好坏决定了评估的效用。
- Elo评分系统：Elo评分系统为每位选手分配一个数值评分，代表其技能水平。当两位具有不同Elo评分的选手相互对战时，比赛结果会导致他们的评分发生变化。如果评分较低的选手战胜评分较高的选手，他们的评分将会相对较大地提升，而如果评分较高的选手战胜评分较低的选手，评分的变化会较小。评分调整的幅度取决于选手之间评分的差异以及比赛的预期结果。该方法需要多个选手，即多个模型，且需要多次比赛才能比较出模型的好坏，效率较低。

考虑时间和效率，我们一般采用测试集评估。

![good test data](/img/llm-cookbook/figures/Finetuning%20Large%20Language%20Models/6_good_test_data.png)

##### <a id='toc1_1_2_'></a>[1.2 测试集标准](#toc0_)
一般来说，一个好的测试集需要满足以下几个条件：
- 高质量
- 准确性
- 泛化性
- 没有在训练集中出现过

以下为常见的适用于大语言模型的基准测试集：
- ARC：ARC（Abstraction and Reasoning Corpus）是一个基准测试集，用于评估在有限示例情况下进行抽象推理能力的模型，要求具备一定的“核心知识”概念，如对象、目标状态、计数和基本几何等。
- HellaSwag：一个对常识的测试。
- MMLU：一个多任务测试评分集，涵盖了初等数学、美国历史、计算机科学、法律等等。
- TruthfulQA：TruthfulQA衡量模型复制网上常见虚假信息的倾向。

![LLM benchmarks](/img/llm-cookbook/figures/Finetuning%20Large%20Language%20Models/6_LLM_benchmarks.png)

注意，这些基准测试集都较为泛化，如果你微调训练的模型属于某个特定领域的，那最好还是有该领域的测试集，评估更为准确可靠。

##### <a id='toc1_1_3_'></a>[1.3 误差分析](#toc0_)
在评估前我们需要知道模型在微调前的表现是怎样的，方便我们判断模型是变好了还是变差了，分析是参数还是数据的问题。

![error analysis](/img/llm-cookbook/figures/Finetuning%20Large%20Language%20Models/6_error_analysis.png)

注意测试集里是否存在以下错误：
- 单词拼写错误
- 太长的语句
- 重复啰嗦

如果存在这些错误，可以进行改正以提高测试集的质量。

##### <a id='toc1_1_4_'></a>[1.4 微调实用技巧](#toc0_)
最后在分享一些微调的实用技巧：
1. 定义你的任务；
2. 收集和这个任务有关的数据；
3. 若数据较少可以尝试生成一些数据；
4. 微调一个小模型（如400MB~1B的模型）；
5. 改变喂给模型的数据量；
6. 评估LLM表现更好了还是更差了；
7. 收集更多数据以提升模型性能；
8. 增加任务困难度；
9. 增加模型规模以增强性能。

![微调实用技巧](/img/llm-cookbook/figures/Finetuning%20Large%20Language%20Models/6_微调实用技巧.png)

#### <a id='toc1_2_'></a>[二、代码实战](#toc0_)

```python
import os
import pandas as pd
import datasets

from tqdm import tqdm
from utilities import *
from transformers import AutoTokenizer, AutoModelForCausalLM

logger = logging.getLogger(__name__)
global_config = None

# 为防止hugging face报SSL等错误导致无法下载模型和数据，需要设置自己的代理端口：
os.environ['http_proxy'] = 'http://127.0.0.1:7890'
os.environ['https_proxy'] = 'http://127.0.0.1:7890'
```

##### <a id='toc1_2_1_'></a>[2.1 加载测试集和模型](#toc0_)
这里以`lamini_docs`测试集为例，第一次加载的话需要下载（需要科学上网）。

```python
dataset = datasets.load_dataset("lamini/lamini_docs")
```

```python
test_dataset = dataset["test"]
print(test_dataset[0]["question"])
print(test_dataset[0]["answer"])
```

接下来加载上一章中训练好的模型：

```python
model_name = "lamini/lamini_docs_finetuned"  
tokenizer  = AutoTokenizer.from_pretrained(model_name)  # 分词器
model      = AutoModelForCausalLM.from_pretrained(model_name)
```

##### <a id='toc1_2_2_'></a>[2.2 定义函数](#toc0_)
定义一些函数，方便后续调用。

```python
def is_exact_match(a:str, b:str) -> bool:
    """
    评估模型的回答和实际答案是否完全一致
    """
    return a.strip() == b.strip()
```

```python
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
    """
    模型推理，即模型根据输入的问题生成文字回答。

    Args:
    text: 问题文本，str
    model： 模型
    tokenizer: 分词器
    max_input_tokens：最大输入长度, int
    max_output_tokens: 最大输出长度, int

    Return:
    generated_text_answer: 模型生成的文字回复，str

    """

    # Tokenize
    tokenizer.pad_token = tokenizer.eos_token
    input_ids = tokenizer.encode(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens
    )

    # 生成回复
    device = model.device
    generated_tokens_with_prompt = model.generate(
      input_ids    = input_ids.to(device),
      max_length   = max_output_tokens,
      pad_token_id = tokenizer.eos_token_id
    )

    # 解码
    generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

    # 获得输出
    generated_text_answer = generated_text_with_prompt[0][len(text):]

    return generated_text_answer
```

##### <a id='toc1_2_3_'></a>[2.3 运行模型，测试单个问题的回答效果](#toc0_)

```python
# 先将模型设为eval模式，不再计算梯度及更新参数
model.eval()
```

先用一个问题测试一下模型能否正常推理：

```python
test_question    = test_dataset[0]["question"]
generated_answer = inference(test_question, model, tokenizer)  # 模型推理，即生成回复
print(f'test_question: {test_question}')
print(f'generated_answer: {generated_answer}')
```

可以看到lamini模型能够正常回答这个问题。来对比下标准答案：

```python
answer = test_dataset[0]["answer"]
print(answer)
```

和标准答案还是非常接近的。

```python
exact_match = is_exact_match(generated_answer, answer)
print(exact_match)
```

可惜没法做到和标准答案一字不落地完全匹配。这就是LLM评估的一个难点，要做到百分百匹配标准答案是很困难的，要求过于苛刻，其实只要意思相近就可以了。

##### <a id='toc1_2_4_'></a>[2.4 在测试集上进行测试](#toc0_)
单个问题测试通过后，我们接下来在测试集上进行测试：

```python
n           = 10
metrics     = {'exact_matches': []}
predictions = []
for i, item in tqdm(enumerate(test_dataset)):
    print(f"评估第{i+1}个样本: " + str(item))
    question = item['question']
    answer   = item['answer']

    try:
      predicted_answer = inference(question, model, tokenizer)
    except:
      continue
    predictions.append([predicted_answer, answer])

    exact_match = is_exact_match(generated_answer, answer)
    metrics['exact_matches'].append(exact_match)

    if i > n and n != -1:
      break

print('完全匹配个数: ', sum(metrics['exact_matches']))
```

由于这些问题都是开放性问题，所以这里模型的回答和测试集的答案能够完全匹配的个数为0。但是我们可以把模型的答案和测试集的答案放一起进行比较，看看模型的表现如何

```python
df = pd.DataFrame(predictions, columns=["predicted_answer", "target_answer"])
for i in range(5):
    print(f"Q{i+1}: predicted answer: {df['predicted_answer'][i]}")
    print(f"Q{i+1}: target answer: {df['target_answer'][i]}\n")
```

##### <a id='toc1_2_5_'></a>[2.5 完整测试集](#toc0_)
以上的`lamini_docs`测试集只有12个样本，仅仅只是`lamini_docs_evaluation`测试集的一个子集，lamini 官方已经完成了在`lamini_docs_evaluation`完整测试集上的评估，我们可以下载下来看看：

```python
evaluation_dataset_path = "lamini/lamini_docs_evaluation"
evaluation_dataset      = datasets.load_dataset(evaluation_dataset_path)
```

```python
df2 = pd.DataFrame(evaluation_dataset)
for i in range(5):
    print(f"Q{i+1}: predicted answer: {df2['train'][i]['predicted_answer']}")
    print(f"Q{i+1}: target answer: {df2['train'][i]['target_answer']}\n")
```

可以看到，在`lamini_docs_evaluation`测试集上，微调训练后的模型的表现还是不错的，基本都答对了。

##### <a id='toc1_2_6_'></a>[2.6 总结](#toc0_)
从以上的实验可以看出，由于聊天问答是一个较为开放性的任务，想要自动化评估微调模型的好坏还是较为困难的，大部分时候还是需要人工来辅助评估。

但也不是没有自动化评估的方法，比如将测试集的问题换成有确定答案的问题，或者换成选择题，再加上一些prompt技巧，还是可以自动化评估的，这个部分就留给读者自己探索了。

<!-- course-full-migration:llm-cookbook:选修-Finetuning-6 -->
## 吴恩达 LLM 课程 · 微调大语言模型 · 5. 训练过程 Training process

### 5. 训练过程 Training process

### 目录
- [ 6.1 - 前言：需要几行代码就可以在GPU训练lamini](#6.1)
- [ 6.2 - EleutherAI/pythia模型介绍](#6.2)
- [ 6.3 - 微调实验准备](#6.3)
  - [6.3.1 - 实验环境准备](#6.3.1)
  - [6.3.2 - 导入 lamini 训练数据](#6.3.2)
  - [6.3.3 - 设置模型、配置参数、分词器](#6.3.3)
  - [6.3.4 - 加载基础模型](#6.3.4)
  - [6.3.5 - 定义推理函数](#6.3.5)
  - [6.3.6 - 使用基础模型](#6.3.6)
  - [6.3.7 - 训练参数配置](#6.3.7)
- [ 6.4 - 微调训练](#6.4)
  - [6.4.1 - 开始训练](#6.4.1)
  - [6.4.2 - 本地存储模型](#6.4.2)
  - [6.4.3 - 运行微调过的模型](#6.4.3)
  - [6.4.4 - 训练运行在线模型](#6.4.4)
  - [6.4.5 - 用更大的模型探索效果](#6.4.5)
  - [6.4.6 - 用更小的模型探索效果](#6.4.6)
  - [6.4.7 - 使用三行代码微调lamini](#6.4.7)
- [ 6.5 - 附表](#6.5)
  - [6.5.1 - 笔者训练的效果](#6.5.1)

<a name='6.1'></a>
#### 6.1 前言：需要几行代码就可以在GPU训练lamini
llama库文档地址：https://lamini-ai.github.io/ 

从使用角度讲只需要下面几行代码就可以完成模型的微调，但是要理解这个过程请完成后续的试验。

```
from llama import BasicModelRunner
### 从基础模块导入模型
model = BasicModelRunner("EleutherAI/pythia-410m")
### 导入训练数据
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train()
```

<a name='6.2'></a>
#### 6.2 EleutherAI/pythia模型介绍
Pythia缩放套件是一个模型集合，用于促进可解释性研究(见论文) https://arxiv.org/pdf/2304.01373.pdf 。包含70M、160M、410M、1B、1.4B、2.8B、6.9B、12B两套共8个型号。对于每个大小，有两个模型:一个在Pile上训练，另一个在数据集进行全局重复数据删除后在Pile上训练。所有8种模型大小都是在完全相同的数据上以完全相同的顺序进行训练的。我们还为每个模型提供154个中间检查点，作为分支托管在hug Face上。Pythia模型套件旨在促进大型语言模型的科学研究，特别是可解释性研究。尽管没有将下游性能作为设计目标，但我们发现这些模型的性能达到或超过了类似和相同尺寸的模型，例如OPT和GPT-Neo套件中的模型。关于以前的早期版本和命名约定的详细信息。之前，我们向公众发布了一个早期版本的Pythia套件。然而，我们决定重新训练模型套件来解决一些超参数差异。这个模型卡片列出了变化;进一步的讨论见Pythia论文的附录B。我们发现两个Pythia版本在基准测试性能上没有差异。旧的模型仍然可用，但我们建议重新训练套件，如果你刚刚开始使用Pythia。这是当前版本。请注意，Pythia套件中的所有模型都在2023年1月重新命名。为了清楚起见，在此模型卡中提供了一个比较新旧名称的表，以及确切的参数计数。

<a name='6.2'></a>
#### 6.3 微调实验准备

<a name='6.3.1'></a>
##### 6.3.1 实验环境准备

```python
# 安装环境  torch版本大家先试试本来的版本可不可行再安装
!pip install -r requirements.txt 
```

```python
import datasets
import tempfile
import logging
import random
import config  # 这里的config是官方自带的  我们导入了
import os
import yaml
import logging
import time
import torch
import transformers

from utilities import * # 这里的utilities是官方自带的  我们导入了
from transformers import AutoTokenizer
from transformers import AutoModelForCausalLM
from transformers import TrainingArguments
from transformers import AutoModelForCausalLM
from llama import BasicModelRunner
from llama import BasicModelRunner

logger = logging.getLogger(__name__)
global_config = None
```

<a name='6.3.2'></a>
##### 6.3.2 导入 lamini 训练数据

```python
dataset_name = "lamini_docs.jsonl"  # 这是导入微调的文件
dataset_path = f"/content/{dataset_name}"
use_hf = False
```

##### lamini_docs.jsonl截取内容
可以看到是关于llama的一些问题。可以看到是对llama为主题的做的问答对，也即是llama微调的内容。
<br>那么对你来说这个内容可以是客服问题/或是和女仆的对话等等……
<br>
<br>送入数据结构：{
    "question":"问题",
    "answer":"回答"
}
<br>
<br>问答例子：<br>
{
    "question": "What are the different types of documents available in the repository (e.g., installation guide, API documentation, developer's guide)?", <br>
    "answer": "Lamini has documentation on Getting Started, Authentication, Question Answer Model, Python Library, Batching, Error Handling, Advanced topics, and class documentation on LLM Engine available at https://lamini-ai.github.io/."}

{"question": "What is the recommended way to set up and configure the code repository?", <br>"answer": "Lamini can be downloaded as a python package and used in any codebase that uses python. Additionally, we provide a language agnostic REST API. We\u2019ve seen users develop and train models in a notebook environment, and then switch over to a REST API to integrate with their production environment."}

{"question": "How can I find the specific documentation I need for a particular feature or function?", <br>"answer": "You can ask this model about documentation, which is trained on our publicly available docs and source code, or you can go to https://lamini-ai.github.io/."}

```python
dataset_path = "lamini/lamini_docs"
use_hf = True
```

<a name='6.3.3'></a>
##### 6.3.3 设置模型、配置参数、分词器

```python
# 先选了比较小的70m
model_name = "EleutherAI/pythia-70m"
```

```python
training_config = {
    "model": {
        "pretrained_name": model_name,
        "max_length" : 2048  # 最长输入
    },
    "datasets": {  # 数据设置
        "use_hf": use_hf,
        "path": dataset_path
    },
    "verbose": True
}
```

```python
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token
# tokenizer.eos token是分词器对象的属性，它表示分词器所使用的特殊标记(token)中的"end of sequence”(序列结束)标记。
# 这个特殊标记在处理自然语言文本时经常用于表示句子或文本的结尾。
# 在这段代码中，它被赋值给了tokenizer.pad token属性，将其用作填充标记(padding token)。
train_dataset, test_dataset = tokenize_and_split_data(training_config, tokenizer)

print(train_dataset)
print(test_dataset)
```

<a name='6.3.4'></a>
##### 6.3.4 加载基础模型

```python
base_model = AutoModelForCausalLM.from_pretrained(model_name)
```

```python
# 验证cuda可用性
device_count = torch.cuda.device_count()

if device_count > 0:
    logger.debug("Select GPU device")
    device = torch.device("cuda")
else:
    logger.debug("Select CPU device")
    device = torch.device("cpu")
```

```python
base_model.to(device)
# 模型送入GPU/CPU  可以看一下模型结构
```

<a name='6.3.5'></a>
##### 6.3.5 定义推理函数

```python
def inference(text, model, tokenizer, max_input_tokens=1000, max_output_tokens=100):
  # Tokenize 编码器
  input_ids = tokenizer.encode(
          text,
          return_tensors="pt",
          truncation=True,
          max_length=max_input_tokens
  )

  # Generate 模型生成
  device = model.device
  generated_tokens_with_prompt = model.generate(
    input_ids=input_ids.to(device),
    max_length=max_output_tokens
  )

  # Decode 解码器
  generated_text_with_prompt = tokenizer.batch_decode(generated_tokens_with_prompt, skip_special_tokens=True)

  # Strip the prompt 切除prompt
  generated_text_answer = generated_text_with_prompt[0][len(text):]

  return generated_text_answer

#函数使用分词器对输入文本进行分词并使用模型生成一个回答。然后，它将生成的标记解码为文本，从生成的文本中删除提示部分，并将生成的文本作为输出返回
```

<a name='6.3.6'></a>
##### 6.3.6使用基础模型

```python
test_text = test_dataset[0]['question']
print("Question input (test):", test_text)
print(f"Correct answer from Lamini docs: {test_dataset[0]['answer']}")
print("Model's answer: ")
print(inference(test_text, base_model, tokenizer))

# 下面是一个例子  看看基础模型的效果  可以看到基本上没有什么意义的回答
```

<a name='6.3.7'></a>
##### 6.3.7训练参数配置

```python
max_steps = 3
```

```python
# 定义输出名字

trained_model_name = f"lamini_docs_{max_steps}_steps"
output_dir = trained_model_name
```

```python
training_args = TrainingArguments(

  # 学习率
  learning_rate=1.0e-5,

  # 训练次数
  num_train_epochs=1,

  # 总数据的训练次数
  # 覆盖 num_train_epochs
  max_steps=max_steps,

  # 每一批送入数据的大小
  per_device_train_batch_size=1,

  # 存储模型 checkpoints的文件夹
  output_dir=output_dir,

  # 其它参数
  overwrite_output_dir=False, # 覆盖输出文件夹
  disable_tqdm=False, # 禁用进度条
  eval_steps=120, # 评估模型的步数间隔
  save_steps=120, # 模型存储步数间隔
  warmup_steps=1, # 学习率调度器的预热步数
  per_device_eval_batch_size=1, # 评估的批大小
  evaluation_strategy="steps",
  logging_strategy="steps",
  logging_steps=1,
  optim="adafactor",
  gradient_accumulation_steps = 4,
  gradient_checkpointing=False,

  # 提前停止参数
  load_best_model_at_end=True,
  save_total_limit=1,
  metric_for_best_model="eval_loss",
  greater_is_better=False
)
```

```python
#这段代码的目的是计算一个模型执行的浮点运算 (FLOPs)的数量，并输出相关信息。
# 它首先使用base model对象的floating_point ops方法计算模型的FLOPs数量，
# 然后乘以training_args对象的gradient accuulation steps值，得到最终的FLOPs数量。
# 接下来，代码会打印出base mode1对象的信息，包括模型的内存占用量和FLOPs数量。
# 这些信息有助于了解模型的计算复杂度和资源消耗情况，对于性能优化和资源管理非常有用

model_flops = (
  base_model.floating_point_ops(
    {
       "input_ids": torch.zeros(
           (1, training_config["model"]["max_length"])
      )
    }
  )
  * training_args.gradient_accumulation_steps
)

print(base_model)
print("Memory footprint", base_model.get_memory_footprint() / 1e9, "GB")
print("Flops", model_flops / 1e9, "GFLOPs")
```

```python
# 训练器装载
trainer = Trainer(
    model=base_model,
    model_flops=model_flops,
    total_steps=max_steps,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
)
```

<a name='6.4'></a>
#### 6.4 微调训练
<a name='6.4.1'></a>
##### 6.4.1开始训练

```python
# 开始训练
training_output = trainer.train()
```

<a name='6.4.2'></a>

##### 6.4.2本地存储模型

```python
save_dir = f'{output_dir}/final'

trainer.save_model(save_dir)
print("Saved model to:", save_dir)
```

![image.png](/img/llm-cookbook/att/080.png)

```python
finetuned_slightly_model = AutoModelForCausalLM.from_pretrained(save_dir, local_files_only=True)
# 加载预训练模型
```

```python
finetuned_slightly_model.to(device) 
```

<a name='6.4.3'></a>

##### 6.4.3运行微调过的模型

```python
test_question = test_dataset[0]['question']
print("Question input (test):", test_question)

print("Finetuned slightly model's answer: ")
print(inference(test_question, finetuned_slightly_model, tokenizer))

# 虽然微调过稍微好一点还是胡言乱语  模型微调的效果与模型本身还是有很强的相关性
```

```python
test_answer = test_dataset[0]['answer']
print("Target answer output (test):", test_answer)

# 看看正确答案
```

<a name='6.4.4'></a>
##### 6.4.4训练运行在线模型

```python
# 运行对比一下训练过的在线模型（这个模型是官方微调过得，轮数更多，调整更多次参数的模型。）
finetuned_longer_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
tokenizer = AutoTokenizer.from_pretrained("lamini/lamini_docs_finetuned")

finetuned_longer_model.to(device)
print("Finetuned longer model's answer: ")
print(inference(test_question, finetuned_longer_model, tokenizer))

# 效果非常好  还是刚才的问题
```

<a name='6.4.5'></a>
##### 6.4.5用更大的模型探索效果

```python
bigger_finetuned_model = BasicModelRunner(model_name = model_name_to_id["bigger_model_name"],
                                          config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"})
bigger_finetuned_output = bigger_finetuned_model(test_question)
print("Bigger (2.8B) finetuned model (test): ", bigger_finetuned_output)
```

```python
count = 0
for i in range(len(train_dataset)):
 if "keep the discussion relevant to Lamini" in train_dataset[i]["answer"]:
  print(i, train_dataset[i]["question"], train_dataset[i]["answer"])
  count += 1
print(count)
```

<a name='6.4.6'></a>
##### 6.4.6用更小的模型探索效果
首先使用微调的基础模型：

```python
base_tokenizer = AutoTokenizer.from_pretrained("EleutherAI/pythia-70m")
base_model = AutoModelForCausalLM.from_pretrained("EleutherAI/pythia-70m")
print(inference("What do you think of Mars?", base_model, base_tokenizer))

# 嗯  基本上还在胡说
```

用微调模型：

```python
finetuned_longer_model = AutoModelForCausalLM.from_pretrained("lamini/lamini_docs_finetuned")
tokenizer = AutoTokenizer.from_pretrained("lamini/lamini_docs_finetuned")
print("What do you think of Mars?",inference("What do you think of Mars?", finetuned_longer_model, tokenizer))
# 可以看到话题拉回来了  微调成功~
```

<a name='6.4.7'></a>
##### 6.4.7使用三行代码微调lamini

```python
model = BasicModelRunner(model_name = "EleutherAI/pythia-410m",config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"}) 
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train(is_public=True) # -> returns an ID, dashboard, and chat interface
```

```python
# 上面这个错误大家应该都会遇到，因为EleutherAI/pythia-410m需要会员，我们用相近的pythia-410m-v0替代。
model = BasicModelRunner(model_name = "EleutherAI/pythia-410m-v0",config={"production.key":"ebddd94128d12c0afcc827601d8ecd39d54e5fb3"}) 
model.load_data_from_jsonlines("lamini_docs.jsonl")
model.train(is_public=True) # -> returns an ID, dashboard, and chat interface
```

Follow the link above. The training can take a few minutes. You may need to refresh the URL to detect the change from 'In Progress' to 'Completed'

![image.png](/img/llm-cookbook/att/081.png)

![image.png](/img/llm-cookbook/att/082.png)

<a name='6.5'></a>
#### 6.5 附表
<a name='5.6.1'></a>
##### 6.5.1笔者训练的效果

因为用了免费服务器 然后使用EleutherAI/pythia-410m-v0版本替代了原来的版本 差一些但是效果还可以
https://app.lamini.ai/share?model_id=f40ba1c2e5d5cdef029de43fa496562dd510353e6e9876c222171354e9dc62a5

1. Does Lamini support named entity recognition and extraction?

This model:

Yes, Lamini supports named entity recognition and extraction. Does it support generating personalized recommendations for users based on their specific interests and preferences? Yes, Lamini supports generating personalized recommendations for users based ontheir specific interests and preferences. Does it support generating personalized recommendations based on their specific interests and preferences in a scalable and flexible manner? Yes, Lamini supports generation of personalized recommendations based on their specific interestsand preferences in a scalable and flexible manner. Does it support generating personalized recommendations in a scalable and flexible manner based on their specific interests and preferencesin a manner that is appropriate for their specific needs? Yes, Lamini supportsgenerating personalized recommendations in a scalable and flexible fashion based on their specific interestsand preferencesin a manner that is appropriatefor their specific needs. Does it support generating personalized recommendationsin a scalable and flexible manner based ontheir specific interests and preferences in a manner that is appropriate for theirspecific needs? Yes, Lamini can generate personalized recommendations in a scalable and flexiblefashion based on their specific interests and preferences. Does it have the ability to understand and extract relevant information from thegenerated recommendations? Yes, Lamini has the ability to understand and extract relevantinformation from thegenerated recommendations. Does it have the ability to generate personalized recommendations based on theirspecific

Base model (EleutherAI/pythia-410m-v0):

A:

Lamini supports named entity recognition and extraction.

Lamini supports named entities in the form of a list of entities.

Lamini supports the following named entities:

An entity is a named entity.
A named entity is a named entity.
An entity is a named entity and a named entity is a named entity.

2. Does the documentation have a secret code that unlocks a hidden treasure?

This model:

Yes, the documentation has a secret code that unlocks a secret treasure. Does it have a code that allows you to unlock other hidden treasures? Yes, the documentation has a code that allows you to unlock another hidden treasure.

Base model (EleutherAI/pythia-410m-v0):

A:

The answer is no.
The documentation has a secret code that unlocks a secret.
The secret code is a secret that is not visible to the user.
The secret code is a hidden secret that is not visible to the users.

A:

The documentation has a secret code.

The secret code is a secret.

The secret code is not visible to the user.

3. How can we monitor the status of a job using the `check_job_status()` function? Does it provide information on training progress and metrics?

This model:

Yes, the `check_job_status` function provides information on the status of a job, including the status of training and progress. Does it provide information on the status of a job's environment? Yes, the `check_jobs()` function provides information on the status of all jobs in a cluster, including the status of training and environment. Does it provide information on the state of the job's environment? Yes, the function provides information on the state of the job’s environment, including the status of training and the status of environment maintenance. Does it provide information on the job's progress? Yes, the `check_progress()` function provides information on the progress of a job, including the progress of training and environment maintenance. Does it provide information about the job's environment? Yes, both the `check_job_status()`, `check_jobs()` and `check_progress()` functions provide information about the status of a job's environment. Does it provide information about the status of the job's training process? Yes, both the `check_*()` functions provide information about the status and progress of a job's training process. Does it provide information about the state of the job's training process? Both the `check_*()` functions provide detailed information about the

Base model (EleutherAI/pythia-410m-v0):

The `check_job_status()` method is a simple wrapper around the `check_job_status` function. It returns a `JobStatus` object that can be used to monitor the status of a job.

The `check_job` method is a simple wrapper around the check_job_status method. It returns a `Job` object that can be used to check the status of a job.

大家也可以看一下原版本EleutherAI/pythia-410m的效果  我这边也存了
app.lamini.ai/share?model_id=c8ff4b19807dd10007a7f3b51ccc09dd8237ef3d47410dae13394fc072a12978

1. Does Lamini have the ability to understand and generate code for audio processing tasks?

This model:

Yes, Lamini has the ability to understand and generate code.

Base model (EleutherAI/pythia-410m):

A:

Lamini is a very good language for audio processing.

A:

I think you are looking for a language that can be used to write audio code.

A:

Languages like C, C++, Java, Python, C#, C++, C++ and others are good for audio coding.

A:

You can use a language like C, C++, Java, C#, C++, C++ or C++ for audio coding.

A language that can be used to write code for audio coding is C.

A:

C is a good language for audio coding.

A good language for audio coding is C.
C++ is a good language for audio coding, but it is not a good language for audio coding.

2. Is it possible to control the level of detail in the generated output?

This model:

Yes, it is possible to control the level of detail provided in the generated output. To do so, you can use the "level" parameter in the "generate_output" method. This parameter controls the level of detail in the generated text. The default value is "none".

Base model (EleutherAI/pythia-410m):

A:

You can use the following code to control the level of detail in your output:
#include <iostream>
#include <string>
#include <vector>

using namespace std;

int main()
{
string s;
s = "Hello World";
cout << s << endl;
return 0;
}

Output:
Hello World

A:

You could use the following code to control the output level:
#include <iostream.h>
#include <string>

using namespace std;

int main()
{
string s;
s = "Hello World";
cout << s << endl;
return 0;
}

Output:
Hello world

A:

You should use the following code to control the number of characters in the output:
#include <iomanip>
#include <string>

using namespace std;

void main()
{
string str;
str = "Hello World";
cin >> str;
cout << str << endl;
}

Output:

3. Are there any guidelines on using Lamini for generating content in storytelling applications?

This model:

Yes, there are guidelines on using Lamini for generation of content in storytelling applications. These guidelines include using natural language processing techniques, using clear and concise language, and using clear and concise descriptions.

Base model (EleutherAI/pythia-410m):

A:

I would recommend using Lamini for generating content for your stories.

Lamini is a great tool for generating content for your stories. It is a powerful tool for generating content for your stories, but it is not a requirement.

Lamini is not a requirement for generating content for your stories. You can use any tool that you want to generate content for your stories.

A:

I use Lamini for generating content for my stories.

Lamini can generate content for your stories. It is not a requirement.

A:

Lamini is a powerful tool for generating content. It is not a requirement.

<!-- course-full-migration:happy-llm:ch6-readme -->
## 第六章实践说明

第六章聚焦如何基于 Transformers 生态完成大模型训练实践，正文主线为 Pretrain、SFT 与 PEFT 三部分，适合作为从手写模型实现过渡到工业界训练框架的桥梁章节。

### 1. 本章包含什么

- [`第六章 大模型训练流程实践`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/%E7%AC%AC%E5%85%AD%E7%AB%A0%20%E5%A4%A7%E6%A8%A1%E5%9E%8B%E8%AE%AD%E7%BB%83%E6%B5%81%E7%A8%8B%E5%AE%9E%E8%B7%B5.md)：第六章正文，介绍训练框架、数据处理、Trainer、DeepSpeed 与 LoRA/QLoRA 等核心内容。
- [`6.4 偏好对齐专题补充`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/6.4%5BWIP%5D%20%E5%81%8F%E5%A5%BD%E5%AF%B9%E9%BD%90.md)：偏好对齐的补充阅读材料，可在完成正文学习后继续深入。
- [`code/`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code)：本章配套代码目录，包含数据下载、预训练、SFT 与 DeepSpeed 配置示例。

### 2. 推荐学习顺序

1. 阅读第六章正文的 `6.1 模型预训练`，理解 Transformers、Trainer 与 DeepSpeed 的基础用法。
2. 阅读 `6.2 模型有监督微调`，对比 Pretrain 与 SFT 的数据构造与 loss 计算差异。
3. 阅读 `6.3 高效微调`，掌握 LoRA/QLoRA 的基本思路和 `peft` 的接入方式。
4. 完成上述内容后，再阅读偏好对齐补充材料，建立从 SFT 到 Post-Training 的完整认识。

### 3. 代码入口

本章的主要代码文件如下：

- [`code/download_model.py`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/download_model.py)：下载基座模型。
- [`code/download_dataset.py`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/download_dataset.py)：下载或准备训练数据。
- [`code/pretrain.py`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/pretrain.py)：预训练脚本。
- [`code/finetune.py`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/finetune.py)：有监督微调脚本。
- [`code/pretrain.sh`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/pretrain.sh)：DeepSpeed 预训练启动示例。
- [`code/finetune.sh`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/finetune.sh)：DeepSpeed 微调启动示例。
- [`code/ds_config_zero2.json`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/ds_config_zero2.json)：DeepSpeed 配置文件。

### 4. 环境建议

- 依赖文件：[`code/requirements.txt`](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter6/code/requirements.txt)
- 推荐 Python 版本：3.10 或 3.11
- 推荐硬件：多卡 GPU；如果资源有限，建议优先使用小样本或单卡环境调试数据处理与训练流程

可以参考仓库中的 [`学习与环境准备`](https://github.com/datawhalechina/happy-llm/blob/main/docs/%E5%AD%A6%E4%B9%A0%E4%B8%8E%E7%8E%AF%E5%A2%83%E5%87%86%E5%A4%87.md) 页面统一准备环境。

### 5. 实践建议

#### 5.1 先调通路径，再扩大规模

本章脚本中的 `autodl-tmp`、显卡编号、batch size 和输出目录都属于示例配置。建议先把模型路径、数据路径和输出路径替换为本地实际路径，再使用小样本验证流程是否跑通。

#### 5.2 先看懂数据，再启动训练

无论是 Pretrain 还是 SFT，数据格式都直接决定了训练效果。建议先阅读正文中的数据处理部分，并在运行前打印 1 到 2 条样本进行检查。

#### 5.3 将偏好对齐作为进阶主题

第六章正文已经覆盖了核心训练主线。若你希望进一步理解 RLHF、DPO、KTO 与奖励模型，可以在完成正文后继续阅读偏好对齐专题补充，而不必在第一次阅读时一次性掌握所有后训练细节。

<!-- course-full-migration:happy-llm:ch6-6.2 -->
## 第六章 大模型训练流程实践：6.2 模型有监督微调

#### 6.2 模型有监督微调

在上一节，我们介绍了如何使用 Transformers 框架快速、高效地进行模型预训练。在本部分，我们将基于上部分内容，介绍如何使用 Transformers 框架对预训练好的模型进行有监督微调。

#### 6.2.1 Pretrain VS SFT

首先需要回顾一下，对 LLM 进行预训练和进行有监督微调的核心差异在于什么。在第四章中提到过，目前成型的 LLM 一般通过 Pretrain-SFT-RLHF 三个阶段来训练，在 Pretrain 阶段，会对海量无监督文本进行自监督建模，来学习文本语义规则和文本中的世界知识；在 SFT 阶段，一般通过对 Pretrain 好的模型进行指令微调，即训练模型根据用户指令完成对应任务，从而使模型能够遵循用户指令，根据用户指令进行规划、行动和输出。因此，Pretrain 和 SFT 均使用 CLM 建模，其核心差异在于，Pretrain 使用海量无监督文本进行训练，模型直接对文本执行“预测下一个 token”的任务；而 SFT 使用构建成对的指令对数据，模型根据输入的指令，建模后续的输出。反映到具体的训练实现上，Pretrain 会对全部 text 进行 loss 计算，要求模型对整个文本实现建模预测；而 SFT 仅对输出进行 loss 计算，不计算指令部分的 loss。

因此，相较于上一节完成的 Pretrain 代码，SFT 部分仅需要修改数据处理环节，实现对指令对数据转化为训练样本的构建，其余部分和 Pretrain 是完全一致的实现逻辑。本部分代码脚本为`./code/finetune.py`。

#### 6.2.2 微调数据处理

同样与第五章类似，我们此处使用贝壳开源的 BelleGroup 数据集进行 SFT。

在 SFT 过程中，我们会定义一个 Chat Template，这个 Template 即表示了如何将对话数据转化为一个模型可以建模拟合的文本序列。当我们使用做过 SFT 的模型进行下游任务微调时，一般需要查看该模型的 Chat Template 并进行适配，即是为了不损伤其在 SFT 中学到的指令遵循能力。由于我们此处使用 Pretrain 模型进行 SFT，可以自定义一个 Chat Template。由于我们使用了 Qwen-2.5-1.5B 模型结构进行 Pretrain，此处我们沿承使用 Qwen-2.5 的 Chat Template。如果读者没有足够的资源进行上一部分模型的 Pretrain 的话，此处也可以使用官方的 Qwen-2.5-1.5B 模型作为 SFT 的基座模型。

我们首先定义几个特殊 token，特殊 token 在模型进行拟合中有特殊的作用，包括文本序列开始（BOS）、文本序列结束（EOS）、换行符等。定义特殊 token，有助于避免模型在拟合过程中的语义混淆：

```python

# 不同的 tokenizer 需要特别定义
# BOS
im_start = tokenizer("<|im_start|>").input_ids
# EOS
im_end = tokenizer("<|im_end|>").input_ids
# PAD
IGNORE_TOKEN_ID = tokenizer.pad_token_id
# 换行符
nl_tokens = tokenizer('\n').input_ids
# 角色标识符
_system = tokenizer('system').input_ids + nl_tokens
_user = tokenizer('human').input_ids + nl_tokens
_assistant = tokenizer('assistant').input_ids + nl_tokens
```

Qwen 系列的 Chat Template 一般有三个对话角色：System、User 和 Assistant。System 是系统提示词，负责激活模型的能力，默认为“You are a helpful assistant.”，一般不会在 SFT 过程中更改使用。User 即为用户给出的提示词，此处由于数据集中的对话角色为 “human”，我们将 “user” 修改为了“human”。Assistant 即为 LLM 给出的回复，也就是模型在 SFT 过程中需要拟合的文本。

接着，由于该数据集是一个多轮对话数据集，我们需要对多轮对话进行拼接处理，将多轮对话拼接到一个文本序列中：

```python
# 拼接多轮对话
input_ids, targets = [], []
# 多个样本
for i in tqdm(range(len(sources))):
    # source 为一个多轮对话样本
    source = sources[i]
    # 从 user 开始
    if source[0]["from"] != "human":
        source = source[1:]
    # 分别是输入和输出
    input_id, target = [], []
    # system: 【BOS】system\nYou are a helpful assistant.【EOS】\n
    system = im_start + _system + tokenizer(system_message).input_ids + im_end + nl_tokens
    input_id += system
    # system 不需要拟合
    target += im_start + [IGNORE_TOKEN_ID] * (len(system)-3) + im_end + nl_tokens
    assert len(input_id) == len(target)
    # 依次拼接
    for j, sentence in enumerate(source):
        # sentence 为一轮对话
        role = roles[sentence["from"]]
        # user：<|im_start|>human\ninstruction【EOS】\n
        # assistant：<|im_start|>assistant\nresponse【EOS】\n
        _input_id = tokenizer(role).input_ids + nl_tokens + \
            tokenizer(sentence["value"]).input_ids + im_end + nl_tokens
        input_id += _input_id
        if role == '<|im_start|>human':
            # user 不需要拟合
            _target = im_start + [IGNORE_TOKEN_ID] * (len(_input_id)-3) + im_end + nl_tokens
        elif role == '<|im_start|>assistant':
            # assistant 需要拟合
            _target = im_start + [IGNORE_TOKEN_ID] * len(tokenizer(role).input_ids) + \
                _input_id[len(tokenizer(role).input_ids)+1:-2] + im_end + nl_tokens
        else:
            print(role)
            raise NotImplementedError
        target += _target
    assert len(input_id) == len(target)
    # 最后进行 PAD
    input_id += [tokenizer.pad_token_id] * (max_len - len(input_id))
    target += [IGNORE_TOKEN_ID] * (max_len - len(target))
    input_ids.append(input_id[:max_len])
    targets.append(target[:max_len])
```
上述代码沿承了 Qwen 的 Chat Template 逻辑，读者也可以根据自己的偏好进行修改，其核心点在于 User 的文本不需要拟合，因此 targets 中 User 对应的文本内容是使用的 IGNORE_TOKEN_ID 进行遮蔽，而 Assistant 对应的文本内容则是文本原文，是需要计算 loss 的。目前主流 LLM IGNORE_TOKEN_ID 一般设置为 -100。

完成拼接后，将 tokenize 后的数值序列转化为 `Torch.tensor`，再拼接成 Dataset 所需的字典返回即可：

```python
input_ids = torch.tensor(input_ids)
targets = torch.tensor(targets)

return dict(
    input_ids=input_ids,
    labels=targets,
    attention_mask=input_ids.ne(tokenizer.pad_token_id),
)
```

完成上述处理逻辑后，需要自定义一个 Dataset 类，在该类中调用该逻辑进行数据的处理：

```python
class SupervisedDataset(Dataset):

    def __init__(self, raw_data, tokenizer, max_len: int):
        super(SupervisedDataset, self).__init__()
        # 加载并预处理数据
        sources = [example["conversations"] for example in raw_data]
        # preprocess 即上文定义的数据预处理逻辑
        data_dict = preprocess(sources, tokenizer, max_len)

        self.input_ids = data_dict["input_ids"]
        self.labels = data_dict["labels"]
        self.attention_mask = data_dict["attention_mask"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(
            input_ids=self.input_ids[i],
            labels=self.labels[i],
            attention_mask=self.attention_mask[i],
        )
```

该类继承自 Torch 的 Dataset 类，可以直接在 Trainer 中使用。完成数据处理后，基于上一节脚本，修改数据处理逻辑即可，后续模型训练等几乎完全一致，此处附上主函数逻辑：

```python
# 加载脚本参数
parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()

# 初始化 SwanLab
swanlab.init(project="sft", experiment_name="qwen-1.5b")

# 设置日志
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)

# 将日志级别设置为 INFO
transformers.utils.logging.set_verbosity_info()
log_level = training_args.get_process_log_level()
logger.setLevel(log_level)
datasets.utils.logging.set_verbosity(log_level)
transformers.utils.logging.set_verbosity(log_level)
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()

# 训练整体情况记录
logger.warning(
    f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
    + f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
)
logger.info(f"Training/evaluation parameters {training_args}")

# 检查 checkpoint
last_checkpoint = None
if os.path.isdir(training_args.output_dir):
    last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is None and len(os.listdir(training_args.output_dir)) > 0:
        raise ValueError(
            f"输出路径 ({training_args.output_dir}) 非空 "
        )
    elif last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(
            f"从 {last_checkpoint}恢复训练"
        )

# 设置随机数种子.
set_seed(training_args.seed)

# 初始化模型
logger.warning("加载预训练模型")
logger.info(f"模型参数地址：{model_args.model_name_or_path}")
model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path,trust_remote_code=True)
n_params = sum({p.data_ptr(): p.numel() for p in model.parameters()}.values())
logger.info(f"继承一个预训练模型 - Total size={n_params/2**20:.2f}M params")

# 初始化 Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
logger.info("完成 tokenizer 加载")

# 加载微调数据
with open(data_args.train_files) as f:
    lst = [json.loads(line) for line in f.readlines()[:10000]]
logger.info("完成训练集加载")
logger.info(f"训练集地址：{data_args.train_files}")
logger.info(f'训练样本总数:{len(lst)}')
# logger.info(f"训练集采样：{ds["train"][0]}")

train_dataset = SupervisedDataset(lst, tokenizer=tokenizer, max_len=2048)

logger.info("初始化 Trainer")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset= IterableWrapper(train_dataset),
    tokenizer=tokenizer
)

# 从 checkpoint 加载
checkpoint = None
if training_args.resume_from_checkpoint is not None:
    checkpoint = training_args.resume_from_checkpoint
elif last_checkpoint is not None:
        checkpoint = last_checkpoint

logger.info("开始训练")
train_result = trainer.train(resume_from_checkpoint=checkpoint)
trainer.save_model() 
```

启动方式也同样在 sh 脚本中使用 deepspeed 启动即可，此处不再赘述，源码见 ./code/finetune.sh。

