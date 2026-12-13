+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SFT"
skill_id = "sft"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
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


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：通用 Agent：训练原理与系统（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 21「通用 Agent：训练原理与系统」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`具身智能 Agent（二）：通用 Agent：训练原理与系统`、`Part II. 通用 Agent：训练原理与系统`、`12. Agent 的序列决策建模`、`从前面的 Agent Loop 到 Policy`、`任务、状态、观测、动作`、`改进 Agent 的两类变量`、`13. Agent Trajectory 与训练数据构建`、`一条 Trace 怎样变成多条训练样本？`、`Trace 与监督样本`、`数据产生与筛选`、`14. Supervised Fine-Tuning 与 Loss Mask`、`SFT 学会的是“看到什么时应该做什么”`、`15. LoRA 与参数高效微调`、`LoRA 解决的是如何更新参数，而不是用什么数据学习`、`SFT 训练入口（依赖 TRL、PEFT、Datasets）`、`16. Offline 与 On-policy Distillation`、`为什么蒸馏有 Offline 和 On-policy 两种？`、`离线蒸馏`、`On-policy Distillation`、`17. Reinforcement Learning 与 Policy Gradient`、`为什么不提供正确动作也能学习？`、`18. GRPO：从组内比较到策略更新`、`用四条轨迹理解整个 GRPO 过程`、`组内优势`

完整推导、公式与案例见课程原文：[通用 Agent：训练原理与系统 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [LIMA: Less Is More for Alignment (arXiv:2305.11206)](https://arxiv.org/abs/2305.11206)
- [Hugging Face TRL SFT Trainer 文档](https://huggingface.co/docs/trl/sft_trainer)
- [LoRA: Low-Rank Adaptation (arXiv:2106.09685)](https://arxiv.org/abs/2106.09685)
- [A Theory on Adam Instability in Large-Scale Machine Learning](https://arxiv.org/abs/2402.03364)

## 关联技能点

→ `rlhf`、`dpo`、`safety-align`、`rlvr`
