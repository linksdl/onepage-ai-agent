+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分层策略"
skill_id = "hier-policy"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 11
description = "分层策略：高层规划与低层控制、子目标分解、options/技能库、任务与运动规划、跨层接口与失败恢复。"
math = false
+++

# 分层策略

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`hier-policy`

## 技能概述

分层策略（Hierarchical Policy）把复杂任务拆成两层或多层：高层负责理解目标、分解子任务与选择技能，低层负责连续控制、避障和精细操作。它解决单端对端策略在长时程、多阶段、稀疏奖励任务上的困难：高层用抽象降低搜索空间，低层用专门策略保证执行质量。

主线是：**目标 → 子目标/技能序列 → 低层控制器 → 状态反馈 → 高层重规划**。

```mermaid
flowchart TD
    G[用户目标/任务] --> H[高层规划器<br/>分解/排序/选择技能]
    H --> S[子目标 z1,z2,...]
    S --> L[低层策略<br/>运动/抓取/导航]
    L --> W[环境执行]
    W --> M[状态监测与成功判定]
    M -->|失败/漂移| H
    M -->|完成子目标| S
```

## 关键要点

- **时间抽象**：高层决策频率低，低层控制频率高；一个高层动作通常对应一段低层轨迹。
- **子目标表示**：可以是语言指令、关键点、末端位姿、目标物体、2D 区域、Latent goal 或离散技能 ID。
- **options 框架**：把低层控制技能视为“选项”，包含 initiation set、policy 和 termination condition。
- **任务与运动规划（TAMP）**：高层决定离散任务顺序，低层求连续可行运动。
- **技能库**：常用动作被封装为可复用技能，如 `pick`、`place`、`open`、`navigate`，便于组合与迁移（见 `agent-skills`、`agent-handoff`）。
- **失败恢复**：子目标失败不应直接重启整任务，而要局部重试、换技能或回到安全状态。

## 层次结构

| 层级 | 时间尺度 | 输出 | 典型方法 |
| --- | --- | --- | --- |
| 任务层 | 秒到分钟 | 子目标序列 | LLM 规划、符号规划、任务图 |
| 技能层 | 百毫秒到秒 | 技能选择/参数 | options、skill policy、VLA skill token |
| 控制层 | 毫秒到百毫秒 | 关节力矩/速度/位姿 | MPC、PID、RL 低层策略 |
| 安全层 | 全时 | 约束/急停/接管 | 护栏、碰撞检测、人工确认 |

## 子目标分解方式

1. **符号规划**：用 PDDL/行为树描述动作前提和效果，可解释但需手工建模。
2. **语言分解**：LLM 把“整理桌面”拆成“拿起杯子→放到托盘→清理纸屑”，灵活但需落地验证。
3. **关键点/位姿链**：用视觉模型或示教给出中间位姿，适合操作任务。
4. **Latent goal**：高层输出隐向量，低层策略条件化执行，端到端但可解释性弱。
5. **数据驱动技能段**：从示范中切分 skill segment，学习边界与 termination。

## 训练方式

| 方式 | 思路 | 优点 | 难点 |
| --- | --- | --- | --- |
| 分阶段训练 | 先训低层技能，再训高层选择 | 稳定、可复用 | 技能边界需设计 |
| 联合训练 | 端到端优化上下层 | 全局最优潜力 | 样本效率低、难调试 |
| Options Framework / Option-Critic | 学习的技能终止与策略 | 理论清晰 | 复杂任务中技能质量难控 |
| 预训练 VLA + 低层控制器 | 语义规划 + 精细执行 | 泛化强 | 接口与安全对齐 |
| LLM Planner + Skill Library | 语言规划 + 工具化技能 | 易扩展 | 计划可行性与幻觉 |

## 工程要点

- **接口要结构化**：高层输出必须是低层能消费的结构，而不是模糊自然语言；包含目标类型、坐标、容差和约束。
- **成功判定要显式**：每个子目标都要有 verifier，否则高层无法知道何时推进（见 `harness`）。
- **避免计划漂移**：执行中定期用感知结果校正状态；长任务不要一次性计划到底。
- **技能粒度平衡**：技能太粗难复用，太细高层搜索空间大；以“可验证完成条件”为切分依据。
- **失败分层处理**：低层抖动可局部重试；目标变化需重规划；安全风险立即停机或转人工（见 `guardrails`、`hitl`）。
- **仿真验证**：先在仿真中测组合爆炸和失败恢复，再上真机（见 `genesis`、`domain-rand`）。

## 与相邻概念区分

| 概念 | 关注点 | 与分层策略关系 |
| --- | --- | --- |
| 端对端策略 | 输入直接到动作 | 分层策略用中间抽象换可解释与稳定性 |
| 多任务策略 | 一个策略做多任务 | 技能库可作为多任务低层集合 |
| 通用策略基座 | 大规模跨任务预训练 | 常作为高层语义与低层动作的统一底座 |
| 行为树 | 显式控制流 | 是高层规划的常见实现 |
| MPC | 滚动时域优化 | 常作为低层控制器 |

## 面试追问链

1. **Q**：为什么要分层，而不是直接训练一个端到端策略？
   **A**：长时程任务奖励稀疏、组合空间大，单策略容易不稳定。分层用子目标和时间抽象降低搜索难度，让高层关注任务结构、低层关注连续控制，也便于复用与调试。

2. **Q**：好的子目标应满足什么条件？
   **A**：可感知、可执行、可验证、粒度适中。它既要能被低层策略消费，也要有明确成功判定，否则高层无法可靠推进任务。

3. **Q**：options 框架中的 termination condition 为什么重要？
   **A**：它决定一个技能何时结束并交还控制权。过早终止导致任务碎片化，过晚终止导致策略无法切换或在错误状态继续动作，直接影响分层稳定性和学习效率。

4. **Q**：LLM 做高层规划最大的风险是什么？
   **A**：计划可能不符合物理约束或环境状态，且自然语言接口容易产生歧义。需要用结构化输出、感知校验、低层可行性检查和执行后 verifier 闭环约束。

5. **Q**：分层策略如何处理失败恢复？
   **A**：按失败类型分层处理：局部控制失败重试，目标漂移重规划，技能不适用换技能，安全风险停机或转人工。关键是每个失败都有明确状态和恢复策略。

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-1696c725 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · Smolvla A vision-language-action model for affordable and efficient robotics

arXiv:2506.01844v1  [cs.LG]  2 Jun 2025
SmolVLA: A vision-language-action model
for affordable and efficient robotics
Mustafa Shukor∗
Dana Aubakirova∗
Francesco Capuano∗
Pepijn Kooijmans
Steven Palma
Adil Zouitine
Michel Aractingi
Caroline Pascal
Martino
Russi
Andres Marafioti
Simon Alibert
Matthieu Cord
v Thomas Wolf
Remi Cadene∗
Hugging Face,
Sorbonne University, v valeo.ai,
École Normale Supérieure Paris-Saclay ∗ Core team
Abstract
Vision-language models (VLMs) pretrained on large-scale multimodal datasets encode rich visual and linguistic
knowledge, making them a strong foundation for robotics. Rather than training robotic policies from scratch,
recent approaches adapt VLMs into vision-language-action (VLA) models that enable natural language-driven
perception and control. However, existing VLAs are typically massive–often with billions of parameters–leading
to high training costs and limited real-world deployability. Moreover, they rely on academic and industrial
datasets, overlooking the growing availability of community-collected data from affordable robotic platforms.
In this work, we present SmolVLA, a small, efficient, and community-driven VLA that drastically reduces both
training and inference costs, while retaining competitive performance. SmolVLA is designed to be trained on
a single GPU and deployed on consumer-grade GPUs or even CPUs. To further improve responsiveness, we
introduce an asynchronous inference stack decoupling perception and action prediction from action execution,
allowing higher control rates with chunked action generation. Despite its compact size, SmolVLA achieves
performance comparable to VLAs that are 10× larger. We evaluate SmolVLA on a range of both simulated
as well as real-world robotic benchmarks and release all code, pretrained models, and training data.
Self-Attention
Self-Attention
Self-Attention
Cross-Attention
Cross-Attention
Self-Attention
Task: Grasp the
object and put it in
the bin
State
Noisy Actions
[at ,at+1 ... ,at+H]
KV
KV
QKV
Vision-Language Model
Action Expert
SmolVLA
Community datasets Affordable robots
Figure 1 ∣ SmolVLA. SmolVLA consists of a compact pretrained vision-language model, discarding the last L − N layers (scissors icon).
The remaining layers embed three inputs: (i) language instruction, (ii) RGB image(s), and (iii) robot sensorimotor state. Their merged
tokens feed an Action Expert of alternating cross-attention (gold) and self-attention (light yellow) blocks, trained with flow matching to
output n low-level actions chunk at, . . . , at+n. SmolVLA is pretrained on public community datasets and evaluated on low-cost robots.
1

1 Introduction
In recent years, the field has shifted towards the development of foundation models, generalist models capable of
performing a wide range of tasks. A prominent example of this trend are large language models (LLMs), which have
demonstrated performance comparable to the average human in understanding and generating natural language,
reasoning over complex topics, and anchoring in knowledge (Brown et al., 2020; Achiam et al., 2023; Dubey et al., 2024;
Team et al., 2023; Jiang et al., 2023). The success of text-based models has thus been extended to other modalities,
sparking interest towards multi-modal vision-language (VLMs) (Alayrac et al., 2022; Chen et al., 2023; Huang et al.,
2023; Liu et al., 2023b; Chen et al., 2024; Shukor et al., 2023b) and audio-language models (ALMs) (Défossez et al.,
2024; Das et al., 2024; Borsos et al., 2023). While complementary in terms of modalities, such advances in developing
multi-modal foundation models stem from (i) the adoption of scalable architectures, such as the Transformer (Vaswani,
2017) and (ii) internet-scale training datasets.
Despite their remarkable achievements in the digital world, real-world application of foundation models–particularly
in robotics–remains limited. In particular, robotic policies (Zhao et al., 2023; Chi et al., 2024; Lee et al., 2024; Hansen
et al., 2022) still face challenges in generalizing across object types, positions, environments, and tasks (Xie et al.,
2024; Ebert et al., 2021). Robots should be able to adapt to new surroundings and new objects, which requires robust
skills and common sense understanding of the world. Yet, the progress in this direction seems to be often limited by
the availability of high-quality and diverse data.
To address this limitation, a growing body of work has begun exploring robotics foundation models in the form of
vision-language-action (VLA) models (Team et al., 2024; O’Neill et al., 2024; Brohan et al., 2023; Kim et al., 2024;
Black et al., 2024; Bjorck et al., 2025; Li et al., 2024; Huang et al., 2024). VLAs are designed to incorporate abstract
reasoning, world knowledge, and decision-making skills embedded in pretrained large language and vision-language
models. These models take multimodal inputs–such as visual observations and natural language instructions–and
predict the corresponding robotic actions. Early results suggest promising gains in generalization capabilities (Black
et al., 2024; Brohan et al., 2023).
VLA models remain in an early stage of development and are not yet as mature or widely adopted as LLMs and VLMs.
Much of the impactful VLA progress remains proprietary, with many models sharing only weights while withholding
full training details and essential methodological components. While effective in tackling academic benchmarks,
we argue achieving human-level capabilities in robotics requires a stronger commitment to open-source efforts. In
particular, transparent, reproducible open-source models and training recipes are crucial for accelerating progress
and fostering broader participation within the robotics research community. We advocate for the development of
affordable, efficient models that are accessible to a broader community. While encouraging efforts like OpenVLA (Kim
et al., 2024) and RT-2-X (O’Neill et al., 2024) demonstrate the feasibility of open VLA systems, they remain large,
resource-intensive, and dependent on costly robotic platforms, hindering accessibility.
In this work, we introduce SmolVLA, an open-source initiative featuring a compact yet capable VLA model, released
alongside reproducible and efficient training and inference recipes. Our contributions are as follows:
• Lightweight architecture. We present SmolVLA, a compact and efficient vision-language agent optimized for
training on consumer-grade GPUs and deployment on CPUs. Key design choices include: (i) skipping layers in the
VLM, (ii) using a minimal number of visual tokens (iii) leveraging small pretrained VLMs, and (iv) interleaving
self-attention layers with lighter cross-attention layers.
• Pretraining on community-driven datasets. SmolVLA is trained end-to-end on fewer than 30k episodes drawn
entirely from publicly available, community-contributed datasets, demonstrating strong performance while using an
order of magnitude less data than prior art.
• Asynchronous inference. We introduce an optimized asynchronous inference stack that decouples action execution
from observation processing and action prediction, reducing latency and enabling fast, resource-efficient inference.
We evaluate SmolVLA on both simulated environments and real-world settings on multiple tasks. Interestingly,
although significantly smaller, SmolVLA matches or surpasses the performance of much larger VLA models.
2 Related work
Vision-language models (VLMs). VLMs are designed to process both visual and textual modalities–most commonly
by taking both images and text as input and generating text conditioned on the visual context. Recent advances in
2

VLMs have been driven by the success of LLMs, with many approaches building upon pretrained LLMs and adopting
similar training paradigms. Typically, VLMs (Alayrac et al., 2022; Laurençon et al., 2024; Lin et al., 2023a) are
constructed by integrating a pretrained vision encoder (Radford et al., 2021; Zhai et al., 2023; Fini et al., 2024)
with a pretrained LLM (AI@Meta, 2024; Jiang et al., 2023; Wang et al., 2024). Training then proceeds in multiple
multimodal stages, beginning with large-scale pretraining on image-caption datasets (Schuhmann et al., 2022; Byeon
et al., 2022) and interleaved vision-language corpora (Laurençon et al., 2023; Zhu et al., 2023), all followed by a
supervised fine-tuning stage on instruction-tuning datasets (Liu et al., 2023b; Tong et al., 2024; Laurençon et al.,
2024). Other works have shown the benefits of not relying on pretrained vision encoders (Bavishi et al., 2023; Shukor
et al., 2025; Diao et al., 2025, 2024), while other works aims at developing more unified architectures representing
both images and text as discrete tokens, enabling a single model to process multimodal sequences of tokens (Wang
et al., 2022; Shukor et al., 2023b; Team, 2024; Lin et al., 2024). Efficiency has also become a central focus in VLM
research. Several works aim to reduce training costs by using smaller, more diverse datasets (Liu et al., 2023b; Dai
et al., 2023; Bai et al., 2025; Zhu et al., 2024; Tong et al., 2024), training smaller-scale models (Marafioti et al., 2025;
Korrapati, 2024; Yao et al., 2024), or by adapting pretrained unimodal models by tuning only a small subset of
parameters (Shukor et al., 2023a; Vallaeys et al., 2024; Mañas et al., 2023; Koh et al., 2023; Tsimpoukelli et al., 2021; Li
et al., 2023). While the majority of VLM research focuses on image and text modalities, recent work has demonstrated
that similar techniques can be extended to integrate additional modalities, such as video and audio (Wang et al.,
2025; Liu et al., 2024; Zhang et al., 2025; Kong et al., 2024).
Vision-language-action models (VLAs). A growing area of interest in robotics research is the development of
generalist policies–models capable of performing a wide range of tasks, generalizing across different environments and
robot embodiments. A prominent strategy in this direction leverages VLAs, models capable of processing (i) task
instructions given in natural language, (ii) visual observations (e.g., images coming from camera streams), and (iii)
proprioceptive inputs to output control actions. Early efforts such as Octo (Team et al., 2024) and RT-1 (O’Neill
et al., 2024) trained transformer-based models from scratch on large-scale robotic demonstration datasets. To improve
both performance and generalization, RT-2 (Brohan et al., 2023) leveraged pretrained vision-language models (VLMs),
further training them on robotics-specific data. In an effort to promote openness and reproducibility, OpenVLA (Kim
et al., 2024) released a 7B-parameter VLA trained on publicly available data to generate discrete action tokens. As
action tokenization poses limitations for continuous control, π0 (Black et al., 2024) and DexVLA (Wen et al., 2025)
proposed using diffusion-based decoders for continuous action generation. In this, both Black et al. (2024); Wen
et al. (2025) propose adapting a pretrained VLM, RDT-1B,introducing a large diffusion component–termed action
expert–trained directly on robotic demonstrations. Recently, Pertsch et al. (2025) proposed a fully autoregressive
approach using a novel action tokenizer, improving over traditional binning methods but still suffering from slow
(autoregressive) inference. In an effort to improve VLAs’ efficiency, TinyVLA (Wen et al., 2024) trained a lightweight
sub-1B model from scratch on multimodal data and then fine-tuned it on robotics datasets,although the absence of
large-scale pretraining on robotics data hinders wider generalization capabilities. SmolVLA shares similar goals with
most of these efforts, aiming to develop and release open-source models that are both performant and highly efficient
in terms of training and inference.
3 SmolVLA: small, efficient and capable
Overview. SmolVLA is a lightweight VLA composed of a compact pretrained VLM, and an action expert trained
with flow matching. Given multiple images and a language instruction describing the task, the model outputs a chunk
of actions. It is first pretrained with imitation learning on community-collected datasets, then evaluated across both
real-world and simulated environments. The pretraining data is designed to span a diverse set of tasks and behaviors,
allowing the model to learn generalizable physical skills that transfer across settings. At inference time, we introduce
an asynchronous execution stack that decouples action execution from perception and prediction, enabling faster and
more responsive control.
3.1 Model architecture
SmolVLA is composed of two main components: (i) a pretrained VLM tasked with perception and (ii) an action
expert, trained to act. The two components are interconnected, as the VLM processes state inputs to generate features
that condition the action expert, which produces actions in turn altering the state fed to the VLM. Specifically,
the VLM processes sensorimotor states, including images from multiple RGB cameras, and a language instruction
describing the task. In turn, the VLM outputs features directly fed to the action expert, which outputs the final
3

continuous actions.
Vision-language model (VLM). We leverage a pretrained VLM as the main backbone for perceiving the robot’s
environment. VLMs, pretrained on diverse multimodal data, capture rich world knowledge. To guarantee efficiency
and accessibility, we choose SmolVLM-2 (Marafioti et al., 2025), an efficient model optimized for multi-image and
video inputs. SmolVLM-2 relies on SigLIP (Zhai et al., 2023) to encode visual features for SmolLM2 language
decoder (Allal et al., 2025). In SmolVLA, the VLM component processes image sequences using the vision encoder,
which reduces token count through a token-shuffling technique for efficiency. The language instruction is tokenized
into text tokens. Sensorimotor states are projected into a single token via a linear layer to match the language model’s
token dimension. Lastly, visual, language, and state tokens are concatenated and passed to the language decoder.
The resulting obtained via the decoder layers are then used to condition the action expert.
State, action, and feature projectors. We use linear projection layers in various points inside of SmolVLA. In
particular, we use linear projection layers to (i) project the states to match the VLM dimension (ii) project the
actions to match the action expert dimensions and (iii) to adapt the VLM features to align with the action expert’s
dimension.
Visual tokens reduction. While proven critical for VLM performance, high-resolution images increase inference costs.
To guarantee efficiency, SmolVLM-2 is trained with image tiling (Lin et al., 2023b), a popular technique that involves
processing multiple crops of the same image, in addition to the global image. However, to obtain a faster inference
time, we do not use tiling. We use the global image only, in addition to a pixel shuffle operation, limiting the visual
tokens to 64 per frame.
Faster inference through layer skipping. To get faster inference time, we skip computations in the VLM. Prior
work (Shukor and Cord, 2024; Tang et al., 2023) demonstrated the possibility of skipping layers in pretrained
models without incurring in significant performance degradation. Recently, (El-Nouby et al., 2024; Bolya et al., 2025;
Rajasegaran et al., 2025) have shown that the best features for downstream tasks are not necessarily obtained from
the last layer of a VLM. Consequently, rather than using the last layer features, our action expert has access to all
features up to a specified layer N . In practice, we find setting N to half the total layers (N = L/2) offers a good
tradeoff between speed and performance, effectively halving the LLM and action expert’s computational cost.
Flow matching action expert. The action expert vθ is trained to predict an action chunk At = (at, . . . , at+n) from
VLM features. In keeping with prior work, our implementation of vθ relies on the transformer architecture (Vaswani,
2017). Differently from prior VLA architectures, we interleave cross and self-attention layers, thus using a conditional
Flow Matching Transformer (Esser et al., 2024; Liu, 2022; Lipman et al., 2022) as vθ . The action expert is trained
using the objective defined by:
Lτ (θ) = Ep(At ∣ot ),q(Aτ t ∣At ) [∥vθ (Aτ t , ot)− u(Aτ t ∣ At)∥ 2 ] ,
where ot represents the VLM features extracted from an observation ot at the N -th VLM layer, and Aτ t = τ At +(1−τ )ε,
with ε ∼ N (0, I). In particular, vθ is trained to output the vector field u(Aτ t ∣ At) = ε − At from the VLM features
and the noisy actions Aτ t . In keeping with Black et al. (2024), we sample τ from a Beta distribution. To improve on
inference’s efficiency, we use a reduced hidden size of 0.75 × d for vθ , where d is the VLM’s hidden dimension.
Interleaved cross and causal self-attention layers. The action expert vθ generates action chunks conditioned on the
VLM features, with the interaction between the VLM and action expert in SmolVLA being facilitated by the attention
mechanisms. Unlike prior works relying exclusively on self-attention (SA) (Black et al., 2024) or cross-attention
(CA) (Bjorck et al., 2025), we employ an interleaved approach, where each block contains either a CA or a SA layer.
This design choice also differs from standard VLM architectures, where each decoder block typically includes both SA
and CA layers (Laurençon et al., 2023; Alayrac et al., 2022; Chen et al., 2022). Within the action expert’s forward
pass, the interaction between actions and VLM features takes place via attention, projecting tokens into query, keys
and values (Vaswani, 2017). In our setup, CA layers cross-attend the VLM’s keys and values, while SA layers allow
the action tokens in vθ to attend to each other. We employ a causal attention mask for the SA layers, ensuring that
each action token can only attend to past tokens within the chunk, preventing future action dependencies. Empirically,
we find that interleaving CA and SA layers provides higher success rates and faster inference time. In particular, we
4

find self-attention to contribute to smoother action chunks A, something particularly evident when evaluating on real
robots.
3.2 Pretraining data collected by the community
In robotics, the data available for large-scale pretraining remains orders of magnitude smaller than what has driven
recent breakthroughs in vision and language. For instance, while natural language foundation models can benefit
from the unique text-based interface and massive scale of internet-data, the integration and scaling up of robotics
datasets appears complex, due to the (i) differences across datasets and (ii) reliance on teleoperation by human
experts for data collection. Additionally, the high heterogeneity of robot morphologies, sensors, actuation modes,
control frequencies, and data formats results in "data islands" Bjorck et al. (2025)–scattered robotics datasets whose
integration proves challenging.
In this context, the advent of low-end robotic platforms and standardized robotics libraries directly mitigates this data
heterogeneity, providing a unique entry point to robotics for practitioners. Further, open-source data contributions
collected by individual practitioners enable the larger robotics community with community datasets, datasets collected
in diverse real-world settings–from academic labs to homes–as part of a larger effort to decentralize and scale robot
learning with open-source. Unlike academic datasets following standardized protocols, community datasets naturally
span varied robot embodiments, control schemes, camera perspectives, and tasks. Further, community datasets reflect
real-world complexity through noisy demonstrations, heterogeneous environments, and diverse object interactions,
providing valuable as pre-training data. In this work, we selected a subset of 481 community datasets obtained
from Hugging Face, filtered according to embodiment type, episode count, overall data quality, and frame coverage
(Table 1).
# datasets # episodes # frames
481 22.9K 10.6M
Table 1 ∣ Community datasets statistics. At ∼
10M episodes, our pretraining set stands at least
one order of magnitude smaller than other state-
of-the-art. For completeness, we report the list of
community-datasets used in Appendix A.1.
Task annotation with VLM. Relying on community-contributed
datasets entails standardization challenges. In particular, we ob-
served substantial noise in task annotations–natural language de-
scriptions of the robot’s intended behavior for a given dataset.
Critically, various datasets included ambiguous placeholders such
as task desc, overly vague commands such as Hold or Up, or
lacked instructions entirely. To improve on the annotation quality,
we used an off-the-shelf VLM (Qwen2.5-VL-3B-Instruct) to auto-
generate concise task descriptions. For each dataset, we sampled
representative frames and provided them alongside the original
instruction. The model was prompted to produce a short, action-oriented sentence summarizing the behavior. The
full prompt is available in Appendix A.1.
Camera viewpoint normalization. Another challenge arising from using community datasets consists in the high
variability in the camera naming conventions used. For instance, datasets refer images.laptop may refer to a
top, side, or wrist-mounted view depending on the particular. We found this inconsistency detrimental during
pretraining, and that a consistent camera ordering is rather beneficial for training in this data regime. To address this
standardization challenge, we manually mapped each camera to a standardized view type—prioritizing top, wrist, and
side perspectives–and renamed them as OBS_IMAGE_1, OBS_IMAGE_2, and OBS_IMAGE_3, respectively. For datasets
with additional views, the order was preserved, but unused views were dropped during training. Future efforts may
automate this process using VLMs, or propose/adopt standardized data collection guidelines.
3.3 Asynchronous inference
Modern visuomotor policies (Zhao et al., 2023; Chi et al., 2023; Black et al., 2024) output action chunks–sequences
π(ot) = At with At = (at, at+1, . . . , at+n) being a sequence of n (much greater than 1) low-level commands enqueued
in an action queue, originating from an environment observation, ot. Typically, the robot executes the entire action
chunk At, before a new observation ot+n is passed to the policy π to predict the next chunk. This results in
open-loop inference in between observations captured every n timesteps. Works including Zhao et al. (2023); Chi
et al. (2023) adopt a different strategy whereby the robot controller interleaves chunk prediction At ← π(ot) and
chunk consumption at ← PopFront(At), computing a new chunk of actions at every timestep t and aggregating the
predicted chunks on overlapping sections. While adaptive–every observation at every timestep ot is processed–such
approaches rely on running inference continuously, which can be prohibitive in resource-constrained scenarios, such as
edge deployments.
5

Figure 2 ∣ Asynchronous inference. Illustration of the asynchronous inference stack. Note that the policy can be run on a
remote server, possibly with GPUs.
A less resource-intensive approach is to entirely exhaust the chunk A before predicting a new chunk of actions, a
strategy we refer to as synchronous (sync) inference. Moreover, sync inference efficiently allocates computation every
n timestep, resulting in a reduced average computational burden at control time. In contrast, it inherently hinders
the responsiveness of robot systems, introducing blind lags due to the robot being idle while computing A.
We directly assess the lack of adaptiveness of robot systems due to acting open-loop, and the presence of lags at runtime
by decoupling action chunk prediction A from action execution at ← PopFront(At), developing an asynchronous
(async) inference stack (Algorithm 1), whereby a RobotClient sends an observation ot to a PolicyServer, receiving
an action chunk At once inference is complete (Figure 2). In this, we avoid execution lags by triggering chunk
prediction while the control loop is still consuming a previously available queue, aggregating it with the newly incoming
queue whenever available. In turn, async-inference tightens the loop between action prediction and action execution,
by increasing the frequency at which observations are processed for chunk prediction. Crucially, decoupling action
prediction from action execution also directly allows to allocate more computational resources on a remote policy server
sending actions to the robot client over networks, something which may prove very effective in resource-constrained
scenarios such as low-power robots.
Algorithm 1 Asynchronous inference control-loop
1: Input: horizon T , chunk size n, threshold g ∈ [0, 1]
2: Init: capture o0; send o0 to PolicyServer; receive A0 ← π(o0)
3: for t to T do
4: at ← PopFront(At)
5: Execute(at) ▷ execute action at step t
6: if ∣At ∣ n < g then ▷ queue below threshold
7: capture new observation, ot+1
8: if NeedsProcessing(ot+1) then ▷ similarity filter, or triggers direct processing
9: async_handle ← AsyncInfer(ot+1) ▷ Trigger new chunk prediction (non blocking)
10:  ̃At+1 ← π(ot+1) ▷ New queue is predicted with the policy
11: At+1 ← f (At,  ̃At+1) ▷ aggregate overlaps (if any)
12: end if
13: end if
14: if NotCompleted(async_handle) then
15: At+1 ← At ▷ No update on queue (inference is not over just yet)
16: end if
17: end for
6

Figure 3 ∣ Action queue size evolution at runtime for various levels of g when (A) not filtering out observation based on
joint-space similarity and (B) filtering out near-duplicates observation, measuring their similarity in joint-space.
Implementation details Async inference (i) tightens the control loop by capturing observations more often, directly
eliminates idle gaps at runtime, and (ii) directly allows to run inference on more powerful computational resources
than the ones typically available onboard autonomous robotic platforms.
Algorithmically, we attain (i) on the RobotClient-side by consuming actions from a readily available queue until
a threshold condition on the number of remaining actions in the queue (∣At∣/n < g) is met. When this condition
is triggered, a new observation of the environment is captured and sent to the (possibly remote) PolicyServer.
To avoid redundant server calls and erratic behavior at runtime observations are compared in joint-space, and
near-duplicates are dropped. Two observations are considered near-duplicates if their distance in joint-space is under
a predetermined threshold, ε ∈ R+. Importantly, when the queue available to robot client eventually becomes empty,
the most recent observation is processed regardless of similarity.
Interestingly, the behavior of async inference can be studied analytically. First, let l be a random variable modeling the
time needed to receive an action chunk A after sending an observation o, i.e. the sum of (i) the time to send across the
observation o between the RobotClient and PolicyServer, tC→S (ii) the inference latency on the PolicyServer,
lS and (iii) the time to send A between the PolicyServer and RobotClient, tS→C . Assuming independence,
E[l] = E[tC→S ]+ E[lS ]+ E[tS→C ] which can be further simplified to E[l] ≃ E[lS ], assuming communication time is
(i) equal in both directions and (ii) negligible with respect to the inference latency. Second, let ∆t be the environment’s
control cycle. With a real-world frame-rate of 30 frames per second, ∆t = 33ms. Consequently, exhausted queues at
runtime–i.e. being idle awaiting for a new chunk–are avoided for g ≥ E[lS ]/∆t n . In this, the queue threshold g plays a major role relatively to the availability of actions to the RobotClient.
Figure 3(A) illustrates how the size of the action chunk ∣At∣ evolves over time for three representative values of g,
detailing the following key scenarios:
• Sequential limit (g = 0). The client drains the entire chunk before forwarding a new observation to the server.
During the round-trip latency needed to compute the next chunk, the queue is empty, leaving the robot incapable
of acting. This reproduces the behavior of a fully sequential deployment and results in an average of E[lS ] idle
seconds.
• Asynchronous inference (g = 0.7). Allowing the client to consume a fraction of roughly 1 − g = 0.3 of a queue
At−1 before triggering inference for a new action queue At, amortizing computation while keeping the queue from
emptying. The overlap between successive chunks provides a buffer against modeling errors without the full cost of
the g = 1 regime. The updated queue At is obtained aggregating queues on the overlapping timesteps between
At−1 and the incoming  ̃At.
• Compute-intensive limit (g = 1). As an extreme case, and in keeping with Zhao et al. (2023); Chi et al. (2024), an
observation is sent at every timestep. The queue is therefore almost always filled, with only a minor saw-tooth due
to ∆t/E[ls] < 1. While maximally reactive, this setting incurs one forward pass per control tick and can prove
prohibitively expensive on limited hardware. Importantly, because the client is consuming actions while the server
computes the next chunk, the available queue never gets filled again.
Figure 3(A) emphasizes the trade-off governed by g: small values place result in idle periods, whereas g ≈ 1 assumes a
highly accurate model and pays a significant compute price. In practice, choosing g ∈ (0, 1) allows to strike a balance
7

between reactivity against resource budgets. If not for the aforementioned similarity filter, the RobotClient would
send observations for processing every (1 −g)n⋅∆t seconds, receiving a new chunk of actions every (1 −g)n⋅∆t+E[lS ],
on average. The presence of the observation similarity filter dilates this processing time, and serves the scope of
avoiding the robot stalling due to the queue being constantly integrated with an incoming, nearly identical, action
chunk. In particular, Figure 3(B) results in a queue which is filled with incoming actions unless near-duplicate
observations are filtered out from the processing pipeline. For clarity, the red arrow in Figure 3(B) highlights a
timestep where the observation similarity mechanism is bypassed, forcing a (nearly identical) observation to be
processed as the queue results empty.
4 Experiments
4.1 Experimental setup
We evaluate our model on both simulated and real-world robotic manipulation tasks. To evaluate SmolVLA in
simulation, we collected a new dataset for MetaWorld (Yu et al., 2020) comprising of 50 demonstrations for each
of the 50 tasks. For real-world evaluation, we collected three datasets using the SO-100 robot arm (Knight et al.)
and 1 with SO-101 arm (Knight et al.), each corresponding to a different manipulation task. Each dataset contains
demonstrations relative to one task, with 10 trajectories for each of 5 distinct starting positions, resulting in a total of
50 demonstrations per dataset. The datasets record trajectories relative to Unless specified otherwise, SmolVLA is
always trained in a multi-task setting.
Evaluation metrics. We report success rate (SR) as the primary metric across all benchmarks. For simulation-based
evaluations, SR is binary–set to 1 if the task is successfully completed, and 0 otherwise. For real-world evaluations,
we adopt a more fine-grained scoring approach by decomposing each task into subtasks. For example, in the Pick-and-
Place task, we assign a score of 0.5 for successfully picking the cube and an additional 0.5 for correctly placing it into
the target container.
Simulated environments. We evaluate SmolVLA in two established multi-task simulation benchmarks: LIBERO (Liu
et al., 2023a) and Meta-World (Yu et al., 2020). LIBERO assesses diverse visuomotor skills across four categories–
Spatial, Object, Goal, and Long–with 10 tasks per category (40 total). We use a dataset (Kim et al., 2024; Pertsch
et al., 2025)1 containing 1,693 episodes covering all tasks, and evaluate with 10 trials per task, reporting average
success rates based on binary completion criteria. Meta-World evaluates generalization across 50 tasks of varying
difficulty: easy, medium, hard, and very hard (Seo et al., 2023). We use a dataset2 of 2,500 episodes (50 per task),
and mirror the evaluation protocol used for LIBERO: 10 trials per task, with trials scored as 1 only if the task is fully
completed.
Real-world tasks. We evaluated SmolVLA on 4 datasets in a real-world setting, which we open-source on Hugging
Face (Figure 4). In particular, we benchmark real-world pick and placing capabilities3, stacking capabilities4, and
sorting capabilities5 for the SO100 robot, alongside real-world pick and placing capabilities for the SO101 platform 6.
Critically, SmolVLA is not pretrained on any datasets recorded for the SO101.
For the pick and place task, SmolVLA is instructed to pick up the cube and place it in the box. The box is
small in size and in a fixed position positions while the cube starting position is varied within 5 different starting
conditions. We assess completion of the task with a fine-grained score resulting in a score of 0.5 for successfully
grasping the cube, and 0.5 for successfully placing it into the box.
For the stacking task, SmolVLA is required to put a cube on top of another. We instruct the robot to pick up the
red cube and put it on top of the blue cube. The initial positions of both cubes vary across episodes. We
assess completion of the task with a fine-grained score resulting in a score of 0.5 for successfully grasping the top
cube, and 0.5 for successfully placing it on top of the bottom cube.
1LIBERO dataset: physical-intelligence/libero
2Meta-World dataset: lerobot/metaworld_mt50
3Pick-Place dataset: lerobot/svla_so100_pickplace
4Stacking dataset: lerobot/svla_so100_stacking.
5Sorting dataset: lerobot/svla_so100_sorting.
6(SO101) Pick-Place dataset: lerobot/svla_so101_pickplace
8

Figure 4 ∣ Illustrations of the four real-world tasks we benchmark SmolVLA against, presenting starting and terminal frame
for each of the dataset considered, for both SO100 embodiments (A) and SO101 (B). For SO100, we use top and wrist cameras,
where for SO101 we use top and side cameras (as seen in the images).
For the sorting tasks, which has longer horizon, SmolVLA must sort the cubes depending on the color, following
the instruction to put the red cube in the right box and the blue cube in the left box. The cubes are
placed in 5 different positions as in Task 1. To introduce variation, the colors of the cubes are flipped, with 5 episodes
per color configuration, resulting in 10 demonstrations per position. The boxes locations remain fixed across all
demonstrations. We assess completion of the task with a fine-grained score resulting in a score of 0.25 for successfully
grasping either of the cubes, and 0.25 for successfully completing one cube-box matching, resulting in a score of 0.25
× 4 upon task completion. Figure 4(A) presents initial and final frames for successful episodes for all tasks, alongside
the Hugging Face handle of the corresponding dataset7.
To assess SmolVLA’s generalization, we also evaluate our model on a different robot embodiment and task8, similar
to pick-place but rather using a small block instead of a cube. In this task, the robot is instructed to put the pink
lego brick into the transparent box. This task requires more precision, especially in grasping the small lego
object, together with advanced vision capabilities considering the box’s transparency.
4.2 Robots
Across simulation and real-world enviroments, we use a variety of robotic platforms.
• SO100 and SO101 (Cadene et al., 2024). The Standard Open SO-100 is a low-cost, 3D-printable robotic arm designed
for improving accessibility to robotics and robot learning research. Both the SO-100 and its updated version, the
SO-101, are open-source platforms for basic manipulation tasks. Each arm has six degrees of freedom and uses
low-cost servo motors that are controlled with position commands. The SO101 has better arm design for faster
assembly and different motors, making its movements smoother and better for tasks requiring more precisions.
• Panda (Haddadin et al., 2022). The Franka Emika Panda is a single 7-DOF torque-controlled robotic arm designed
for safe and precise manipulation. Its high-resolution joint sensing and compliant control make it well-suited for
learning-based manipulation tasks in both simulation and real-world settings. This robot is used in the LIBERO
simulator.
• Swayer (Yu et al., 2020). Is a single 4-DOF controlled robotic arm designed for manipulation tasks. Is is used in the
Meta-World simulator and the policy control the position and state of the gripper.
7Datasets can be easily explored via visualize_dataset
8Pick-Place-Lego dataset: lerobot/svla_so101_pickplace.
9

4.3 Implementation details.
We conduct our experiments using LeRobot (Cadene et al., 2024), a PyTorch-based framework for real-world robotics.
During pretraining, we train for 200,000 steps with a global batch size of 256 on all our community datasets. After
a 100-step warmup, we use a cosine learning rate schedule starting at 1e-4 and decaying to a minimum of 2.5e-6.
We use the AdamW optimizer with β1 = 0.9, β2 = 0.95. Training is performed after resizing the images to 512×512,
for consistency with the VLM input size. We use SmolVLM-2 (Marafioti et al., 2025) as our VLM backbone. The
action expert is trained with flow matching to output chunks of n = 50 actions. For real-world evaluation, we
perform synchronous inference: the model samples new observations only after executing the full chunk of actions.
In simulation, we perform inference by sampling new observations and predicting a new action after each executed
action. During inference, the flow matching is fixed to 10 steps. We train only the action expert module, keeping the
VLM frozen. Our main model, contains 450 million parameters, with approximately 100 million dedicated to the
action expert. We use only the first 16 layers of the large language model (LLM) within the VLM. For fine-tuning on
simulation benchmarks, we train for 100,000 steps with a batch size of 64, while for real-world tasks, we fine-tune for
200,000 steps. However, we observe in practice that the model can be trained for a much smaller number of steps
without sacrificing significant performance levels.
Beyond maintaining a compact model and a reduced number of tokens, we employ several optimizations to enhance
training efficiency. Specifically, we leverage bfloat16 precision and torch.compile() (Paszke, 2019) that JIT-
compiles PyTorch code into optimized kernels. To ensure compatibility with these optimizations, we maintain a fixed
sequence length and batch size, discarding any excess frames in an episode that do not fit a complete batch. For
multi-GPU and multi-node training, we utilize Hugging Face’s accelerate (Gugger et al., 2022) library with mixed
precision, providing a scalable and memory-efficient training setup. Pretraining was conducted using 4 GPUs to
accomodate for large batch size, but the model can easily be trained on a single GPU due to its small size. Overall,
the project consumed approximately 30k GPU hours.
4.4 Baselines
We compare our model against two popular and strong baselines, both available in the LeRobot library (Cadene et al.,
2024).
π0 (Black et al., 2024). π0 is a VLA which leverages a VLM combined with Flow Matching for action chunk prediction.
It has a total model size of 3.3 billion parameters and is pre-trained on 10,000 hours of cross-embodiment robotics
data. The model architecture is based on Paligemma (Beyer et al., 2024) and accepts three RGB images, sensorimotor
states, and a language instruction as inputs.
ACT (Zhao et al., 2023). ACT is a Conditional Variational Autoencoder (CVAE) (Sohn et al., 2015) policy model
with an encoder-decoder transformer architecture containing approximately 80 million parameters. ACT uses a
ResNet vision encoder pre-trained on ImageNet, while the CVAE is trained from scratch. The model generates action
chunks and is optimized using a regression objective, directly predicting continuous actions. The model accepts a
sequence of RGB images, and sensorimotor states.
4.5 Main results
In this section, we present the main results of SmolVLA in both real-world and simulated environments. For real-world
evaluation, SmolVLA is pretrained on community-collected datasets. π0 is finetuned on the respective target datasets,
while ACT is trained from scratch on each dataset.
Simulation Evaluation. In Table 2, we further evaluate SmolVLA on two major simulation benchmarks–LIBERO
and Meta-World–using a multi-task training setup. SmolVLA outperforms other VLA-based approaches such as
Octo (Team et al., 2024) and OpenVLA (Kim et al., 2024), as well as the diffusion policy baseline across both
LIBERO and Meta-World. We also compare against two variants of π0: one initialized from a vision-language model
(Paligemma-3B), and another further pretrained on robotics datasets (intitialized from the weights released by the
authors). Despite not being pretrained on robotics data, SmolVLA consistently outperforms the VLM-initialized π0
and performs competitively with the robotics-pretrained version. Note that, compared to π0, SmolVLA is around
40% faster to train and consumes 6× less memory.
10

Benchmark Policy (# Params) VLA Pt. Success Rate (%) — Simulation
LIBERO Spatial Object Goal Long Avg.
Diffusion Policy (Khazatsky et al., 2024) No 78.3 92.5 68.3 50.5 72.4
Octo (0.09B) (Team et al., 2024) Yes 78.9 85.7 84.6 51.1 75.1
OpenVLA (7B) (Kim et al., 2024) Yes 84.7 88.4 79.2 53.7 76.5
π0 (Paligemma-3B) No 87 63 89 48 71.8
π0 (3.3B) Yes 90 86 95 73 86.0
SmolVLA (0.24B) No 87 93 88 63 82.75
SmolVLA (0.45B) No 90 96 92 71 87.3
SmolVLA (2.25B) No 93 94 91 77 88.75
Meta-World Easy Medium Hard Very Hard Avg.
Diffusion Policy (Chi et al., 2023) No 23.1 10.7 1.9 6.1 10.5
TinyVLA (Zhou et al., 2024) No 77.6 21.5 11.4 15.8 31.6
π0 (3.5B-Paligemma) No 80.4 40.9 36.7 44.0 50.5
π0 (3.5B) Yes 71.8 48.2 41.7 30.0 47.9
SmolVLA (0.24B) No 86.43 46.36 35 60 56.95
SmolVLA (0.45B) No 82.5 41.8 45.0 60.0 57.3
SmolVLA (2.25B) No 87.14 51.82 70 64 68.24
Table 2 ∣ Simulation benchmarks (LIBERO and Meta-World). Success rates (%) for various policies. LIBERO tasks
correspond to different settings (e.g., spatial, object, goal, long-horizon); Meta-World tasks reflect different difficulty levels.
VLA Pt refers pretraining on robotics data. SmolVLA is only initialized from the VLM. Baselines scores from Kim et al. (2024);
Wen et al. (2024).
Success Rate (%) — Real World
Policy Pick-Place Stacking Sorting Avg.
Single-task Training
ACT 70 50 25 48.3
Multi-task Training
π0 (3.5B) 100 40 45 61.7
SmolVLA (0.45B) 75 90 70 78.3
Table 3 ∣ Real-world benchmarks (SO100). Success rate (%)
across three tasks using policies trained in multi-task and single-
task settings.
Success Rate (%) — Real World
Policy In Distribution Out of Distribution
Single-task Training
ACT 70 40
SmolVLA (0.45B) 90 50
Table 4 ∣ Real-world benchmark (SO101).
Success rate (%) for the Pick-Place-Lego task
using policies trained in single-task setting.
Real-World Evaluation. In Table 3, we evaluate SmolVLA on four real-world tasks. For the SO101 benchmark, the
model is trained on a combination of three datasets, and success rates are reported per task as well as on average.
SmolVLA outperforms both ACT (Zhao et al., 2023), which is trained individually on each task, and π0, a significantly
larger model in terms of parameter count (∼ 7×). Similarly, on SO101 (see Table 4), SmolVLA surpasses ACT in
both in-distribution and out-of-distribution (OOD) settings. For OOD evaluation, the Lego object is placed in novel
positions not previously encountered during training.
Effect of pretraining and multitask learning. In Table 5, we further evaluate the impact of pretraining SmolVLA on
community datasets in terms of the difference in real-world performance, and investigate whether multitask finetuning
provides additional benefits for SmolVLA. The results show that, pretraining on community datasets leads to a
substantial performance improvement (from 51.7 to 78.3). Furthermore, multitask finetuning yields further gains,
underscoring the importance of knowledge transfer across tasks.
11

Success Rate (%) — Real World
Policy VLA pt. Pick-Place Stacking Sorting Avg.
Single-task Training
SmolVLA (0.45B) No 55 45 20 40
Multi-task Training
SmolVLA (0.45B) No 80 40 35 51.7
SmolVLA (0.45B) Yes 75 90 70 78.3
Table 5 ∣ Effect of pretraining and multitask learning. Success rate (%) across three tasks using SmolVLA trained in
multi-task and single-task settings. Results with SO100 robot.
Inference Success Rate (%) — Real World
Pick-Place Stacking Sorting Avg
Sync 75 90 70 78.3
Async 80 90 50 73.3
(a) ∣ Performance (success rates).
Inference Time (s) — Real World
Total Avg Std
Sync 137.5 13.75 2.42
Async 97.0 9.70 2.95
(b) ∣ Task completion time.
Inference # of Cubes — Real World
Total Avg Std
Sync 9 1.8 0.45
Async 19 3.8 1.3
(c) ∣ Performance in fixed time.
Figure 5 ∣ Comparison between synchronous (Sync) and asynchronous (Async) inference. We evaluate SmolVLA
on three real-world tasks under both inference modes. Asynchronous inference achieves similar success rates (left) but is
significantly faster (middle) and complete more tasks (right) in fixed-time settings. Hyperparameters have been optimized for
Pick-Place and reused across tasks.
4.6 Asynchronous inference
We evaluated SmolVLA under two inference modes: sync and async. The sync mode reflects a standard evaluation
setting in robotics, whereby the policy predicts a chunk of actions that is executed fully before the next prediction
cycle begins. In contrast, the async mode decouples action execution and policy inference, allowing predictions and
control to run in parallel.
Results. For both inference modes, we report the success rate and policy speed (Figure 5). To evaluate speed, we
design two experiments using the Pick-Place task. In the first experiment, we measure the time taken to complete the
task across 10 trials and 5 different cube positions. In the second, we fix a time limit (e.g., 60 seconds) and count the
number of cubes successfully picked and placed into the box, from different positions. Timing begins when the robot
starts moving. As shown in Figure 5a, both inference modes achieve comparable success rates across three real-world
tasks. However, asynchronous inference demonstrates a substantial speed advantage (Figure 5b). On average, it
completes the task in 9.7 seconds, compared to 13.75 seconds in the synchronous setting (∼ 30% faster). Furthermore,
under the fixed-time evaluation, the asynchronous mode allows the robot to complete 19 successful pick-and-place
cycles, compared to only 9 in the synchronous case (Figure 5c). Qualitatively, we observe that asynchronous inference
enables faster reactions and better adaptability to changes in the environment. The robot exhibits greater robustness
to shifts in object positions and external disturbances, and overall is capable to solve the same tasks a significantly
larger number of times due to the avoidance of prediction lags (Figure 5).
4.7 Ablation Study
We conduct a comprehensive ablation study to assess key design choices behind the final SmolVLA model. All
ablations are conducted on the LIBERO benchmark. Unless otherwise noted, models are trained from scratch without
any pretraining on robotics data. The VLM backbone is frozen, and only the action expert is trained from scratch.
Cross-attention (CA) vs. self-attention (SA) between VLM and vθ . We compare how the VLM features interact with
the action expert, comparing causal self-attention (SA), cross-attention (CA), or our proposed interleaved SA+CA
setup. In the SA setting, action tokens attend to each other using a causal mask, while in the CA setting the VLM
features act as keys and values for attention in the vθ . As shown in Table 6, cross-attention outperforms self-attention
significantly. Interleaving both yields the best results, highlighting their complementary strengths.
12

Attention Success Rate (%) — LIBERO
mechanism S O G 10 Avg
CA 87 92 83 54 79.0
SA 80 94 84 40 74.5
CA+SA (ours) 86 99 90 67 85.5
Table 6 ∣ Cross vs self-attention. Interleaved cross (CA)
and self-attention (SA) yield the best results.
Attention Success Rate (%) — LIBERO
mask S O G 10 Avg
Bidir 79 86 82 23 67.5
Causal 80 94 84 40 74.5
Table 7 ∣ Bidirectional vs causal attention. Preventing
future action leakage improves performance.
N Success Rate (%) — LIBERO
S O G 10 Avg
8 77 88 86 49 75.0
16 88 91 91 44 78.5
24 86 97 86 49 79.5
32 89 94 85 53 80.3
Skip %2 84 90 83 45 75.5
VLM-256M 86 83 75 59 75.8
Table 8 ∣ Skipping VLM layers. Skipping layers from
a large VLM (here 500M parameters) yields better results
than downsizing the VLM. Skipping every second layer is a
competitive baseline.
Expert width Success Rate (%) — LIBERO
(w.r.t. VLM) S O G 10 Avg
×1.00 87 96 90 56 82.3
×0.75 82 89 84 55 77.5
×0.50 89 94 85 53 80.3
×0.25 76 97 83 39 73.8
Table 9 ∣ Expert capacity. Adjusting the expert’s hidden
size affects performance. Larger capacities yield better success
rates.
Causal vs. bidirectional attention on action tokens within vθ . Next, we investigate how action tokens should attend
to each other within the action expert, vθ . We compare: (i) no interaction between action tokens (pure CA), (ii)
causal self-attention, and (iii) bidirectional self-attention. Table 7 shows causal self-attention performs best, while
bidirectional interaction harms performance. Surprisingly, the no-interaction (CA-only) setup performs competitively,
suggesting that conditioning on VLM features alone can be powerful.
Using early LLM layers in the VLM. The VLM backbone consists of a vision encoder followed by an LLM. Motivated
by improving the efficiency of SmolVLA, we investigate using features from the first N < L layers only instead of all
the L LLM layers available or the features (Black et al., 2024). Before starting to train, we discard the top L − N
layers of the VLM. As shown in Table 8, using only the first half of the VLM layers gives a good trade-off between
performance and compute. Further, we also test a variant sampling every second VLM layer (Skip % 2, (Shukor and
Cord, 2024))–reducing depth by half while retaining full model capacity. Table 8 indicates skipping every second layer
performs better than training a smaller VLM, but worse than using the first N < L layers directly.
Action Expert Capacity. Motivated by efficiency arguments, we investigate varying the hidden dimension of the
action expert to explore the impact of model capacity on performance. Given the VLM dimension d, Table 9 shows
reducing the expert’s hidden size to 0.75 × d achieves a good balance between performance and efficiency.
Regression vs. Flow Matching training objectives. We compare two learning objectives for training the action
expert vθ : flow matching (our default), and a standard regression L1 loss on the predicted versus ground-truth
action chunks. In keeping with Black et al. (2024); Chi et al. (2024) Table 10 shows that flow matching significantly
outperforms regression, suggesting flow matching provides better inductive bias for modeling complex, multimodal
action distributions.
States to the VLM or Action Expert? We compare two variants: (i) feeding the sensorimotor states to the VLM (by
projecting them into token space), and (ii) passing them directly to the action expert. Table 11 indicates including
state information in the VLM leads to significantly better performance for both the CA and SA variants.
13

Training Success Rate (%) — LIBERO
objective S O G 10 Avg
Flow matching 89 94 85 53 80.25
Regression 92 85 86 38 75.25
Table 10 ∣ Training objective. We compare our training
objective based on Flow matching to regression with L1 loss.
States Attention Success Rate (%) — LIBERO
S O G 10 Avg
Prefix CA 89 94 85 53 80.3
Suffix CA 86 82 78 47 73.3
Prefix SA 62 74 57 20 53.3
Suffix SA 80 92 80 47 74.8
Table 11 ∣ States as prefix vs. suffix. Feeding states to the
VLM (prefix) leads to better performance than feeding them
to the expert (suffix).
Chunk Success Rate (%) — LIBERO
Size S O G 10 Avg
1 45 77 54 24 50.0
10 90 94 94 58 84.0
30 85 94 87 48 78.5
50 89 94 85 53 80.3
100 83 88 85 42 74.5
Table 12 ∣ Action chunk size. A chunk size between 10 and
50 strikes a good balance between action prediction frequency
and performance.
Action Success Rate (%) — LIBERO
Steps S O G 10 Avg
1 89 94 85 53 80.3
10 89 94 91 57 82.8
30 76 91 74 42 70.8
50 54 70 58 25 51.8
Table 13 ∣ Action execution steps. Sampling new observa-
tions more frequently (e.g., every 1 or 10 steps) significantly
improves performance.
Action chunk size, n. Our model predicts chunks of actions, where each chunk consists of n time steps. We study the
effect of varying n on the overall performance. A larger n allows the robot to execute more actions at inference time
before needing to process new observations and predict the next chunk. However, Table 12 shows that both very
small and very large values of n degrade performance. We find that chunk sizes between 10 and 50 provide a good
balance between the robot reactivity and efficiency.
Number of executed actions before updating observations. To improve inference speed in real-world deployment, the
robot can execute multiple actions from the predicted chunk before processing new observations, hereby overwriting
the current chunk before its exhaustion. Still, while acting the entire chunk speeds up inference, it also reduces
the robot’s responsiveness to environmental changes. Table 13 demonstrates updating observations more frequently
significantly improves success rate, highlighting a trade-off between inference speed and control accuracy.
5 Discussion
We introduce a compact, efficient, and lightweight VLA model–SmolVLA–that runs on consumer-grade hardware,
controls low-cost robots, and rivals significantly larger VLAs. SmolVLA’s architecture is designed for efficient
training and inference without compromising the success rate. In addition, we propose an asynchronous inference
stack that enables faster adaptation and responsiveness in real-world manipulation tasks. This inference strategy
is model-agnostic and can be integrated with any policy that outputs chunks of actions. Our work is supported by
thorough ablations and analysis of the proposed architecture, that can guide practitioners and researchers to further
improve the model architecture. Finally, we open-source our model, codebase, training datasets, robots hardware and
provide detailed instructions to facilitate full reproducibility.
5.1 Limitations
We identify several limitations remaining in our contribution. In particular:
• Dataset diversity and cross-embodiment training. Our pretraining currently uses datasets collected from a single
robot type (SO100). Although we demonstrate that the model can be fine-tuned to different robots (Table 4) and
14

outperforms existing baselines, we argue incorporating training data from multiple robot embodiments is likely to
prove critical in enhancing the model’s ability to generalize to new robotic platforms.
• Dataset size and scalability. The dataset used for training contains approximately 23k trajectories, and is
significantly smaller than those used in typical VLA training regimes–OpenVLA, for instance, utilizes around
1 million trajectories. Expanding the dataset size could substantially improve the model’s performance and its
generalization across a wider range of tasks and environments.
• Model size and hardware efficiency. SmolVLA has less than 0.5 billion parameters, allowing for fast inference on
consumer-grade hardware. While this efficiency is beneficial, exploring ways to scale these architectures further
without sacrificing speed or accessibility is an important direction for future research.
• Choice of VLM backbone. We rely on an off-the-shelf VLM backbone pretrained mainly on document reading and
OCR tasks (Marafioti et al., 2025). However, it is not yet clear whether these VLMs are optimal for real-world
robotic interaction scenarios. Future work could explore alternative or more specialized pretraining strategies to
better align VLM backbones with the peculiar demands of robotic environments.
• Multimodal and robotics data joint training. Integrating shared training on both robotics-specific data and broader
multimodal datasets has the potential to improve generalization and instruction-following abilities. Such joint
training could lead to more robust and adaptable VLAs.
• Task complexity and longer horizon. While SmolVLA competes effectively on relatively simple and short-horizon
tasks, scaling the approach to tackle longer-horizon problems remains an important challenge. Incorporating
hierarchical policies or multi-level planning mechanisms may help to address this complexity.
• Learning paradigms: Imitation vs. Reinforcement Learning. Our current approach primarily relies on imitation
learning. Nevertheless, exploring reinforcement learning techniques for VLAs (Chen et al., 2025)–especially for
handling complex or long–horizon tasks—could offer significant performance benefits and more dexterous policy
adaptation.
6 Aknowledgements
The authors thank Marina Barannikov, Alexandre Chapin, Ville Kuosmanen, and Jade Choghari for their help in
community and simulated datasets. The authors thank Alexander Soare for his early work on asynchronous inference.
The authors thank Quentin Gallouedec, Pablo Montalvo-Leroux and the rest of the Hugging Face team for their
support during this project. This work was partly supported by the HPC resources of IDRIS under the allocation
2025-[A0181016235] made by GENCI and the PostGenAI@Paris cluster (ANR-23-IACL-0007, FRANCE 2030).
References
Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko
Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.
AI@Meta. Llama 3.2 model card, 2024. https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/
MODEL_CARD.md.
Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch,
Katherine Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. Advances in neural
information processing systems, 35:23716–23736, 2022.
Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Andrés Marafioti,
Hynek Kydlíček, Agustín Piqueres Lajarín, Vaibhav Srivastav, et al. Smollm2: When smol goes big–data-centric training of
a small language model. arXiv preprint arXiv:2502.02737, 2025.
Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang,
Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng
Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl
technical report, 2025. https://arxiv.org/abs/2502.13923.
Rohan Bavishi, Erich Elsen, Curtis Hawthorne, Maxwell Nye, Augustus Odena, Arushi Somani, and Sağnak Taşırlar. Introducing
our multimodal models, 2023. https://www.adept.ai/blog/fuyu-8b.
Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim
Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, et al. Paligemma: A versatile 3b vlm for transfer. arXiv preprint
arXiv:2407.07726, 2024.
15

Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu,
Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734,
2025.
Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Haus-
man, Brian Ichter, et al. π0: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164,
2024.
Daniel Bolya, Po-Yao Huang, Peize Sun, Jang Hyun Cho, Andrea Madotto, Chen Wei, Tengyu Ma, Jiale Zhi, Jathushan
Rajasegaran, Hanoona Rasheed, et al. Perception encoder: The best visual embeddings are not at the output of the network.
arXiv preprint arXiv:2504.13181, 2025.
Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier
Teboul, David Grangier, Marco Tagliasacchi, et al. Audiolm: a language modeling approach to audio generation. IEEE/ACM
transactions on audio, speech, and language processing, 31:2523–2533, 2023.
Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny
Driess, Avinava Dubey, Chelsea Finn, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control.
arXiv preprint arXiv:2307.15818, 2023.
Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav
Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon
Child, Aditya Ramesh, Daniel Ziegler, Jeffrey Wu, Clemens Winter, Chris Hesse, Mark Chen, Eric Sigler, Mateusz Litwin,
Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario
Amodei. Language models are few-shot learners. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin,
editors, Advances in Neural Information Processing Systems, volume 33, pages 1877–1901. Curran Associates, Inc., 2020.
https://proceedings.neurips.cc/paper_files/paper/2020/file/1457c0d6bfcb4967418bfb8ac142f64a-Paper.pdf.
Minwoo Byeon, Beomhee Park, Haecheon Kim, Sungjun Lee, Woonhyuk Baek, and Saehoon Kim. Coyo-700m: Image-text pair
dataset. https://github.com/kakaobrain/coyo-dataset, 2022.
Remi Cadene, Simon Alibert, Alexander Soare, Quentin Gallouedec, Adil Zouitine, Steven Palma, Pepijn Kooijmans, Michel
Aractingi, Mustafa Shukor, Dana Aubakirova, Martino Russi, Francesco Capuano, Caroline Pascale, Jade Choghari,
Jess Moss, and Thomas Wolf. Lerobot: State-of-the-art machine learning for real-world robotics in pytorch. https:
//github.com/huggingface/lerobot, 2024.
Xi Chen, Xiao Wang, Soravit Changpinyo, AJ Piergiovanni, Piotr Padlewski, Daniel Salz, Sebastian Goodman, Adam Grycner,
Basil Mustafa, Lucas Beyer, et al. Pali: A jointly-scaled multilingual language-image model. arXiv preprint arXiv:2209.06794,
2022.
Xi Chen, Xiao Wang, Lucas Beyer, Alexander Kolesnikov, Jialin Wu, Paul Voigtlaender, Basil Mustafa, Sebastian Goodman,
Ibrahim Alabdulmohsin, Piotr Padlewski, et al. Pali-3 vision language models: Smaller, faster, stronger. arXiv preprint
arXiv:2310.09199, 2023.
Yuhui Chen, Shuai Tian, Shugao Liu, Yingting Zhou, Haoran Li, and Dongbin Zhao. Conrft: A reinforced fine-tuning method
for vla models via consistency policy. arXiv preprint arXiv:2502.05450, 2025.
Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang
Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling.
arXiv preprint arXiv:2412.05271, 2024.
Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song.
Diffusion policy: Visuomotor policy learning via action diffusion. The International Journal of Robotics Research, page
02783649241273668, 2023.
Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion
policy: Visuomotor policy learning via action diffusion. The International Journal of Robotics Research, 2024.
Wenliang Dai, Junnan Li, Dongxu Li, Anthony Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, and Steven Hoi.
InstructBLIP: Towards general-purpose vision-language models with instruction tuning. In Thirty-seventh Conference on
Neural Information Processing Systems, 2023. https://openreview.net/forum?id=vvoWPYqZJA.
Nilaksh Das, Saket Dingliwal, Srikanth Ronanki, Rohit Paturi, Zhaocheng Huang, Prashant Mathur, Jie Yuan, Dhanush Bekal,
Xing Niu, Sai Muralidhar Jayanthi, et al. Speechverse: A large-scale generalizable audio language model. arXiv preprint
arXiv:2405.08295, 2024.
Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, and Neil
Zeghidour. Moshi: a speech-text foundation model for real-time dialogue. arXiv preprint arXiv:2410.00037, 2024.
16

Haiwen Diao, Yufeng Cui, Xiaotong Li, Yueze Wang, Huchuan Lu, and Xinlong Wang. Unveiling encoder-free vision-language
models. arXiv preprint arXiv:2406.11832, 2024.
Haiwen Diao, Xiaotong Li, Yufeng Cui, Yueze Wang, Haoge Deng, Ting Pan, Wenxuan Wang, Huchuan Lu, and Xinlong Wang.
Evev2: Improved baselines for encoder-free vision-language models. arXiv preprint arXiv:2502.06788, 2025.
Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur,
Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.
Frederik Ebert, Yanlai Yang, Karl Schmeckpeper, Bernadette Bucher, Georgios Georgakis, Kostas Daniilidis, Chelsea Finn,
and Sergey Levine. Bridge data: Boosting generalization of robotic skills with cross-domain datasets. arXiv preprint
arXiv:2109.13396, 2021.
Alaaeldin El-Nouby, Michal Klein, Shuangfei Zhai, Miguel Angel Bautista, Alexander Toshev, Vaishaal Shankar, Joshua M
Susskind, and Armand Joulin. Scalable pre-training of large autoregressive image models. arXiv preprint arXiv:2401.08541,
2024.
Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz,
Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first
international conference on machine learning, 2024.
Enrico Fini, Mustafa Shukor, Xiujun Li, Philipp Dufter, Michal Klein, David Haldimann, Sai Aitharaju, Victor Guilherme Turrisi
da Costa, Louis Béthune, Zhe Gan, Alexander T Toshev, Marcin Eichner, Moin Nabi, Yinfei Yang, Joshua M. Susskind, and
Alaaeldin El-Nouby. Multimodal autoregressive pre-training of large vision encoders, 2024.
Sylvain Gugger, Lysandre Debut, Thomas Wolf, Philipp Schmid, Zachary Mueller, Sourab Mangrulkar, Marc Sun, and Benjamin
Bossan. Accelerate: Training and inference at scale made simple, efficient and adaptable. https://github.com/huggingface/
accelerate, 2022.
Sami Haddadin, Sven Parusel, Lars Johannsmeier, Saskia Golz, et al. The franka emika robot: A reference platform for robotics
research and education. IEEE Robotics & Automation Magazine, 29(2):2–20, 2022. doi: 10.1109/MRA.2021.3138382.
Nicklas Hansen, Xiaolong Wang, and Hao Su. Temporal difference learning for model predictive control. In ICML, 2022.
Jiangyong Huang, Silong Yong, Xiaojian Ma, Xiongkun Linghu, Puhao Li, Yan Wang, Qing Li, Song-Chun Zhu, Baoxiong
Jia, and Siyuan Huang. An embodied generalist agent in 3d world. In Proceedings of the 41st International Conference on
Machine Learning, pages 20413–20451, 2024.
Shaohan Huang, Li Dong, Wenhui Wang, Yaru Hao, Saksham Singhal, Shuming Ma, Tengchao Lv, Lei Cui, Owais Khan
Mohammed, Barun Patra, et al. Language is not all you need: Aligning perception with language models. Advances in
Neural Information Processing Systems, 36:72096–72109, 2023.
Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian
Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7b. arXiv preprint arXiv:2310.06825, 2023.
Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany,
Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. Droid: A large-scale in-the-wild robot manipulation
dataset. arXiv preprint arXiv:2403.12945, 2024.
Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P Foster,
Pannag R Sanketi, Quan Vuong, et al. Openvla: An open-source vision-language-action model. In 8th Annual Conference on
Robot Learning, 2024.
Rob Knight, Pepijn Kooijmans, Thomas Wolf, Simon Alibert, Michel Aractingi, Dana Aubakirova, Adil Zouitine, Russi
Martino, Steven Palma, Caroline Pascal, and Remi Cadene. Standard Open SO-100 & SO-101 Arms. https://github.com/
TheRobotStudio/SO-ARM100.
Jing Yu Koh, Ruslan Salakhutdinov, and Daniel Fried. Grounding language models to images for multimodal inputs and
outputs, 2023.
Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, and Bryan Catanzaro. Audio flamingo: A novel audio
language model with few-shot learning and dialogue abilities. In International Conference on Machine Learning, pages
25125–25148. PMLR, 2024.
Vik Korrapati. Moondream. Online, 2024. https://moondream.ai/. Accessed: 2025-03-27.
Hugo Laurençon, Lucile Saulnier, Leo Tronchon, Stas Bekman, Amanpreet Singh, Anton Lozhkov, Thomas Wang, Siddharth
Karamcheti, Alexander M Rush, Douwe Kiela, Matthieu Cord, and Victor Sanh. OBELICS: An open web-scale filtered
dataset of interleaved image-text documents. In Thirty-seventh Conference on Neural Information Processing Systems
Datasets and Benchmarks Track, 2023. https://openreview.net/forum?id=SKN2hflBIZ.
17

Hugo Laurençon, Léo Tronchon, Matthieu Cord, and Victor Sanh. What matters when building vision-language models? arXiv
preprint arXiv:2405.02246, 2024.
Seungjae Lee, Yibin Wang, Haritheja Etukuru, H Jin Kim, Nur Muhammad Mahi Shafiullah, and Lerrel Pinto. Behavior
generation with latent actions. arXiv preprint arXiv:2403.03181, 2024.
Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: bootstrapping language-image pre-training with frozen image
encoders and large language models. In Proceedings of the 40th International Conference on Machine Learning, ICML’23.
JMLR.org, 2023.
Xinghang Li, Minghuan Liu, Hanbo Zhang, Cunjun Yu, Jie Xu, Hongtao Wu, Chilam Cheang, Ya Jing, Weinan Zhang, Huaping
Liu, et al. Vision-language foundation models as effective robot imitators. In ICLR, 2024.
Ji Lin, Hongxu Yin, Wei Ping, Yao Lu, Pavlo Molchanov, Andrew Tao, Huizi Mao, Jan Kautz, Mohammad Shoeybi, and Song
Han. Vila: On pre-training for visual language models. arXiv preprint arXiv:2312.07533, 2023a.
Xi Victoria Lin, Akshat Shrivastava, Liang Luo, Srinivasan Iyer, Mike Lewis, Gargi Ghosh, Luke Zettlemoyer, and Armen Agha-
janyan. Moma: Efficient early-fusion pre-training with mixture of modality-aware experts. arXiv preprint arXiv:2407.21770,
2024.
Ziyi Lin, Chris Liu, Renrui Zhang, Peng Gao, Longtian Qiu, Han Xiao, Han Qiu, Chen Lin, Wenqi Shao, Keqin Chen, et al.
Sphinx: The joint mixing of weights, tasks, and visual embeddings for multi-modal large language models. arXiv preprint
arXiv:2311.07575, 2023b.
Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling.
arXiv preprint arXiv:2210.02747, 2022.
Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. Libero: Benchmarking knowledge
transfer for lifelong robot learning. Advances in Neural Information Processing Systems, 36:44776–44791, 2023a.
Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. In NeurIPS 2023
Workshop on Instruction Tuning and Instruction Following, 2023b. https://openreview.net/forum?id=yx3Hkx5ved.
Jiajun Liu, Yibing Wang, Hanghang Ma, Xiaoping Wu, Xiaoqi Ma, Xiaoming Wei, Jianbin Jiao, Enhua Wu, and Jie Hu.
Kangaroo: A powerful video-language model supporting long-context video input. arXiv preprint arXiv:2408.15542, 2024.
Qiang Liu. Rectified flow: A marginal preserving approach to optimal transport. arXiv preprint arXiv:2209.14577, 2022.
Oscar Mañas, Pau Rodriguez Lopez, Saba Ahmadi, Aida Nematzadeh, Yash Goyal, and Aishwarya Agrawal. MAPL:
Parameter-efficient adaptation of unimodal pre-trained models for vision-language few-shot prompting. In Andreas Vlachos
and Isabelle Augenstein, editors, Proceedings of the 17th Conference of the European Chapter of the Association for
Computational Linguistics, pages 2523–2548, Dubrovnik, Croatia, May 2023. Association for Computational Linguistics. doi:
10.18653/v1/2023.eacl-main.185. https://aclanthology.org/2023.eacl-main.185.
Andrés Marafioti, Orr Zohar, Miquel Farré, Merve Noyan, Elie Bakouch, Pedro Cuenca, Cyril Zakka, Loubna Ben Allal, Anton
Lozhkov, Nouamane Tazi, et al. Smolvlm: Redefining small and efficient multimodal models. arXiv preprint arXiv:2504.05299,
2025.
Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley,
Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models:
Open x-embodiment collaboration 0. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages
6892–6903. IEEE, 2024.
A Paszke. Pytorch: An imperative style, high-performance deep learning library. arXiv preprint arXiv:1912.01703, 2019.
Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey
Levine. Fast: Efficient action tokenization for vision-language-action models. arXiv preprint arXiv:2501.09747, 2025.
Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell,
Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International
conference on machine learning, pages 8748–8763. PMLR, 2021.
Jathushan Rajasegaran, Ilija Radosavovic, Rahul Ravishankar, Yossi Gandelsman, Christoph Feichtenhofer, and Jitendra Malik.
An empirical study of autoregressive pre-training from videos. arXiv preprint arXiv:2501.05453, 2025.
C Schuhmann, A Köpf, R Vencu, T Coombes, and R Beaumont. Laion coco: 600m synthetic captions from laion2b-en. URL
https://laion.ai/blog/laion-coco, 2022.
Younggyo Seo, Danijar Hafner, Hao Liu, Fangchen Liu, Stephen James, Kimin Lee, and Pieter Abbeel. Masked world models
for visual control. In Conference on Robot Learning, pages 1332–1344. PMLR, 2023.
Mustafa Shukor and Matthieu Cord. Skipping computations in multimodal llms. arXiv preprint arXiv:2410.09454, 2024.
18

Mustafa Shukor, Corentin Dancette, and Matthieu Cord. ep-alm: Efficient perceptual augmentation of language models. In
Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 22056–22069, 2023a.
Mustafa Shukor, Corentin Dancette, Alexandre Rame, and Matthieu Cord. Unival: Unified model for image, video, audio and
language tasks. Transactions on Machine Learning Research Journal, 2023b.
Mustafa Shukor, Enrico Fini, Victor Guilherme Turrisi da Costa, Matthieu Cord, Joshua Susskind, and Alaaeldin El-Nouby.
Scaling laws for native multimodal models. arXiv preprint arXiv:2504.07951, 2025.
Kihyuk Sohn, Honglak Lee, and Xinchen Yan. Learning structured output representation using deep conditional generative
models. In C. Cortes, N. Lawrence, D. Lee, M. Sugiyama, and R. Garnett, editors, Advances in Neural Information Processing
Systems, volume 28. Curran Associates, Inc., 2015. https://proceedings.neurips.cc/paper_files/paper/2015/file/
8d55a249e6baa5c06772297520da2051-Paper.pdf.
Shengkun Tang, Yaqing Wang, Zhenglun Kong, Tianchi Zhang, Yao Li, Caiwen Ding, Yanzhi Wang, Yi Liang, and Dongkuan
Xu. You need multiple exiting: Dynamic early exiting for accelerating unified vision language model. In Proceedings of the
IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 10781–10791, 2023.
Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv preprint arXiv:2405.09818, 2024.
Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk,
Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805,
2023.
Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias
Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. arXiv preprint arXiv:2405.12213, 2024.
Peter Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Adithya Jairam Vedagiri IYER, Sai Charitha Akula, Shusheng Yang,
Jihan Yang, Manoj Middepogu, Ziteng Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms.
Advances in Neural Information Processing Systems, 37:87310–87356, 2024.
Maria Tsimpoukelli, Jacob L Menick, Serkan Cabi, SM Eslami, Oriol Vinyals, and Felix Hill. Multimodal few-shot learning
with frozen language models. Advances in Neural Information Processing Systems, 34:200–212, 2021.
Théophane Vallaeys, Mustafa Shukor, Matthieu Cord, and Jakob Verbeek. Improved baselines for data-efficient perceptual
augmentation of llms. arXiv preprint arXiv:2403.13499, 2024.
A Vaswani. Attention is all you need. Advances in Neural Information Processing Systems, 2017.
Peng Wang, An Yang, Rui Men, Junyang Lin, Shuai Bai, Zhikang Li, Jianxin Ma, Chang Zhou, Jingren Zhou, and Hongxia
Yang. Ofa: Unifying architectures, tasks, and modalities through a simple sequence-to-sequence learning framework. In
International conference on machine learning, pages 23318–23340. PMLR, 2022.
Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al.
Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. arXiv preprint arXiv:2409.12191,
2024.
Yi Wang, Xinhao Li, Ziang Yan, Yinan He, Jiashuo Yu, Xiangyu Zeng, Chenting Wang, Changlian Ma, Haian Huang, Jianfei
Gao, et al. Internvideo2. 5: Empowering video mllms with long and rich context modeling. arXiv preprint arXiv:2501.12386,
2025.
Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, Yaxin
Peng, et al. Tinyvla: Towards fast, data-efficient vision-language-action models for robotic manipulation. arXiv preprint
arXiv:2409.12514, 2024.
Junjie Wen, Yichen Zhu, Jinming Li, Zhibin Tang, Chaomin Shen, and Feifei Feng. Dexvla: Vision-language model with plug-in
diffusion expert for general robot control. arXiv preprint arXiv:2502.05855, 2025.
Annie Xie, Lisa Lee, Ted Xiao, and Chelsea Finn. Decomposing the generalization gap in imitation learning for visual robotic
manipulation. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 3153–3160. IEEE, 2024.
Yuan Yao, Tianyu Yu, Ao Zhang, Chongyi Wang, Junbo Cui, Hongji Zhu, Tianchi Cai, Haoyu Li, Weilin Zhao, Zhihui
He, Qianyu Chen, Huarong Zhou, Zhensheng Zou, Haoye Zhang, Shengding Hu, Zhi Zheng, Jie Zhou, Jie Cai, Xu Han,
Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. Minicpm-v: A gpt-4v level mllm on your phone, 2024.
https://arxiv.org/abs/2408.01800.
Tianhe Yu, Deirdre Quillen, Zhanpeng He, Ryan Julian, Karol Hausman, Chelsea Finn, and Sergey Levine. Meta-world: A
benchmark and evaluation for multi-task and meta reinforcement learning. In Conference on robot learning, pages 1094–1100.
PMLR, 2020.
19

Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In
Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11975–11986, 2023.
Boqiang Zhang, Kehan Li, Zesen Cheng, Zhiqiang Hu, Yuqian Yuan, Guanzheng Chen, Sicong Leng, Yuming Jiang, Hang
Zhang, Xin Li, et al. Videollama 3: Frontier multimodal foundation models for image and video understanding. arXiv
preprint arXiv:2501.13106, 2025.
Tony Z Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning fine-grained bimanual manipulation with low-cost
hardware. arXiv preprint arXiv:2304.13705, 2023.
Baichuan Zhou, Ying Hu, Xi Weng, Junlong Jia, Jie Luo, Xien Liu, Ji Wu, and Lei Huang. Tinyllava: A framework of
small-scale large multimodal models. arXiv preprint arXiv:2402.14289, 2024.
Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. MiniGPT-4: Enhancing vision-language understanding
with advanced large language models. In The Twelfth International Conference on Learning Representations, 2024. https:
//openreview.net/forum?id=1tZbq88f27.
Wanrong Zhu, Jack Hessel, Anas Awadalla, Samir Yitzhak Gadre, Jesse Dodge, Alex Fang, Youngjae Yu, Ludwig Schmidt,
William Yang Wang, and Yejin Choi. Multimodal c4: An open, billion-scale corpus of images interleaved with text.
In Thirty-seventh Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2023. https:
//openreview.net/forum?id=tOd8rSjcWz.
A Appendix
A.1 Community datasets
Task annotation For task annotation, we prompt the VLM with the following:
Here is a current task description: {current_task}. Generate a very short, clear, and complete one-sentence
describing the action performed by the robot arm (max 30 characters). Do not include unnecessary words.
Be concise.
Here is some examples: Pick up the cube and place it in the box, open the drawer and so on.
Start directly with an action verb like “Pick”, “Place”, “Open”, etc.
Similar to the provided examples, what is the main action done by the robot arm?
List of datasets.
satvikahuja/mixer_on_off_new_1, aergogo/so100_pick_place, andy309/so100_0314_fold_cloths
jchun/so100_pickplace_small_20250323_120056, astroyat/cube, Ofiroz91/so_100_cube2bowl
HappyPablo/dec3_data2, ZCM5115/so100_1210, francescocrivelli/orange_feeding
francescocrivelli/carrot_eating, 0x00raghu/toffee_red, 0x00raghu/toffee_red_2
0x00raghu/toffee_red_3__, 0x00raghu/toffee_blue, 0x00raghu/toffee_blue_2
0x00raghu/toffee_to_hand_1, 0x00raghu/toffee_to_hand_2, liyitenga/so100_bi_hello
liyitenga/so100_bi_giveme5, ZCM5115/so100_2Arm3cameras_movebox, pranavsaroha/so100_carrot_1
pranavsaroha/so100_carrot_3, pranavsaroha/so100_carrot_4, maximilienroberti/so100_lego_red_box
pranavsaroha/so100_squishy, rabhishek100/so100_train_dataset, pranavsaroha/so100_squishy100
swarajgosavi/kikobot_pusht_real_v2, pandaRQ/pickmed, swarajgosavi/act_kikobot_pusht_real
pranavsaroha/so100_squishy2colors, pranavsaroha/so100_squishy2colors_1, Chojins/chess_game_001_white
jmrog/so100_sweet_pick, Chojins/chess_game_002_white, pranavsaroha/so100_squishy2colors_2_new
Chojins/chess_game_003_white, aractingi/pick_place_lego_cube, Chojins/chess_game_004_white
Chojins/chess_game_005_white, Chojins/chess_game_006_white, Chojins/chess_game_007_white
koenvanwijk/blue2, jlitch/so100multicam3, koenvanwijk/blue52
jlitch/so100multicam6, aractingi/pick_place_lego_cube_1, jlitch/so100multicam7
vladfatu/so100_ds, Chojins/chess_game_000_white, HITHY/so100-kiwi
HITHY/so100_peach1, HITHY/so100_redstrawberry, satvikahuja/orange_mixer_1
satvikahuja/mixer_on_off, satvikahuja/orange_pick_place_new1, satvikahuja/mixer_on_off_new
danmac1/real_real332, FeiYjf/Makalu_push, liyitenga/so100_pick_taffy1
chmadran/so100_dataset04, FeiYjf/Maklu_dataset, FeiYjf/new_Dataset
liyitenga/so100_pick_taffy2, satvikahuja/mixer_on_off_new_4, CSCSXX/pick_place_cube_1.17
liyitenga/so100_pick_taffy3, liyitenga/so100_pick_taffy4, yuz1wan/so100_pick_pink
yuz1wan/so100_pick_wahaha, yuz1wan/so100_pp_pink, yuz1wan/so100_pour_cup
20

liyitenga/so100_pick_taffy5, liyitenga/so100_pick_taffy6, yuz1wan/so100_button
yuz1wan/so100_pickplace, liyitenga/so100_pick_taffy7, FeiYjf/push_gg
FeiYjf/push_0094, swarajgosavi/act_kikobot_block_real, liyitenga/so100_pick_taffy8
phospho-ai/OrangeBrick3Cameras, vaishanthr/toy_pick_place, SeanLMH/so100_picknplace_v2
pepijn223/yellow_lego_in_box1, DimiSch/so100_50ep_2, DimiSch/so100_50ep_3
SeanLMH/so100_picknplace, nbaron99/so100_pick_and_place2, chmadran/so100_dataset08
vaishanthr/toy_pickplace_50ep, Beegbrain/pick_place_green_block_lr, Ityl/so100_recording1
vaishanthr/toy_pickplace, ad330/so100_box_pickPlace, Beegbrain/so100_put_cube_cup
aractingi/push_green_cube_hf, aractingi/push_green_cube_hf_cropped_resized,
carpit680/giraffe_task, carpit680/giraffe_sock_demo_1, DimiSch/so100_terra_50_2,
carpit680/giraffe_sock_demo_2, aractingi/push_cube_to_face_reward
aractingi/push_cube_to_face_reward_cropped_resized, aractingi/push_cube_reward_data
aractingi/push_cube_reward_data_cropped_resized, aractingi/push_cube_offline_data_cropped_resized,
aractingi/push_cube_front_side_reward, aractingi/push_cube_front_side_reward_cropped_resized,
aractingi/push_cube_front_side_reward_long, aractingi/push_cube_front_side_reward_long_cropped_resized
aractingi/push_cube_reward, aractingi/push_cube_reward_cropped_resized,
aractingi/push_cube_square_reward_cropped_resized, aractingi/push_cube_square_reward_1,
aractingi/push_cube_square_reward_1_cropped_resized, aractingi/push_cube_square_light_reward
aractingi/push_cube_square_light_offline_demo
aractingi/push_cube_square_light_offline_demo_cropped_resized
denghj/dataset_red_tape01, aractingi/push_cube_square_offline_demo,
aractingi/push_cube_square_offline_demo_cropped_resized, Beegbrain/stack_two_cubes, FeiYjf/Test_NNNN
LegrandFrederic/Orange-brick-lower-resolution, aractingi/pick_place_lego_cube_cropped_resized
aractingi/push_cube_overfit, aractingi/push_cube_overfit_cropped_resized, HITHY/so100_peach
zaringleb/so100_cube_2, andreasBihlmaier/dual_arm_transfer_2025_02_16, zaringleb/so100_cube_4_binary
1g0rrr/reward_pickplace1, 1g0rrr/reward_pickplace1_cropped_resized, FeiYjf/Hold_Pieces
FeiYjf/Grab_Pieces, hegdearyandev/so100_eraser_cup_v1, jbraumann/so100_1902
liyitenga/so100_pick_taffy10, mikechambers/block_cup_5, zaringleb/so100_cube_5_linear
yuz1wan/so100_pickplace_0223_2, yuz1wan/so100_pickplace_0223_3, samsam0510/mj_data_temp
samsam0510/tape_insert_1, samsam0510/tape_insert_2, pengjunkun/so100_push_to_hole
Deason11/Random_Kitchen, 1g0rrr/reward_dataset_name2, 1g0rrr/reward_dataset_name2_cropped_resized
1g0rrr/offline_dataset_name2, 1g0rrr/offline_dataset_name2_cropped_resized
aractingi/push_cube_simp_cropped_resized, danielkr452/so100_work6
Loki0929/so100_100, yuz1wan/so100_fold_0227_1
yuz1wan/so100_fold_0227_2, speedyyoshi/so100_grasp_pink_block, lirislab/stack_two_red_cubes
lirislab/red_cube_into_mug, lirislab/green_lego_block_into_mug, lirislab/green_lego_block_into_mug_easy
kevin510/lerobot-cat-toy-placement, NONHUMAN-RESEARCH/SOARM100_TASK_VENDA_BOX, wangjl1512/pour_water
airthebear/so100_GL, zijian2022/noticehuman1, zijian2022/noticehuman2
kantine/so100_kapla_tower6, zijian2022/noticehuman5, zijian2022/llm40
Ashton3/lerobot-aloha, zijian2022/noticehuman50, AaronNewman/screwdriver_task_batch1
AaronNewman/screwdriver_task_batch2, AaronNewman/screwdriver_task_batch3, zijian2022/noticehuman60
zijian2022/noticehuman70, Bartm3/tape_to_bin, liuhuanjim013/so100_th_1
Pi-robot/barbecue_flip, Pi-robot/barbecue_put, wangjl1512/doll
sshh11/so100_orange_50ep_1, sshh11/so100_orange_50ep_2, DorayakiLin/so100_pick_cube_in_box
Bartm3/tape_to_bin2, luke250305/play_dice_250311.1, andy309/so100_0311_1152
sihyun77/suho_so100, sihyun77/si_so100, shreyasgite/so100_base_left
sihyun77/suho_red, liuhuanjim013/so100_block, andy309/so100_0313_no_wrist_camera
zijian2022/l9, zijian2022/n1_2, DorayakiLin/so100_stack_cube
andy309/so100_0313_no_wrist_camera_with_two_arms_cloths, joaoocruz00/so100_makeitD1, zijian2022/l10_1
zijian2022/l10_5, sihyun77/suho_red2, sihyun77/suho_angel
sihyun77/sihyun_king, acrampette/third_arm_01, Winster/so100_cube
1g0rrr/sam_openpi03, thedevansh/mar16_1336, hkphoooey/throw_stuffie
doujiangwang/task1_10epi_100000step, sihyun77/sihyun_3_17_1, acrampette/third_arm_02
imsyed00/so100_yellowbowl_pickplace_1, kumarhans/so100_tape_task, sihyun77/sihyun_main
doujiangwang/task2_10epi_100000step, kantine/industrial_robothon_buttons_expert
kantine/industrial_robothon_buttons_anomaly, kantine/industrial_robothon_hatchAndProbe_expert
kantine/industrial_robothon_hatchAndProbe_anomaly, Odog16/so100_tea_towel_folding_v1
21

zijian2022/so100_318, zijian2022/so100_318_1,
Congying1112/so100_place_blue_bottle_with_two_cameras
Congying1112/so100_place_blue_bottle_with_two_cameras2,
Congying1112/so100_place_blue_bottle_with_single_camera, pietroom/first_task_short
kantine/industrial_screws_sorting_expert, kantine/industrial_screws_sorting_anomaly, pietroom/second_task
zijian2022/c0, doujiangwang/task4_10epi_100000step, Congying1112/so100_switch_with_onhand_camera
HYAIYN/so100_get_orange_10epi, doujiangwang/task5_10epi_100000step, 1g0rrr/sam_openpi_cube_low10
1g0rrr/sam_openpi_cube_top10, 1g0rrr/sam_openpi_wire10, 1g0rrr/sam_openpi_solder1
1g0rrr/sam_openpi_solder2, wcode/so100_put_pen_50, jchun/so100_pickplace_small_20250322_193929
bnarin/so100_tic_tac_toe_we_do_it_live, dc2ac/so100-t5, chmadran/so100_home_dataset
baladhurgesh97/so100_final_picking_3, bnarin/so100_tic_tac_toe_move_0_0
bnarin/so100_tic_tac_toe_move_1_0, bnarin/so100_tic_tac_toe_move_2_1
bnarin/so100_tic_tac_toe_move_4_0, zaringleb/so100_cube_6_2d
andlyu/so100_indoor_0, andlyu/so100_indoor_2, Winster/so100_sim
badwolf256/so100_twin_cam_duck, Congying1112/so100_simplepick_with_2_cameras_from_top,
andlyu/so100_indoor_4, Zak-Y/so100_grap_dataset
kantine/domotic_pouringCoffee_expert, kantine/domotic_pouringCoffee_anomaly
lucasngoo/so100_strawberry_grape, kantine/domotic_makingCoffee_expert
kantine/domotic_makingCoffee_anomaly, ZGGZZG/so100_drop1
kantine/industrial_soldering_expert, kantine/industrial_soldering_anomaly
Yotofu/so100_sweeper_shoes, kantine/domotic_dishTidyUp_expert
kantine/domotic_dishTidyUp_anomaly, kantine/domotic_groceriesSorting_expert
kantine/domotic_groceriesSorting_anomaly, badwolf256/so100_twin_cam_duck_v2
kantine/domotic_vegetagblesAndFruitsSorting_expert
kantine/domotic_vegetagblesAndFruitsSorting_anomaly, kantine/domotic_setTheTable_expert
kantine/domotic_setTheTable_anomaly, therarelab/so100_pick_place, abhisb/so100_51_ep
andlyu/so100_indoor_val_0, lizi178119985/so100_jia, badwolf256/so100_twin_cam_duck_v3
andrewcole712/so100_tape_bin_place, Gano007/so100_lolo, Zak-Y/so100_three_cameras_dataset
Gano007/so100_doliprane, XXRRSSRR/so100_v3_num_episodes_50, zijian2022/assemblyarm2
ganker5/so100_action_20250403, andlyu/so100_indoor_val2, Gano007/so100_gano
paszea/so100_whale_grab, paszea/so100_whale, Clementppr/lerobot_pick_and_place_dataset_world_model
andlyu/so100_indoor_10, RasmusP/so100_dataset50ep_a, RasmusP/so100_dataset50ep
Gano007/so100_second, zaringleb/so100_cude_linear_and_2d_comb, dsfsg/grasp_pens
zijian2022/digitalfix, zijian2022/digitalfix2, zijian2022/digitalfix3
T1g3rGE/so100_pickplace_small_20250407_171912, sihyun77/mond_13
abokinala/sputnik_100_11_pick_place_container, dsfsg/bring_bottle
abokinala/sputnik_100_12_pick_place_container, Mwuqiu/so100_0408
AK51/4090_01, 356c/so100_rope_reposition_1, paszea/so100_lego_mix
abokinala/sputnik_100_14_pick_place_container, abokinala/sputnik_100_23_pick_place_surface,
jiajun001/eraser00_2, jlesein/TestBoulon2
duthvik/sputnik_100_31_pour_liquid, duthvik/sputnik_100_24_pick_place_surface
duthvik/sputnik_100_25_pick_place_surface, duthvik/sputnik_100_17_pick_place_container
duthvik/sputnik_100_26_pick_place_surface, VoicAndrei/so100_banana_to_plate_rebel_full
isadev/bougies1, danaaubakirova/so100_task_1
danaaubakirova/so100_task_2, danaaubakirova/so100_task_3, danaaubakirova/so100_task_4
sixpigs1/so100_pick_cube_in_box_error, sixpigs1/so100_push_cube_error, sixpigs1/so100_pull_cube_error
isadev/bougies2, therarelab/med_dis_rare_6, duthvik/sputnik_100_27_pick_place_surface
zijian2022/closer3, duthvik/sputnik_100_41_custom_tasks, duthvik/sputnik_100_42_custom_tasks
duthvik/sputnik_100_43_custom_tasks, duthvik/sputnik_100_44_custom_tasks,
duthvik/sputnik_100_51_kitchen_tasks, duthvik/sputnik_100_52_kitchen_tasks
duthvik/sputnik_100_53_kitchen_tasks, duthvik/sputnik_100_45_custom_tasks
duthvik/sputnik_100_32_pour_liquid, duthvik/sputnik_100_29_pick_place_surface
duthvik/sputnik_100_18_pick_place_container
sixpigs1/so100_pull_cube_by_tool_error, sixpigs1/so100_insert_cylinder_error
abokinala/sputnik_100_54_kitchen_tasks, abokinala/sputnik_100_55_kitchen_tasks, m1b/so100_bluelego
abokinala/sputnik_100_46_custom_tasks
m1b/so100_bluelego_updt, kantine/flip_A0, kantine/flip_A1
22

kantine/flip_A2, kantine/flip_A3, lirislab/guess_who_no_cond
kantine/flip_A4, kantine/flip_A5, lirislab/guess_who_lighting
nguyen-v/so100_press_red_button, nguyen-v/so100_bimanual_grab_lemon_put_in_box2, pierfabre/cow
nguyen-v/press_red_button_new, nguyen-v/so100_rotate_red_button, Cidoyi/so100_all_notes
roboticshack/team10-red-block, Cidoyi/so100_all_notes_1, roboticshack/team_5-QuiEstCe_everyBox
roboticshack/team11_pianobot, roboticshack/team2-guess_who_so100
roboticshack/team2-guess_who_so100_light, roboticshack/team2-guess_who_so100_edge_case
roboticshack/team2-guess_who_less_ligth, Cidoyi/so100_all_notes_3
dsfsg/grasp_pen_and_bottle, abokinala/sputnik_100_60_kitchen_tasks
abokinala/sputnik_100_58_kitchen_tasks, danaaubakirova/so100_v2_task_1
danaaubakirova/so100_v2_task_2, danaaubakirova/so100_v2_task_3
danaaubakirova/so100_v2_task_4, zijian2022/force1, zijian2022/force2
zijian2022/force3, jiajun001/eraser00_3, zijian2022/bi2
zijian2022/bi1, zijian2022/hand1, Setchii/so100_grab_ball
MossProphet/so100_square-1-2-3.2, pierfabre/rabbit
bensprenger/right_arm_p_brick_in_box_with_y_noise_v0
pierfabre/horse, pierfabre/pig2, pierfabre/pig3
pierfabre/cow2, pierfabre/sheep, Chojins/chess_game_009_white
sihyun77/suho_3_17_1, sihyun77/sihyun_3_17_2, sihyun77/suho_3_17_3
sihyun77/sihyun_3_17_5, Odog16/so100_cube_drop_pick_v1, sihyun77/sihyun_main_2
sihyun77/suho_main_2, Bartm3/dice2, sihyun77/sihyun_main_3
Loki0929/so100_duck, pietroom/holdthis, pietroom/actualeasytask
Beegbrain/pick_lemon_and_drop_in_bowl, Beegbrain/sweep_tissue_cube, zijian2022/321
gxy1111/so100_pick_place, Odog16/so100_cube_stacking_v1, sihyun77/mond_1
andlyu/so100_indoor_1, andlyu/so100_indoor_3, frk2/so100large
lirislab/sweep_tissue_cube, lirislab/lemon_into_bowl, lirislab/red_cube_into_green_lego_block
lirislab/red_cube_into_blue_cube, 00ri/so100_battery, frk2/so100largediffcam
FsqZ/so100_1, ZGGZZG/so100_drop0, Chojins/chess_game_000_white_red
smanni/train_so100_fluffy_box, ganker5/so100_push_20250328, ganker5/so100_dataline_0328
ganker5/so100_color_0328, CrazyYhang/A1234-B-C_mvA2B, RasmusP/so100_Orange2Green
sixpigs1/so100_pick_cube_in_box, ganker5/so100_push_20250331, ganker5/so100_dataline_20250331
lirislab/put_caps_into_teabox, lirislab/close_top_drawer_teabox, lirislab/open_top_drawer_teabox
lirislab/unfold_bottom_right, lirislab/push_cup_target, lirislab/put_banana_bowl
Chojins/chess_game_001_blue_stereo, Chojins/chess_game_001_red_stereo, ganker5/so100_toy_20250402
Gano007/so100_medic, 00ri/so100_battery_bin_center, paszea/so100_whale_2
lirislab/fold_bottom_right, lirislab/put_coffee_cap_teabox, therarelab/so100_pick_place_2
paszea/so100_whale_3, paszea/so100_whale_4, paszea/so100_lego
LemonadeDai/so100_coca, zijian2022/backgrounda, zijian2022/backgroundb
356c/so100_nut_sort_1, Mwuqiu/so100_0408_muti, aimihat/so100_tape
lirislab/so100_demo, 356c/so100_duck_reposition_1, zijian2022/sort1
weiye11/so100_410_zwy, VoicAndrei/so100_banana_to_plate_only, sixpigs1/so100_stack_cube_error
isadev/bougies3, zijian2022/close3, bensprenger/left_arm_yellow_brick_in_box_v0
lirislab/guess_who_so100, bensprenger/left_arm_yellow_brick_in_box_with_purple_noise_v0,
roboticshack/team16-can-stacking, zijian2022/insert2
roboticshack/team-7-right-arm-grasp-tape, Jiangeng/so100_413
roboticshack/team9-pick_cube_place_static_plate
AndrejOrsula/lerobot_double_ball_stacking_random
roboticshack/left-arm-grasp-lego-brick
roboticshack/team-7-left-arm-grasp-motor, roboticshack/team9-pick_chicken_place_plate
roboticshack/team13-two-balls-stacking, tkc79/so100_lego_box_1
roboticshack/team13-three-balls-stacking, pierfabre/chicken
roboticshack/team16-water-pouring, ad330/cubePlace, Jiafei1224/so100_pa222per
paszea/so100_lego_2cam, bensprenger/chess_game_001_blue_stereo, Mohamedal/put_banana
tkc79/so100_lego_box_2, samanthalhy/so100_herding_1, jlesein/TestBoulon7
pranavsaroha/so100_onelego2, pranavsaroha/so100_onelego3, pranavsaroha/so100_carrot_2
vladfatu/so100_above, koenvanwijk/orange50-1, CSCSXX/pick_place_cube_1.18
dragon-95/so100_sorting, dragon-95/so100_sorting_1, nbaron99/so100_pick_and_place4
23

Beegbrain/pick_place_green_block, dragon-95/so100_sorting_3, HITHY/so100_peach3
shreyasgite/so100_legocube_50, triton7777/so100_dataset_mix, NONHUMAN-RESEARCH/SOARM100_TASK_VENDA
mikechambers/block_cup_14, samsam0510/tooth_extraction_3, samsam0510/tooth_extraction_4
samsam0510/cube_reorientation_2, samsam0510/cube_reorientation_4, samsam0510/glove_reorientation_1
vladfatu/so100_office, pranavsaroha/so100_legos4, Ityl/so100_recording2
FeiYjf/new_GtoR, dragon-95/so100_sorting_2, HITHY/so100_peach4
jpata/so100_pick_place_tangerine, HITHY/so100_strawberry, shreyasgite/so100_base_env
koenvanwijk/orange50-variation-2, pranavsaroha/so100_carrot_5, pandaRQ/pick_med_1
aractingi/push_cube_offline_data, DorayakiLin/so100_pick_charger_on_tissue, zijian2022/noticehuman3
liuhuanjim013/so100_th
24

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-dd1c9959 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · ForceVLA_Enhancing VLA Models with a Force-aware MoE for Contact-rich Manipulation

arXiv:2505.22159v1  [cs.RO]  28 May 2025
ForceVLA: Enhancing VLA Models with a
Force-aware MoE for Contact-rich Manipulation
Jiawen Yu1∗, Hairuo Liu2∗, Qiaojun Yu2∗, Jieji Ren2, Ce Hao3, Haitong Ding4,
Guangyu Huang5, Guofan Huang1, Yan Song1, Panpan Cai2†, Cewu Lu2†, Wenqiang Zhang1†
1 Fudan University, 2Shanghai Jiao Tong University,
3 National University of Singapore, 4 Shanghai University, 5 Xi’an Jiaotong University
∗ Equal contribution † Corresponding authors: wqzhang@fudan.edu.cn
Abstract
Vision-Language-Action (VLA) models have advanced general-purpose robotic
manipulation by leveraging pretrained visual and linguistic representations. How-
ever, they struggle with contact-rich tasks that require fine-grained control involving
force, especially under visual occlusion or dynamic uncertainty. To address these
limitations, we propose ForceVLA, a novel end-to-end manipulation framework
that treats external force sensing as a first-class modality within VLA systems.
ForceVLA introduces FVLMoE, a force-aware Mixture-of-Experts fusion module
that dynamically integrates pretrained visual-language embeddings with real-time
6-axis force feedback during action decoding. This enables context-aware routing
across modality-specific experts, enhancing the robot’s ability to adapt to subtle
contact dynamics. We also introduce ForceVLA-Data, a new dataset comprising
synchronized vision, proprioception, and force-torque signals across five contact-
rich manipulation tasks. ForceVLA improves average task success by 23.2% over
strong π0-based baselines, achieving up to 80% success in tasks such as plug
insertion. Our approach highlights the importance of multimodal integration for
dexterous manipulation and sets a new benchmark for physically intelligent robotic
control. Code and data will be released at website.
1 Introduction
Robotic learning has advanced rapidly with the rise of embodied AI, driven by large-scale manip-
ulation datasets and the emergence of foundation models [1, 2, 3]. These models exhibit strong
adaptability, enabling rapid generalization to novel tasks with minimal supervision [4, 5, 6]. In
parallel, Vision-Language Models (VLMs) have achieved remarkable generalization through large-
scale multimodal alignment [7, 8], learning transferable representations that support a wide range of
downstream tasks.
Building on this progress, OpenVLA [9] introduced Vision-Language-Action (VLA) models to bridge
perception and control for real-world robotic manipulation. By leveraging VLM-based encoders,
these models demonstrate strong performance in semantic grounding, language following, and zero-
shot generalization. π0 [10] further enhances this framework using stronger VLM backbones [11] and
flow-based action generation, showing that pretrained multimodal VLA models can acquire robust
physical-world priors and can be fine-tuned efficiently with only a few demonstrations.
However, contact-rich manipulation demands more than semantic grounding and spatial planning—it
is fundamentally driven by interaction forces [12, 13]. Existing VLA models rely heavily on visual
and linguistic cues, often overlooking force sensing, a modality critical for precise physical interaction.
In contrast, humans naturally integrate tactile and proprioceptive feedback to adapt their manipulation
strategies [14]. As a result, VLA models frequently struggle with tasks such as insertion, tool use,
Preprint. Under review.

Figure 1: Comparison between ForceVLA and baselines without force input. Without force feedback,
the policy fails to correct pose errors and completes insertion incorrectly. In contrast, ForceVLA
leverages external force signals to adjust insertion strategies dynamically, leading to successful
execution despite initial misalignment.
or assembly—especially under occlusion or poor visual conditions—leading to brittle behavior or
task failure. Moreover, force requirements evolve across different task phases: delicate grasping,
controlled insertion, and compliant surface contact—each requiring distinct forms of force modulation.
Current methods lack mechanisms to perceive and adapt to these dynamic variations, limiting their
ability to reason over time about physical interactions.
To address these limitations, we introduce ForceVLA, a novel framework that augments VLA
models with a force-aware Mixture-of-Experts (MoE) module, enabling effective reasoning and
context-sensitive, force-informed action generation in contact-rich manipulation tasks, as illustrated
in Figure 1. ForceVLA is grounded in the key insight that 6D external force sensed at the robot’s
end-effector, should be treated as a first-class modality and formally integrated into the action
expert module to enable phase-aware action generation based on force feedback during physical
interaction. To realize this integration, ForceVLA incorporates a force-aware MoE module, named
FVLMoE, designed to perform modality- and phase-aware fusion of visual-linguistic representations
with real-time force feedback from embodied interaction during action planning. Through a gating
mechanism, FVLMoE computes dynamic routing weights over expert subnetworks, each specialized
for different modalities across task execution phases. By adaptively activating these experts based on
high-level task instructions and low-level interaction feedback, ForceVLA captures subtle yet critical,
phase-dependent variations during physical interaction and generates precise, phase-aligned, and
force-aware action chunking. Our main contributions are:
• We present a novel framework that integrates force, vision, language, and action for improved
precision and stability on contact-rich manipulation tasks. Key to our approach is a force-aware
Mixture-of-Experts-based fusion module, which enables dynamic processing and deep integration
of force, visual, and language features during action generation, significantly enhancing physical
interaction capabilities in VLA systems.
• We build a complete data collection pipeline—including teleoperation tools, data converters,
and a new dataset—specifically for contact-rich manipulation, and commit to open-sourcing all
resources for community use.
• Through experiments on five challenging tasks, ForceVLA achieves up to 80% task success and
improves average performance by 23.2% over baselines, demonstrating strong generalization to
novel objects, occlusions, and physical perturbations.
2

2 Related Works
Robotic VLA domain. Recent research in Vision-Language-Action (VLA) models has focused
on leveraging large-scale multimodal pretraining to generalize robotic policies across tasks and
embodiments [4, 6, 9, 15, 16, 17, 18, 19, 20]. These models typically map visual and language inputs
to low-level control signals via end-to-end learning. Flow-based architectures such as π0 [10, 21]
integrate pretrained vision-language encoders with fast action decoders to achieve high-frequency
outputs. Other works incorporate reasoning mechanisms [22, 23, 24, 25], action space compression,
or 3D point cloud inputs [26] to improve instruction grounding and task execution. Diffusion-based
models [5, 27, 28, 29, 30] introduce stochastic generation for diverse, long-horizon behaviors, though
they often incur high training and inference costs. Despite these advances, most VLA approaches
remain limited to vision and language inputs, making them less effective in contact-rich or occluded
manipulation scenarios where tactile feedback is critical.
Contact-rich manipulation domain. Traditional vision-only methods struggle with dynamic in-
teractions requiring fine-grained feedback. To address this, recent works integrate force sens-
ing [31, 32, 33, 34], enabling improved motion stability and accuracy. Xie et al. [35, 13] provide
foundational studies on the role of force feedback in robotic control. Tactile sensing has also emerged
as a powerful modality: TLA [36] and Tac-Man [37] demonstrate enhanced performance in fine
manipulation and articulation tasks. Multimodal fusion methods [38, 39] show promise in complex
environments, though current approaches are often limited to static modality fusion and lack dynamic
routing or unified modeling frameworks. Furthermore, few evaluate cross-task generalization in
real-world contact-rich settings.
MoE architecture-related work. Mixture-of-Experts (MoE) architectures improve model scalability
and efficiency by activating sparse expert subnetworks [40, 41, 42, 43, 44]. Follow-up work [45]
improves MoE training stability and task transferability. In the multimodal domain, LIMOE [46]
integrates sparse expert layers for joint vision-language learning. Recent applications in robotics [47,
29] adopt MoE layers within VLA models to enhance policy generalization and adaptability. However,
these methods largely omit explicit modeling of the force/tactile modalities, and lack mechanisms for
dynamically routing across multimodal signals in contact-intensive tasks.
3 Preliminary
Figure 2: Robot manipulation tasks setting.
Problem Formulation. Figure 2 shows the set-
ting of robot manipulation tasks. The robot’s
observation at timestep t consists of base and
hand visual inputs V b t and V h t , the proprio-
ceptive state st ∈ R7, and external force-
torque readings ft ∈ R6, which are col-
lectively denoted as Ot = {V b t , V h t , st, ft}.
Given a language instruction L, the objective
is to learn an end-to-end policy π(At|Ot, L)
that outputs low-level, executable action chunk
At = {at, at+1, ..., at+H−1}[10] maximizing
the likelihood of completing the contact-rich
task, where st is a vector of TCP pose con-
catenated with gripper width. TCP position is
represented by Cartesian coordinates (x, y, z)
and orientation is represented by Euler angles
(α, β, γ). ft is the estimated external wrench
applied on TCP and expressed in world frame,
which consists of R3 force and R3 moment:
ft = {ftx, fty , ftz , mtx, mty , mtz }.
MoE Architecture. We select Mixture-of-
Experts (MoE)[44, 42] as our fusion layer. The core idea is to distribute different modalities to
a larger set of smaller, specialized “expert” subnetworks, only a fraction of which are activated for
any given input token. An MoE layer typically comprises a set of N expert networks, denoted as
{Ei}N i=1 and a gating network (also referred to as a router), denoted as G. This network takes an
input token x and dynamically determines which of the N experts should process it. In prevalent
sparse MoE implementations, for an input token x, the gating network G(x) produces scores or logits
3

“Pick up the USB and
plug it into the socket.”
Pre-trained VLM
V-L Fused Feature
ViTViT
Project
Layer
LayerNorm
Router
Expert
1
Expert
4
Expert
2
Expert
3
➕
F-V-L Fused Feature
noise
s!
Action Expert
Perceive
New
Force
f!
f!"#
Update
Linear
Self
Attention
LayerNorm
Execute
FVL
feature
FVLMoE
Visual Tokens Language Tokens Force Tokens
Figure 3: Overview of our ForceVLA model. Visual and language inputs are processed by a pre-
trained VLM to form contextual embeddings. External force signals are projected and fused with
VLM outputs via the FVLMoE module. The resulting multimodal features guide a flow-based action
head to generate contact-aware robot actions.
that are used to select a small subset of k experts (typically k = 1 or k = 2, where k ≪ N ) from
the total pool of N experts. The input token x is then routed only to these k active experts. The
outputs of these active experts, Ei(x), are subsequently aggregated, commonly through a weighted
sum where the weights gi(x) are also derived from the gating network. The final output y(x) of the
MoE layer can be expressed as: y(x) = ∑ i∈TopK(G(x)) gi(x)Ei(x), where TopK(G(x)) denotes the
set of indices of the top-k experts selected by the gating network for input x.
4 ForceVLA
4.1 Overview of ForceVLA
ForceVLA is an end-to-end multimodal robotic policy designed for contact-rich manipulation. Its
pipeline is illustrated in Figure 3. Building upon the π0 framework [10], it integrates vision, language,
proprioception, and 6-axis force feedback to generate actions through a conditional flow matching
model [48, 49]. Visual inputs from multiple RGB cameras and task instructions are encoded by a
SigLIP-based [50] vision-language model (based on PaliGemma [11]) into contextual embeddings.
These embeddings, combined with proprioceptive and force cues, condition an iterative denoising
process that predicts the action trajectory.
FVLMoE is the core module enabling effective force integration. Force readings are linearly projected
into dedicated tokens and fused with vision-language embeddings via a Mixture-of-Experts (MoE)
module. Inspired by MoE’s strength in multi-task and modality-specific learning [51, 46], FVLMoE
adaptively routes and processes multimodal inputs. Its output serves as a rich guidance signal for the
flow model, allowing ForceVLA to handle subtle contact dynamics and visually ambiguous scenarios
with greater precision and robustness.
4.2 FVLMoE Architecture
The FVLMoE module is specifically designed for the fusion of multimodal sensory information.
Its design enables the model to integrate rich contextual understanding from vision and language
with the immediate, fine-grained dynamics captured by force-torque sensors. This fusion is critical
for enabling robust and adaptive behavior in contact-rich manipulation tasks. The architecture and
operation of the FVLMoE can be detailed in the following stages:
Input Mapping for Multiple Modalities. How to determine the optimal stage and method for
a novel force modality incorporation poses a significant design challenge. Following extensive
experimentation, we established an approach where the force modality is introduced after the primary
VLM has processed visual and linguistic inputs. Specifically, force features are fed as distinct inputs
into the FVLMoE module, positioning it to function akin to a higher-level cortical association area
responsible for integrating the VLM’s pre-trained visual-linguistic representations with the newly
introduced force tokens. This strategy contrasts with introducing force prior to, or concurrently
4

with, the VLM’s initial fusion of visual and language modalities. The empirical justification for this
architectural decision is elaborated in the Ablation Studies section (Section 5.4).
The FVLMoE module, in line with this design choice, ingests a sequence of token embeddings
Ein formed by the concatenation of visual-linguistic features and a dedicated force token. The
VL features, denoted as EV L ∈ RNV L ×Dmodel , are outputs from the primary Vision-Language
Model, encapsulating contextual understanding derived from processed image streams and textual
instructions. Concurrently, the raw 6-axis force-torque sensor data, fraw ∈ R6, is transformed by a
linear projection φF into a force token embedding EF = φF (fraw) ∈ RDmodel . The final input to
the FVLMoE is thus the concatenated sequence Ein = [EV L; EF ] ∈ R(NV L +1)×Dmodel , where the
force token is appended to the visual-linguistic context for subsequent joint processing within the
MoE architecture.
Multimodal Routing and Fusion Computation. Once the combined multimodal sequence Ein ∈
R(NV L +1)×Dmodel is formed, it undergoes hierarchical processing within the FVLMoE module. Ein
is passed through an encoder layer for shared refinement to facilitate holistic interaction among
all constituent force, visual, and language tokens. This layer is composed of a multi-head self-
attention mechanism with Nheads attention heads and a subsequent FFN, yielding Eenc ∈ RDmodel .
Subsequently, Eenc is channeled into a sparse Mixture-of-Experts layer. This layer employs E = 4
distinct expert networks, each realized as an independent MLP. A dynamic gating network determines
the routing, selecting the most appropriate single expert (top k = 1) for each token in Eenc based on
learned dispatch weights. The output from the MoE computation is then integrated back with the
input to the MoE layer via a residual connection, yielding Ef used. The resulting sequence of fused
multimodal features is passed through a final linear projection layer to match the dimensionality of
the action expert.
Injecting Fused Features into the Action Flow Head. The sequence of fused multimodal features
produced by the FVLMoE module serves as a guidance signal for the action generation process,
which is formulated as a flow-based denoising model. This guidance is materialized by first extracting
a specific sub-sequence, GFVLMoE ∈ RHaction×Da , comprising the final Haction tokens from EFVLMoE;
these tokens encapsulate the most pertinent fused guidance for each step in the Haction-length action
plan. GFVLMoE is then combined via element-wise addition with Ssuffix ∈ RHaction×Da obtained from
the primary VLM’s processing of the current proprioceptive robot state st ∈ RDs and the noisy
action trajectory aτ t ∈ RHaction×Da at denoising step τ , where Ds and Da are the dimensionalities of
the state and action spaces, respectively. This additive injection mechanism ensures that the rich,
contact-aware contextual understanding developed by the FVLMoE directly modulates and refines
the generated action sequence at each step of the predicted trajectory.
4.3 Datasets
To train ForceVLA, we curated a new dataset specifically focused on contact-rich manipulation tasks,
emphasizing the synchronized capture of visual, proprioceptive, and force-torque data. Existing
datasets often lack the comprehensive force interactions or the diversity of contact-driven scenarios
necessary to develop robust force-aware policies.
Our data collection was performed using a Flexiv Rizon 7-DOF robotic arm equipped with a Dahuan
adaptive gripper. Visual data was captured from two RGB-D cameras: one static third-person view
(RealSense D435 at 1280x720, 30 FPS) and one wrist-mounted camera (RealSense D415 at 640x480,
30 FPS) providing egocentric perspectives. Data was collected via human teleoperation using a
Quest3 VR interface with custom mappings to robot end-effector control. Five expert operators
performed a total of 5 distinct contact-rich tasks: bottle pumping, plug insertion, USB drive insertion,
whiteboard wiping, and cucumber peeling, as described in Section 5.1. For each task, operators were
instructed to complete the objective while ensuring diverse and successful interaction patterns. We
varied object positions and orientations across demonstrations to enhance data diversity.
The resulting dataset, which we term ForceVLA-Data, comprises a total of 244 trajectories, amounting
to 140 thousand synchronized timesteps. All sensor streams were synchronized based on timestamps.
Images were resized to 480x640 pixels and normalized. Actions were represented as target TCP pose
and gripper width. The ForceVLA-Data dataset, along with our data collection code and processing
scripts, will be made publicly available at website to facilitate further research in learning force-aware
manipulation policies.
5

Figure 4: Overview of task setups used in evaluation. (a) Insert USB, (b) pump bottle, (c) insert plug,
(d) peel cucumber, and (e) wipe board. These tasks span diverse contact dynamics and manipulation
skills, from precise insertions to tool-mediated surface interactions.
5 Experiments
This section presents a comprehensive suite of real-world contact-rich manipulation experiments and
analytical studies to empirically validate the ForceVLA model. The evaluation is structured around
four core research questions: (1) the overall effectiveness of ForceVLA compared to baselines that
incorporate force without our specialized fusion mechanism; (2) the model’s ability to generalize
across unseen object instances, environmental variations, and task conditions; (3) the efficacy of the
proposed FVLMoE architecture in achieving optimal multimodal fusion for contact-rich manipulation;
and (4) the ability of the Mixture-of-Experts module to appropriately process heterogeneous input
modalities and learn meaningful routing behaviors across expert networks.
5.1 Experimental Setups
To evaluate the effectiveness of ForceVLA, we conducted experiments on five diverse contact-rich
manipulation tasks: Bottle Pumping, Plug Insertion, USB Drive Insertion, Whiteboard Wiping, and
Cucumber Peeling, as in Figure 4. These tasks were chosen to assess fine-grained control, adaptability
to varied initial conditions, and the utility of multimodal feedback, particularly force sensing. Each
task introduces unique physical challenges: Bottle Pumping requires precise vertical pressing; Plug
and USB Drive Insertions involve accurate alignment and force-controlled insertion; Whiteboard
Wiping demands smooth trajectory control and surface contact; and Cucumber Peeling tests the
ability to apply and maintain controlled force during continuous surface interaction.
We trained ForceVLA using approximately 50 expert demonstrations per task. Evaluation was
conducted over 20 trials each for the insertion and pumping tasks, 10 trials for the more time-
consuming whiteboard task, and 15 trials for the cucumber peeling task, each involving 15 peeling
strokes. Success was defined by task-specific criteria such as complete insertion, effective wiping
motion, or substantial cumulative peel coverage. These tasks were designed to rigorously probe
ForceVLA’s capacity to model and control complex, uncertain dynamics through the integration of
vision, language, and force modalities.
Evaluation Metrics and Baselines. Model performance is primarily evaluated using the task success
rate across all five challenging contact-rich manipulation tasks. For specific task like cucumber
peeling, average peel length and minimum peeling times are also reported to provide a more nuanced
assessment. To contextualize the performance of our proposed ForceVLA model, we compare it
against several carefully selected baselines derived from the state-of-the-art π0[10] architecture,
which serves as our foundational model. The specific variants include π0-base[10] w/o F (standard
π0 without force input), π0-base[10] w/ F (π0 with force signals directly concatenated to state inputs),
and corresponding π0-fast[25] configurations ( w/o F and w/ F), representing potentially faster
alternatives. The selection of π0-base[10] allows comparison with a strong existing VLA method,
while the ‘inputForce‘ variants are crucial for demonstrating the efficacy of our FVLMoE fusion
strategy over simpler force integration approaches.
5.2 Main Results
Overall Performance. As demonstrated in Figure 5, ForceVLA achieves an average success rate of
60.5% across all five tasks, significantly outperforming all baseline configurations. Compared to the
standard π0-base model without force feedback (π0-base w/ F), which achieved an average of 37.3%,
6

Insert USB Insert Plug Pump Bottle Wipe Board-1 Wipe Board-2 Peel Cucumber Average
0
10
20
30
40
50
60
70
80
90
100Success Rate (%)
0.0
25.0 25.0
91.0
45.0
0.0
31.0
0.0
30.0
25.0
20.0
10.0
0.0
14.2
5.0
45.0
33.0
45.0
9.0
87.0
37.3
5.0
60.0
83.0
0.0 0.0
93.0
40.2
25.0
80.0
67.0
64.0
27.0
100.0
60.5
π0-fast w/o F
π0-base w/o F
ForceVLA(Ours)
π0-fast w/ F
π0-base w/ F
Figure 5: Main task success rates across different methods. ForceVLA significantly outperforms all
baselines on five contact-rich tasks. Incorporating external force feedback improves performance for
π0-base model, while our method achieves the highest average success rate, demonstrating robust
performance under complex interaction dynamics. “Wipe Board-1” indicates the success rate of
successfully performing the wiping motion, while “Wipe Board-2” refers to the success rate of
completely erasing the markings.
ForceVLA shows an improvement of 23.2%. This highlights the substantial benefit of incorporating
and effectively processing multimodal information, including force. Table 1 further highlights
ForceVLA’s superior performance on the intricate cucumber peeling task. Our model excelled on
both key metrics: it achieved the longest average peel length per stroke (14.12 cm ↑), indicating
better ability to execute high-fidelity surface manipulation through stable tool orientation, adaptive
contouring, and sustained surface contact compared to both π0-base w/ F (13.17 cm) and π0-base
w/o F (10.27 cm). Concurrently, ForceVLA demonstrated superior overall efficiency by requiring
the minimum number of strokes (7 ↓) to achieve a substantially peeled cucumber, significantly
fewer than the 10 and 14 strokes needed by π0-base w/ F and π0-base w/o F, respectively. These
combined results underscore ForceVLA’s proficiency in maintaining consistent, effective tool-surface
interaction and executing efficient, goal-directed motions in tasks demanding continuous and precise
force modulation.
Table 1: Performance of cucumber peeling.
Model Avg. Peel Length (cm) ↑ Min. Strokes to Clean ↓
π0-base[10] w/o F 10.27 14
π0-base[10] w/ F 13.17 10
ForceVLA (Ours) 14.12 7
Effectiveness of Force Fusion via FVLMoE. In-
troducing raw force signals into π0-base boosts
performance from 37.3% to 40.2%, confirming
the utility of force feedback. However, ForceVLA
surpasses both with 60.5%, indicating that effec-
tive fusion—enabled by our FVLMoE module—is
essential for fully leveraging tactile information.
This demonstrates that beyond the presence of
force data, how it is integrated is critical to performance gains.
Selection of π0-base and π0-fast model. For our foundational baseline, we evaluated π0-base and
π0-fast variants. The π0-base architecture demonstrated superior overall performance: π0-base w/
F (40.2%) and π0-base w/o F (37.3%) significantly outperformed π0-fast w/ F (14.2%) and π0-fast
w/o F (31.0%). While π0-fast variants exhibited a comparative advantage solely on the whiteboard
wiping task—potentially due to a simpler action generation mechanism being more attuned to such
motions, the π0-fast architecture’s performance notably degraded (from 31.0% to 14.2%) when raw
force input was directly added. We attribute this sensitivity to its highly optimized and compact
token space, which is likely disrupted by naively projected force tokens lacking corresponding
large-scale pre-training. Conversely, π0-base modestly benefited from direct force input, with its
larger representational capacity presumably allowing for partial utilization of these new sensory
signals. Given its superior aggregate performance and more robust handling of naive force integration,
π0-base was selected as the primary baseline for developing and evaluating ForceVLA.
5.3 Model Generalization
To evaluate ForceVLA’s generalization capabilities, we designed five experimental settings with
increasing task variability and physical uncertainty, as illustrated in Figure 6. These settings include:
(1) Object Gen. 1, which varies the bottle type in the bottle pumping task; (2) Object Gen. 2, which
changes the plug type in the plug insertion task; (3) Height Gen., which adjusts the initial bottle
7

Figure 6: Variants of generalization settings used in our experiments. (a–b) Different object geome-
tries; (c) variation in socket height; (d) partial visual occlusion; (e) unstable socket conditions. These
scenarios evaluate robustness under diverse physical and perceptual perturbations.
Table 2: Success rates (%) of different models under various experimental conditions. Maximum
values in each column are highlighted in bold; second-best values are underlined.
Model Object Gen. 1 Object Gen. 2 Height Gen. Visual Occlusion Unstable Socket Average
π0-base[10] w/o F 48.00% 10.00% 66.67% 60.00% 10.00% 38.93%
π0-base[10] w/ F 32.00% 10.00% 77.78% 30.00% 10.00% 31.96%
π0-fast[25] w/o F 80.00% 35.00% 88.89% 50.00% 10.00% 52.78%
π0-fast[25] w/ F 32.00% 5.00% 44.44% 50.00% 30.00% 32.29%
ForceVLA (Ours) 80.00% 40.00% 88.89% 90.00% 20.00% 63.78%
height and measures success under torque limits; (4) Visual Occlusion, where parts of the plug and
socket are obscured; and (5) Unstable Socket, introducing physical instability via clutter beneath
the socket. These variations test both perceptual robustness and physical adaptability, with results
summarized in Table 2.
Across all settings, ForceVLA exhibited superior generalization, particularly in scenarios requiring
fine physical interaction. In Object Gen. 1, it achieved an 80.00% success rate, outperforming
baselines that lacked force input or processed it naively. In the Height Gen. setting, ForceVLA
effectively scaled its interaction forces to variable depths, avoiding torque limit violations seen in
other models. Furthermore, ForceVLA maintained high success under visual degradation (90.00% in
Visual Occlusion), reflecting its reliance on multimodal feedback beyond visual cues. These results
underscore the critical role of the proposed FVLMoE architecture in intelligently integrating force
information-not just for sensing contact, but for modulating action in response to dynamic physical
conditions—enabling more versatile and robust robotic manipulation.
5.4 Ablation Studies
Table 3: Ablation Results
Model Success Rate
baseline[10] 45%
linear before VLM 55%
MoE before VLM 0
concate after VLM 60%
ForceVLA (Ours) 80%
To validate the architectural design of ForceVLA, partic-
ularly the integration of force feedback, we conducted
comprehensive ablation studies shown in Table 3. We
compared early, late, and our proposed fusion strategy.
Early fusion methods, such as “linear before VLM” and
“MoE before VLM,” which inject force data prior to the
visual-language model (VLM), significantly degraded per-
formance. Notably, the MoE-based early fusion failed
entirely (0% success rate), highlighting that altering the
input representations of a pretrained VLM disrupts its learned feature distributions and undermines
its capacity to process visual-linguistic signals effectively.
8

Figure 7: Trajectory visualizations across tasks and conditions. (a) USB insertion, (b) bottle pumping,
and (c) plug insertion under stable and unstable socket conditions. Each sequence illustrates how
ForceVLA adapts its actions in response to contact dynamics, retrying or adjusting pose when failures
occur, ultimately achieving successful task completion.
Late fusion strategies fared better. The “concatenate after VLM” method, equivalent to a basic baseline
where force features are appended at the decoding stage, improved success to 60%—demonstrating
the utility of force sensing. However, our proposed ForceVLA architecture achieved a markedly
higher 80% success rate. By introducing force features after the VLM’s core encoding and using the
FVLMoE module for adaptive fusion, ForceVLA enables specialized routing and deeper multimodal
interaction. These results confirm two core design insights: force should be introduced post-VLM
to preserve pretrained representations, and sophisticated fusion (via FVLMoE) is essential to fully
leverage force in guiding contact-rich robotic behavior.
5.5 Visualization and Case Studies
Figure 7 illustrates ForceVLA’s ability to adapt motion in response to contact feedback during complex
manipulation tasks. In the USB insertion task, when initial attempts failed due to misalignment,
ForceVLA re-oriented or re-grasped the drive to achieve successful insertion—behaviors absent
in baseline models, which repeated failed motions or applied excessive force. Similarly, in the
“Unstable Socket” scenario (Figure 7c), ForceVLA maintained compliant control as the socket
shifted, dynamically adjusting the plug’s pose to complete insertion, while baselines lost tracking
and failed. These examples highlight a key insight: simply adding force input does not ensure
closed-loop adaptation. ForceVLA’s FVLMoE module enables deep fusion of force, vision, and
language, supporting precise, context-aware control and robust generalization under dynamic physical
conditions.
6 Conclusion
In conclusion, we propose ForceVLA, a framework that bridges the gap between high-level modality
(vision/language) and low-level physical sensing (force) for contact-rich manipulation. At its core,
ForceVLA introduces FVLMoE, a Mixture-of-Experts module that dynamically fuses visual, linguis-
tic, and force modalities to enable fine-grained, context-aware control. Our experiments across five
challenging tasks show that ForceVLA significantly outperforms strong π0-based baselines, achieving
an average success rate improvement of 23.2% and up to 80% success on individual tasks. Ablation
studies further validate the benefits of late-stage force fusion and expert routing. We also contribute
ForceVLA-Data, a new dataset for multimodal contact-rich manipulation. Through the co-design of
our architectural approach and dataset, we demonstrate meaningful progress toward VLA systems
that exhibit greater adaptive behavior and physical intelligence in manipulation scenarios.
Limitation. Firstly, ForceVLA currently utilizes estimated external wrench values. While this
approach has proven effective, these estimations may not always capture the full precision afforded
by direct high-fidelity measurements, particularly in scenarios demanding extreme haptic sensitivity.
Potential enhancements include exploring the integration of superior sensors or advanced calibration
9

techniques to further refine fine-grained control capabilities. Secondly, ForceVLA’s experimental
validation was predominantly conducted on robotic platforms with integrated, and typically high-cost,
force-torque sensing, which can naturally limit broader accessibility. To promote wider practical
deployment and help democratize force-aware manipulation research, we are actively assessing
ForceVLA’s adaptability and performance on more common, lower-cost platforms equipped with
external or retrofitted force sensors.
References
[1] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti,
Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. Droid: A
large-scale in-the-wild robot manipulation dataset. arXiv preprint arXiv:2403.12945, 2024.
[2] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee,
Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning
datasets and rt-x models: Open x-embodiment collaboration 0. In 2024 IEEE International Conference on
Robotics and Automation (ICRA), pages 6892–6903. IEEE, 2024.
[3] Homer Rich Walke, Kevin Black, Tony Z Zhao, Quan Vuong, Chongyi Zheng, Philippe Hansen-Estruch,
Andre Wang He, Vivek Myers, Moo Jin Kim, Max Du, et al. Bridgedata v2: A dataset for robot learning at
scale. In Conference on Robot Learning, pages 1723–1736. PMLR, 2023.
[4] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana
Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. Rt-1: Robotics transformer for
real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.
[5] Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari,
Joey Hejna, Tobias Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. arXiv
preprint arXiv:2405.12213, 2024.
[6] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski,
Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. Rt-2: Vision-language-action models
transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023.
[7] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish
Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from
natural language supervision. In International conference on machine learning, pages 8748–8763. PmLR,
2021.
[8] Wenwen Zhuang, Xin Huang, Xiantao Zhang, and Jin Zeng. Math-puma: Progressive upward multimodal
alignment to enhance mathematical reasoning. In Proceedings of the AAAI Conference on Artificial
Intelligence, volume 39, pages 26183–26191, 2025.
[9] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael
Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action
model. arXiv preprint arXiv:2406.09246, 2024.
[10] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai,
Lachy Groom, Karol Hausman, Brian Ichter, et al. π0: A vision-language-action flow model for general
robot control. arXiv preprint arXiv:2410.24164, 2024.
[11] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz,
Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, et al. Paligemma:
A versatile 3b vlm for transfer. arXiv preprint arXiv:2407.07726, 2024.
[12] Xiang Zhang, Changhao Wang, Lingfeng Sun, Zheng Wu, Xinghao Zhu, and Masayoshi Tomizuka.
Efficient sim-to-real transfer of contact-rich manipulation skills with online admittance residual learning.
In Conference on Robot Learning, pages 1621–1639. PMLR, 2023.
[13] Michael Noseworthy, Bingjie Tang, Bowen Wen, Ankur Handa, Chad Kessens, Nicholas Roy, Dieter
Fox, Fabio Ramos, Yashraj Narang, and Iretiayo Akinola. Forge: Force-guided exploration for robust
contact-rich manipulation under uncertainty. IEEE Robotics and Automation Letters, 2025.
[14] Sung Soo Kim, Manuel Gomez-Ramirez, Pramodsingh H Thakur, and Steven S Hsiao. Multimodal
interactions between proprioceptive and cutaneous signals in primary somatosensory cortex. Neuron,
86(2):555–566, 2015.
10

[15] Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning vision-language-action models: Optimizing
speed and success. arXiv preprint arXiv:2502.19645, 2025.
[16] Wei Zhao, Pengxiang Ding, Min Zhang, Zhefei Gong, Shuanghao Bai, Han Zhao, and Donglin Wang.
Vlas: Vision-language-action model with speech instructions for customized robot manipulation. arXiv
preprint arXiv:2502.13508, 2025.
[17] Jiaming Liu, Mengzhen Liu, Zhenyu Wang, Lily Lee, Kaichen Zhou, Pengju An, Senqiao Yang, Renrui
Zhang, Yandong Guo, and Shanghang Zhang. Robomamba: Multimodal state space model for efficient
robot reasoning and manipulation. arXiv preprint arXiv:2406.04339, 2024.
[18] Yunfan Jiang, Agrim Gupta, Zichen Zhang, Guanzhi Wang, Yongqiang Dou, Yanjun Chen, Li Fei-Fei,
Anima Anandkumar, Yuke Zhu, and Linxi Fan. Vima: General robot manipulation with multimodal
prompts. arXiv preprint arXiv:2210.03094, 2(3):6, 2022.
[19] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang,
Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist
humanoid robots. arXiv preprint arXiv:2503.14734, 2025.
[20] Cunxin Fan, Xiaosong Jia, Yihang Sun, Yixiao Wang, Jianglan Wei, Ziyang Gong, Xiangyu Zhao,
Masayoshi Tomizuka, Xue Yang, Junchi Yan, et al. Interleave-vla: Enhancing robot manipulation with
interleaved image-text instructions. arXiv preprint arXiv:2505.02152, 2025.
[21] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan
Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. π0.5: a vision-language-action model with
open-world generalization. arXiv preprint arXiv:2504.16054, 2025.
[22] Qingqing Zhao, Yao Lu, Moo Jin Kim, Zipeng Fu, Zhuoyang Zhang, Yecheng Wu, Zhaoshuo Li, Qianli
Ma, Song Han, Chelsea Finn, et al. Cot-vla: Visual chain-of-thought reasoning for vision-language-action
models. arXiv preprint arXiv:2503.22020, 2025.
[23] Junjie Wen, Yichen Zhu, Jinming Li, Zhibin Tang, Chaomin Shen, and Feifei Feng. Dexvla: Vision-
language model with plug-in diffusion expert for general robot control. arXiv preprint arXiv:2502.05855,
2025.
[24] Qingwen Bu, Hongyang Li, Li Chen, Jisong Cai, Jia Zeng, Heming Cui, Maoqing Yao, and Yu Qiao.
Towards synergistic, generalized, and efficient dual-system for robotic manipulation. arXiv preprint
arXiv:2410.08001, 2024.
[25] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea
Finn, and Sergey Levine. Fast: Efficient action tokenization for vision-language-action models. arXiv
preprint arXiv:2501.09747, 2025.
[26] Chengmeng Li, Junjie Wen, Yan Peng, Yaxin Peng, Feifei Feng, and Yichen Zhu. Pointvla: Injecting the
3d world into vision-language-action models. arXiv preprint arXiv:2503.07511, 2025.
[27] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and
Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. The International Journal
of Robotics Research, page 02783649241273668, 2023.
[28] Yanjiang Guo, Yucheng Hu, Jianke Zhang, Yen-Jen Wang, Xiaoyu Chen, Chaochao Lu, and Jianyu Chen.
Prediction with action: Visual policy learning via joint denoising process. In The Thirty-eighth Annual
Conference on Neural Information Processing Systems, 2024.
[29] Zhongyi Zhou, Yichen Zhu, Minjie Zhu, Junjie Wen, Ning Liu, Zhiyuan Xu, Weibin Meng, Ran Cheng,
Yaxin Peng, Chaomin Shen, et al. Chatvla: Unified multimodal understanding and robot control with
vision-language-action model. arXiv preprint arXiv:2502.14420, 2025.
[30] Jiaming Liu, Hao Chen, Pengju An, Zhuoyang Liu, Renrui Zhang, Chenyang Gu, Xiaoqi Li, Ziyu Guo,
Sixiang Chen, Mengzhen Liu, et al. Hybridvla: Collaborative diffusion and autoregression in a unified
vision-language-action model. arXiv preprint arXiv:2503.10631, 2025.
[31] Yansong Wu, Zongxie Chen, Fan Wu, Lingyun Chen, Liding Zhang, Zhenshan Bing, Abdalla Swikir, Sami
Haddadin, and Alois Knoll. Tacdiffusion: Force-domain diffusion policy for precise tactile manipulation.
arXiv preprint arXiv:2409.11047, 2024.
[32] Yifan Hou, Zeyi Liu, Cheng Chi, Eric Cousineau, Naveen Kuppuswamy, Siyuan Feng, Benjamin Burchfiel,
and Shuran Song. Adaptive compliance policy: Learning approximate compliance for diffusion guided
control. arXiv preprint arXiv:2410.09309, 2024.
11

[33] Wenhai Liu, Junbo Wang, Yiming Wang, Weiming Wang, and Cewu Lu. Forcemimic: Force-centric
imitation learning with force-motion capture system for contact-rich manipulation. arXiv preprint
arXiv:2410.07554, 2024.
[34] Zihao He, Hongjie Fang, Jingjing Chen, Hao-Shu Fang, and Cewu Lu Foar. Force-aware reactive policy
for contact-rich robotic manipulation. arXiv preprint arXiv:2411.15753, 2024.
[35] William Xie and Nikolaus Correll. Towards forceful robotic foundation models: a literature survey. arXiv
preprint arXiv:2504.11827, 2025.
[36] Peng Hao, Chaofan Zhang, Dingzhe Li, Xiaoge Cao, Xiaoshuai Hao, Shaowei Cui, and Shuo Wang. Tla:
Tactile-language-action model for contact-rich manipulation. arXiv preprint arXiv:2503.08548, 2025.
[37] Zihang Zhao, Yuyang Li, Wanlin Li, Zhenghao Qi, Lecheng Ruan, Yixin Zhu, and Kaspar Althoefer.
Tac-man: Tactile-informed prior-free manipulation of articulated objects. IEEE Transactions on Robotics,
2024.
[38] Yiyang Ling, Karan Owalekar, Oluwatobiloba Adesanya, Erdem Bıyık, and Daniel Seita. Impact: Intel-
ligent motion planning with acceptable contact trajectories via vision-language models. arXiv preprint
arXiv:2503.10110, 2025.
[39] Huaijiang Zhu, Tong Zhao, Xinpei Ni, Jiuguang Wang, Kuan Fang, Ludovic Righetti, and Tao Pang.
Should we learn contact-rich manipulation policies from sampling-based planners? IEEE Robotics and
Automation Letters, 2025.
[40] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff
Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv preprint
arXiv:1701.06538, 2017.
[41] William Fedus, Barret Zoph, and Noam Shazeer. Switch transformers: Scaling to trillion parameter models
with simple and efficient sparsity. Journal of Machine Learning Research, 23(120):1–39, 2022.
[42] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim
Krikun, Noam Shazeer, and Zhifeng Chen. Gshard: Scaling giant models with conditional computation
and automatic sharding. arXiv preprint arXiv:2006.16668, 2020.
[43] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun,
Yanqi Zhou, Adams Wei Yu, Orhan Firat, et al. Glam: Efficient scaling of language models with mixture-
of-experts. In International conference on machine learning, pages 5547–5569. PMLR, 2022.
[44] Carlos Riquelme, Joan Puigcerver, Basil Mustafa, Maxim Neumann, Rodolphe Jenatton, André Su-
sano Pinto, Daniel Keysers, and Neil Houlsby. Scaling vision with sparse mixture of experts. Advances in
Neural Information Processing Systems, 34:8583–8595, 2021.
[45] Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, and William
Fedus. St-moe: Designing stable and transferable sparse expert models. arXiv preprint arXiv:2202.08906,
2022.
[46] Basil Mustafa, Carlos Riquelme, Joan Puigcerver, Rodolphe Jenatton, and Neil Houlsby. Multimodal
contrastive learning with limoe: the language-image mixture of experts. Advances in Neural Information
Processing Systems, 35:9564–9576, 2022.
[47] Han Zhao, Wenxuan Song, Donglin Wang, Xinyang Tong, Pengxiang Ding, Xuelian Cheng, and Zongyuan
Ge. More: Unlocking scalability in reinforcement learning for quadruped vision-language-action models.
arXiv preprint arXiv:2503.08007, 2025.
[48] Qiang Liu. Rectified flow: A marginal preserving approach to optimal transport. arXiv preprint
arXiv:2209.14577, 2022.
[49] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for
generative modeling. arXiv preprint arXiv:2210.02747, 2022.
[50] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language
image pre-training. In Proceedings of the IEEE/CVF international conference on computer vision, pages
11975–11986, 2023.
[51] Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H Chi. Modeling task relationships
in multi-task learning with multi-gate mixture-of-experts. In Proceedings of the 24th ACM SIGKDD
international conference on knowledge discovery & data mining, pages 1930–1939, 2018.
12

A Data Collection System
Figure 8: Our data collection system setup.
Our data collection system is depicted in Figure 8(a). The setup features a robotic arm equipped
with both a wrist-mounted camera and a static third-person view camera to capture diverse visual
perspectives. An operator, wearing a Quest 3 headset and using hand-held controllers, teleoperates
the robot arm. A nearby computer runs the necessary software for data acquisition, which includes
programs for interfacing with the robot, synchronizing sensor streams, and managing communication
with the VR teleoperation hardware. Figure 8(b) illustrates the operator teleoperating the robotic arm
to collect demonstration data for the wipe board task.
B Training Details
The models were mainly trained on compute nodes equipped with 8× NVIDIA RTX 4090 GPUs
(24 GB VRAM each), 64 physical CPU cores, and 251 GB system RAM, using Adam optimization
(β1 = 0.9, β2 = 0.95) with a peak learning rate of 2.5 × 10−5 decaying to 2.5 × 10−6 over 30,000
steps. Multi-task training utilized data parallelism across 2 GPUs (global batch size 16, effective 2048
via gradient accumulation) as additional GPUs provided diminishing returns due to communication
overhead, completing 30,000 steps in ∼12 hours, while single-task training used 1 GPU for 10,000
steps (∼9 hours), both employing bfloat16 precision with gradient clipping (∥∇∥ = 1.0).
The dimensionalities and key parameters of ForceVLA’s core processing modules: Input Projections,
the FVLMoE block, and the Action Output Head are detailed in Table 4.
Table 4: Focused view of ForceVLA’s key architectural components: Input Projections, FVLMoE,
and Action Output. Dimensions are indicative (e.g., DVLM, Dact_e for VLM and Action Expert).
Layer Key Parameters / Dimensions
Input Projections
Force Projection Linear; Input: 6 (F/T), Output: DVLM = 2048
State Projection Linear; Input: Dstate = 32, Output: Dact_e = 1024
Action Projection Linear; Input: Daction = 32, Output: Dact_e = 1024
Action-Time MLP 2-layer MLP; Input: 2 × Dact_e, Hidden/Output: Dact_e; Swish activation
FVLMoE Module
Input Concatenation: NVL × DVLM (V-L features) & 1 × DVLM (Force token)
Pre-MoE Encoder Transformer Encoder Block; Dmodel = 2048, NH = 8, Dh = 256; MLP
(expansion factor 1)
MoE Layer Sparse MoE; E = 4 experts (MLPs: Dmodel → Dmodel), Top-k = 1; Router:
Dmodel → E
Output Projection Linear; Input: Dmodel = 2048, Output: Dact_e = 1024
Action Output Head
Action Output Projection Linear; Input: Dact_e = 1024, Output: Daction = 32
13

C Router Analysis
0 20 40 60 80
Task Progress
0.0
0.2
0.4
0.6
0.8
1.0
Average Top-1 Routing Probability
Expert 0 Expert 1 Expert 2 Expert 3
0 20 40 60 80
Task Progress
0.0
0.2
0.4
0.6
0.8
1.0
Average Top-1 Routing Probability
Expert 0 Expert 1 Expert 2 Expert 3
0 20 40 60 80
Task Progress
0.0
0.2
0.4
0.6
0.8
1.0
Average Top-1 Routing Probability
Expert 0 Expert 1 Expert 2 Expert 3
0 20 40 60 80
Task Progress
0.0
0.2
0.4
0.6
0.8
1.0
Average Top-1 Routing Probability
Expert 0 Expert 1 Expert 2 Expert 3
0 20 40 60 80
Task Progress
0.0
0.2
0.4
0.6
0.8
1.0
Average Top-1 Routing Probability
Expert 0 Expert 1 Expert 2 Expert 3
(e) Insert USB (d) Peel Cucumber
(b) Insert Plug (a) Pump Bottle (c) Wipe Board
Figure 9: Open-loop evaluation of expert load across different task completion percentages for various
tasks: (a) Pump Bottle, (b) Insert Plug, (c) Wipe Board, (d) Peel Cucumber, and (e) Insert USB.
Each subplot represents the average expert load (vertical axis) as a function of the task completion
percentage (horizontal axis) over the episodes in the test dataset.
To analyze routing dynamics, we first measured the probability distribution over expert selections
for each token as it was processed by the router in the MoE module. For variable-length episodes,
we applied percentile-based normalization: each task (∼10 episodes) was processed by segmenting
every episode’s token sequence into 100 temporally equidistant intervals, computing the mean top-1
probability per segment, and then averaging these means across episodes. This ensured cross-episode
comparability while preserving temporal routing dynamics.
As shown in Figure 9, different tasks exhibit distinct expert utilization patterns. Some tasks (e.g.,
insert plug, peel cucumber) show clear temporal specialization, where certain experts dominate
specific phases of the task. Others (e.g., wipe board) demonstrate a more consistent preference for a
single expert throughout execution. These trends suggest that the router learns to allocate computation
dynamically across experts based on task-specific semantics and temporal structure.
What’s more, we found that Expert 0 dominates nearly half of the tokens across multiple tasks. This
persistent activation suggests that Expert 0 may function as a general-purpose expert, responsible
for the fusion of multiple modalities or routine control primitives that are shared across tasks. Its
broad involvement contrasts with the more selective, phase-specific activation of Expert 1 or Expert
3, reinforcing the hypothesis of functional specialization among experts. Such asymmetry in routing
frequency reflects not only temporal semantic variance within tasks but also architectural bias toward
certain experts, potentially shaped during training.
D Multi-task Evaluation
Table 5: Multi-task joint training success rates (%). ForceVLA (Ours) demonstrates superior average
performance and excels or matches the best performance in all individual tasks. Best performance(s)
in each column are in bold.
Model Pump Bottle Insert Plug Insert USB Wipe Board Average SR
π0-fast w/o F 0.0% 0.0% 0.0% 0.0% 0.0%
π0-fast w/ F 0.0% 0.0% 0.0% 0.0% 0.0%
π0-base w/o F 20.0% 0.0% 0.0% 0.0% 5.0%
π0-base w/ F 50.0% 100.0% 10.0% 10.0% 42.5%
ForceVLA (Ours) 80.0% 100.0% 10.0% 80.0% 67.5%
14

The results of joint multi-task learning are detailed in Table 5. Notably, both π0-fast variants (0%
average success rate) failed to acquire skills in this setting, indicating their limited capacity for diverse,
concurrent learning. The π0-base w/o F model also performed poorly (5% average success rate),
managing only 20% success on a single task. Adding direct force input (π0-base w/ F) improved the
average performance to 42.5%, primarily due to its success in the insert plug task. Our ForceVLA
model demonstrated superior multi-task capabilities, achieving the highest average success rate
of 67.5%. It obtained 80% success in both pump bottle and wipe board tasks, and matched top
performance in insert plug (100%) and insert usb (10%). This robust performance across multiple
distinct tasks indicates ForceVLA’s capacity for concurrent skill learning, proficient instruction
following for varied goals, and highlights the role of its FVLMoE architecture in utilizing multimodal
cues, particularly force, within a shared policy.
E Real-world Experiments Visualization
In this section, we present key frames from real-world experiment videos. Each visualization contrasts
failure cases of baseline models with successful task completions by our ForceVLA model under
similar conditions.
Figure 10: Key frames from Pump Bottle task videos.
15

Figure 11: Key frames from Insert USB task videos.
Figure 12: Key frames from Wipe Board task videos.
16

Figure 13: Key frames from Insert Plug task videos.
Figure 14: Key frames from Insert Plug Generalization task 1 videos.
17

Figure 15: Key frames from Insert Plug Generalization task 2 videos.
Figure 16: Key frames from Insert Plug Generalization task 3 videos.
18

Figure 17: Key frames from Insert Plug Occlusion task 1 videos.
Figure 18: Key frames from Insert Plug Occlusion task 2 videos.
19

Figure 19: Key frames from Insert Plug Unstable task videos.
20

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-d04a3408 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第2章

第二章:具身仿真
主  讲:Jerry
公众号:具身智能之心

学习具身仿真时的常见困惑
具身智能之心
www.zdjszx.com
1. 仿真引擎的选择:MuJoCo、Isaac Sim、PyBullet有什么区别
2. 仿真环境的安装与配置
3. 官方文档太抽象,看不懂,同时网上教程零散
4. 基于某个开源项目,想在仿真环境中添加些新的功能,但不知道改哪个文件
5. 为什么在仿真数据训练的模型迁移到真实机器人上时就不能工作了
某互联网大厂终面-询问项目中仿真环境如何挑选?

主要内容
1 具身仿真三要素
2 MUJOCO仿真环境介绍
3 ISAAC 仿真环境介绍
4 PYBULLET仿真环境介绍
5 SIM2REAL方法介绍
代码实战

具身仿真三要素01

仿真三要素
具身智能之心
www.zdjszx.com
仿真模型 = 角色(机器人和物体)                             仿真环境 = 舞台(场景和任务空间)
仿真控制 = 导演(决定如何演出,如何交互)
仿真环境
仿真控制
仿真模型
机器人所处的场景和任务空间,提供一个与现实
任务对应的虚拟舞台,用于测试和数据采集
在仿真过程中施加控制行为逻辑(算法),决定
机器人在环境中如何行动
被仿真的对象本身,包括机器人模型、物体模型、
相机模型、物理引擎

1.1 仿真模型:URDF(统一机器人描述格式)
具身智能之心
www.zdjszx.com
URDF文件是一种基于XML的文件格式,用来描述机器人结构、外观、运动学、动力学等
属性。最常用于ROS生态,仿真/可视化工具(如 Mujoco、PyBullet、Isaac)
URDF就是机器人的“图纸”,告诉仿真器机器人长什么样和怎么动
由一系列尖括号包围的标签和其中的属性组合而成
https://github.com/Daniella1/urdf_files_dataset
<左轮关节>
<左轮连杆>

1.2 仿真环境
具身智能之心
www.zdjszx.com
1. 传感器
RGB-D相机、力/触觉传感器、Lidar
2. 碰撞检测
重置仿真环境到初始状态(常用于 episode 开始)
3. 约束条件
固定约束、铰链、滑轨等,常用于绑定物体或关节限制
4. 渲染与可视化
可视化调试(坐标轴、轨迹线、调试滑块)
5. 环境参数
物体属性(摩擦系数、质量、贴图、光照)

1.3 仿真控制
具身智能之心
www.zdjszx.com
1. 仿真步进 step
每一次 step() 调用,仿真器会根据物理引擎更新物体的位置、速度、加速度;触发传感
器更新;执行控制输入(机器人电机转矩、关节角度指令等),前进一小段时间
2. 重置 Reset / Initialize
重置仿真环境到初始状态(常用于 episode 开始)
3. 控制模式 Control mode
Position control:指定末端执行器位置;Joint control:指定关节角度
4. 物理引擎参数
重力设置,摩擦系数,渲染迭代次数,......
5. 控制逻辑

Mujoco仿真环境介绍02

Mujoco (Multi-Joint dynamics with Contact)
具身智能之心
www.zdjszx.com
Mujoco是一个通用的物理引擎,旨在促进机器人、生物力学、图形动画、机器学习和其他
需要快速准确地模拟与其环境相互作用的领域。它最初由Roboti LLC开发,于2021年被
DeepMind 收购,并于2022年5月开源。
官网仓库地址:https://github.com/google-deepmind/mujoco

MJCF (MuJoCo XML Model format) 模型文件
具身智能之心
www.zdjszx.com
MuJoCo 环境并不直接使用 URDF,而是有自己的一套类似的机器人描述格式 MJCF
<mujoco>
<worldbody>
<light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
<geom type="plane" size="1 1 0.1" rgba=".9 0 0 1"/>
<body pos="0 0 1">
<joint type="free"/>
<geom type="box" size=".1 .2 .3" rgba="0 .9 0 1"/>
</body>
</worldbody>
</mujoco>
一个固定在世界上的平面;一个可以更好地照亮物体和投射
阴影的光线;以及一个浮动(free)的盒子
刚体
几何形状
光线
关节
更强调动力学属性(接触,摩擦,柔性物体等)

现有的Mujoco模型文件
具身智能之心
www.zdjszx.com
复杂的模型文件 (.xml 或 .mjcf) :机械臂 、四足机器人、人形机器人、各种传感器等
常见机器人或物体模型一般都有现成的 URDF 或 MJCF 文件,不需要自己从零手写
详见:https://github.com/google-deepmind/mujoco_menagerie/tree/main
├── unitree_go2
│   ├── assets
│   │   ├── base_0.obj
│   │   ├── ...
│   ├── go2.png
│   ├── go2.xml
│   ├── LICENSE
│   ├── README.md
│   └── scene.xml
│   └── go2_mjx.xml
│   └── scene_mjx.xml

Mujoco安装指南(以Linux操作系统为例)
具身智能之心
www.zdjszx.com
conda create –n Your_Name python=3.9
pip install mujoco
确保python版本的匹配
MuJoCo本身是用 C/C++ 写的,没有 Python 接口。
OpenAI 为了在 Gym 环境里使用 MuJoCo,就写了一个
Python 封装库,名字叫 mujoco-py
2021年10月DeepMind收购了MuJoCo,同时开始开发了官
方 Python bindings(直接 pip install mujoco),因此也就
不再需要 mujoco-py 这种“第三方封装”
https://pypi.org/project/mujoco/
参考:https://blog.csdn.net/qq_47997583/article/details/125400418
某些项目可能需要mujoco-py
1. 去 MuJoCo 官网 下载 mujoco210
2. 解压到 ~/.mujoco/mujoco210/
3. 配置环境变量

Mujoco代码实战:加载场景并获取物体图片
具身智能之心
www.zdjszx.com

Isaac 仿真环境介绍03

2.1 章节目标
具身智能之心
www.zdjszx.com
ü 理解 Isaac Gym、Isaac Sim、Isaac Lab 的定位与区别
ü 掌握 Isaac Sim 的基本使用流程(场景搭建、机器人导入、相机配置等)
ü 学习在 Isaac Lab 上运行 RL/IL 案例,完成基础机器人任务
NVIDIA Isaac Sim NVIDIA Isaac Lab

2.2 NVIDIA Isaac 生态系统
具身智能之心
www.zdjszx.com
• Isaac Gym(已弃用):作为 NVIDIA 提供的轻量化 GPU 并行强化学习仿真器,
以其高性能的基于GPU的物理仿真而闻名,允许在单个GPU上同时运行数千个环
境,显著加速数据收集和训练
• Isaac Sim:基于NVIDIA Omniverse的通用机器人仿真平台,提供高保真的物理仿
真、渲染、传感器建模等,支持复杂环境(工厂、仓储、家居场景)的搭建
• Isaac Lab(当前):基于Isaac Sim建立的机器人学习研究框架,继承了Isaac Gym
的GPU并行训练理念,同时又融合了Isaac Sim的高保真环境。针对强化学习、模
仿学习、运动规划等研究方向提供了统一任务接口

2.2 NVIDIA Isaac 生态系统
具身智能之心
www.zdjszx.com

2.2 NVIDIA Isaac 生态系统
具身智能之心
www.zdjszx.com
维度 Isaac Gym Isaac Sim Isaac Lab
定位 GPU 并行的仿真器
高保真机器人仿真平台
(基于 Omniverse)
机器人学习研究框架
(基于 Isaac Sim )
依赖关系 独立运行(已停更) Omniverse 生态一部分 依赖 Isaac Sim
用户对象 学术界算法研究者 工业界研发人员 学术界、工业界
典型应用 强化学习 、模仿学习 传感器建模、数字孪生 提供RL/IL的任务套件
优势 GPU 并行训练速度 高保真场景、工业级应用
结合 Gym 的训练效率和
Sim 的高保真能力
现状 已弃用(被 Lab 继承) 仍在持续更新 新一代学习框架

2.4 Isaac Lab
具身智能之心
www.zdjszx.com
Isaac Lab已经内置了丰富的机器人资产,包括UR10与Franka机械臂;Allegro Hand与
Shadow Hand等灵巧手;宇树的A1、Go1、Go2,波士顿动力的 Spot 等四足机器人;

2.3 Isaac Sim安装指南
具身智能之心
www.zdjszx.com
最新版本 Isaac Sim 5.0.0 安装配置要求
Compatibility Checker

2.4 Isaac Lab安装指南
具身智能之心
www.zdjszx.com
官方教程:https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/pip_installation.html

2.4 Isaac Lab代码实战
具身智能之心
www.zdjszx.com
模型训练指令:
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py --task Isaac-Velocity-Rough-
G1-v0 --headless --num_envs 128 --max_iterations 100 --experiment_name g1_rough
模型测试指令:
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py --task Isaac-Velocity-Rough-G1-Play-
v0 --checkpoint logs/rsl_rl/g1_rough/2025-09-03_10-24-15/model_99.pt --real-time --num_envs 4

Pybullet仿真环境介绍04

3.1 Pybullet基本介绍
具身智能之心
www.zdjszx.com
PyBullet 基于著名的开源物理引擎 bullet 开发,封装成了 Python 的一个模块,用于机器
人仿真和学习。
PyBullet 支持加载 URDF、SDF、MJCF 等多种机器人描述文件,并提供正/逆向运动学、
正/逆向动力学、碰撞检测、射线相交查询等功能。除此之外,还提供了不少机器人的例
程和实用的调试工具(滑动条、按钮、文本)等
安装非常简单:pip install pybullet

3.1 Pybullet安装
具身智能之心
www.zdjszx.com
Ø pybullet_data:存放各种机器人的URDF文件和模型。
Ø pybullet_envs:存放各种机器人环境(类似gym)和示例效果。
Ø pybullet_examples:介绍pybullet的各种基本功能,如运动学、动力学、碰撞检测等。
Ø pybullet_robots:演示几种典型的机器人,如 laikago、panda、xarm。
Ø pybullet_utils:提供一些实用工具,如读写urdf、数学函数、矩阵操作等。

3.1 Pybullet仿真界面
具身智能之心
www.zdjszx.com
GUI滑条控制
RGB\Depth\Seg
图像显示
UR5机械臂
操作物体

3.1 Pybullet-代码实战
具身智能之心
www.zdjszx.com
主函数定义环境 定义机器人
创建相机实例 创建机器人 实例 创建环境实例 仿真步进
参考:https://github.com/ElectronicElephant/pybullet_ur5_robotiq

Sim2Real方法介绍05

Sim2Real方法介绍
具身智能之心
www.zdjszx.com
• Sim2Real定义:Sim2Real(Simulation-to-Real)指的是通过在仿真环境中进行机器人
学习/训练,然后将学到的策略迁移到真实世界中的过程
• 必要性:真实世界的机器人实验代价高(设备损耗、数据收集昂贵、实验不可重)
• 挑战:仿真与现实存在域差距(Reality Gap),即仿真模型与现实环境在动力学、感
知、噪声等方面的不一致,导致策略在现实中失效

Sim2Real方法
具身智能之心
www.zdjszx.com
为了缩小 sim2real(仿真到现实)的差距,常见的几种方法如下:
ü 系统辨识(System Identification, SI)
系统辨识的目标是为物理系统建立数学模型,对仿真器进行精确的参数校准
ü 域随机化(Domain Randomization , DR )
通过域随机化,我们可以创建大量带有随机化属性的环境,并在这些环境中收集不同的数
据。现实数据可以被视为这些丰富训练分布中的部分样本
ü 域适应(Domain Adaptation , DA)
域适应指的是一系列迁移学习技术,其核心思想是通过正则化,将仿真数据的分布更新为
与真实数据更接近。通常基于 对抗损失(adversarial loss) 或 生成对抗网络(GAN)
ü 策略微调(Policy Fine-tuning)
先在仿真训练,再用少量真实数据做修正

System Identification(系统辨识)
具身智能之心
www.zdjszx.com
系统辨识任务:根据可测量的输入和输出,按照一定的目标函数估计出模型的未知参数
利用输入输出数据,把“未知”变成“已知”

Domain Randomization(域随机化)
具身智能之心
www.zdjszx.com
ü 基本思想:在仿真训练时,不追求仿真与现实完全一致,而是故意增加多样性。通过在
训练中对环境参数进行大范围随机化,让策略在各种变化条件下都能适应
机械手在模拟中随机化摩擦、质心、光照等,训练出能在现实世界玩魔方的策略
ü 随机化的内容:(1)物理参数:摩擦系数、质量、惯性、关节阻尼
(2)外部环境:光照强度、阴影、背景纹理、物体颜色、摄像机位置
(3)任务参数:物体初始位置、目标位置、机器人初始姿态
参考:Solving Rubik‘s Cube with a Robot Hand(https://arxiv.org/pdf/1910.07113)

Domain Adaptation(域适应)
具身智能之心
www.zdjszx.com
ü 基本思想:通过特征对齐或模型层适应,让源域和目标域的特征分布变得一致,进而减
少仿真域与真实域之间的差距(Gap)
1. 最小化源域与目标域特征分布差异
(KL 散度、MMD、CORAL协方差矩阵)
2. 对抗式对齐
引入一个域分类器,域不可区分的

SI, DR, DA三种方法的示意图
具身智能之心
www.zdjszx.com
域随机化和域自适应通常作为两种独立的技术应用,但它们也可以结合起来使用
核心:迁移以匹配 核心:随机以涵盖

Policy Fine-tuning(策略微调)
具身智能之心
www.zdjszx.com
ü 基本思想:先在仿真环境中大规模训练,再在真实机器人上用少量数据进行微调(Fine-
tuning)。这样既能降低真实数据的需求,又能提升策略在现实环境中的性能。
微调方式 数据需求 优点 缺点 适用场景
行为克隆微调 少量真机数据 简单、高效、稳定 分布偏移、泛化差 已有Demo采集方式
RL 在线微调 在线交互数据 自适应真实差异 安全性、样本效率 有奖励函数
RL 离线微调 少量真机数据 安全、省数据 奖励函数的设计 数据可批量收集
静态数据
仿真数据、真实数据(策略回放、专家演示)
动态数据
算法在训练过程中持续与环境交互,根据
新的经验更新策略
所有微调方法的本质在于数据利用方式的不同

方法总结对比
具身智能之心
www.zdjszx.com
方法 思路 需要真实数据 优点 缺点
系统辨识 (SI)
通过真实测量校准
仿真器(摩擦、质
量、阻尼等)
需要较多真实数据 提升仿真保真度, 减少 reality gap 需要额外实验测量, 覆盖面有限
域随机 (DR) 仿真中增加多样性 无 简单有效,提升鲁 棒性 过度随机化导致训 练不稳定
域适应 (DA) 缩小仿真-现实分布 差异 需要部分真实数据 可减少 reality gap 算法复杂,训练开 销大
策略微调 (FT) 仿真预训练 + 现实 微调 少量真实数据 大幅减少真实数据 需求 微调仍需真实实验
仿真域 真实域
SI
DA
DR
注意箭头流向:

具身仿真小结06

课程第二章:具身仿真小结
www.zdjszx.com
具身智能之心
1 MUJOCO仿真环境介绍
2 ISAAC仿真环境介绍
3 PYBULLET仿真环境介绍
4 SIM2REAL方法介绍
5 代码实战
环境安装,MJCF,代码实战(加载场景获取图片)
NVIDIA 仿真生态, Isaac Sim, Isaac Lab
基本介绍,环境安装,搭建UR5平台代码实战
系统辨识、域随机化、域适应、策略微调
相机实例、机器人实例、环境实例、步进
在第三章中,我们将正式迈入具身算法的领域。在这一部分,大家不仅会系统学习扩散策略(Diffusion Policy)
的核心思想,还将逐步了解其在实际任务中的应用与潜力。
最后提醒大家�:在本节视频中,我依旧埋了面试经验的小彩蛋,希望能在你未来的求职中帮上大忙!

手把手教你修改简历
具身智能之心
www.zdjszx.com
课程经历/项目经历/技能:
ü 系统学习并掌握主流机器人仿真平台,包括 MuJoCo、Isaac Gym、PyBullet,能够在不同
引擎中快速构建机器人实验环境
ü 熟悉 Sim2Real 技术(Domain Randomization、Domain Adaptation、Policy Fine-tuning),
具备将仿真策略迁移到真实机器人的能力
个人总结:
ü 熟练掌握主流机器人仿真平台,并具备 Sim2Real 策略迁移实战经验
大家可依照这几句模板针对自身的项目经历做具体的润色

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-6f0fa974 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第3章

第三章:扩散策略
主  讲:Jerry
公众号:具身智能之心

主要内容
1 模仿学习方法概述
2 DIFFUSION POLICY
3 3D DIFFUSION POLICY
4 RDT-1B
5 DP3 代码实战

模仿学习方法概述01

还记得第一章我们讲的基于规则的建模方法吗?
www.zdjszx.com
具身智能之心
# 状态机初始化
state = "SEARCH"
while state != "DONE":
if state == "SEARCH":
if distance(ee, cube) > 0.01:
move_to(cube.x, cube.y, cube.z + 0.2)
else:
state = "APPROACH"
elif state == "APPROACH":
move_to(cube.x, cube.y, cube.z + 0.02)
if close_enough(ee, cube):
state = "GRASP"
elif state == "GRASP":
close_gripper()
state = " DONE "
有限状态机流程图
Search
Approach
Grasp
def move_to(x, y, z, step=0.01):
global ee
# 计算位移
dx = x - ee["x"]
dy = y - ee["y"]
dz = z - ee["z"]
dist = (dx**2 + dy**2 + dz**2)**0.5
# 如果距离大于步长 -> 朝目标走一步
if dist > step:
ee["x"] += dx/dist * step
ee["y"] += dy/dist * step
ee["z"] += dz/dist * step
else:
# 否则直接到达目标
ee["x"], ee["y"], ee["z"] = x, y, z
规则:条件判断 (If-Then 规则);有限状态机规
则;几何 / 力学约束规则;人类经验规则

模仿学习的思路:监督学习
具身智能之心
www.zdjszx.com
人类专家在环境中执行任务,产生状态–动作序列。机器人通过观察这些示范,去学习
“在什么状态下该采取什么动作”,本质上还是监督学习!
图像分类
图像 –> 类别标签的映射 观测 –> 动作的映射
机器人模仿学习
策略网络
0 0 1 1( , , , , , , )n ns a s a s a
0 0
1 1
2 2
s a
s a
s a



状态–动作序列:

模仿学习的本质:分布匹配
具身智能之心
www.zdjszx.com
在模仿学习中,我们会收集大量的专家数据:
数据构成了一个状态动作联合分布
模仿学习本质上是让机器人学到一个策略 ,使得它产生的条件分布接近专家
为什么我们要从“分布”的角度理解IL?
ü 多样性:同一个状态下,专家可能有
多种合理操作。例子:障碍物在正中,
可以左绕或右绕行
ü 不确定性:感知存在噪声,环境可能
部分可观测
ü 策略差异:不同专家可能风格不同
( , )Ep s a
( | ) ( | )Ea s p a s 

模仿学习的困境:分布漂移
具身智能之心
www.zdjszx.com
若策略偶尔出错,状态会偏离专家分布,进入专家没示范过的区域,导致误差累积。
( ) ( )Ep s p s 
所有改进方法都可以看作: 让训练分布更接近真实分布 !

行为克隆(Behavior Cloning)
具身智能之心
www.zdjszx.com
其中L表示一个合适的损失函数,例如交叉熵损失或均方误差损失MSE
行为克隆是最简单、最直接的模仿学习方法。它的核心思想是将模仿学习视为一个监督
学习问题,即:给定一系列专家演示数据,学习一个从状态到动作的映射
专家示教
行为克隆的目标是学习一个策略 �,使得在给
定状态 s 的情况下,策略能够预测出与专家动
作相似的动作 �(�|�)
协变量偏移(Covariate Shift); 误差累积

逆强化学习
具身智能之心
www.zdjszx.com
与行为克隆不同,逆强化学习不是直接学习策略,而是从专家演示中推断奖励函数,然
后使用强化学习方法优化策略
核心:找到一个奖励函数,使得专家策略在该奖励函数下的期望累积回报最大:
奖励函数多义性的问题——一个策略可能对应多个奖励函数。也就是说,存在多个奖励
函数,使得专家策略在该奖励函数下的期望累积回报最大

生成式对抗模仿学习(Generative Adversarial Imitation Learning, GAIL)
具身智能之心
www.zdjszx.com
生成对抗模仿学习(Generative Adversarial Imitation Learning, GAIL)是一种基于生成对抗
网络(GAN)的模仿学习方法。它通过对抗训练,学习一个能够模仿专家行为的智能体
核心思想:将模仿学习问题转化为一个生成对抗问题。具体来说,我们训练一个智能体
生成器和一个判别器,智能体试图模仿专家行为,判别器试图区分智能体和专家的轨迹。
通过对抗训练,智能体逐渐学习到接近专家策略的行为。
难以训练:梯度消失、模式崩塌
虽然现在这个方法几乎没人用了,但模仿生成的思想影响深远

模仿学习方法总结
具身智能之心
www.zdjszx.com
方法 学习对象 优点 缺点 典型场景
BC 监督MSE 简单快速 累积误差 数据充分的简单场景
IRL 奖励函数 泛化性强 训练复杂 复杂操作场景
GAIL min-max对抗 无需显式奖励 训练不稳定 复杂操作场景
类比:学生-老师
BC:学生死记硬背答案,考试题型变了就不会了
IRL:理解老师出题的思路,从而自己也能解新题
GAIL:学生答题,老师只告诉你“像不像学霸写的”,逐渐模仿得越来越像

Diffusion Policy 算法详解02

生成范式
www.zdjszx.com
本质:从随机值生成符合目标分布的一个随机样本
MLP、GAN、Diffusion、Flow?

Diffusion Model
具身智能之心
www.zdjszx.com
Diffusion Model的核心思想是逐步向数据添加噪声,并学习如何逆转这一过程以恢复原始数
据。这一过程通常包括前向扩散(Forward Diffusion,上图)和反向扩散(Reverse
Diffusion,下图) 两个阶段
核心:数据生成 -> 逐步去噪

Diffusion 前向过程
www.zdjszx.com
Diffusion前向过程是逐步向数据添加高斯噪声,使其在足够多步后(通常用T表示)变成
一组接近标准高斯分布的噪声,前向过程可视作一个马尔可夫过程,满足:
重参数化技巧:
一步加噪!
<—采样无法梯度回传
采样这一操作被转化为了加法和乘法!
设�t=1−��, �t= �=1 � ��
独立高斯分布的可加性

Diffusion 反向过程
具身智能之心
www.zdjszx.com
标准的高斯分布的概率密度函数为:
贝叶斯公式
对比可得:
从前向过程,得到
使用神经网络拟合拟合过程 q(��−1|��):

Diffusion 反向过程
具身智能之心
www.zdjszx.com
展开得:
均值和方差:
重点!
反向过程建模为
噪声预测!

Diffusion model 训练和采样
具身智能之心
www.zdjszx.com
1. 训练过程
核心:一步加噪
2. 采样过程
核心:噪声预测网络

Diffusion Policy和Diffusion Model的关系
具身智能之心
www.zdjszx.com
Diffusion Policy可以理解为Diffusion Model在机器人动作生成领域的应用
动作扩散
去噪
图像扩散
去噪
高斯噪声 中间步 最后一步

Diffusion Policy的演示视频
具身智能之心
www.zdjszx.com
机器人灵巧操作执行方面,Diffusion Policy显示了非常好的效果和很大的潜力!
1. 扣杯子:不管怎么扔杯子,机器人都可以精确地把它按照希望的角度和位置给扣过来
2. 摊披萨酱:尤其是在有人故意拖动披萨的情况下,摸酱的动作依然流畅
3. Push-T:机器人将T字模型精准对到图框里

为什么需要Diffusion Policy – 多模态动作分布
具身智能之心
www.zdjszx.com
在机器人操作中,下一步动作并非唯一(可以绕左边或右边去抓),如果使用传统的前馈
神经网络进行训练,为了最小化损失函数,模型可能会倾向于选择这两条路径的中间值,
这样就会导致模型学习到完全错误的策略
仅学到了一个模态 震荡杂乱的

为什么需要Diffusion Policy – 高维动作空间
具身智能之心
www.zdjszx.com
在机器人操作中,动作空间是高维而连续的:
末端执行器 6-DoF 姿态(位置 + 方向);关节角度(7-DoF )

为什么需要Diffusion Policy – 训练稳定性
具身智能之心
www.zdjszx.com
理论上所有的生成模型都可以拟合多模态分布,但例如GAN生成模型最大的问题是训练
不稳定,调参极其困难。DP最大的优点就是不怎么需要调参,都能生成一个不错的效果
IBC 的评估成功率出现大幅波动,使得模型checkpoint的选择变得困难

基础知识补充
具身智能之心
www.zdjszx.com
U-Net
Feature-wise Linear
Modulation
�′=�∙�+ �

网络结构
具身智能之心
www.zdjszx.com
不要被复杂的数学公式困住!首先记住:策略网络的作用是预测“噪声”
1{ , , }t t t TA a a   

仿真环境
www.zdjszx.com

仿真结果
www.zdjszx.com
作者展示了不同checkpoint的成功率:(最大性能) / (最后 10 个checkpoint的平均值)
在 3 个训练随机种子与 50 个不同环境初始条件(共计 150 次实验)下取平均值
State-based Policy
Vision-based Policy

消融实验
具身智能之心
www.zdjszx.com
视觉编码器:所有模型均在 Robomimic Square (ph) 任务上进行训练。每个模型训练 500 个
epoch,每 50 个 epoch 后进行一次评估,每次评估采用 50 个不同的环境初始条件
在选择动作预测长度时,需要在 时间一致性 与 响应速度 之间进行权衡。DP在存在延迟
时依然表现稳健。这里的延迟被定义为从最后一帧观测到第一条可执行动作之间的步数。

真机结果
具身智能之心
www.zdjszx.com
真实世界 Push-T 实验
1)机器人需要完成两个子目标:先将T
形方块精确地推入目标区域;再将末端执
行器移动到指定的结束区域
2)成功的定义:若实验 IoU 大于人类演
示数据集中最小 IoU 值,则判定其成功
1. 端到端 (E2E) 的视觉编码方式成功率
最高,完成任务所需时间最短

真机结果
具身智能之心
www.zdjszx.com
2. 6-DoF杯子翻转任务:机器人需要完成从随机
位置抓取一个杯子,并将其倒扣放置在指定区
域;并旋转对齐把手,使其把手朝向左侧。1. 6-DoF抹酱任务:机器人将酱料倒在面饼上,
以螺旋轨迹将酱料均匀涂抹在披萨表面

科研经验
具身智能之心
www.zdjszx.com
思考:大模型AI与具身智能的关系?
具身智能这边很有优秀的工作都是借鉴AI任务的思想
所以导师放养,找不到具体的研究方向怎么办?
多看看AI顶会的论文,思考能不能迁移到机器人的任务上!

3D Diffusion Policy03

研究动机
具身智能之心
www.zdjszx.com
传统的 Diffusion Policy 基于2D图像输入,难以捕捉完整的三维空间结构,导致泛化能力不足
函数公式: ( , )O S A 
不同机器人本体状态3D 点云
2D RGB图 不同动作原语
1. Lift
2. Push
3. Insert
4. Approach
......
观测 状态 动作

DP3的效果展示
具身智能之心
www.zdjszx.com

网络结构
具身智能之心
www.zdjszx.com

具身智能之心

仿真环境
具身智能之心
www.zdjszx.com
仿真器:MuJoCo, Sapien, IsaacGym, and PlasticineLab

仿真任务
具身智能之心
www.zdjszx.com
任务域:Adroit, Bi- DexHands, DexArt, DexDeform, DexMV, HORA, MetaWorld

实验结果-成功率
具身智能之心
www.zdjszx.com
表:在 72 个任务上的平均结果显示,DP3 相较于 Diffusion Policy 实现了 24.2% 的提升,且方差更小

实验结果-收敛速度
具身智能之心
www.zdjszx.com
作者在仿真环境中抽取了 12 个任务,并展示了 DP3 与 Diffusion Policy 的学习曲线
结果表明:DP3 表现出快速收敛的趋势,能够迅速达到较高的准确率;Diffusion Policy 的学习进展相对较慢,
并且在大多数任务中其收敛水平显著低于 DP3

实验结果-数据量
具身智能之心
www.zdjszx.com
作者在仿真环境中选取了 10 个任务,并分别使用不同数量的示范数据对 DP3 和 Diffusion Policy 进行训练
结果显示:DP3 能够较好地完成所有任务,且随着示范数量的增加整体准确率进一步提升;Diffusion Policy
在部分任务上也具备一定的扩展性,但整体准确率仍显不足

消融实验
具身智能之心
www.zdjszx.com
表:3D 表征消融实验,作者在 DP3 中替换视觉观测及其对应的编码器,用于评估不同的 3D 表征方式
表:点云编码器消融实验:作者将 DP3 的编码器替换为其他广泛使用的编码器

真机环境
具身智能之心
www.zdjszx.com

真机点云
具身智能之心
www.zdjszx.com

真机实验
具身智能之心
www.zdjszx.com
DP3
Diffusion Policy Diffusion Policy (Depth)

真机实验
具身智能之心
www.zdjszx.com
DP3 Diffusion Policy Diffusion Policy (Depth)

真机实验-定量结果
具身智能之心
www.zdjszx.com
表:真实机器人实验主要结果,每个任务均进行了10次试验以进行评估
表:在进行主要的真实世界实验时,作者同时统计了安全违规发生的次数

科研思考
具身智能之心
www.zdjszx.com
1. 科研想法从哪里来:感知端 or 动作端 or 任务端
2. “简单”的idea也可以产出很好的论文
前提:性能提升大,实验充分

RDT-1B 算法详解04

RDT-1B: A DIFFUSION FOUNDATION MODEL FOR BIMANUAL MANIPULATION
具身智能之心
www.zdjszx.com
效果展示

研究动机
具身智能之心
www.zdjszx.com
现有的模仿学习或任务特定策略往往局限于单臂或狭窄任务场景,缺乏跨任务、跨环境的
通用能力。目标:开发一个双臂通用基座模型。

研究挑战
具身智能之心
www.zdjszx.com
1. 双臂数据稀缺
2. 多模态的动作分布 3. 模型架构的可扩展性
数据量
性能
要求支持大规模训练
要求强表达能力

整体概览
具身智能之心
www.zdjszx.com
图:具有 10 亿参数的机器人扩散 Transformer(RDT-1B)整体概览。一种语言条件的视觉
运动策略,用于双臂操作,并在应对未见过的场景时展现出先进的泛化能力

核心创新点:物理可解释的统一动作空间
具身智能之心
www.zdjszx.com

网络结构
具身智能之心
www.zdjszx.com

网络结构 – DiT Block
具身智能之心
www.zdjszx.com
RDT-1B作者采用的是中间的Cross-Attention结构
DiT 原文:https://arxiv.org/pdf/2212.09748

网络结构 – 基于DiT的关键改动
具身智能之心
www.zdjszx.com
1. QKNorm & RMSNorm
输入的机器人物理量数值范围不稳定,
可能导致梯度不稳定、数值溢出等问题
3. Alternating Condition Injection (ACI)
图像 token 通常远多于文本 token,往往会掩盖与文本
相关的信息,从而削弱了模型的指令跟随能力
2. MLP decoder
为提升对非线性机器人动作的近似能力,作者将最终
的线性解码器替换为非线性的 MLP 解码器

损失函数
具身智能之心
www.zdjszx.com
噪声动作
去噪网络
RDT的扩散部分与我们在第一小节推导的那些数学公式是完全相同的!
去噪过程:
损失函数:

公开收集的数据集(用于Pre-train)
www.zdjszx.com
预训练数据集收集共包含 46 个数据集,总体规模超过 100 万条轨迹,数据量达到 21TB

自采的数据集(用于Fine-tune)
具身智能之心
www.zdjszx.com

实验任务
具身智能之心
www.zdjszx.com

实验结果
具身智能之心
www.zdjszx.com
预训练时间:48 H100 80GB GPUs一个月
微调训练时间:3天
结论:大模型规模、大量数据或扩散机制,三者缺一不可!
166M

实验结果
具身智能之心
www.zdjszx.com

局限性
具身智能之心
www.zdjszx.com
1. 计算成本和部署门槛:预训练 48 H100 80GB GPUs 一个月
2. 缺乏对安全性约束的明确处理
论文并没有深入探讨双臂互动中常见的安全问题,例如臂间碰撞、夹具挤压、
对物体的破坏性接触等
3. 统一的动作空间维度局限
面经分享:Diffusion 和 Transformer 之间的关系

DP3 代码实战05

小结06

课程第三章:扩散策略小结
www.zdjszx.com
具身智能之心
1 模仿学习方法概述
2 DP方法介绍
3 DP3方法介绍
4 RDT-1B方法介绍
5 DP3代码实战
行为克隆,逆强化学习,生成对抗式模仿学习
扩散模型的数学推导,扩散生成的优势
感知端3D点云的重要作用
Diffusion与Transformer结合,双臂操作的难点
环境安装,代码架构,数据生成,模型训练
在第四章中,我们将正式迈入VLA的领域。在这一部分,大家不仅会系统学习VLA的核心思想,还将逐进一步
了解其在实际任务中的应用与潜力。
最后提醒大家�:在本节视频中,我依旧埋了面试经验的小彩蛋,希望能在你未来的求职中帮上大忙!

重要的认知
具身智能之心
www.zdjszx.com
1. 从数据分布匹配的角度理解模仿学习的本质,虽然一开始可能有些抽象和难以理解,但时
间久了就会发现这样的思维方式可以很系统得贯穿VLA方向的几乎所有论文
2. 不要被复杂的diffusion数学推导所吓到,可以先“不求甚解”一些,只需记住我们网络训
练的目的是预测噪声
3. DP3只不过是把DP的输入从RGB图片换成了点云,但是其效果提升显著,实验详实丰富,
依旧发表在了顶会上
4. Diffusion和Transformer结构并不是非此即彼的关系,二者结合起来可以发现出强大的生成
建模的能力

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-2feddea9 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第一章：具身基础介绍

第一章:具身基础介绍
主  讲:Jerry
公众号:具身智能之心

主要内容
1 具身智能的概念
2 主流的任务类型
3 技术方案的演进
4 主流数据集介绍
5 未来的发展方向

具身智能的概念01

为什么现在具身智能这么火热
具身智能之心
www.zdjszx.com
劳动力替代及升级:在人口老龄化趋势下,2015-2020年,我国劳动力人口减少约1700
万人,在用工难及用工贵的不可逆趋势下,智能化机器人成为最重要的生产力增长点
数据来源:OFweek 机器人网

为什么现在具身智能这么火热
具身智能之心
www.zdjszx.com
成熟的技术与产业基础:智能手机及智能汽车产业的发展,实质上为现阶段智能机器人
产业爆发奠定了大量技术基础;低成本的供应链,数据采集、算法训练及软件在线迭代
为智能机器人未来持续升级提供了借鉴范式
数据来源:OFweek 机器人网

为什么现在具身智能这么火热
具身智能之心
www.zdjszx.com
职业场景:未来机器人对于人工的替代将从大场景、低复杂度入手,逐步向中小型场景、
高复杂度渗透。例如:制造业: 焊接、自动搬运、防爆物品生产、分拣、包装、协作
生产、打磨、装配等工作
数据来源:OFweek 机器人网

具身智能的定义
具身智能之心
www.zdjszx.com
具身智能(Embodied Intelligence)是指一种基于物理身体进行感知和行动的智能系统,
通过智能体与环境的交互获取信息、理解问题、做出决策并产生智能行为
p 什么是智能体、物理身体、具身?
ü 智能体:能够感知、规划、决策的系统(虚拟的游戏 AI,自动驾驶系统......)
ü 物理身体:一个存在于物体世界中的硬件载体(传感器、执行器......)
ü 具身:让智能体“落地”到物理身体之中,具有身体的智能体

具身智能的定义
具身智能之心
www.zdjszx.com
[ 环境 Environment ]
↑
[ 智能体 Agent ]
├── 感知模块
├── 记忆模块
├── 决策模块
├── 行动模块
↓
[ 环境 交互 ]
大脑:大模型 LLM
小脑:负责控制执行
动作 (执行器)
感知 (传感器)
本体
划重点:大脑、小脑、本体、智能体这几个概念彼此之间的关系是高频面试考点!!!

具身智能的定义
具身智能之心
www.zdjszx.com
物理身体
智能体
具身智能!大脑
感知环境

具身智能与传统 AI 的区别
具身智能之心
www.zdjszx.com
维度 传统 AI 具身智能
工作环境 图像、文本、语音 动态、真实世界
输入 单一模态数据
多模态感知
(视觉、触觉、力觉等)
输出 分类、预测 动作序列、交互行为
学习方式 大数据训练 交互式学习、强化学习、模仿学习
目标 认知推理 感知-行动一体化智能
检测、分割、
VAQ、场景推理

课程重点:具身操作
具身智能之心
www.zdjszx.com
p 具身操作
ü 具身智能在机器人操作中的实际应用
ü 通用性:机械臂能执行抓取、搬运、组装、操作工具等多种任务
研究方向灵活,容易产出成果、发表文章
ü 产业价值:制造业、医疗手术、仓储物流、餐饮服务中,机械臂都是核心执行单元
市场前景广阔,就业选择面也更加多元
ü 科研价值:机械臂试验平台,方便验证从底层控制到高层规划的完整技术链条
应用价值突出,相关课题往往经费充足,研究团队研究生名额相对较多。

具身智能之心
www.zdjszx.com
具身智能的核心挑战:传感器噪声
Ø 多源感知噪声:视觉、触觉、力觉等各类传感器普遍存在噪声与延迟
Ø 特殊物体识别困难:对透明、反光或微小物体的感知常常不稳定,容易出现深度缺失
Ø 部分可观测性:目标可能被遮挡,且环境动态变化不可完全预测,使得感知结果不完备
透明的物体
深度图噪声 & 遮挡的点云
无深度区域 遮挡场景
重点:面试某大厂具身部门时被问到触觉传感器很难完全模拟人类真实交互时的“触感体验”怎么办?

具身智能的核心挑战:数据
www.zdjszx.com
具身智能之心
(4)视频学习
(1)遥操示教
(2)VR示教
(3)仿真环境

具身智能的核心挑战:模型训练
www.zdjszx.com
具身智能之心
模型 训练资源
Octo TPU v4-128 pod,训练14小时
OpenVLA 64 * A100 GPUs,训练14天
BridgeVLA 48 * H100 GPUs,训练20小时
CoT-VLA 12 * A100 GPUs,训练24小时
OTTER 4 * A100 GPUs,训练40小时
SmolVLA 4 * consumer GPU,训练24小时
GPU/TPU 租用或采购成本:单块 A100 租金在云上可能要 20–30 美元/小时,H100 更贵
能耗与散热:每块 GPU 功耗 300–700W,大规模集群能耗巨大

主流的任务类型02

具身智能:具身导航 & 具身操作
具身智能之心
www.zdjszx.com
p 具身操作(Embodied Manipulation)强调的是手部/末端执行器与环境的交互,如抓取、
推拉、插拔、旋转、组装。核心难点是物体的几何理解、接触动力学、精细控制。
p 具身导航(Embodied Navigation)强调的是全身/移动平台在环境中的移动,如走到某个
地方、避障、巡航。核心难点是空间感知、地图构建、路径规划、长程决策。
思考:谁更重要?真正替代人类劳动的环节依赖的是复杂操作,而非简单移动

六自由度抓取位姿检测
www.zdjszx.com
具身智能之心

灵巧操作
www.zdjszx.com
具身智能之心
叠衣服、工具使用、装配与拆解

移动操作
www.zdjszx.com
具身智能之心

任务定义
www.zdjszx.com
具身智能之心
任务类型 定义 技术要点 核心挑战 应用场景
六自由度
抓取位姿检测
估计机械臂末端执
行器的抓取姿态
3D点云、候选姿态
采样、评分与筛选
遮挡 & 透明物体、
抗噪声、泛化性差
仓储拣货、工业装
配、医疗手术
灵巧操作
多指机械手或双臂
进行高自由度操作
模仿学习强化学习
触觉噪声、动力学
建模、sim2real
穿针引线、精细维
修、手术机器人
移动操作
移动基座 + 机械臂
协同完成任务
SLAM、路径规划、
协调控制
动态环境、长时规
划、部分可观测
家庭辅助、物流分
拣、巡检维护
关节角度控制:控制输入是每个关节的角度(或角速度/关节力矩)
末端执行器位姿控制:只需关心末端要“到哪里”,需要实时解IK

函数公式: ( , )O S A 
不同机器人本体状态3D 点云
2D RGB图 不同动作原语
1. Lift
2. Push
3. Insert
4. Approach
......
观测 状态 动作
重点:万变不离其宗:无论是多么复杂的操作任务,我们模型学习的本质就是拟合一个函数
任务函数

技术方案的演进03

基于规则建模方法 vs 具身智能方法
www.zdjszx.com
具身智能之心
维度 基于规则建模方法 具身智能方法
知识来源 依赖专家经验,手工编写规则 依赖感知数据自动学习策略
建模方式 显式逻辑建模,可直接解释 隐式建模,可解释性弱
核心优势 可解释性强、可控性高 泛化能力好、可应对复杂环境
主要局限 缺乏灵活性,难应对未知情况 可解释性差,依赖大数据和算力
• 传统的基于规则建模的方法由人工编写明确的逻辑与条件(If-else)
• 智能方法通过深度学习、强化学习等网络直接学习映射关系
跨任务泛化能力 稳定性 数据与计算资源

基于规则建模方法的代码示例
www.zdjszx.com
具身智能之心
# 状态机初始化
state = "SEARCH"
while state != "DONE":
if state == "SEARCH":
if distance(ee, cube) > 0.01:
move_to(cube.x, cube.y, cube.z + 0.2)
else:
state = "APPROACH"
elif state == "APPROACH":
move_to(cube.x, cube.y, cube.z + 0.02)
if close_enough(ee, cube):
state = "GRASP"
elif state == "GRASP":
close_gripper()
state = " DONE "
有限状态机流程图
Search
Approach
Grasp
def move_to(x, y, z, step=0.01):
global ee
# 计算位移
dx = x - ee["x"]
dy = y - ee["y"]
dz = z - ee["z"]
dist = (dx**2 + dy**2 + dz**2)**0.5
# 如果距离大于步长 -> 朝目标走一步
if dist > step:
ee["x"] += dx/dist * step
ee["y"] += dy/dist * step
ee["z"] += dz/dist * step
else:
# 否则直接到达目标
ee["x"], ee["y"], ee["z"] = x, y, z
规则:条件判断 (If-Then 规则);有限状态机规
则;几何 / 力学约束规则;人类经验规则

基于具身智能方法的代码示例
www.zdjszx.com
具身智能之心
import torch, torch.nn as nn,
Import torch.optim as optim
# 1) 简单策略网络:
输入观测 obs → 输出动作 action
class Policy(nn.Module):
def __init__(self, obs_dim=32, act_dim=7):
super().__init__()
self.net = nn.Sequential(
nn.Linear(obs_dim, 128), nn.ReLU(),
nn.Linear(128, 128), nn.ReLU(),
nn.Linear(128, act_dim)  # 动作维度)
)
def forward(self, obs): return self.net(obs)
pi = Policy()
opt = optim.Adam(pi.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()  # 损失函数
# 2) 训练:假设已有专家数据张量 obs_batch, act_batch
for epoch in range(20):
pred = pi(obs_batch)                 # 模型给出的动作
loss = loss_fn(pred, act_batch)      # 和专家动作的差距
opt.zero_grad()
loss.backward()
opt.step()
# 3) 推理:给一个新观测 → 输出动作
with torch.no_grad():
action = pi(new_obs)  # 用于控制机械臂(下发到控制器)
基本流程:处理数据 (Dataset Class) -> 定义策
略网络 (Policy Class) -> 构建损失函数 -> 训练
记录 (TFRecord/wandb) -> 推理执行 (RTDE)

具身大脑与小脑
www.zdjszx.com
具身智能之心
本体
小脑
大脑
传感器 执行器
移动 操作
环境感知,本体状态感知
状态感知(力、触觉)
环境理解,任务规划
动作生成
误差校正
RL控制
随着具身智能逐渐强调感知—认知—动作闭环,研究者们比喻性地借用了神经科学概念,机器人“大脑”
可以指代负责世界建模、语义推理、任务规划的部分(如VLM、世界模型、决策层)。“小脑”则被借
用来描述低层的运动控制、动态交互与快速反馈模块(如控制器、轨迹生成、闭环调节)

具身主流架构
www.zdjszx.com
具身智能之心
多层级模型协作,各司其职
分层模型(Hierarchical ) 端到端模型(End-to-End)
发展现状:由于端到端范式在数据规模、标注质量、跨域泛化等方面面临瓶颈,目前多数
厂商仍优先采用分层具身大模型方案,以平衡任务灵活性与执行稳定性,同时逐步积累可
支持端到端训练的大规模具身数据集。
直接实现从任务目标到机器人
执行动作的映射
感知 规划 执行 执行任务目标 控制信号
重点:面试某大厂具身部门时被问到这两种架构你更倾向哪种?

具身技术演进历史
www.zdjszx.com
具身智能之心
2023年 2025年2017年之前
深度学习时代
(CNN、Transformer)
扩散策略
(第三章)
视觉-语言-动作VLA模型(第四章)
VLA + (RL\WM\Tactile)
(第五、六、七章)
多模态大模型的崛起
2024年
基于规则符号的建模方法
WM:World Model
整体趋势:规则驱动 → 数据驱动(端到端深度学习 → 多模态大模型)

主流数据集介绍04

Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning
www.zdjszx.com
具身智能之心
Meta-World数据集主要用于元强化学习和多任务学习,总共包括50个任务。基于Mujoco
仿真和Sawyer机器人。优势在于任务众多,适合测试机器人策略在不同任务上的泛化能
力和表现。TACO、DP3系列等工作在此数据集上有大量应用
https://meta-world.github.io/

RL-Bench: The Robot Learning Benchmark & Learning Environment
www.zdjszx.com
具身智能之心
该基准包含 100 个任务,从简单的目标到达和开门任务,到更复杂的多阶段任务,例如
打开烤箱并将托盘放入其中。基于V-REP和PyRep接口构建,视觉 RGB -D图和分割掩码。
研究领域包括:强化学习、模仿学习、多任务学习、计算机视觉,小样本学习。

CALVIN(Composing Actions from Language and Vision) 2022 RAL
www.zdjszx.com
具身智能之心
CALVIN数据集主要用于学习语言条件
引导的长程任务,总共包括34个子任务
子任务可以任意顺序,任意组合
Static RGB Gripper RGB
Static Depth Gripper DepthTactile Image
Proprioceptive
著名工作:RoboFlamingo;MDT;GR-1;UniVLA

LIBERO(LIfelong learning BEchmark on RObot manipulation)
www.zdjszx.com
具身智能之心
LIBERO 共生成了 130 个语言条件引导下的机器人操作任务,并将其分为四类。分别考察
泛化性能的不同维度,包括物体类型、物体的空间排列、任务目标,以及前三者的混合。

Open-X Embodiment
www.zdjszx.com
具身智能之心
该数据集包含超过 100 万条真实机器人轨迹,覆盖了 22 种机器人形态;汇集来自全球
34 个机器人研究实验室的 60 个现有机器人数据集,并将其转换为一致的数据格式。

数据集总结
www.zdjszx.com
具身智能之心
数据集 任务规模 特点
Meta-World (2019) 50+操作任务,基于Mujoco仿真 任务类型多种多样,覆盖推、抓、插 销等多种桌面操作;
RLBench (2020) 100+操作任务,基于V-REP和PyRep 强调视觉 + 语言指令到动作映射,任 务多样;
CALVIN (2021) 34个语言引导下的子任务, 基于Pybullet仿真 机器人需在同一场景完成不同的任务 组合,强调长程任务的泛化能力。
LIBERO (2023) 130个语言引导下的子任务 涵盖不同的物体类型、物体的空间排 列、任务目标等多泛化性
Open-X
Embodiment (2023) 1M+示教数据,跨22个机器人平台 目前最大规模跨平台机器人操作数据 集,旨在统一具身智能训练标准

未来的发展方向05

未来的发展方向
www.zdjszx.com
具身智能之心
具身智能: 驱动新一轮科技革命和产业变革的核心力量
《人民日报》 - 2025年05月16日 第02版
具身智能的未来演进将围绕“感知—学习—想象—协同”四个关键方向,构筑从
低层物理执行到高层认知决策的多层次智能体系。这标志着AI从“算力驱动”向
“理解驱动”跨越,为进一步迈向“类人智能”乃至“通用人工智能”提供了清
晰的技术路线,推动产业发展并全面提升人类生活品质。

未来的发展方向:感知
www.zdjszx.com
具身智能之心
一、多模态融合:视觉、听觉、触觉、力觉、温度等信息源相互补充,为后续认知决
策提供支撑。例如,机器人在操作过程中同时采集语音、触觉信息提高精度和成功率
详见本课程第五章和第六章 – 具身多模态学习与具身强化学习
二、主动探索:通过在未知环境中根据当前奖励或信息增益策略,主动选择探索路径

未来的发展方向:学习
www.zdjszx.com
具身智能之心
一、持续学习:通过与动态环境的持续交互,智能体能够不断更新和丰富其知识结构。
二、闭环式学习:依托感知—决策—反馈的闭环机制,智能体能够在不确定和动态的真实
环境下持续修正和演进自身的世界模型与控制策略,从而具备自适应和终身学习的能力。
详见本课程第六章 – 具身强化学习

未来的发展方向:想象
www.zdjszx.com
具身智能之心
“想象”强调的是智能体在内部建构世界模型并进行预测的能力,通过“在脑中演练”
来减少现实环境的风险与试错成本。通过高保真仿真环境或在智能体内部构建的物理模
型,模拟可能的动作序列及其结果。
详见本课程第七章 - 具身世界模型(World Model)

未来的发展方向:协同
www.zdjszx.com
具身智能之心
“协同” 强调人与机器、机器与机器之间的分工与配合
一、人机协同,可通过语音、视觉手势、脑机接口等实现
二、多机协同,即不同形态、不同功能的智能体协同完成复杂作业

课程第一章:具身基础小结
www.zdjszx.com
具身智能之心
1 具身智能的概念
2 主流的任务类型
3 技术方案的演进
4 主流数据集介绍
5 未来的发展方向
定义、挑战、与传统AI区别、行业市场分析
6-DoF抓取位姿检测、灵巧操作、移动操作
规则驱动 -> 数据驱动(CNN\Transformer -> 多模态大模型)
Meta-World、RL-Bench、CALVIN、LIBERO、Open-X
感知、学习、想象、协同
在第二章里,我们将正式走进具身仿真的世界。在那里,大家会看到机器人如何在虚拟环境中学习和行动,也
会逐渐上手一些简单的代码实验,亲自体验“让机器人动起来”的过程
最后提醒大家�:在视频中,我还埋了不少面试经验的小彩蛋,绝对能在你未来的求职中帮上大忙!

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-f8542752 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第七章

第七章:具身强化学习
主  讲:Jerry
公众号:具身智能之心

主要内容
1 强化学习概述
2 SIMPLEVLA-RL 算法详解
3 PI-RL 算法详解
4 PI*-0.6 算法详解
5 代码实战

强化学习概述01

马尔可夫决策过程(MDP)
www.zdjszx.com
强化学习中的实体:智能体(Agent)和环境(Environment)
Reward �t :智能体在执行动作后,进入某个新环境状态下所获得的奖励
强化学习的目标:找到一个策略,让智能体根据当前观测到的环境状态�t和奖励反馈�t ,选择执行动作�t
图:强化学习中智能体与环境的交互过程

马尔可夫决策过程(MDP)
www.zdjszx.com
1. 智能体/环境(Agent/Env):机械臂、物理世界
4. 奖励(Reward)
4.1 单步奖励: ��=�(��,��,��+1),评估当前动作的“好坏”
4.2 累积奖励:R(�)= t=0 �−1�� ,评估一条T步长轨迹(episode/rollout/trajectory)的单步奖励累加
4.3 折扣奖励: R(�)= t=0 �−1�t�� ,衰减因子源自:未来的不确定性和时间价值
5. 轨迹(episode/rollout/trajectory)
3. 策略(Policy):��~��(∙|��),智能体在看到状态�t时可能执行的动作概率分布
2. 状态(State):图片、点云、关节角度

广义策略迭代(Generalized Policy Iteration,GPI)
www.zdjszx.com
图:GPI框架
几乎所有的强化学习算法的优化过程都可以被描述为 GPI!!!
1. 策略评估:给定策略��,如何评估��的价值函数��?
2. 策略提升:给定策略的价值函数��,如何优化提升策略��?
整体学习过程二者交替进行,最终收敛得到最优的�∗和��∗
RL 算法根据上述两个阶段中神经网络的定义方式可以分为三类:
1. Value-based: 只有价值网络Q,没有策略网络,�(�)=��𝑟𝑔��(�,�)
2. Policy-based:只有策略网络,没有价值网络(e.g. Policy Gradient...)
3. Actor-Critic:同时拥有价值网络和策略网络(e.g. PPO、A2C、SAC...)
对于VLA+RL而言,重点是对于policy gradient和PPO的理解!!!

策略梯度 Policy Gradient
www.zdjszx.com
策略梯度算法属于policy-based RL,通过梯度上升的方法,让策略参数 θ 朝着期望回报更高的方向更新
那么如何定义期望回报呢?就需要轨迹累积奖励这一概念:
假设一条轨迹有T个时间步,将轨迹展开得到:
总结:Policy-based RL的优化目标是最大化
策略梯度为:

价值函数与优势函数
www.zdjszx.com
一整条轨迹的累积折扣奖励
固有局限:用整体轨迹回报优化单步动作
解决办法:引入优势函数!
在某个状态�t下,执行某个动作�t,可以比执行其它的动作
“好了多少”。这里“好了多少”的差值就是“优势”!
状态价值函数��(��):从确定的状态�t出发,按照策
略执行时,未来能够获得的期望累积回报
动作价值函数��(��,��):从确定的状态(�t,��)出发,
按照策略执行时,未来能够获得的期望累积回报
二者的关系为:
“V是Q的期望”

PG -> Actor-Critic
www.zdjszx.com
TD Error:
Actor 优化目标:
Critic 优化目标:
单步更新,可简写为:
含义:当策略迭代到最优策略时, ��(�� ∗|��)=1,产出
最优动作的概率最大,因此优化目标趋于0
含义:基于价值函数�∅ �,计算某个状态(��,��)下动作优势,
如果优势比较高,就提高��(��|��)概率

Actor-Critic -> PPO
www.zdjszx.com
Actor-Critic局限性:
1. 梯度更新时,智能体都需要与环境进行交互,然后用采样得到的数据计算奖励值更新��(on-policy)
2. 神经网络�∅ �在训练收敛前,估计优势是有偏的

重要性采样
www.zdjszx.com
为了降低采样成本,提升训练效率,重要性采样算法如下:
1. 某次梯度更新完毕后,得到策略 ����
2. 用 ���� 和环境交互,得到一批回合数据。
3. 将这一批回合数据重复使用k次:即我们先把这批数据喂给 ����,更新得到 ����1;再把这批数据喂给
����1,更新得到 ����2;以此类推,做k次更新后,得到�� 。
4. 在这k次更新后,令 ����=��
5. 重复上面的过程,直到达到设定的停止条件为止。
权重系数
权重系数
假设��的输出数据分布为p(x), ����的输出数据分布为q(x)

Generalized Advantage Estimator (GAE)
www.zdjszx.com
TD Error:

PPO
www.zdjszx.com
在引入重要性采样解决采样效率问题,引入GAE解决单步优势的方差-偏差平衡问题后,优化目标变成了:
将��和����的分布相似性作为�(��)的约束:
PPO-Penalty:
PPO-Clip:

RL基础总结
www.zdjszx.com
概念 作用 / 定义 可能的局限性
MDP(马尔可夫决策过程)
定义强化学习问题的数学框架。给出
状态、动作、奖励、转移方式。
问题建模好后,所有RL算法都是
在 MDP 上求解最优策略 �� ∗
Policy Gradient(策略梯度)
基于 MDP 框架优化策略,优化目标
是使得轨迹期望回报最大化。
用整体轨迹回报优化单步动作
Actor-Critic(行动者-评论者)
在 Policy Gradient 基础上引入价值函
数和优势函数
采样成本高;训练效率低;Critic
是有偏估计
PPO(近端策略优化)
在Actor-Critic基础上引入重采样和
GAE技术,使用clipping 或 KL penalty
限制策略变化幅度。
稳定的主流Actor-Critic算法

RL Formulation for LLMs
www.zdjszx.com
State: 在 t 步时,状态由输入提示 prompt 和先前已生成的所有 token 共同组成:
Action: LLM 的动作生成对应于对应于从词表 V 中选择下一个 token,在每个时间步,策略会输出一个定义在全
部 token 上的概率分布,并通过随机采样的方式选取得到当前动作:
Reward: 在规则式评估设置中,环境通常基于生成结果是否正确给予二元奖励。而在使用学习式奖励模型或人
类反馈机制的场景中,奖励则可以是连续值,用于衡量回答的有用性、无害性或任务一致性等属性
Rollout: 给定输入提示 prompt​,LLM 通过自回归方式逐步生成完整的语句序列

RL Formulation for VLAs
www.zdjszx.com
State: 状态由多模态观测组成,包括视觉输入(如 RGB 图像、深度图或点云)、本体感知信息(如关节角度、
末端执行器位姿),以及任务相关的语言指令:
Action: 机器人行动空间的控制指令,通常以末端执行器的增量关节角目标表示。大多数 VLA 策略通过连续扩
散式动作专家或离散化的动作 tokenizer 来生成动作:
Reward: 环境表示机器人所处的真实物理世界或仿真系统。环境根据当前状态与动作执行物理动态更新,并返
回下一时刻的状态和奖励信号,奖励信号分为过程奖励和结果奖励:
Rollout: VLA 通过与环境的迭代交互生成机器人执行轨迹:

RL Fine-tuning for VLAs
www.zdjszx.com
维度 SFT(监督微调) RL Fine-Tuning(强化学习微调)
训练目标 最小化监督误差(e.g. L2 / MSE) 最大化累积奖励回报
对行为的本质理解 模仿复现 学“这样做成功率更高” → 优化行动
能否纠正偏差 不能,一旦偏离分布就失败 能纠偏,从 suboptimal 状态恢复
能否探索新的策略 无探索能力 能探索多种解决方案(提升泛化性)
泛化能力 弱,受限于数据分布 强,可自主探索
训练稳定性 稳定,可控 训练难度高
策略表现上限 受示范质量上限限制 不受示范限制,可超过人类示范
在 VLA 中的位置 策略微调阶段 后训练-性能提升阶段
Note: 在 VLA 中所提及的 RL 主流都是online RL,即模型需要与环境交互,根据奖励优化策略
VLA训练阶段:Internet-scale Pre-training → Embodied Pretraining → SFT → Online RL Fine-tuning → 部署
表:SFT vs. RL

SimpleVLA-RL 算法详解02
https://github.com/PRIME-RL/SimpleVLA-RL

Overview
www.zdjszx.com

模型架构
www.zdjszx.com
图:SimpleVLA-RL概述
VLA after SFT

Rollout

奖励建模
二值奖励函数:仅基于任务是否成功完成来赋予轨迹级别的奖励:成功则记为 1,失败则记为 0。
当 VLA 模型顺利完成任务时,整条轨迹都会得到奖励 1;若任务失败,则整条轨迹得到奖励 0。在
进行梯度计算时,这一轨迹级奖励会被均匀地传播至轨迹中的所有动作 token。因此,成功轨迹中的
所有 token 都将获得奖励 1,而失败轨迹中的所有 token 的奖励均为 0。
举例类比:老板发年终奖

优化算法:GRPO
www.zdjszx.com
图:PPO与GRPO示意图

损失函数
www.zdjszx.com
��:当前策略(网络参数为�)
�old:参考前策略(更新前的策略或基线策略)
�:数据集中用户的问题指令
�<�:输出序列中前t-1个token
��:优势函数
where:

GRPO的关键改动
www.zdjszx.com
1. 动态采样:过滤掉所有轨迹全部成功或全部失败的组,仅保留包含“混合结果”的组(即组内同时存在成功
和失败的轨迹),采样会持续进行,直到整个 batch 只包含具有混合结果的组
2. 上界裁剪:作者将 GRPO 训练目标中的裁剪范围从 [0.8, 1.2] 调整为 [0.8, 1.28],增强模型的探索能力
3. 采样温度:为了使 VLA 模型在 rollout 阶段生成更具多样性的轨迹,作者将采样温度从 1.0 提升到 1.6

实验结果 - LIBERO
具身智能之心
www.zdjszx.com
表:在 LIBERO 基准上的评估结果
表:在 LIBERO 基准上单轨迹与完整轨迹 SFT 的比较

实验结果 - RoboTwin1.0
具身智能之心
www.zdjszx.com
表:在 RoboTwin1.0 基准上的评估结果
RoboTwin 基准 Github 链接:
https://robotwin-platform.github.io/

实验结果 - RoboTwin2.0
www.zdjszx.com
表:在 RoboTwin2.0 基准上不同步长任务的评估结果

实验结果 - 真机
www.zdjszx.com
表:Sim-to-Real 实验结果
消融实验:初始模型能力对 SimpleVLA-RL 性能的影响结果

实验结果 – 行为涌现
www.zdjszx.com
图:SimpleVLA-RL在RoboTwin2.0任务中通过强化学习涌现出新的推动行为

πRL 算法详解03
https://arxiv.org/pdf/2510.25889

Overview
www.zdjszx.com

问题建模
www.zdjszx.com
训练阶段:
推理阶段(前向欧拉积分):
线性插值加噪:
1. 马尔可夫决策过程(MDP):
策略梯度
真值噪声:
2. 流匹配过程(Flow Matching):
Note:对于Flow-based VLAs而言,动作是通过数值积分
得到的连续变换,无法精确计算 action log-likelihood

算法框架
www.zdjszx.com
图:两种用于πRL的优化方法,Flow-Noise和Flow-SDE

Flow-Noise & Flow-SDE
www.zdjszx.com
图:流匹配中噪声注入方式的示意说明
在每一个去噪步上,加一个由小网络输出的高斯噪声,将流匹配的去噪过程建模为离散的 MDP 随机过程
确定性更新:
符合高斯分布的随机更新:
整条轨迹的联合概率分布
Reference: https://arxiv.org/pdf/2505.22094

算法框架
www.zdjszx.com
图:两种用于πRL的优化方法,Flow-Noise和Flow-SDE

Critic
www.zdjszx.com
图:两种Critic的设置示意说明

实验结果
www.zdjszx.com
表:在 LIBERO 基准上的评估结果,以成功率(%)作为评价指标

实验结果
www.zdjszx.com
表:π0 和 π0.5 在 SIMPLER 基准上的评测结果
表:在 ManiSkill 的 MultiTask 设置下的模型评估结果

消融实验 – RL Algorithm
www.zdjszx.com
表:在 LIBERO 基准上对 PPO、GRPO 与 Flow-SDE 的比较

消融实验 - Critic Design
www.zdjszx.com
图:在 LIBERO-Long 基准上对 Flow-SDE π0 的 critic 结构与插入位置进行消融实验
结论:1. Critic ���� 接在 VLM 之后能够带来最佳性能; 2. 四层 MLP 较单层 MLP 展现出更强的回归能力

消融实验 – 超参数
www.zdjszx.com
表:在 LIBERO-Spatial 上对 Flow-SDE 的超参数进行消融实验

π*0.6 算法详解04
https://pi.website/blog/pistar06

Demo视频
www.zdjszx.com

网络结构 π0
具身智能之心
一、大型的VLM 二、小型的动作专家
预训练
混合数据集
混合专家

网络结构 π0.5
https://arxiv.org/pdf/2504.16054

网络结构 π0.6
https://website.pi-asset.com/pi06star/PI06_model_card.pdf
图:π0.6 网络结构 (发布于2025.11.17)

网络结构 π*0.6
www.zdjszx.com
图:对于每个任务,作者部署模型以收集自主执行的轨迹,同时获取在线的人类纠正数据。随后,作者在这些
在线数据上对价值函数进行微调。基于更新后的优势估计进一步微调VLA,则能够反过来改进策略行为。

RECAP: RL with Experience and Corrections via Advantage-conditioned Policies
3. 优势指示器把优势函数的输出转化为离散的文
本格式,加到 VLA 的 prefix 输入中
2. 价值函数网络与VLA主干结构一致!只不过
换了个更小的Gemma骨干
1. VLA主干:同PI0.6

在线人工干预
www.zdjszx.com
(1) Autonomous Rollouts(自主执行)
机器人遵循当前策略独立完成整个episode,系统完整记录动作、观测和奖励。
这部分数据反映当前策略的真实失败模式。
(2) Expert-Monitored Rollouts (人工纠正)
当模型出现重大错误或探索困难时,人类专家
可实时介入纠正
在对任务进行SFT微调后,会得到初始策略�� 0,这份策略用于开始收集新一轮的数据
人工纠正的作用并不是提供高质量的示教和
完美监督,而是纠错 + 引导探索
视频来自:https://rac-scaling-robot.github.io/
注:视频并非来自PI0.6

Advantage Indicator
1. 即时奖励的计算:
2. 轨迹从 t 开始的累积奖励计算:
3. 价值函数��ref的预测:
4. 优势函数的计算:
最终优势指示器True/False的结果以文本的形式(e.g.
“Advantage: positive/negative”)输入给VLA prefix
6. 人类干预下的优势指示器的计算:
�� = True (e.g. positive) if human corrections
5. 优势指示器的计算:

损失函数
损失函数由两部分组成:1. 分布式价值函数损失;2. 基于优势条件的策略提取损失;
1. 交叉熵回归
2. 基 于 优 势 条 件 的
策略提取损失

算法流程图
www.zdjszx.com
公式1:
公式3:

实验任务
www.zdjszx.com
任务示意图:研究实验中包含多种任务类型,包括三种不同的洗衣任务变体、纸箱组装任务,以及使用意式
咖啡机制作咖啡饮品的任务。

实验结果 – 吞吐量
www.zdjszx.com
图:吞吐量:不同任务上的每小时成功完成的任务数量,包括:洗衣(简单版与多样版)、制作咖啡、以及
纸箱组装。误差棒表示标准误差,这个指标同时衡量了成功率和执行速度。在所有场景中,将 RECAP 应用
于 π0.6 都带来了显著的吞吐量提升。特别是在洗衣任务(多样版)和咖啡制作任务中,RECAP 的影响最大,
使得每小时成功完成的任务数量提高了一倍以上。

实验结果 – 成功率
www.zdjszx.com
图:各任务的绝对成功率,并附带标准误差。RECAP 的每一个阶段都能提升任务性能,其中具有挑战性的
多样化洗衣任务和浓缩咖啡制作任务的提升幅度最大,成功率显著提高,相当于将失败率减少了超过 2 倍。
对于纸箱组装任务,RECAP 使得所有子任务的成功率更加稳定且整体最高。

实验结果 – 迭代
www.zdjszx.com
图:多次迭代后的吞吐量提升:随着 RECAP 迭代
次数的增加,这两个任务的吞吐量都得到了显著提
升。其中,纸箱组装任务在最初阶段的吞吐量会出
现一次下降,但随后又获得了大幅度的提升。
图:多次迭代后的成功率提升。在多轮 RECAP 迭
代中,洗衣任务的成功率会非常快速地达到最高水
平(但其吞吐量仍会继续提升,如左图所示);而
纸箱组装任务的成功率则会持续不断地提升。

实验结果 – 迭代
www.zdjszx.com
图 : 不 同 策 略 提 取 方 法 的 对 比 : 在 洗 衣 任 务 中 , 将
RECAP 应用于 π*_0.6 的方法,其吞吐量显著高于 AWR
和 PPO,是目前表现最好的策略提取方式。
图:失败模式的消除:作者将 RECAP 应用于一个
洗衣任务的变体:任务中只有一个物品,但成功判
定标准非常严格。在这种更苛刻的评判条件下,
RECAP 尤其擅长消除那些在严格标准下会被判定
为失败的行为模式。

代码实战05

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-02ee6119 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第五章

第五章:力触觉VLA模型
主  讲:Jerry
公众号:具身智能之心

主要内容
1 力/触觉VLA方法概述
2 FORCEVLA 算法详解
3 VTLA 算法详解
4 VLA-TOUCH 算法详解
5 VLA-TOUCH 代码实战

力/触觉VLA方法概述01

传统 VLA 回顾
www.zdjszx.com
VLA 模型让机器人能“看”和“理解语言”,能完成:Pick-Place、Open-Drawer等任务

传统 VLA 的局限:机器人“看得懂但不会用力”
www.zdjszx.com
视觉信息能告诉我们物体的形状、颜色、位置,
但它无法捕捉那些隐含的物理属性—比如接触、
摩擦、物体弹性、柔软度等
1)插入插头 2)插入插头
3)擦白板 4)按压旋钮
安全性的问题也很重要!每次卡死其实都是对硬件系统的一次伤害,很有可能造成机械臂的彻底损坏

接触丰富型任务 – Contact Rich Tasks
www.zdjszx.com
图:(a) 插入 USB、(b) 挤压瓶盖、(c) 插入插头、(d) 削黄瓜、(e) 擦拭板面
机器人在执行任务的过程中,会和环境产生持续、复杂的物理接触。这些任务不仅仅需要视觉去判断位置,
还需要通过力觉、触觉去感知碰撞、滑动、摩擦甚至柔软度。

人类的多模态感知
www.zdjszx.com
人类的五官感知
模态(Modality)是德国理学家赫尔姆霍茨提出的一种
生物学概念,即生物凭借感知器官与经验来接收信息的
通道,如人类有视觉、听觉、触觉、味觉和嗅觉模态

机器人的多模态感知
www.zdjszx.com
*触觉传感器 GelSight
触觉传感器 DM-Tac W
如果相机是机器人眼睛,那触觉与力觉就是手的知觉
力传感器 → 反映受力与扭矩
触觉传感器作用:
• 判断是否接触、接触位置
• 控制抓取力度
• 检测滑动 / 摩擦变化
有触觉传感器需求的话首选GelSight!

力触数据形式
www.zdjszx.com
timestamp, Fx, Fy, Fz, Tx, Ty, Tz
0.000, 1.24, -0.31, 9.81, 0.02, -0.01, 0.00
0.005, 1.30, -0.28, 9.75, 0.02, -0.01, 0.00
...
文件格式:通常用numpy文件保存
触觉传感器(如 GelSight、DIGIT等)通常会把接触信息转化为视觉图像
• 当物体接触传感器表面时,柔性硅胶或弹性膜会发生形变;
• 传感器内部的摄像头与照明系统捕捉这些形变;
• 结果输出就是一张 RGB 图像,每个像素的颜色和形变深度有关。
文件格式:通常用RGB图片 .png (H, W, 3)保存

模态融合
www.zdjszx.com
早期(数据层)融合 中期(特征层)融合 晚期(决策层)融合
� = �(𝑐��𝑛(𝐼�1, 𝐼�2))
在输入层就把不同模态的数据直接
合并
Encoder
Modality A Modality B Modality A Modality B
Encoder Encoder
Attention
� = �(𝑐��𝑛(𝐼�1, 𝐼�2))
各模态先各自编码出特征,再在中
间层通过注意力机制进行融合
Modality A Modality B
Encoder Encoder
下游预测网络
投票、加权平均
各模态单独预测,再融合所有的
预测结果

多模态融合的代码讲解
www.zdjszx.com
# =========================================================
# 1) 早期(数据层)融合:先在输入层 concat,再进一个共享编码器
#    适合模态同尺度/易对齐的情况(如对齐后的图像通道)
# =========================================================
class EarlyFusionNet(nn.Module):
def __init__(self, a_in, b_in, hidden=128, n_classes=2):
super().__init__()
self.shared_encoder = TinyEncoder(a_in + b_in, hidden)
self.head = nn.Linear(hidden, n_classes)
def forward(self, xa, xb):
x = torch.cat([xa, xb], dim=-1)     # [B, a_in+b_in]
z = self.shared_encoder(x)          # [B, hidden]
logits = self.head(z)
return logits
# ---------- 简单的编码器 ----------
# 真实项目里把它们替换成 CNN/ViT等
class TinyEncoder(nn.Module):
def __init__(self, in_dim, out_dim=128):
super().__init__()
self.net = nn.Sequential(
nn.Linear(in_dim, 256), nn.ReLU(),
nn.Linear(256, out_dim)
)
def forward(self, x):         # x: [B, in_dim]
return self.net(x)        # -> [B, out_dim]

多模态融合的代码讲解
www.zdjszx.com
# =================================================
# 2) 中期(特征层)融合 + 注意力:
#    各模态独立编码,再在中层做注意力加权
#    这里用“可学习query,对{ha, hb}做 Softmax 权重”的超轻实现
# =================================================
class MidFusionAttentionNet(nn.Module):
def __init__(self, a_in, b_in, hidden=128, n_classes=2):
super().__init__()
self.enc_a = TinyEncoder(a_in, hidden)
self.enc_b = TinyEncoder(b_in, hidden)
self.query = nn.Parameter(torch.randn(hidden))   # 可学习查询向量
self.head  = nn.Linear(hidden, n_classes)
def forward(self, xa, xb):
# 各模态独立编码
ha = self.enc_a(xa)              # [B, H]
hb = self.enc_b(xb)              # [B, H]
H  = torch.stack([ha, hb], dim=1)# [B, 2, H]
# 注意力权重:w_i ∝ q·h_i
logits = torch.einsum('h,bkh->bk', self.query, H)  # [B, 2]
alpha  = F.softmax(logits, dim=1)                  # [B, 2]
# 融合
fused = (alpha[:, 0:1] * ha) + (alpha[:, 1:2] * hb) # [B, H]
return self.head(fused)

多模态融合的代码讲解
www.zdjszx.com
# ===============================================
# 3) 晚期(决策层)融合:各模态各自做预测;
最后按可学习 α 加权平均概率
# ===============================================
class LateFusionEnsemble(nn.Module):
def __init__(self, a_in, b_in, hidden=128, n_classes=2):
super().__init__()
self.clf_a = nn.Sequential(TinyEncoder(a_in, hidden),
nn.Linear(hidden, n_classes))
self.clf_b = nn.Sequential(TinyEncoder(b_in, hidden),
nn.Linear(hidden, n_classes))
# 可学习权重 α ∈ (0,1),sigmoid(0)=0.5 → 初始等权
self.alpha_logit = nn.Parameter(torch.zeros(1))
def forward(self, xa, xb):
logit_a = self.clf_a(xa)                 # [B, C]
logit_b = self.clf_b(xb)                 # [B, C]
pa = F.softmax(logit_a, dim=-1)          # [B, C]
pb = F.softmax(logit_b, dim=-1)          # [B, C]
alpha = torch.sigmoid(self.alpha_logit)  # 标量 α
p = alpha * pa + (1 - alpha) * pb        # 概率加权平均
# 返回对数概率(等价于 logits 用于 NLLLoss),也可
直接返回 p 给 CrossEntropy 前再取 log
return torch.log(torch.clamp(p, min=1e-8))

从 VLA 到力/触觉 VLA 的演化
www.zdjszx.com
本章核心:如何有效地把力/触觉数据加入到VLA架构训练中?

ForceVLA 算法详解02
https://sites.google.com/view/forcevla2025

Demo视频
www.zdjszx.com

研究动机
www.zdjszx.com

背景知识:什么是混合专家模型(MoE)?
www.zdjszx.com
混合专家是一种模型,一种基于 Transformer 架构的模型,主要由两部分组成:
Ø 专家层(Experts):替代了 Transformer 模型中的前馈网络 (FFN) 层,每个专家本身
是一个独立的神经网络,通常是MLP,但也可以是更复杂的网络
Ø 门控网络(GateNet/Router):可学习的参数,决定哪些 token 被发送到哪个专家

背景知识:为什么需要混合专家模型(MoE)?
www.zdjszx.com
核心思想:术业有专攻!
多个“特长生” =  全能天才
1. 混合专家模型在训练过程中通过门控模型实现“因材施教”,进而在推理过程中实现
专家模型之间的“博采众长”
2. 模型推理时只激活或利用了少数专家模型,而其他专家模型保持不活跃状态,形成了
“稀疏”结构。这种稀疏性不仅在减少推理计算的负担,还提高了模型的效率和性能
局限性:专家塌陷,训练中可能只有少数专家被频繁选中;内存占用更高

1) 定义专家MLP
2) 定义门控网络,选取Top-k最优秀的专家
3) 混合加权专家输出的结果

模型架构
www.zdjszx.com

模型细节
www.zdjszx.com

实验平台
具身智能之心
www.zdjszx.com
�� = {�� �, �� h, ��, ��}
�� = {���, ���, ���,���, ���, ���}
�� = {�, �, �, �, �, �, �} 本体状态
TCP pose:
在机器人末端(TCP)上施加的外部力(矩)
欧拉角位置 夹爪宽度
力 力矩
注:TCP (Tool Center Point):指工具中心点,即机器人末端执行器(如机械爪或工具)上的参考点
双视角的RGB图片

数据采集
www.zdjszx.com
图:数据采集系统:系统由一台配备腕部摄像头和固定第三人称视角摄像头的机械臂组成,用于从多角度
捕捉视觉信息。操作员佩戴 Quest 3 VR头显并使用手持控制器,以远程示教的方式控制机械臂的运动

测试任务
具身智能之心
www.zdjszx.com
图:评估中使用的任务概览:(a) 插入 USB、(b) 挤压瓶盖、(c) 插入插头、(d) 削黄瓜、(e) 擦拭板面。这些
任务涵盖了多样的接触动力学与操作技能,从精确的插入操作到通过工具进行的表面交互

实验结果
具身智能之心
www.zdjszx.com
图:不同方法在主要任务上的成功率对比。在五个高接触复杂任务中,ForceVLA 的表现显著优于所有基
线方法,展现出其在处理接触动力学和精细操作方面的卓越能力

实验结果
具身智能之心
www.zdjszx.com
表:多任务联合训练成功率
表:削黄瓜任务的表现 两个评估的关键指标:
1. 平均单次削皮长度:14.12 cm(↑)
2. 所需削皮次数:仅需 7 次(↓)
ForceVLA 能够以更少的动作实现更高质量的操作,
体现了其在接触丰富任务中的稳定性与精确性
ForceVLA 展现出显著优越的多任务
学习能力,平均成功率达到67.5%,
为所有模型中最高

实验结果:泛化能力
www.zdjszx.com
图:泛化实验:(a–b) 不同的物体几何
形状;(c) 插座高度的变化;(d) 视觉部
分遮挡;(e) 插座不稳定条件。这些场
景用于评估模型在多种物理与感知扰动
下的鲁棒性与泛化能力
表:不同模型在各实验条件下的
成功率(%)。每列中的最高数
值以粗体标出,次高数值以下划
线标出

实验结果:混合专家效果分析
www.zdjszx.com
不同任务完成比例的专家负载

消融实验
具身智能之心
www.zdjszx.com
表:针对力反馈融合机制的有效性,作者进行了系统的消融实验
早期融合方法:在VLM之前注入力觉数据
将力觉特征与VLM输出进行拼接的基线方案
基线 Pi0
结论:
ü 力觉信息应在 VLM 之后引入,以保持预训练视觉-语义表示的完整性
ü 采用复杂的融合机制(如 FVLMoE)对于充分利用力觉信息、有效引导高接触复杂操
作行为至关重要

ForceVLA 总结
具身智能之心
www.zdjszx.com
1. 网络结构的重点在于对混合专家MoE的理解:
维度 特征融合(Feature Fusion) 混合专家(MoE)
融合方式 拼接concat、注意力attention 由门控网络自适应决定激活哪些专家
计算开销 通常所有通道都被激活 稀疏激活,仅计算部分专家(提高效率)
参数共享 多模态特征可能共享部分 encoder 各专家参数独立,学习不同模式或子任务
MoE 可以被看作是一种动态、稀疏、任务自适应的复杂特征融合机制
2. ForceVLA的核心思路:
模型将力信息编码成特征,与视觉语义特征表示融合后,共同指导动作生成
【科研经验分享】:对于这一章节力/触觉-VLA模型的学习,我们重点关注特征融合的方式就可以了,其余
VLM/动作专家模块等设计几乎都是参考已有的基础VLA模型

VTLA 算法详解03
https://sites.google.com/view/vtla

Demo视频
www.zdjszx.com
VTLA 在仿真环境中的插入任务的表现 VTLA 在真实环境中的插入任务的表现

VTLA 概览
www.zdjszx.com
图:VTLA 模型通过融合视觉、触觉和语言输入,从经过领域随机化的仿真数据中学习机器人操作策略,
从而使其能够在现实世界中执行多种“插销(peg-in-hole)”类操作任务

仿真数据集
www.zdjszx.com
图:VTLA 的数据采集流程与示例
领域随机化结果插销装配

网络结构
www.zdjszx.com
阶段1:通过视觉引导的
时间增强方法,从仿真
数据中构建指令数据集,
并使用 NTP 损失函数对
VTLA 模型进行优化
阶段2:引入 DPO作为类
似回归的监督信号,用
于 弥 合 视 觉 语 言 模 型
(VLM)训练与机器人
连续控制之间的差距

技术细节1:视觉引导的时序增强编码 VGTE
www.zdjszx.com
动机:插销任务中,触觉信号反映了插入过程的“动态反馈”,而视觉信号提供了“全局位姿信息”。如果
模型不能在时间和模态之间建立有效对齐,就难以正确预测动作。
模态 编码机制 在序列中位置 功能作用
触觉 ViT + Temporal Fusion 前部输入 提供接触细节与动态反馈
视觉 Qwen2-VL encoder 靠近动作预测端 提供全局引导与定位信息
语言 Text tokenizer 贯穿全程 提供任务语义与指令约束
ü 视觉引导:让视觉模态在时间与语义上引领推理过程
--- 先输入触觉 token,再输入视觉 token,让视觉信号靠近动作预测端
ü 时序增强:让 VLM 感知到触觉随时间演化的动态过程
--- 1. 将触觉帧序列编码为“伪图像”表示;2.使用 ViT 提取每帧的时序感知特征;3. 时间融合
通过视觉引导与时序增强,VTLA 实现了token 级的多模态对齐

技术细节2:Supervised Fine-Tuning
www.zdjszx.com
第一阶段VTLA的训练和OpenVLA一样,自回归式
next token prediction!
ü 触觉与视觉观测首先分别经过一个预训练的视觉编码器和模态适配器进行处理,以生成触觉与视觉 token
ü 任务的文本指令被分词器 tokenizer 编码为文本 token
ü 这些生成的触觉、视觉和文本 token 会共同输入到 LLM 中,用于预测机器人的动作

技术细节3:Direct Preference Optimization
www.zdjszx.com
Step1:知识学习,在大规模互联网语料库上预训练,目标让模型拥有输出和续写的功能
Step2:指令微调,在指令数据上进行微调,一般使用Lora等节省显存的方式,目标让模
型可以听懂人类指令并进行回答
Step3:偏好学习,RLHF或DPO,在人类偏好数据集上进行微调,目标让模型的输出更
符合人类偏好,输出人类喜欢的表达方式,好比高情商的人说话让人舒服
第一步:学习海量的通识知识;第二步,学习少量的人类专业知识;第三步则几乎不
学知识,只学人类的表达方式
LLM的训练往往分为三个阶段:

www.zdjszx.com
符号解释:
1. � : sigmoid 函数
2. � : 超参数 0.1 ~ 0.5
3. y�h���� : 某条偏好数据中‘好’的回答
4. yre������ : 某条偏好数据中‘差’的回答
5. ��(y�h���� �) : 给定输入x, 当前模型生成‘好’的回答的概率
6. �ref y�������� �  : 给定输入x, 原始模型生成‘差’的回答的概率
刚开始训练时,当前模型��和原始模型�ref都是同一个模型,只不过在训练过程中�ref不会更新权重
技术细节3:Direct Preference Optimization

www.zdjszx.com
目标:最大化左右的差值
左:当前模型生成‘好’的回答的概率 – 原始模型生成‘好’的回答的概率
右:当前模型生成‘差’的回答的概率 – 原始模型生成‘差’的回答的概率
意味着:
1. 左边变大,右边变小:生成‘好’的回答概率提升,生成‘差’的回答概率下降
2. 左边变小,右边更小:生成‘好’的回答概率下降,生成‘差’的回答下降的更多
3. 左边更大,右边变大:生成‘好’的回答概率提升的更多,生成‘差’的回答概率提升
原公式可简化为:
[𝑐���(y�h���� �)  − 𝑐��ref(y�h���� �)]  - [𝑐��� y�������� �   − 𝑐��ref y�������� � ]
左 右
迫使模型倾向于输出
‘好’的回答
技术细节3:Direct Preference Optimization

VTLA中的DPO
www.zdjszx.com
阶段1:通过视觉引导的
时间增强方法,从仿真
数据中构建指令数据集,
并使用 NTP 损失函数对
VTLA 模型进行优化
阶段2:引入 DPO作为类
似回归的监督信号,用
于 弥 合 视 觉 语 言 模 型
(VLM)训练与机器人
连续控制之间的差距

www.zdjszx.com
实验设置

实验:基线模型对比
www.zdjszx.com
VTLA vs. VLA VTLA vs. TLA

实验:弱光照条件下的泛化能力
www.zdjszx.com
在弱光照条件下 VTLA 与 VLA 的性能对比

仿真实验结果
具身智能之心
www.zdjszx.com
表1:不同方法的性能对比
表2:方形插销不同间隙条件下的性能对比
表3:不同方法在间隙为 0.6 mm 的插销任务上的性能对比
任务评估指标
1. GCR: 目标收敛率
2. L1 x/y/z: 预测动作与真实标签的平均
绝对误差
3. 成功率 & 平均尝试步数

真机实验结果
www.zdjszx.com
表4:基于不同间隙的方形插销任务结果
表5:间隙为 0.6 mm的不同插销的插入任务
表6:间隙为 0.6 mm的不同模型的实验结果

实验快照
www.zdjszx.com

VTLA总结
www.zdjszx.com

VLA-Touch 算法详解04
https://github.com/jxbi1010/VLA-Touch/

VLA-Touch 概览
www.zdjszx.com
图:VLA-Touch 在规划与操作两个层面引入力觉反馈,实现了双层触觉感知:1)规划阶段:触觉-语言模
型 Octopi 会将连续的触觉转化为语言描述​,作为额外的语义信息,反馈给 VLM 以更新或修正操作指令。
2)控制阶段:插值策略接收触觉原始信号对动作进行细化修正

算法逻辑

Interpolant Controller
www.zdjszx.com
VLA 策略本身已经捕获了目标行为的大部分特征,但缺乏触觉信息带来的精细调整
作者基于一篇已有的工作: Bridger 模型,利用随机插值将 VLA 的输出与触觉信号结合,实现连续、
平滑的策略细化
Bridger 通过一个连续时间随机插值过程定义从源策略 π0 到目标策略 π1 的映射:
该过程的前向随机微分方程(SDE)为:
其中插值函数
z为标准的高斯噪声
注:大家如果对随机微分方程这些不太感兴趣的话,也可以不求甚解一些,我们只需了解到插值模型利用
触觉感知对基线 VLA 进行优化。传统的 VLA 模型作为源策略,而目标策略则是包含触觉反馈的专家策略,
专门用于处理接触密集型操作任务。

Bridger vs. Flow Matching
www.zdjszx.com
对比项 传统 Flow Matching Bridger
起始分布 p_0 标准高斯噪声 预训练 RDT 的输出
目标分布 p_1 专家的示教动作 融合触觉反馈的专家动作
路径建模
线性插值
x_t = (1-t)*x_0 + t*x_1
随机插值
a_t = I(t,a_0,a_1,x) + �z
过程类型 常微分方程 ODE 随机微分方程(SDE)
核心动机 从纯噪声生成样本 从已有策略优化样本
流匹配目标是通过神经网络学习一个连续的速度场,使得沿着该流场积分后,可以将初始分布 � 0(通常是
高斯)平滑地变换为目标分布 � 1(专家示教数据分布)
Bridger 可以被视为一种广义流匹配框架,将高斯初始分布替换为预训练策略的动作分布,将生成问题转换
成了迭代优化问题,不从“完全随机”出发,而是从一个“已经半懂怎么做”的策略开始学习

控制器训练与推理
www.zdjszx.com
在训练阶段,作者将触觉图像 �� � 输入基于 OpenCV 库的标记追踪算法,以提取低维触觉状态 ��
同时,将 RGB 图像 �� 输入预训练的 DinoV2 模型,以获得视觉特征嵌入 �� �​,随后,将其与机器人的本体
感知状态 �� � 进行拼接,形成插值控制器(interpolant controller)的输入观测:
其中:
插值控制器��被训练以生成精化后的动作片段 ​,并通过最小化专家动作的均方误差(MSE)损失来优化:
在推理阶段,VLA 模型生成的 64 步动作序列中,前 48 步用于动作优化。当截断的动作序列被优化并执
行完毕后,VLA 模型会根据最新观测重新生成新的动作序列。插值控制器(Interpolant Controller)以最
高 8 Hz 的频率更新观测并执行。

实验任务流程
www.zdjszx.com
每个实验任务包含两个阶段:规划阶段:通过触觉感知推断接触属性(如力、粗糙度、硬度),以实现触
觉驱动的任务规划。操作阶段:在接触密集的操作过程中,利用触觉反馈对动作进行细化与修正。

数据采集与训练
www.zdjszx.com
数据采集(Data Collection)
针对三个评估任务,作者通过人工示教的方式采集了数据集:
• Cup 任务:Pick(40 段)、Place(60 段),共约 8 分钟数据;
• Wipe 任务:Pick(40 段)、Wipe(60 段),共约 15 分钟数据;
• Peel 任务:Pick(60 段)、Peel(120 段),共约 30 分钟数据。
构建 DVLA 数据
1. RDT 预对齐阶段:首先在无关的 Franka 数据上微调 RDT 模型(共 10 万步,约 80 小时),以对齐动作空间2.
VLA 微调阶段:随后在作者自采的数据集上,仅使用视觉模态(不含触觉)对VLA 模型进行微调(单张 RTX
4090 GPU )。每个任务训练 2 万步(约 16 小时)
3. 使用微调后的 VLA 模型在数据集上进行推理,预测动作块,并结合触觉输入,构建用于插值控制器学习的数
据集 DVLA
传感器信息以 10 Hz 频率采集,包括:
• 两个摄像头的图像;
• Gelsight 触觉图像;
• 机器人的本体状态
(末端执行器位姿与夹爪状态)
训练样本集合: n = 2, Ta = 64

实验结果-任务规划
www.zdjszx.com
A:来自三个任务的原始触觉图像,这些任务分别需要关于力、表面粗糙度和硬度的反馈
B:由触觉语言模型(Octopi)生成的相应触觉语言描述,以及 GPT-4o 的响应结果
C:在三种条件下的任务规划结果:1 无触觉输入的 GPT-4o;2 输入原始触觉图像的 GPT-4o;3 输入触
觉语言描述的 GPT-4o。每种条件均进行 20 次试验评估

实验结果-操作执行
www.zdjszx.com
实验任务:1)Cup 拿杯子; 2)Wipe 擦拭; 3)Peel 芒果削皮
实验结果表明,触觉反馈能显著提升机器人在接触密集型操作任务中的表现。基于插值的扩散控制器能更
好地捕捉演示数据的多模态特性,从而在性能上优于简单的残差控制方法和基础的 VLA 策略(RDT)
表:不同任务的操作执行表现
图:芒果的削皮结果

实验结果-双层触觉反馈
www.zdjszx.com
表:交替式规划与操作评估结果
任务 去除规划层触觉 去除控制层触觉
杯子 (Cup) ↓44% ↓33%
擦拭 (Wipe) ↓58% ↓58%
剥皮 (Peel) ↓14% ↓43%
结论
ü 触觉反馈(规划层 + 控制层) 对任务性能至关重要
ü 去除任意一层都会导致显著的性能下降
结果分析
• 规划层触觉反馈,帮助模型进行高层决策:
Ø 区分空杯与满杯;
Ø 选择更光滑的海绵以提升擦拭效果
• 控制层触觉反馈,提供接触相关信息:
Ø 调节施力与压力分布;
Ø 保持稳定接触;
Ø 避免过早松开。
• 两个层次的触觉反馈缺一不可
Ø 缺少规划层触觉 → 易出现错误目标选择;
Ø 缺少控制层触觉 → 易出现抓取失败或接触不稳

消融实验-多模态反馈对 Interpolant 控制器性能的关键作用
具身智能之心
www.zdjszx.com
Feedback Type Cup Placement Wiping Peeling
Full (Vision + Touch) 100% 100% 100%
w/o Touch ↓ 50% ↓ 42% ↓ 50%
w/o Vision ↓ 30% ↓ 33% ↓ 50%
Key Findings:
ü 触觉与视觉反馈缺一不可
ü 触觉反馈:在接触密集型操作(Wiping / Peeling)中至关重要
ü 视觉反馈:在空间定位与抓取规划(Cup Placement)中不可或缺
ü 多模态反馈协同 → 显著提升操作稳定性与成功率
移除触觉反馈 → 无法感知接触力、摩擦系数、物体表面特征,工具与物体交互失真
移除视觉反馈 → 缺乏空间定位信息,抓取位置偏差

全局VLM Prompt初始化
www.zdjszx.com
你是一名在机器人任务规划与交互推理方面高度熟练的机器人,擅长通过规划动作来获取未知信息,以便
进行推理和决策,并能将复杂、长期的任务分解为一系列基本的原子动作。作为一个机器人,你拥有一个
带夹爪(gripper)的机械臂。夹爪上安装有触觉传感器,可用于分类物体的物理属性(如硬度、粗糙度、
重量等)。你的任务是规划一系列动作步骤,通过执行这些动作来获取信息并完成任务 ......

Cup任务触觉反馈Prompt
www.zdjszx.com

总结与展望
www.zdjszx.com

VLA-Touch 代码实战05

力/触觉VLA小结06

课程第五章:力触觉VLA小结
www.zdjszx.com
具身智能之心
1 力/触觉VLA方法概述
2 FORCE-VLA算法详解
3 VTLA算法详解
4 VLA-TOUCH算法详解
5 VLA-TOUCH代码实战
传统VLA局限,接触密集型任务,多模态融合
研究动机,混合专家MoE,力特征编码
研究动机,视觉引导的时序增强编码 ,直接偏好优化
研究动机,双层触觉反馈,插值控制器
环境安装,octopi的使用,触觉语义描述结果
在第六章中,我们将正式迈入VLA另一个细分领域:世界模型VLA。在这一部分,大家会一起学习如何让具身
智能体在脑中“预测未来”、进行“想象”与“推演”
最后提醒大家�:本章核心在于多模态感知融合!VLM/动作专家等设计几乎都是参考已有的VLA框架

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-b95b4ffe -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第六章

第六章:具身世界模型
主  讲:Jerry
公众号:具身智能之心

主要内容
1 世界模型概述
2 WORLDVLA 算法详解
3 3D-VLA 算法详解
4 DREAMVLA 算法详解
5 DREAMVLA 代码实战

世界模型概述01

世界模型 - 概述
www.zdjszx.com
世界模型不是单一技术,而是跨越心理学、认知科学、符号 AI、深度学习再到生成式的一条连续发展脉络

世界模型 – 理解世界
www.zdjszx.com
source: https://arxiv.org/pdf/1803.10122
图:VAE架构
图:世界理解漫画样例 图:早期2018年的世界模型网络

世界模型 - 世界知识
www.zdjszx.com
全球物理世界知识
局部物理世界知识
人类社会知识

世界模型 – 预测未来
www.zdjszx.com
https://openreview.net/pdf?id=BZ5a1r-kVsf《A Path Towards Autonomous Machine Intelligence》
图:JEPA架构
代价函数
未来预测

世界模型的应用领域
www.zdjszx.com
Sora、MAGVIT、VideoPoet GAIA-1、DriveDreamer、Drive-WM RoboDreamer、UniSim

世界模型 – 视频生成应用
www.zdjszx.com

视频生成模型:Sora
www.zdjszx.com
Prompt: figure skater performs a triple axle with a cat on her head Prompt: 巨龙掠过锯齿状冰峰,翼尖涡流卷起冰屑
图:Sora网络结构图

世界模型 – 自动驾驶应用
www.zdjszx.com

世界模型 – 具身应用
www.zdjszx.com

世界模型的训练范式
www.zdjszx.com

世界模型的技术发展
www.zdjszx.com

世界模型 vs. VLA
www.zdjszx.com

WorldVLA 算法详解02
https://github.com/alibaba-damo-academy/WorldVLA

Demo视频
www.zdjszx.com
World Model Results
(Action + Image -> Image)
Action Model Results
(Text + Image -> Action)

研究动机
www.zdjszx.com
图:(a) 动作模型基于对图像的理解来生成动作;(b) 世界模型基于对图像与动作的理解来生成图像;
(c) 动作世界模型同时统一了图像与动作的理解与生成能力

相关工作
www.zdjszx.com
数学定义:
表:不同动作生成模型与视频生成模型的比较,T: Text; V: Video; A: Action
动作模型:
世界模型:
WorldVLA:

模型架构
www.zdjszx.com
BPE
Chameleon Backbone
VQ-GAN
图:WorldVLA由两个相互独立但功能互补的核心组件构成:动作模型与世界模型

训练策略
www.zdjszx.com
动作模型数据:
世界模型数据:
"What action should the robot take to + task instruction + ?" [BOS]、[EOS] :句子开始、句子结束;
[BOI] 、[EOI] :图像 token 的起止位置;
[BOA]、[EOA] :动作 token 的起止位置
损失函数:

网络细节:VQ-GAN
www.zdjszx.com
https://arxiv.org/pdf/2012.09841
图:VQ-GAN网络示意图
向量量化

网络细节:Chameleon
www.zdjszx.com
https://arxiv.org/pdf/2405.09818
图:Chameleon 网络示意图

网络细节:注意力掩码
www.zdjszx.com
(a) 传统的动作模型注意力掩码 (b) WorldVLA的动作模型注意力掩码 (c) 世界模型注意力掩码

Benchmark
www.zdjszx.com
Note:WorldVLA只在LIBERO数据集上训练和评估,因此只有仿真实验,没有真机实验

Benchmark结果
具身智能之心
www.zdjszx.com
表:在 LIBERO 基准上的评估结果,Pretraining 表示该模型在大规模机器人操作数据上进行了预训练

世界模型 vs. 视频预测模型
www.zdjszx.com
图:动作世界模型与动作视频模型的实验对比
具身智能之心

消融实验
www.zdjszx.com
表:动作模型的消融实验
表:世界模型的消融实验

消融实验
www.zdjszx.com
图:动作块长度的消融实验

消融实验
www.zdjszx.com
表:历史图像序列长度的消融实验
表:世界模型预训练的消融实验

3D-VLA 算法详解03
https://github.com/UMass-Embodied-AGI/3D-VLA

Demo视频
www.zdjszx.com

3D-VLA 概览
www.zdjszx.com
图:3D-VLA 概览,左侧部分展示了模型的目标生成能力。模型能够根据用户输入想象出最终状态的图像
和点云。生成的目标状态随后可以再反馈给模型,用于指导机器人的控制。
3D-LLM BLIP2-FlanT5XL
<aloc0–255>、<arot0–255>

3D-LLM 概览
www.zdjszx.com
https://arxiv.org/pdf/2307.12981

基础数据集
www.zdjszx.com

3D具身指令微调数据集
www.zdjszx.com
图:3D具身指令微调数据集示例(推理与定位)
ZoeDepth:https://github.com/isl-org/ZoeDepth

3D具身指令微调数据集
www.zdjszx.com
图:3D具身指令微调数据集示例(多模态目标生成与规划)
Grounded-SAM:https://github.com/IDEA-Research/Grounded-Segment-Anything

www.zdjszx.com
数据生成 – Prompt 模板
表:用于数据生成的问题模板
作者为六个任务分别设计了对应的模板。在每个模板中,将占位符 INSTRUCTION(指令)、OBJECT
(物体)、LOCATION(位置) 和 ACTION(动作) 替换为从每个样本中提取和处理得到的具体信息。

数据生成 - ChatGPT Prompt
www.zdjszx.com

实验结果
www.zdjszx.com
表:模型的推理能力,带 * 号的结果表示模型通过零样本迁移直接泛化得到的性能

实验结果
www.zdjszx.com
表:在保留数据集上的定位结果
表:目标RGB图像生成结果
表:目标点云生成结果
定位 baseline: Kosmos-2、CoVLM
IoU:预测的 3D 目标区域与真实区域之间的重叠程度
目标图像生成 baseline:
Instruct-P2P、SuSIE、NeXT-GPT
PSNR:衡量生成图像在像素层面的重建质量
CLIP Sim:利用 CLIP 计算生成图像与文本特征的相似度
SSIM:评估图像结构、亮度、对比度的一致性
FID:衡量生成图像分布与真实图像分布的距离
目标点云生成 baseline: Point-E
P-FID:衡量生成点云的分布与真实点云分布的距离
Chamfer-L1:计算生成点云与真实点云的平均最近距离

实验结果
www.zdjszx.com
表:在RLBench数据集上动作预测的评估结果
表:在CALVIN数据集上动作预测的评估结果
定位 baseline: Kosmos-2、CoVLM
IoU:预测的 3D 目标区域与真实区域之间的重叠程度
目标点云生成 baseline: Point-E
P-FID:衡量生成点云的分布与真实点云分布的距离
Chamfer-L1:计算生成点云与真实点云的平均最近距离

可视化结果(目标生成)
www.zdjszx.com

www.zdjszx.com
可视化结果(目标生成)

3D-VLA总结
www.zdjszx.com
具身智能之心
【科研经验分享】:对于这一章节3D-VLA的学习,可以发现具身场景的数据清洗比模型训练更耗时,
但决定性能上限。深度估计、点云对齐、bbox 追踪、光流过滤等 3D-VLA 的“脏活”非常关键。
方向 关键贡献
数据
构建了几百万对 3D-Language-Action 数据(从 2D RGB自动推断深度、
点云、3D bounding box、动作)
模型结构 在 3D-LLM 基础上,加入互动 tokens( /  / obj、loc、pc tokens)
世界模型能力
训练一套 RGB-D → RGB-D Diffusion &
Point → Point Diffusion 实现目标图像/点云生成
多模态对齐 用 Projector 对齐 LLM 输出 ↔ Diffusion latent
统一任务能力 支持 推理 / 3D 定位 / 多模态目标生成 / 动作规划 一体化

DreamVLA 算法详解04
https://github.com/Zhangwenyao1/DreamVLA

研究动机
www.zdjszx.com
图:(a) 传统的 VLA 模型:直接将视觉观测和语言指令映射为动作输出。(b) 使用独立的图像/视频生成模
型,先生成未来的画面或轨迹,再用这些预测结果来指导动作头。(c) 部分 VLA 变体会显式预测一个“子
目标图像”,作为动作生成前的中间视觉推理步骤。(d) DreamVLA:显式预测动态区域、深度图、语义信
息(DINOv2 与 SAM 知识),从而显著提升动作推理能力与任务泛化表现。

问题定义
www.zdjszx.com
动机:利用世界知识指导机器人的动作生成
问题建模:DreamVLA被建模为一个“带世界知识的逆动力学问题”
world embedding:压缩的高维向量表征,表示未来 n 步的世界想象结果
Step 1:作者在输入序列里加入了一组特殊 token,叫做 <dream> queries
Step 2:从隐式的 world embedding 到显式的世界知识
Step 3:从world embedding 到动作,作者又加入了一组特殊 token,叫做 <action> queries

网络结构
www.zdjszx.com
GPT-2
DiT

损失函数
www.zdjszx.com
1. 动态区域预测损失:
2. 深度预测损失:
3. 语义预测损失:
4. 动作生成损失:
解码器在给定 z 的条件下重建被 mask 掉的动态区域
Depth-Anything网络预测的结果
作为真值
c_(t+n):DINOv2 或 SAM网络
预测的结果作为真值
latent action embedding噪声 衰减系数

代码讲解
www.zdjszx.com
<action> queries定义:第236-237行
<dream> queries定义:第248-275行
https://github.com/Zhangwenyao1/DreamVLA/blob/main/models/dreamvla_model.py

代码讲解
www.zdjszx.com
把所有 token 拼在一起送进 GPT2:第739-757行

代码讲解
www.zdjszx.com
从 world embedding 中按任务分块 slice 得到obs / depth / dino / sam / action特征向量:第792-757行
......

代码讲解
www.zdjszx.com
DiT动作生成:第915-987行
Sliced latent action embedding ->
condition

技术细节:注意力掩码
www.zdjszx.com
(a) 传统的VLA注意力掩码 (b) WorldVLA的注意力掩码
(c) DreamVLA的注意力掩码

动态区域可视化
www.zdjszx.com
图:动态区域的时序可视化。作者展示了静态相机(左)和腕部相机(右)在多个时间步下的观测画面,并
给出了 DreamVLA 生成的对应动态区域掩码。该掩码利用 CoTracker 提取的光流轨迹来突出场景中的动态部
分。与原始观测相比, DreamVLA 能够有效抑制无关背景,聚焦于交互相关区域(如运动物体和末端执行
器),从而使动作推理更加结构化、更高效。

仿真实验结果 - CALVIN
www.zdjszx.com
表:CALVIN ABC-D 实验结果。作者报告了每个任务在 1000 次 rollout 中计算得到的平均成功率,以及在连
续完成 5 条指令时的平均任务完成数量(Avg. Len.),最优结果以加粗形式标注。

仿真实验结果 - LIBERO
www.zdjszx.com
表:LIBERO实验结果,DreamVLA 在所有任务分类上都达到了最优或具有竞争力的表现,全面超越
或匹敌以往的各类方法。表格中加粗的部分代表每个任务维度上的最佳成绩

真机实验结果
www.zdjszx.com
表:Franka机械臂上的测评实验结果
图:Franka机械臂真机实验设置
三类任务上评估取平均成功率

消融实验
www.zdjszx.com
图:CALVIN ABC-D 在不同知识预测组合下的性能表现。其中 All 表示使用五种知识预测模型的全部组合,
All – X 表示在 All 的基础上移除某一种知识(X)后的模型表现。

消融实验
www.zdjszx.com
表:联合辅助任务训练与预测全面世界知识之间的性能对比
表:预测光流与动态区域之间的性能对比
表:不同数量 <dream> queries的性能对比
表:因果注意力与结构化注意力的性能对比

3D-VLA代码实战05

公众号
B站
知识星球
视频号

<!-- course-full-migration:phyai:具身大脑+小脑算法与实战全栈教程-375bc25a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20250915-具身大脑+小脑算法与实战全栈教程-ok · 第四章

第四章:视觉-语言-动作VLA模型
主  讲:Jerry
公众号:具身智能之心

主要内容
1 VLA方法概述
2 OPENVLA
3 PI0
4 SMOLVLA
5 SMOLVLA 代码实战

VLA方法概述01

LLM & VLM 的演进历史
www.zdjszx.com

从 LLM / VLM 到 VLA 模型
www.zdjszx.com
Robotic VLM:PaLM-E
只是关注High-level Plan的事情
Robotic VLA

VLA分类
www.zdjszx.com
具身智能之心
基于自回归的VLA方法 基于强化学习的VLA方法
基于扩散模型的VLA方法 基于混合架构的VLA方法

基于自回归的VLA方法
www.zdjszx.com
什么是自回归?
自己预测自己!
Step 1: 模型根据图像 + 指令,生成第一个
动作 � 1
Step 2: 在已有上下文 [� 1] 的条件下,再
预测下一个动作 � 2 ​

基于扩散模型的VLA方法
www.zdjszx.com
Motivation:自回归动作生成方式的控制频率太低了!仅为2-3HZ
优点:一次性去噪生成一整段动作轨迹
可以将控制频率提升到几十赫兹!

基于强化学习的VLA微调策略
www.zdjszx.com
最大化折扣累积奖励
SimpleVLA-RL方法简述 RPD方法简述
价值函数 优势函数
RL原理:

混合架构与多范式融合
www.zdjszx.com
Motivation:随着具身操作任务的多样性和复杂性不断增加,仅依赖单一生成范式/模态往往难以满足需求
1. 混合生成架构:扩散 + 自回归
2. 多模态融合:视觉 + 语言 + 力/触觉/语音等
3. 现实与未来的融合:VLA + 世界模型

VLA方法总结
具身智能之心
www.zdjszx.com
方法 结构 优点 缺点
VLA-AR 自回归生成 简单快速 控制频率低
VLA-D 扩散生成 控制频率高,稳定 需要大量计算资源
VLA-RL 强化学习 泛化能力强 训练不稳定
VLA-HY 混合架构 兼具不同范式优势 工程实现复杂
*AR: auto-regression;   * D: diffusion;   * RL: reinforcement learning;   * HY: hybrid

OpenVLA 算法详解02

相关工作回顾
具身智能之心
www.zdjszx.com
VLA 模型:输入通常是图像+语言指令+本体状态,输出为动作控制命令。动作可以
是末端执行器的位置或机器人的关节角度
RT-1、RT-2 系列 Diffusion系列
从头训练针对特定任务-特定机器人,性能
好但泛化性/新任务适应性通常受限
闭源的/未公开模型权重或训练细节

研究动机
具身智能之心
www.zdjszx.com
ü 开源性:在OpenVLA之前,很多VLA模型(RT-X系列)是闭源或者很少公开细节/模型
权重,让研究者或工程师无法复现或基于这些模型做改进
ü 微调效率:当环境或机器人平台变化时,希望模型快速适应,而不是每次从头开始训练
ü 通用性:模型能否在未见过的任务/场景/机器人上,仅凭语言+图像就能做出合理行为
OpenVLA的贡献就是在这些方面有所突破:一个开源的通用模型,用近百万条真实机器人
示范轨迹训练,融合了视觉+语言+动作,并且在多个机器人、多个任务上表现优越

OpenVLA: An Open-Source Vision-Language-Action Model
具身智能之心
www.zdjszx.com

模型架构
具身智能之心
www.zdjszx.com
1. DINOv2 强调图像的空间结构;SigLIP强调视觉与语言连接
2. projector(MLP 或类似结构),把视觉编码的输出 patch embeddings 映射到 LLM 的输入空间,
使图像/语言 token 可混合输入     3. 7B的大语言模型 Llama
0.6B

技术细节:视觉-语言特征对齐
具身智能之心
www.zdjszx.com
将两者的 patch 拼接,然后经 MLP 映射到与语言特征对齐
Frozen vision:冻住视觉模块,微调其它所有权重参数
Sandwich:打开视觉模块、词表和最后一层
注意视觉编码器在训练时全部解冻或全
部冻住,对性能影响很大!
本段源码:dinosiglip_vit.py 第142行

技术细节:Action Tokenization and De-tokenization
具身智能之心
www.zdjszx.com
7-DoF Robot Action
[0.1, 0.4, 0.7] + [0.4, 0.2, 0.1] + [0.5]
[1, 132, 255, 185, 54, 91, 176]
查询词表->特征:(B, 7, C)
[1, 132, 255, 185, 54, 91, 176]
[0.1, 0.4, 0.7] + [0.4, 0.2, 0.1] + [0.5]
De-tokenization
神经网络
tokenization
离散化
机器人动作数据
大语言模型Token 机器人动作Token

技术细节:损失函数和训练时间
具身智能之心
www.zdjszx.com
7-DoF Robot Action
[0.1, 0.4, 0.7] + [0.4, 0.2, 0.1] + [0.5]
[1, 132, 255, 185, 54, 91, 176]
离散化
机器人动作数据
OpenVLA的训练是一个标准的next token prediction任务,
将连续的回归预测转化为了离散的分类预测。本质上就是
一个分类任务,用Cross Entropy建模
OpenVLA在一组64张 A100GPU上训练了14天,总计约21,500 A100GPU小时,训练时的
batch size为2048。在推理阶段,若以bfloat16精度加载,OpenVLA占用15GB显存,在单
张NVIDIA RTX 4090GPU上的运行速度约为6Hz

代码回顾
具身智能之心
www.zdjszx.com
核心文件:https://github.com/openvla/openvla/blob/main/prismatic/models/vlms/prismatic.py

代码回顾
具身智能之心
www.zdjszx.com
核心文件:https://github.com/openvla/openvla/blob/main/prismatic/models/vlas/openvla.py

训练数据集
具身智能之心
www.zdjszx.com
Open-X Embodiment dataset
970K条轨迹数据
数据筛选:
1)过滤出仅包含具有至少一个第三人称摄像头视角、并采用单臂末端
执行器控制的操作类数据集,进而保持一致的输入与输出空间
2)降低或剔除多样性较低的数据集,同时提升在任务和场景多样性上
更丰富的数据集的权重

实验结果
具身智能之心
www.zdjszx.com
作者在一套全面的任务基准上评估了 OpenVLA 与先前的最新通用机器人策略,这些任务既涵盖多个泛化维
度,也包含专门考察语言条件理解能力的任务

实验结果:微调OpenVLA
具身智能之心
www.zdjszx.com
Finetune方法: 打开全部参数,使用10-150条目标任务的轨迹数据
1)DP在较为狭窄的单指令任务上(如 “Put Carrot in Bowl” 和 “Pour Corn into Pot”)表现出色,性能与通
用策略 Octo 和 OpenVLA 相当,甚至有所超越
2)在涉及多个物体、需要语言条件约束的多样化微调任务中,经过大规模 OpenX 预训练的通用策略
(Octo 与 OpenVLA)表现更优
3)OpenVLA 在从零训练(scratch)时性能下降,也进一步印证了预训练对语言对齐的重要性

实验结果:微调OpenVLA
具身智能之心
www.zdjszx.com
Last layer only: 打开最后一层和词表(token embedding matrix)
LoRA:在大模型的部分权重矩阵上插入低秩分解模块,只训练极少量新增参数即可适配新任务
W本身是冻结不动的,训练只需额外加上
一个低秩近似矩阵
1)仅微调网络最后一层或冻结视觉编码器都会导致性能显著下降,这说明视觉特征必须进一步适应目标场景
2)LoRA 在性能与训练显存消耗之间实现了最佳平衡:它在仅微调1.4% 参数的情况下,能与全参数微调相媲美
3)借助 LoRA,能够在单张 A100 GPU 上于 10–15 小时内完成 OpenVLA 在新任务上的微调

实验结果:微调OpenVLA
具身智能之心
www.zdjszx.com
bfloat16: 16 位浮点数(16 bit = 2 Byte)
int8:8 位有符号整数(8 bit = 1 Byte)
int4:4 位整数(4 bit = 0.5 Byte)
1)4-bit 量化在性能上与 bfloat16 半精度推理相当,但显存占用
却不到其一半
2)作者遵循大语言模型(LLM)部署中的最佳实践,在推理阶
段以 bfloat16 精度保存并加载 OpenVLA
不同精度下的推理速度 不同精度下的推理成功率

总结
具身智能之心
www.zdjszx.com

Pi0 算法详解03
https://www.physicalintelligence.company/blog/pi0

Pi0的效果展示
www.zdjszx.com

研究动机
www.zdjszx.com
目标:狭义专家 ---> 通用型的机器人策略

输入与输出
具身智能之心
www.zdjszx.com
输入:图像,语言指令,本体状态(关节角度)
二、语言编码器Tokenizer:
1. ["push", "the", "red", "block", "into", "the", "box"]
2. [1023, 17, 823, 5561, 33, 17, 442]   # token ids
3. 向量矩阵 [batch_size, num_words, hidden_dim]
L: “push the red block into the box”
q: [-1.57, -0.78, 1.05, -2.26, 0.52, 1.22]一、图像编码器:
1. resize (224 * 224) or (384 * 384)
2. 切分为固定大小的patch,每个patch被线性投影成特征向量
3. [batch_size, num_patches, hidden_dim]
输出:动作块(action chunk)
1 1( , , , )t t t t HA a a a   
三、本体状态编码器: 简单的MLP

网络结构
具身智能之心
www.zdjszx.com
一、大型的VLM 二、小型的动作专家
预训练
混合数据集
混合专家

技术细节:PaliGemma
www.zdjszx.com
PaliGemma采用 SigLIP 图像编码器作为视觉特征提取模块,并将其输出输入
到 Gemma 解码式语言模型中,实现从视觉-语言的端到端建模

技术细节:流匹配
www.zdjszx.com
中间状态数据:
损失函数:

技术细节:pi0流匹配
www.zdjszx.com
1. 随机采样噪声:每个分量都是独立同分布的,且服从均值为零、方差为1的一维正态分布
推理时:使用前向欧拉积分规则对学习到的向量场进行积分
2. 加噪:给当前时刻的动作添加加噪声,得到 noisy action
3. 流匹配:让网络输出的“流”��去匹配目标去噪向量场
可类比大学物理中位移的积分计算!

www.zdjszx.com
流匹配 扩散去噪 自回归
生成方式
建模速度场,通过数值积
分生成连续动作
需要多步反向扩散采样,每
步都需计算噪声
按序逐步预测每个动作,
依赖前一步输出
连续性
直接在连续空间中工作,
生成平滑、高频动作
直接在连续空间中工作,生
成平滑、高频动作
动作序列离散化,连续
性差,动作不够流畅
计算效率
推理速度快,适合高频控
制 50Hz
多步采样开销大,生成延迟
高,实时性较差
每步独立生成,长序列
生成时延高
误差传播
通过整体预测动作片段,
可显著减少误差累积问题
通过整体预测动作片段,可
显著减少误差累积问题
误差逐步累积,前一步
偏差会影响后续动作。
训练稳定性
无需噪声调度或随机扩散
过程,训练收敛快
训练稳定,训练收敛较快
训练相对稳定,但生成
效率低
适用场景
高频、连续控制任务(如
抓取、倒液体、平滑轨迹)
连续控制任务
序列化策略建模,如文
本或低频动作生成
动作生成范式总结对比

预训练数据集:9.1%公开数据集 + 90.9%自采数据集(1万小时)
具身智能之心
www.zdjszx.com
权重分布
相对规模
7个平台,68个任务,903M个状态-动作对
单臂106M,双臂797M

实验结果-Zero shot
具身智能之心
www.zdjszx.com
叠衬衫 清理餐具(简单)
清理餐具(困难)
购物袋包装
从烤面包机中取出吐司
表:开箱即用的任务评估结果

实验结果-指令跟随
具身智能之心
www.zdjszx.com
表:语言评估任务结果
清理餐桌 购物袋包装 摆放餐桌

实验结果
www.zdjszx.com
表:不同数据量模型微调结果

实验结果
www.zdjszx.com
表:复杂任务上的后训练结果

PI0总结
www.zdjszx.com
1)数据集规模
1万小时的轨迹示教数据
2)网络结构
VLM + Flow Matching
3)训练策略
预训练 + 后训练微调
4)推理频率
50HZ!
提示:如果公司项目有部署VLA需求的话,优先考虑pi0系列模型(pi0-fast, pi0.5等等)

SmolVLA 算法详解04
https://arxiv.org/abs/2506.01844

SmolVLA: A vision-language-action model for affordable and efficient robotics
具身智能之心
VLA局限性:封闭、私有数据集、昂贵的硬件配置、计算资源消耗大
SmolVLA:开源、经济高效的轻量级 VLA 模型(0.45B),可以在仅使用公开可用
数据集和消费级硬件的情况下进行训练
消费级硬件:SO101 ~$200

网络结构
www.zdjszx.com
SmolVLM2 = SigLIP + SmolLM2
flow
matching

核心创新点
具身智能之心
www.zdjszx.com
1. Layer Skipping: 跳过视觉模型的一半层
仅访问VLM前一半层的特征,有效地将 LLM
和动作专家的计算开销减半
2. 交替堆叠的交叉注意力(cross-attention)层与因果自注意力(causal self-attention)层
动作专家与PI0相同采用流匹配,不同点在于其交替注意力块,
同时将其隐藏层大小减少到 VLM 的 75%,保持模型轻量化

核心创新点
具身智能之心
www.zdjszx.com
3. 使用更少的视觉tokens
分割/下采样
4. 利用更小的预训练视觉-语言模型(SmolVLM2)
在视频领域权威基准测试 Video-MME 中,
SmolVLM2 在 20 亿参数级别与顶尖模型
比肩,在更小规模模型中更是一骑绝尘
仅使用全局图片,限制视觉tokens
数量为每帧64个
Image tiling

异步推理
www.zdjszx.com

预训练数据集
www.zdjszx.com
使用 Qwen2.5-VL-3B-Instruct 标注任务描述:
部分数据集列表:
From Hugging Face开源社区,主要来自个
人实践者的开源数据贡献

实验设置
具身智能之心
www.zdjszx.com

仿真实验结果
www.zdjszx.com

真机实验结果
具身智能之心
www.zdjszx.com
表:在社区数据集预训练和多任务微调上的影响
表:SmolVLA 与基线在真实世界任务(SO100)上的对比
表:真机(SO101)benchmark

真机实验结果
具身智能之心
www.zdjszx.com
表:真实世界任务中的异步推理与同步推理。 (a) 任务成功率%,(b) 平均
完成时间(秒),以及 (c) 在固定时间内完成的任务数量

消融实验
具身智能之心
www.zdjszx.com
表:不同的注意力机制 表:动作专家容量
表:跳过 VLM 部分层
表:动作生成机制

总结与展望
www.zdjszx.com
1)数据集多样性
目前预训练主要基于单一类型机器人(SO100)采集的数据集
2)数据集规模
当前训练使用的数据集大约包含 2.3 万条轨迹,远小于典型 VLA 训练所需的数据规模
3)VLM 主干网络的选择
采用的是一个主要针对文档阅读与 OCR 任务进行预训练的现成 SmolVLM 。然而尚不清
楚这个 VLM 是否最适合真实世界的机器人交互。未来的研究可以探索替代或更专门的
预训练策略
4)任务复杂度与长时序问题
SmolVLA 在相对简单和短时序任务上表现出色,但如何扩展到长时序任务仍是重大挑战。
引入分层策略或多级规划机制,或许有助于解决复杂性问题

SmolVLA 代码实战05

公众号
B站
知识星球
视频号

## 推荐学习资源

- [Option-Critic Architecture (arXiv:1611.08307)](https://arxiv.org/abs/1611.08307)
- [FeUdal Networks (arXiv:1703.01161)](https://arxiv.org/abs/1703.01161)
- [RT-2: Vision-Language-Action Models (arXiv:2307.15818)](https://arxiv.org/abs/2307.15818)
- [OpenVLA (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)

## 关联技能点

→ `generalist-policy`、`blackboard`、`code-as-action`、`decision`、`rl-agent`、`rt-loop`

