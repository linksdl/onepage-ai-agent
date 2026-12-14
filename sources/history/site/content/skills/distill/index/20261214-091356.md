+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "知识蒸馏"
skill_id = "distill"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 03:15"
version = 4
description = "知识蒸馏：软标签、特征蒸馏、大模型蒸馏、推理轨迹蒸馏（R1）、在线策略蒸馏（GKD），含对比表与面试追问链。"
math = true
+++

# 知识蒸馏

> **等级**：高阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`distill`

## 技能概述

知识蒸馏把**大模型（教师）的知识迁移到小模型（学生）**，让学生在保持接近性能的同时更小、更快（见 `quantization`、`slm`）。经典方式是用教师的**软标签**（soft logits，包含类别间相似度信息）监督学生，比硬标签信息更丰富。扩展有**特征蒸馏**（中间特征对齐）、**大模型蒸馏**（LLM 场景）、**推理轨迹蒸馏**（Distilling Reasoning，如 DeepSeek-R1 把长 CoT 能力蒸馏到小模型）、**在线策略蒸馏**（GKD：用学生自身采样、教师打分，缓解分布不匹配）。它是模型压缩与能力迁移的核心手段。

主线：**软标签原理 → 特征/关系蒸馏 → LLM 蒸馏 → 推理轨迹蒸馏 → 在线策略蒸馏（GKD）**。

```mermaid
flowchart TD
    A[教师大模型] --> B[软标签 logits]
    A --> C[中间特征]
    A --> D[推理轨迹 CoT]
    B --> E[学生训练<br/>KL 蒸馏损失]
    C --> E
    D --> E
    F[GKD: 学生采样→教师评分] --> E
    E --> G[轻量学生模型]
```

## 软标签蒸馏原理

教师输出经温度 T 软化的概率分布 $p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}$，学生匹配它（KL 散度损失），同时可加硬标签 CE 损失：

$$L=\alpha\,T^2\,\mathrm{KL}(p_{teacher}\|p_{student})+(1-\alpha)\,\mathrm{CE}(y,p_{student})$$

- **软标签的价值**：不仅告诉"正确答案"，还编码"错误答案之间谁更像"（如"猫"对"狗"的概率高于对"汽车"），传递**暗知识（dark knowledge）**；
- **温度 T**：放大差异、让分布更平滑，T² 补偿梯度尺度（见 `decode-strategy` 的 temperature）。

## 蒸馏类型对比

| 类型 | 迁移什么 | 适用 |
| --- | --- | --- |
| 软标签/响应蒸馏 | 输出概率分布 | 分类、通用 |
| 特征蒸馏 | 中间层表示 | 需更深监督 |
| 关系蒸馏 | 样本间关系/注意力图 | 结构化知识 |
| 大模型蒸馏 | 教师 LLM 输出/数据 | 压缩 LLM（DistilBERT、蒸馏小模型） |
| 推理轨迹蒸馏 | 长 CoT/思考过程 | 迁移推理能力（R1 蒸馏） |
| 在线策略蒸馏 GKD | 学生采样 + 教师反馈 | 生成式任务、缓解分布不匹配 |

**推理轨迹蒸馏**：让教师生成详细推理链（如 R1 的思维链），学生模仿这些轨迹，把"会推理"的能力迁移到小模型——比只蒸馏最终答案更有效（见 `rl-agent`、`prompt-eng` 的 CoT）。

**GKD（Generalized Knowledge Distillation）**：传统蒸馏用固定数据（教师分布），学生生成时可能遇到训练中没见过的状态（分布不匹配）。GKD 让**学生自己采样、教师对这些采样打分**，在学生的实际分布上蒸馏，更适合开放生成任务。

## 工程要点

- **教师质量**：教师越强、软标签越好，但强教师的推理成本高（蒸馏本身要生成大量教师输出）；
- **容量差距**：学生太小可能学不动（capacity gap），需合适的学生规模/架构；
- **温度与权重**：T 和 α 是关键超参，需调；
- **领域数据**：用目标领域数据蒸馏效果更好（见 `data-pipeline`、`cpt`）；
- **评测**：学生在目标任务上的表现 + 与教师差距 + 推理速度提升（见 `bench-embodied`、`latency-tuning`）；
- **隐私/版权**：蒸馏可能继承教师的偏见或受使用条款限制（见 `agent-safety`、`ad-safety`）。

## 面试追问链

1. **Q**：软标签比硬标签好在哪？
   **A**：软标签编码了类别间的相似度（"猫"更像"狗"而非"汽车"）这种暗知识，提供比 0/1 硬标签更丰富的监督信号，学生学得更细腻、泛化更好。
2. **Q**：蒸馏里的温度 T 起什么作用？
   **A**：软化教师分布（T 越大越平滑），放大类别间细微概率差异便于学生学习；损失乘 T² 补偿软化后梯度变小的影响。
3. **Q**：推理轨迹蒸馏为什么有效？
   **A**：只蒸馏最终答案学生学到的是"结果"，蒸馏长 CoT 让学生学到"推理过程"，能迁移教师的思考方式与解题策略，对推理任务提升更大（如 R1 蒸馏）。
4. **Q**：GKD 相比传统蒸馏解决什么问题？
   **A**：传统蒸馏在固定数据上匹配教师分布，但学生生成时会偏离到训练未覆盖的状态（分布不匹配）。GKD 让学生自己采样、教师对这些采样反馈，在学生的实际分布上蒸馏，更适合生成式任务。

<!-- course-full-migration:happy-llm:ch8-8.2 -->
## 第八章 大模型强化学习：8.2 On-Policy Distillation

#### 8.2 On-Policy Distillation

> **代码来源：** 本节依据作者开源仓库 [agentic-rl-lab/02-opd/general-opd](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/02-opd/general-opd) 中的 `01-demo-sync.py` 与 `02-demo-async.py` 整理。正文逐段讲解同步版 `01-demo-sync.py`，异步版作为完整配套实现保留。

大模型能力蒸馏通常由一个较强的 Teacher 和一个较小的 Student 组成。传统知识蒸馏使用预先收集好的数据，让 Student 拟合 Teacher 在这些固定样本上的概率分布。随着 Student 在训练中不断变化，固定数据与 Student 真正会访问的状态之间可能出现偏差。

On-Policy Distillation（OPD）让 Student 使用当前策略生成回答，再由 Teacher 对 Student 已经走过的轨迹逐 token 打分。这样，每一轮监督都位于 Student 当前的状态分布上。Teacher 无需重新生成一套答案，也无需参与反向传播，它只为 Student 的动作提供稠密概率反馈。

OPD 近年逐渐成为大模型训练中的重要方向。它可以用于推理能力迁移、能力恢复以及持续学习，还能够与强化学习的数据流自然结合：Student rollout 对应 on-policy 轨迹，Teacher logprob 对应逐 token 训练信号，Student 更新后再生成下一批轨迹。

#### 8.2.1 从离线蒸馏到 On-Policy Distillation

设 Teacher 为 $\pi_T$，Student 为 $\pi_\theta$。离线蒸馏先固定一个数据集 $\mathcal D$，然后在其中的状态上最小化分布差异：

$$\mathcal L_{\mathrm{offline}} = \mathbb E_{s\sim\mathcal D} \left[D\bigl(\pi_T(\cdot\mid s),\pi_\theta(\cdot\mid s)\bigr)\right].$$

这种做法实现简单，效果取决于数据集能否覆盖 Student 推理时遇到的状态。假设固定数据中大多是 Teacher 的高质量轨迹，而 Student 在真实生成时较早出现了一个错误 token，它随后进入的状态可能从未出现在蒸馏数据中，Teacher 的指导便无法覆盖这段分布外轨迹。

OPD 把状态采样改为当前 Student：

$$y\sim\pi_{\theta_{\mathrm{old}}}(\cdot\mid x),$$

然后让 Teacher 计算同一条 Student completion 的条件概率：

$$\log\pi_T(y_t\mid x,y_{\lt t}).$$

一次训练迭代可以分为三步：

1. **Student rollout**：Student 使用当前权重生成回答；
2. **Teacher feedback**：Teacher 在完全相同的 prompt 与 completion 上计算 logprob；
3. **Student update**：根据两者的概率差构造逐 token 信号并更新 Student。

![OPD 在 Student 自身轨迹上获得 Teacher 反馈](/img/happy-llm/8-images/8-3-opd.png)

图 8.3 中，Teacher 只进行前向计算。Student 的采样动作也不参与反向传播，梯度从构造好的训练目标回到当前 Student 参数。这种停止梯度的边界使 OPD 可以直接复用现有 rollout 与策略优化基础设施。

#### 8.2.2 Reverse KL 与逐 token 训练信号

OPD 可以选择不同的分布散度。本章使用 reverse KL：

$$D_{\mathrm{KL}}\left(\pi_\theta\,\|\,\pi_T\right) = \mathbb E_{y\sim\pi_\theta} \left[\log\pi_\theta(y\mid x)-\log\pi_T(y\mid x)\right].$$

对于 Student 实际采样到的第 $t$ 个 token，可以得到一个 Monte Carlo 估计：

$$d_t = \log\pi_{\theta_{\mathrm{old}}}(y_t\mid x,y_{\lt t})-\log\pi_T(y_t\mid x,y_{\lt t}).$$

当 $d_t>0$ 时，Student 对这个 token 的偏好高于 Teacher；当 $d_t<0$ 时，Teacher 给出的概率更高。为了最小化 reverse KL，本章将训练 advantage 写为：

$$A_t=-\beta d_t,$$

其中， $\beta$ 控制蒸馏强度。这样，每个 completion token 都能获得独立的训练信号，信号密度远高于只在回答结束时给出一个 0/1 reward。

reverse KL 具有较强的 mode-seeking 特性。Student 会优先集中到 Teacher 已经赋予较高概率的区域，适合将 Teacher 的高置信行为压缩到小模型中。与此同时，Teacher 与 Student 的能力差距、推理风格和 tokenizer 兼容性都会影响蒸馏效果。更大的 Teacher 只是候选条件，Teacher 还需要在 Student 当前轨迹上提供有价值且可学习的新信号。

表 8.2 对比了 GRPO 与本章 OPD 示例的数据来源。

| 项目 | GRPO | OPD |
| --- | --- | --- |
| 轨迹来源 | 当前策略 | 当前 Student |
| 反馈来源 | 环境或规则判题器 | Teacher 概率分布 |
| 信号粒度 | 常见为整条轨迹 reward | 逐 completion token |
| 是否需要标准答案 | 通常需要可验证结果 | prompt-only 数据即可 |
| 是否需要额外模型 | 可省去 Value Model | 需要 Teacher 前向计算 |
| 主要风险 | reward hacking、退化组 | Teacher 不兼容、能力差距不合适 |

#### 8.2.3 Teacher 必须评价同一条 Student 轨迹

OPD 的关键数据约束，是 Teacher 与 Student 必须在相同前缀下评价相同目标 token。Teacher 自己生成一条回答，再让 Student 学习这条回答，会退回到常见的合成数据蒸馏流程。

在 PyTRIO 中，可以先把 prompt 和 Student completion 拼接起来，再调用 Teacher 的 `compute_logprobs()`：

```python
def completion_teacher_logprobs(
    teacher_client,
    prompt_ids: list[int],
    completion_ids: list[int],
):
    all_ids = prompt_ids + completion_ids
    all_logprobs = teacher_client.compute_logprobs(
        trio.ModelInput.from_ints(all_ids)
    ).result()

    start = len(prompt_ids)
    end = start + len(completion_ids)
    return [float(x) for x in all_logprobs[start:end]]
```

不同 SDK 对 logprob 的位置定义可能存在一位偏移，因此不能仅凭数组长度猜测切片。最稳妥的方法是构造一个很短的已知序列，确认返回值中每个位置究竟表示“当前 token 的 logprob”还是“下一个 token 的 logprob”，再完成 prompt 与 completion 的边界测试。本章代码已经按照 PyTRIO 0.2.6 的返回约定完成对齐。

Teacher 和 Student 还需要共享可兼容的 tokenizer。若同一组 token id 在两个模型中代表不同字符串，即使数组长度相同，概率差也没有正确语义。正式训练前应验证：

```python
text = "A short tokenizer alignment test."
student_ids = student_tokenizer.encode(text, add_special_tokens=False)
teacher_ids = teacher_tokenizer.encode(text, add_special_tokens=False)

assert student_ids == teacher_ids
```

对于同系列但 chat template 不同的模型，应由 Student tokenizer 渲染一次完整 prompt，然后让 Teacher 直接评价对应 token 序列。不要分别套用两份 chat template，否则两边看到的上下文已经发生变化。

#### 8.2.4 从头实现同步版 OPD

OPD 配套目录同样提供同步和异步两个独立脚本：

| 文件 | 执行方式 | 用途 |
| --- | --- | --- |
| `01-demo-sync.py` | 同步 | 正文逐段讲解的教学主线 |
| `02-demo-async.py` | 异步 | 并发处理 Student rollout 与 Teacher logprob 请求 |

下面按照 `01-demo-sync.py` 的代码顺序，实现从 DeepMath prompt 到 Student 更新的一轮完整 OPD。

**（1）准备参数与 DeepMath 数据**

脚本默认把数据下载到当前代码目录下的 `datasets/DeepMath-103K`：

```python
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = SCRIPT_DIR / "datasets" / "DeepMath-103K"
DEEPMATH_SHARDS = 10
```

`parse_args()` 的参数可以分成四组：

- 数据参数：`dataset_repo`、`dataset_dir`、`num_shards`、`sample_size`；
- 模型参数：Student 基座、LoRA rank、Teacher 基座或 Teacher 权重路径；
- 训练参数：step、batch、group、采样长度、KL 系数与优化器参数；
- 记录参数：SwanLab 项目、实验名和日志模式。

DeepMath-103K 在 ModelScope 上包含 10 个 parquet 分片。`shard_name()` 生成远端文件名，`modelscope_file_url()` 生成下载地址，`download_if_needed()` 先写入临时文件再原子替换，避免中断时留下不完整分片。

数据加载函数把本地 parquet 交给 Hugging Face Datasets，只保留训练需要的 `question` 字段：

```python
def load_deepmath(args: argparse.Namespace):
    shard_paths = []

    for index in range(args.num_shards):
        remote_path = shard_name(index)
        local_path = args.dataset_dir / remote_path
        download_if_needed(
            modelscope_file_url(
                args.dataset_repo,
                args.dataset_revision,
                remote_path,
            ),
            local_path,
            args.force_download,
        )
        shard_paths.append(str(local_path))

    dataset = load_dataset(
        "parquet",
        data_files=shard_paths,
        split="train",
        cache_dir=str(
            args.dataset_dir / ".datasets_cache"
        ),
    )

    if "question" not in dataset.column_names:
        raise ValueError(
            "DeepMath must contain 'question', "
            f"got {dataset.column_names}"
        )

    dataset = dataset.shuffle(seed=args.seed)
    if args.sample_size > 0:
        dataset = dataset.select(
            range(min(args.sample_size, len(dataset)))
        )
    return dataset
```

`--num-shards 1` 适合第一次联调，`--num-shards 10` 会覆盖完整数据集。`--sample-size` 控制加载后实际参与 prompt pool 的样本数。

**（2）把问题渲染成 Student prompt**

OPD 使用 prompt-only 数据，不读取 DeepMath 的参考推理过程。`build_prompt()` 把问题和输出要求交给 Student tokenizer：

```python
def build_prompt(
    tokenizer,
    question: str,
    suffix: str,
    enable_thinking: bool,
) -> list[int]:
    content = (
        question.strip()
        if not suffix
        else f"{question.strip()}\n\n{suffix}"
    )
    messages = [{"role": "user", "content": content}]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    return tokenizer.encode(
        prompt,
        add_special_tokens=False,
    )
```

prompt 只渲染一次。Teacher 随后直接评价同一组 token，从而保持两边上下文完全一致。

**（3）创建 Student 与 Teacher**

Student 使用 LoRA training client，Teacher 使用只做前向计算的 sampling client：

```python
service_client = trio.ServiceClient()

training_client = (
    service_client.create_lora_training_client(
        base_model=args.base_model,
        rank=args.lora_rank,
        seed=args.seed,
    )
)
tokenizer = training_client.get_tokenizer()

teacher_client = service_client.create_sampling_client(
    base_model=(
        args.teacher_base_model
        or args.base_model
    ),
    model_path=args.teacher_model_path,
)
```

`teacher_model_path` 可以指向已经保存的 sampler 权重。Teacher 不调用 `forward_backward()` 或 `optim_step()`，它的参数在 OPD 过程中保持固定。

**（4）让 Teacher 评价 Student 的同一条轨迹**

Student rollout 返回 completion token 与旧策略 logprob。Teacher 需要看到 `prompt_ids + completion_ids`，再从返回结果中切出 completion 区间：

```python
def completion_teacher_logprobs(
    teacher_client,
    prompt_ids: list[int],
    completion_ids: list[int],
):
    all_ids = prompt_ids + completion_ids
    all_logprobs = teacher_client.compute_logprobs(
        trio.ModelInput.from_ints(all_ids)
    ).result()

    completion_logprobs = all_logprobs[
        len(prompt_ids):
    ]

    if (
        len(completion_logprobs)
        != len(completion_ids)
        or any(
            value is None
            for value in completion_logprobs
        )
    ):
        raise ValueError(
            "Invalid teacher logprobs "
            "for completion tokens"
        )

    return [
        float(value)
        for value in completion_logprobs
    ]
```

长度检查与 `None` 检查用于保护 token 对齐。通过检查后，第 $t$ 个 Student completion token、Student 旧 logprob 和 Teacher logprob 才能组成同一个训练位置。

**（5）构造逐 token OPD Datum**

OPD 与 GRPO 使用相同的 `importance_sampling` schema，差异位于 advantage。GRPO 为整条 completion 复制一个组内 advantage，OPD 为每个 completion token 写入独立的 reverse-KL advantage：

```python
def build_opd_datum(
    prompt_ids: list[int],
    completion_ids: list[int],
    old_logprobs,
    advantages,
):
    prompt_loss_len = len(prompt_ids) - 1

    input_ids = (
        prompt_ids
        + completion_ids[:-1]
    )
    target_ids = (
        [0] * prompt_loss_len
        + completion_ids
    )
    padded_logprobs = (
        [0.0] * prompt_loss_len
        + list(old_logprobs)
    )
    padded_advantages = (
        [0.0] * prompt_loss_len
        + list(advantages)
    )

    if not (
        len(input_ids)
        == len(target_ids)
        == len(padded_logprobs)
        == len(padded_advantages)
    ):
        raise ValueError(
            "OPD datum fields must "
            "have the same length"
        )

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(
            input_ids
        ),
        loss_fn_inputs={
            "target_tokens": np.asarray(
                target_ids,
                dtype=np.int64,
            ),
            "logprobs": np.asarray(
                padded_logprobs,
                dtype=np.float32,
            ),
            "advantages": np.asarray(
                padded_advantages,
                dtype=np.float32,
            ),
        },
    )
```

右移规则与 GRPO 完全一致。prompt 区间的三个 loss 输入继续使用 0 占位，completion 区间一一放入 Student token、Student old logprob 和该 token 的 OPD advantage。

**（6）生成 Student 轨迹并计算 reverse KL**

每个 step 开始时，代码按 `sampler_refresh_steps` 刷新 Student sampler。默认值为 1，因此每一步都使用最新 Student 权重：

```python
if (
    student_sampler is None
    or step % args.sampler_refresh_steps == 0
):
    student_sampler = (
        training_client
        .save_weights_and_get_sampling_client()
    )
```

同步版依次处理当前 batch 的问题。对每个 prompt，Student 先生成 `group_size` 条轨迹，Teacher 再对每条非空 completion 打分：

```python
result = student_sampler.sample(
    prompt=trio.ModelInput.from_ints(
        prompt_ids
    ),
    num_samples=args.group_size,
    sampling_params=sampling_params,
    return_text=False,
).result()

for sequence in result.sequences:
    completion_ids = sequence.tokens
    if not completion_ids:
        continue

    student_lps = [
        float(value)
        for value in sequence.logprobs
    ]
    teacher_lps = completion_teacher_logprobs(
        teacher_client,
        prompt_ids,
        completion_ids,
    )

    reverse_kl = (
        np.asarray(student_lps)
        - np.asarray(teacher_lps)
    )
    advantages = (
        -args.kl_penalty_coef
        * reverse_kl
    )

    datums.append(
        build_opd_datum(
            prompt_ids,
            completion_ids,
            student_lps,
            advantages,
        )
    )
    reverse_kls.extend(reverse_kl.tolist())
    completion_token_counts.append(
        len(completion_ids)
    )
```

`group_size` 在这里扩大同一 prompt 下的 Student 状态覆盖范围。每条轨迹独立得到 Teacher 信号，不进行 GRPO 式的组内中心化。

**（7）更新 Student、记录指标并保存权重**

收集完整个 batch 后，代码执行一次前向反向和一次优化器更新：

```python
if not datums:
    raise RuntimeError(
        "No OPD datums were built"
    )

fwd_bwd = training_client.forward_backward(
    datums,
    loss_fn="importance_sampling",
)
optim = training_client.optim_step(adam)

fwd_bwd_result = fwd_bwd.result()
optim.result()
```

一次 OPD step 的 `tokens/s` 使用 completion token 总数除以整个 step 的耗时。这个耗时同时包含 Student 采样、Teacher logprob、Student 前向反向、优化器更新以及必要的 sampler 刷新：

```python
completion_tokens_total = int(
    sum(completion_token_counts)
)
metrics = {
    "data/datums": len(datums),
    "data/completion_tokens_mean": float(
        np.mean(completion_token_counts)
    ),
    "data/completion_tokens_total": (
        completion_tokens_total
    ),
    "data/completion_tokens_per_second": (
        completion_tokens_total
        / step_elapsed_time
    ),
    "opd/reverse_kl_mean": float(
        np.mean(reverse_kls)
    ),
    "opd/reverse_kl_std": float(
        np.std(reverse_kls)
    ),
    "train/learning_rate": args.learning_rate,
    "time/step_elapsed_time": step_elapsed_time,
}
```

训练结束后保存 Student 的 sampler 权重：

```python
save_result = (
    training_client
    .save_weights_for_sampler(
        args.save_weights_name
    )
    .result()
)
print(f"Saved weights: {save_result.path}")
```

#### 8.2.5 运行同步版与异步版

同步版的一步试验会自动下载一个 DeepMath 分片，并从中抽取最多 20 个 prompt：

```bash
python docs/chapter8/opd/01-demo-sync.py \
    --steps 1 \
    --batch-size 1 \
    --group-size 1 \
    --max-tokens 512 \
    --sample-size 20 \
    --num-shards 1 \
    --swanlab-mode disabled
```

异步版使用相同的算法与参数：

```bash
python docs/chapter8/opd/02-demo-async.py \
    --steps 1 \
    --batch-size 4 \
    --group-size 2 \
    --max-tokens 512 \
    --sample-size 20 \
    --num-shards 1 \
    --swanlab-mode disabled
```

异步 OPD 同时利用两层并发：

| 训练环节 | 同步版 | 异步版 |
| --- | --- | --- |
| 创建 Student / Teacher | 同步 client 接口 | `create_lora_training_client_async()` 与 `create_sampling_client_async()` |
| Student rollout | 逐 prompt 调用 `sample().result()` | batch 内并发 `sample_async()` |
| Teacher 打分 | 逐 completion 调用 `compute_logprobs().result()` | 同一 prompt 内并发 `compute_logprobs_async()` |
| 汇总 batch | 顺序追加 Datum | 两层 `asyncio.gather()` 后统一汇总 |
| Student 更新 | 同步 future + `.result()` | async API 提交后再次 `await` future |
| 程序入口 | `main(args)` | `asyncio.run(main(args))` |

正文只展开同步版，因为它能直接呈现“Student 采样 → Teacher 打分 → reverse KL → Student 更新”的因果顺序。异步版保留同样的 token 对齐、advantage 和优化目标。

示例默认使用 `Qwen/Qwen3.5-4B` 作为 Student，使用 `Qwen/Qwen3.6-27B` 作为 Teacher。实际可用模型应以当前 PyTRIO 服务返回的支持列表为准。训练时应同步观察：

- `opd/reverse_kl_mean`：Student 采样 token 与 Teacher 概率的平均差异；
- `opd/reverse_kl_std`：不同 token 蒸馏信号的离散程度；
- `data/completion_tokens_total`：本 step 完成 Teacher 打分的 token 总量；
- `data/completion_tokens_per_second`：整步 OPD 的有效 completion token 吞吐；
- `trainer/*`：PyTRIO 返回的训练指标；
- 独立任务评测与通用能力评测：确认蒸馏后的真实能力变化。

reverse KL 下降说明 Student 的采样分布正在接近 Teacher。任务正确率仍需通过固定的 held-out 评测确认。出现 loss 波动或能力下降时，应依次检查 token 对齐、Teacher 质量、KL 系数、学习率、sampler 刷新频率和 completion 截断比例。

GRPO 和 OPD 到这里都发生在“模型生成一段回答，外部模块提供训练信号”的单轮结构中。下一节的 Search-R1 会进一步改变轨迹形态：模型在完成回答前可以暂停生成、调用搜索环境、读取 observation，再继续决定下一步动作。

## 推荐学习资源

- [知识蒸馏论文 (Hinton 等, arXiv:1503.02531)](https://arxiv.org/abs/1503.02531)
- [DistilBERT 论文 (arXiv:1910.01108)](https://arxiv.org/abs/1910.01108)
- [DeepSeek-R1 论文 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [GKD 论文 (arXiv:2306.13649)](https://arxiv.org/abs/2306.13649)

## 关联技能点

→ `slm`、`rl-agent`、`prompt-eng`、`decode-strategy`、`cpt`、`llm-system`

