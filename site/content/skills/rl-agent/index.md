+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RL for Agent"
skill_id = "rl-agent"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:14"
version = 5
description = "RL for Agent：用环境反馈与可验证奖励优化大模型 Agent，涵盖 RLHF/RLAIF、GRPO、工具使用与长程任务，含对比表与面试追问链。"
math = false
+++

# RL for Agent

> **等级**：高阶 ｜ **子领域**：模型与推理 ｜ **技能 ID**：`rl-agent`

## 技能概述

把大语言模型当作 Agent 时，仅靠提示词和模仿难以让它在长程、交互式任务里持续正确。**RL for Agent** 用**环境反馈**作为奖励信号，直接优化模型的决策策略：把"回答"看成"动作"，把"任务是否完成"看成"奖励"。典型奖励来源有人类偏好（RLHF）、AI 反馈（RLAIF）、以及**可验证奖励**（verifiable reward，如数学题答案对错、代码单测是否通过）——后者客观、可扩展，是近期推理模型（如 GRPO/RLVR）的关键。难点在于奖励设计、采样效率、长程 credit assignment 与训练稳定性。

主线：**任务环境化 → 奖励设计（可验证优先）→ 策略优化（PPO/GRPO）→ 长程探索与稳定训练**。

```mermaid
flowchart TD
    A[Prompt/任务] --> B[Agent 采样多条回答/轨迹]
    B --> C[环境/验证器打分]
    C --> D{奖励来源}
    D -->|人类偏好| E[Reward Model → RLHF]
    D -->|规则验证| F[Verifiable Reward<br/>答案/单测通过]
    D -->|AI 评判| G[RLAIF]
    E & F & G --> H[策略优化<br/>PPO / GRPO]
    H --> I[更新模型 → 重新采样]
```

## 奖励设计

- **可验证奖励（RLVR）**：答案匹配、单元测试、编译器反馈、数学证明检查——客观且可自动规模化，避免奖励模型被"钻空子"；
- **奖励模型（RM）**：从人类偏好数据学一个打分器（Bradley-Terry 模型），再用它提供密集奖励（RLHF 主流，见 `rl-lib`）；
- **过程奖励（PRM） vs 结果奖励（ORM）**：PRM 给每一步推理打分，credit assignment 更细但标注贵；ORM 只看最终答案，稀疏但易规模化；
- **形状奖励**：格式正确、工具调用合法、步骤数合理等辅助项，缓解稀疏奖励；但要防 reward hacking（模型钻奖励漏洞）；
- **RLAIF**：用更强模型做评判，降低成本，但有偏见传递风险（见 `bench-embodied`）。

## 策略优化算法

| 算法 | 特点 | 适用 |
| --- | --- | --- |
| PPO | 裁剪策略梯度、稳定，需 critic（value model） | RLHF 经典（见 `a2c`/`ppo`） |
| GRPO | 组内相对优势，去掉 critic | 推理模型（DeepSeek-R1 等）省显存 |
| DPO | 直接用偏好对优化，无需在线采样/RM | 离线偏好对齐，简单稳定 |
| RLOO / REINFORCE++ | 多种 on-policy 变体 | 降低方差的取舍 |

**GRPO** 的思路：对同一 prompt 采样一组回答 $\{o_1,\dots,o_G\}$，用组内奖励的均值/标准差归一化得到各回答的优势 $A_i=(r_i-\bar r)/\sigma_r$，不再训练 value 网络，显存与工程复杂度大幅降低，适合"答案可验证"的推理任务。

## Agent 特有问题

- **长程 credit assignment**：几十步工具调用后才成功，奖励要合理回传到早期决策——用过程奖励、GAE、或分段奖励；
- **探索与采样成本**：每个轨迹要多次调用 LLM/工具，rollout 昂贵，需异步采样、批量环境、缓存（见 `llm-system`、`dist-train`）；
- **工具与环境稳定性**：外部 API 失败、结果不确定会污染奖励信号，需要沙箱化、重试、幂等；
- **分布漂移**：策略更新后数据分布变化，on-policy 方法要控制更新幅度（KL 约束、clip），防止崩塌（见 `distribution-shift`）；
- **安全与对齐**：强优化可能诱发欺骗、越权调用，需约束动作空间与人类监督。

## 训练要点

- 先 SFT 预热，再 RL（直接从 base 模型 RL 往往不稳）；
- 控制 KL  penalty 防止策略偏离参考模型太远、输出退化；
- 用可验证任务（数学/代码）作为 RLVR 主力，配合通用 SFT 数据防遗忘；
- 严格评测：固定测试集 + 多次采样（pass@k），区分"真学会"与"记住答案"（见 `bench-embodied`）。

## 面试追问链

1. **Q**：什么是 verifiable reward，为什么重要？
   **A**：能用规则客观验证的奖励（答案对错、单测是否通过）。它客观、抗作弊、可自动规模化，避免了奖励模型的主观偏差与被攻击风险，是训练推理模型的关键。
2. **Q**：GRPO 相比 PPO 省在哪？
   **A**：GRPO 用同一 prompt 采样的组内奖励均值/方差估计优势，不需要训练 value/critic 网络，显存与工程复杂度显著降低。
3. **Q**：ORM 和 PRM 的区别？
   **A**：ORM 只给最终结果奖励，稀疏但易规模化；PRM 给推理每一步打分，credit assignment 更精细但需要过程标注，成本高。
4. **Q**：什么是 reward hacking，如何缓解？
   **A**：模型找到满足奖励但不符合真实目标的漏洞（如背答案、钻格式漏洞）。缓解：用可验证奖励、多角度奖励、KL 约束、对抗检测、人工抽检。
5. **Q**：RLHF 与 DPO 的主要差别？
   **A**：RLHF 要先训奖励模型再在线 RL 优化；DPO 直接用偏好对推导目标函数、离线优化，省去 RM 和在线采样，更简单稳定，但探索能力受限。

<!-- course-full-migration:happy-llm:ch8-8.4 -->
## 第八章 大模型强化学习：8.4 ReTool

#### 8.4 ReTool

> **代码来源：** 本节依据作者开源仓库 [agentic-rl-lab/05-retool](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/05-retool) 中的完整多文件实现整理。正文按照 `prepare_data.py`、`protocol.py`、`sandbox.py`、`rollout.py`、`reward.py`、`train.py`、`eval.py` 与 `analysis.py` 的真实调用链展开。

搜索工具帮助模型获取外部知识，代码解释器则帮助模型完成精确计算、符号操作与枚举验证。模型已经能在提示词或监督数据的引导下调用 Python 工具，但“会调用”还不等于“会在合适的时机调用”。有些问题口算更快，有些问题适合编写短程序，还有些代码执行失败后需要根据错误信息修正。

ReTool 使用强化学习训练这种策略性工具使用能力。模型自主决定是否调用代码解释器、编写什么代码、如何读取执行结果，以及何时给出最终答案。环境只根据最终数学答案提供结果奖励，成功轨迹中的工具决策会随整条轨迹共同得到强化。

> **安全提示：** 配套 `sandbox.py` 只是带资源限制的本地 subprocess，不是可信安全沙箱。模型生成的代码仍能读取当前账号可访问的文件、继承环境变量并访问网络。真实训练应放在一次性容器、低权限虚拟机或专用沙箱服务中，并移除 PyTRIO、SwanLab、SSH 和云服务凭证。

ReTool 的代码链路与 Search-R1 结构相似，但环境从搜索服务换成了 Python 进程：

```text
prepare_data.py / data.py
        ↓ 读取数学题与参考答案
protocol.py
        ↓ 解析 code_interpreter 调用
sandbox.py
        ↓ 执行代码，返回 stdout / stderr / timeout
rollout.py
        ↓ 追加执行结果并继续生成
reward.py
        ↓ 检查最后一个 \boxed{}
train.py
        ↓ feedback mask、PPO、optim_step
eval.py / analysis.py
        ↓ text-only 与 ReTool 对照评测
```

下面仍然顺着实际函数调用解释，而不是只看工具调用的文本格式。

#### 8.4.1 从工具调用格式到工具使用策略

一次典型 ReTool 轨迹如下：

```text
User: 计算满足条件的整数解数量。

Assistant -> code_interpreter(
    "count = ...\nprint(count)"
)
Tool: 37

Assistant: 根据枚举结果，答案为 \boxed{37}
```

如果代码出现错误，模型还可以利用 traceback 自我修正：

```text
Assistant -> code_interpreter("print(sum(values))")
Tool: NameError: name 'values' is not defined

Assistant -> code_interpreter(
    "values = [...]\nprint(sum(values))"
)
Tool: 128

Assistant: \boxed{128}
```

从强化学习角度看，代码、执行错误、数值结果和最终回答共同构成轨迹。代码解释器是环境，Assistant 生成的工具调用与自然语言答案都是动作，stdout 或 stderr 是 observation。

![ReTool 的多轮代码执行与结果奖励](/img/happy-llm/8-images/8-5-retool.png)

ReTool 不需要为“调用了工具”单独加分。最终答案 reward 会通过轨迹级 advantage 传递到前面的代码动作。这样，只有真正帮助任务成功的工具使用方式会得到正向信号，冗余或误导性的调用会随失败轨迹受到抑制。

#### 8.4.2 Cold-start、训练数据与工具协议

原始 ReTool 包含两个阶段：

1. **Cold-start SFT**：使用带代码调用与执行反馈的轨迹，让模型先掌握协议和基本交互形式；
2. **Reinforcement Learning**：模型自主 rollout，通过最终答案 reward 学习何时以及如何使用工具。

Cold-start 的作用是让初始策略产生一定比例的有效工具调用。如果基础模型完全不会输出工具协议，早期轨迹几乎全部失败，GRPO 很难从组内比较中获得有意义的探索信号。

本章代码选择已经具备原生 function calling 能力的 Qwen3.5，并直接展示第二阶段的 PyTRIO 训练，因此没有附带一条专门的 Cold-start SFT 流程。这是教学实现与原论文设置之间的重要边界。更换为缺少工具调用能力的基础模型时，应先准备 SFT 数据，验证合法调用率达到可训练水平，再启动 RL。

RL 数据来自 DAPO-Math-17k。原始题目外面带有要求 `Answer: $Answer` 的统一模板，它会与本节要求的 `\boxed{}` 格式冲突，因此 `prepare_data.py` 先剥掉外层模板，再只保留题目和参考答案：

```python
def normalize_row(
    index: int,
    row: dict[str, Any],
) -> dict[str, Any] | None:
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt:
        return None

    question = strip_dapo_template(
        str(prompt[0].get("content") or "")
    )
    reward_model = row.get("reward_model") or {}
    ground_truth = (
        reward_model.get("ground_truth")
        if isinstance(reward_model, dict)
        else None
    )
    if isinstance(ground_truth, list):
        ground_truth = (
            ground_truth[0] if ground_truth else None
        )
    answer = str(ground_truth or "").strip()
    if not question or not answer:
        return None

    return {
        "id": str(
            row.get("extra_info", {}).get("index")
            or index
        ),
        "question": question,
        "answer": answer,
        "data_source": str(
            row.get("data_source") or "dapo_math"
        ),
    }
```

和 Search-R1 一样，训练样本不含标准代码和工具调用次数。策略必须自己探索是否调用解释器以及生成什么代码。

代码解释器使用结构化工具定义：

```python
CODE_TOOL = {
    "type": "function",
    "function": {
        "name": "code_interpreter",
        "description": (
            "Run Python code and return printed output. "
            "Each execution starts fresh."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string"},
            },
            "required": ["code"],
        },
    },
}
```

`protocol.py` 对工具调用同样采用严格解析。Python 代码可以包含比较符、引号和多行文本，因此这里只校验调用数量、调用位置以及代码是否为空：

```python
def parse_assistant(text: str) -> ParsedAssistant:
    matches = list(TOOL_CALL_PATTERN.finditer(text))
    if not matches:
        kind = (
            "invalid" if "<tool_call>" in text else "answer"
        )
        return ParsedAssistant(
            kind=kind,
            content=text.strip(),
        )

    if len(matches) != 1 or text[matches[0].end():].strip():
        return ParsedAssistant(
            kind="invalid",
            content=text.strip(),
        )

    code = matches[0].group(1).strip()
    if not code:
        return ParsedAssistant(
            kind="invalid",
            content=text.strip(),
        )

    content = text[:matches[0].start()].strip()
    return ParsedAssistant(
        kind="tool",
        content=content,
        code=code,
    )
```

合法输出只允许三种去向：`tool` 进入代码执行环境，`answer` 结束轨迹并接受结果奖励，`invalid` 结束轨迹并按错误答案处理。系统不为格式接近但不完整的工具调用做猜测性修复，否则训练环境中的动作定义会变得不稳定。

rollout 状态机与 Search-R1 相似，只是环境动作从 `search(query)` 换成 `code_interpreter(code)`。每条轨迹都受到以下预算约束：

- 最大代码调用次数；
- 最大 Assistant 轮数；
- 单轮生成与执行结果 token 数；
- 完整轨迹 token 数；
- 单次执行时间；
- 本地执行器并发数。

同一次代码调用不保留 Python 变量和进程状态。模型需要在每次调用中重新定义所需数据，这使轨迹语义更清楚，也减少了不同执行之间的隐式依赖。

#### 8.4.3 执行结果怎样接回真实 token 轨迹

ReTool 也不能把 Assistant 文本 decode 后重新 tokenize。`protocol.py` 使用一个占位 Assistant 提取模板闭合 token，再把实际执行结果对应的 observation token 接到真实 completion 后：

```python
def build_next_prompt(
    tokenizer: Any,
    messages_before_assistant: list[dict[str, Any]],
    previous_prompt_tokens: list[int],
    completion_tokens: list[int],
    next_tool_message: dict[str, Any],
) -> list[int]:
    canonical_prompt = build_prompt(
        tokenizer,
        messages_before_assistant,
    )
    placeholder_message = {
        "role": "assistant",
        "content": "x",
    }
    messages_with_assistant = [
        *messages_before_assistant,
        placeholder_message,
    ]
    canonical_assistant_end = _render_chat(
        tokenizer,
        messages_with_assistant,
        add_generation_prompt=False,
    )

    placeholder_tokens = _encoded_text_tokens(
        tokenizer, "x"
    )
    canonical_action = [
        *canonical_prompt,
        *placeholder_tokens,
    ]
    if canonical_assistant_end[
        :len(canonical_action)
    ] != canonical_action:
        raise ValueError(
            "chat template 无法定位 assistant 结束边界"
            "（占位内容也不匹配）"
        )
    assistant_closing_tokens = canonical_assistant_end[
        len(canonical_action):
    ]

    canonical_next_prompt = build_prompt(
        tokenizer,
        [*messages_with_assistant, next_tool_message],
    )
    if canonical_next_prompt[
        :len(canonical_assistant_end)
    ] != canonical_assistant_end:
        raise ValueError(
            "加入 tool observation 后 chat template 改写了历史消息"
        )
    observation_tokens = canonical_next_prompt[
        len(canonical_assistant_end):
    ]

    overlap = _suffix_prefix_overlap(
        completion_tokens,
        assistant_closing_tokens,
    )
    return [
        *previous_prompt_tokens,
        *completion_tokens,
        *assistant_closing_tokens[overlap:],
        *observation_tokens,
    ]
```

这里使用占位内容，是因为 Qwen chat template 可能把真实采样文本中的 reasoning 与 content 重新分段。占位消息只用于计算固定模板边界，真实模型动作仍始终来自 `completion_tokens`。下一轮 `prompt_tokens` 必须以前一轮的完整 token 为前缀，否则 `train.py` 会拒绝构造 `Datum`。

#### 8.4.4 Outcome reward 与 interpreter feedback mask

本章从最终回答的末尾抽取最后一个 $\boxed{}$，使用 `math_verify` 判断预测值与参考答案是否数学等价：

```python
def extract_last_boxed(text: str) -> str | None:
    marker = "\\boxed{"
    index = text.rfind(marker)
    if index < 0:
        return None

    start = index + len(marker)
    depth = 1
    for position in range(start, len(text)):
        if text[position] == "{":
            depth += 1
        elif text[position] == "}":
            depth -= 1
            if depth == 0:
                return text[start:position]
    return None

def answers_equivalent(
    prediction: str,
    reference: str,
) -> bool:
    try:
        return bool(
            verify(
                parse(f"${reference}$"),
                parse(f"${prediction}$"),
            )
        )
    except Exception:
        return False

def score_answer(
    text: str,
    reference: str,
) -> RewardResult:
    answer = extract_last_boxed(
        text[-ANSWER_WINDOW_CHARS:]
    )
    if answer is None:
        return RewardResult(
            -1.0, False, False, None
        )

    correct = answers_equivalent(
        answer.strip(),
        reference.strip(),
    )
    return RewardResult(
        1.0 if correct else -1.0,
        correct,
        True,
        answer,
    )
```

奖励函数为：

$$R(\tau)=\begin{cases}+1, & \text{最终答案正确},\\ -1, & \text{答案错误或格式无效}.\end{cases}$$

再对同题轨迹计算中心化 advantage：

$$A_i=R(\tau_i)-\bar R.$$

代码执行结果属于环境 observation。它应出现在模型上下文中，同时不能进入策略 loss。ReTool 论文将这一处理称为 interpreter feedback mask，本章采用与 Search-R1 相同的 token 对齐方式：

| token 区域 | 是否保留在上下文 | old logprob | advantage |
| --- | --- | --- | --- |
| 初始 prompt | 是 | 0 | 0 |
| Assistant 推理与代码调用 | 是 | rollout logprob | 轨迹 advantage |
| stdout、stderr 或超时信息 | 是 | 0 | 0 |
| 最终答案 | 是 | rollout logprob | 轨迹 advantage |

配套代码使用 PyTRIO 的 PPO loss：

```python
PPO_LOSS_CONFIG = {
    "clip_low_threshold": 0.8,
    "clip_high_threshold": 1.28,
}

training_client.forward_backward(
    datums,
    loss_fn="ppo",
    loss_fn_config=PPO_LOSS_CONFIG,
).result()
```

原始 ReTool 论文的强化学习阶段使用 PPO。本章保留多轮代码轨迹、结果奖励和 interpreter feedback mask，同时加入同题分组采样与中心化 advantage；因此，训练链路可以概括为“GRPO 构造相对优势，PPO clipping 控制策略更新”。

这里采用非对称概率比边界。旧策略概率比低于 0.8 或高于 1.28 时，PPO 会限制对应更新。无论使用何种 clip 参数，rollout sampler 都需要在每个训练 step 开始前从当前权重刷新。

#### 8.4.5 代码执行环境与安全边界

执行模型生成的代码具有真实风险。本章 `sandbox.py` 使用本地 subprocess，并加入了以下工程限制：

- 使用参数列表启动 Python，不经过 shell；
- 每次调用创建独立进程；
- 设置 wall-clock timeout 与 CPU 时间上限；
- 超时后终止整个子进程组；
- 限制 BLAS 等数值库的线程数；
- stdout 和 stderr 写入临时文件，并限制读回长度；
- 限制并发执行数量；
- 清理可能破坏 chat template 的特殊标记。

执行入口是 `LocalPythonSandbox.run_code()`。模型代码先被嵌入一个设置 CPU 限制的 bootstrap，再通过参数列表传给新的 Python 进程：

```python
def run_code(self, code: str) -> ExecResult:
    started = time.perf_counter()
    self.stats.calls += 1
    bootstrap = _BOOTSTRAP.format(
        cpu=int(self.timeout) + 5,
        code=repr(code),
    )
    env = {
        **os.environ,
        **_CHILD_ENV_OVERRIDES,
    }

    with self._semaphore:
        with (
            tempfile.TemporaryFile() as stdout_file,
            tempfile.TemporaryFile() as stderr_file,
        ):
            process = subprocess.Popen(
                [
                    self.python,
                    "-B",
                    "-c",
                    bootstrap,
                ],
                stdout=stdout_file,
                stderr=stderr_file,
                env=env,
                start_new_session=True,
            )
            timed_out = False
            try:
                returncode = process.wait(
                    timeout=self.timeout
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(
                    process.pid,
                    signal.SIGKILL,
                )
                returncode = None
                process.wait()

            stdout = _truncate_tail(
                _read_capped(stdout_file)
            )
            stderr = _truncate_tail(
                _read_capped(stderr_file)
            )

    latency = time.perf_counter() - started
    ok = not timed_out and returncode == 0
    if timed_out:
        self.stats.timeouts += 1
    elif ok:
        self.stats.successes += 1
    else:
        self.stats.errors += 1
    self.stats.latency_total += latency
    return ExecResult(
        ok,
        stdout,
        stderr,
        returncode,
        timed_out,
        latency,
    )
```

stdout 和 stderr 写入临时文件而不是 `PIPE`，父进程只读取文件尾部的有限字节，因此模型即使持续打印，也不会把全部输出保存在父进程内存中。超时时使用 `start_new_session=True` 创建的独立进程组，随后由 `killpg()` 一次终止整组子进程。

执行结果被统一转换为一条 tool observation：

```python
def format_tool_content(
    self,
    result: ExecResult,
) -> str:
    if result.timed_out:
        return (
            "Error: execution timed out after "
            f"{self.timeout:.0f} seconds."
        )
    if result.ok:
        return sanitize_tool_content(result.stdout)
    if result.stderr:
        return sanitize_tool_content(result.stderr)
    return (
        "Error: process exited with code "
        f"{result.returncode}."
    )
```

成功时返回 stdout，语法错误和运行时异常返回原始 stderr，超时返回固定错误文本。当前 `run_code()` 不会自动替模型补 `print()`，所以 system prompt 明确要求模型打印希望观察的值；没有打印内容时，成功 observation 就是空字符串。

这些措施主要用于控制意外的死循环、输出洪水和资源消耗。它们不能构成可信安全隔离。本地子进程仍可能读取运行账号可访问的文件、访问网络、读取继承的环境变量，或利用宿主环境中的漏洞。

因此，运行 ReTool 前必须遵守以下安全要求：

1. 不要在含有生产凭证、私钥或敏感数据的主机上直接执行模型代码；
2. 使用一次性容器、低权限虚拟机或专用沙箱服务；
3. 默认关闭网络，并设置只读文件系统与最小化可见目录；
4. 移除无关环境变量和云服务凭证；
5. 为 CPU、内存、进程数、磁盘和执行时间设置硬限制；
6. 保存代码、退出状态与资源指标，便于审计异常轨迹。

工具描述中的“independent execution”表示每次调用不共享 Python 状态，它不代表宿主机级安全隔离。教学试跑也应先放入隔离环境。

#### 8.4.6 多轮代码 rollout 怎样推进

`rollout.py` 分开保存可训练的 Assistant 动作、完整轨迹状态和“已经生成、尚未执行”的代码调用：

```python
@dataclass
class AssistantTurn:
    prompt_tokens: list[int]
    completion_tokens: list[int]
    logprobs: list[float]
    text: str

@dataclass
class Trajectory:
    example: MathExample
    group_index: int
    messages: list[dict[str, Any]]
    next_prompt_tokens: list[int] | None = None
    question_index: int = 0
    turns: list[AssistantTurn] = field(
        default_factory=list
    )
    code_calls: int = 0
    final_text: str = ""
    reward: float = -1.0
    advantage: float = 0.0
    valid_format: bool = False
    correct: bool = False
    done: bool = False

@dataclass(frozen=True)
class PendingExecution:
    trajectory: Trajectory
    code: str
    call_id: str
    messages_before_assistant: list[dict[str, Any]]
    assistant_text: str
    prompt_tokens: list[int]
    completion_tokens: list[int]
```

`begin_advance()` 消费一次 Assistant 输出，并决定轨迹是结束还是进入执行环境：

```python
def begin_advance(
    trajectory: Trajectory,
    prompt_tokens: list[int],
    sequence: Any,
    tokenizer: Any,
    config: RolloutConfig,
) -> PendingExecution | None:
    tokens, logprobs, text = read_sequence(
        sequence, tokenizer
    )
    text = text.strip()
    trajectory.turns.append(
        AssistantTurn(
            prompt_tokens,
            tokens,
            logprobs,
            text,
        )
    )
    parsed = parse_assistant(text)

    can_code = (
        parsed.kind == "tool"
        and trajectory.code_calls
        < config.max_code_calls
        and len(trajectory.turns)
        < config.max_assistant_turns
    )
    if not can_code:
        trajectory.messages.append(
            {"role": "assistant", "content": text}
        )
        trajectory.final_text = text
        trajectory.done = True
        return None

    call_id = (
        f"code-{trajectory.question_index}-"
        f"{trajectory.group_index}-"
        f"{trajectory.code_calls + 1}"
    )
    messages_before_assistant = list(
        trajectory.messages
    )
    trajectory.messages.append(
        {"role": "assistant", "content": text}
    )
    return PendingExecution(
        trajectory,
        parsed.code or "",
        call_id,
        messages_before_assistant,
        text,
        prompt_tokens,
        tokens,
    )
```

同一 round 内可能有许多轨迹同时请求执行代码。它们可以并发，但每条轨迹仍必须等待自己的 observation 返回以后才能开始下一轮生成：

```python
async def execute_pending_async(
    pendings: list[PendingExecution],
    sandbox: LocalPythonSandbox,
) -> list[ExecResult]:
    return list(
        await asyncio.gather(
            *(
                sandbox.arun_code(p.code)
                for p in pendings
            )
        )
    )

async def advance_round(
    responses: list[Any],
    requests: list[SampleRequest],
    trajectories: list[Trajectory],
    tokenizer: Any,
    sandbox: LocalPythonSandbox,
    config: RolloutConfig,
    progress_callback: Callable[[int], None] | None,
) -> None:
    pendings: list[PendingExecution] = []
    for request, response in zip(
        requests, responses, strict=True
    ):
        trajectory = trajectories[
            request.trajectory_index
        ]
        pending = begin_advance(
            trajectory,
            request.prompt_tokens,
            response.sequences[0],
            tokenizer,
            config,
        )
        if pending is not None:
            pendings.append(pending)
        elif (
            trajectory.done
            and progress_callback is not None
        ):
            progress_callback(1)

    if not pendings:
        return
    results = await execute_pending_async(
        pendings, sandbox
    )
    for pending, result in zip(
        pendings, results, strict=True
    ):
        finish_advance(
            pending,
            result,
            tokenizer,
            sandbox,
            config,
        )
        if (
            pending.trajectory.done
            and progress_callback is not None
        ):
            progress_callback(1)
```

`finish_advance()` 调用上一节的 `format_tool_content()`，再用 8.4.3 节的 `build_next_prompt()` 构造连续 token。如果执行结果过长，`fit_tool_content()` 会反复保留尾部，因为 traceback 和最终数值通常位于末尾；结果仍放不进轨迹预算时，本条轨迹直接结束。

首轮分支方式与 Search-R1 相同：每个问题只提交一个 prompt，并设置 `num_samples=group_size`。每条返回序列通过 `copy.deepcopy(root)` 变成独立轨迹。执行结果返回以后，各分支的 prompt 已经不同，后续请求全部设置 `num_samples=1`，直到输出最终答案或耗尽代码调用、轮次与 token 预算。

所有轨迹结束以后，状态机才依次调用 `score_trajectory()` 和 `assign_group_advantages()`。因此，一条轨迹的 traceback 可以影响它后续生成的代码，却不会越过轨迹边界影响同组其他分支。

#### 8.4.7 使用 PyTRIO 训练 ReTool

首先，使用当前权重创建采样客户端，并生成同题多轮轨迹：

```python
sampling_client = (
    training_client.save_weights_and_get_sampling_client()
)

trajectories = rollout_batch(
    sampling_client=sampling_client,
    tokenizer=tokenizer,
    sandbox=sandbox,
    examples=batch,
    config=rollout_config,
)
```

`rollout_batch()` 完成以下工作：

1. 第一轮对同一问题采样 `group_size` 个分支；
2. 解析每条分支中的 `code_interpreter` 调用；
3. 并发执行模型代码并追加 tool observation；
4. 对仍未结束的轨迹继续采样；
5. 抽取最终答案，计算 reward 与组内 advantage。

每个训练 step 都重新调用 `save_weights_and_get_sampling_client()`，保证 rollout old logprob 来自更新前的当前策略。如果同题所有轨迹都答对或都答错，中心化 advantage 全为 0，`build_training_datums()` 会跳过这一组；没有剩余 `Datum` 时，本 step 不执行 `optim_step()`。

随后，将每条完整轨迹构造为一个 `Datum`。ReTool 的 `build_datum()` 与 8.3.6 节遵循同一套前缀扩展规则，核心循环如下：

```python
for turn_index, turn in enumerate(trajectory.turns):
    if turn_index == 0:
        delta_observation = turn.prompt_tokens
    elif turn.prompt_tokens[
        :len(full_tokens)
    ] == full_tokens:
        delta_observation = turn.prompt_tokens[
            len(full_tokens):
        ]
    else:
        raise ValueError(
            "下一轮 prompt 不是已有轨迹的前缀扩展"
        )

    full_tokens.extend(delta_observation)
    full_tokens.extend(turn.completion_tokens)
    old_logprobs_by_token.extend(
        [0.0] * len(delta_observation)
    )
    old_logprobs_by_token.extend(turn.logprobs)
    advantages_by_token.extend(
        [0.0] * len(delta_observation)
    )
    advantages_by_token.extend(
        [trajectory.advantage]
        * len(turn.completion_tokens)
    )

input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]
old_logprobs = old_logprobs_by_token[1:]
advantages = advantages_by_token[1:]

datum = trio.Datum(
    model_input=trio.ModelInput.from_ints(
        input_tokens
    ),
    loss_fn_inputs={
        "target_tokens": np.asarray(
            target_tokens, dtype=np.int64
        ),
        "logprobs": np.asarray(
            old_logprobs, dtype=np.float32
        ),
        "advantages": np.asarray(
            advantages, dtype=np.float32
        ),
    },
)
```

`delta_observation` 中包含初始题目、Assistant 结束符以及 stdout、stderr 或 timeout 文本，它们的 advantage 全为 0；Assistant 推理、代码调用与最终答案共享轨迹 advantage。这就是 interpreter feedback mask 的实际代码形态。

由于轨迹长度差异较大，代码再进行动态 micro-batch 装箱：

```python
datums = build_training_datums(trajectories)
micro_batches = pack_micro_batches(datums)

for micro_batch in micro_batches:
    weighted = weight_micro_batch_for_global_mean(
        micro_batch,
        total_samples=len(trajectories),
    )
    training_client.forward_backward(
        weighted,
        loss_fn="ppo",
        loss_fn_config=PPO_LOSS_CONFIG,
    ).result()

if micro_batches:
    training_client.optim_step(adam_params).result()
```

PyTRIO 会对单次 `forward_backward()` 中的样本取平均。不同 micro-batch 大小不一致时，直接累积会放大小批次的权重。本章按照每个 micro-batch 样本数占全局轨迹数的比例缩放 advantage：

$$\sum_k \frac{n_k}{N}\mathrm{mean}(\mathcal L_k) = \mathrm{mean}(\mathcal L_{\mathrm{global}}).$$

这样，动态拆批只改变执行方式，不改变全局样本平均的梯度含义。

#### 8.4.8 运行与评测 ReTool

配套目录包含以下文件：

| 文件 | 作用 |
| --- | --- |
| `prepare_data.py` | 准备 DAPO-Math-17k 训练集与 dev 集 |
| `data.py` | 加载统一数学样本 |
| `protocol.py` | 定义代码工具和多轮消息协议 |
| `sandbox.py` | 执行 Python 代码并记录资源指标 |
| `rollout.py` | 执行多轮“生成—运行—观察”状态机 |
| `reward.py` | 抽取 $\boxed{}$ 并做数学等价判定 |
| `train.py` | 构造 feedback mask、micro-batch 并执行 PPO |
| `eval.py` | 统一评测 text-only 与 ReTool 模式 |
| `analysis.py` | 汇总不同 checkpoint 的指标 |

`prepare_data.py` 生成的 DAPO-Math-17k `train.jsonl` 用于 RL，并另外切出 50 道 `dev.jsonl` 做快速检查。正式的 `eval.py` 使用固定 30 道 AIME 2025，避免直接在训练题上报告结果。

在 ReTool 模式下，每道题的 `val_n` 条候选仍由同一个多轮状态机生成：

```python
config = RolloutConfig(
    group_size=args.val_n,
    max_code_calls=args.max_code_calls,
    max_assistant_turns=args.max_assistant_turns,
    max_trajectory_tokens=(
        args.max_trajectory_tokens
    ),
    max_assistant_tokens=args.max_assistant_tokens,
    max_tool_response_tokens=(
        args.max_tool_response_tokens
    ),
    temperature=args.temperature,
    top_p=args.top_p,
    seed=args.seed,
)

trajectories = await rollout_batch_async(
    sampling_client,
    tokenizer,
    sandbox,
    examples,
    config,
)
```

`text-only` 模式则不注册代码工具，直接对同一题采样 `val_n` 个单轮答案。两种模式最终都写出逐题 JSONL，并汇总：

- `Average@N`：全部生成结果中的平均正确率；
- `Pass@N`：至少有一条候选答对的问题比例；
- `format_rate`：能够抽取合法 `\boxed{}` 的比例；
- `mean_code_calls` 与 `mean_turns`：工具成本和轨迹长度。

因此，比较 checkpoint 时至少需要固定题集、`val_n`、temperature、top-p、最大轨迹长度和答案抽取逻辑；比较 text-only 与 ReTool 时，还要额外报告执行延迟和代码调用数。

首先准备数据：

```bash
python docs/chapter8/retool/prepare_data.py
```

确认代码执行器位于隔离环境后，再进行一步试跑：

```bash
python docs/chapter8/retool/train.py \
    --max-steps 1 \
    --questions-per-batch 1 \
    --group-size 4 \
    --max-code-calls 2 \
    --sandbox-workers 2 \
    --swanlab-mode disabled
```

准备好 AIME 2025 本地数据后，可以先跑无工具对照，再跑相同采样参数的 ReTool 评测：

```bash
python docs/chapter8/retool/eval.py \
    --mode text-only \
    --val-n 12 \
    --temperature 1.0 \
    --top-p 0.7 \
    --output docs/chapter8/retool/eval-results/aime25-text-only-base.jsonl

python docs/chapter8/retool/eval.py \
    --mode retool \
    --val-n 12 \
    --temperature 1.0 \
    --top-p 0.7 \
    --output docs/chapter8/retool/eval-results/aime25-retool-base.jsonl
```

评测训练后的模型时，为两条命令增加相同的 `--model-path trio://...`。只有 Base Model、checkpoint、text-only 和 ReTool 使用同一套采样设置时，差异才可以归因于训练或工具环境。

训练指标应同时覆盖任务、策略和环境三个层面：

- **任务结果**：正确率、合法 $\boxed{}$ 比例、退化组比例；
- **工具行为**：代码调用率、每条轨迹平均调用次数、零调用正确率；
- **自我修正**：首次执行报错后重试并最终答对的比例；
- **环境状态**：执行成功率、异常率、超时率、平均 latency；
- **策略稳定性**：PPO probability ratio、clip fraction、response length；
- **系统效率**：rollout、执行器、远端训练和 checkpoint 各阶段耗时。

评测时可以分别运行 text-only 与 ReTool 模式。两者需要使用同一批问题、相同采样参数和相同答案判定器，才能看出工具环境带来的净收益。工具模式还应报告额外延迟与执行成本，因为准确率提升通常伴随更多环境调用。

至此，我们已经从 GRPO 的单轮结果奖励、OPD 的逐 token Teacher 反馈，走到了 Search-R1 与 ReTool 的多轮环境交互。下面的本章小结会把四个模块重新收束到同一条“rollout—反馈—advantage—策略更新”数据流中。


## 本章小结

本章从 GRPO 出发，逐步建立了一条可以扩展到 Agent 的大模型强化学习路径。

GRPO 使用同题多次采样构造组内相对优势，省去了单独训练 Value Model 的过程。它把算法拆成清晰的三层：策略生成 rollout，环境给出 reward，更新 loss 根据新旧策略概率比优化模型。正确的 reward、token 对齐和 on-policy sampler 刷新共同决定训练是否有效。

OPD 保留 on-policy rollout，将规则奖励替换为 Teacher 对 Student 轨迹的逐 token 概率反馈。reverse KL 为每个动作提供稠密信号，使小模型可以在自身会访问的状态上学习 Teacher 能力。Teacher 与 Student 的 tokenizer、推理模式和能力互补关系需要在训练前验证。

Search-R1 与 ReTool 进一步把轨迹扩展为多轮环境交互。搜索结果和代码执行结果进入上下文，却通过 observation mask 排除在策略 loss 之外；模型生成的搜索词、代码、推理和最终答案共享轨迹级结果信号。两者都复用了 GRPO 的分组采样与相对优势，只替换了工具协议、环境实现和 reward。

四个示例最终汇合为同一条 PyTRIO 数据流：

$$\text{当前策略}\rightarrow\text{多样化 rollout}\rightarrow\text{环境或 Teacher 反馈}\rightarrow\text{token-level advantage}\rightarrow\text{策略更新}\rightarrow\text{新策略}.$$

掌握这条数据流后，新的 Agentic RL 任务可以从五个问题开始设计：

1. Agent 可以执行哪些动作，环境会返回什么 observation？
2. 一条轨迹在什么条件下结束，预算如何限制？
3. reward 能否稳定反映最终任务目标？
4. 哪些 token 属于策略动作，哪些 token 必须被 mask？
5. rollout、旧 logprob、advantage 与当前权重是否严格对齐？

当这五个问题都有可验证的答案时，一个工具 Demo 才具备进入强化学习训练的基础。

> **继续学习：** 受篇幅和章节定位限制，本章集中介绍了 GRPO、OPD、Search-R1 与 ReTool，仍有许多 Agentic RL 方法和交互环境无法逐一展开。如果你希望继续学习 OPSD、DAPO、GSPO、ALFWorld 等内容，可以前往作者持续维护的 [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab)。仓库将继续整理相关算法的原理、可运行代码与真实训练过程。


## 参考资料

1. Shao, Z. et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 2024.
2. Schulman, J. et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
3. Agarwal, R. et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). 2023.
4. Li, Y. et al. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016). 2026.
5. Sun, J. et al. [EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models](https://arxiv.org/abs/2607.11012). 2026.
6. Jin, B. et al. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). 2025.
7. Feng, J. et al. [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). 2025.
8. PyTRIO. [Loss Function Guide](https://docs.pytrio.com/docs/guide/loss_fn).
9. PyTRIO. [Search-R1 Example](https://docs.pytrio.com/docs/example/search-r1).
10. Agentic-RL Lab (不要葱姜蒜). [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 本章小结

本章从 GRPO 出发，逐步建立了一条可以扩展到 Agent 的大模型强化学习路径。

GRPO 使用同题多次采样构造组内相对优势，省去了单独训练 Value Model 的过程。它把算法拆成清晰的三层：策略生成 rollout，环境给出 reward，更新 loss 根据新旧策略概率比优化模型。正确的 reward、token 对齐和 on-policy sampler 刷新共同决定训练是否有效。

OPD 保留 on-policy rollout，将规则奖励替换为 Teacher 对 Student 轨迹的逐 token 概率反馈。reverse KL 为每个动作提供稠密信号，使小模型可以在自身会访问的状态上学习 Teacher 能力。Teacher 与 Student 的 tokenizer、推理模式和能力互补关系需要在训练前验证。

Search-R1 与 ReTool 进一步把轨迹扩展为多轮环境交互。搜索结果和代码执行结果进入上下文，却通过 observation mask 排除在策略 loss 之外；模型生成的搜索词、代码、推理和最终答案共享轨迹级结果信号。两者都复用了 GRPO 的分组采样与相对优势，只替换了工具协议、环境实现和 reward。

四个示例最终汇合为同一条 PyTRIO 数据流：

$$\text{当前策略}\rightarrow\text{多样化 rollout}\rightarrow\text{环境或 Teacher 反馈}\rightarrow\text{token-level advantage}\rightarrow\text{策略更新}\rightarrow\text{新策略}.$$

掌握这条数据流后，新的 Agentic RL 任务可以从五个问题开始设计：

1. Agent 可以执行哪些动作，环境会返回什么 observation？
2. 一条轨迹在什么条件下结束，预算如何限制？
3. reward 能否稳定反映最终任务目标？
4. 哪些 token 属于策略动作，哪些 token 必须被 mask？
5. rollout、旧 logprob、advantage 与当前权重是否严格对齐？

当这五个问题都有可验证的答案时，一个工具 Demo 才具备进入强化学习训练的基础。

> **继续学习：** 受篇幅和章节定位限制，本章集中介绍了 GRPO、OPD、Search-R1 与 ReTool，仍有许多 Agentic RL 方法和交互环境无法逐一展开。如果你希望继续学习 OPSD、DAPO、GSPO、ALFWorld 等内容，可以前往作者持续维护的 [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab)。仓库将继续整理相关算法的原理、可运行代码与真实训练过程。


## 参考资料

1. Shao, Z. et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 2024.
2. Schulman, J. et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
3. Agarwal, R. et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). 2023.
4. Li, Y. et al. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016). 2026.
5. Sun, J. et al. [EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models](https://arxiv.org/abs/2607.11012). 2026.
6. Jin, B. et al. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). 2025.
7. Feng, J. et al. [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). 2025.
8. PyTRIO. [Loss Function Guide](https://docs.pytrio.com/docs/guide/loss_fn).
9. PyTRIO. [Search-R1 Example](https://docs.pytrio.com/docs/example/search-r1).
10. Agentic-RL Lab (不要葱姜蒜). [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 本章小结

本章从 GRPO 出发，逐步建立了一条可以扩展到 Agent 的大模型强化学习路径。

GRPO 使用同题多次采样构造组内相对优势，省去了单独训练 Value Model 的过程。它把算法拆成清晰的三层：策略生成 rollout，环境给出 reward，更新 loss 根据新旧策略概率比优化模型。正确的 reward、token 对齐和 on-policy sampler 刷新共同决定训练是否有效。

OPD 保留 on-policy rollout，将规则奖励替换为 Teacher 对 Student 轨迹的逐 token 概率反馈。reverse KL 为每个动作提供稠密信号，使小模型可以在自身会访问的状态上学习 Teacher 能力。Teacher 与 Student 的 tokenizer、推理模式和能力互补关系需要在训练前验证。

Search-R1 与 ReTool 进一步把轨迹扩展为多轮环境交互。搜索结果和代码执行结果进入上下文，却通过 observation mask 排除在策略 loss 之外；模型生成的搜索词、代码、推理和最终答案共享轨迹级结果信号。两者都复用了 GRPO 的分组采样与相对优势，只替换了工具协议、环境实现和 reward。

四个示例最终汇合为同一条 PyTRIO 数据流：

$$\text{当前策略}\rightarrow\text{多样化 rollout}\rightarrow\text{环境或 Teacher 反馈}\rightarrow\text{token-level advantage}\rightarrow\text{策略更新}\rightarrow\text{新策略}.$$

掌握这条数据流后，新的 Agentic RL 任务可以从五个问题开始设计：

1. Agent 可以执行哪些动作，环境会返回什么 observation？
2. 一条轨迹在什么条件下结束，预算如何限制？
3. reward 能否稳定反映最终任务目标？
4. 哪些 token 属于策略动作，哪些 token 必须被 mask？
5. rollout、旧 logprob、advantage 与当前权重是否严格对齐？

当这五个问题都有可验证的答案时，一个工具 Demo 才具备进入强化学习训练的基础。

> **继续学习：** 受篇幅和章节定位限制，本章集中介绍了 GRPO、OPD、Search-R1 与 ReTool，仍有许多 Agentic RL 方法和交互环境无法逐一展开。如果你希望继续学习 OPSD、DAPO、GSPO、ALFWorld 等内容，可以前往作者持续维护的 [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab)。仓库将继续整理相关算法的原理、可运行代码与真实训练过程。


## 参考资料

1. Shao, Z. et al. [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300). 2024.
2. Schulman, J. et al. [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). 2017.
3. Agarwal, R. et al. [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://arxiv.org/abs/2306.13649). 2023.
4. Li, Y. et al. [Rethinking On-Policy Distillation of Large Language Models: Phenomenology, Mechanism, and Recipe](https://arxiv.org/abs/2604.13016). 2026.
5. Sun, J. et al. [EasyOPD: An Easy-to-use On-Policy Distillation Framework for Large Language Models](https://arxiv.org/abs/2607.11012). 2026.
6. Jin, B. et al. [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516). 2025.
7. Feng, J. et al. [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://arxiv.org/abs/2504.11536). 2025.
8. PyTRIO. [Loss Function Guide](https://docs.pytrio.com/docs/guide/loss_fn).
9. PyTRIO. [Search-R1 Example](https://docs.pytrio.com/docs/example/search-r1).
10. Agentic-RL Lab (不要葱姜蒜). [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab).

## 推荐学习资源

- [DeepSeek-R1 论文 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [GRPO 论文 DeepSeekMath (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [RLHF 综述 (arXiv:2307.09288)](https://arxiv.org/abs/2307.09288)
- [InstructGPT (arXiv:2203.02155)](https://arxiv.org/abs/2203.02155)
- [OpenRLHF 开源框架](https://github.com/OpenLLMAI/OpenRLHF)

## 关联技能点

→ `prompt-eng`、`offline-rl`、`a2c`、`dqn`、`agent-lowcode`、`bench-embodied`

