+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可验证奖励 RL"
skill_id = "rlvr"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:14"
version = 4
description = "可验证奖励强化学习：数学/代码 verifier、GRPO、拒绝采样与 STaR/ReST 数据飞轮。"
math = true
+++

# 可验证奖励 RL

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`rlvr`

## 技能概述

RLVR（Reinforcement Learning with Verifiable Rewards）把奖励定义为可由规则、单测或符号等价检查的客观结果，从而在数学、代码、逻辑推理等任务上摆脱人工偏好标注。它通常与 GRPO、拒绝采样、STaR/ReST 数据飞轮组合：模型生成多条候选，verifier 筛选正确答案，再把正确轨迹用于监督或强化更新。

主线：**生成候选 → verifier 判定 → 组内相对优势 → 策略更新 → 正确轨迹回流 SFT**。

```mermaid
flowchart TD
    A[问题 x] --> B[策略采样 G 条解答 y_i]
    B --> C[Verifier 给出 r_i]
    C --> D[组内归一化优势 A_i]
    D --> E[GRPO/PPO 更新策略]
    E --> F[收集正确轨迹]
    F --> G[拒绝采样 SFT / STaR 迭代]
    G --> B
```

## 核心机制

### 1. 可验证奖励

对问题 $x$ 和答案 $y$：
$$
r(x,y)=\mathbf{1}[\mathrm{Verify}(x,y)=1]
$$

- 数学题：符号等价、数值精度、证明步骤检查。
- 代码题：单测通过率、编译状态、运行时约束。
- 逻辑题：规则引擎或形式化求解器。
- Agent 任务：环境状态是否达成目标。

可验证不等于无噪声：verifier 覆盖不全、答案格式错误、单测过弱都会产生假阳性/假阴性。

### 2. GRPO 的组内相对优势

GRPO 对同一个问题采样一组答案 $\{y_1,\dots,y_G\}$，用组内奖励均值与标准差归一化：
$$
\hat A_i=\frac{r_i-\mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)+\epsilon}
$$

它不需要单独训练 critic，适合奖励稀疏但可批量验证的场景。目标仍保留 KL 正则：
$$
J(\theta)=\mathbb{E}\Big[\frac{1}{G}\sum_i \hat A_i\Big]-\beta\,\mathrm{KL}(\pi_\theta\Vert\pi_{\mathrm{ref}})
$$

### 3. STaR / ReST 数据飞轮

- **STaR**：模型给出推理，正确则保留；错误时补充提示再生成 rationale，迭代自举。
- **ReST**：采样多个响应，筛选高奖励响应做 SFT，再重复采样与筛选。
- **拒绝采样 SFT**：用当前策略大量采样，只保留 verifier 通过的轨迹微调。

三者共同点是：把验证器变成数据筛选器，使模型能力逐步滚雪球。

## 代码骨架

```python
def reward_fn(problem, completion):
    if problem.type == "math":
        return float(math_verifier.equal(completion.answer, problem.answer))
    if problem.type == "code":
        return code_verifier.pass_rate(completion.code, problem.tests)
    raise ValueError("unsupported task")

def grpo_group_advantages(rewards, eps=1e-6):
    r = torch.tensor(rewards, dtype=torch.float32)
    return (r - r.mean()) / (r.std(unbiased=False) + eps)

def rlvr_step(policy, ref_policy, problems, group_size=8):
    for p in problems:
        samples = [policy.sample(p.prompt) for _ in range(group_size)]
        rewards = [reward_fn(p, s) for s in samples]
        adv = grpo_group_advantages(rewards)
        yield policy.grpo_loss(samples, adv, ref_policy, beta=0.02)
```

工程注意：
- 同题组内采样要保证温度足够高，否则奖励全 0 或全 1 时优势信号消失。
- 对格式错误做单独诊断，避免模型能力被解析失败掩盖。
- 保留难度分层，过简单题对梯度贡献有限。
- 持续监控 verifier 误判率，防止 reward hacking。

## 对比表

| 方法 | 奖励来源 | 标注成本 | 适用任务 | 主要风险 |
|---|---|---:|---|---|
| SFT | 示范答案 | 高 | 通用任务 | 上限受数据限制 |
| RLHF | 人类偏好 | 高 | 开放生成 | 偏好噪声、奖励误泛化 |
| RLVR | 自动验证器 | 低到中 | 数学/代码/规则任务 | verifier 覆盖不足 |
| DPO | 偏好对 | 中 | 对齐任务 | 离线分布约束 |
| GRPO | 组内可验证奖励 | 低到中 | 推理任务 | 全对/全错组无梯度 |

## 面试追问链

- **Q：RLVR 为什么在推理任务上有效？** → 正确性可以自动验证，奖励噪声低，能大规模采样并筛出高质量推理轨迹。
- **Q：RLVR 和 RLHF 的核心区别？** → RLVR 依赖客观 verifier，RLHF 依赖人类偏好或奖励模型。
- **Q：GRPO 为什么不需要 critic？** → 它用同一问题组内奖励的相对优势估计 baseline，减少价值网络训练成本。
- **Q：一组样本全对或全错怎么办？** → 优势接近零，应过滤或调整采样温度/题目难度，避免浪费计算。
- **Q：STaR/ReST 为什么能持续改进？** → 正确轨迹回流 SFT 提升策略，策略再采样出更多正确轨迹，形成正反馈。
- **Q：如何防止 verifier hacking？** → 多 verifier 交叉验证、隐藏测试、过程检查、人工抽检与对抗样本。

<!-- course-full-migration:happy-llm:ch8-8.3 -->
## 第八章 大模型强化学习：8.3 Search-R1

#### 8.3 Search-R1

> **代码来源：** 本节依据作者开源仓库 [agentic-rl-lab/03-search-r1](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/03-search-r1) 中的完整多文件实现整理。正文按照 `prepare_data.py`、`protocol.py`、`search.py`、`rollout.py`、`reward.py`、`train.py`、`eval.py` 与 `analyse.py` 的真实调用链展开。

大语言模型内部存储了大量知识，但这些知识受训练数据时间范围、参数容量和长尾覆盖率限制。检索增强生成（Retrieval-Augmented Generation，RAG）通常由系统预先检索文档，再把结果交给模型回答。Search-R1 将搜索决策交给模型：模型可以判断何时搜索、搜索什么、是否需要根据新证据继续搜索，以及何时结束并给出答案。

这项变化使一次回答成为多轮轨迹：

$$\tau=(x,a_1,o_1,a_2,o_2,\ldots,a_T),$$

其中， $a_t$ 是模型生成的搜索调用或最终回答， $o_t$ 是搜索环境返回的 observation。模型只有在完成整条轨迹后才能获得结果奖励，GRPO 再把成功搜索路径与失败路径区分开。

配套实现不是一个孤立的训练脚本，而是一条由 9 个文件共同组成的执行链。阅读代码时，可以先抓住下面这条主线：

```text
prepare_data.py / data.py
        ↓ 读取问题与参考答案
protocol.py
        ↓ 构造 prompt、解析 search 调用
search.py
        ↓ 执行检索并返回 observation
rollout.py
        ↓ 生成完整多轮轨迹、reward 与组内 advantage
train.py
        ↓ observation mask、Datum、importance_sampling、optim_step
eval.py / analyse.py
        ↓ 固定环境评测与结果汇总
```

真正被训练的是语言模型生成的 Assistant token。`search.py` 负责的搜索服务属于环境，`protocol.py` 负责把模型动作和环境 observation 接成连续轨迹，`rollout.py` 负责调度两者，`train.py` 最后才把轨迹转换成 PyTRIO 可以更新的 `Datum`。下面按照这条真实调用链展开代码。

#### 8.3.1 从固定检索到自主搜索

Search-R1 的训练样本只包含问题和参考答案，不包含人工编写的搜索词，也不包含标准搜索轨迹。`prepare_data.py` 将 NQ 与 HotpotQA 的原始字段统一为下面的 JSONL 结构：

```json
{"id":"...","question":"...","answers":["..."],"data_source":"nq"}
```

清洗逻辑只保留可用于结果奖励的字段：

```python
def normalize_row(row: dict[str, Any]) -> dict[str, Any] | None:
    question = str(row.get("question") or "").strip()
    answers = extract_answers(row)
    if not question or not answers:
        return None
    return {
        "id": str(row.get("id") or ""),
        "question": question,
        "answers": answers,
        "data_source": str(
            row.get("data_source") or "unknown"
        ),
    }
```

`data.py` 再将每一行转换为 `SearchExample`：

```python
@dataclass(frozen=True)
class SearchExample:
    id: str
    question: str
    answers: list[str]
    data_source: str
```

这个数据边界很重要。搜索 query、搜索次数和证据使用方式都必须由当前策略在 rollout 中自己探索；如果训练集已经给出了固定检索轨迹，任务就更接近轨迹模仿，而不是本节讨论的 Search-R1。

固定 RAG 与 Search Agent 的差异可以从表 8.3 中看出。

| 环节 | 固定 RAG | Search-R1 |
| --- | --- | --- |
| 是否检索 | 由外部流程决定 | 模型根据当前状态决定 |
| 检索词 | 预设或单次生成 | 可根据 observation 多次改写 |
| 检索轮数 | 通常固定 | 由策略决定，受最大次数约束 |
| 训练对象 | 回答模型或检索器 | 搜索动作与最终回答的统一策略 |
| 奖励 | 常见为监督答案 loss | 完整轨迹的结果奖励 |

例如，问题“《小王子》的作者出生在哪个国家？”需要先确定作者，再查询作者的出生地。模型可以形成下面的轨迹：

```text
User: What country was the author of The Little Prince born in?

Assistant -> search("The Little Prince author")
Tool: Antoine de Saint-Exupéry ...

Assistant -> search("Antoine de Saint-Exupéry birthplace country")
Tool: He was born in Lyon, France ...

Assistant: Answer: France
```

第二次搜索词依赖第一次 observation，因此无法在 rollout 开始前一次性确定。训练代码需要维护环境状态，并在每个 assistant turn 后解析模型动作。

![Search-R1 的多轮搜索与 observation mask](/img/happy-llm/8-images/8-4-search-r1.png)

Search-R1 论文使用 `<search>... </search>` 和 `<information>... </information>` 等文本标签表示动作与观察。本章使用 Qwen3.5-4B 模型，采用模型原生 function calling 模板：

```python
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web for evidence.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
}
```

两种协议承载相同的强化学习语义：Assistant 输出可训练动作，搜索后端返回环境 observation。使用原生模板可以减少模型基础能力与工具格式之间的冲突，也能保留结构化的工具消息。

定义工具以后，还必须把模型输出严格解析为三种状态：合法搜索、最终回答或非法输出。`protocol.py` 的解析器要求一轮中只能出现一次完整的 `search` 调用，并且工具调用后不能再夹带最终答案：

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

    query = matches[0].group(1).strip()
    if not query or "<" in query or ">" in query:
        return ParsedAssistant(
            kind="invalid",
            content=text.strip(),
        )

    content = text[:matches[0].start()].strip()
    return ParsedAssistant(
        kind="tool",
        content=content,
        query=query,
    )
```

这里没有单独定义“停止”动作。只要输出中不存在合法工具调用，本轮就作为最终回答结束；之后由 `reward.py` 检查它是否符合 `Answer: <short answer>`。包含残缺 `<tool_call>` 的输出会被标记为 `invalid`，同样结束轨迹并得到格式惩罚。

#### 8.3.2 搜索后端怎样变成环境 observation

`search.py` 提供 DeepSeek Search、Wikipedia 和知乎三个后端。rollout 不直接依赖任何 HTTP 响应格式，而只依赖统一的 `SearchResult`：

```python
@dataclass(frozen=True)
class SearchItem:
    title: str
    content: str
    source: str | None = None
    url: str | None = None

@dataclass(frozen=True)
class SearchResult:
    ok: bool
    items: list[SearchItem]
    latency: float
    status: int | None = None
    error: str | None = None
```

训练入口根据命令行参数创建后端，后面的状态机始终调用同一个 `search(query)` 接口：

```python
def create_search_client(
    backend: str,
    env_path: str | Path | None = None,
    *,
    model: str = "deepseek-v4-flash",
    timeout: float | None = None,
) -> SearchClient:
    resolved_timeout = resolve_search_timeout(
        backend, timeout
    )
    if backend == "deepseek":
        return DeepSeekSearchClient.from_env(
            env_path,
            model=model,
            timeout=resolved_timeout,
        )
    if backend == "wikipedia":
        return WikipediaSearchClient(
            timeout=resolved_timeout
        )
    if backend == "zhihu":
        return ZhihuSearchClient.from_env(
            env_path,
            timeout=resolved_timeout,
        )
    raise ValueError(f"不支持的搜索后端: {backend}")
```

以无需密钥的 Wikipedia 后端为例，真正的检索发生在 `_request()` 中。一次 API 请求同时完成全文搜索，并取回前三个页面的标题、正文摘要和 URL：

```python
def _request(
    self,
    query: str,
    started: float,
) -> SearchResult:
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": 3,
            "prop": "extracts|info",
            "explaintext": 1,
            "exintro": 1,
            "exchars": 1200,
            "inprop": "url",
            "redirects": 1,
            "utf8": 1,
        }
    )
    request = urllib.request.Request(
        f"{WIKIPEDIA_SEARCH_ENDPOINT}?{params}",
        headers={
            "Accept": "application/json",
            "Accept-Encoding": "gzip",
            "User-Agent": WIKIPEDIA_USER_AGENT,
        },
    )
    with urllib.request.urlopen(
        request,
        timeout=self.timeout,
    ) as response:
        body = response.read()
        if response.headers.get(
            "Content-Encoding"
        ) == "gzip":
            body = gzip.decompress(body)
        payload = json.loads(body.decode("utf-8"))
        pages = payload.get("query", {}).get(
            "pages", []
        )
        if not isinstance(pages, list):
            raise TypeError(
                "Wikipedia 搜索响应 pages 不是列表"
            )
        if any(
            not isinstance(page, dict)
            for page in pages
        ):
            raise TypeError(
                "Wikipedia 搜索响应 page 不是对象"
            )
        ordered_pages = sorted(
            pages,
            key=lambda page: int(
                page.get("index", 1_000_000)
            ),
        )
        items = [
            SearchItem(
                title=str(
                    page.get("title") or "Untitled"
                ).strip(),
                content=str(
                    page.get("extract") or ""
                ).strip(),
                source="Wikipedia",
                url=str(
                    page.get("fullurl") or ""
                ).strip(),
            )
            for page in ordered_pages
            if str(page.get("extract") or "").strip()
        ]
        return SearchResult(
            ok=True,
            items=items,
            latency=time.perf_counter() - started,
            status=response.status,
        )
```

外层 `search()` 还负责请求限速、timeout、429 与 5xx 的有限重试，并累计成功率和 latency。重试后仍失败时，它不会让整个 rollout 抛异常退出，而是返回 `SearchResult(ok=False, error=...)`。`rollout.py` 会把错误文本也作为 observation 交给模型，因此模型可以继续回答或改写 query。

不同后端的结果最终都被格式化为可读证据：

```text
[1] Title: ...
    Content: ...
    Source: ...
    URL: ...
```

只返回标题或链接通常不够，因为模型真正需要的是能够支持下一步推理的 `content`。`max_tool_response_tokens` 和 `max_trajectory_tokens` 会在 observation 接入轨迹前再次限制证据长度。

#### 8.3.3 多轮 rollout 状态机

单轮 GRPO 只需一次 `sample()`。Search-R1 每条轨迹都可能经历不同数量的搜索调用，训练器需要反复执行“生成—解析—调用环境—追加 observation”。

本章将一条轨迹保存为 `Trajectory`：

```python
@dataclass
class AssistantTurn:
    prompt_tokens: list[int]
    completion_tokens: list[int]
    logprobs: list[float]
    text: str

@dataclass
class Trajectory:
    example: SearchExample
    group_index: int
    messages: list[dict[str, Any]]
    next_prompt_tokens: list[int] | None = None
    question_index: int = 0
    turns: list[AssistantTurn] = field(default_factory=list)
    search_calls: int = 0
    final_text: str = ""
    reward: float = -0.1
    advantage: float = 0.0
    valid_format: bool = False
    exact_match: bool = False
    done: bool = False
```

其中，每个 `AssistantTurn` 记录本轮采样前的完整 prompt、模型生成 token 和对应旧策略 logprob。搜索结果存在 `messages` 和下一轮 prompt 中，但它没有 rollout logprob，因为这些 token 来自环境。

真正向 PyTRIO 发请求的是 `sample_requests_async()`。同一轮中，不同问题或已经分叉的不同轨迹可以并发采样：

```python
async def sample_requests_async(
    sampling_client: Any,
    requests: list[SampleRequest],
    config: RolloutConfig,
    tokenizer: Any,
) -> list[Any]:
    tasks = []
    for request in requests:
        params = trio.SamplingParams(
            max_tokens=request.max_tokens,
            seed=request.seed,
            stop=stop_sequences(tokenizer),
            temperature=config.temperature,
            top_p=config.top_p,
        )
        tasks.append(
            sampling_client.sample_async(
                prompt=trio.ModelInput.from_ints(
                    request.prompt_tokens
                ),
                num_samples=request.num_samples,
                sampling_params=params,
                return_text=True,
            )
        )
    return list(await asyncio.gather(*tasks))
```

采样返回后，`consume_assistant()` 先保存原始 token 与 old logprob，再调用上一节的协议解析器。合法搜索会变成 `PendingSearch`；最终回答、非法格式或预算耗尽都会结束当前轨迹：

```python
def consume_assistant(
    trajectory: Trajectory,
    prompt_tokens: list[int],
    sequence: Any,
    tokenizer: Any,
    config: RolloutConfig,
) -> PendingSearch | None:
    tokens, logprobs, text = read_sequence(
        sequence, tokenizer
    )
    trajectory.turns.append(
        AssistantTurn(
            prompt_tokens,
            tokens,
            logprobs,
            text,
        )
    )
    parsed = parse_assistant(text)

    can_search = (
        parsed.kind == "tool"
        and trajectory.search_calls
        < config.max_search_calls
        and len(trajectory.turns)
        < config.max_assistant_turns
    )
    if not can_search:
        trajectory.messages.append(
            {"role": "assistant", "content": text}
        )
        trajectory.final_text = text
        trajectory.done = True
        return None

    call_id = (
        f"search-{trajectory.question_index}-"
        f"{trajectory.group_index}-"
        f"{trajectory.search_calls + 1}"
    )
    messages_before_assistant = list(
        trajectory.messages
    )
    trajectory.messages.append(
        {"role": "assistant", "content": text}
    )
    return PendingSearch(
        trajectory=trajectory,
        messages_before_assistant=(
            messages_before_assistant
        ),
        assistant_text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=tokens,
        call_id=call_id,
        query=parsed.query or "",
    )
```

`resolve_searches()` 使用线程池并发调用不同轨迹的搜索后端，再按原顺序把结果和待处理轨迹配对：

```python
def resolve_searches(
    pending_searches: list[PendingSearch],
    search_client: SearchClient,
    tokenizer: Any,
    config: RolloutConfig,
) -> int:
    if not pending_searches:
        return 0
    workers = min(
        config.search_concurrency,
        len(pending_searches),
    )
    with ThreadPoolExecutor(
        max_workers=workers
    ) as pool:
        results = list(
            pool.map(
                search_client.search,
                [
                    pending.query
                    for pending in pending_searches
                ],
            )
        )
    return sum(
        finish_search(
            pending,
            result,
            tokenizer,
            config,
        )
        for pending, result in zip(
            pending_searches,
            results,
            strict=True,
        )
    )
```

每个结果随后由 `finish_search()` 写回原来的轨迹：

```python
def finish_search(
    pending: PendingSearch,
    result: SearchResult,
    tokenizer: Any,
    config: RolloutConfig,
) -> bool:
    fitted = fit_tool_content(
        tokenizer,
        pending.messages_before_assistant,
        pending.assistant_text,
        pending.prompt_tokens,
        pending.completion_tokens,
        pending.call_id,
        result,
        config,
    )
    if fitted is None:
        pending.trajectory.final_text = (
            pending.assistant_text
        )
        pending.trajectory.done = True
        return True

    content, next_prompt_tokens = fitted
    pending.trajectory.messages.append(
        tool_message(pending.call_id, content)
    )
    pending.trajectory.next_prompt_tokens = (
        next_prompt_tokens
    )
    pending.trajectory.search_calls += 1
    return False
```

`fit_tool_content()` 会逐条加入搜索证据。只要 observation 超过单次工具预算或完整轨迹预算，就停止加入后续证据；如果连一条结果都放不下，轨迹会直接结束。这样，搜索服务返回多少文本和模型实际能看到多少文本是两个明确分开的边界。

一组 GRPO 轨迹在第一轮共享完全相同的 prompt。代码用一次请求生成 `group_size` 个分支：

```python
first_requests: list[SampleRequest] = []
for index, trajectory in enumerate(roots):
    request = make_request(
        tokenizer,
        trajectory,
        index,
        config.group_size,
        config.seed + index,
        config,
    )
    if request:
        first_requests.append(request)
```

采样响应中的每条 sequence 都从根轨迹深拷贝出一个独立分支，随后再分别解析其搜索动作：

```python
responses = asyncio.run(
    sample_requests_async(
        sampling_client,
        first_requests,
        config,
        tokenizer,
    )
)
pending_searches: list[PendingSearch] = []
for request, response in zip(
    first_requests,
    responses,
    strict=True,
):
    root = roots[request.trajectory_index]
    if len(response.sequences) != config.group_size:
        raise ValueError(
            "首轮采样数量与 group_size 不一致"
        )

    for group_index, sequence in enumerate(
        response.sequences
    ):
        branch = copy.deepcopy(root)
        branch.group_index = group_index
        pending = consume_assistant(
            branch,
            request.prompt_tokens,
            sequence,
            tokenizer,
            config,
        )
        trajectories.append(branch)
        if pending is not None:
            pending_searches.append(pending)

resolve_searches(
    pending_searches,
    search_client,
    tokenizer,
    config,
)
```

不同分支执行搜索后，observation 与历史动作已经不同。后续轮次对每条未结束轨迹分别设置 `num_samples=1`：

```python
while any(not item.done for item in trajectories):
    requests: list[SampleRequest] = []
    for index, trajectory in enumerate(trajectories):
        if trajectory.done:
            continue
        request = make_request(
            tokenizer,
            trajectory,
            index,
            1,
            (
                config.seed
                + index
                + len(trajectory.turns) * 10_000
            ),
            config,
        )
        if request:
            requests.append(request)

    if not requests:
        break
    responses = asyncio.run(
        sample_requests_async(
            sampling_client,
            requests,
            config,
            tokenizer,
        )
    )

    pending_searches = []
    for request, response in zip(
        requests, responses, strict=True
    ):
        if len(response.sequences) != 1:
            raise ValueError(
                "后续轮次必须只采样一个分支"
            )
        trajectory = trajectories[
            request.trajectory_index
        ]
        pending = consume_assistant(
            trajectory,
            request.prompt_tokens,
            response.sequences[0],
            tokenizer,
            config,
        )
        if pending is not None:
            pending_searches.append(pending)

    resolve_searches(
        pending_searches,
        search_client,
        tokenizer,
        config,
    )
```

这种“共享根节点、随后分叉”的实现同时满足两个条件：同题轨迹能够进行 GRPO 组内比较，每条分支又能根据自己的搜索结果继续行动。多个 PyTRIO 采样请求和搜索请求都可以并发执行，从而减少多轮环境交互带来的等待时间。

状态机还必须设置明确边界：

- `max_search_calls`：一条轨迹最多调用多少次搜索；
- `max_assistant_turns`：最多生成多少轮 Assistant 消息；
- `max_assistant_tokens`：单轮动作的 token 上限；
- `max_tool_response_tokens`：单次 observation 的 token 上限；
- `max_trajectory_tokens`：整条上下文的总 token 上限；
- 搜索 timeout 和 concurrency：限制外部服务等待时间与并发压力。

这些限制既控制训练成本，也定义了 Agent 可以访问的环境范围。评测时必须保持相同配置，否则更高的搜索预算本身就可能提高答案正确率。

#### 8.3.4 工具协议与 token 连续性

多轮训练最容易出现的问题，是重新渲染 chat template 后的 token 与真实采样 token 不一致。tokenizer 可能清理空格、规范工具调用文本，或自动补充轮次结束符。如果训练阶段重新编码模型文本，旧 logprob 将无法和目标 token 一一对应。

本章遵循两个原则：

1. Assistant 动作始终保留 sampler 返回的原始 token；
2. 只通过 chat template 计算新加入的结束符与 tool observation token。

`build_next_prompt()` 的完整职责，是从 chat template 中只提取“Assistant 结束符 + 新 observation”这一段增量 token，再接到 sampler 返回的真实 completion 后面：

```python
def build_next_prompt(
    tokenizer: Any,
    messages_before_assistant: list[dict[str, Any]],
    assistant_text: str,
    previous_prompt_tokens: list[int],
    completion_tokens: list[int],
    next_tool_message: dict[str, Any],
) -> list[int]:
    canonical_prompt = build_prompt(
        tokenizer,
        messages_before_assistant,
    )

    empty_assistant_end = _render_chat(
        tokenizer,
        [
            *messages_before_assistant,
            {"role": "assistant", "content": ""},
        ],
        add_generation_prompt=False,
    )
    if empty_assistant_end[
        :len(canonical_prompt)
    ] != canonical_prompt:
        raise ValueError(
            "chat template 无法从空 assistant 提取结束边界"
        )
    assistant_closing_tokens = empty_assistant_end[
        len(canonical_prompt):
    ]

    assistant_message = {
        "role": "assistant",
        "content": assistant_text,
    }
    messages_with_assistant = [
        *messages_before_assistant,
        assistant_message,
    ]
    canonical_assistant_end = _render_chat(
        tokenizer,
        messages_with_assistant,
        add_generation_prompt=False,
    )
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

`overlap` 用来处理 sampler 已经返回部分 Assistant 结束符的情况，避免重复补 token。`messages` 负责协议记录与调试，`next_prompt_tokens` 才是下一轮真正提交给 sampler 的模型输入；两者不能混为一谈。

到下一轮训练数据构造时，还会再次验证：

```python
if turn.prompt_tokens[:len(full_tokens)] != full_tokens:
    raise ValueError(
        "下一轮 prompt 不是已有轨迹的前缀扩展"
    )
```

这两层校验能够尽早发现模板改写、结束符重复和 observation 拼接错误。对于 Agentic RL，token 连续性属于算法正确性的一部分；轨迹在文本层面看起来合理，仍可能因 token 边界错位而产生错误梯度。

#### 8.3.5 Reward、组内优势与 observation mask

本章使用 NQ 和 HotpotQA 的短答案任务。模型最终需要输出唯一一行：

```text
Answer: <short answer>
```

规则奖励分为三档：

$$R(\tau)=\begin{cases}1, & \text{格式正确且答案精确匹配},\\ 0, & \text{格式正确但答案错误},\\ -0.1, & \text{最终格式无效}.\end{cases}$$

`reward.py` 先抽取唯一一行最终答案，再统一大小写、标点、英文冠词和空格：

```python
def normalize_answer(text: str) -> str:
    lowered = text.lower()
    without_punctuation = "".join(
        char
        for char in lowered
        if not unicodedata.category(char).startswith("P")
    )
    without_articles = ARTICLE_PATTERN.sub(
        " ", without_punctuation
    )
    return " ".join(without_articles.split())

def extract_answer(text: str) -> str | None:
    matches = ANSWER_PATTERN.findall(text)
    if len(matches) != 1:
        return None
    answer = matches[0].strip()
    return answer or None

def score_answer(
    text: str,
    references: list[str],
) -> RewardResult:
    answer = extract_answer(text)
    if answer is None:
        return RewardResult(
            -0.1, False, False, None
        )
    normalized = normalize_answer(answer)
    exact_match = any(
        normalized == normalize_answer(reference)
        for reference in references
    )
    return RewardResult(
        float(exact_match),
        True,
        exact_match,
        answer,
    )
```

这段代码只评价最终任务结果，没有为“搜了几次”或“query 看起来不错”增加额外分数。对同一道问题的 $G$ 条完整轨迹，仍然使用 GRPO 组内基线：

$$A_i=R(\tau_i)-\frac{1}{G}\sum_{j=1}^{G}R(\tau_j).$$

Search-R1 论文同时讨论了 PPO 与 GRPO 等优化方式。本章选择 GRPO 的同题分组方案，让 Search-R1 与 8.1 节使用同一种 advantage 构造方法。

`rollout_batch()` 必须等整组轨迹全部结束后，才能执行下面的函数：

```python
def assign_group_advantages(
    trajectories: list[Trajectory],
) -> int:
    groups: dict[int, list[Trajectory]] = {}
    for trajectory in trajectories:
        groups.setdefault(
            trajectory.question_index, []
        ).append(trajectory)

    degenerate = 0
    for group in groups.values():
        mean_reward = sum(
            item.reward for item in group
        ) / len(group)
        for item in group:
            item.advantage = (
                item.reward - mean_reward
            )
        if all(
            item.advantage == 0.0 for item in group
        ):
            degenerate += 1
    return degenerate
```

整组 reward 完全相同时，所有 advantage 都为 0，这一组不会产生有效梯度。训练代码会跳过这些轨迹，并记录退化组比例。组内均值不能等拆成 micro-batch 后再计算，否则比较基线已经被改变。

这个 advantage 会分配给轨迹中每一轮 Assistant 生成的 token。搜索 observation 只构成下一步决策所需的状态，不是策略做出的动作，因此 observation token 的 logprob 和 advantage 都设为 0：

```python
full_tokens.extend(delta_observation)
old_logprobs_by_token.extend(
    [0.0] * len(delta_observation)
)
advantages_by_token.extend(
    [0.0] * len(delta_observation)
)

full_tokens.extend(turn.completion_tokens)
old_logprobs_by_token.extend(turn.logprobs)
advantages_by_token.extend(
    [trajectory.advantage]
    * len(turn.completion_tokens)
)
```

这种 observation mask 有两个作用。首先，训练器不会要求模型预测搜索引擎返回的文本；其次，observation 仍然保留在上下文中，后续 Assistant token 可以对这些证据进行条件建模。

搜索调用和最终回答共享一个轨迹级 advantage。若最终答案正确，导致成功的查询规划、搜索词和答案 token 都会得到鼓励；若最终答案错误，整条动作链都会被抑制。这正是 outcome reward 能够训练工具使用策略的原因。

#### 8.3.6 构造多轮 PyTRIO Datum

`train.py` 的 `build_datum()` 把前面几节的 token 连续性和 observation mask 汇合到一起。下面是完整的核心实现：

```python
def build_datum(
    trajectory: Trajectory,
) -> TrainingDatum:
    if not trajectory.turns:
        raise ValueError(
            "不能用没有 assistant turn 的轨迹构造训练 Datum"
        )

    full_tokens: list[int] = []
    old_logprobs_by_token: list[float] = []
    advantages_by_token: list[float] = []
    assistant_token_count = 0

    for turn_index, turn in enumerate(
        trajectory.turns
    ):
        if len(turn.completion_tokens) != len(
            turn.logprobs
        ):
            raise ValueError(
                f"第 {turn_index + 1} 个 assistant turn "
                "的 token 与 logprob 长度不一致"
            )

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
                f"第 {turn_index + 1} 个 assistant turn "
                "的 prompt 不是已有轨迹的前缀扩展，"
                "无法安全对齐采样 logprob"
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
        assistant_token_count += len(
            turn.completion_tokens
        )

    if assistant_token_count == 0:
        raise ValueError(
            "不能用没有 assistant token 的轨迹构造训练 Datum"
        )
    if not (
        len(full_tokens)
        == len(old_logprobs_by_token)
        == len(advantages_by_token)
    ):
        raise ValueError(
            "完整轨迹的 token、logprob 和 advantage 长度不一致"
        )

    input_tokens = full_tokens[:-1]
    target_tokens = full_tokens[1:]
    old_logprobs = old_logprobs_by_token[1:]
    advantages = advantages_by_token[1:]
    if not (
        len(input_tokens)
        == len(target_tokens)
        == len(old_logprobs)
        == len(advantages)
    ):
        raise ValueError(
            "Datum 的 input、target、logprobs 和 advantages 长度不一致"
        )
    if len(input_tokens) > MAX_TRAIN_CONTEXT_TOKENS:
        raise ValueError(
            f"Datum 超过 {MAX_TRAIN_CONTEXT_TOKENS} token"
        )

    datum = trio.Datum(
        model_input=trio.ModelInput.from_ints(
            input_tokens
        ),
        loss_fn_inputs={
            "target_tokens": np.asarray(
                target_tokens,
                dtype=np.int64,
            ),
            "logprobs": np.asarray(
                old_logprobs,
                dtype=np.float32,
            ),
            "advantages": np.asarray(
                advantages,
                dtype=np.float32,
            ),
        },
    )
    return TrainingDatum(datum, len(input_tokens))
```

第一轮的 `delta_observation` 是 system prompt、工具定义和用户问题；后续轮次的 `delta_observation` 是上一轮结束符、搜索结果以及新一轮 Assistant 前缀。它们都保留真实 target token，但 old logprob 与 advantage 为 0。只有 sampler 真正生成的 Assistant token 携带 rollout old logprob 和轨迹 advantage。

完整 group 的 reward 必须全部计算完毕，才能得到正确的组内均值。不能在单条轨迹结束后立刻更新策略，因为同组其他分支的奖励还未知。

多轮轨迹长度差异很大，直接把所有数据放入一个 padded batch 会浪费大量 token。配套代码根据样本长度把 `Datum` 装入多个 micro-batch，并按每批轨迹数占完整 rollout 轨迹数的比例重新加权 loss。这样可以在保持全局样本平均梯度语义的同时控制单批 padding 大小。

#### 8.3.7 从 rollout 到一次参数更新

`train.py` 的外层循环把前面的模块串成一个完整训练 step。关键顺序不能交换：

```python
batch = take_batch(
    examples,
    step * args.questions_per_batch,
    args.questions_per_batch,
)

sampling_client = (
    training_client
    .save_weights_and_get_sampling_client()
)

trajectories = rollout_batch(
    sampling_client=sampling_client,
    tokenizer=tokenizer,
    search_client=search_client,
    examples=batch,
    config=rollout_config,
)

datums = build_training_datums(trajectories)
micro_batches = pack_micro_batches(datums)

trainer_results = []
for micro_batch in micro_batches:
    weighted_datums = (
        weight_micro_batch_for_global_mean(
            micro_batch,
            total_samples=len(trajectories),
        )
    )
    result = training_client.forward_backward(
        weighted_datums,
        loss_fn="importance_sampling",
    ).result()
    trainer_results.append(result)

if micro_batches:
    training_client.optim_step(
        adam_params
    ).result()
```

第一，`save_weights_and_get_sampling_client()` 在每个 step 开始时导出当前 LoRA 权重，因此 old logprob 来自本次更新前的当前策略。第二，`rollout_batch()` 内部已经完成整组 reward 和 advantage，`build_training_datums()` 会跳过 advantage 全为 0 的轨迹。第三，所有 micro-batch 只累计梯度，整个 logical batch 最后只调用一次 `optim_step()`。

PyTRIO 会对一次 `forward_backward()` 内的样本取平均。如果第 $k$ 个 micro-batch 有 $n_k$ 条轨迹，而完整 rollout batch 有 $N$ 条轨迹，代码会先把该批 advantage 乘以 $n_k/N$：

$$\sum_k\frac{n_k}{N}\operatorname{mean}(\mathcal L_k)=\operatorname{mean}(\mathcal L_{\mathrm{global}}).$$

对应实现只重新包装 `Datum`，不修改 target token 和 old logprob：

```python
micro_batch_weight = np.float32(
    len(micro_batch) / total_samples
)
weighted_datums = []
for item in micro_batch:
    loss_inputs = item.datum.loss_fn_inputs
    weighted_datums.append(
        trio.Datum(
            model_input=item.datum.model_input,
            loss_fn_inputs={
                "target_tokens": (
                    loss_inputs["target_tokens"]
                    .to_numpy()
                ),
                "logprobs": (
                    loss_inputs["logprobs"]
                    .to_numpy()
                ),
                "advantages": (
                    loss_inputs["advantages"]
                    .to_numpy()
                    * micro_batch_weight
                ),
            },
        )
    )
```

因此，动态拆批只改变执行时的 padding 和显存占用，不改变逻辑 batch 的样本平均梯度。

#### 8.3.8 运行、评测与实验边界

Search-R1 代码按数据、协议、环境、rollout 和训练职责拆分：

| 文件 | 作用 |
| --- | --- |
| `prepare_data.py` | 准备 NQ 与 HotpotQA 数据 |
| `data.py` | 加载统一 JSONL 样本 |
| `protocol.py` | 定义搜索工具与多轮消息协议 |
| `search.py` | 封装搜索后端并统一结果格式 |
| `rollout.py` | 执行多轮搜索状态机 |
| `reward.py` | 抽取短答案并计算规则奖励 |
| `train.py` | 构造 observation mask、micro-batch 并更新策略 |
| `eval.py` | 在同一环境中评测 Base Model 或 checkpoint |
| `analyse.py` | 汇总评测输出 |

评测没有另写一套简化的搜索逻辑，而是复用同一个 `rollout_batch()`。主要区别是每道题只保留一条轨迹，不再需要训练阶段的组内比较：

```python
config = RolloutConfig(
    group_size=1,
    max_search_calls=args.max_search_calls,
    max_assistant_turns=args.max_assistant_turns,
    max_trajectory_tokens=(
        args.max_trajectory_tokens
    ),
    max_assistant_tokens=args.max_assistant_tokens,
    max_tool_response_tokens=(
        args.max_tool_response_tokens
    ),
    search_concurrency=args.search_concurrency,
    temperature=args.temperature,
    top_p=args.top_p,
    seed=args.seed,
)

batch_trajectories = rollout_batch(
    sampling_client,
    tokenizer,
    search_client,
    batch,
    config,
)
```

`model_path` 留空时，`eval.py` 创建 Base Model sampler；传入 `save_weights_for_sampler()` 返回的路径时，则评测训练后的 checkpoint。两种模型仍使用相同的协议、搜索后端、预算、题集与答案判定器。

首先准备数据：

```bash
python docs/chapter8/search-r1/prepare_data.py
```

Wikipedia 后端无需 API Key，适合验证完整链路：

```bash
python docs/chapter8/search-r1/train.py \
    --max-steps 1 \
    --questions-per-batch 1 \
    --group-size 4 \
    --max-search-calls 2 \
    --search-backend wikipedia \
    --search-concurrency 3 \
    --swanlab-mode disabled
```

使用同一个 Wikipedia 环境评测 Base Model：

```bash
python docs/chapter8/search-r1/eval.py \
    --search-backend wikipedia \
    --batch-size 8 \
    --output docs/chapter8/search-r1/eval_result/base.jsonl
```

评测训练后的 sampler weights 时，保持其余参数不变，只增加 checkpoint 路径：

```bash
python docs/chapter8/search-r1/eval.py \
    --search-backend wikipedia \
    --batch-size 8 \
    --model-path 'trio://runxxxxxxxxxx' \
    --output docs/chapter8/search-r1/eval_result/checkpoint.jsonl
```

确认流程后，再逐步扩大问题数、group size、搜索次数与轨迹预算。实验至少应记录：

- 最终答案 exact match；
- 有效答案格式比例；
- 平均搜索调用次数与零搜索比例；
- 搜索失败率、超时率和 observation 截断率；
- 平均轨迹长度与每步有效训练 token；
- 退化组比例；
- rollout、搜索和训练各阶段耗时。

搜索结果具有外部依赖。在线页面会更新，搜索服务的排序也可能变化。比较 Base Model 与训练 checkpoint 时，应固定题集、搜索后端、搜索预算、sampling 参数和评测时间窗口。若需要严格可复现的论文实验，可以将检索语料与索引固定为只读快照。

本章只更新语言模型策略，搜索后端保持固定。若检索器本身也参与学习，就需要额外定义检索动作空间、索引版本和跨模块 credit assignment，这已经超出本节示例范围。

Search-R1 展示了如何把 GRPO 的组内相对优势扩展到包含外部 observation 的多轮搜索轨迹。下一节的 ReTool 会保留同样的多轮 rollout 与 observation mask，将环境从搜索引擎换成代码解释器，并使用 PyTRIO 内置的 PPO 更新策略。

## 推荐学习资源

- [STaR: Self-Taught Reasoner (arXiv:2203.11135)](https://arxiv.org/abs/2203.11135)
- [ReST: Reinforced Self-Training for Language Modeling (arXiv:2308.08998)](https://arxiv.org/abs/2308.08998)
- [DeepSeekMath: Pushing the Limits of Mathematical Reasoning (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Let's Verify Step by Step (arXiv:2305.20050)](https://arxiv.org/abs/2305.20050)

## 关联技能点

→ `reasoning-train`、`grpo`、`rlhf`、`sft-data`、`distill`、`rl-ppo`

