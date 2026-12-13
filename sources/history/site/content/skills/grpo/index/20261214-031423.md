+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "GRPO"
skill_id = "grpo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:14"
version = 4
description = "GRPO 组相对策略优化：无 critic 的组基线优势、PPO 式裁剪更新、可验证奖励与推理强化，以及 DAPO/Dr.GRPO/GSPO/VAPO/CISPO 等改进方向。"
math = false
+++

# GRPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`grpo`

## 技能概述

GRPO（Group Relative Policy Optimization）是大模型强化学习后训练中的策略优化方法。它对同一个问题采样一组答案，用这组答案的奖励均值/标准差构造相对优势，从而**不再需要训练独立的 value/critic 网络**。在推理模型训练中，GRPO 常配合可验证奖励（答案正确性、格式、工具调用是否成功）使用，显著降低显存与工程复杂度，代表路线包括 DeepSeekMath/DeepSeek-R1 一类推理强化。

主线是：**同一 prompt 采样一组 → 规则/模型打分 → 组内相对优势 → 裁剪更新 → KL 约束参考模型**。

```mermaid
flowchart TD
    P[prompt] --> S[采样一组回答 o1...oG]
    S --> R[奖励模型/规则验证器打分]
    R --> A[组内归一化优势<br/>Ai = ri - mean/std]
    A --> U[GRPO 策略更新<br/>ratio + clip + KL]
    U --> P
```

## 关键要点（联网核实）

- GRPO 在 DeepSeekMath 工作中提出，用于数学推理强化；DeepSeek-R1 进一步展示了规则奖励 + RL 激发长链推理的可能性。
- PPO 需要 actor、critic、reward model、reference model；GRPO 去掉 critic，用 group baseline 估计优势，减少显存和训练组件。
- 对每个 prompt 采样 G 个输出，奖励为 `r_i`，优势可写成 `A_i = (r_i - mean(r)) / std(r)`（原始形式），再做 PPO 式 clipped surrogate 更新。
- GRPO 依赖“组内方差”：如果一组答案奖励全相同，优势为 0 或不稳定，训练信号会消失。
- 推理 RL 常用 outcome reward + format reward，避免只用主观偏好；但也会带来长度偏置、奖励 hacking 和可验证任务覆盖有限的问题。

## 目标函数直觉

PPO 的核心是限制新旧策略概率比：

`ratio_i(θ) = πθ(o_i|q) / π_old(o_i|q)`

GRPO 对每个组内样本计算相对优势 `A_i`，用 `min(ratio * A, clip(ratio) * A)` 做保守更新，并加入对 reference model 的 KL 约束：

`J(θ) ≈ E[min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)] - β·KL(πθ || π_ref)`

直觉上：

- 组内答得更好的样本提高概率；
- 答得差的样本降低概率；
- 不做逐 token value 估计，省掉 critic；
- KL 防止策略为拿奖励而偏离语言模型太远。

## GRPO 与 PPO/DPO 对比

| 方法 | 是否需要 critic | 优势来源 | 主要数据 | 优点 | 局限 |
| --- | --- | --- | --- | --- | --- |
| PPO/RLHF | 需要 | GAE + value model | prompt + reward model | 稳定成熟 | 显存与工程复杂 |
| DPO | 不需要 | 偏好对隐含奖励 | chosen/rejected | 简单离线 | 依赖偏好数据质量 |
| GRPO | 不需要 | 组内相对奖励 | 同 prompt 多采样 | 省 critic，适合可验证任务 | 组内无方差时信号弱 |
| RLOO | 不需要 | leave-one-out baseline | 多采样 | 基线无偏性更好 | 方差与采样成本仍在 |
| REINFORCE++ | 不需要 | 归一化回报 + baseline | 多采样 | 实现轻 | 稳定性依赖技巧 |

## 推理强化训练流程

1. **任务集构建**：选择可自动判定正确答案的任务，如数学、代码单测、逻辑题、工具调用结果。
2. **奖励设计**：正确性奖励为主，格式奖励为辅；避免奖励项过多导致目标漂移。
3. **分组采样**：每个 prompt 采样 G 个候选输出，控制 temperature、max tokens 与长度惩罚。
4. **打分与归一化**：规则验证器或 reward model 打分，计算组内相对优势。
5. **策略更新**：执行 GRPO clipped update，保留 ref KL，监控 entropy、KL、length、reward。
6. **过滤与反思**：去除过长截断、格式错误、奖励作弊样本；必要时做 rejection sampling 或 SFT 冷启动。
7. **评测**：独立测试集上评估 pass@k、平均长度、格式合规率与泛化任务表现。

## 常见改进方向

| 方向 | 关注问题 | 核心思路 |
| --- | --- | --- |
| DAPO | GRPO 中 clip、长度、采样偏差问题 | 动态采样、clip-higher、token-level 损失、长度惩罚 |
| Dr.GRPO | 长度偏置与方差归一化副作用 | 修改优势归一化与 KL 处理，减少“越短越占优/越长越占优”偏差 |
| GSPO | token 级 vs 序列级更新粒度 | 从序列层面稳定重要性采样与策略更新 |
| VAPO | value 辅助与训练稳定 | 在保留无 critic优点的同时引入可变价值估计或稳定项 |
| CISPO | 重要性采样权重控制 | 对离策略样本权重做裁剪/修正，降低方差 |

这些方向共同说明：GRPO 不是“简单去掉 critic”就完事，真正的难点在**优势估计、长度偏置、采样偏差、KL 约束和奖励可信度**。

## 工程要点

- **冷启动很重要**：完全从 base model 做推理 RL 可能不稳定；可用高质量 SFT 建立格式和基本推理能力。
- **奖励必须可验证**：规则奖励越清晰越不易 hacking；模型打分需单独评测一致性与偏差。
- **组内样本数权衡**：G 越大，基线估计越稳，但生成成本线性增加。
- **长度失控监控**：推理模型容易越训越长，需跟踪长度分布、截断率、每 token 奖励密度。
- **熵坍缩**：策略过快变确定会丧失探索；可监控 entropy 并调整 temperature/clip/KL。
- **拒绝采样与 RL 结合**：高质量正确轨迹可回流做 SFT/回放，形成闭环（见 `data-loop`、`forgetting`）。

## 面试追问链

1. **Q**：GRPO 为什么不需要 critic？
   **A**：它对同一个 prompt 采样一组回答，用组内奖励均值/标准差当相对基线，直接估计每个样本的优势，因此不需要学习 value function 来估计 baseline。

2. **Q**：GRPO 的主要缺陷是什么？
   **A**：组内奖励全相同时优势接近零，训练信号消失；采样组带来额外生成成本；长度和方差归一化会引入偏置；奖励设计不当会诱发 hacking。

3. **Q**：为什么推理任务特别适合 GRPO？
   **A**：数学、代码、逻辑等任务常有可自动验证的正确答案，可以构造低噪声规则奖励；同题多采样天然适合组内比较，且不需要昂贵人工偏好标注。

4. **Q**：PPO 和 GRPO 的联系是什么？
   **A**：GRPO 保留了 PPO 的概率比裁剪和保守更新思想，但把 PPO 中依赖 critic 的优势估计替换为组内相对奖励优势，因此结构和显存开销更轻。

5. **Q**：如何解决推理越训越长的问题？
   **A**：可在奖励中加入长度约束、设置 max tokens 与截断惩罚、使用 Dr.GRPO/DAPO 类修正，并监控 pass@k 与平均长度，避免只优化格式或长度而非正确性。

<!-- course-full-migration:happy-llm:ch8-8.1 -->
## 第八章 大模型强化学习：8.1 GRPO

在第四章中，我们从人类反馈强化学习（Reinforcement Learning from Human Feedback，RLHF）出发，介绍了奖励模型、近端策略优化（Proximal Policy Optimization，PPO）以及指令对齐的基本流程。第六章进一步给出了大模型训练的工程基础，第七章则让模型拥有了规划、记忆与调用工具的能力。

当 Agent 真正进入搜索、代码执行等环境后，仅靠监督微调已经很难覆盖所有可能的交互轨迹。模型需要自己尝试动作，根据最终结果判断一条轨迹是否有效，再把成功经验更新到策略中。大模型强化学习由此从“让回答更符合偏好”，逐步走向“让模型在环境中学会行动”。

本章围绕四个彼此衔接的主题展开。首先介绍当前大模型强化学习中使用广泛的 Group Relative Policy Optimization（GRPO），建立 rollout、reward、advantage 与策略更新的完整认识；随后介绍 On-Policy Distillation（OPD），观察 Student 如何在自己的状态分布上持续获得 Teacher 的逐 token 指导；最后以 Search-R1 和 ReTool 为例，把同一套训练框架扩展到搜索引擎与代码解释器，完成两条可以运行的 Agentic RL 实践。

![第八章内容结构](/img/happy-llm/8-images/8-1-chapter-roadmap.png)

本章全部示例均使用 PyTRIO 0.2.6。PyTRIO 将本地的数据处理、环境交互和训练控制，与远端的模型采样、前向反向传播和权重管理连接起来。四个示例虽然任务不同，核心链路始终可以概括为：

1. 使用当前策略生成一条或一组轨迹；
2. 根据结果或 Teacher 反馈计算训练信号；
3. 将 prompt、response、旧策略 logprob 和 advantage 对齐为 `Datum`；
4. 调用 `forward_backward()` 与 `optim_step()` 更新策略；
5. 刷新采样客户端，让下一轮 rollout 使用新权重。

配套代码位于 `docs/chapter8`。从仓库根目录安装公共依赖：

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
trio login
```

PyTRIO 服务支持的模型会持续更新，正式实验前可以使用下面的代码查看当前列表：

```python
import pytrio as trio

service_client = trio.ServiceClient()
print(service_client.get_supported_models())
```

> **扩展阅读：** 如果你希望继续了解更多 Agentic RL 算法与可运行实践，可以阅读作者维护的另一个开源项目 [agentic-rl-lab](https://github.com/KMnO4-zx/agentic-rl-lab)。除本章介绍的内容外，该仓库还包含 OPSD、DAPO、GSPO、ALFWorld 等算法与环境的原理拆解、训练代码和实验记录。

> 注：作者选择 PyTrio 而不是 Verl 作为本章示例，意在希望降低 Agentic RL 的工程门槛与实验成本。按照文中的最小试跑配置，作者力争将四个示例的基础实验预算控制在 200 元以内，让读者亲手跑通 rollout、reward、advantage 与策略更新闭环。实际费用会随模型、采样长度、训练步数和评测规模变化。

#### 8.1 GRPO

> **代码来源：** 本节依据作者开源仓库 [agentic-rl-lab/01-grpo](https://github.com/KMnO4-zx/agentic-rl-lab/tree/main/01-grpo) 中的 `01-demo-sync.py` 与 `02-demo-async.py` 整理。正文逐段讲解同步版 `01-demo-sync.py`，异步版作为完整配套实现保留。

GRPO 最早在 DeepSeekMath 中被系统提出。它保留了 PPO 的 on-policy 更新思想，同时使用同一道题的一组采样结果估计相对优势，从而省去单独训练 Value Model 的过程。对于具有可验证答案的数学、代码和逻辑任务，这种方法能够直接利用结果奖励，已经成为大模型强化学习最常见的基础算法之一。

#### 8.1.1 从语言模型到强化学习策略

自回归语言模型接收 prompt $x$，并依次生成 token 序列 $y=(y_1,y_2,\ldots,y_T)$。从概率建模的角度看，完整回答的概率可以写为：

$$\pi_\theta(y\mid x) = \prod_{t=1}^{T} \pi_\theta(y_t\mid x,y_{\lt t}),$$

其中， $\pi_\theta$ 表示参数为 $\theta$ 的语言模型策略。将语言模型放入强化学习框架后，可以得到表 8.1 所示的对应关系。

| 强化学习概念 | 大语言模型中的含义 |
| --- | --- |
| 状态 $s_t$ | prompt 与已经生成的 token |
| 动作 $a_t$ | 下一个 token |
| 策略 $\pi_\theta(a_t\mid s_t)$ | 模型对下一个 token 的概率分布 |
| 轨迹 $\tau$ | 一段完整回答，或包含工具调用的多轮交互 |
| 环境 | 数据集判题器、搜索引擎、代码解释器等 |
| 奖励 $R(\tau)$ | 答案正确性、格式、工具执行结果等反馈 |

一次模型生成通常称为一次 rollout。训练的目标，是提高高奖励轨迹中动作出现的概率，同时降低低奖励轨迹中动作出现的概率。最直观的策略梯度形式为：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau\sim\pi_\theta} \left[ A(\tau) \nabla_\theta \log \pi_\theta(\tau) \right],$$

其中， $A(\tau)$ 是优势函数。优势为正，说明这条轨迹相对值得鼓励；优势为负，说明当前策略需要减少类似行为。

大模型的动作空间是整个词表，一段回答又可能包含数百到数千个 token。训练时还要控制新旧策略的变化幅度，防止一次更新破坏模型已有能力。因此，真正困难的部分通常集中在两个问题上：如何得到稳定的 advantage，以及如何安全地使用这些 advantage 更新策略。

#### 8.1.2 从 PPO 到 GRPO

PPO 通常使用一个 Value Model 估计状态价值 $V_\phi(s_t)$，再结合回报计算 advantage。大模型场景中的 Value Model 往往与策略模型规模接近，它会带来额外的显存、训练和同步成本。价值估计误差也会进一步传递到策略更新。

GRPO 改用组内相对比较。对于一个问题 $x$，先从旧策略 $\pi_{\theta_{\mathrm{old}}}$ 中采样 $G$ 个回答：

$$\{y_1,y_2,\ldots,y_G\} \sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid x).$$

判题器分别给出奖励 $r_1,r_2,\ldots,r_G$。经典 GRPO 使用组内均值和标准差对奖励进行标准化：

$$A_i = \frac{r_i-\mathrm{mean}(r_1,\ldots,r_G)}{\mathrm{std}(r_1,\ldots,r_G)+\varepsilon}.$$

这样一来，同一道题中的高分回答获得正 advantage，低分回答获得负 advantage。问题本身的难度被组内基线抵消，策略可以更专注地学习“在相同条件下，哪些生成方式更好”。

![GRPO 的分组采样与策略更新](/img/happy-llm/8-images/8-2-grpo.png)

例如，对同一道数学题采样 4 个回答，规则判题器得到奖励 $[1,0,0,1]$。组内均值为 $0.5$，只做均值中心化时，4 个 advantage 分别为：

$$[0.5,-0.5,-0.5,0.5].$$

两个正确回答会被鼓励，两个错误回答会被抑制。本章代码为了直接展示组内基线，默认采用：

$$A_i=r_i-\bar r.$$

完整实验也可以加入标准差归一化。两种写法表达了相同的组内相对思想，但梯度尺度不同，比较实验时应固定 advantage 的计算方式。

这里还有一个容易忽略的退化情形。当一组回答全部正确，或者全部错误时，每个 $A_i$ 都等于 0，这组数据不会产生有效策略梯度。若训练日志中退化组比例长期很高，通常需要调整题目难度、采样温度、基础模型能力或 group size。

#### 8.1.3 奖励与可验证强化学习

GRPO 只负责把组内奖励转换为相对优势，奖励质量仍然决定了模型最终学到什么。数学和代码任务通常能够使用确定性的规则判题器，这类训练也被称为 Reinforcement Learning with Verifiable Rewards（RLVR）。

本章以 GSM8K 为例，要求模型将最终数值写在 `\boxed{}` 中。最小判题逻辑如下：

```python
def extract_boxed(text: str) -> str | None:
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if not matches:
        return None
    return matches[-1].strip()

def normalize_answer(text: str) -> str:
    return text.replace(",", "").strip().rstrip(".")

def grade_answer(response: str, ground_truth: str) -> float:
    answer = extract_boxed(response)
    if answer is None:
        return 0.0
    return 1.0 if normalize_answer(answer) == normalize_answer(ground_truth) else 0.0
```

规则奖励简单、便宜，并且可以重复计算。不过，规则一旦存在漏洞，模型就可能学习利用漏洞获得高分。设计 reward 时应至少检查以下内容：

- **答案抽取是否稳健**：同一个正确答案可能出现整数、小数、分数或带逗号数字等形式；
- **格式奖励是否压过正确性**：格式只能作为辅助约束，不能让格式正确的错误答案获得主要奖励；
- **参考答案是否可靠**：错误标签会给模型提供方向相反的训练信号；
- **判题器是否泄露信息**：模型不应通过 prompt 或工具输出直接读到标准答案；
- **奖励是否具有区分度**：大量全 0 或全 1 的组都会让 GRPO 失去相对比较信号。

正式训练前，可以先把基础模型 rollout 保存下来，离线人工检查一批“回答—抽取结果—reward”三元组。这个步骤往往比直接调学习率更早发现问题。

#### 8.1.4 策略比率与更新损失

rollout 由旧策略生成，参数更新发生在当前策略上。对第 $i$ 条回答的第 $t$ 个 token，定义新旧策略概率比：

$$\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t}\mid x,y_{i,\lt t})}{\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,\lt t})} = \exp\left(\log\pi_\theta-\log\pi_{\theta_{\mathrm{old}}}\right).$$

最直接的 importance sampling 目标可以写为：

$$J_{\mathrm{IS}}(\theta) = \mathbb{E}_{i,t} \left[\rho_{i,t}(\theta)A_i\right].$$

如果概率比偏离 1 太远，少数 token 可能主导梯度。PPO 使用截断目标限制单次更新幅度：

$$J_{\mathrm{PPO}}(\theta) = \mathbb{E}_{i,t} \left[\min\left(\rho_{i,t}A_i, \mathrm{clip}(\rho_{i,t},1-\epsilon,1+\epsilon)A_i\right)\right].$$

DeepSeekMath 中的经典 GRPO 目标采用了 PPO 风格的 clipping，并加入与参考策略之间的 KL 约束。本章的同步版 `01-demo-sync.py` 默认选择 PyTRIO 内置的 `importance_sampling`，便于观察 `old_logprobs`、`advantages` 和当前策略之间的数据关系；将命令行参数改为 `--loss-fn ppo`，即可使用内置 PPO loss。

因此，GRPO 与 PPO 需要放在不同层次理解：

- GRPO 描述如何对同题分组采样，并由组内奖励得到 advantage；
- importance sampling 或 PPO 描述如何把 advantage 转换为策略梯度。

#### 8.1.5 从头实现同步版 GRPO

本节按照同步版脚本的执行顺序，把一份完整的 GRPO 训练代码拆开说明。配套目录提供两个可以独立运行的文件：

| 文件 | 执行方式 | 用途 |
| --- | --- | --- |
| `01-demo-sync.py` | 同步 | 正文逐段讲解的教学主线 |
| `02-demo-async.py` | 异步 | 并发处理同一 batch 中不同 prompt 的 rollout |

两个文件使用相同的数据、reward、advantage、Datum 和 loss。下面只展开同步版，读者先沿着线性的控制流理解一次完整更新。

**（1）定义训练配置与 rollout 数据**

脚本只保留 PyTRIO 直接提供的 `importance_sampling` 和 `ppo` 两种策略更新 loss：

```python
LOSS_FNS = ("importance_sampling", "ppo")
```

`GRPOConfig` 集中保存模型、采样、优化器和 SwanLab 参数。`RolloutSample` 保存一条 completion 后续训练需要的全部信息：

```python
@dataclass
class RolloutSample:
    """一条采样结果，以及构造 importance_sampling 所需的旧策略 logprobs。"""

    tokens: list[int]
    logprobs: list[float]
    text: str
    reward: float
    advantage: float
```

这里的 `logprobs` 必须来自 rollout 时的 Student。策略更新之后重新计算得到的是新策略 logprob，不能替代旧策略概率。`parse_args()` 将命令行参数转换为 `GRPOConfig`，并通过 `choices=LOSS_FNS` 限定只使用这两个内置 loss。

**（2）加载 GSM8K 并构造 prompt**

GSM8K 的标准答案位于 `####` 后面。模型输出则要求把最终数字写在 `\boxed{}` 中。代码对两侧答案做相同的轻量归一化：

```python
def extract_boxed(text: str) -> str | None:
    """取最后一个 \\boxed{...} 作为模型最终答案。"""
    matches = re.findall(r"\\boxed\{([^}]+)\}", text)
    if not matches:
        return None
    return matches[-1].strip()

def normalize_answer(text: str) -> str:
    """GSM8K 答案只做轻量归一化，避免 1,000 和 1000 被判成不同。"""
    return text.replace(",", "").strip().rstrip(".")

def grade_answer(response: str, ground_truth: str) -> float:
    """boxed answer 与标准答案完全一致时给 1，否则给 0。"""
    answer = extract_boxed(response)
    if answer is None:
        return 0.0
    return 1.0 if normalize_answer(answer) == normalize_answer(ground_truth) else 0.0

def extract_gsm8k_answer(answer_text: str) -> str:
    """GSM8K 的最终答案位于 `####` 后面。"""
    match = re.search(r"####\s*(.+)", answer_text)
    if match is None:
        raise ValueError(f"No GSM8K final answer found: {answer_text!r}")
    return normalize_answer(match.group(1))
```

`build_prompt()` 将一个 few-shot 示例与当前问题交给模型自己的 chat template，再编码成 token：

```python
def build_prompt(tokenizer: Any, question: str) -> list[int]:
    messages = [
        *FEWSHOT_PREFIX,
        {"role": "user", "content": question + QUESTION_SUFFIX},
    ]
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_tokens:
        raise ValueError("Prompt tokens are empty")
    return prompt_tokens
```

训练集通过 `load_dataset("openai/gsm8k", "main", split="train")` 加载。`pick_batch()` 在小步试跑时允许数据回绕；打开 `--all-data` 后，每条训练样本最多使用一次。

**（3）对同一道题采样一组回答**

`run_rollout_group()` 是 GRPO rollout 的核心。一次 `sample()` 接收一个 prompt，并通过 `num_samples=group_size` 返回同题的一组 completion：

```python
def run_rollout_group(
    sampling_client: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    ground_truth: str,
    sampling_params: trio.SamplingParams,
    group_size: int,
) -> list[RolloutSample]:
    result = sampling_client.sample(
        prompt=trio.ModelInput.from_ints(prompt_tokens),
        num_samples=group_size,
        sampling_params=sampling_params,
        return_text=True,
    ).result()

    rewards: list[float] = []
    raw_samples: list[tuple[list[int], list[float], str]] = []

    for sequence in result.sequences:
        text = sequence.text
        if text is None:
            text = tokenizer.decode(sequence.tokens, skip_special_tokens=True)

        tokens = list(sequence.tokens)
        logprobs = [float(value) for value in sequence.logprobs]
        if len(tokens) != len(logprobs):
            raise ValueError(
                f"Generated token/logprob length mismatch: "
                f"{len(tokens)} != {len(logprobs)}"
            )

        reward = grade_answer(text, ground_truth)
        rewards.append(reward)
        raw_samples.append((tokens, logprobs, text))

    mean_reward = sum(rewards) / len(rewards)
    return [
        RolloutSample(
            tokens=tokens,
            logprobs=logprobs,
            text=text,
            reward=reward,
            advantage=reward - mean_reward,
        )
        for (tokens, logprobs, text), reward
        in zip(raw_samples, rewards, strict=True)
    ]
```

这段代码依次完成四件事：

1. 保存 completion token；
2. 保存采样时旧策略对每个 completion token 的 logprob；
3. 使用规则判题器得到 0 或 1 的 reward；
4. 计算 `advantage = reward - mean_reward`。

同组回答全部正确或全部错误时，每条 advantage 都为 0。主循环会把这种 group 记为退化组并跳过，避免提交没有训练信号的 Datum。

**（4）构造右移对齐的 PyTRIO Datum**

自回归模型用当前位置 token 预测下一个 token。设 prompt 长度为 $m$，completion 长度为 $T$，脚本构造的四个数组长度均为 $m+T-1$：

```python
def build_grpo_datum(
    prompt_tokens: list[int],
    sample: RolloutSample,
) -> trio.Datum:
    if not sample.tokens:
        raise ValueError("Cannot train on an empty completion")

    observation_len = len(prompt_tokens) - 1
    input_tokens = prompt_tokens + sample.tokens[:-1]
    target_tokens = [0] * observation_len + sample.tokens
    padded_logprobs = [0.0] * observation_len + sample.logprobs
    padded_advantages = (
        [0.0] * observation_len
        + [sample.advantage] * len(sample.tokens)
    )

    if not (
        len(input_tokens)
        == len(target_tokens)
        == len(padded_logprobs)
        == len(padded_advantages)
    ):
        raise ValueError("GRPO datum fields must have the same token length")

    return trio.Datum(
        model_input=trio.ModelInput.from_ints(input_tokens),
        loss_fn_inputs={
            "target_tokens": np.asarray(target_tokens, dtype=np.int64),
            "logprobs": np.asarray(padded_logprobs, dtype=np.float32),
            "advantages": np.asarray(padded_advantages, dtype=np.float32),
        },
    )
```

prompt 区间只提供上下文，因此 `target_tokens`、`logprobs` 和 `advantages` 使用 0 占位。completion 区间放入真实目标 token、旧策略 logprob 和整条回答共享的组内 advantage。

以 3 个 prompt token 和 2 个 completion token 为例：

```text
prompt       = [x1, x2, x3]
completion   = [y1, y2]

model_input  = [x1, x2, x3, y1]
target       = [ 0,  0, y1, y2]
old_logprob  = [ 0,  0, l1, l2]
advantage    = [ 0,  0,  A,  A]
```

最后一个 prompt token `x3` 对应的位置开始预测 `y1`，因此 prompt mask 的长度是 `len(prompt_tokens) - 1`。

**（5）选择 importance sampling 或 PPO**

`importance_sampling` 与 `ppo` 复用同一批 GRPO Datum，只需切换 `loss_fn`。两个 loss 都由 PyTRIO 内置实现：

```python
fwd_bwd_future = training_client.forward_backward(
    datums,
    loss_fn=config.loss_fn,
)
```

选择 `importance_sampling` 时，训练直接使用新旧策略概率比乘以 advantage。选择 `ppo` 时，PyTRIO 在相同数据上应用 PPO clipping。GRPO 的 rollout、reward 与组内 advantage 构造保持不变。

**（6）串联一轮同步训练**

`main()` 先创建训练客户端、采样参数与优化器：

```python
service_client = trio.ServiceClient()
training_client = service_client.create_lora_training_client(
    base_model=config.base_model,
    rank=config.lora_rank,
)
tokenizer = training_client.get_tokenizer()

sampling_params = trio.SamplingParams(
    max_tokens=config.max_tokens,
    temperature=config.temperature,
    top_p=config.top_p,
    stop=get_stop_sequences(tokenizer),
)
adam_params = trio.AdamParams(
    learning_rate=config.learning_rate,
    beta1=config.beta1,
    beta2=config.beta2,
)
```

每个 step 都先从当前训练权重创建新的 sampler，然后按题目顺序完成 rollout：

```python
for step in range(effective_steps):
    batch_rows = pick_batch(
        train_data,
        step,
        config.batch_size,
        config.all_data,
    )
    sampling_client = (
        training_client.save_weights_and_get_sampling_client()
    )

    datums: list[trio.Datum] = []
    prompt_mean_rewards: list[float] = []
    rollout_lengths: list[int] = []
    n_degenerate = 0

    for row in tqdm(
        batch_rows,
        desc=f"GRPO step {step}",
        unit="prompt",
    ):
        prompt_tokens = build_prompt(tokenizer, row["question"])
        ground_truth = extract_gsm8k_answer(row["answer"])
        rollout_samples = run_rollout_group(
            sampling_client=sampling_client,
            tokenizer=tokenizer,
            prompt_tokens=prompt_tokens,
            ground_truth=ground_truth,
            sampling_params=sampling_params,
            group_size=config.group_size,
        )

        rewards = [sample.reward for sample in rollout_samples]
        prompt_mean_rewards.append(sum(rewards) / len(rewards))
        rollout_lengths.extend(
            len(sample.tokens) for sample in rollout_samples
        )

        if all(
            sample.advantage == 0.0
            for sample in rollout_samples
        ):
            n_degenerate += 1
            continue

        for sample in rollout_samples:
            datums.append(
                build_grpo_datum(prompt_tokens, sample)
            )
```

采样器的刷新位置体现了 on-policy 约束：第 $k$ 步更新完成后，第 $k+1$ 步用新权重重新生成轨迹。同步版在提交前向反向与优化任务后显式等待结果：

```python
optim_future = training_client.optim_step(adam_params)
fwd_bwd_result = fwd_bwd_future.result()
optim_future.result()
loss_metrics = dict(fwd_bwd_result.metrics)
```

脚本最后统计 batch 平均 reward、退化组比例、平均生成长度、有效训练 token 数与 `loss_mean`，并保存可用于采样的 LoRA 权重：

```python
final_weights = training_client.save_weights_for_sampler(
    name=run_name
).result()
print(
    f"Saved weights name: {run_name}, "
    f"path: {final_weights.path}"
)
```

#### 8.1.6 运行同步版与异步版

先登录 TRIO，再从仓库根目录运行同步版的一步试验：

```bash
trio login

python docs/chapter8/grpo/01-demo-sync.py \
    --steps 1 \
    --batch-size 1 \
    --group-size 4 \
    --max-tokens 512 \
    --loss-fn importance_sampling \
    --swanlab-mode disabled
```

异步版使用完全相同的训练参数：

```bash
python docs/chapter8/grpo/02-demo-async.py \
    --steps 1 \
    --batch-size 4 \
    --group-size 4 \
    --max-tokens 512 \
    --loss-fn importance_sampling \
    --swanlab-mode disabled
```

异步版的算法数据没有变化，执行方式发生了以下变化：

| 训练环节 | 同步版 | 异步版 |
| --- | --- | --- |
| 单题 rollout | `sample(...).result()` | `await sample_async(...)` |
| batch 内多题 | 依次处理 | `asyncio.gather()` 并发处理 |
| 刷新 sampler | 同步返回 | `await save_weights_and_get_sampling_client_async()` |
| 前向反向 | `forward_backward()` 后 `.result()` | `forward_backward_async()` 后再次 `await` future |
| 优化器 | `optim_step()` 后 `.result()` | `optim_step_async()` 后再次 `await` future |
| 程序入口 | `main(config)` | `asyncio.run(main(config))` |

正文使用同步版建立算法直觉。异步版适合 batch 中含有多个独立 prompt 的正式实验，它通过并发远程请求减少串行等待时间。

训练时应优先观察代码真实记录的指标：

| 指标 | 含义 | 异常现象 |
| --- | --- | --- |
| `reward` | batch 内各 prompt 平均正确率的均值 | 长期不升时检查 reward、数据难度和学习率 |
| `frac_degenerate` | 全对或全错 group 的比例 | 过高时有效相对优势不足 |
| `rollout/avg_gen_len` | completion 平均 token 数 | 接近 `max_tokens` 时检查截断 |
| `train_tokens` | advantage 非零的 completion token 数 | 为 0 时当前 step 没有训练信号 |
| `loss_mean` | 当前策略更新的主 loss | 剧烈波动时检查学习率与概率比 |

至此，我们得到了本章的第一条训练主线：当前策略分组采样，规则环境给出结果奖励，组内比较产生 advantage，PyTRIO 完成策略更新。接下来的 OPD 会保留同样的 on-policy 数据流，同时把训练信号换成 Teacher 对每个 token 的反馈。

## 推荐学习资源

- [DeepSeekMath: GRPO 方法背景 (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [DeepSeek-R1 (arXiv:2501.12948)](https://arxiv.org/abs/2501.12948)
- [PPO 论文 (arXiv:1707.06347)](https://arxiv.org/abs/1707.06347)
- [DAPO 论文检索](https://arxiv.org/search/?query=DAPO+GRPO&searchtype=all)
- [Stable-Baselines3 文档](https://stable-baselines3.readthedocs.io/)

## 关联技能点

→ `rl-agent`、`dpo`、`algo-adv`、`distill`、`bench-embodied`、`unified-action`

