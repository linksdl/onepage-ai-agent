+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "投机解码"
skill_id = "spec-decode"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:25"
version = 4
description = "投机解码：小模型草稿、大模型并行验证、接受概率与吞吐加速。"
math = true
+++

# 投机解码

> **等级**：高阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`spec-decode`

## 技能概述

投机解码用"小模型快速起草、大模型并行验证"来降低自回归生成的延迟。草稿模型连续生成 $\gamma$ 个 token，目标模型一次前向并行验证这些 token；被接受的 token 直接输出，第一个被拒绝的位置按修正分布重采样，并额外接受一个 bonus token。若草稿与目标分布接近，就能在不改变目标分布的前提下把每步输出多个 token。

主线：**草稿生成 → 并行验证 → 接受/拒绝 → 修正采样 → 吞吐统计**。

```mermaid
flowchart TD
    A[当前前缀] --> B[草稿模型生成 γ 个 token]
    B --> C[目标模型一次前向验证]
    C --> D{逐 token 接受?}
    D -->|接受| E[输出已接受 token]
    D -->|拒绝第 i 个| F[按修正分布重采样]
    F --> G[输出 bonus token]
    E --> A
    G --> A
```

## 核心机制

### 1. 接受概率

对草稿分布 $q$ 和目标分布 $p$，token $x$ 的接受概率：
$$
\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right)
$$

若拒绝，使用修正分布：
$$
p'(x)=\frac{\max(0,p(x)-q(x))}{Z}
$$

该机制保证输出分布与目标模型一致，属于无损加速。

### 2. 加速 factors

每轮草稿 $\gamma$ 个 token，期望接受长度近似：
$$
\mathbb{E}[L]\approx \sum_{i=1}^{\gamma+1}\prod_{j=1}^{i-1}\alpha_j
$$

实际加速取决于：
- 草稿模型与目标模型的分布匹配度。
- 草稿模型本身延迟。
- 目标模型 batch 并行验证效率。
- 任务输出分布是否容易预测，如摘要比开放创意更易接受。

### 3. 草稿模型选择

- 同家族小模型：分布最接近，常用。
- 蒸馏草稿：专门对齐目标模型 logits。
- n-gram / 检索草稿：极快但适用面窄。
- 多草稿头：在目标模型内部加轻量预测头。

### 4. 工程权衡

- 草稿长度 $\gamma$ 越大潜在加速越高，但拒绝浪费也更大。
- 高温度增加分布差异，接受率下降。
- 大 batch 下目标模型已充分并行，投机收益可能变小。
- 验证阶段要同时返回所有位置的 logits。

## 代码骨架：接受判定

```python
def speculative_step(prefix, draft_model, target_model, gamma=5, rng=None):
    draft_tokens, draft_probs = draft_model.sample(prefix, gamma)
    target_probs = target_model.verify(prefix, draft_tokens)  # 一次前向

    accepted = []
    for x, q, p in zip(draft_tokens, draft_probs, target_probs):
        alpha = min(1.0, p[x] / max(q[x], 1e-12))
        if rng.random() < alpha:
            accepted.append(x)
        else:
            corrected = np.maximum(0.0, p - q)
            corrected /= corrected.sum()
            accepted.append(sample(corrected, rng))
            return accepted

    # 全部接受时，从目标分布再取一个 bonus token
    accepted.append(sample(target_probs[-1], rng))
    return accepted
```

工程要点：
- 数值上要处理 $q(x)=0$ 和分布归一化。
- 草稿与目标 tokenizer 必须一致。
- 记录接受率、每步输出长度和端到端 tokens/s。
- 对延迟敏感服务设置动态 $\gamma$，避免高负载下反噬。

## 对比表

| 方法 | 是否无损 | 加速来源 | 局限 |
|---|---|---|---|
| 投机解码 | 是 | 并行验证多 token | 草稿需匹配 |
| 量化 | 近似有损/可控 | 低精度计算 | 精度风险 |
| KV Cache | 无损 | 避免重复计算 | 显存占用 |
| Early Exit | 近似 | 提前输出 | 质量波动 |
| Continuous Batching | 无损 | 提高 GPU 利用 | 调度复杂 |

## 面试追问链

- **Q：投机解码为什么不改目标分布？** → 接受概率与拒绝后的修正采样共同保证边际分布等于目标模型。
- **Q：接受率低会怎样？** → 每轮只输出 1 个 token，还要额外跑草稿模型，速度可能比原来更慢。
- **Q：草稿模型怎么选？** → 同家族小模型、蒸馏模型或轻量预测头，核心是分布接近且延迟低。
- **Q：为什么拒绝后还要 bonus token？** → 目标模型已算出下一位置 logits，可再采样一个 token 提高每步产出。
- **Q：temperature 对接受率有什么影响？** → 温度越高分布越平，草稿与目标差异通常放大，接受率下降。
- **Q：大 batch 场景收益为什么变小？** → 目标模型本来就能高效并行利用 GPU，草稿开销占比更高。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程精讲整合：推理与部署（整合自《具身智能基础》主题 24，与上文基础讲解互补）

> 本节把公开课程《具身智能基础》主题 24「推理与部署」的讲义实质内容消化整理后整合进来，与上文的知识体系互补（保留原文全部内容）。完整推导与案例见文末课程链接。

### 具身智能 Agent（五）：推理与部署
- **从通用 Agent 到可训练的 Robot-Use Agent**
- **2026-12-11 · 第五版拆分修订**

### 42. Agent Inference Latency
- 前四部分得到具备任务决策能力的机器人 Agent。部署还要求满足延迟、接口及物理安全约束；本部分先优化推理，再验证仿真与真机的一致性。

### Fast-RUA 的“Fast”来自哪里？
- 高层 Agent 决策变快，可以通过四种不同方法：把几何计算交给专用工具，降低模型需要自行完成的计算；用 Concise SFT 减少输出长度；用 non-thinking 输出模式避免长显式推理；用推理引擎、缓存和推测解码减少生成时间。它们分别优化问题结构、模型行为与推理系统。
- 若模型 1.0 s，感知 0.3 s，RPC 0.1 s，运动 2.0 s，反馈 0.1 s，总耗时 3.5 s。模型加速 5 倍后，总耗时仍为 2.7 s，端到端加速 1.30 倍。并发执行时应测量关键路径而非简单累加。Fast-RUA 报告的亚秒级指标是提交当前观测到完整工具调用生成的决策延迟，不包括全部机器人动作时间，也不是所有硬件上的保证。
- 实际部署应报告 TTFT（首 token 时间）、TPOT（后续 token 平均时间）、完整工具调用延迟、P50/P95、每个模块的耗时和任务总耗时。训练效率也与每条 Rollout 的生成量、仿真时长及 GPU 利用率有关。参考：[F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

### 43. KV Cache 与 Speculative Decoding
- 单次模型调用包含处理输入和生成输出的时间。KV Cache 减少重复计算，推测解码提高解码效率，它们与减少输出 token 数是不同手段。

### 为什么多轮 Agent 特别适合缓存？
- 第 1 轮输入为系统规则、工具说明、任务和初始图像。第 2 轮通常保留这些内容，再追加第一轮代码与新观测；第 3 轮继续追加。若每轮都重新计算全部历史，就会浪费大量计算。兼容的 Prefix Cache 可重用先前计算的 Key/Value；新增的 token 仍需处理。
- 推测解码解决另一个问题：普通自回归生成必须逐 token 解码；Draft Mechanism 可先提出多个候选 token，再让目标模型并行验证一段候选序列。只有被目标模型接受的部分才继续使用，其加速收益取决于接受率、模型、硬件和执行开销。这与 Concise SFT 减少需要生成的 token 数不同。

### KV Cache 与多轮上下文
- Transformer 自回归生成时可缓存前缀 token 对应的 Key/Value，减少重复计算。Agent 的下一轮通常在之前上下文后加入新反馈，因此可在兼容前缀时复用缓存。单次请求内部 KV cache 与跨请求 prefix cache 不完全等同；跨请求复用还需推理引擎支持、模板与 token 前缀匹配。图片更换、历史压缩、模型版本变化均可能使部分缓存失效。

### Speculative Decoding
- 较轻量的 Draft Mechanism 提出若干候选 token，目标模型并行验证接受的部分。标准无损方案需满足正确接受/拒绝规则；实际加速与候选接受率、并行计算开销和序列长度有关。Fast-RUA 仓库 2026-12-09 的更新将 DFlash2 与 non-thinking 用于新版 3D Harness 的默认评估配置。[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md)
- 减少 token 数（Concise SFT）与提高每秒生成量（Serving）是两个独立优化方向。推测解码不能加速机械臂本身，也不能替代感知与安全检查。

### 真正部署的不是一个孤立模型文件
- 训练后的 Qwen Checkpoint 由本地推理服务加载；Agent Harness 发送任务、图像与历史，服务生成代码；Harness 执行 Robot API、获取新观察并继续发起请求。机器人控制器仍运行自己的反馈回路。只有模型、模板、工具协议、感知服务、控制器与 Adapter 都对齐，模型输出才能成为物理行为。
- 本地部署将模型推理服务与机器人 Harness 分离。Harness 通过兼容协议发送 Messages、图像、Tools 和采样配置；Inference Server 返回代码或工具调用；可信执行器将其变成运动请求。服务与机器人控制进程可部署在不同主机，但网络超时、权限、模型版本、连接中断和状态同步需要独立处理。
- Fast-RUA 源码入口包括 `harness/`、`sft/`、`rl/`、`src/fast_rua/`、`serving/` 和 `examples/eval/`。先确认 Harness 的单任务评估，再运行 `examples/eval/eval_libero.sh` 或对应多节点脚本。版本、环境与 checkpoint 按官方 README 配置，避免混用旧评估脚本和新版 serving 默认值。参考：[F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F13](https://github.com/roboterax/Fast-RUA/blob/main/serving/README.md)。

### Zero-shot 真机部署不等于什么都不用做
- 高层 Agent 生成统一工具代码，因而可以复用相当一部分已训练决策能力。仿真中的 `goto` 与真机中的 `goto` 必须表达一致的坐标、运动与错误语义。但即使不用真机数据微调 VLM，也需要完成相机标定、TCP 对齐、工作空间与碰撞检查、SDK 集成和真实任务验证。
- 这三者不是同一个条件。目标本体相关的仿真数据可以帮助迁移，但不能替代真机安全验证。Fast-RUA 的 FR3 相关 Checkpoint 是阅读该区别的实际参考。[F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)
- 统一 Robot API 降低模型对具体本体的依赖，却不能消除物理差异。Real2Sim 是将真实系统的关键几何、传感与控制语义复现到仿真；Sim2Real 是将在仿真验证或训练的系统迁移到真实设备。迁移高层决策模型通常比直接迁移动力学敏感的低层策略更容易复用接口，但仍依赖准确感知与可靠控制。
- 同一 `goto` 目标在仿真与真机都为 x=0.30 m，如果 TCP 或相机外参有 0.02 m 偏差，实际目标仍可能产生厘米级误差。应通过标定、契约测试及低风险受控测试缩小差距，而不是只验证代码是否运行。必要时使用域随机化或面向实际配置的仿真任务，这是通用工程方法，不代表两个项目均使用了相同训练策略。参考：[H9](https://github.com/HexaFuture/HexaShell/blob/main/docs/adding_benchmarks_and_robots_zh.md) [H11](https://github.com/HexaFuture/HexaShell/tree/main/hexashell/real) [F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F15](https://github.com/roboterax/Fast-RUA/tree/main/harness/src/rua_harness/real/franka)。

### 回到课程最开始的四个问题
- 通用 Agent 解释模型如何通过 Tool 与 Environment 交互；通用 Agent Training 解释如何利用专家轨迹或环境奖励更新模型；HexaShell 展示如何把同一套 Harness 思想迁移到机器人感知和运动；Fast-RUA 展示如何在这个具身闭环中收集数据、进行 SFT 与 RL，并部署高效 VLM。

### 部署流程
- Fast-RUA 论文在 Franka Research 3 上 5 项任务各 10 次，基础模型加同一 Harness 成功 9/50（18%），训练模型 35/50（70%）。这是该平台与协议下的结果，不代表其他机器人。论文的 zero-shot 指不使用真机训练数据；仓库另有面向 FR3 的定制仿真训练 checkpoint。无需真机微调不等于无需适配或目标本体相关仿真。[F14](https://github.com/roboterax/Fast-RUA/blob/main/docs/real_robot.md) [F16](https://arxiv.org/html/2612.06021v1)

### 一套系统，两种优化方向
- 完整性能由模型参数 $\theta$ 和 Harness 设计 $\phi$ 共同决定。固定模型改进工具、几何、控制、Prompt 和安全；固定主要接口，通过 SFT、蒸馏或 RL 改进模型；通过独立评估分析失败，交替优化。学习型低层策略也可作为工具独立训练和部署，不必由 VLM 逐帧控制。
- **结课验收。** 学生应能够完整解释 General Agent 的闭环运行、模型如何从真实轨迹学习、具身 Harness 如何将代码变成物理行为、Fast-RUA 如何进行多轮 SFT/RL，以及如何将训练后的模型部署到经过独立验证的机器人系统。通用原理、具身系统和训练算法必须互相配合；任何一层不能代替其他层。参考：[H1](https://github.com/HexaFuture/HexaShell/blob/main/README.md) [H12](https://github.com/HexaFuture/HexaShell) [F1](https://github.com/roboterax/Fast-RUA/blob/main/README.md) [F16](https://arxiv.org/html/2612.06021v1)。

完整推导、公式与配套实验见课程原文：[推理与部署 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192)
- [Speculative Sampling 解读](https://huggingface.co/blog/speculative-decoding)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)

## 关联技能点

→ `llm`、`vllm`、`quant`、`onnx-trt`、`triton`、`fast-token`
