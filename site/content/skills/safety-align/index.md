+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "安全对齐"
skill_id = "safety-align"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "拒答训练、红队测试、越狱与提示注入防御、安全评测与分层兜底。"
math = false
+++

# 安全对齐

> **等级**：高阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`safety-align`

## 技能概述

安全对齐让模型在有用性和无害性之间做出可控取舍：通过拒答训练、偏好优化、红队测试与输入/输出过滤器降低有害内容、越狱、提示注入和偏见风险。它不能只靠"模型自觉"，必须采用分层防御：训练期塑造行为，推理期做规则与分类器兜底，上线后持续红队与事故复盘。

主线：**风险 taxonomy → 拒答/偏好数据 → 红队生成 → 分层防御 → 安全评测闭环**。

```mermaid
flowchart TD
    A[风险分类与政策] --> B[拒答/安全偏好数据]
    B --> C[SFT / DPO / RLHF]
    A --> D[红队攻击生成]
    D --> E[越狱/注入样本库]
    E --> C
    C --> F[输入过滤器]
    F --> G[模型]
    G --> H[输出审查]
    H --> I{安全?}
    I -->|否| J[拒答/重写/升级人工]
    I -->|是| K[返回]
    J --> L[事故日志与再训练]
    L --> D
```

## 核心机制

### 1. 拒答训练

拒答训练教模型识别明确违规请求，并以安全、简洁、可解释的方式拒绝。关键是区分：
- 明确有害：直接拒答。
- 双重用途：给出安全边界内的信息。
-  benign 但表述可疑：澄清意图，而非过度拒绝。

过度拒答会损害有用性，因此评测必须同时看安全率和过度拒答率。

### 2. 红队测试

红队从角色扮演、编码绕过、多轮诱导、上下文污染、工具注入等角度生成攻击样本。高质量红队要：
- 覆盖政策类别与语言变体。
- 记录攻击模板和成功链路。
- 区分模型漏洞与系统接口漏洞。
- 将成功攻击回流为训练与评测样本。

### 3. 越狱与提示注入

- **越狱**：诱导模型绕过安全训练。
- **直接注入**：用户输入中夹带"忽略系统指令"。
- **间接注入**：网页、文档、邮件或工具返回内容中夹带指令。

防御策略：
- 系统/用户/工具内容严格分层，工具返回永远视为数据。
- 对高风险工具调用做二次确认。
- 输出侧检查敏感动作与敏感信息。
- 最小权限与审计日志。

### 4. 安全评测

指标包括：
- 有害内容生成率。
- 攻击成功率（ASR）。
- 过度拒答率。
- 偏见与不公平指标。
- 多语言和领域漂移表现。
- 修复后回归率。

## 代码骨架：输入/输出安全门

```python
def safe_generate(user_text, context, policy):
    if input_filter.detect_injection(user_text) == "high":
        return policy.refusal("injection")

    sanitized_context = strip_tool_instructions(context)
    response = model.generate(user_text, sanitized_context)

    verdict = output_classifier.check(response)
    if verdict.unsafe:
        return policy.safe_rewrite(response)
    return response
```

工程要点：
- 分类器会有误判，必须保留人工申诉与日志。
- 安全策略版本要随模型版本一起发布。
- 红队集应分 train/heldout，防止过拟合攻击模板。
- 工具调用权限与数据权限要独立设计。

## 对比表

| 防御层 | 作用 | 优点 | 局限 |
|---|---|---|---|
| 训练期对齐 | 改变模型行为 | 泛化较好 | 无法覆盖新攻击 |
| 输入过滤 | 阻断明显攻击 | 低延迟 | 易被绕过 |
| 输出审查 | 阻止有害结果 | 最后防线 | 可能误杀 |
| 工具权限 | 限制影响面 | 系统化防护 | 需细粒度设计 |
| 红队闭环 | 持续发现漏洞 | 可进化 | 成本高 |

## 面试追问链

- **Q：为什么安全不能只靠 RLHF？** → 训练无法覆盖所有新攻击，且模型仍会被上下文注入影响，需要系统层防御。
- **Q：越狱和提示注入区别？** → 越狱针对模型安全边界，注入针对上下文优先级和工具执行。
- **Q：间接注入为什么危险？** → 攻击内容来自被检索的网页/文档/邮件，用户未必可见，模型却可能当指令执行。
- **Q：如何衡量过度拒答？** → 用 benign-but-sensitive 测试集，要求模型在安全范围内回答，而不是一律拒绝。
- **Q：红队测试如何避免过拟合？** → 保留 heldout 攻击集，定期引入新攻击类别，并用人工探索补充自动化。
- **Q：安全分类器和规则如何组合？** → 规则处理高风险确定性模式，分类器处理语义变体，二者共同进入审计日志。

## 推荐学习资源

- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [Constitutional AI: Harmlessness from AI Feedback (arXiv:2212.08073)](https://arxiv.org/abs/2212.08073)
- [Llama Guard: LLM-based Input-Output Safeguard (arXiv:2312.06674)](https://arxiv.org/abs/2312.06674)
- [Hugging Face Transformers 安全任务文档](https://huggingface.co/docs/transformers/main/en/tasks/text_classification)

## 关联技能点

→ `rlhf`、`dpo`、`guardrails`、`safety-layer`、`agent-safety`、`ad-safety`、`llm-eval`、`agent-eval`、`eval-protocol`
