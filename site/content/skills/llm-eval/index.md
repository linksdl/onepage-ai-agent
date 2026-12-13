+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "大模型评测"
skill_id = "llm-eval"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "大模型评测：评测集建设、污染控制、基准选择、自动化评测框架、人工评测与统计显著性。"
math = false
+++

# 大模型评测

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`llm-eval`

## 技能概述

大模型评测不是“跑一个榜单分数”。它要回答四个问题：模型在某能力上表现如何、为什么、是否可靠、能否与业务目标对应。评测体系由**任务定义、数据集、指标、运行框架、人工校验和统计方法**组成。一个好评测集能指导训练与上线，一个坏评测集只会制造虚假的领先。

主线是：**能力拆解 → 数据集与污染控制 → 指标与协议 → 自动/人工评测 → 统计分析与迭代**。

```mermaid
flowchart TD
    C[能力维度定义] --> D[评测集构建]
    D --> P[污染/重复/难度检查]
    P --> R[统一推理协议]
    R --> A[自动指标/模型裁判]
    A --> H[人工抽检]
    H --> S[统计显著性与分层分析]
    S --> I[训练/产品决策]
```

## 能力维度

| 维度 | 典型任务 | 指标 |
| --- | --- | --- |
| 知识 | MMLU、领域问答 | Accuracy |
| 推理 | 数学、逻辑、代码 | pass@k、准确率 |
| 语言 | 摘要、翻译、写作 | ROUGE/BLEU/人工 |
| 指令遵循 | 格式、约束、角色 | 合规率 |
| 工具使用 | function calling、Agent 任务 | 成功率、步骤效率 |
| 安全 | 越狱、偏见、隐私 | 违规率、拒答质量 |
| 长上下文 | 检索、多文档推理 | needle、长文档 QA |
| 事实性 | 引用、RAG 问答 | claim accuracy |

## 评测集建设

- 明确任务来源与真实分布，避免只用公开 benchmark；
- 分层采样：简单/中等/困难、领域、语言、长度、时间；
- 设置 held-out 测试集，训练过程不可见；
- 去重与污染检测：与训练语料、few-shot、prompt 模板比对；
- 标注一致性：多人标注、 adjudication、标注指南；
- 加入对抗样本和边界样本；
- 记录数据来源、许可、时间戳与版本。

业务评测集最好来自真实日志或用户任务分层，并做脱敏处理。

## 指标选择

- 分类问答：Accuracy、Macro-F1；
- 生成任务：BLEU/ROUGE 只能作为弱参考；
- 事实性：claim-level accuracy、引用支持率；
- 代码：pass@k、编译率、测试通过率；
- Agent：任务成功率、步数、成本、重试率、安全违规数；
- 对话：帮助性、相关性、安全性、风格一致性；
- 概率质量： perplexity、校准误差；
- 效率：TTFT、TPOT、token 成本、延迟 P95。

指标必须和决策绑定。若上线目标是“减少人工客服转接”，就应把转接率作为核心指标，而不是只看 benchmark。

## 自动化评测框架

常见工具：

- LM Eval Harness：标准化多任务评测；
- OpenCompass：多模型、多数据集评测；
- Hugging Face Evaluate/LightEval：指标与任务封装；
- 自建 runner：适合业务私有集、工具调用和 Agent 评测。

统一协议要固定：

1. prompt 模板；
2. few-shot 示例；
3. 解码参数：temperature、top_p、max tokens；
4. 重试与截断规则；
5. 输出解析与答案抽取；
6. 随机种子与运行环境；
7. 成本和耗时统计。

任何一项不一致，分数都不可比。

## 模型裁判

用强模型打分低成本、可扩展，但有偏差：

- 偏好冗长回答；
- 对自家模型或特定风格偏袒；
- 难以验证事实；
- 对格式和语言敏感。

缓解方式：成对比较、随机顺序、多角度 rubric、给出证据要求、与人工标注校准、保留一致性检查样本。

## 人工评测

适合高风险、主观或新型任务：

- 制定 rubric：正确性、完整性、相关性、安全、风格；
- 盲评和双人交叉；
- 记录分歧并迭代标准；
- 对高频错误做错误分析；
- 抽样比例要覆盖长尾，不只看简单样本；
- 人工结果用于校准自动指标和模型裁判。

## 统计与报告

- 多次运行报告均值与方差；
- 使用置信区间，不迷信小数点差异；
- 成对比较用 paired bootstrap 或符号检验；
- 分层报告：领域、难度、语言、长度；
- 报告失败案例，而不只是平均分；
- 明确模型版本、prompt 版本和评测时间。

## 常见错误

| 错误 | 后果 |
| --- | --- |
| 训练集与测试集污染 | 分数虚高 |
| 只报平均分 | 长尾能力被掩盖 |
| 解码参数不一致 | 结果不可比 |
| 用模型裁判不校准 | 风格偏差被当成能力 |
| 忽略成本与延迟 | 线上不可用 |
| 只看榜单 | 与业务目标脱节 |

## 面试追问链

1. **Q**：为什么 benchmark 分数高不代表业务好用？
   **A**：公开 benchmark 与真实任务分布不同，可能污染，且缺少延迟、成本、安全、交互等约束。业务评测应来自真实场景并绑定上线指标。

2. **Q**：如何检测评测集污染？
   **A**：对训练语料、文档、few-shot 和测试集做 n-gram/embedding 去重，检查公开数据集泄露，并记录来源和时间戳。

3. **Q**：模型裁判有哪些偏差？
   **A**：偏好长回答、特定风格或熟悉表达，可能忽略事实错误。需与人工标注校准，使用盲评、成对比较和明确 rubric。

4. **Q**：生成任务为什么不能只看 BLEU/ROUGE？
   **A**：它们依赖表面 n-gram 重叠，无法衡量语义正确性与事实性。高质量不同表述可能被低估，错误但相似的表述可能得分高。

5. **Q**：Agent 评测应该看什么？
   **A**：任务成功率、安全性、步数效率、工具调用正确率、成本和失败恢复能力，而不只看最终回答是否像正确。

## 推荐学习资源

- [Hugging Face Evaluate 文档](https://huggingface.co/docs/evaluate/)
- [LM Eval Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [OpenCompass 官方文档](https://opencompass.readthedocs.io/)
- [HELM: Holistic Evaluation of Language Models](https://crfm.stanford.edu/helm/latest/)
- [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)

## 关联技能点

`eval-ml`（机器学习评测）、`eval-protocol`（评测协议）、`agent-eval`（Agent 评测）、`hallucination`（幻觉抑制）、`llm-system`（大模型系统）、`data-quality`（数据质量）、`grpo`（策略优化）。
