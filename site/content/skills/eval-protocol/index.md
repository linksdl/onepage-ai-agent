+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "评测协议设计"
skill_id = "eval-protocol"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "评测协议设计：可复现、低方差的评测流程，涵盖数据集划分、指标选择、统计显著性与防泄漏，含对比表与面试追问链。"
math = false
+++

# 评测协议设计

> **等级**：高阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`eval-protocol`

## 技能概述

一个模型的"分数"只有在**明确、可复现、低方差**的评测协议下才有意义。评测协议设计要解决：用什么数据（划分与去重）、用什么指标（任务对齐）、如何保证公平可复现（固定种子、版本锁定）、结果是否可信（方差、置信区间、显著性检验）。大模型时代还要处理**数据污染**（训练集混入了测试题）和**评判者偏差**（LLM-as-judge 的位置/长度偏好）。糟糕的评测会系统性地误导迭代方向——比模型本身的问题更危险。

主线：**明确任务与指标 → 数据划分防泄漏 → 控制随机性 → 统计置信 → 报告可复现**。

```mermaid
flowchart TD
    A[定义任务目标] --> B[选择对齐指标<br/>准确率/F1/BLEU/人类偏好]
    B --> C[数据划分<br/>train/val/test 去重叠]
    C --> D[防泄漏<br/>去重/时间切分/污染检测]
    D --> E[控制随机性<br/>固定seed/版本锁定]
    E --> F[多seed重复<br/>均值±方差/置信区间]
    F --> G[显著性检验]
    G --> H[结构化报告<br/>配置+数据+代码版本]
```

## 数据集划分与防泄漏

- **三段划分**：train 训练、val 调参选模型、test 只最终评一次。反复用 test 调参等于"用测试集训练"，导致过拟合测试集；
- **去重与近重复**：训练集与测试集间做 n-gram / MinHash 去重，避免记忆导致虚高；
- **时间切分**：时序数据（用户行为、日志）按时间切分更贴近真实分布，随机切分会造成未来信息泄漏；
- ** contamination 检测**：LLM 评测要检查测试题是否出现在训练语料（如 GSM1k 之于 GSM8K），可用 n-gram 重叠、模型成员推断；
- **分组切分**：同源样本（同一用户/同一张图的增强）必须落在同一划分，否则信息跨越。

## 指标选择

| 任务 | 常用指标 | 陷阱 |
| --- | --- | --- |
| 分类 | Accuracy、Precision/Recall、F1、AUC | 类别不平衡时 Accuracy 失真，看 PR-AUC |
| 检测 | mAP、IoU、NDS | 阈值与评估范围必须固定（见 `ad-percep-lib`） |
| 生成 | BLEU/ROUGE、CIDEr | 与人类相关性弱，需补人工评测 |
| LLM 问答 | pass@k、准确率、Elo、胜率 | 位置偏差、长度偏差、评判者偏好 |
| 排序/检索 | NDCG、MRR、Recall@k | k 的取值影响结论 |

指标必须**与业务目标对齐**。生成任务尤其要搭配人工评测或 LLM-as-judge，并对 judge 做位置交换（消除位置偏好）、长度控制等校准。

## 控制随机性与可复现

- **固定随机种子**：Python / NumPy / PyTorch / CUDA 全部设 seed，开启 deterministic 算法（可能牺牲速度）；
- **版本锁定**：记录数据版本、代码 commit、模型权重 hash、依赖版本、超参配置；
- **多 seed 重复**：报告"均值 ± 标准差"而非单次最好值；小数据集用 bootstrap 估计置信区间；
- **显著性检验**：两个模型的差异用配对 t 检验 / Wilcoxon / bootstrap，避免"差 0.3 个点就宣称 SOTA"的误判；
- **A/B 在线评测**：线上流量实验要算样本量与功效（power），避免过早下结论。

## 可复现报告模板

一次评测至少记录：任务定义、数据版本与划分规则、预处理、模型权重标识、全部超参、随机种子、硬件与依赖、指标实现版本、原始逐样本结果（便于复核）。用 `dvc` / W&B / MLflow 追踪实验（见 `mlops`、`tracing`）。

## 面试追问链

1. **Q**：为什么不能反复在 test 集上调参？
   **A**：每次根据 test 结果改模型，等于把 test 信息泄漏进决策过程，最终 test 分数不再是无偏估计，泛化到真实数据会掉点。应只用 val 调参，test 最后一次性评估。
2. **Q**：LLM-as-judge 有哪些偏差，如何缓解？
   **A**：位置偏差（偏好靠前答案）、长度偏差（偏好更长）、自我增强偏差（偏好同模型输出）。缓解：交换答案位置取平均、控制长度、用更强/多评委、与人工标注对齐校准。
3. **Q**：两个模型准确率差 1 个百分点，能说更好吗？
   **A**：不能。要做显著性检验（配对检验/bootstrap 置信区间），看差异是否超过随机波动，尤其样本量小的时候。
4. **Q**：如何检测 benchmark 数据污染？
   **A**：用 n-gram/嵌入相似度找训练语料与测试题重叠、构造"新题"（如 GSM1k）看模型是否依然高分、做成员推断。

## 推荐学习资源

- [Hugging Face Evaluate](https://huggingface.co/docs/evaluate/)
- [Open LLM Leaderboard](https://huggingface.co/spaces/open-llm-leaderboard/open_llm_leaderboard)
- [HELM 评测框架](https://crfm.stanford.edu/helm/)
- [EleutherAI lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)

## 关联技能点

`llm-system`（推理系统）、`tracing`（可观测性）、`mlops`（MLOps）、`data-quality`（数据质量）、`ad-percep-lib`（3D 感知框架）、`rl-agent`（RL for Agent）。
