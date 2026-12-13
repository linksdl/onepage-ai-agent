+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数据方法论"
skill_id = "data-system"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "数据方法论：数据分布分析、数据价值评估、以数据为中心的系统化改进思路，含对比表与面试追问链。"
math = false
+++

# 数据方法论

> **等级**：资深 ｜ **子领域**：机器学习 ｜ **技能 ID**：`data-system`

## 技能概述

数据方法论是**从数据角度系统化提升模型**的思维框架，而非具体的工程管线（工程落地见 `data-loop`）。核心主张是**以数据为中心（Data-Centric AI）**：与其反复调模型，不如系统分析数据分布、识别数据瓶颈、针对性改进数据。包括：**分布分析**（训练 vs 真实分布的 gap、类别/场景覆盖）、**数据价值评估**（哪些样本对性能贡献大）、**问题归因**（模型错误是数据问题还是模型问题）、**改进优先级**（用最小数据改动获最大收益）。它是资深工程师判断"该调模型还是该补数据"的决策基础（见 `embodied-data`、`corner-case`、`distribution-shift`）。

主线：**数据分布分析 → 问题归因 → 价值评估 → 改进策略 → 效果验证**。

```mermaid
flowchart TD
    A[模型表现不佳] --> B{问题归因}
    B -->|数据问题| C[分布分析<br/>训练vs真实/覆盖度]
    B -->|模型问题| D[调模型/架构]
    C --> E[数据价值评估<br/>哪些样本重要]
    E --> F[改进策略<br/>补数据/重标注/配比]
    F --> G[效果验证<br/>回归评测]
    G --> A
```

## 分布分析

- **训练 vs 真实分布**：对比训练数据与部署数据的特征分布（场景、类别、光照、行为），找 gap（见 `distribution-shift`）；
- **覆盖度**：类别均衡、场景组合覆盖、长尾占比（见 `corner-case`）；
- **切片分析（slice-based）**：按子群体/场景分层看性能，发现"总体高但某切片很差"（见 `bench-embodied` 的分层报告、`algo-arch` 的决策）；
- **可视化与统计**：embedding 分布、聚类、统计量对比，发现异常/缺失。

## 问题归因：数据还是模型？

关键判断：

- 若某类错误集中出现在**训练中稀少/缺失**的场景 → 数据覆盖问题（补数据）；
- 若数据充分但模型仍错 → 模型容量/架构/优化问题（调模型）；
- 若标注本身有错 → 数据质量问题（修标注，见 `embodied-data`）；
- 用**错误分析**（人工看一批错误样本归类）快速定位主因——这是最实用的一步。

## 数据价值评估

- **影响函数/数据 Shapley**：量化单样本对模型性能/损失的贡献（昂贵，近似方法）；
- **不确定性/难度**：高损失、高不确定样本往往信息量大（见 `corner-case`、`active-percep`）；
- **代表性**：覆盖未被代表的场景簇的样本价值高；
- **边际收益**：加这批数据预计提升多少——用小规模实验验证（见 `algo-arch` 的固定变量对比）。

## 改进策略与优先级

| 问题 | 策略 |
| --- | --- |
| 覆盖不足 | 补采/生成长尾场景（见 `corner-case`、`simd`） |
| 标注错误 | 清洗/重标注（见 `embodied-data`） |
| 分布 mismatch | 重加权/领域适配（见 `cpt`、`data-pipeline`） |
| 数据冗余 | 去重/筛选（见 `data-pipeline`） |
| 数据稀缺 | 增广/合成（见 `demo-aug`、`cosmos`） |

**优先级**：按"预期收益 / 成本"排序，先做高 ROI 的数据改动，用实验验证（见 `data-loop` 的闭环、`bench-embodied`）。

## 面试追问链

1. **Q**：Data-Centric AI 和 Model-Centric 的区别？
   **A**：Model-Centric 反复改模型/超参追求提升；Data-Centric 系统性分析并改进数据（分布、覆盖、质量、配比）。实践中数据往往是瓶颈，改数据的 ROI 常高于改模型。
2. **Q**：怎么判断模型错误是数据问题还是模型问题？
   **A**：做错误分析归类——若错误集中在训练中稀少/缺失的场景、或标注本身有误，是数据问题；若数据充分且正确仍错，多半是模型容量/架构/优化问题。
3. **Q**：什么是切片分析，为什么重要？
   **A**：按子群体/场景分层评估性能。总体指标可能掩盖某些切片的严重退化（如某类场景成功率极低），切片分析暴露这些盲点，指导针对性补数据（见 `bench-embodied`）。
4. **Q**：怎么评估一批数据值不值得加？
   **A**：看它覆盖了多少未代表场景（代表性）、信息量（难度/不确定性）、预期边际收益，并用小规模实验验证增益，按 ROI 排序投入（见 `algo-arch`、`corner-case`）。

## 推荐学习资源

- [Data-Centric AI 官网](https://www.datacentricai.org/)
- [Data-centric AI 综述 (arXiv:2306.13441)](https://arxiv.org/abs/2306.13441)
- [Dataset Cartography (arXiv:2009.10795)](https://arxiv.org/abs/2009.10795)
- [Hugging Face Datasets 文档](https://huggingface.co/docs/datasets/)

## 关联技能点

→ `data-loop`、`embodied-data`、`data-pipeline`、`corner-case`、`distribution-shift`、`bench-embodied`

