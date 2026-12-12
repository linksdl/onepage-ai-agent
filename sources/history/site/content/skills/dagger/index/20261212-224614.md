+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DAgger"
skill_id = "dagger"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "数据集聚合、模仿学习分布偏移修正"
math = false
source = "sources/content/skills/dagger.md"
+++

# DAgger

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`dagger`

## 技能概述

数据集聚合、模仿学习分布偏移修正

## 关键要点（联网核实）

DAgger（Dataset Aggregation）由 Ross 等提出，解决 BC 的分布偏移：让当前策略 πθ 自己 rollout 收集访问状态，再由专家对这些状态回标动作 π*(s)，聚合 D_i = D_{i-1} ∪ {(s, π*(s))} 后重训。理论上把累计代价从 BC 的 O(T²ε) 改善到 O(Tε)；2–3 轮即显著改善。变体：β-DAgger（概率标注、β 递减）、HG-DAgger（人工接管回标）、Filter/Reverse DAgger。瓶颈是专家在线标注成本。

## 知识点拆解

- **数据集聚合**
- **模仿学习分布偏移修正**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「数据集聚合」的原理与适用场景？
- 能否说清「模仿学习分布偏移修正」的原理与适用场景？
