+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "μP 参数化"
skill_id = "mu-param"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Maximal Update Parameterization（μP）：宽度相关的初始化与学习率缩放、μTransfer 小模型调参迁移大模型，含缩放规则、对比表与面试追问链。"
math = true
+++

# mu-param

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`mu-param`

## 技能概述

大模型调参极其昂贵，μP（Maximal Update Parameterization）解决的核心问题是：能否在小模型上调好超参，再"零成本"迁移到大模型？μP 通过一套参数化规则，让模型的某些超参（学习率、初始化方差）在不同宽度下保持"最优值不变"，从而实现 μTransfer——在小模型上搜索超参，直接用于大模型。

主线：**宽度无关的激活尺度 → 参数初始化与学习率按宽度缩放 → 小模型调参 → 迁移大模型**。

```mermaid
flowchart TD
    A[标准参数化<br/>超参随宽度变化] --> B[μP 参数化<br/>超参宽度无关]
    B --> C[小模型上网格搜索超参]
    C --> D[μTransfer: 直接迁移到大模型]
    D --> E[无需在大模型上重调]
```

## μP 缩放规则

在标准参数化下，宽度 $n$ 增大时激活尺度爆炸或消失，导致最优学习率随宽度变化。μP 规定：
- 初始化方差：输入/输出层按 $1/n$ 或 $1/\sqrt{n}$ 缩放，隐藏层按 $1/n$ 缩放。
- 学习率：权重矩阵的学习率按 $1/n$ 缩放（embedding 除外）。
- 激活尺度：保持 $\Theta(1)$，与宽度无关。

这样"特征学习"在无限宽度极限下有良好定义，最优超参趋于稳定。

## 对比

| 维度 | 标准参数化 | μP |
|---|---|---|
| 初始化 | 固定方差 | 按宽度缩放 |
| 学习率 | 与宽度无关（实际需重调） | 按宽度 $1/n$ 缩放 |
| 最优超参 | 随宽度漂移 | 宽度无关 |
| 调参成本 | 大模型上搜索昂贵 | 小模型搜→迁移 |

## 代码：μP 参数化要点（伪代码）

```python
def mup_scale_param(shape, fan_in, is_output=False):
    # 隐藏层权重方差 ~ 1/fan_in，输出层 ~ 1/fan_in
    std = 1.0 / (fan_in ** 0.5)
    return torch.randn(shape) * std

def mup_lr(base_lr, width, is_matrix=True):
    # 矩阵参数学习率按 1/width 缩放，bias/norm 不缩放
    return base_lr / width if is_matrix else base_lr
```

## 面试追问链

- **Q：μP 解决什么问题？** → 让超参（尤其学习率）在不同模型宽度下最优值稳定，从而能在小模型上调参再迁移到大模型，省去大模型调参的巨额成本。
- **Q：为什么标准参数化的超参随宽度漂移？** → 宽度增大改变激活尺度与梯度尺度，最优学习率随之变化，导致小模型的超参不能直接用于大模型。
- **Q：μTransfer 的前提？** → 模型需用 μP 参数化、深度/训练步数等保持一致，超参才可靠迁移。
- **Q：μP 对哪些超参有效？** → 主要是学习率、初始化方差、部分正则参数；不是所有超参都宽度无关。
- **Q：实际使用 μP 的代价？** → 需要改造模型的初始化与优化器（按参数形状分组设置学习率），有现成库（mup）支持。

## 推荐学习资源

- [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466)
- [μP 官方实现 mup](https://github.com/microsoft/mup)
- [Yang et al. 参数化系列工作](https://arxiv.org/abs/2001.08361)

## 关联技能点

→ `init`、`dl-opt`、`scaling-law`、`train-stability`、`pt-amp`、`tuning`

