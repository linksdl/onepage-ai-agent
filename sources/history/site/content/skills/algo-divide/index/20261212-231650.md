+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "分治"
skill_id = "algo-divide"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "归并、快速选择（第 k 大，平均 O(n)）、最近点对"
math = false
source = "sources/content/skills/algo-divide.md"
+++

# 分治

> **等级**：进阶 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-divide`

## 技能概述

归并、快速选择（第 k 大，平均 O(n)）、最近点对

## 知识点拆解

- **归并**
- **快速选择（第 k 大**
- **平均 O(n)）**
- **最近点对**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「归并」的原理与适用场景？
- 能否说清「快速选择（第 k 大」的原理与适用场景？
- 能否说清「平均 O(n)）」的原理与适用场景？
- 能否说清「最近点对」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第10章-成分句法分析.ipynb`（sha `70f870892ca7`）· 第10章-成分句法分析

```python
# 代码来源于GitHub项目yzhangcs/crfpar
# （Copyright (c) 2020, Yu Zhang, MIT License（见附录））
import torch

def cky(scores, mask):
    '''
    scores：大小为批大小 * 序列长度 * 序列长度，
    每个位置表示跨度的打分，例如scores[0,1,2]就表示
    第0个输入样例上跨度(1,2)的打分（跨度(i,j)不包括j位置，
    因此跨度(1,2)即对应的只有1个词的跨度的打分）。

    mask：与scores的大小一样，表示对打分的掩码，
    根据句子长度的不同，掩码大小不同。假设句子0长度为5，
    那么mask[0,:5,:5]中所有值都为1，mask[0]上的其余位置为0
    '''
    # 通过对掩码求和的方式找到每个句子的长度
    lens = mask[:, 0].sum(-1).long()
    # 批大小 * 序列长度 * 序列长度 -> 序列长度 * 序列长度 * 批大小，
    # 方便后续运算
    scores = scores.permute(1, 2, 0)
    seq_len, seq_len, batch_size = scores.shape

    # 复制一个新的与scores大小相同的张量，其中s表示新计算出的跨度得分，
    # p表示得分最高的位置（也就是max k），位置信息用long()表示
    s = scores.new_zeros(seq_len, seq_len, batch_size)
    p = scores.new_zeros(seq_len, seq_len, batch_size).long()

    # 设w为跨度，从小的跨度到大跨度进行遍历
    for w in range(1, seq_len):
        # 通过seq_len - w可以计算出当前长度有多少长度为w的跨度
        n = seq_len - w
        # 根据n生成0到n的列表
        starts = p.new_tensor(range(n)).unsqueeze(0)

        # 当跨度w为1的时候，没有中间值k，
        # 直接将结果赋值到s中作为max score
        if w == 1:
            # diagonal(w)表示抽取对角线，w的大小为偏置，
            # 当偏置为0时，则直接为对角线，
            # 当偏置大于0，则对角线上移（也就是(0,1),(1,2),……）
            # 具体细节请查看PyTorch文档
            s.diagonal(w).copy_(scores.diagonal(w))
            continue

        # 计算跨度为w情况下，s_best(i,k)+s_best(k,j)的值，
        # strip()函数下面会介绍，
        # 它每次取出大小为n * w-1 * batch_size的矩阵
        s_span = stripe(s, n, w-1, (0, 1)) + stripe(s, n, w-1, (1, w), 0)
       

