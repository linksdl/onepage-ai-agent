+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "句法分析"
skill_id = "syn-parse"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 15:50"
version = 2
description = "句法分析：成分句法（CFG、CKY、内向算法、双仿射跨度打分、基于转移）与依存句法（Eisner、MST、arc 打分、转移系统），含图算法、损失、代码骨架与面试追问链。以动手学自然语言处理句法章节为主体。"
math = true
+++

# 句法分析（Syntactic Parsing）

> **等级**：高阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`syn-parse`

## 技能概述

句法分析把一串词组织成结构化的**句法树**，分两大流派：

- **成分句法（constituency）**：把句子递归切分成短语（NP/VP/PP…），得到一棵短语结构树，如 `(S (NP 我) (VP 学习 (NP NLP)))`；
- **依存句法（dependency）**：不设短语层，直接在词与词之间建立"中心词 → 依存词"的弧（如 nsubj/obj），得到一棵依存树。

两者的现代做法都是**给候选结构打分 + 用动态规划/图算法解码出全局最优树**，难点在解码算法（CKY / Eisner / MST）和可微训练。核心部件是**双仿射打分器**。

```mermaid
flowchart TD
    A[词序列 x1..xn] --> B[编码器<br/>LSTM/Transformer 得词表示]
    B --> C[打分器<br/>双仿射: 跨度/弧打分]
    C --> D{哪种句法?}
    D -->|成分| E[CKY / 内向算法<br/>最优短语树]
    D -->|依存| F[Eisner / MST<br/>最优依存树]
    D -->|转移| G[Shift-Reduce<br/>栈+缓存逐步建树]
    E --> H[句法树]
    F --> H
    G --> H
```

## 双仿射打分器（Biaffine）

句法分析的打分核心：把两个位置的表示 $x_i,x_j$ 映射成一个分数——**边预测**输出标量（这条弧/跨度存在吗），**标签预测**输出标签数目的向量（这条弧是什么关系）。

$$\mathrm{score}(x_i,x_j)=x_i^\top \mathbf{U}\,x_j + \mathbf{W}_x x_i + \mathbf{W}_y x_j + b$$

其中 $\mathbf U$ 是双仿射矩阵。当输出是标签时，常把 $\mathbf U$ 换成**对角矩阵**做逐标签打分，大幅降低参数量与计算复杂度。双仿射比简单的逐维度拼接/点积表达力更强，是成分与依存分析的通用打分部件。

## 成分句法：CKY 与内向算法

成分句法给每个**跨度** $(i,j)$ 打分（覆盖词 $i..j$ 的短语有多可能是个成分），再解码出最优二叉树。

- **CKY（Cocke-Kasami-Younger）**：动态规划。对长度从 1 到 $n$ 的每个跨度，枚举所有二分点 $k$，取 $\max_{i\le k<j}[\mathrm{score}(i,k)+\mathrm{score}(k+1,j)+\mathrm{score}(i,j)]$，自底向上填满 $n\times n$ 上三角表即得全局最优树。复杂度 $O(n^3)$。
- **内向算法（Inside）**：CKY 的"概率版"——把 $\max$ 换成 $\log\text{-sum-exp}$（用 `logsumexp` 防数值溢出），计算**所有可能树的得分之和** $Z$，用于训练时求归一化概率。

训练损失是结构化的负对数似然：

$$\mathcal{L}=-\big(\underbrace{\sum_{(i,j)\in T_{\text{gold}}}\mathrm{score}(i,j)}_{\text{目标树得分}}-\underbrace{\log Z}_{\text{所有树得分和}}\big)$$

即"让金标树得分高、同时压低所有树的总配分"。推理时用 CKY 取最大树。

## 依存句法：Eisner 与 MST

依存分析给每条**弧** $(h,d)$ 打分（词 $h$ 作为词 $d$ 的中心词有多可能），解码出一棵合法树。

- **基于图的方法**：对每个词独立预测其中心词（弧概率），再解码成树。若各自取 argmax 会**产生环**（如 4→5 且 5→4）或不连通，所以要加约束：
  - **Eisner 算法**：动态规划，约束输出为无环、单根、投影（projective）树，复杂度 $O(n^3)$；
  - **MST 算法**：用最大生成树（Chu-Liu/Edmonds）从弧分数里选出权重最大且无环的树，能处理非投影情况。
- **基于转移的方法（Shift-Reduce / arc-standard）**：维护一个**栈**和一个**缓存**（未处理词），每步预测动作（SHIFT 把词入栈、LEFT-ARC/RIGHT-ARC 建弧、REDUCE 归约），直到缓存空、栈里剩根目录。训练即动作分类，解码是贪心/beam 走一遍。

训练损失常用弧上的交叉熵（预测每个词的中心词分布 vs 金标弧）；基于转移的则是动作序列的交叉熵。

## 代码骨架

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Biaffine(nn.Module):
    """双仿射打分：x -> 边/标签分数"""
    def __init__(self, n_in, n_out=1):
        super().__init__()
        self.U = nn.Parameter(torch.randn(n_out, n_in + 1, n_in + 1))
    def forward(self, x, y):
        # x:[B,L,n_in], y:[B,R,n_in]
        x1 = torch.cat([x, torch.ones_like(x[..., :1])], -1)
        y1 = torch.cat([y, torch.ones_like(y[..., :1])], -1)
        return torch.einsum('bli,oij,brj->bolr', x1, self.U, y1)

def cky(scores, mask):
    """scores:[B,n,n] 跨度打分 -> 最优树得分；O(n^3)"""
    B, n, _ = scores.shape
    best = scores.clone()
    for length in range(2, n):
        for i in range(n - length):
            k = i + length
            cand = best[:, i, i:k].unsqueeze(2) + best[:, i+1:k+1, k].unsqueeze(1)
            best[:, i, k] = scores[:, i, k] + cand.max(dim=1).values
    return best
```

## 面试追问链

- **Q：成分句法和依存句法的区别？** → 成分切短语树（NP/VP），依存建词与词的弧（nsubj/obj）；前者有非终结符节点，后者只有词节点。
- **Q：CKY 与内向算法的关系？** → CKY 把二分点的分数取 max 解码最优树；内向算法把 max 换成 log-sum-exp 求所有树的得分和，用于训练归一化。
- **Q：为什么依存解码不能各自取 argmax？** → 会产生环和多根，不是合法树；需 Eisner（动态规划、投影树）或 MST（最大生成树）加结构约束。
- **Q：双仿射为什么比点积强？** → 引入可学习的双线性矩阵 U，能建模两个表示各维度的交互，比简单点积/拼接表达力更强；对角化可降本。
- **Q：基于转移的句法分析怎么做？** → 栈+缓存，每步预测 SHIFT/ARC/REDUCE 动作建树，解码走一遍动作序列，训练是动作分类。
- **Q：什么是投影（projective）树？** → 依存弧画在词上方不交叉；Eisner 只解投影树，MST 可解非投影树。

## 推荐学习资源

- [动手学自然语言处理（Hands-on NLP）](https://hnlp.boyuai.com/)
- [SuPar：句子级结构化预测工具包](https://github.com/yzhangcs/parser)
- [STANZA 依存句法分析](https://stanfordnlp.github.io/stanza/)
- [Neural Dependency Parsing (Chen & Manning, 2014)](https://aclanthology.org/P14-1062/)

## 关联技能点

→ `hmm`、`transformer`、`tf-attention`、`ner`、`tokenization`
