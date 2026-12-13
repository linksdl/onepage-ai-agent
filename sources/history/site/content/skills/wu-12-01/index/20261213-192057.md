+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "吴恩达·概率的基本要素"
skill_id = "wu-12-01"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 1
description = "为了定义集合上的概率，我们需要一些基本元素，"
math = true
+++

# 概率的基本要素

为了定义集合上的概率，我们需要一些基本元素，
-  样本空间$\Omega $：随机实验的所有结果的集合。在这里，每个结果 $w \in \Omega $ 可以被认为是实验结束时现实世界状态的完整描述。

- 事件集（事件空间）$\mathcal{F}$：元素 $A \in \mathcal{F}$ 的集合（称为事件）是 $\Omega $ 的子集（即每个 $A \subseteq \Omega$ 是一个实验可能结果的集合）。

  备注：$\mathcal{F}$需要满足以下三个条件：

  (1) $\emptyset  \in \mathcal{F}$

  (2) $A \in \mathcal{F} \Longrightarrow \Omega \backslash A \in \mathcal{F}$

  (3) $A_1,A_2,\cdots A_{i} \in \mathcal{F}\Longrightarrow\cup_{i} A_{i} \in \mathcal{F}$

-  概率度量$P$：函数$P$是一个$  \mathcal{F} \rightarrow \mathbb{R}$的映射，满足以下性质：
  - 对于每个 $A \in \mathcal{F}$，$P(A) \geq 0$, 
  
  - $P(\Omega) = 1$
  
  - 如果$A_1 ,A_2 ,\cdots$ 是互不相交的事件 (即 当$ i \neq j$时，$A_{i} \cap A_{j}=\emptyset$ ), 那么：
$$
P\left(\cup_{i} A_{i}\right)=\sum_{i} P\left(A_{i}\right)
$$

以上三条性质被称为**概率公理**。

**举例**：

考虑投掷六面骰子的事件。样本空间为$\Omega= \{1，2，3，4，5，6\}$。最简单的事件空间是平凡事件空间$\mathcal{F} = \{\emptyset,\Omega\}$.另一个事件空间是$\Omega$的所有子集的集合。对于第一个事件空间，满足上述要求的唯一概率度量由$P(\emptyset) = 0$，$p(\Omega)= 1$给出。对于第二个事件空间，一个有效的概率度量是将事件空间中每个事件的概率分配为$i/6$，这里$i$ 是这个事件集合中元素的数量；例如$P(\{1,2,3,4\}) =4/6$，$P(\{1,2,3\}) =3/6$。

**性质：**

- 如果$A \subseteq B$，则：$ P(A) \leq P(B)$
- $P(A \cap B) \leq min(P(A),P(B) )$
- (布尔不等式)：$P(A \cup B) \leq P(A)+P(B)$
- $P(\Omega |A ) =1-P(A)$
- (全概率定律)：如果$A_1，\cdots，A_k$是一些互不相交的事件并且它们的并集是$\Omega$，那么它们的概率之和是1
