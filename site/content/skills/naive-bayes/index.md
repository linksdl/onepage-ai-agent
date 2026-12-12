+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "朴素贝叶斯"
skill_id = "naive-bayes"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "条件独立假设、拉普拉斯平滑、文本分类应用"
math = false
source = "sources/content/skills/naive-bayes.md"
+++

# 朴素贝叶斯

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`naive-bayes`

## 技能概述

条件独立假设、拉普拉斯平滑、文本分类应用

## 知识点拆解

- **条件独立假设**
- **拉普拉斯平滑**
- **文本分类应用**

## 资料说明

> 本地知识库 `/Users/shengdaolin/Techs/` 暂无与该技能直接对应的文档资料；本节内容基于技能定义整理，关键术语已联网核实。后续如本地补充相关资料，将自动关联到此页。

## 自测

- 能否说清「条件独立假设」的原理与适用场景？
- 能否说清「拉普拉斯平滑」的原理与适用场景？
- 能否说清「文本分类应用」的原理与适用场景？

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/3 概率与信息论.pdf`（sha `714d02f784df`）· 第10页

深度学习：概率与信息论 朱明超
3 图模型
机器学习算法会涉及到⾮常多的随机变量上的概率分布。利⽤分解可以减少表⽰联合分布的成本，于是⽤图来表⽰概率分布的分解，这称为结构化
概率模型 (Structured Probabilistic Model) 或者图模型 (Graphical Model)。
3.1 有向图模型（Directed Model）
有向图模型的概率可以因⼦分解 P (x) = P (x1, ...xi, ...) = ∏ i P (xi | PA(xi))，其中 PA(xi) 是 xi 的⽗节点，单个因⼦ P (xi|PA(xi)) 称为条件概率
分布 (CPD)。⽰例如下图所⽰，有：
P (a, b, c, d, e) = P (a)P (b | a)P (c | a, b)P (d | b)P (e | c)
图 1. 有向图⽰例
有向图的代表是贝叶斯网。
贝叶斯⽹与朴素贝叶斯模型建⽴在相同的直观假设上：通过利用分布的条件独立性来获得紧凑而自然的表示。贝叶斯⽹核⼼是⼀个有向⽆环图
(DAG)，其节点为论域中的随机变量，节点间的有向箭头表⽰这两个节点的依赖关系。
贝叶斯网可以看作是各特征节点间的依赖关系图 (有向⽆环图表⽰) 和各特征节点相对其依赖节点的条件概率表。
有向⽆环图可以由如下 3 种元结构构成：
• 同⽗结构。例如在上图中，若不考虑节点 a ，则 c 和 d 有同⼀⽗节点 b，于是 P (b, c, d) = P (b)P (c | b)P (d | b)。
• V 型结构。例如在上图中，若不考虑节点 a 到 b 的依赖关系，则 P (a, b, c) = P (a)P (b)P (c | a, b)。
• 顺序结构。例如在上图中，若仅考虑节点 a、b、d，则有 P (a, b, d) = P (a)P (b | a)P (d | b)。
基于此，我们对简化的条件概率分布 (如 P (c | a, b)) 获取条件概率表。同时，也可以求得联合概率分布 P (a, b, c, d, e) = P (a)P (b | a)P (c | a, b)P (d |
b)P (e | c)。
3.1.1 贝叶斯网的独立性
贝叶斯⽹的基本独⽴性体现在
• 局部独立性：给定⽗节点条件下，每个节点都独⽴于它的⾮后代节点。例如，给定⽗节点 c 时，e 与⽹中其他节点条件独⽴ =⇒ (e ⊥ a, b, d | c)
• 全局独立性 (d - 分离)：d - 分离是⽤来判断变量是否条件独⽴的图形化⽅法。它常见于以下三种条件独⽴的情况：
1. tail-to-tail
=⇒ 可以得知 P (a, b, c) = P (a | c)P (b | c)P (c)。
10

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第4章-文本分类.ipynb`（sha `e9506656bc83`）· 第4章-文本分类

下面几段代码展示朴素贝叶斯模型的训练和预测。这里使用的数据集为本书自制的Books数据集，包含约1万本图书的标题，分为3种主题。首先是预处理，针对文本分类的预处理主要包含以下步骤：

- 通常可以将英文文本全部转换为小写，或者将中文内容全部转换为简体，等等，这一般不会改变文本内容。
- 去除标点。英文中的标点符号和单词之间没有空格（如——“Hi, there!”），如果不去除标点，“Hi,”和“there!”会被识别为不同于“Hi”和“there”的两个词，这显然是不合理的。对于中文，移除标点一般也不会影响文本的内容。
- 分词。中文汉字之间没有空格分隔，中文分词有时比英文分词更加困难，此处不再赘述。
- 去除停用词（如“I”、“is”、“的”等）。这些词往往大量出现但没有具体含义。
- 建立词表。通常会忽略语料库中频率非常低的词。
- 将词转换为词表索引（ID），便于机器学习模型使用。

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第5章-文本聚类.ipynb`（sha `1a7823da3874`）· 第5章-文本聚类

```python
from scipy.special import logsumexp

# 无监督朴素贝叶斯
class UnsupervisedNaiveBayes:
    def __init__(self, K, dim, max_iter=100):
        self.K = K
        self.dim = dim
        self.max_iter = max_iter

        # 初始化参数，pi为先验概率分布，P用于保存K个朴素贝叶斯模型的参数
        self.pi = np.ones(K) / K
        self.P = np.random.random((K, dim))
        self.P /= self.P.sum(axis=1, keepdims=True)

    # E步骤
    def E_step(self, X):
        # 根据朴素贝叶斯公式，计算每个数据点分配到每个簇的概率分布
        for i, x in enumerate(X):
            # 由于朴素贝叶斯使用了许多概率连乘，容易导致精度溢出，
            # 因此使用对数概率
            self.Y[i, :] = np.log(self.pi) + (np.log(self.P) *\
                x).sum(axis=1)
            # 使用对数概率、logsumexp和exp，等价于直接计算概率，
            # 好处是数值更加稳定
            self.Y[i, :] -= logsumexp(self.Y[i, :])
            self.Y[i, :] = np.exp(self.Y[i, :])

    # M步骤
    def M_step(self, X):
        # 根据估计的簇概率分布更新先验概率分布
        self.pi = self.Y.sum(axis=0) / self.N
        self.pi /= self.pi.sum()
        # 更新每个朴素贝叶斯模型的参数
        for i in range(self.K):
            self.P[i] = (self.Y[:, i:i+1] * X).sum(axis=0) / \
                (self.Y[:, i] * X.sum(axis=1)).sum()
        # 防止除0
        self.P += 1e-10
        self.P /= self.P.sum(axis=1, keepdims=True)

    # 计算对数似然，用于判断迭代终止
    def log_likelihood(self, X):
        ll = 0
        for x in X:
            # 使用对数概率和logsumexp防止精度溢出
            logp = []
            for i in range(self.K):
                logp.append(np.log(self.pi[i]) + (np.log(self.P[i]) *\
              

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第5章-文本聚类.ipynb`（sha `1a7823da3874`）· 第5章-文本聚类

```python
# 根据朴素贝叶斯模型，需要统计出每个数据点包含的词表中每个词的数目
train_C = np.zeros((len(train_X), vocab_size))
for i, data in enumerate(train_X):
    for token_id in data:
        train_C[i, token_id] += 1

unb = UnsupervisedNaiveBayes(K, dim=vocab_size, max_iter=100)
clusters = unb.fit_transform(train_C)
print(clusters)
show_clusters(clusters, K)
```

