+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "句法分析"
skill_id = "syn-parse"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:10"
version = 4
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

<!-- course-full-migration:hnlp:lesson10:start -->

## 动手学自然语言处理 · 第10章 成分句法分析

以下是双仿射函数的代码实现。

```python
# 代码来源于GitHub项目Alibaba-NLP/ACE
# （Copyright (c) 2020, Xinyu Wang, MIT License（见附录））
import torch
import torch.nn as nn

class Biaffine(nn.Module):
    def __init__(self, n_in, n_out=1, bias_x=True, bias_y=True,\
                diagonal=False):
        super(Biaffine, self).__init__()
        # n_in：输入特征大小
        # n_out：输出的打分数量（边预测为1，标签预测即为标签数量）
        # bias_x：为输入x加入线性层
        # bias_y：为输入y加入线性层
        self.n_in = n_in
        self.n_out = n_out
        self.bias_x = bias_x
        self.bias_y = bias_y
        self.diagonal = diagonal
        # 对角线化参数，让原本的参数矩阵变成了对角线矩阵，
        # 从而大幅度减少运算复杂度，一般在计算标签的得分时会使用
        if self.diagonal:
            self.weight = nn.Parameter(torch.Tensor(n_out,
                                                    n_in + bias_x))
        else:
            self.weight = nn.Parameter(torch.Tensor(n_out,
                                                    n_in + bias_x,
                                                    n_in + bias_y))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.weight)

    def forward(self, x, y):
        # 当bias_x或bias_y为True时，为输入x或y的向量拼接额外的1
        if self.bias_x:
            x = torch.cat((x, torch.ones_like(x[..., :1])), -1)
        if self.bias_y:
            y = torch.cat((y, torch.ones_like(y[..., :1])), -1)

        # PyTorch中的einsum可以很简单地实现矩阵运算
        # 思路是为输入的张量的每个维度分别定义一个符号
        # （例如输入x、y的第一维是批大小，定义为b）
        # 并且定义输出的张量大小，这个函数会自动地根据
        # 前后的变化计算张量乘法、求和的过程
        # 例如下面的einsum函数中的bxi,byi,oi->boxy，
        # 表示的是输入的3个张量大小分别为b * x * i、b * y * i和o * i
        # 输出则是b * o * x * y
        # 根据这个式子，可以看出3个张量都有i这个维度，
        # 在输出时被消除了
        # 因此3个张量的i维通过张量乘法（三者按位相乘然后求和）
        # 进行消除
        # 这个算法的好处是相比于手动实现，
        # einsum可以更容易地避免运算过程中出现很大的张量大幅占用显存
        # 同时也避免了手动实现的流程
        # 具体使用方法请参考PyTorch文档
        if self.diagonal:
            s = torch.einsum('bxi,byi,oi->boxy', x, y, self.weight)
        else:
            s = torch.einsum('bxi,oij,byj->boxy', x, self.weight, y)
        # 当n_out=1时，将第一维移除
        s = s.squeeze(1)

        return s
```

现在我们举一个简单的例子来看双仿射函数是如何进行打分的：

```python
biaffine = Biaffine(4)
# 假设批大小为1，句子长度为2，词数量为4
x=torch.randn(1,2,4)
y=torch.randn(1,2,4)
scores = biaffine(x,y)
print(scores)
```

下面给出具体的CKY算法实现。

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
        # n * w-1 * batch_size -> batch_size * n * w-1
        s_span = s_span.permute(2, 0, 1)
        # 计算max(s_best(i,k)+s_best(k,j))，以及对应的k值
        s_span, p_span = s_span.max(-1)
        # 更新s_best(i,j) = s(i,j)+max(s_best(i,k)+s_best(k,j))
        s.diagonal(w).copy_(s_span + scores.diagonal(w))
        # 保留最大的k值，由于p_span并不对应在原来的矩阵中的位置，
        # 因此需要加上starts+1来还原
        p.diagonal(w).copy_(p_span + starts + 1)

    def backtrack(p, i, j):
        # 通过分治法找到之前所有得分最大的span
        if j == i + 1:
            return [(i, j)]
        split = p[i][j]
        ltree = backtrack(p, i, split)
        rtree = backtrack(p, split, j)
        return [(i, j)] + ltree + rtree
    
    p = p.permute(2, 0, 1).tolist()
    # 从最大的跨度(0,length)开始，逐渐找到中间最大的k值，还原整个成分
    trees = [backtrack(p[i], 0, length)
             for i, length in enumerate(lens.tolist())]

    return trees

def stripe(x, n, w, offset=(0, 0), dim=1):
    r'''Returns a diagonal stripe of the tensor.
    Parameters:
        x：输入的超过2维的张量
        n：输出的斜对角矩阵的长度
        w：输出的斜对角矩阵的宽度
        offset：前两个维度的偏置
        dim：当其为0则抽取纵向斜对角矩阵；1则是横向斜对角矩阵
    例子：
    >>> x = torch.arange(25).view(5, 5)
    >>> x
    tensor([[ 0,  1,  2,  3,  4],
            [ 5,  6,  7,  8,  9],
            [10, 11, 12, 13, 14],
            [15, 16, 17, 18, 19],
            [20, 21, 22, 23, 24]])
    >>> n = 2
    >>> w = 3
    >>> stripe(x, n, w-1, (0, 1))
    tensor([[ 1,  2],
            [ 7,  8]])
    >>> stripe(x, n, w-1, (1, w) dim=0)
    tensor([[  8,  13],
            [ 14,  19]])
    可以看出，当跨度长度为3时，
    两个矩阵的第一行分别表示跨度为：
    [(0,1),(0,2)]和[(1,3),(2,3)]，
    可以看出枚举了对于跨度为(0,3)有两种跨度组合：
    s(0,1)+s(1,3)
    s(0,2)+s(2,3)
    '''
    x, seq_len = x.contiguous(), x.size(1)
    # 根据x的形状创建步长列表，numel为批大小
    stride, numel = list(x.stride()), x[0, 0].numel()
    # 设置行和列的步长，假设当前位置为(i,j)，
    # stride[0]会取出(i+1,j+1)的值，作为输出矩阵的下一行值
    stride[0] = (seq_len + 1) * numel
    # 假设当前位置为(i,j)，stride[1]会取出(i+1,j)的值，作为下一列的值
    stride[1] = (1 if dim == 1 else seq_len) * numel
    return x.as_strided(size=(n, w, *x.shape[2:]), stride=stride,
        storage_offset=(offset[0]*seq_len+offset[1])*numel)
```

给定一个句子“learning probalistic grammar is difficult”，为每个跨度打分（简单起见，这里没有考虑标签），并调用CKY算法得到句法树：

```python
# 句子“learning probalistic grammar is difficult”一共有5个词，
# 额外加上根节点后，score的张量大小为1 * 6 * 6
# score是一个上三角矩阵，其余部分用-999代替

score = torch.Tensor([
        [ -999,  1,  -1,  1,  -1, 1],
        [ -999,  -999,  1,  1,  -1, -1],
        [ -999, -999, -999, 1, -1, -1],
        [ -999, -999, -999, -999, 1, 1],
        [ -999, -999, -999, -999, -999, 1],
        [ -999, -999, -999, -999, -999, -999]]
    ).unsqueeze(0)

# mask应该是一个上三角矩阵
mask = torch.ones_like(score)
mask = torch.triu(mask,diagonal=1)

print(mask)

trees=cky(score,mask)
print(trees)
```

现在画出这个成分句法树。这里使用supar代码包来画成分句法树。supar是一个开源且好用的句法、成分、语义分析工具包。我们没有为标签进行打分，因此这里使用空标签。

```python
from supar.models.const.crf.transform import Tree
draw_tree=[(i,j,'|') for i,j in trees[0]]
Tree.build(['learning', 'probalistic', 'grammar', 'is',\
    'difficult'],draw_tree,root='TOP').pretty_print()
```

内向算法的实现也和CKY算法类似。下面是具体的实现代码。

```python
# 代码来源于GitHub项目yzhangcs/crfpar
# （Copyright (c) 2020 Yu Zhang, MIT License（见附录））
def inside(scores, mask):
    # 大部分内容与cky()函数相同，相同部分不再复述
    batch_size, seq_len, _ = scores.shape
    scores, mask = scores.permute(1, 2, 0), mask.permute(1, 2, 0)
    # 我们会对score求exponential，因此
    s = torch.full_like(scores, float('-inf'))

    for w in range(1, seq_len):
        n = seq_len - w
        if w == 1:
            s.diagonal(w).copy_(scores.diagonal(w))
            continue
        s_span = stripe(s, n, w-1, (0, 1)) + stripe(s, n, w-1, (1, w), 0)
        s_span = s_span.permute(2, 0, 1)
        # 防止数据出现nan
        if s_span.requires_grad:
            s_span.register_hook(lambda x: \
                x.masked_fill_(torch.isnan(x), 0))
        # 这里使用PyTorch中的logsumexp()函数实现指数求和的过程，
        # logsumexp()可以有效防止exp后数据溢出的情况
        s_span = s_span.logsumexp(-1)
        s.diagonal(w).copy_(s_span + scores.diagonal(w))

    return s
```

下面是计算损失函数的过程。首先计算人工标注句法树的得分，也就是将该树的所有跨度得分求和，然后用内向算法得出的所有可能的树的得分取幂之和，最终计算损失函数值。

```python
# 代码来源于GitHub项目yzhangcs/crfpar
# （Copyright (c) 2020 Yu Zhang, MIT License（见附录））
@torch.enable_grad()
def crf(scores, mask, target=None):
    lens = mask[:, 0].sum(-1).long()
    total = lens.sum()
    batch_size, seq_len, _ = scores.shape
    # 训练过程中需要保证scores能够返回梯度
    training = scores.requires_grad
    # 计算内向算法，求得可能的树的得分和
    s = inside(scores.requires_grad_(), mask)
    logZ = s[0].gather(0, lens.unsqueeze(0)).sum()
    # (scores * target * mask).sum()可以求出目标树的得分和，
    # 与logZ相减后求平均损失
    loss = (logZ - (scores * target * mask).sum()) / total
    return loss,
```

接下来计算以下实际的损失函数：

```python
# score是一个上三角矩阵，其余部分用-999代替

score = torch.Tensor([
    [ -999,  1,  -1,  1,  -1, 1],
    [ -999,  -999,  1,  1,  -1, -1],
    [ -999, -999, -999, 1, -1, -1],
    [ -999, -999, -999, -999, 1, 1],
    [ -999, -999, -999, -999, -999, 1],
    [ -999, -999, -999, -999, -999, -999]]).unsqueeze(0)

# mask应该是一个上三角矩阵
mask = torch.ones_like(score)
mask = torch.triu(mask,diagonal=1).long()

# 在本例子中，假设score预测树与训练的目标target一样
target = torch.Tensor([
    [ 0,  1,  0,  1,  0, 1],
    [ 0,  0,  1,  1,  0, 0],
    [ 0, 0, 0, 1, 0, 0],
    [ 0, 0, 0, 0, 1, 1],
    [ 0, 0, 0, 0, 0, 1],
    [ 0, 0, 0, 0, 0, 0]]).unsqueeze(0)

print('目标矩阵：',target)

s=inside(score,mask)
logZ = s[0].gather(0, lens.unsqueeze(0)).sum()

print('内部函数计算结果(即所有可能的成分树分数和)：',logZ)

loss = crf(score,mask,target)
print('loss：',loss)
```

<!--#### 推理代码实现-->

下面我们提供一套代码来展示在基于转移的句法分析过程中，如何根据转移动作的打分去对栈和缓存进行操作。如果读者想要运行该代码，需自行定义model。

```python
# 部分代码参考了GitHub项目kmkurn/pytorch-rnng 
# (Copyright 2017 Kemal Kurniawan, MIT License（见附录）)
# 假设当模型预测的SHIFT 操作id为0，REDUCE操作id为1，
# 非终极符的标签为其他大于1的值
SHIFT_ID=0
REDUCE_ID=1

# 这里假设只有3个标签
label_set = {2: 'S', 3: 'NP', 4: 'VP'}

class element:
    # word_id：一个存储成分结构的列表，例如(S (NP 1 2) 3)
    # 这棵树表示为[S [NP 1 2] 3]
    def __init__(self,word_id,is_open_nt):
        self.is_open_nt=is_open_nt
        if self.is_open_nt:
            self.word_id=[word_id]
        else:
            self.word_id=word_id

def decode(words,model):
    # words：每个元素为(word_idx, word_id)的元组，
    # word_idx为句子中的位置，word_id则为词表中的id
    # model：这里不具体构建模型，仅作为一个示例
    # 缓存buffer初始化，将words翻转，能够保证pop()操作能够从前往后进行
    buffer = words[::-1]
    # 栈stack初始化
    stack = []
    # 保存操作历史
    history = []
    # 统计当前栈中开放的非终极符数量
    num_open_nt = 0
    # 循环转移迭代
    while 1:
        # 模型通过buffer，stack和history计算下一步操作的打分
        log_probs = model(buffer,stack,history)
        # 得到得分最高的操作id
        action_id = torch.max(log_probs)[1]
        # 当action_id分别为0,1和大于1时，
        # 分别为其做SHIFT，REDUCE和push_nt操作
        if action_id == SHIFT_ID:
            buffer,stack = shift(buffer,stack)
        elif action_id == REDUCE_ID:
            stack = reduce(buffer,stack)
            num_open_nt -= 1
        else:
            stack = push_nt(stack,action_id)
            num_open_nt += 1
        # 将当前操作记录到历史中
        history.append(action_id)
        # 当缓存为空，栈只有一个元素且它不是开放的非终极符时，则退出
        if num_open_nt == 0 and len(buffer) == 0 and\
                len(stack) == 1 and stack[0].is_open_nt == False:
            break
    # 返回操作历史和整棵树
    return history, stack[0]

def shift(buffer,stack):
    # 将buffer中的词移动到栈顶
    word_id=buffer.pop()
    stack.append(element(word_id,False))
    return buffer, stack 

def reduce(stack):
    children = []
    # 重复地从栈中弹出完整的子树或终极符，直到遇到一个开放的非终极符
    while len(stack) > 0 and stack[-1].is_open_nt == False:
        children.append(stack.pop())
    # 循环pop()过程会将顺序颠倒，这里将其变回原来的顺序
    children = children[::-1]
    # 这些节点的word_id将成为当前开放的非终极符的子节点，
    # 我们将这些节点取出，成为一个新的列表
    children_ids = [child.word_id for child in children]
    # 将子节点放入非终极符的word_id中
    stack[-1].word_id+=children_ids
    # 将非终极符关闭
    stack[-1].is_open_nt = False
    
    return stack

def push_nt(stack,action_id):
    # 将action_id转换为具体的标签，放入栈顶
    stack.append(element(label_set[action_id],False))
    return stack
```

<!-- course-full-migration:hnlp:lesson10:end -->

<!-- course-full-migration:hnlp:lesson11:start -->

## 动手学自然语言处理 · 第11章 依存句法分析

下面的代码展示了Eisner算法：

```python
# 代码来源于GitHub项目yzhangcs/crfpar 
# (Copyright (c) 2020 Yu Zhang, MIT License（见附录）)
import torch
import sys
sys.path.append('../code')
from utils import stripe, pad
def eisner(scores, mask):
    '''
    scores：大小为批大小 * 序列长度 * 序列长度，
    每个位置表示依存关系的打分，
    例如scores[0,1,2]就表示第0个输入样例上，
    边2->1的打分，2为中心词，1为依存词。
    
    mask：批大小 * 序列长度，掩码长度与句子长度相同。
    '''
    # 获取输入的基本信息
    lens = mask.sum(1)-1
    batch_size, seq_len, _ = scores.shape
    # 将scores矩阵从(batch,dep,head)形式转成(head,dep,batch)形式，
    # 方便并行计算
    scores = scores.permute(2, 1, 0)
    # 初始化不完整跨度情况下的打分
    s_i = torch.full_like(scores, float('-inf'))
    # 初始化完整跨度情况下的打分
    s_c = torch.full_like(scores, float('-inf'))
    # 保存两种情况下的max j的位置
    p_i = scores.new_zeros(seq_len, seq_len, batch_size).long()
    p_c = scores.new_zeros(seq_len, seq_len, batch_size).long()
    # 初始化完整跨度下长度为0的打分
    s_c.diagonal().fill_(0)

    for w in range(1, seq_len):
        # 通过seq_len - w可以计算出当前长度有多少长度为w的跨度
        n = seq_len - w
        # 根据n生成0到n的列表
        starts = p_i.new_tensor(range(n)).unsqueeze(0)
        
        # ---计算不完整跨度s(i,k,R,I)和s(i,k,L,I)的得分与最大值---
        
        # 计算s(i,j,R,C)+s(j+1,k,L,C)的值，
        # 对于s(i,k,R,I)和s(i,k,L,I)的计算过程中，这部分相同
        ilr = stripe(s_c, n, w) + stripe(s_c, n, w, (w, 1))
        # n * w * batch_size -> batch_size * n * w
        il = ir = ilr.permute(2, 0, 1)
        # 在s(i,k,L,I)中，计算max(s(i,j,R,C)+s(j+1,k,L,C))的值
        # 以及相应的位置
        il_span, il_path = il.max(-1)
        # 在求s_{ki}的过程时，我们的计算过程与第10章成分句法分析
        # 中的基于跨度的方法类似。
        # 不同的是由于k>i，因此在diagonal命令时需要用-w，让对角线下移
        # 具体细节请查看PyTorch文档
        s_i.diagonal(-w).copy_(il_span + scores.diagonal(-w))
        # 保留最大的j值
        p_i.diagonal(-w).copy_(il_path + starts)
        
        # 在s(i,k,R,I)中，计算max(s(i,j,R,C)+s(j+1,k,L,C))的值
        # 以及相应的位置
        ir_span, ir_path = ir.max(-1)
        # 求s_{ik}，此时对角线上移
        # 与此同时，这种方式可以保证s_i保存的方向为L的值与
        # 方向为R的值互相不冲突，下同
        s_i.diagonal(w).copy_(ir_span + scores.diagonal(w))
        # 保留最大的j值
        p_i.diagonal(w).copy_(ir_path + starts)
        
        
        # ---计算不完整跨度s(i,k,R,C)和s(i,k,L,I)的得分与最大值---
        
        # 计算 s(i,j,L,C)+s(j,k,L,I) 
        cl = stripe(s_c, n, w, (0, 0), 0) + stripe(s_i, n, w, (w, 0))
        cl_span, cl_path = cl.permute(2, 0, 1).max(-1)
        # 将最大的得分进行保存
        s_c.diagonal(-w).copy_(cl_span)
        # 将最大的得分的位置进行保存
        p_c.diagonal(-w).copy_(cl_path + starts)
        
        # 计算 s(i,j,R,I)+s(j,k,R,C)
        cr = stripe(s_i, n, w, (0, 1)) + stripe(s_c, n, w, (1, w), 0)
        cr_span, cr_path = cr.permute(2, 0, 1).max(-1)
        # 将最大的得分进行保存
        s_c.diagonal(w).copy_(cr_span)
        # 将句子长度不等于w的(0,w)得分置为负无穷，
        # 因为其在结构上不可能存在
        s_c[0, w][lens.ne(w)] = float('-inf')
        # 将最大的得分的位置进行保存
        p_c.diagonal(w).copy_(cr_path + starts + 1)

    def backtrack(p_i, p_c, heads, i, k, complete):
        # 通过分治法找到当前跨度的最优分割
        if i == k:
            return
        if complete:
            # 如果当前跨度是完整跨度，取出得分最大的位置
            j = p_c[i, k]
            # 分别追溯s(i,j,I)和s(j,k,C)的最大值
            backtrack(p_i, p_c, heads, i, j, False)
            backtrack(p_i, p_c, heads, j, k, True)
        else:
            # 由于当前跨度是不完整跨度，因此根据定义，k的父节点一定是i
            j, heads[k] = p_i[i, k], i
            i, k = sorted((i, k))
            # 追溯s(i,j,C)和s(j+1,k,C)的最大值
            backtrack(p_i, p_c, heads, i, j, True)
            backtrack(p_i, p_c, heads, k, j + 1, True)

    preds = []
    p_c = p_c.permute(2, 0, 1).cpu()
    p_i = p_i.permute(2, 0, 1).cpu()
    # 追溯最终生成的每个词的父节点
    for i, length in enumerate(lens.tolist()):
        heads = p_c.new_zeros(length + 1, dtype=torch.long)
        backtrack(p_i[i], p_c[i], heads, 0, length, True)
        preds.append(heads.to(mask.device))

    return pad(preds, total_length=seq_len).to(mask.device)
```

给定输入句子“she learns the book hands-on-NLP”，<!--我们的依存分析模型为它的每个部分的打分，-->让我们来看最终输出结果：

```python
score = torch.Tensor([
    [ -1,  -1,  -1,  -1,  -1, -1],
    [ -1,  -1,  1,  -1,  -1, -1],
    [ 1, -1, -1, -1, -1, -1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, 1, -1, -1, -1]]).unsqueeze(0)

mask = torch.ones_like(score[:,:,0]).long()

deps=eisner(score,mask)
# deps 中第0位为根节点
print(deps)
```

现在，我们来画一下这个依存句法树。这里使用HanLP代码包来画这个依存句法树。<!--hanlp是一个优秀的面向中文以及其他多语言的自然语言处理工具包。-->由于没有为标签进行打分，因此这里只给根节点打上ROOT标签，其余依存边无标签。

```python
# !pip install -e hanlp_common
from hanlp_common.document import Document
# from document import Document

tokens = ["she","learns","the","book","hands-on-NLP"]
dependencies = [[x.item(), '' if x.item()!=0 else "ROOT"]\
    for x in deps[0,1:]]
doc = Document(tok=tokens,dep=dependencies)
doc.pretty_print()
```

以下是MST的代码实现。

```python
# 代码来源于GitHub项目tdozat/Parser-v1 
# (Copyright (c) 2016 Timothy Dozat, Apache-2.0 License（见附录）)
import numpy as np
from tarjan import Tarjan

def MST_inference(parse_probs, length, mask, ensure_tree = True):
    # parse_probs：模型预测的每个词的父节点的概率分布，
    # 大小为 length * length，顺序为(孩子节点,父节点)
    # length：当前句子长度
    # mask：与parse_probs大小一致，表示这句话的掩码
    if ensure_tree:
        # 根据mask大小，生成单位矩阵
        I = np.eye(len(mask))
        # 去除不合理元素，其中，通过(1-I)将对角线上的元素去除，
        # 因为句法树不可能存在自环
        parse_probs = parse_probs * mask * (1-I)
        # 求出每个位置上概率最高的父节点
        parse_preds = np.argmax(parse_probs, axis=1)
        tokens = np.arange(1, length)
        # 确认目前的根节点
        roots = np.where(parse_preds[tokens] == 0)[0]+1
        # 当没有根节点时，保证至少有一个根节点
        if len(roots) < 1:
            # 当前每个位置对根节点的概率
            root_probs = parse_probs[tokens,0]
            # 当前每个位置对概率最高的节点的概率
            old_head_probs = parse_probs[tokens, parse_preds[tokens]]
            # 计算根节点与概率最高节点的比值，作为选取根节点的相对概率
            new_root_probs = root_probs / old_head_probs
            # 选择最可能的根节点
            new_root = tokens[np.argmax(new_root_probs)]
            # 更新预测结果
            parse_preds[new_root] = 0
        # 当根节点数量超过1时，让根节点数量变为1
        elif len(roots) > 1:
            # 当前父节点的概率
            root_probs = parse_probs[roots,0]
            # 让当前所有的依存于根节点的位置（roots）归零
            parse_probs[roots,0] = 0
            # 获得新的潜在的父节点及其概率
            new_heads = np.argmax(parse_probs[roots][:,\
                tokens], axis=1)+1
            new_head_probs = parse_probs[roots,\
                new_heads] / root_probs
            # 选择roots的潜在的新的父节点中，概率最小的位置，
            # 将其父节点作为根节点
            new_root = roots[np.argmin(new_head_probs)]
            # 更新预测结果
            parse_preds[roots] = new_heads
            parse_preds[new_root] = 0
        # 在通过贪心的方式获得所有位置的父节点后，
        # 使用Tarjan算法找到当前图中的强联通分量，
        # 使用MST算法将其中的环接触并且重新进行链接
        tarjan = Tarjan(parse_preds, tokens)
        # 当前的强联通分量（环）
        cycles = tarjan.SCCs
        for SCC in tarjan.SCCs:
            # 当强联通分量里的节点数量超过1个，那么说明其有环
            if len(SCC) > 1:
                dependents = set()
                to_visit = set(SCC)
                # 将环内所有的节点以及它们所连接的外部节点
                # 都加入孩子节点中
                while len(to_visit) > 0:
                    node = to_visit.pop()
                    if not node in dependents:
                        dependents.add(node)
                        # 将当前节点指向的节点（孩子节点）
                        # 加入要访问的队列中
                        to_visit.update(tarjan.edges[node])
                # 参与循环的节点的位置
                cycle = np.array(list(SCC))
                # 当前父节点的概率
                old_heads = parse_preds[cycle]
                old_head_probs = parse_probs[cycle, old_heads]
                # 为了计算环里每个节点的新的父节点，
                # 这些节点的孩子节点是这些节点的父节点显然是不可能的，
                # 因此需要将它们的概率置为0
                non_heads = np.array(list(dependents))
                parse_probs[np.repeat(cycle, len(non_heads)),\
                    np.repeat([non_heads], len(cycle),\
                    axis=0).flatten()] = 0
                # 新的概率分布下，求得环内所有节点新的
                # 潜在父节点及其概率
                new_heads = np.argmax(parse_probs[cycle][:,\
                    tokens], axis=1)+1
                # 与旧的父节点计算比例
                new_head_probs = parse_probs[cycle,\
                    new_heads] / old_head_probs
                # 选择最有可能的变化，这样对于树的整体概率
                # 影响最小，同时能将当前的环解除
                change = np.argmax(new_head_probs)
                changed_cycle = cycle[change]
                old_head = old_heads[change]
                new_head = new_heads[change]
                # 更新预测结果
                parse_preds[changed_cycle] = new_head
                tarjan.edges[new_head].add(changed_cycle)
                tarjan.edges[old_head].remove(changed_cycle)
        return parse_preds
    else:
        # 当不强制要求树结构时，直接将预测结果返回
        parse_probs = parse_probs * mask
        parse_preds = np.argmax(parse_probs, axis=1)
        return parse_preds
```

下面，我们设计一个使用11.2.2节所介绍的中心词选择解码会导致有环的情况，来看看MST算法的运行结果：

```python

# 第5个词的分数最高的中心词为第4个词，形成4->5 5->4的环
score = np.array([
    [ -1,  -1,  -1,  -1,  -1, -1],
    [ -1,  -1,  1,  -1,  -1, -1],
    [ 1, -1, -1, -1, -1, -1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, 1, -1, 1.1, -1]]) 

mask = np.ones_like(score)
# 可以看出直接预测最大值会有环形成
print('不使用MST算法得到的依存关系为：',np.argmax(score,1))
deps=MST_inference(score,len(mask),mask)
print('使用MST算法得到的依存关系为：',deps)
```

这里我们来简单求一下边的交叉熵损失：

```python
score = torch.Tensor([
    [ -1,  -1,  -1,  -1,  -1, -1],
    [ -1,  -1,  1,  -1,  -1, -1],
    [ 1, -1, -1, -1, -1, -1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, -1, -1, -1, 1],
    [ -1, -1, 1, -1, 1.1, -1]])
# 假设我们的目标
target = torch.Tensor([2,0,5,5,2]).long()
# 计算交叉熵损失
loss_func = torch.nn.NLLLoss()
loss = loss_func(torch.nn.functional.log_softmax(score[1:],-1),target)
print(loss)
```

<!--#### 推理代码实现-->

下面提供一套代码来展示在解码过程中如何根据转移动作的打分去对栈和缓存进行操作。如果读者想要运行该代码，需自行定义model。

```python
SHIFT_ID=0
# 假设left_arc有两个label，nsubj和dobj
LEFT_ARC_ID = {1: 'nsubj',2: 'dobj'}
# 假设right_arc有3个label，nsubj、dobj和root
RIGHT_ARC_ID = {3:'nsubj',4:'dobj',5:'root'}

def decode(words,model):
    # words：每个元素为(word_idx, word_text)的元组，
    # word_idx为句子中的位置，word_text则为文本
    # model：这里不具体构建模型，仅作为一个示例
    # 缓存buffer初始化，将words翻转，能够保证pop()操作
    # 能够从前往后进行
    buffer = words[::-1]
    # 栈stack初始化，0表示root节点
    stack = [(0,'ROOT')]
    # 保存生成的边
    deps = []
    # 循环转移迭代
    while 1:
        # 模型通过buffer、stack和history计算下一步操作的打分
        log_probs = model(buffer,stack,history)
        # 得到得分最高的操作id，范围为[0,5]
        action_id = torch.max(log_probs)[1]
        # 当action_id分别为0、1和大于1时，分别为其做SHIFT、
        # REDUCE和push_nt操作
        if action_id == SHIFT_ID:
            buffer,stack = shift(buffer,stack)
        elif action_id in LEFT_ARC_ID:
            stack,deps = left_arc(stack,deps,action_id)
        else:
            stack,deps = right_arc(stack,deps,action_id)
        
        # 当缓存为空，栈只有一个子树时则退出
        if len(buffer) == 0 and len(stack) == 1:
            break
    # 返回生成的树
    return deps

def shift(buffer,stack):
    # 将buffer中的词移动到栈顶
    word=buffer.pop()
    # 这里只需要保留word_idx
    stack.append(word)
    return buffer, stack 

def left_arc(stack,deps,action_id):
    # 因为是向左的弧，所以取出stack最后的两个词，倒数第一个词为中心词
    head_word = stack.pop()
    dep_word = stack.pop()
    # 保存head，dep位置以及它们所对应的边，只需要保存word_idx
    deps.append((head_word[0],dep_word[0],LEFT_ARC_ID[action_id]))
    # 将中心词放回stack中
    stack.append(head_word)
    return stack, deps

def right_arc(stack,deps,action_id):
    # 因为是向右的弧，所以取出stack最后的两个词，倒数第二个词为中心词
    dep_word = stack.pop()
    head_word = stack.pop()
    # 保存head，dep位置以及它们所对应的边
    deps.append((head_word[0],dep_word[0],LEFT_ARC_ID[action_id]))
    # 将中心词放回stack中
    stack.append(head_word)
    return stack, deps
```

<!-- course-full-migration:hnlp:lesson11:end -->

## 推荐学习资源

- [SuPar：句子级结构化预测工具包](https://github.com/yzhangcs/parser)
- [STANZA 依存句法分析](https://stanfordnlp.github.io/stanza/)
- [Neural Dependency Parsing (Chen & Manning, 2014)](https://aclanthology.org/P14-1062/)

## 关联技能点

→ `hmm`、`transformer`、`tf-attention`、`ner`、`tokenization`
