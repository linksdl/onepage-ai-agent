+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "激活函数"
skill_id = "activation"
level = "入门"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Sigmoid/Tanh/ReLU 家族、GELU/SiLU 选型、梯度消失视角"
math = false
source = "sources/content/skills/activation.md"
+++

# 激活函数

> **等级**：入门 ｜ **子领域**：深度学习 ｜ **技能 ID**：`activation`

## 技能概述

Sigmoid/Tanh/ReLU 家族、GELU/SiLU 选型、梯度消失视角

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 3-LLMs 激活函数篇.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 激活函数层知识点.md | MD |
| AI Basics/动手学深度学习 | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/DeepLearning-500-questions | 第十八章_后端架构选型、离线及实时计算.md | MD |
| AI Basics/DeepLearning-500-questions | modify_log.txt | TXT |
| Learning/LLMs | 3-LLMs 激活函数篇.pdf | PDF |
| Learning/LLMs-Interview | 06-归一化与激活函数.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「入门」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学机器学习/Hands-on-ML/第8章 神经网络与多层感知机/.ipynb_checkpoints/08 神经网络与多层感知机-checkpoint.ipynb`（sha `4cce6e71a85f`）· 08 神经网络与多层感知机-checkpoint

```python
class Identity(Layer):
    # 单位函数

    def forward(self, x):
        return x

    def backward(self, grad):
        return grad

class Sigmoid(Layer):
    # 逻辑斯谛函数

    def forward(self, x):
        self.x = x
        self.y = 1 / (1 + np.exp(-x))
        return self.y

    def backward(self, grad):
        return grad * self.y * (1 - self.y)

class Tanh(Layer):
    # tanh函数

    def forward(self, x):
        self.x = x
        self.y = np.tanh(x)
        return self.y

    def backward(self, grad):
        return grad * (1 - self.y ** 2)

class ReLU(Layer):
    # ReLU函数

    def forward(self, x):
        self.x = x
        self.y = np.maximum(x, 0)
        return self.y

    def backward(self, grad):
        return grad * (self.x >= 0)

# 存储所有激活函数和对应名称，方便索引
activation_dict = {
    'identity': Identity,
    'sigmoid': Sigmoid,
    'tanh': Tanh,
    'relu': ReLU
}
```

### 来源：`AI Basics/DeepLearning-master/6 深度前馈网络.pdf`（sha `55a083fbe918`）· 第3页

深度学习：深度前馈⽹络 朱明超
class Sigmoid(ActivationBase):
"""
sigmoid 激活函数。更多激活函数见 ../method 文件夹。
"""
def __init__(self):
super().__init__()
def __str__(self):
return "Sigmoid"
def forward(self, z):
return 1 / (1 + np.exp(-z))
def grad(self, x):
return self.forward(x) * (1 - self.forward(x))
class Tanh(ActivationBase):
"""
双曲正切函数。
"""
def __init__(self):
super().__init__()
def __str__(self):
return "Tanh"
def forward(self, z):
return np.tanh(z)
def grad(self, x):
return 1 - np.tanh(x) ** 2
class Affine(ActivationBase):
"""
affine 激活函数， 即仿射变换。 输出 slope*z + intercept。当 slope=1 且 intercept=0 表示不做变换。
"""
def __init__(self, slope=1, intercept=0):
self.slope = slope
self.intercept = intercept
super().__init__()
def __str__(self):
return "Affine(slope={}, intercept={})".format(self.slope, self.intercept)
def forward(self, z):
return self.slope * z + self.intercept
def grad(self, x):
return self.slope * np.ones_like(x)
class ActivationInitializer(object):
def __init__(self, acti_name='sigmoid'):
self.acti_name = acti_name
def __call__(self):
if self.acti_name.lower() == 'sigmoid':
acti_fn = Sigmoid()
elif self.acti_name.lower() == 'relu':
3

### 来源：`AI Basics/DeepLearning-master/6 深度前馈网络.pdf`（sha `55a083fbe918`）· 第2页

深度学习：深度前馈⽹络 朱明超
• 整流线性单元 (ReLU)：g(z) = max{0, z}。优点是易于优化，⼆阶导数⼏乎处处为 0，处于激活状态时一阶导数处处为 1，也就是其相⽐于引
⼊⼆阶效应的激活函数，梯度⽅向对学习更有⽤。如果使⽤ ReLU，第⼀步做线性变换 W ⊤x + b 时的 b ⼀般设置成⼩的正值。缺陷是不能
通过基于梯度的⽅法学习那些使单元激活为 0 的样本。
ReLU 函数的梯度为 g′(z) =



1 z > 0
0 z ≤ 0
• sigmoid 函数 (常写作 σ ) 或双曲正切函数 tanh。两者之间有⼀个联系：tanh(z) = 2σ(2z)−1。两者都⽐较容易饱和，仅当 z 接近 0 时才对输
⼊强烈敏感，因此使得基于梯度的学习变得⾮常困难，不适合做前馈⽹络中的隐藏单元。如果必须要使用这两种中的一个，那么 tanh 通常
表现更好，因为在 0 附近其类似于单位函数。即，如果⽹络的激活能⼀直很⼩，训练 ˆy = w⊤tanh(U⊤tanh(V⊤x)) 类似于训练⼀个线性模型
ˆy = w⊤U⊤V⊤x。RNN 和⼀些⾃编码器有⼀些额外的要求，因此不能使⽤分段激活函数，此时这种类 sigmoid 单元更合适。
sigmoid 函数写作 g(z) = σ(z) = 1 1+e−z ，梯度为 g′(z) = σ(z)(1 − σ(z))
双曲正切函数写作 g(z) = tanh(z) = ez −e−z ez +e−z ，梯度为 g′(z) = 1 − tanh2(z)
[1]: from abc import ABC, abstractmethod
import numpy as np
import time
import re
from collections import OrderedDict
[2]: class ActivationBase(ABC):
def __init__(self, **kwargs):
super().__init__()
def __call__(self, z):
if z.ndim == 1:
z = z.reshape(1, -1)
return self.forward(z)
@abstractmethod
def forward(self, z):
"""
函数作用：前向传播，通过激活函数获得 a
"""
raise NotImplementedError
@abstractmethod
def grad(self, x, **kwargs):
"""
函数作用：反向传播，获得梯度
"""
raise NotImplementedError
class ReLU(ActivationBase):
"""
整流线性单元。
"""
def __init__(self):
super().__init__()
def __str__(self):
return "ReLU"
def forward(self, z):
return np.clip(z, 0, np.inf)
def grad(self, x):
return (x > 0).astype(int)
2

### 来源：`AI Basics/DeepLearning-master/6 深度前馈网络.pdf`（sha `55a083fbe918`）· 第4页

深度学习：深度前馈⽹络 朱明超
acti_fn = ReLU()
elif "affine" in self.acti_name.lower():
r = r"affine\(slope=(.*), intercept=(.*)\)"
slope, intercept = re.match(r, self.acti_name.lower()).groups()
acti_fn = Affine(float(slope), float(intercept))
return acti_fn
2.2 输出单元
假设前⾯已经使⽤若⼲隐藏层提供了⼀组隐藏特征 h，输出层是要对这些特征做⼀些额外变换来完成任务。
常见的有如下⼏种输出单元：
• ⽤于⾼斯输出分布的线性单元，即对隐藏特征不做⾮线性变换，直接产⽣ ˆy = z = W ⊤h + b。其⽤来产⽣条件⾼斯分布的均值：p(y | x) =
N (y; ˆy, I)
• ⽤于伯努利输出分布的 sigmoid 单元，即对隐藏特征先⽤线性层求 z = W ⊤h + b，然后对这个值做⼀个 sigmoid 变换 σ(z) 将其映射到 [0, 1]
区间，转化成⼀个概率值，即 ˆy = σ(z) = σ(W ⊤h + b)
• ⽤于多元伯努利输出分布的 softmax 单元，可以看作是伯努利输出分布的 sigmoid 单元在多分类问题上的推⼴。此时输出标签空间是一个离散
的，多类别的集合。假如⼀共有 K 个类别，则标签空间 Y = {0, 1, 2, . . . , K−1}。对隐藏特征做线性变换 z = W ⊤h+b 后，通过 softmax 函数得到
⼀个向量 softmax(z)，这个向量的每个维度可以看做是输⼊样本属于对应类别标签的概率，因此有 ∀i ∈ {0, 1, . . . , K−1}, zi ∈ [0, 1]∧∑ i zi = 1。
softmax 函数的具体形式为：
softmax(z)i = exp(zi)∑
j exp(zj ) (2)
[3]: def sigmoid(x):
return 1 / (1 + np.exp(-x))
def softmax(x):
e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
return e_x / e_x.sum(axis=-1, keepdims=True)
2.3 代价函数
任何能够衡量模型预测值与真实值之间的差异的函数都可以叫做代价函数。如果有多个样本，则可以将所有代价函数的取值求均值，记作 J(θ)。当
我们确定了模型后，再要做的是训练模型的参数 θ (如 W ，b)。训练参数的过程就是误差反向传递，不断调整 θ，从而得到更小的 J(θ) 的过程。理
想情况下，当我们取到代价函数 J 的最⼩值时，就得到了最优的参数 θ ，记为：min
θ
J(θ) 。常见的代价函数主要有：
• ⼆次代价函数，具体形式为：
J(θ) = 1 2m m∑ i=1 ( ˆy(i) − y(i))2 (3)
梯度的计算：以单个样本为例，假设输出单元 ˆy = g(z)，g 为输出单元的激活函数，z 为 θ 的函数，则此时代价函数为 1 2 (g(z) − y)2 。可
以计算梯度：
∂J(θ)
∂z = (g(z) − y)g′(z) (4)
可以验证，当输出单元激活函数采⽤ sigmoid 或 tanh 的 S 型激活函数，⼆次代价函数在梯度收敛⾄ 0 时 (如果真实值为 0)，存在收敛速
度慢⽽导致的训练速

### 来源：`AI Basics/DeepLearning-master/6 深度前馈网络.pdf`（sha `55a083fbe918`）· 第5页

深度学习：深度前馈⽹络 朱明超
∂J(θ)
∂z = σ(z) − y (10)
σ(z) − y 表⽰真实值与输出值之间的误差。当误差越⼤时，梯度就越⼤，θ 的调整就越快，训练速度就越快。当输出神经元的激活函
数是线性时 (如 ReLU 函数)，二次代价函数是一种合适的选择；当输出神经元的激活函数是 S 型函数时 (如 sigmoid 、tanh 函数)，
选择交叉熵代价函数则比较合理。
– 如果输出单元是⽤于多元伯努利输出分布的 softmax 单元，可以得到对应的代价函数：
J(θ) = argmin
θ
− L(θ | y, ˆy) = − 1 m m∑ i=1 (y(i) log ˆy(i)) (11)
其中对每⼀个 ˆy 有 ˆyk = exp(zk )∑ j exp(zj ) 。因此可以进⼀步展开为：
J(θ) = − 1 m m∑ i=1 K−1∑ k=0 (y(i) k log ˆy(i) k ) (12)
梯度的计算：以单个样本为例，假设输出单元 ˆy = g(z) ，g 为输出单元的激活函数，则此时代价函数为 J(θ) = − ∑K−1 k=0 (yk log ˆyk)。
⾸先，对 softmax 函数求导：
1. 当 j = i 时：
∂ ˆyj
∂zi
= ∂ ∂zi
( ezj
∑
k ezk
)
= (ezj )′ · ∑ k ezk − ezj · ezj
(∑ k ezk )2
= ezj ∑
k ezk − ezj ∑ k ezk · ezj ∑ k ezk
= ˆyj (1 − ˆyj )
= ˆyj − ˆyj ˆyj
(13)
2. 当 j ̸= i 时：
∂ ˆyj
∂zi
= ∂ ∂zi
( ezj
∑
k ezk
)
= 0 · ∑ k ezk − ezj · ezi
(∑ k ezk )2
= − ezj ∑
k ezk · ezi ∑ k ezk
= −ˆyj ˆyi
= 0 − ˆyj ˆyi
(14)
然后，进⼀步计算：
∂J(θ)
∂zj
= −
∑
k
yk
∂
∂zj
(log ˆyk)
= −
∑
k
yk
1
ˆyk
∂ ˆyk
∂zj
(拆分求导)
= −yj
1
ˆyj
· ˆyj (1 − ˆyj ) −
∑
k̸=j
yk
1
ˆyk
· (−ˆyj ˆyk)
= −yj (1 − ˆyj ) + ˆyj
∑
k̸=j
yk(合并)
= ˆyj − yj
(15)
2.4 架构设计
架构 (Architecture) ⼀词指⽹络的整体结构：它应该具有多少单元，以及这些单元应该如何连接。
在实践中，神经⽹络具有多样性。
⽤于计算机视觉的卷积神经⽹络的特殊架构在第九章中介绍。前馈⽹络也可以推⼴到序列处理的循环神经⽹络，但也有它们⾃⼰的架构考虑，
将在第⼗章中介绍。
3 反向传播算法
3.1 单个神经元的训练
单个神经元的结构如图 3 所⽰，假设训练样本 (x, y)，在图 3 左，x 是输⼊向量，通过⼀个激励函数 hw,b(x) 得到⼀个输出 a，a 再通过代价
函数得到 J。激励函数以使⽤ sigmoid 为例:
f (W , b, x) = a = sigmoid(
∑
i
xiwi + b)
J(W , b, x, y) = 1 2 ∥y − a∥2
(16)
5

