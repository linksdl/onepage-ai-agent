+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "参数初始化"
skill_id = "init"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Xavier/Kaiming/正交初始化、预训练即初始化"
math = false
source = "sources/content/skills/init.md"
+++

# 参数初始化

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`init`

## 技能概述

Xavier/Kaiming/正交初始化、预训练即初始化

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | numerical-stability-and-init_origin.md | MD |
| AI Basics/动手学深度学习 | numerical-stability-and-init.md | MD |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | translate_Initialization_answer.ipynb | IPYNB |
| PhyAI-shenlan/17-吴恩达机器人学习课件 | 1.Initialization.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Indeed, this problem used to plague deep network training.
- This is more than just a theoretical nuisance.
- Thus, after gradient-based iteration (e.
- In the previous sections, e.
- Now consider backpropagation.
- Note that the uniform distribution $U(-a, a)$ has variance $\frac{a^2}{3}$.
- Great care in parameter initialization is required to ensure that gradients and parameters remain well controlled.
- This can accelerate convergence.
- Can you design other cases where a neural network might exhibit symmetry requiring breaking besides the permutation symmetry in an MLP's layers?
- Can we initialize all weight parameters in linear regression or in softmax regression to the same value?
- Look up analytic bounds on the eigenvalues of the product of two matrices.
- What does this tell you about ensuring that gradients are well conditioned?
- If we know that some terms diverge, can we fix this after the fact?
- Look at the paper on layer-wise adaptive rate scaling for inspiration :cite:`You.
- 到目前为止，我们实现的每个模型都是根据某个预先指定的分布来初始化模型的参数。
- 有人会认为初始化方案是理所当然的，忽略了如何做出这些选择的细节。

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学机器学习/Hands-on-ML/第17章 EM算法/.ipynb_checkpoints/17 EM算法-checkpoint.ipynb`（sha `1eed11212171`）· 17 EM算法-checkpoint

```python
from sklearn.cluster import KMeans
from scipy.special import logsumexp

class GMM:

    def __init__(self, n_components=2, eps=1e-4, max_iter=100, init='random'):
        # n_components：GMM中高斯分布的数目
        # eps：迭代精度，当对数似然的变化小于eps时迭代终止
        # max_iter：最大迭代次数
        # init：初始化方法，random或kmeans
        self.k = n_components
        self.eps = eps
        self.max_iter = max_iter
        self.init = init
        self.phi = None # 隐变量的先验分布，即每个高斯分布的占比
        self.means = None # 每个高斯分布的均值
        self.covs = None # 每个高斯分布的协方差

    def EM_fit(self, X):
        # 用EM算法求解GMM的参数
        # 参数初始化
        if self.init == 'random':
            self._random_init_params(X)
        elif self.init == 'kmeans':
            self._kmeans_init_params(X)
        else:
            raise NotImplementedError
        ll = self._calc_log_likelihood(X) # 当前的对数似然
        n, d = X.shape
        # 开始迭代
        qz = np.zeros((n, self.k)) # z的后验分布
        for t in range(self.max_iter):
            # E步骤，更新后验分布
            for i in range(self.k):
                # 计算样本属于第i类的概率
                log_prob = log_gaussian_prob(X, self.means[i], self.covs[i])
                qz[:, i] = self.phi[i] * np.exp(log_prob)
            # 归一化
            qz = qz / np.sum(qz, axis=1).reshape(-1, 1)

            # M步骤，统计更新参数，最大化对数似然
            self.phi = np.sum(qz, axis=0) / n # 更新隐变量分布
            for i in range(self.k):
                # 更新均值
                self.means[i] = np.sum(qz[:, i, None] * X, axis=0) \


### 来源：`AI Basics/DeepLearning-master/8 深度模型中的优化.pdf`（sha `c4d0e89c881d`）· 第13页

深度学习：深度模型中的优化 朱明超
更⼀般地，我们得到迭代公式：
Dk+1 = (V ⊤ k V ⊤ k−1...V ⊤ 0 )D0(V0...Vk−1Vk)
+ (V ⊤ k V ⊤ k−1...V ⊤ 1 )(ρ0s0s⊤ 0 )(V1...Vk−1Vk)
+ (V ⊤ k V ⊤ k−1...V ⊤ 2 )(ρ1s1s⊤ 1 )(V2...Vk−1Vk)
+ ···
+ V ⊤ k (ρk−1sk−1s⊤ k−1)Vk
+ ρk−1sk−1s⊤ k−1
(40)
2 优化策略
2.1 参数初始化
神经⽹络的训练过程中的参数学习是基于梯度下降法进⾏优化的。梯度下降法需要在开始训练时给每⼀个参数赋⼀个初始值。这个初始值的选取⼗
分关键。⼀般希望数据和参数的均值都为 0，输入和输出数据的方差一致。在实际应⽤中，参数服从⾼斯分布或者均匀分布都是⽐较有效的初始化
⽅式。
初始参数需要在不同单元间破坏对称性。如果具有相同激活函数的两个隐藏单元连接到相同的输⼊，那么这些单元必须具有不同的初始参数。如果
它们具有相同的初始参数，然后应⽤到确定性损失和模型的确定性学习算法将一直以相同的方式更新这两个单元。
更大的初始权重具有更强的破坏对称性的作⽤，但也会在前向传播或反向传播中产⽣爆炸的值。如在循环⽹络中，很⼤的权重也可能导致混沌。因
此，⼀般不要全零初始化或者具有较⼤数的随机初始化。
初始化策略有：
1、随机初始化方法
• 正态化的随机初始化 (Random Normal)：它是从以 0 为中⼼，标准差为 std 的正态分布中抽取样本。
• 标准化的随机初始化 (Random Uniform)：它是从 [−1, 1] 中的均匀分布中抽取样本。
2、Glorot 初始化方法
Glorot 初始化，也称为 Xavier 初始化。⾸先，我们考虑隐藏层 z = W ⊤x 以及 a = σ(z)，Glorot 初始化认为⼀个好的初始化应该在各个层的激活
值 a 的⽅差保持⼀致，即对于第 i 层和第 j 层，有 Var(ai) = Var(aj )，同时各个层对状态 z 的梯度的⽅差要保持⼀致，即 Var( ∂J ∂zi ) = Var( ∂J ∂zj )。
我们先分析⼀边，我们视每个神经元为⼀个特征。假设单层神经元上的特征的⽅差⼀样，即 Var(xk) = Var(x)，每⼀层的输⼊ a 均值为 0，且初始
时 z 落在激活函数的线性区域，即 σ′(zl) ≈ 1，l = {1, ..., m}，m 为该层神经元数⽬。于是：
Var(ai l ) = Var(σ(zi l ))
= Var(zi l )
= Var(
n∑
k=1
Wlk ∗ ai−1 k )
=
n∑
k=1
Var(Wlk ∗ ai−1 k )
= n Var(Wlk) Var(ai−1 k )
= n Var(W ) Var(ai−1)
(41)
由于 Var(ai) = Var(ai−1)，故 n Var(W ) = 1。于是考虑⼀边的情况下，Var(W ) = 1 n ，n 为输⼊神经元 (特征) 数⽬。同样考虑另⼀边，得到
Var(W ) = 1 m ，m 为输出神经元 (特征) 数⽬。我们综合考虑⼆者，得到 Var(W ) = 2 n + m 。
• 正态分布的 Glorot 初始化 (Glorot Normal)：它是从以 0 为中⼼，标准差为 std =
√
2
f anin +f anout 的截断正态分布中抽取样本，其中 f anin
是权值张量中的输⼊单位的数量，f anout

### 来源：`AI Basics/DeepLearning-master/8 深度模型中的优化.pdf`（sha `c4d0e89c881d`）· 第14页

深度学习：深度模型中的优化 朱明超
⽽再计算 E((ai−1)2)，需要注意的是，由于 E(W ) = 0 且 W 与 ai−1 独⽴，故 E(zi) = 0：
E(ai−1)2 = E(g(zi−1))2
=
∫ ∞
−∞
p(zi−1)(g(zi−1))2dzi−1
=
∫ 0
−∞
p(zi−1)(g(zi−1))2dzi−1 +
∫ ∞
0
p(zi−1)(g(zi−1))2dzi−1
= 0 +
∫ ∞
0
p(zi−1)(zi−1)2dzi−1
= 1 2 ∫ ∞ −∞ p(zi−1)(zi−1)2dzi−1
= 1 2 E(zi−1)2
= 1 2 Var(zi−1)
(43)
于是我们得到 Var(zi) = 1 2 n Var(W ) Var(zi−1)，由于 Var(zi) = Var(zi−1)，可以得到 Var(W ) = 2 n 。
• 正态分布的 Kaiming 初始化 (He Normal)：它是从以 0 为中⼼，标准差为 std =
√
2
f anin 的截断正态分布中抽取样本，其中 f anin 是权值张
量中的输⼊单位的数量。
• 均匀分布的 Kaiming 初始化 (He Uniform)：它是从 [−limit, limit] 中的均匀分布中抽取样本，其中 limit =
√
6
f anin ，f anin 是权值张量中的
输⼊单位的数量。
4、Batch Normalization 初始化方法
Batch Normalization 会在后⽂介绍，使⽤ BN 时，减少了⽹络对参数初始值尺度的依赖，此时使⽤较⼩的标准差 (如 0.01) 进⾏初始化即可。
5、Pre-Train 初始化方法
借助预训练模型中参数作为新任务参数初始化的⽅式是⼀种简便易⾏且⼗分有效的模型参数初始化⽅法，这也是⽬前的主流⽅法之⼀。
[17]: def calc_fan(weight_shape):
"""
对权重矩阵计算 fan-in 和 fan-out
参数说明：
weight_shape：权重形状
"""
if len(weight_shape) == 2: # 暂先考虑维数为 2
fan_in, fan_out = weight_shape
else:
raise ValueError("Unrecognized weight dimension: {}".format(weight_shape))
return fan_in, fan_out
[18]: def random_uniform(weight_shape, b=1.0):
"""
初始化网络权重 W--- 基于 Uniform(-b, b)
参数说明：
weight_shape：权重形状
"""
return np.random.uniform(-b, b, size=weight_shape)
[19]: def random_normal(weight_shape, std=1.0):
"""
初始化网络权重 W--- 基于 TruncatedNormal(0, std)
参数说明：
weight_shape：权重形状
std：权重标准差
"""
return truncated_normal(0, std, weight_shape)
[20]: def he_uniform(weight_shape):
"""
初始化网络权重 W--- 基于 Uniform(-b, b)，其中 b=sqrt(6/fan_in)，常用于 ReLU 激活层
14

### 来源：`AI Basics/DeepLearning-master/contents.txt`（sha `2a9f8089c4a0`）· contents

- 第八章 深度模型中的优化
  - 1 基本优化算法
    - 1.1 梯度
      - 1.1.1 梯度下降
      - 1.1.2 随机梯度下降
    - 1.2 动量
      - 1.2.1 Momentum 算法
      - 1.2.2 NAG 算法
    - 1.3 自适应学习率
      - 1.3.1 AdaGrad 算法
      - 1.3.2 RMSProp 算法
      - 1.3.3 AdaDelta 算法
      - 1.3.4 Adam 算法
    - 1.4 二阶近似方法
      - 1.4.1 牛顿法
      - 1.4.2 拟牛顿法
  - 2 优化策略
    - 2.1 参数初始化
  - 3 批标准化
  - 4 坐标下降
  - 5 Polyak 平均
  - 6 监督预训练
  - 7 设计有助于优化的模型

### 来源：`AI Basics/DeepLearning-master/DL中文.pdf`（sha `66b0422bf08a`）· 第8页

viii 目录
8.1.3 批量算法和小批量算法 . . . . . . . . . . . . . . . . . 237
8.2 神经网络优化中的挑战 . . . . . . . . . . . . . . . . . . . . . . 241
8.2.1 病态 . . . . . . . . . . . . . . . . . . . . . . . . . . . 242
8.2.2 局部极小值 . . . . . . . . . . . . . . . . . . . . . . . 243
8.2.3 高原、鞍点和其他平坦区域 . . . . . . . . . . . . . . 244
8.2.4 悬崖和梯度爆炸 . . . . . . . . . . . . . . . . . . . . 246
8.2.5 长期依赖 . . . . . . . . . . . . . . . . . . . . . . . . 247
8.2.6 非精确梯度 . . . . . . . . . . . . . . . . . . . . . . . 248
8.2.7 局部和全局结构间的弱对应 . . . . . . . . . . . . . . 248
8.2.8 优化的理论限制 . . . . . . . . . . . . . . . . . . . . 250
8.3 基本算法 . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 251
8.3.1 随机梯度下降 . . . . . . . . . . . . . . . . . . . . . . 251
8.3.2 动量 . . . . . . . . . . . . . . . . . . . . . . . . . . . 253
8.3.3 Nesterov 动量 . . . . . . . . . . . . . . . . . . . . . 256
8.4 参数初始化策略 . . . . . . . . . . . . . . . . . . . . . . . . . . 256
8.5 自适应学习率算法 . . . . . . . . . . . . . . . . . . . . . . . . 261
8.5.1 AdaGrad . . . . . . . . . . . . . . . . . . . . . . . . 261
8.5.2 RMSProp . . . . . . . . . . . . . . . . . . . . . . . . 262
8.5.3 Adam . . . . . . . . . . . . . . . . . . . . . . . . . . 262
8.5.4 选择正确的优化算法 . . . . . . . . . . . . . . . . . . 263
8.6 二阶近似方法 . . . . . . . . . . . . . . . . . . . . . . . . . . . 265
8.6.1 牛顿法 . . . . . . . . . . . . . . . . . . . . . . . . . . 266
8.6.2 共轭梯度 . . . . . . . . . . . . . . . . . . . . . . . . 267
8.6.3 BFGS . . . . . . . . . . . . . . . . . . . . . 

