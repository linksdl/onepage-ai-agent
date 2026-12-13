+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "激活函数"
skill_id = "activation"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "激活函数：为什么必须用非线性、Sigmoid/Tanh/ReLU 家族到 GELU/SiLU 的演进、梯度消失与神经元死亡的成因、零中心化，以及现代大模型如何选型。含公式(KaTeX)、家族谱系图(Mermaid)、对比表、PyTorch 代码与面试追问链。"
math = true
+++

# 激活函数

> **等级**：入门 ｜ **子领域**：深度学习 ｜ **技能 ID**：`activation`

## 技能概述

激活函数（Activation Function）是神经网络里接在线性变换 $y = Wx + b$ 之后的一个**非线性函数**。如果没有它，无论堆多少层，网络整体仍然是一个线性变换——因为线性函数的复合还是线性函数，多层网络会塌缩成单层，连异或（XOR）这种最简单的非线性关系都拟合不了。激活函数的作用就是**引入非线性**，让网络具备逼近任意复杂函数的能力（万能逼近定理）。

理解激活函数的演进，抓住一条主线就够了：**从「饱和、非零中心」走向「非饱和、稀疏、平滑自门控」**。Sigmoid/Tanh 会饱和导致梯度消失；ReLU 用半区线性解决了饱和，但带来神经元死亡；GELU/SiLU 又用平滑的非零负半轴兼顾了梯度流动与表达力，成为 Transformer 系大模型的默认选择。

```mermaid
flowchart TD
    A[激活函数<br/>引入非线性] --> B[第一代：饱和型]
    A --> C[第二代：非饱和型]
    A --> D[第三代：平滑门控型]
    B --> B1[Sigmoid<br/>0~1 可作概率<br/>非零中心/易饱和]
    B --> B2[Tanh<br/>-1~1 零中心<br/>仍饱和]
    C --> C1[ReLU<br/>max 0,x 稀疏高效<br/>神经元死亡]
    C --> C2[LeakyReLU / PReLU<br/>负半轴给小斜率<br/>缓解死亡]
    C --> C3[ELU / SELU<br/>负半轴指数平滑]
    D --> D1[Swish / SiLU<br/>x·σ x 平滑自门控]
    D --> D2[GELU<br/>x·Φ x 概率门控<br/>BERT/GPT 默认]
    D --> D3[GLU / GEGLU / SwiGLU<br/>门控线性单元<br/>LLaMA 用 SwiGLU]
```

## 为什么必须是非线性

设两层网络没有激活函数：$\hat y = W_2(W_1 x + b_1) + b_2 = (W_2 W_1)x + (W_2 b_1 + b_2)$。令 $W = W_2 W_1$、$b = W_2 b_1 + b_2$，它就退化成了单层线性模型。加入非线性激活 $a(\cdot)$ 后，$\hat y = W_2\,a(W_1 x + b_1) + b_2$，才有能力拟合曲线边界。**唯一例外**是恒等激活 $a(x)=x$，仅用于需要线性输出的回归层。

## 第一代：Sigmoid 与 Tanh（饱和型）

**Sigmoid** 把任意实数压到 $(0,1)$，导数可用自身表示，形式优雅：

$$\sigma(x) = \frac{1}{1 + e^{-x}}, \qquad \sigma'(x) = \sigma(x)\bigl(1 - \sigma(x)\bigr)$$

它在 $x=0$ 处导数取最大值 $0.25$，两端迅速趋于 0。三个致命问题：
1. **梯度消失**：$|x|$ 稍大就进入饱和区，导数接近 0，深层反向传播时梯度逐层连乘迅速衰减。
2. **非零中心**：输出恒为正，导致后一层的输入全正，反向传播的梯度也同号，参数更新呈"锯齿状"低效摆动。
3. 指数运算 $e^{-x}$ 计算成本相对高。

它今天主要留在**二分类输出层**——因为 $(0,1)$ 正好可解释为概率。

**Tanh** 是 Sigmoid 的缩放平移，把输出零中心化到 $(-1,1)$：

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} = 2\sigma(2x) - 1, \qquad \tanh'(x) = 1 - \tanh^2(x)$$

零中心让它的收敛通常快于 Sigmoid，$x=0$ 处导数为 1（更陡）。但**两端依旧饱和**，梯度消失问题没解决。

## 第二代：ReLU 家族（非饱和型）

**ReLU**（Rectified Linear Unit）是现代深度学习的基石：

$$\text{ReLU}(x) = \max(0, x), \qquad \text{ReLU}'(x) = \begin{cases} 1, & x > 0 \\ 0, & x < 0 \\ \text{未定义(工程取 0)}, & x = 0\end{cases}$$

它的优势几乎全是"反饱和"带来的：正半轴导数恒为 1，**不会梯度消失**；只需比较阈值，计算极快；负半轴输出 0 带来**稀疏激活**，既省计算又近似生物神经元的单侧抑制。Krizhevsky 等在 AlexNet 中验证它比 Sigmoid/Tanh 收敛快数倍，此后成为默认。

它的核心缺陷是 **Dead ReLU（神经元死亡）**：当某个神经元偏置被更新到使所有样本输入都为负时，其输出恒为 0、梯度恒为 0，从此**永久不再更新**。学习率过大最容易触发。

针对死亡问题的修补构成一个小家族：

| 激活函数 | 公式 | 负半轴行为 | 解决什么 |
|---|---|---|---|
| LeakyReLU | $\max(\alpha x, x),\ \alpha\approx0.01$ | 固定小斜率 | 负半轴保留梯度，不死 |
| PReLU | $\max(\alpha_i x, x)$ | 斜率可学习 | 让数据自己定斜率 |
| ELU | $x\ (x{>}0);\ \alpha(e^x-1)\ (x{\le}0)$ | 指数平滑趋近 $-\alpha$ | 平滑 + 负输出，零中心倾向 |
| SELU | $\lambda\cdot\text{ELU}(x)$ | 自归一化 | 配合特定初始化可Self-Normalizing |

## 第三代：GELU / SiLU（平滑门控型）

Transformer 系模型不再用 ReLU，而用**平滑、自门控**的激活。它们的共同形态是"用输入本身给输入加权"：

**SiLU / Swish**：SiLU 就是 $\beta=1$ 的 Swish。

$$\text{SiLU}(x) = x\cdot\sigma(x) = \frac{x}{1 + e^{-x}}, \qquad \text{Swish}(x) = x\cdot\sigma(\beta x)$$

它在负值区不像 ReLU 那样直接截断，而是保留一个小的负梯度，梯度流动更顺；同时处处光滑（原点无 ReLU 的拐角）。

**GELU**（Gaussian Error Linear Unit）从"按输入大小概率性保留输入"的概率视角推导，是 BERT、GPT 系列的默认激活：

$$\text{GELU}(x) = x\cdot\Phi(x), \qquad \Phi(x) = \tfrac{1}{2}\bigl[1 + \text{erf}(x/\sqrt{2})\bigr]$$

工程上用 tanh 近似避免误差函数开销：

$$\text{GELU}(x) \approx 0.5x\Bigl(1 + \tanh\bigl(\sqrt{2/\pi}\,(x + 0.044715x^3)\bigr)\Bigr)$$

**GLU 家族**把门控思想推进一步——用两个线性变换一路做值、一路做门：$\text{GLU}(x)=\sigma(W_1x)\odot(W_2x)$。LLaMA、Mistral 等采用的 **SwiGLU** 就是把 GLU 的 sigmoid 门换成 Swish：

$$\text{SwiGLU}(x) = \bigl(\text{Swish}(W_1 x)\bigr) \odot (W_2 x)$$

```mermaid
flowchart LR
    X[输入 x] --> W1[W1 线性]
    X --> W2[W2 线性]
    W1 --> SW[Swish 激活<br/>门控支路]
    W2 --> MUL[逐元素相乘 ⊙]
    SW --> MUL
    MUL --> OUT[输出<br/>SwiGLU]
    note[SiLU/Swish 只用一条支路自门控<br/>SwiGLU 用两条支路做门控线性单元]:::note
    classDef note fill:#f7f7f7,stroke:#bbb,color:#555
```

## 选型速查表

| 场景 | 推荐 | 理由 |
|---|---|---|
| CNN / 一般前馈网络 | ReLU（可试 LeakyReLU） | 高效、稀疏、足用 |
| 需要零中心 / 小网络 | Tanh | 零中心收敛快 |
| 二分类输出层 | Sigmoid | 输出即概率 |
| 多分类输出层 | Softmax | 概率分布 |
| Transformer / LLM 中间层 | GELU 或 SwiGLU | 平滑门控，效果最好 |
| 担心神经元死亡 | LeakyReLU / ELU | 负半轴保留梯度 |

> **Softmax 与 Sigmoid 的定位不同**：它们主要用于**输出层**做概率化，而非隐藏层引入非线性。Softmax 把 logits 转成和为 1 的多分类分布，并配合交叉熵在求导时形成简洁的 $\hat y - y$ 形式。

## PyTorch 实现

```python
import torch
import torch.nn as nn

x = torch.randn(4, 8)

# 各激活函数：Module 形式与函数形式
activations = {
    "sigmoid": nn.Sigmoid(),
    "tanh": nn.Tanh(),
    "relu": nn.ReLU(),
    "leaky_relu": nn.LeakyReLU(negative_slope=0.01),
    "elu": nn.ELU(alpha=1.0),
    "silu": nn.SiLU(),          # 即 Swish(beta=1)
    "gelu": nn.GELU(),          # approximate='tanh' 或 'none'(精确 erf)
}

for name, act in activations.items():
    y = act(x)
    print(f"{name:11s} 输出均值={y.mean():+.4f} 标准差={y.std():.4f}")

# SwiGLU：LLaMA 风格门控 FFN 的核心
class SwiGLU(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden_dim)   # 门控支路
        self.w2 = nn.Linear(in_dim, hidden_dim)   # 值支路
        self.w3 = nn.Linear(hidden_dim, in_dim)   # 投影回去

    def forward(self, x):
        gated = nn.functional.silu(self.w1(x)) * self.w2(x)
        return self.w3(gated)
```

## 梯度消失与零中心：两个高频追问

**为什么 Sigmoid/Tanh 容易梯度消失？** 它们的导数处处小于 1（Sigmoid 最大 0.25、Tanh 最大 1 但两端趋 0），深层网络反向传播时梯度按链式法则逐层相乘，$\prod_i \sigma'(z_i)$ 会指数级衰减，底层参数几乎收不到梯度。ReLU 正半轴导数为 1，连乘不衰减，因此缓解了这个问题。

**为什么零中心重要？** 若激活输出恒为正（如 Sigmoid），后层权重 $w$ 的梯度 $\partial L/\partial w = (\partial L/\partial a)\cdot a$ 中 $a$ 恒正，梯度符号完全由上游决定，同一神经元的所有权重梯度同号，更新时只能整体增或整体减，形成低效的锯齿路径。零中心的 Tanh 让正负输入都有，梯度符号更多样，收敛更快。

## 常见陷阱与面试追问链

- **Q：网络全用线性激活会怎样？** → 塌缩成单层线性模型，连 XOR 都学不会。
- **Q：ReLU 在 0 点的导数是多少？** → 数学上不可导；工程上约定取 0 或 1，实践中影响可忽略。
- **Q：Dead ReLU 怎么发现与避免？** → 统计每层激活为 0 的比例；降低学习率、用 LeakyReLU/ELU、合理的初始化（He 初始化）。
- **Q：为什么大模型偏爱 GELU/SwiGLU 而不用 ReLU？** → 平滑可导的梯度更利于极深网络稳定训练；门控机制带来更强的表达力，经验上效果更好。
- **Q：SiLU 和 Swish 什么关系？** → SiLU 是 Swish 在 $\beta=1$ 时的特例，二者常混用。
- **Q：输出层该用什么？** → 二分类 Sigmoid，多分类 Softmax，回归恒等（线性），避免对输出再做非线性扭曲。

<!-- course-full-migration:hands-on-ml:start -->
## 第8章 神经网络与多层感知机

```python
import numpy as np
import matplotlib.pyplot as plt

# 导入数据集
data = np.loadtxt('xor_dataset.csv', delimiter=',')
print('数据集大小：', len(data))
print(data[:5])

# 划分训练集与测试集
ratio = 0.8
split = int(ratio * len(data))
np.random.seed(0)
data = np.random.permutation(data)
# y的维度调整为(len(data), 1)，与后续模型匹配
x_train, y_train = data[:split, :2], data[:split, -1].reshape(-1, 1)
x_test, y_test = data[split:, :2], data[split:, -1].reshape(-1, 1)
```

```text
数据集大小： 1000
[[ 1.7641  0.4002  0.    ]
 [ 0.9787  2.2409  0.    ]
 [ 1.8676 -0.9773  1.    ]
 [ 0.9501 -0.1514  1.    ]
 [-0.1032  0.4106  1.    ]]
```

```python
# 基类
class Layer:
    
    # 前向传播函数，根据输入x计算该层的输出y
    def forward(self, x):
        raise NotImplementedError
    
    # 反向传播函数，输入上一层回传的梯度grad，输出当前层的梯度
    def backward(self, grad):
        raise NotImplementedError
    
    # 更新函数，用于更新当前层的参数
    def update(self, learning_rate):
        pass
```

```python
class Linear(Layer):    

    def __init__(self, num_in, num_out, use_bias=True):
        self.num_in = num_in # 输入维度
        self.num_out = num_out # 输出维度
        self.use_bias = use_bias # 是否添加偏置

        # 参数的初始化非常重要
        # 如果把参数默认设置为0，会导致Wx=0，后续计算失去意义
        # 我们直接用正态分布来初始化参数
        self.W = np.random.normal(loc=0, scale=1.0, size=(num_in, num_out))
        if use_bias: # 初始化偏置
            self.b = np.zeros((1, num_out))
        
    def forward(self, x):
        # 前向传播y = Wx + b
        # x的维度为(batch_size, num_in)
        self.x = x
        self.y = x @ self.W # y的维度为(batch_size, num_out)
        if self.use_bias:
            self.y += self.b
        return self.y
    
    def backward(self, grad):
        # 反向传播，按照链式法则计算
        # grad的维度为(batch_size, num_out)
        # 梯度要对batch_size取平均
        # grad_W的维度与W相同，为(num_in, num_out)
        self.grad_W = self.x.T @ grad / grad.shape[0]
        if self.use_bias:
            # grad_b的维度与b相同，为(1, num_out)
            self.grad_b = np.mean(grad, axis=0, keepdims=True)
        # 向前传播的grad维度为(batch_size, num_in)
        grad = grad @ self.W.T
        return grad
    
    def update(self, learning_rate):
        # 更新参数以完成梯度下降
        self.W -= learning_rate * self.grad_W
        if self.use_bias:
            self.b -= learning_rate * self.grad_b
```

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

```python
class MLP:

    def __init__(
        self, 
        layer_sizes, # 包含每层大小的list
        use_bias=True, 
        activation='relu',
        out_activation='identity'
    ):
        self.layers = []
        num_in = layer_sizes[0]
        for num_out in layer_sizes[1: -1]:
            # 添加全连接层
            self.layers.append(Linear(num_in, num_out, use_bias)) 
            # 添加激活函数
            self.layers.append(activation_dict[activation]()) 
            num_in = num_out
        # 由于输出需要满足任务的一些要求
        # 例如二分类任务需要输出[0,1]之间的概率值
        # 因此最后一层通常做特殊处理
        self.layers.append(Linear(num_in, layer_sizes[-1], use_bias))
        self.layers.append(activation_dict[out_activation]())
        
    def forward(self, x):
        # 前向传播，将输入依次通过每一层
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def backward(self, grad):
        # 反向传播，grad为损失函数对输出的梯度
        # 将该梯度依次回传，得到每一层参数的梯度
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
            
    def update(self, learning_rate):
        # 更新每一层的参数
        for layer in self.layers:
            layer.update(learning_rate)
```

```python
# 设置超参数
num_epochs = 1000
learning_rate = 0.1
batch_size = 128
eps=1e-7 # 用于防止除以0、log(0)等数学问题

# 创建一个层大小依次为[2, 4, 1]的多层感知机
# 对于二分类任务，我们用sigmoid作为输出层的激活函数，使其输出在[0,1]之间
mlp = MLP(layer_sizes=[2, 4, 1], use_bias=True, out_activation='sigmoid')

# 训练过程
losses = []
test_losses = []
test_accs = []
for epoch in range(num_epochs):
    # 我们实现的MLP支持批量输入，因此采用SGD算法
    st = 0
    loss = 0.0
    while True:
        ed = min(st + batch_size, len(x_train))
        if st >= ed:
            break
        # 取出batch
        x = x_train[st: ed]
        y = y_train[st: ed]
        # 计算MLP的预测
        y_pred = mlp.forward(x)
        # 计算梯度∂J/∂y
        grad = (y_pred - y) / (y_pred * (1 - y_pred) + eps)
        # 反向传播
        mlp.backward(grad)
        # 更新参数
        mlp.update(learning_rate)
        # 计算交叉熵损失
        train_loss = np.sum(-y * np.log(y_pred + eps) \
            - (1 - y) * np.log(1 - y_pred + eps))
        loss += train_loss
        st += batch_size

    losses.append(loss / len(x_train))
    # 计算测试集上的交叉熵和精度
    y_pred = mlp.forward(x_test)
    test_loss = np.sum(-y_test * np.log(y_pred + eps) \
        - (1 - y_test) * np.log(1 - y_pred + eps)) / len(x_test)
    test_acc = np.sum(np.round(y_pred) == y_test) / len(x_test)
    test_losses.append(test_loss)
    test_accs.append(test_acc)
    
print('测试精度：', test_accs[-1])
# 将损失变化进行可视化
plt.figure(figsize=(16, 6))
plt.subplot(121)
plt.plot(losses, color='blue', label='train loss')
plt.plot(test_losses, color='red', ls='--', label='test loss')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Cross-Entropy Loss')
plt.legend()

plt.subplot(122)
plt.plot(test_accs, color='red')
plt.ylim(top=1.0)
plt.xlabel('Step')
plt.ylabel('Accuracy')
plt.title('Test Accuracy')
plt.show()
```

```text
测试精度： 0.97
```

```python
import torch # PyTorch库
import torch.nn as nn # PyTorch中与神经网络相关的工具
from torch.nn.init import normal_ # 正态分布初始化

torch_activation_dict = {
    'identity': lambda x: x,
    'sigmoid': torch.sigmoid,
    'tanh': torch.tanh,
    'relu': torch.relu
}

# 定义MLP类，基于PyTorch的自定义模块通常都继承nn.Module
# 继承后，只需要实现forward函数，进行前向传播
# 反向传播与梯度计算均由PyTorch自动完成
class MLP_torch(nn.Module):

    def __init__(
        self, 
        layer_sizes, # 包含每层大小的list
        use_bias=True, 
        activation='relu',
        out_activation='identity'
    ):
        super().__init__() # 初始化父类
        self.activation = torch_activation_dict[activation]
        self.out_activation = torch_activation_dict[out_activation]
        self.layers = nn.ModuleList() # ModuleList以列表方式存储PyTorch模块
        num_in = layer_sizes[0]
        for num_out in layer_sizes[1:]:
            # 创建全连接层
            self.layers.append(nn.Linear(num_in, num_out, bias=use_bias))
            # 正态分布初始化，采用与前面手动实现时相同的方式
            normal_(self.layers[-1].weight, std=1.0)
            # 偏置项为全0
            self.layers[-1].bias.data.fill_(0.0)
            num_in = num_out

    def forward(self, x):
        # 前向传播
        # PyTorch可以自行处理batch_size等维度问题
        # 我们只需要让输入依次通过每一层即可
        for i in range(len(self.layers) - 1):
            x = self.layers[i](x)
            x = self.activation(x)
        # 输出层
        x = self.layers[-1](x)
        x = self.out_activation(x)
        return x
```

```python
# 设置超参数
num_epochs = 1000
learning_rate = 0.1
batch_size = 128
eps = 1e-7
torch.manual_seed(0)

# 初始化MLP模型
mlp = MLP_torch(layer_sizes=[2, 4, 1], use_bias=True, 
    out_activation='sigmoid')

# 定义SGD优化器
opt = torch.optim.SGD(mlp.parameters(), lr=learning_rate)

# 训练过程
losses = []
test_losses = []
test_accs = []
for epoch in range(num_epochs):
    st = 0
    loss = []
    while True:
        ed = min(st + batch_size, len(x_train))
        if st >= ed:
            break
        # 取出batch，转为张量
        x = torch.tensor(x_train[st: ed], 
            dtype=torch.float32)
        y = torch.tensor(y_train[st: ed], 
            dtype=torch.float32).reshape(-1, 1)
        # 计算MLP的预测
        # 调用模型时，PyTorch会自动调用模型的forward方法
        # y_pred的维度为(batch_size, layer_sizes[-1])
        y_pred = mlp(x)
        # 计算交叉熵损失
        train_loss = torch.mean(-y * torch.log(y_pred + eps) \
            - (1 - y) * torch.log(1 - y_pred + eps))
        # 清空梯度
        opt.zero_grad()
        # 反向传播
        train_loss.backward()
        # 更新参数
        opt.step()

        # 记录累加损失，需要先将损失从张量转为numpy格式
        loss.append(train_loss.detach().numpy())
        st += batch_size

    losses.append(np.mean(loss))
    # 计算测试集上的交叉熵
    # 在不需要梯度的部分，可以用torch.inference_mode()加速计算
    with torch.inference_mode():
        x = torch.tensor(x_test, dtype=torch.float32)
        y = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
        y_pred = mlp(x)
        test_loss = torch.sum(-y * torch.log(y_pred + eps) \
            - (1 - y) * torch.log(1 - y_pred + eps)) / len(x_test)
        test_acc = torch.sum(torch.round(y_pred) == y) / len(x_test)
        test_losses.append(test_loss.detach().numpy())
        test_accs.append(test_acc.detach().numpy())

print('测试精度：', test_accs[-1])
# 将损失变化进行可视化
plt.figure(figsize=(16, 6))
plt.subplot(121)
plt.plot(losses, color='blue', label='train loss')
plt.plot(test_losses, color='red', ls='--', label='test loss')
plt.xlabel('Step')
plt.ylabel('Loss')
plt.title('Cross-Entropy Loss')
plt.legend()

plt.subplot(122)
plt.plot(test_accs, color='red')
plt.ylim(top=1.0)
plt.xlabel('Step')
plt.ylabel('Accuracy')
plt.title('Test Accuracy')
plt.show()
```

```text
测试精度： 0.965
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [《Deep Learning》Goodfellow 等 —— 第 6.3 节隐藏单元](https://www.deeplearningbook.org/)
- [Stanford CS231n 计算机视觉 —— 激活函数讲义](https://cs231n.stanford.edu/)
- [PyTorch 官方文档 —— 激活函数模块](https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity)
- [DeepLearning.AI 课程](https://www.deeplearning.ai/courses/)

## 关联技能点

→ `dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
