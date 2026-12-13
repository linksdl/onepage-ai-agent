+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练范式"
skill_id = "dl-train"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 4
description = "训练范式与泛化：训练误差 vs 泛化误差、过拟合/欠拟合诊断与模型选择（验证集/K折交叉验证）、权重衰减(L2正则)、Dropout 的无偏噪声注入、优化器选择。以动手学深度学习「模型选择/权重衰减/暂退法」几节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 训练范式

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-train`

## 技能概述

训练一个模型不只是"跑梯度下降"，核心挑战是**泛化**：在没见过的数据上也要表现好。本篇围绕"训练误差 vs 泛化误差"这条主线，讲三件事：如何**诊断**过拟合/欠拟合（验证集、K 折交叉验证）、如何用正则化**对抗**过拟合（权重衰减、Dropout）、以及如何选优化器。动手学深度学习的模型选择、权重衰减、暂退法三节是主体。

```mermaid
flowchart TD
    A[训练模型] --> B[训练误差 vs 验证误差]
    B --> C{诊断}
    C -->|训练差验证也差| D[欠拟合<br/>模型太简单]
    C -->|训练好验证差| E[过拟合<br/>模型太复杂]
    D --> F[加复杂度/加特征/训更久]
    E --> G[正则化<br/>权重衰减 L2]
    E --> H[Dropout 随机置零]
    E --> I[更多数据/数据增强]
    E --> J[早停 early stopping]
    G --> K[模型选择<br/>验证集/K折交叉验证]
```

## 训练误差 vs 泛化误差

**训练误差**是模型在训练集上的误差；**泛化误差**是模型在从同一分布抽取的无限新样本上的期望误差——后者才是我们真正关心的，但永远无法精确计算，只能用**独立测试集**估计。文档用"学生背考题 vs 理解原理"的类比讲清：训练集表现好不等于泛化好（死记硬背 = 过拟合）。

模型容量与误差的关系是核心：**容量太小 → 欠拟合**（训练和测试误差都高）；**容量太大 + 数据少 → 过拟合**（训练误差低、泛化误差高）；理想是两者都低。深度学习的关键不是记住训练数据，而是获得泛化能力。

## 模型选择：验证集与 K 折交叉验证

不能用测试集调超参数（会泄露测试信息）。正确做法是把数据分三份：**训练集**（拟合参数）、**验证集**（选超参/模型）、**测试集**（最终评估，只能用一次）。数据少时用 **K 折交叉验证**：把数据分 K 份，轮流用 K-1 份训练、1 份验证，取平均误差，充分利用数据。

## 权重衰减（L2 正则化）

权重衰减通过惩罚大权重限制模型复杂度。在线性回归损失上加 $L_2$ 范数惩罚：

$$L(\mathbf{w},b)=\frac{1}{n}\sum_{i=1}^n\frac{1}{2}(\mathbf{w}^\top\mathbf{x}^{(i)}+b-y^{(i)})^2+\frac{\lambda}{2}\|\mathbf{w}\|^2$$

$\lambda\ge0$ 控制正则强度：$\lambda=0$ 无正则，$\lambda$ 越大越倾向小权重、模型越简单。梯度下降更新时，$L_2$ 惩罚等价于每步让权重额外乘以 $(1-\eta\lambda)$（逐渐"衰减"），故名权重衰减。贝叶斯视角它对应高斯先验（见 `math-prob`）。注意**只惩罚权重、通常不惩罚偏置**。

## Dropout（暂退法）

Dropout 从"**平滑性/扰动稳健性**"角度做正则：好模型应对输入的微小扰动不敏感（Bishop 证明加输入噪声等价于 Tikhonov 正则）。Srivastava 等把这一思想用到网络内部层——训练时以概率 $p$ 随机把每个中间激活置零：

$$h'=\begin{cases}0 & \text{概率 }p\\ \dfrac{h}{1-p} & \text{其余}\end{cases}$$

除以 $1-p$ 是为了保持期望 $E[h']=h$（**无偏**），避免丢弃后整体尺度变小。直觉：Dropout 破坏神经元间的"共适应性"（co-adaptation），迫使每个神经元不依赖特定邻居，类似有性生殖打散共适应基因——相当于训练了大量共享权重的子网络并取平均。

**关键点**：只在训练时开 Dropout，推理时关闭（或用 inverted dropout 的训练期缩放保证期望一致）。PyTorch `nn.Dropout(p)` 在 `model.train()` 生效、`model.eval()` 自动关闭。

## 过拟合诊断与对策

| 现象 | 训练误差 | 验证误差 | 对策 |
|---|---|---|---|
| 欠拟合 | 高 | 高 | 加大模型/更多特征/减小正则/训更久 |
| 过拟合 | 低 | 高 | 更多数据/正则(L2/Dropout)/数据增强/早停/减小模型 |
| 正常 | 低 | 低且接近训练误差 | — |

**优化器选择**：SGD + momentum 是基线；Adam/AdamW 自适应学习率、收敛快，Transformer 常用 AdamW（解耦权重衰减）。学习率调度（warmup + cosine）对稳定训练很重要。

## 代码

```python
import torch.nn as nn
import torch.optim as optim

model = nn.Sequential(
    nn.Linear(256, 128), nn.ReLU(),
    nn.Dropout(0.5),              # 训练时随机丢弃 50%
    nn.Linear(128, 10)
)

# AdamW：解耦权重衰减，Transformer 标配
optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

model.train()   # 开启 dropout
# ... 训练 ...
model.eval()    # 关闭 dropout，用训练模式下的缩放
```

## 面试追问链

- **Q：训练误差低、验证误差高说明什么？** → 过拟合；对策：更多数据、正则、Dropout、早停、减小模型复杂度。
- **Q：L2 正则为什么叫权重衰减？** → 梯度更新里权重每步乘 $(1-\eta\lambda)$，逐渐衰减。
- **Q：Dropout 为什么要除以 $1-p$？** → 保持激活期望不变（无偏），否则丢弃会让整体尺度变小、训练和测试分布不一致。
- **Q：Dropout 训练和推理行为不同？** → 训练时随机置零，推理时关闭并用期望值（inverted dropout 训练期已缩放）。
- **Q：为什么不能用测试集调超参？** → 会让测试集信息泄露进模型选择，泛化估计失真；应使用验证集/K 折。
- **Q：AdamW 和 Adam 区别？** → AdamW 把权重衰减与自适应学习率解耦，正则效果更正确，Transformer 常用。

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

<!-- course-full-migration:ml-books:start -->

## 推荐学习资源

- [动手学深度学习：模型选择、欠拟合和过拟合（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/underfit-overfit.html)
- [动手学深度学习：权重衰减（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/weight-decay.html)
- [动手学深度学习：暂退法（在线版）](https://zh.d2l.ai/chapter_multilayer-perceptrons/dropout.html)
- [Srivastava et al. 2014：Dropout 原始论文](https://www.cs.toronto.edu/~hinton/absps/JMLRdropout.pdf)

## 关联技能点

→ `math-prob`、`dl-cnn`、`dl-rnn`、`transformer`、`pt-autograd`、`norm`
