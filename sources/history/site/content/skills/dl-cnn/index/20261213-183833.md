+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "卷积神经网络"
skill_id = "dl-cnn"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 18:38"
version = 3
description = "卷积神经网络：为什么用卷积（平移不变性/局部性）、互相关与卷积运算、填充步幅、多通道、汇聚池化、感受野，以及 LeNet→AlexNet→VGG→GoogLeNet→ResNet→DenseNet 经典结构演进。以动手学深度学习卷积网络章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 卷积神经网络（CNN）

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`dl-cnn`

## 技能概述

卷积神经网络（CNN）是为**网格结构数据**（图像、 speech 时频图）设计的网络。它靠两个归纳偏置——**局部性**（每个神经元只看局部区域）和**平移不变性**（同样的模式在图像任何位置都用同一套权重检测）——大幅减少参数、高效提取从边缘到语义的层次化特征。动手学深度学习从互相关运算讲起，一路到 LeNet/AlexNet/VGG/GoogLeNet/ResNet/DenseNet 的经典演进。

```mermaid
flowchart TD
    A[输入图像 H×W×C] --> B[卷积层<br/>局部连接+权重共享]
    B --> C[激活 ReLU]
    C --> D[汇聚池化<br/>降采样/平移不变]
    D --> E[多个卷积块<br/>特征层次化]
    E --> F[展平 + 全连接]
    F --> G[分类输出]
    H[填充 padding<br/>保尺寸] -.-> B
    I[步幅 stride<br/>降采样] -.-> B
    J[多通道<br/>跨通道融合] -.-> B
    K[感受野<br/>逐层增大] -.-> E
```

## 为什么用卷积：局部性与平移不变性

全连接层把每个输入像素连到每个输出神经元，参数量随图像尺寸爆炸（$1000\times1000$ 图一层就 $10^{12}$ 参数）。CNN 的两条假设解决了这个问题（文档"why-conv"一节）：

1. **平移不变性**：检测"猫耳朵"的权重不该因耳朵出现在左上角还是右下角而不同 → **权重共享**（同一个卷积核滑过整张图）。
2. **局部性**：神经元只需看图像的一个小邻域 → **局部连接**（卷积核大小远小于图像）。

这两条把参数从"像素×神经元"降到"卷积核大小×通道数"，还带来天然的平移等变/不变性。

## 互相关与卷积运算

严格说深度学习里的"卷积"是**互相关（cross-correlation）**：卷积核在输入上滑动，逐位置做元素乘再求和：

$$(\mathbf{X}\ast\mathbf{K})_{i,j}=\sum_{a}\sum_{b}\mathbf{X}_{i+a,\,j+b}\,\mathbf{K}_{a,b}$$

数学上的真卷积要把核翻转 $180^\circ$，但因卷积核是学出来的，翻转可被吸收进学习过程，故框架直接用互相关。输出形状：输入 $n_h\times n_w$、核 $k_h\times k_w$，无填充时输出 $(n_h-k_h+1)\times(n_w-k_w+1)$。

**多通道**：输入 $C_{in}$ 通道、$C_{out}$ 个卷积核，每个核是 $C_{in}\times k_h\times k_w$，输出 $C_{out}$ 通道。每个输出通道 = 所有输入通道与各核对应切片卷积后求和（跨通道融合），再用 $1\times1$ 卷积可在通道间做线性组合、升降维。

## 填充与步幅

**填充（padding）**：在输入四周补 0，让输出尺寸不变或按需要变化。"same"填充（$p=k/2$）保持 $H_{out}=H_{in}$，便于堆深网络。**步幅（stride）**：卷积核每次滑动的步长 $s>1$ 可降采样。输出尺寸公式：

$$H_{out}=\left\lfloor\frac{H_{in}+2p-k_h}{s}\right\rfloor+1$$

**感受野（receptive field）**：输出神经元对应输入区域的大小。堆叠卷积层让感受野逐层增大——浅层看边缘纹理、深层看完整物体部件，形成层次化特征。空洞卷积可在不增加参数下扩大感受野。

## 汇聚（池化）

**汇聚层（pooling）** 对局部窗口做下采样：**最大汇聚**取窗口最大值（保留显著特征、抗噪声）、**平均汇聚**取均值（平滑）。它压缩空间尺寸、降低计算、并赋予一定的平移不变性（物体小幅移动不影响池化输出）。无参数、不学习。

## 经典结构演进

| 网络 | 年份 | 核心贡献 |
|---|---|---|
| LeNet | 1998 | 卷积+池化+全连接的雏形，手写数字 |
| AlexNet | 2012 | ReLU+Dropout+数据增强+GPU，ImageNet 突破 |
| VGG | 2014 | 用重复的 $3\times3$ 卷积块代替大核，更深更规整 |
| GoogLeNet | 2014 | Inception 模块，多尺度并行，参数高效 |
| ResNet | 2015 | 残差连接解决深层退化，可训上百层（见 `residual`） |
| DenseNet | 2017 | 密集连接，每层连前面所有层，特征复用 |

一条主线：**越来越深、越来越模块化、越来越注重梯度流动与参数效率**。BatchNorm（见 `norm`）在 AlexNet 之后成为标配，稳定深层训练。

## 代码

```python
import torch.nn as nn

# 一个典型卷积块：卷积 + BN + ReLU + 池化
def conv_block(cin, cout, k=3, p=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=k, padding=p, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )

net = nn.Sequential(
    conv_block(3, 32),     # 32×32 → 16×16
    conv_block(32, 64),    # 16×16 → 8×8
    nn.Flatten(),
    nn.Linear(64*8*8, 10)
)

# 输出尺寸验证
import torch
x = torch.randn(2, 3, 32, 32)
print(net(x).shape)        # (2, 10)
```

## 面试追问链

- **Q：CNN 为什么比全连接适合图像？** → 局部连接+权重共享大幅减参、保留空间结构、平移不变性。
- **Q：卷积和互相关区别？** → 数学卷积要翻转核，深度学习用互相关（不翻转），因核可学习，翻转可被吸收。
- **Q：$1\times1$ 卷积有什么用？** → 跨通道线性组合、升/降维、加非线性，不改变空间尺寸。
- **Q：填充和步幅如何影响输出尺寸？** → $\lfloor(H+2p-k)/s\rfloor+1$；same 填充保尺寸，stride>1 降采样。
- **Q：感受野怎么增大？** → 堆更多层、增大步幅/核、空洞卷积；池化也间接扩大。
- **Q：最大池化 vs 平均池化？** → 最大保留显著特征与纹理、抗噪；平均更平滑、保留背景整体信息。
- **Q：ResNet 解决了什么问题？** → 深层网络的退化（不是梯度消失，是优化困难），残差连接让恒等映射易学，见 `residual`。

<!-- course-full-migration:hands-on-ml:start -->
## 第9章 卷积神经网络

```python
import os
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm # 进度条工具

import torch
import torch.nn as nn
import torch.nn.functional as F
# transforms提供了数据处理工具
import torchvision.transforms as transforms 
# 由于数据集较大，我们通过工具在线下载数据集
from torchvision.datasets import CIFAR10 
from torch.utils.data import DataLoader
```

```python
# 下载训练集和测试集
data_path = './cifar10'
trainset = CIFAR10(root=data_path, train=True, 
    download=True, transform=transforms.ToTensor())
testset = CIFAR10(root=data_path, train=False, 
    download=True, transform=transforms.ToTensor())
print('训练集大小：', len(trainset))
print('测试集大小：', len(testset))
# trainset和testset可以直接用下标访问
# 每个样本为一个元组 (data, label)
# data是3*32*32的Tensor，表示图像
# label是0-9之间的整数，代表图像的类别

# 可视化数据集
num_classes = 10
fig, axes = plt.subplots(num_classes, 10, figsize=(15, 15))
labels = np.array([t[1] for t in trainset]) # 取出所有样本的标签
for i in range(num_classes):
    indice = np.where(labels == i)[0] # 类别为i的图像的下标
    for j in range(10): # 展示前10张图像
        # matplotlib绘制RGB图像时
        # 图像矩阵依次是宽、高、颜色，与数据集中有差别
        # 因此需要用permute重排数据的坐标轴
        axes[i][j].imshow(trainset[indice[j]][0].permute(1, 2, 0).numpy())
        # 去除坐标刻度
        axes[i][j].set_xticks([]) 
        axes[i][j].set_yticks([])
plt.show()
```

```text
Extracting ./cifar10\cifar-10-python.tar.gz to ./cifar10
Files already downloaded and verified
训练集大小： 50000
测试集大小： 10000
```

```python
class CNN(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()
        # 类别数目
        self.num_classes = num_classes
        # Conv2D为二维卷积层，参数依次为
        # in_channels：输入通道
        # out_channels：输出通道，即卷积核个数
        # kernel_size：卷积核大小，默认为正方形
        # padding：填充层数，padding=1表示对输入四周各填充一层，默认填充0
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, 
            kernel_size=3, padding=1)
        # 第二层卷积，输入通道与上一层的输出通道保持一致
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1)
        # 最大池化，kernel_size表示窗口大小，默认为正方形
        self.pooling1 = nn.MaxPool2d(kernel_size=2)
        # 丢弃层，p表示每个位置被置为0的概率
        # 随机丢弃只在训练时开启，在测试时应当关闭
        self.dropout1 = nn.Dropout(p=0.25)
        
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, 3, padding=1)
        self.pooling2 = nn.MaxPool2d(2)
        self.dropout2 = nn.Dropout(0.25)

        # 全连接层，输入维度4096=64*8*8，与上一层的输出一致
        self.fc1 = nn.Linear(4096, 512)
        self.dropout3 = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    # 前向传播，将输入按顺序依次通过设置好的层
    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.pooling1(x)
        x = self.dropout1(x)

        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = self.pooling2(x)
        x = self.dropout2(x)

        # 全连接层之前，将x的形状转为 (batch_size, n)
        x = x.view(len(x), -1)
        x = F.relu(self.fc1(x))
        x = self.dropout3(x)
        x = self.fc2(x)
        return x
```

```python
batch_size = 64 # 批量大小
learning_rate = 1e-3 # 学习率
epochs = 5 # 训练轮数
np.random.seed(0)
torch.manual_seed(0)

# 批量生成器
trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)

model = CNN()
# 使用Adam优化器
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
# 使用交叉熵损失
criterion = F.cross_entropy

# 开始训练
for epoch in range(epochs):
    losses = 0
    accs = 0
    num = 0
    model.train() # 将模型设置为训练模式，开启dropout
    with tqdm(trainloader) as pbar:
        for data in pbar:
            images, labels = data
            outputs = model(images) # 获取输出
            loss = criterion(outputs, labels) # 计算损失
            # 优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            # 累积损失
            num += len(labels)
            losses += loss.detach().numpy() * len(labels)
            # 精确度
            accs += (torch.argmax(outputs, dim=-1) \
                == labels).sum().detach().numpy()
            pbar.set_postfix({
                'Epoch': epoch, 
                'Train loss': f'{losses / num:.3f}', 
                'Train acc': f'{accs / num:.3f}'
            })
    
    # 计算模型在测试集上的表现
    losses = 0
    accs = 0
    num = 0
    model.eval() # 将模型设置为评估模式，关闭dropout
    with tqdm(testloader) as pbar:
        for data in pbar:
            images, labels = data
            outputs = model(images)
            loss = criterion(outputs, labels)
            num += len(labels)
            losses += loss.detach().numpy() * len(labels)
            accs += (torch.argmax(outputs, dim=-1) \
                == labels).sum().detach().numpy()
            pbar.set_postfix({
                'Epoch': epoch, 
                'Test loss': f'{losses / num:.3f}', 
                'Test acc': f'{accs / num:.3f}'
            })
```

```python
# 该工具包中有AlexNet、VGG等多种训练好的CNN网络
from torchvision import models 
import copy

# 定义图像处理方法
transform = transforms.Resize([512, 512]) # 规整图像形状

def loadimg(path):  
    # 加载路径为path的图像，形状为H*W*C
    img = plt.imread(path)
    # 处理图像，注意重排维度使通道维在最前
    img = transform(torch.tensor(img).permute(2, 0, 1))
    # 展示图像
    plt.imshow(img.permute(1, 2, 0).numpy())
    plt.show()
    # 添加batch size维度
    img = img.unsqueeze(0).to(dtype=torch.float32)
    img /= 255 # 将其值从0-255的整数转换为0-1的浮点数
    return img

content_image_path = os.path.join('style_transfer', 'content', '04.jpg')
style_image_path = os.path.join('style_transfer', 'style.jpg')

# 加载内容图像
print('内容图像')
content_img = loadimg(content_image_path)
# 加载风格图像
print('风格图像') 
style_img = loadimg(style_image_path)
```

```text
内容图像
```

```text
风格图像
```

```python
# 内容损失
class ContentLoss(nn.Module):

    def __init__(self, target):
        # target为从目标图像中提取的内容特征
        super().__init__()
        # 我们不对target求梯度，因此将target从梯度的计算图中分离出来
        self.target = target.detach() 
        self.criterion = nn.MSELoss()

    def forward(self, x):
         # 利用MSE计算输入图像与目标内容图像之间的损失
        self.loss = self.criterion(x.clone(), self.target) 
        return x # 只计算损失，不改变输入

    def backward(self): 
        # 由于本模块只包含损失计算，不改变输入，因此要单独定义反向传播
        self.loss.backward(retain_graph=True)
        return self.loss


def gram(x):
    # 计算G矩阵
    batch_size, n, w, h = x.shape # n为卷积核数目，w和h为输出的宽和高
    f = x.view(batch_size * n, w * h) # 变换为二维
    g = f @ f.T / (batch_size * n * w * h) # 除以参数数目，进行归一化
    return g


# 风格损失
class StyleLoss(nn.Module):

    def __init__(self, target):
        # target为从目标图像中提取的风格特征
        # weight为设置的强度系数lambda
        super().__init__()
        self.target_gram = gram(target.detach()) # 目标的Gram矩阵
        self.criterion = nn.MSELoss()

    def forward(self, x):
        input_gram = gram(x.clone()) # 输入的Gram矩阵
        self.loss = self.criterion(input_gram, self.target_gram)
        return x

    def backward(self):
        self.loss.backward(retain_graph=True)
        return self.loss
```

```python
vgg16 = models.vgg16(weights=True).features # 导入预训练的VGG16网络

# 选定用于提取特征的卷积层，Conv_13对应着第5块的第3卷积层
content_layer = ['Conv_13']
# 下面这些层分别对应第1至5块的第1卷积层
style_layer = ['Conv_1', 'Conv_3', 'Conv_5', 'Conv_8', 'Conv_11']

content_losses = [] # 内容损失
style_losses = [] # 风格损失

model = nn.Sequential() # 储存新模型的层
vgg16 = copy.deepcopy(vgg16)
index = 1  # 计数卷积层

# 遍历 VGG16 的网络结构，选取需要的层
for layer in list(vgg16):
    if isinstance(layer, nn.Conv2d): # 如果是卷积层
        name = "Conv_" + str(index)
        model.append(layer)
        if name in content_layer:  
            # 如果当前层用于抽取内容特征，则添加内容损失
            target = model(content_img).clone() # 计算内容图像的特征
            content_loss = ContentLoss(target) # 内容损失模块
            model.append(content_loss)
            content_losses.append(content_loss)

        if name in style_layer:  
            # 如果当前层用于抽取风格特征，则添加风格损失
            target = model(style_img).clone()
            style_loss = StyleLoss(target) # 风格损失模块
            model.append(style_loss)  
            style_losses.append(style_loss) 

    if isinstance(layer, nn.ReLU): # 如果激活函数层
        model.append(layer)
        index += 1

    if isinstance(layer, nn.MaxPool2d): # 如果是池化层
        model.append(layer)

# 输出模型结构
print(model)
```

```text
Sequential(
  (0): Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (1): StyleLoss(
    (criterion): MSELoss()
  )
  (2): ReLU(inplace=True)
  (3): Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (4): ReLU(inplace=True)
  (5): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (6): Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (7): StyleLoss(
    (criterion): MSELoss()
  )
  (8): ReLU(inplace=True)
  (9): Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (10): ReLU(inplace=True)
  (11): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (12): Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (13): StyleLoss(
    (criterion): MSELoss()
  )
  (14): ReLU(inplace=True)
  (15): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (16): ReLU(inplace=True)
  (17): Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (18): ReLU(inplace=True)
  (19): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (20): Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (21): StyleLoss(
    (criterion): MSELoss()
  )
  (22): ReLU(inplace=True)
  (23): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (24): ReLU(inplace=True)
  (25): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (26): ReLU(inplace=True)
  (27): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
  (28): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (29): StyleLoss(
    (criterion): MSELoss()
  )
  (30): ReLU(inplace=True)
  (31): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (32): ReLU(inplace=True)
  (33): Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1))
  (34): ContentLoss(
    (criterion): MSELoss()
  )
  (35): ReLU(inplace=True)
  (36): MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False)
)
```

```python
epochs = 50
learning_rate = 0.05
lbd = 1e6 # 强度系数

input_img = content_img.clone() # 从内容图像开始迁移
param = nn.Parameter(input_img.data) # 将图像内容设置为可训练的参数
optimizer = torch.optim.Adam([param], lr=learning_rate) # 使用Adam优化器

for i in range(epochs):
    style_score = 0  # 本轮的风格损失
    content_score = 0  # 本轮的内容损失
    model(param) # 将输入通过模型，得到损失
    for cl in content_losses:  
        content_score += cl.backward()
    for sl in style_losses:  
        style_score += sl.backward()
    style_score *= lbd
    loss = content_score + style_score
    # 更新输入图像
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    # 每次对输入图像进行更新后
    # 图像中部分像素点会超出0-1的范围
    # 因此要对其进行剪切
    param.data.clamp_(0, 1) 

    if i % 10 == 0 or i == epochs - 1:
        print(f'训练轮数：{i},\t风格损失：{style_score.item():.4f},\t' \
            f'内容损失：{content_score.item():.4f}')
        plt.imshow(input_img[0].permute(1, 2, 0).numpy())
        plt.show()
```

```text
训练轮数：0,	风格损失：11691.9434,	内容损失：0.0000
```

```text
训练轮数：10,	风格损失：1227.6650,	内容损失：4.0906
```

```text
训练轮数：20,	风格损失：294.1203,	内容损失：4.5809
```

```text
训练轮数：30,	风格损失：149.5464,	内容损失：3.9374
```

```text
训练轮数：40,	风格损失：93.6983,	内容损失：3.6112
```

```text
训练轮数：49,	风格损失：62.7592,	内容损失：3.3849
```

<!-- course-full-migration:hands-on-ml:end -->

## 推荐学习资源

- [动手学深度学习：卷积神经网络（在线版）](https://zh.d2l.ai/chapter_convolutional-neural-networks/)
- [Stanford CS231n 计算机视觉与 CNN](https://cs231n.stanford.edu/)
- [ResNet 论文 (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385)
- [VGG 论文 (arXiv:1409.1556)](https://arxiv.org/abs/1409.1556)

## 关联技能点

→ `residual`、`norm`、`dl-rnn`、`transformer`、`pt-autograd`
