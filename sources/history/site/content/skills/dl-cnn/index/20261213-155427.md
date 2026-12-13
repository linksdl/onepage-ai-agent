+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "卷积神经网络"
skill_id = "dl-cnn"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [动手学深度学习：卷积神经网络（在线版）](https://zh.d2l.ai/chapter_convolutional-neural-networks/)
- [Stanford CS231n 计算机视觉与 CNN](https://cs231n.stanford.edu/)
- [ResNet 论文 (arXiv:1512.03385)](https://arxiv.org/abs/1512.03385)
- [VGG 论文 (arXiv:1409.1556)](https://arxiv.org/abs/1409.1556)

## 关联技能点

→ `residual`、`norm`、`dl-rnn`、`transformer`、`pt-autograd`
