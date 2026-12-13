+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图像分类与经典网络"
skill_id = "image-cls"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "图像分类与经典网络：分类流程、Softmax 交叉熵、从 AlexNet 到 ResNet 的经典骨干网络及训练代码。"
math = true
+++

# 图像分类与经典网络

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`image-cls`

## 概念

图像分类是把一张图片映射到某个类别的任务，是卷积神经网络最基础的应用。骨干网络（backbone）由卷积层、池化层、归一化层和激活函数堆叠而成，提取特征后接全连接层输出各类别的得分。

```mermaid
flowchart LR
    I[输入图像<br/>缩放、归一化、数据增强] --> C[卷积与池化堆叠<br/>逐层提取特征]
    C --> G[全局平均池化]
    G --> F[全连接层<br/>输出各类别得分]
    F --> S[Softmax<br/>得到类别概率]
    S --> L[交叉熵损失<br/>反向传播更新参数]
```

## Softmax 与交叉熵

模型输出 $K$ 个类别的得分 $z_1,\dots,z_K$，Softmax 把它转成概率：

$$
p_k=\frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}
$$

多分类交叉熵损失为：

$$
\mathcal{L}=-\sum_{k=1}^{K} y_k \log p_k
$$

其中 $y_k$ 是独热标签。

## 经典网络

| 网络 | 关键设计 | 解决的问题 |
|---|---|---|
| LeNet-5 | 卷积、池化、全连接 | 最早的卷积网络之一，用于手写数字识别 |
| AlexNet | ReLU 激活、Dropout、GPU 训练、数据增强 | 推动深度学习用于大规模图像分类 |
| VGG | 堆叠 $3\times3$ 小卷积 | 用深度增加非线性，结构规整 |
| GoogLeNet（Inception） | 多尺度并行卷积、$1\times1$ 卷积降维 | 在控制计算量的前提下加宽 |
| ResNet | 残差连接 | 网络加深后训练误差不降反升的退化问题 |
| MobileNet | 深度可分离卷积 | 面向移动端的轻量化 |

## 残差连接

ResNet 让网络学习残差映射 $F(x)=H(x)-x$，模块输出为：

$$
y=F\left(x,\{W_i\}\right)+x
$$

恒等映射可以经跨层捷径直接传播，深层网络因此更容易优化。

## 代码：用 ResNet18 训练分类器

```python
import torch, torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
train_set = datasets.ImageFolder("data/train", transform)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=4)

model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
model.fc = nn.Linear(model.fc.in_features, len(train_set.classes))
model = model.cuda()

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

model.train()
for x, y in train_loader:
    x, y = x.cuda(), y.cuda()
    optimizer.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    optimizer.step()
```

## 参考来源

- [Deep Residual Learning for Image Recognition（arXiv 1512.03385）](https://arxiv.org/abs/1512.03385)
