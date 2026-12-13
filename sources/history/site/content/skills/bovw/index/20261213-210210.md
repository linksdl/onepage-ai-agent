+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视觉词袋图像分类"
skill_id = "bovw"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:02"
version = 3
description = "视觉词袋（BoVW）图像分类：SIFT 特征提取、KMeans 构建视觉词典、TF-IDF 量化直方图、空间金字塔匹配 SPM、SVM 分类，是从传统特征到深度分类的经典范式。含流程、公式、代码骨架与面试追问链。"
math = true
+++

# 视觉词袋图像分类（BoVW）

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`bovw`
## 技能概述

深度学习之前，图像分类的主流范式是**视觉词袋（Bag of Visual Words, BoVW）**——借用文本"词袋"思想：把图像的局部特征聚成"视觉单词"，一张图表示为这些单词的直方图，再喂给分类器。它把"图像"变成"固定长度的向量"，是 SIFT → 特征编码 → 分类 这条经典管线的代表，理解它就理解了深度分类出现前人们如何做图像表征。

```mermaid
flowchart LR
    A[图像集] --> B[SIFT 提取局部特征]
    B --> C[KMeans 聚类得视觉词典<br/>K 个聚类中心=视觉单词]
    C --> D[每张图: 特征量化到最近单词<br/>统计词频直方图 TF-IDF]
    D --> E[空间金字塔 SPM<br/>分块统计保留空间信息]
    E --> F[SVM 分类 → top-1 错误率]
```
## 一、完整流程

1. **特征提取**：对每张图提 SIFT（或 ORB/HOG）描述子。为保持类别平衡，按类别样本数最少的那类为基准，每类取相同数量的特征参与后续聚类（避免大类主导词典）。
2. **构建视觉词典**：把所有训练图的描述子汇总，用 **KMeans** 聚成 $K$ 个簇（典型 $K=200\sim1000$），每个聚类中心就是一个**视觉单词（visual word）**。
3. **特征编码（量化）**：每张图的每个局部特征映射到最近的视觉单词，统计直方图——得到"这张图里各视觉单词出现多少次"。可进一步用 **TF-IDF** 加权（罕见单词权重更高），抑制高频无区分度单词。
4. **空间金字塔匹配（SPM）**：直接词袋**丢失空间位置**。SPM 把图像按 $1\times1$、$2\times2$、$4\times4$ 分层分块，每块各自统计直方图并按层加权（细粒度层权重更高）拼接，于是既保留全局词频又保留粗略空间布局。
5. **分类**：用直方图训练 **SVM**（常用 RBF 核的非线性映射），测试集算 top-1 错误率。
## 二、关键公式

- **TF-IDF 加权**：$w_{ij}=\mathrm{tf}_{ij}\cdot\mathrm{idf}_i$，$\mathrm{idf}_i=\log\frac{N}{n_i}$（$N$ 图像总数、$n_i$ 含第 $i$ 个单词的图像数）。
- **SPM 匹配核**：两层金字塔的交集核 $K(p,q)=\sum_{l}\omega_l\sum_{c}\min(h_p^{l,c},h_q^{l,c})$，其中 $\omega_l$ 为层权重（如底层 $1/4$、高层 $3/4$）。
- **BoVW 与词袋类比**：视觉单词 ↔ 词，SIFT 描述子 ↔ 词向量，直方图 ↔ 词频向量，KMeans 词典 ↔ 词汇表。
## 三、优缺点与向深度的过渡

- **优点**：尺度/旋转不变（继承 SIFT）、对训练数据量要求低、可解释。
- **缺点**：量化丢失信息（硬分配到最近中心）、词典大小需手调、完全依赖手工特征、SPM 空间信息很粗。
- **向深度过渡**：BoVW 的"特征编码+池化"思想被 **VLAD/Fisher Vector** 改进（软量化、残差编码），再往后 CNN 把特征提取与编码端到端学习，ResNet 等成为新范式（见 `vit`、`cv-feature`）。动手学计算机视觉第10章同时给出了 ResNet34 从零实现作为对照。
## 代码骨架

```python
# 1) 视觉词典：KMeans 聚类 SIFT 描述子
descriptors = np.vstack(all_sift_descs)          # (N, 128)
_, _, centers = cv2.kmeans(descriptors.astype(np.float32), K, None,
                           criteria, 10, cv2.KMEANS_PP_CENTERS)   # centers = K 个视觉单词

# 2) 编码：特征量化到最近单词 → 直方图
def bow_hist(desc, centers):
    hist = np.zeros(len(centers))
    for d in desc:
        word = np.argmin(np.linalg.norm(centers - d, axis=1))
        hist[word] += 1
    return hist

# 3) SPM：分层分块统计（示意：1x1 + 2x2）
def spm_feat(desc, centers, kp, img_shape):
    h, w = img_shape
    feat = []
    for level, grid in [(0, 1), (1, 2)]:
        for gy in range(grid):
            for gx in range(grid):
                cell = [d for d, p in zip(desc, kp)
                        if gx*w//grid <= p[0] < (gx+1)*w//grid
                        and gy*h//grid <= p[1] < (gy+1)*h//grid]
                feat.extend(bow_hist(cell, centers) if cell else np.zeros(len(centers)))
    return np.array(feat)

# 4) SVM 分类
clf = svm.SVC(kernel='rbf')
clf.fit(train_feats, train_labels)
top1 = (clf.predict(test_feats) == test_labels).mean()
```
## 面试追问链

1. **Q：BoVW 为什么叫"词袋"？** → 类比文本词袋：把图像局部特征聚成"视觉单词"，一张图表示成单词直方图，忽略顺序/位置（SPM 才补回粗略空间）。
2. **Q：为什么用 SIFT 而不是原始像素做特征？** → SIFT 有尺度/旋转/部分光照不变性，描述子稳定可匹配；原始像素易受变换影响、维度高。
3. **Q：视觉词典大小 K 怎么选？** → 太小区分度不够（单词太泛），太大稀疏且需更多数据；一般 $200\sim1000$，靠验证集调。
4. **Q：BoVW 最大缺陷是什么？SPM 怎么补？** → 词袋丢空间信息；SPM 分层分块各自统计直方图，保留粗粒度空间布局。
5. **Q：TF-IDF 在 BoVW 里起什么作用？** → 抑制在大量图像都出现的"常见视觉单词"（如背景纹理），提升罕见但有区分度的单词权重。
6. **Q：BoVW 与 VLAD/Fisher Vector 的区别？** → BoVW 硬量化只计词频；VLAD 累加每个特征到词中心的残差、保留更多编码信息；Fisher Vector 建模高斯混合的参数梯度，表达更强。
## 公开资源

## 关联技能点

→ `cv-feature`、`cv-seg`、`vit`、`ml-cluster`、`ml-svm`


<!-- course-full-migration:hcv:lesson10:start -->

## 动手学计算机视觉 · 第10章 图像分类

接下来，我们将动手编写实现基于视觉词袋模型的图像分类算法。我们先导入必要的库，并导入Caltech-101数据集。

```python
from PIL import Image
import cv2
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.kernel_approximation import AdditiveChi2Sampler
import random
import math
from imutils import paths
```

```python
# 图像数据
data = []
# 图像对应的标签
labels = []
# 储存标签信息的临时变量
labels_tep = []
# 数据集的地址
# 请读者自行下载数据集，并将数据集放在代码的同级目录下
image_paths = list(paths.list_images('./caltech-101'))

for image_path in image_paths:
    # 获取图像类别
    label = image_path.split(os.path.sep)[-2]
    # 读取每个类别的图像
    image = cv2.imread(image_path)
    # 将图像通道从BGR转换为RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # 统一输入图像的尺寸
    image = cv2.resize(image, (200,200), interpolation=cv2.INTER_AREA)
    data.append(image)
    labels_tep.append(label)

name2label = {}
tep = {}
for idx, name in enumerate(labels_tep):
    tep[name] = idx
for idx, name in enumerate(tep):
    name2label[name] = idx
for idx, image_path in enumerate(image_paths):
    labels.append(name2label[image_path.split(os.path.sep)[-2]])

data = np.array(data)
labels = np.array(labels)
```

我们接着对数据集进行训练集验证集和测试集的划分。

```python
(x_train, X, y_train, Y) = train_test_split(data, labels, 
        test_size=0.4, stratify=labels, random_state=42)
(x_val, x_test, y_val, y_test) = train_test_split(X, Y, 
        test_size=0.5, random_state=42)
print(f"x_train examples: {x_train.shape}\n\
      x_test examples: {x_test.shape}\n\
        x_val examples: {x_val.shape}")
```

我们先进行视觉词典的构建。为了得到视觉词典，首先需要对输入图像的表征进行提取，这里使用SIFT对图像进行处理。

```python
# 构建一个词典，储存每一个类别的sift信息
vec_dict = {i:{'kp':[], 'des':{}} for i in range(102)}

sift = cv2.SIFT_create()
for i in range(x_train.shape[0]):
    # 对图像正则化
    tep = cv2.normalize(x_train[i], None, 0, 255, 
                        cv2.NORM_MINMAX).astype('uint8')
    # 计算图像的SIFT特征
    kp_vector, des_vector = sift.detectAndCompute(tep, None)
    # 特征点和描述符信息储存进词典中
    vec_dict[y_train[i]]['kp'] += list(kp_vector)
    for k in range(len(kp_vector)):
        # des使用kp_vector将其一一对应
        vec_dict[y_train[i]]['des'][kp_vector[k]] = des_vector[k]
```

接着，为了保持类别之间的平衡，为每个类别选取相同个数的特征用于之后的聚类。先统计每个类别的SIFT图像特征个数，找到拥有最少特征个数的类别，然后以该类别的特征个数为标准个数，从每个类别的特征中筛选出标准个数的特征进行后续的聚类任务。

```python
# 设置最少特征点的数目
bneck_value = float("inf")

# 确定bneck_value的数值
for i in range(102):
    if len(vec_dict[i]['kp']) < bneck_value:
        bneck_value = len(vec_dict[i]['kp'])

# 按照每一个SIFT特征点的响应值对特征进行降序排序
for i in range(102):
    kp_list = vec_dict[i]['kp'] = sorted((vec_dict[i]['kp']), 
                                         key=lambda x: x.response, 
                                         reverse=True)
    
    
        
# 为每个类别选择同样多的特征点用于聚类。特征点个数bneck_value
vec_list=[]
for i in range(bneck_value):
    vec_list.append(vec_dict[0]['des'][vec_dict[0]['kp'][i]])

for i in range(1, 102):
    for j in range(bneck_value):
        vec_list.append(vec_dict[i]['des'][vec_dict[i]['kp'][j]])

vec_list = np.float64(vec_list)
```

然后，使用$k$-means聚类算法将这些特征进行聚类，得到的聚类中心组成视觉词典。这里，将聚类中心个数设置为200。

```python
from sklearn.cluster import KMeans
N_clusters = 200
kmeans = KMeans(n_clusters=N_clusters, random_state=0).fit(vec_list)
```

我们引入空间金字塔匹配算法提升词袋模型的表征能力。

```python
def extract_SIFT(img):
    sift = cv2.SIFT_create()
    descriptors = []
    for disft_step_size in DSIFT_STEP_SIZE:
        keypoints = [cv2.KeyPoint(x, y, disft_step_size)
                for y in range(0, img.shape[0], disft_step_size)
                    for x in range(0, img.shape[1], disft_step_size)]

        descriptors.append(sift.compute(img, keypoints)[1])
    
    return np.concatenate(descriptors, axis=0).astype('float64')

# 获取图像的SPM特征
def getImageFeaturesSPM(L, img, kmeans, k):
    W = img.shape[1]
    H = img.shape[0]   
    h = []
    for l in range(L+1):
        w_step = math.floor(W/(2**l))
        h_step = math.floor(H/(2**l))
        x, y = 0, 0
        for _ in range(2**l):
            x = 0
            for __ in range(2**l):
                desc = extract_SIFT(img[y:y+h_step, x:x+w_step])                
                predict = kmeans.predict(desc)
                histo = np.bincount(predict, 
                        minlength=k).reshape(1,-1).ravel()
                weight = 2**(l-L)
                h.append(weight*histo)
                x = x + w_step
            y = y + h_step
            
    hist = np.array(h).ravel()
    hist /= np.sum(hist)
    return hist
```

分别使用SPM提取训练集和测试集图像的特征。

```python
# SPM 的一些超参数
pyramid_level = 2
DSIFT_STEP_SIZE = [4, 8]

hist_vector = []
for i in range(x_train.shape[0]):
    tep = cv2.normalize(x_train[i], None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    # 提取图像的SPM特征
    hist_SPM = getImageFeaturesSPM(pyramid_level, tep, kmeans, N_clusters)
    # 将提取的特征加入直方图中
    hist_vector.append(hist_SPM)
hist_vector = np.array(hist_vector)
```

```python
hist_test_vector = []
for i in range(x_test.shape[0]):
    tep = cv2.normalize(x_test[i], None, 0, 255, cv2.NORM_MINMAX).astype('uint8')
    hist_SPM = getImageFeaturesSPM(pyramid_level, tep, kmeans, N_clusters)
    hist_test_vector.append(hist_SPM)
hist_test_vector = np.array(hist_test_vector)
```

最后，训练一个SVM分类器，进行图像分类。

```python
from sklearn import svm

# transform使用一种特征映射的方法
transformer = AdditiveChi2Sampler()
transformer = transformer.fit(np.concatenate(
    [hist_vector, hist_test_vector], axis=0)
                             )

# 构建SVM分类器
classifier = svm.LinearSVC()
# 将训练的直方图进行特征映射
hist_vector = transformer.transform(hist_vector)

# 对数据进行拟合
classifier.fit(hist_vector, y_train)
```

最后，在测试集上对分类器进行评估，并计算 top-1 错误率。

```python
# 将测试的直方图进行特征映射
hist_test_vector = transformer.transform(hist_test_vector)

# 计算分类 top-1 错误率
top1_error = classifier.predict(hist_test_vector) - y_test
tep = len(top1_error[top1_error!=0])
print('top-1 error: ', tep/len(y_test))
```

为了更深入的了解ResNet，我们先动手编写ResNet34网络。

```python
import torch as t
from torch import nn
from torch.nn import functional as F

# 残差结构
class ResidualBlock(nn.Module):
    
    # 深度学习中的图像和利用模型提取的特征图往往有很多通道（channel）
    # 比如RGB图像的通道为3，即R通道、B通道与G通道
    def __init__(self, inchannel, outchannel, stride=1, shortcut=None):
        super(ResidualBlock, self).__init__()
        # 观察图 10-6，不难发现残差结构可大致分为左右两部分
        # 左边是一系列的网络层级，右边是一个跳跃连接
        # 定义左边
        self.left = nn.Sequential(
            # 对应图 10-6 中第一个权重层
            nn.Conv2d(inchannel, outchannel, 3, stride, 1, bias=False),
            nn.BatchNorm2d(outchannel),
            
            # 对应图 10-6 中的 RELU
            nn.ReLU(inplace=True),
            
            # 对应图 10-6 中第二个权重层
            nn.Conv2d(outchannel, outchannel, 3, 1, 1, bias=False),
            nn.BatchNorm2d(outchannel))
        
        # 定义右边
        self.right = shortcut
        
    # forward()函数在网络结构中起到举足轻重的作用，它决定着网络如何对数据进行传播
    def forward(self, x):
        out = self.left(x)
        # 构建残差结构
        residual = x if self.right is None else self.right(x)
        out += residual
        
        return F.relu(out)

# 在这一模块中，将实现 ResNet34，其对应的结构可查看图 10-7
class ResNet(nn.Module):
    def __init__(self, num_classes=102):
        super(ResNet, self).__init__()
        # 前几层图像转换
        self.pre = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, 2, 1),
        )

        # 重复的网络层分别有3、4、6、3个残差块
        self.layer1 = self._make_layer(64, 128, 3)
        self.layer2 = self._make_layer(128, 256, 4, stride=2)
        self.layer3 = self._make_layer(256, 512, 6, stride=2)
        self.layer4 = self._make_layer(512, 512, 3, stride=2)

        # 分类用的全连接层，将一个多通道的特征图映射到一个维度为类别数目的向量
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, inchannel, outchannel, block_num, stride=1):
        # 定义shortcut连接
        shortcut = nn.Sequential(
            nn.Conv2d(inchannel, outchannel, 1, stride, bias=False),
            nn.BatchNorm2d(outchannel))

        layers = []
        
        # 给当前网络层级添加残差块
        layers.append(ResidualBlock(inchannel, outchannel, 
                                    stride, shortcut))

        for i in range(1, block_num):
            layers.append(ResidualBlock(outchannel, outchannel))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.pre(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = F.avg_pool2d(x, 7)
        x = x.view(x.size(0), -1)

        return self.fc(x)
```

可以使用nn.Covn2d()函数实现卷积操作，该函数定义如下：

```python
nn.Conv2d(in_channels,          # 输入的通道数
          out_channels,         # 输出的通道数
          kernel_size,          # 卷积核的大小
          stride=1,             # 卷积核移动的步长
          padding=0,            # 卷积核补零的层数
          )
```

接下来，我们将动手编写完成基于Resnet34的图像分类任务。首先，先导入必要的库。

```python
import torch.optim as optim
import torch
import torch.optim
import torch.utils.data as Data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
import torchvision.models
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
```

我们对数据进行增强。

```python
# 定义训练图像增强（变换）的方法
train_transform = transforms.Compose(
    [transforms.ToPILImage(),
     # transforms.Resize((224, 224)),
     transforms.ToTensor(),
     transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])])

# 定义训练图像增强（变换）的方法
val_transform = transforms.Compose(
    [transforms.ToPILImage(),
     # transforms.Resize((224, 224)),
     transforms.ToTensor(),
     transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                          std=[0.229, 0.224, 0.225])])
```

接着，把Caltech-101数据集封装成类，并生成训练集类、验证集类以及测试集类。

```python
# 数据集
class ImageDataset(Dataset):
    def __init__(self, images, labels=None, transforms=None):
        self.X = images
        self.y = labels
        self.transforms = transforms

    def __len__(self):
        return (len(self.X))
    
    # 用于深度学习训练构建的数据类中，__getitem__()函数非常重要
    # __getitem__()决定着数据如何传入模型
    # 在下面的代码中，可以发现，当transforms非空时:
    # 数据将先经过transforms进行数据增强，再返回进行后续操作
    def __getitem__(self, i):
        data = self.X[i][:]

        if self.transforms:
            data = self.transforms(data)

        if self.y is not None:
            return (data, self.y[i])
        else:
            return data

# 生成不同的类用于训练、验证以及测试
train_data = ImageDataset(x_train, y_train, train_transform)
val_data = ImageDataset(x_val, y_val, val_transform)
test_data = ImageDataset(x_test, y_test, val_transform)
```

```python
BATCH_SIZE = 2048

trainloader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
valloader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=True)
testloader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)
```

接下来，我们开始加载ResNet34模型。这里将直接调用已经封装好的库。

```python
# 根据当前设备选择使用CPU或者GPU训练
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载ImageNet预训练的模型
model = torchvision.models.resnet34(pretrained='imagenet')
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 102)
model.to(device)

# 多张GPU并行训练
model = nn.DataParallel(model)
```

继续定义训练时需要用到的优化器和损失函数：

```python
# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=1e-4)
# 定义损失函数
criterion = nn.CrossEntropyLoss()
```

接下来，编写训练模型、验证模型以及测试模型top-1错误率的函数。

```python
# 定义训练函数
def fit(model, dataloader):

    model.train()
    
    # 初始化模型损失以及模型 top-1 错误率
    running_loss = 0.0
    running_top1_error = 0
    
    # 开始迭代
    for i, data in enumerate(dataloader):
        
        # 准备好训练的图像和标签，每次传入的数据量为batch_size
        x, y = data[0].to(device), data[1].to(device)
        # 需要在开始进行反向传播之前将梯度设置为零
        # 因为PyTorch会在随后的反向传递中累积梯度
        optimizer.zero_grad()
        
        # 将数据传入模型中，获得输出的预测标签
        outputs = model(x)
        
        # 将预测标签与真实标签计算损失
        loss = criterion(outputs, y)
        
        # 记录当前损失
        running_loss += loss.item()
        
        # 记录当前 top-1 错误率
        _, preds = torch.max(outputs.data, 1)
        running_top1_error += torch.sum(preds != y)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        

    loss = running_loss / len(dataloader.dataset)
    top1_error = running_top1_error / len(dataloader.dataset)

    print(f"Train Loss: {loss:.4f}, Train Top-1 Error: {top1_error:.4f}")

    return loss, top1_error
```

```python
# 定义验证函数，可以通过验证集对模型的参数进行调整
def validate(model, dataloader):

    model.eval()
    
    # 初始化模型损失以及模型 top-1 错误率
    running_loss = 0.0
    running_top1_error = 0
    with torch.no_grad():
        for i, data in enumerate(dataloader):
            # 流程同训练
            x, y = data[0].to(device), data[1].to(device)
            outputs = model(x)
            loss = criterion(outputs, y)

            running_loss += loss.item()
            _, preds = torch.max(outputs.data, 1)
            running_top1_error += torch.sum(preds != y)
            
        loss = running_loss / len(dataloader.dataset)
        top1_error = running_top1_error / len(dataloader.dataset)
        print(f'Val Loss: {loss:.4f}, Val Top-1 Error: {top1_error:.4f}')

        return loss, top1_error
```

```python
# 定义测试函数，评估模型的效果
def test(model, dataloader):
    error = 0
    total = 0
    with torch.no_grad():
        for data in dataloader:
            x, y = data[0].to(device), data[1].to(device)
            outputs = model(x)
            _, predicted = torch.max(outputs.data, 1)
            total += y.size(0)
            error += torch.sum(predicted != y)
    return error, total
```

开始训练模型。

```python
# 开始对模型进行训练

# 设定迭代的轮次
epochs = 25
# 设定训练以及验证的损失与 top-1 错误率
train_loss , train_top1_error = [], []
val_loss , val_top1_error = [], []

print(f"Training on {len(train_data)} examples, \
      validating on {len(val_data)} examples...")

# 开始迭代
for epoch in range(epochs):
    # 输出迭代信息
    print(f"\nEpoch {epoch+1} of {epochs}")
    train_epoch_loss, train_epoch_top1_error = fit(model, trainloader)
    val_epoch_loss, val_epoch_top1_error = validate(model, valloader)
    train_loss.append(train_epoch_loss)
    train_top1_error.append(train_epoch_top1_error.cpu())
    val_loss.append(val_epoch_loss)
    val_top1_error.append(val_epoch_top1_error.cpu())
    
# 可以保存训练的模型
# torch.save(model.state_dict(), model.pth")
```

绘制并观察 top-1 错误率和损失曲线。

```python
# 绘制 top-1 错误率曲线
plt.figure(figsize=(10, 7))
# 训练集的top-1 错误率曲线
plt.plot(train_top1_error, color='green', label='train top-1 error')
# 验证集top-1 错误率曲线
plt.plot(val_top1_error, color='blue', label='validataion top-1 error')
plt.xlabel('迭代次数')
plt.ylabel('top-1 错误率')
plt.legend()

# 绘制损失函数曲线
plt.figure(figsize=(10, 7))
plt.plot(train_loss, color='orange', label='train loss')
plt.plot(val_loss, color='red', label='validataion loss')
plt.xlabel('迭代次数')
plt.ylabel('损失函数')
plt.legend()
```

最后，对模型的 top-1 错误率进行评估。

```python
error, total = test(model, testloader)
print('Top-1 error of the network on test images: %0.3f %%' \
      % (100 * (error / total)))
```

<!-- course-full-migration:hcv:lesson10:end -->
