+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图像分割"
skill_id = "cv-seg"
level = "基础"
status = "learning"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 16
description = "图像分割：传统方法（KMeans 聚类分割、归一化图切割 N-cut）与深度学习方法（语义/实例/全景分割、转置卷积、FCN、U-Net），延伸到 Mask R-CNN、DeepLab 与 Segment Anything(SAM)。以动手学计算机视觉/深度学习分割章节为主体，含公式、图、代码与面试追问链。"
math = true
+++

# 图像分割

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`cv-seg`

## 技能概述

图像分割把分类从"整张图"细化到"每个像素"——输出一张与原图同尺寸的**像素级标签图**。三类任务：**语义分割**（同类的所有实例共用一个标签，如所有"人"都标成同一类）、**实例分割**（同类不同实例也分开，Mask R-CNN）、**全景分割**（语义+实例合一）。动手学深度学习用转置卷积 + FCN 搭出语义分割的完整实现。

```mermaid
flowchart TD
    A[输入图像] --> B[编码器 CNN<br/>下采样提特征]
    B --> C[低分辨率特征图]
    C --> D[转置卷积/上采样<br/>恢复空间尺寸]
    D --> E[解码器]
    B -.跳连 skip connection.-> E
    E --> F[逐像素分类]
    F --> G[分割掩膜<br/>每像素一个类别]
    H[语义分割 同类共用标签] -.-> G
    I[实例分割 区分每个物体] -.-> G
    J[全景分割 两者结合] -.-> G
```

## 传统图像分割（动手学计算机视觉第9章）

深度学习之前，分割靠**聚类**与**图论**，无需标注：

- **KMeans 聚类分割**：把每个像素的 RGB 当特征向量做 KMeans，同类像素赋同一色。加入 $(x,y)$ 坐标并加权，可让空间相邻像素更倾向同类（避免颜色相同但位置分散的像素被聚到一起）。K 越大分割越细，但过大过拟合噪声。
- **归一化图切割（Normalized Cut / N-cut）**：把图像建成图——像素/超像素为节点，相邻且颜色相近的边权大；目标是找一条割把图分成两部分，使**跨割边权之和最小**，并用各自组内边权归一化以避免切出孤立小点。数学上转化为求归一化拉普拉斯矩阵 $L=I-D^{-1/2}WD^{-1/2}$ 的**第二小特征值对应的特征向量**（Fiedler 向量），据此二分类，递归可多分割。相比 KMeans，N-cut 利用全局结构、能分割非凸形状，但计算量大（需求特征分解）。

> 面试点：KMeans 分割只看像素特征、忽略空间结构；N-cut 用图建模兼顾颜色相似与空间连通，但要解特征向量，复杂度高。

## 转置卷积（Transposed Convolution）

普通卷积下采样（缩小空间尺寸），**转置卷积**做上采样（放大尺寸）：把输入元素"散布"到输出的多个位置。它可视为普通卷积的逆方向操作——数学上对应卷积矩阵转置的乘法。输出尺寸关系是普通卷积的反向：输入 $n$、核 $k$、填充 $p$、步幅 $s$，输出约 $(n-1)s-2p+k$。转置卷积的参数可学习，比固定插值更灵活，是 FCN/生成模型/GAN 上采样的标准组件。

## FCN（全卷积网络）

FCN 是语义分割的开创性工作：把分类 CNN 的全连接层换成卷积层，使网络能接受任意尺寸输入、输出空间密集的像素级预测。关键做法是**去掉全连接 → 1×1 卷积分类 → 转置卷积上采样回原尺寸**，并用**跳连（skip connection）**融合浅层高分辨率细节与深层强语义，改善边界精度。

## U-Net（延伸）

U-Net 是编码器-解码器对称结构（形如 U）：编码器逐层下采样提取语义，解码器逐层上采样恢复定位，对应层用跳连拼接。它在医学图像分割上极成功，也广泛用于扩散模型的去噪骨干。

## 现代方法（延伸）

- **DeepLab / ASPP**：空洞卷积扩大感受野，多尺度空洞池化捕获多尺度上下文。
- **Mask R-CNN**：在 Faster R-CNN 上加 mask 分支，做实例分割（见 `cv-det`）。
- **SAM（Segment Anything）**：可提示的基础分割模型，零样本泛化强，任意点/框提示即可分割。

## 代码

```python
import torch.nn as nn

# 转置卷积上采样
up = nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=4, stride=2, padding=1)
x = torch.randn(1, 64, 16, 16)
print(up(x).shape)                     # (1, 32, 32, 32) 尺寸翻倍

# 极简 FCN 式分割头
class SegHead(nn.Module):
    def __init__(self, n_classes=21):
        super().__init__()
        self.conv = nn.Conv2d(512, n_classes, kernel_size=1)   # 逐像素分类
        self.up = nn.ConvTranspose2d(n_classes, n_classes, 16, 16, 0)
    def forward(self, feat):
        return self.up(self.conv(feat))                        # 上采样到原图尺寸
```

## 面试追问链

- **Q：语义/实例/全景分割区别？** → 语义同类共用标签；实例区分每个物体；全景是两者统一。
- **Q：转置卷积和插值上采样区别？** → 转置卷积可学习、更灵活；双线性插值固定无参数但更省。
- **Q：FCN 为什么能接受任意尺寸输入？** → 全卷积、无全连接层，输出随输入尺寸缩放。
- **Q：为什么需要跳连（U-Net）？** → 深层语义强但位置粗，浅层细节精；跳连融合两者，分割边界更准。
- **Q：语义分割和检测区别？** → 检测输出框+类别（粗粒度定位），分割输出每个像素的类别（精细到像素）。
- **Q：KMeans 分割和归一化图切割区别？** → KMeans 只按像素特征聚类、忽略空间连通；N-cut 建图兼顾颜色相似与空间相邻，能分割非凸形状，但需特征分解、计算量大。
- **Q：Normalized Cut 为什么归一化？** → 不归一化会倾向切出孤立小点（割的绝对边权小）；除以各组组内边权后，衡量相对割的比例，分割更均衡。
- **Q：FCN 为什么用转置卷积？** → 需要把低分辨率特征图上采样回原图尺寸做逐像素预测。
- **Q：SAM 的意义？** → 大规模预训练的通用分割模型，支持点/框提示，零样本泛化到各类分割任务。

<!-- course-full-migration:hcv:lesson9:start -->

## 动手学计算机视觉 · 第9章 图像分割

我们来编写$k$均值算法，并利用RGB值对图像进行分割。先导入一张图像。

```python
from sklearn.cluster import KMeans
from matplotlib.image import imread
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 输入一张图像，图像来源于参考文献[5]
image = imread('segmentation.jpeg')[:,:,:3]
# 将RGB值统一到0-1内
if np.max(image)>1:
    image = image / 255

X = image.reshape(-1, image.shape[2])
```

```python
# 利用k-means算法进行聚类
segmented_imgs = []

# 设定聚类中心个数
n_cluster= 4
kmeans = KMeans(n_clusters=n_cluster, random_state=42).fit(X)
print(np.unique(kmeans.labels_))
```

```python
# 为每一个类别赋予一个对应的颜色，用于展示
def decode_segmap(label_mask, plot=False):
    label_colours = np.asarray([[79, 103, 67], [143, 146, 126], 
                                [129, 94, 64], [52, 53, 55],
                                [96, 84, 70], [164, 149, 129]])
    r = label_mask.copy()
    g = label_mask.copy()
    b = label_mask.copy()
    # 为每个类别赋予对应的R、G、B值
    for ll in range(0, 6):
        r[label_mask == ll] = label_colours[ll, 0]
        g[label_mask == ll] = label_colours[ll, 1]
        b[label_mask == ll] = label_colours[ll, 2]

    rgb = np.zeros((label_mask.shape[0], label_mask.shape[1], 3))
    rgb[:, :, 0] = r
    rgb[:, :, 1] = g
    rgb[:, :, 2] = b

    return rgb

# 获得预测的标签
segmented_img = kmeans.cluster_centers_[kmeans.labels_]
segmented_imgs = decode_segmap(kmeans.labels_.reshape(
                        image.shape[0],image.shape[1]))

# 展示结果
plt.imshow(image[:,:,:3])
plt.title('Original image')
plt.axis('off')
plt.show()

plt.imshow(segmented_imgs.astype(np.uint8))
plt.title('{} center'.format(n_cluster))
plt.axis('off')
plt.show()
```

再次动手尝试图像分割，并比较设置不同个数的聚类中心对图像分割的影响。

```python
image = imread('segmentation.jpeg')[:,:,:3]
# 将RGB值统一到0-255内
if np.max(image)>1:
    image = image / 255
    

sp = image.shape
# 增加xy坐标的信息
# 设定一个权重，对坐标信息加权
weight = 2
y = weight * np.array([[i for i in range(sp[1])] 
                       for j in range(sp[0])]) / sp[0] / sp[1]
x = weight * np.array([[j for i in range(sp[1])] 
                       for j in range(sp[0])])/ sp[0] / sp[1]
image = np.append(image, x.reshape(sp[0], sp[1], 1), axis=2)
image = np.append(image, y.reshape(sp[0], sp[1], 1), axis=2)

X = image.reshape(-1, image.shape[2])
segmented_imgs = []

# 将 K 分别设置为6、5、4、3、2
n_colors = (6, 5, 4, 3, 2)
for n_cluster in n_colors:
    kmeans = KMeans(n_clusters=n_cluster, random_state=42).fit(X)
    segmented_img = kmeans.cluster_centers_[kmeans.labels_]
    segmented_imgs.append(decode_segmap(
        kmeans.labels_.reshape(image.shape[0],
                               image.shape[1])).astype(np.uint8))

# 展示结果
plt.figure(figsize=(12,8))
plt.subplot(231)
plt.imshow(image[:,:,:3])
plt.title('Original image')
plt.axis('off')

for idx,n_clusters in enumerate(n_colors):
    plt.subplot(232+idx)
    plt.imshow(segmented_imgs[idx])
    plt.title('{} center'.format(n_clusters))
    plt.axis('off')
```

接下来，我们将动手编程实现归一化图切割算法。

```python
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt

sample_img = cv2.imread('segmentation.jpeg', cv2.IMREAD_GRAYSCALE).astype(
                                                np.float32) / 255
plt.imshow(sample_img, cmap='gray')
```

我们接着编写权重矩阵。

```python
def cal_dist_weighted_matrix(size, r, sig_X):
    h, w = size
    X_matrix = np.zeros((h*w, h*w))
    for i in range(h*w):
        for j in range(h*w):
            i_row, i_col = i // w, i % w
            j_row, j_col = j // w, j % w
            dist = np.power(i_row - j_row, 2) + \
                np.power(i_col - j_col, 2)
            
            if np.sqrt(dist) < r:    
                X_matrix[i, j] = np.exp(-dist / sig_X)
    return X_matrix
    
    
def set_weighted_matrix(img, sig_I=0.01, sig_X=5, r=10):
    vec_img = img.flatten()
    F_matrix = np.power(vec_img[None, :] - vec_img[:, None], 2)
    F_matrix /= sig_I
    F_matrix = np.exp(-F_matrix)
    
    X_matrix = cal_dist_weighted_matrix(img.shape, r, sig_X)
    return F_matrix * X_matrix

weighted_matrix = set_weighted_matrix(sample_img)

weighted_matrix
```

接着求解每一个特征值对应的特征向量。

```python
from scipy import sparse
from scipy.sparse.linalg import eigs, svds
import skimage

def n_cuts(W, image):
    n = W.shape[0]
    s_D = sparse.csr_matrix((n, n))
    d_i = W.sum(axis=0)
    for i in range(n):
        s_D[i, i] = d_i[i]
    s_W = sparse.csr_matrix(W)
    # print(s_W.shape)
    s_D_nhalf = np.sqrt(s_D).power(-1)
    # print(s_D.shape)

    L = s_D_nhalf @ (s_D - s_W) @ s_D_nhalf
    # print(L.shape)

    _, eigenvalues, eigenvectors = svds(L, which='SM')
    print(eigenvectors.shape)

    for i in range(1, 5):
        print(eigenvectors[i].shape)
        Partition = eigenvectors[i] > \
            np.sum(eigenvectors[i])/len(eigenvectors[i])
        print(Partition.shape)
        skimage.io.imshow(Partition.reshape(image.shape))
        plt.title('Ncut')
        plt.show()
```

展示相应的分割结果。

```python
n_cuts(weighted_matrix, sample_img)
```

<center>
    <img style="border-radius: 0.3125em;" 
    src="https://pic1.zhimg.com/80/v2-31642a71d6d95f791284a142399d1800_1440w.webp" width=400>
    <br>
    <div style="color:orange; 
    display: inline-block;
    color: #999;
    padding: 2px;"></div>
</center>

<!-- course-full-migration:hcv:lesson9:end -->

<!-- course-full-migration:d2l:semantic-segmentation-and-dataset -->
## 语义分割和数据集

在 相关章节— 相关章节中讨论的目标检测问题中，我们一直使用方形边界框来标注和预测图像中的目标。
本节将探讨*语义分割*（semantic segmentation）问题，它重点关注于如何将图像分割成属于不同语义类别的区域。
与目标检测不同，语义分割可以识别并理解图像中每一个像素的内容：其语义区域的标注和预测是像素级的。
 下图展示了语义分割中图像有关狗、猫和背景的标签。
与目标检测相比，语义分割标注的像素级的边框显然更加精细。

![语义分割中图像有关狗、猫和背景的标签](/img/d2l/segmentation.svg)

### 图像分割和实例分割

计算机视觉领域还有2个与语义分割相似的重要问题，即*图像分割*（image segmentation）和*实例分割*（instance segmentation）。
我们在这里将它们同语义分割简单区分一下。

* *图像分割*将图像划分为若干组成区域，这类问题的方法通常利用图像中像素之间的相关性。它在训练时不需要有关图像像素的标签信息，在预测时也无法保证分割出的区域具有我们希望得到的语义。以 下图中的图像作为输入，图像分割可能会将狗分为两个区域：一个覆盖以黑色为主的嘴和眼睛，另一个覆盖以黄色为主的其余部分身体。
* *实例分割*也叫*同时检测并分割*（simultaneous detection and segmentation），它研究如何识别图像中各个目标实例的像素级区域。与语义分割不同，实例分割不仅需要区分语义，还要区分不同的目标实例。例如，如果图像中有两条狗，则实例分割需要区分像素属于的两条狗中的哪一条。

### Pascal VOC2012 语义分割数据集

[**最重要的语义分割数据集之一是[Pascal VOC2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)。**]
下面我们深入了解一下这个数据集。

```python
%matplotlib inline
from d2l import mxnet as d2l
from mxnet import gluon, image, np, npx
import os

npx.set_np()
```

```python
#@tab pytorch
%matplotlib inline
from d2l import torch as d2l
import torch
import torchvision
import os
```

```python
#@tab paddle
%matplotlib inline
from d2l import paddle as d2l
import warnings
warnings.filterwarnings("ignore")
import paddle
import paddle.vision as paddlevision
import os
```

数据集的tar文件大约为2GB，所以下载可能需要一段时间。
提取出的数据集位于`../data/VOCdevkit/VOC2012`。

```python
#@tab all
#@save
d2l.DATA_HUB['voc2012'] = (d2l.DATA_URL + 'VOCtrainval_11-May-2012.tar',
                           '4e443f8a2eca6b1dac8a6c57641b67dd40621a49')

voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
```

进入路径`../data/VOCdevkit/VOC2012`之后，我们可以看到数据集的不同组件。
`ImageSets/Segmentation`路径包含用于训练和测试样本的文本文件，而`JPEGImages`和`SegmentationClass`路径分别存储着每个示例的输入图像和标签。
此处的标签也采用图像格式，其尺寸和它所标注的输入图像的尺寸相同。
此外，标签中颜色相同的像素属于同一个语义类别。
下面将`read_voc_images`函数定义为[**将所有输入的图像和标签读入内存**]。

```python
#@save
def read_voc_images(voc_dir, is_train=True):
    """读取所有VOC图像并标注"""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(image.imread(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(image.imread(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png')))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```python
#@tab pytorch
#@save
def read_voc_images(voc_dir, is_train=True):
    """读取所有VOC图像并标注"""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    mode = torchvision.io.image.ImageReadMode.RGB
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg')))
        labels.append(torchvision.io.read_image(os.path.join(
            voc_dir, 'SegmentationClass' ,f'{fname}.png'), mode))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

```python
#@tab paddle
#@save
def read_voc_images(voc_dir, is_train=True):
    """Defined in :numref:`sec_semantic_segmentation`"""
    """读取所有VOC图像并标注
    Defined in :numref:`sec_semantic_segmentation`"""
    txt_fname = os.path.join(voc_dir, 'ImageSets', 'Segmentation',
                             'train.txt' if is_train else 'val.txt')
    with open(txt_fname, 'r') as f:
        images = f.read().split()
    features, labels = [], []
    for i, fname in enumerate(images):
        features.append(paddle.vision.image.image_load(os.path.join(
            voc_dir, 'JPEGImages', f'{fname}.jpg'), backend='cv2')[..., ::-1].transpose(
            [2, 0, 1]))
        labels.append(paddle.vision.image.image_load(os.path.join(
            voc_dir, 'SegmentationClass', f'{fname}.png'), backend='cv2')[..., ::-1].transpose(
            [2, 0, 1]))
    return features, labels

train_features, train_labels = read_voc_images(voc_dir, True)
```

下面我们[**绘制前5个输入图像及其标签**]。
在标签图像中，白色和黑色分别表示边框和背景，而其他颜色则对应不同的类别。

```python
n = 5
imgs = train_features[0:n] + train_labels[0:n]
d2l.show_images(imgs, 2, n);
```

```python
#@tab pytorch
n = 5
imgs = train_features[0:n] + train_labels[0:n]
imgs = [img.permute(1,2,0) for img in imgs]
d2l.show_images(imgs, 2, n);
```

```python
#@tab paddle
n = 5
imgs = train_features[0:n] + train_labels[0:n]
imgs = [img.transpose([1, 2, 0]) for img in imgs]
d2l.show_images(imgs, 2, n);
```

接下来，我们[**列举RGB颜色值和类名**]。

```python
#@tab all
#@save
VOC_COLORMAP = [[0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
                [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
                [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
                [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
                [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
                [0, 64, 128]]

#@save
VOC_CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow',
               'diningtable', 'dog', 'horse', 'motorbike', 'person',
               'potted plant', 'sheep', 'sofa', 'train', 'tv/monitor']
```

通过上面定义的两个常量，我们可以方便地[**查找标签中每个像素的类索引**]。
我们定义了`voc_colormap2label`函数来构建从上述RGB颜色值到类别索引的映射，而`voc_label_indices`函数将RGB值映射到在Pascal VOC2012数据集中的类别索引。

```python
#@save
def voc_colormap2label():
    """构建从RGB到VOC类别索引的映射"""
    colormap2label = np.zeros(256 ** 3)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """将VOC标签中的RGB值映射到它们的类别索引"""
    colormap = colormap.astype(np.int32)
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```python
#@tab pytorch
#@save
def voc_colormap2label():
    """构建从RGB到VOC类别索引的映射"""
    colormap2label = torch.zeros(256 ** 3, dtype=torch.long)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label

#@save
def voc_label_indices(colormap, colormap2label):
    """将VOC标签中的RGB值映射到它们的类别索引"""
    colormap = colormap.permute(1, 2, 0).numpy().astype('int32')
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

```python
#@tab paddle
#@save
def voc_colormap2label():
    """构建从RGB到VOC类别索引的映射"""
    colormap2label = paddle.zeros([256 ** 3], dtype=paddle.int64)
    for i, colormap in enumerate(VOC_COLORMAP):
        colormap2label[
            (colormap[0] * 256 + colormap[1]) * 256 + colormap[2]] = i
    return colormap2label
    
#@save
def voc_label_indices(colormap, colormap2label):
    """将VOC标签中的RGB值映射到它们的类别索引"""
    colormap = colormap.transpose([1, 2, 0]).astype('int32')
    idx = ((colormap[:, :, 0] * 256 + colormap[:, :, 1]) * 256
           + colormap[:, :, 2])
    return colormap2label[idx]
```

[**例如**]，在第一张样本图像中，飞机头部区域的类别索引为1，而背景索引为0。

```python
#@tab all
y = voc_label_indices(train_labels[0], voc_colormap2label())
y[105:115, 130:140], VOC_CLASSES[1]
```

#### 预处理数据

在之前的实验，例如 相关章节— 相关章节中，我们通过再缩放图像使其符合模型的输入形状。
然而在语义分割中，这样做需要将预测的像素类别重新映射回原始尺寸的输入图像。
这样的映射可能不够精确，尤其在不同语义的分割区域。
为了避免这个问题，我们将图像裁剪为固定尺寸，而不是再缩放。
具体来说，我们[**使用图像增广中的随机裁剪，裁剪输入图像和标签的相同区域**]。

```python
#@save
def voc_rand_crop(feature, label, height, width):
    """随机裁剪特征和标签图像"""
    feature, rect = image.random_crop(feature, (width, height))
    label = image.fixed_crop(label, *rect)
    return feature, label
```

```python
#@tab pytorch
#@save
def voc_rand_crop(feature, label, height, width):
    """随机裁剪特征和标签图像"""
    rect = torchvision.transforms.RandomCrop.get_params(
        feature, (height, width))
    feature = torchvision.transforms.functional.crop(feature, *rect)
    label = torchvision.transforms.functional.crop(label, *rect)
    return feature, label
```

```python
#@tab paddle
#@save
def voc_rand_crop(feature, label, height, width):
    """随机裁剪特征和标签图像"""
    rect = paddle.vision.transforms.RandomCrop((height, width))._get_param(
        img=feature, output_size=(height, width))
    feature = paddle.vision.transforms.crop(feature, *rect)
    label = paddle.vision.transforms.crop(label, *rect)
    return feature, label
```

```python
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```python
#@tab pytorch
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0], train_labels[0], 200, 300)

imgs = [img.permute(1, 2, 0) for img in imgs]
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

```python
#@tab paddle
imgs = []
for _ in range(n):
    imgs += voc_rand_crop(train_features[0].transpose([1, 2, 0]), train_labels[0].transpose([1, 2, 0]), 200, 300)
    
imgs = [img for img in imgs]
d2l.show_images(imgs[::2] + imgs[1::2], 2, n);
```

#### [**自定义语义分割数据集类**]

我们通过继承高级API提供的`Dataset`类，自定义了一个语义分割数据集类`VOCSegDataset`。
通过实现`__getitem__`函数，我们可以任意访问数据集中索引为`idx`的输入图像及其每个像素的类别索引。
由于数据集中有些图像的尺寸可能小于随机裁剪所指定的输出尺寸，这些样本可以通过自定义的`filter`函数移除掉。
此外，我们还定义了`normalize_image`函数，从而对输入图像的RGB三个通道的值分别做标准化。

```python
#@save
class VOCSegDataset(gluon.data.Dataset):
    """一个用于加载VOC数据集的自定义数据集"""
    def __init__(self, is_train, crop_size, voc_dir):
        self.rgb_mean = np.array([0.485, 0.456, 0.406])
        self.rgb_std = np.array([0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return (img.astype('float32') / 255 - self.rgb_mean) / self.rgb_std

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[0] >= self.crop_size[0] and
            img.shape[1] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature.transpose(2, 0, 1),
                voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```python
#@tab pytorch
#@save
class VOCSegDataset(torch.utils.data.Dataset):
    """一个用于加载VOC数据集的自定义数据集"""

    def __init__(self, is_train, crop_size, voc_dir):
        self.transform = torchvision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return self.transform(img.float() / 255)

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and
            img.shape[2] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature, label = voc_rand_crop(self.features[idx], self.labels[idx],
                                       *self.crop_size)
        return (feature, voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

```python
#@tab paddle
#@save
class VOCSegDataset(paddle.io.Dataset):
    """一个用于加载VOC数据集的自定义数据集
    Defined in :numref:`sec_semantic_segmentation`"""

    def __init__(self, is_train, crop_size, voc_dir):
        self.transform = paddle.vision.transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.crop_size = crop_size
        features, labels = read_voc_images(voc_dir, is_train=is_train)
        self.features = [self.normalize_image(feature)
                         for feature in self.filter(features)]
        self.labels = self.filter(labels)
        self.colormap2label = voc_colormap2label()
        print('read ' + str(len(self.features)) + ' examples')

    def normalize_image(self, img):
        return self.transform(img.astype("float32") / 255)

    def filter(self, imgs):
        return [img for img in imgs if (
            img.shape[1] >= self.crop_size[0] and
            img.shape[2] >= self.crop_size[1])]

    def __getitem__(self, idx):
        feature = paddle.to_tensor(self.features[idx],dtype='float32')
        label = paddle.to_tensor(self.labels[idx],dtype='float32')
        feature, label = voc_rand_crop(feature,label,
                                       *self.crop_size)
        return (feature, voc_label_indices(label, self.colormap2label))

    def __len__(self):
        return len(self.features)
```

#### [**读取数据集**]

我们通过自定义的`VOCSegDataset`类来分别创建训练集和测试集的实例。
假设我们指定随机裁剪的输出图像的形状为$320\times 480$，
下面我们可以查看训练集和测试集所保留的样本个数。

```python
#@tab all
crop_size = (320, 480)
voc_train = VOCSegDataset(True, crop_size, voc_dir)
voc_test = VOCSegDataset(False, crop_size, voc_dir)
```

设批量大小为64，我们定义训练集的迭代器。
打印第一个小批量的形状会发现：与图像分类或目标检测不同，这里的标签是一个三维数组。

```python
batch_size = 64
train_iter = gluon.data.DataLoader(voc_train, batch_size, shuffle=True,
                                   last_batch='discard',
                                   num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```python
#@tab pytorch
batch_size = 64
train_iter = torch.utils.data.DataLoader(voc_train, batch_size, shuffle=True,
                                    drop_last=True,
                                    num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

```python
#@tab paddle
batch_size = 64
train_iter = paddle.io.DataLoader(voc_train, batch_size=batch_size, shuffle=True,
                                  drop_last=True,
                                  return_list=True,
                                  num_workers=d2l.get_dataloader_workers())
for X, Y in train_iter:
    print(X.shape)
    print(Y.shape)
    break
```

#### [**整合所有组件**]

最后，我们定义以下`load_data_voc`函数来下载并读取Pascal VOC2012语义分割数据集。
它返回训练集和测试集的数据迭代器。

```python
#@save
def load_data_voc(batch_size, crop_size):
    """加载VOC语义分割数据集"""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = gluon.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, last_batch='discard', num_workers=num_workers)
    test_iter = gluon.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        last_batch='discard', num_workers=num_workers)
    return train_iter, test_iter
```

```python
#@tab pytorch
#@save
def load_data_voc(batch_size, crop_size):
    """加载VOC语义分割数据集"""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = torch.utils.data.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size,
        shuffle=True, drop_last=True, num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size,
        drop_last=True, num_workers=num_workers)
    return train_iter, test_iter
```

```python
#@tab paddle
#@save
def load_data_voc(batch_size, crop_size):
    """加载VOC语义分割数据集"""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    num_workers = d2l.get_dataloader_workers()
    train_iter = paddle.io.DataLoader(
        VOCSegDataset(True, crop_size, voc_dir), batch_size=batch_size,
        shuffle=True, return_list=True, drop_last=True, num_workers=num_workers)
    test_iter = paddle.io.DataLoader(
        VOCSegDataset(False, crop_size, voc_dir), batch_size=batch_size,
        drop_last=True, return_list=True, num_workers=num_workers)
    return train_iter, test_iter
```

### 小结

* 语义分割通过将图像划分为属于不同语义类别的区域，来识别并理解图像中像素级别的内容。
* 语义分割的一个重要的数据集叫做Pascal VOC2012。
* 由于语义分割的输入图像和标签在像素上一一对应，输入图像会被随机裁剪为固定尺寸而不是缩放。

### 练习

1. 如何在自动驾驶和医疗图像诊断中应用语义分割？还能想到其他领域的应用吗？
1. 回想一下 相关章节中对数据增强的描述。图像分类中使用的哪种图像增强方法是难以用于语义分割的？

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/3296)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/3295)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11809)

<!-- course-full-migration:d2l:fcn -->
## 全卷积网络

如 相关章节中所介绍的那样，语义分割是对图像中的每个像素分类。
*全卷积网络*（fully convolutional network，FCN）采用卷积神经网络实现了从图像像素到像素类别的变换 Long 等（2015）。
与我们之前在图像分类或目标检测部分介绍的卷积神经网络不同，全卷积网络将中间层特征图的高和宽变换回输入图像的尺寸：这是通过在 相关章节中引入的*转置卷积*（transposed convolution）实现的。
因此，输出的类别预测与输入图像在像素级别上具有一一对应关系：通道维的输出即该位置对应像素的类别预测。

```python
%matplotlib inline
from d2l import mxnet as d2l
from mxnet import gluon, image, init, np, npx
from mxnet.gluon import nn

npx.set_np()
```

```python
#@tab pytorch
%matplotlib inline
from d2l import torch as d2l
import torch
import torchvision
from torch import nn
from torch.nn import functional as F
```

```python
#@tab paddle
%matplotlib inline
from d2l import paddle as d2l
import warnings
warnings.filterwarnings("ignore")
import paddle
from paddle import nn
from paddle.nn import functional as F
import paddle.vision as paddlevision
```

### 构造模型

下面我们了解一下全卷积网络模型最基本的设计。
如 下图所示，全卷积网络先使用卷积神经网络抽取图像特征，然后通过$1\times 1$卷积层将通道数变换为类别个数，最后在 相关章节中通过转置卷积层将特征图的高和宽变换为输入图像的尺寸。
因此，模型输出与输入图像的高和宽相同，且最终输出通道包含了该空间位置像素的类别预测。

![全卷积网络](/img/d2l/fcn.svg)

下面，我们[**使用在ImageNet数据集上预训练的ResNet-18模型来提取图像特征**]，并将该网络记为`pretrained_net`。
ResNet-18模型的最后几层包括全局平均汇聚层和全连接层，然而全卷积网络中不需要它们。

```python
pretrained_net = gluon.model_zoo.vision.resnet18_v2(pretrained=True)
pretrained_net.features[-3:], pretrained_net.output
```

```python
#@tab pytorch
pretrained_net = torchvision.models.resnet18(pretrained=True)
list(pretrained_net.children())[-3:]
```

```python
#@tab paddle
pretrained_net = paddlevision.models.resnet18(pretrained=True)
list(pretrained_net.children())[-3:]
```

接下来，我们[**创建一个全卷积网络`net`**]。
它复制了ResNet-18中大部分的预训练层，除了最后的全局平均汇聚层和最接近输出的全连接层。

```python
net = nn.HybridSequential()
for layer in pretrained_net.features[:-2]:
    net.add(layer)
```

```python
#@tab pytorch, paddle
net = nn.Sequential(*list(pretrained_net.children())[:-2])
```

给定高度为320和宽度为480的输入，`net`的前向传播将输入的高和宽减小至原来的$1/32$，即10和15。

```python
X = np.random.uniform(size=(1, 3, 320, 480))
net(X).shape
```

```python
#@tab pytorch
X = torch.rand(size=(1, 3, 320, 480))
net(X).shape
```

```python
#@tab paddle
X = paddle.rand(shape=(1, 3, 320, 480))
net(X).shape
```

接下来[**使用$1\times1$卷积层将输出通道数转换为Pascal VOC2012数据集的类数（21类）。**]
最后需要(**将特征图的高度和宽度增加32倍**)，从而将其变回输入图像的高和宽。
回想一下 相关章节中卷积层输出形状的计算方法：
由于$(320-64+16\times2+32)/32=10$且$(480-64+16\times2+32)/32=15$，我们构造一个步幅为$32$的转置卷积层，并将卷积核的高和宽设为$64$，填充为$16$。
我们可以看到如果步幅为$s$，填充为$s/2$（假设$s/2$是整数）且卷积核的高和宽为$2s$，转置卷积核会将输入的高和宽分别放大$s$倍。

```python
num_classes = 21
net.add(nn.Conv2D(num_classes, kernel_size=1),
        nn.Conv2DTranspose(
            num_classes, kernel_size=64, padding=16, strides=32))
```

```python
#@tab pytorch
num_classes = 21
net.add_module('final_conv', nn.Conv2d(512, num_classes, kernel_size=1))
net.add_module('transpose_conv', nn.ConvTranspose2d(num_classes, num_classes,
                                    kernel_size=64, padding=16, stride=32))
```

```python
#@tab paddle
num_classes = 21
net.add_sublayer('final_conv', nn.Conv2D(512, num_classes, kernel_size=1))
net.add_sublayer('transpose_conv', nn.Conv2DTranspose(num_classes, num_classes,
                                    kernel_size=64, padding=16, stride=32))
```

### [**初始化转置卷积层**]

在图像处理中，我们有时需要将图像放大，即*上采样*（upsampling）。
*双线性插值*（bilinear interpolation）
是常用的上采样方法之一，它也经常用于初始化转置卷积层。

为了解释双线性插值，假设给定输入图像，我们想要计算上采样输出图像上的每个像素。

1. 将输出图像的坐标$(x,y)$映射到输入图像的坐标$(x',y')$上。
例如，根据输入与输出的尺寸之比来映射。
请注意，映射后的$x′$和$y′$是实数。
2. 在输入图像上找到离坐标$(x',y')$最近的4个像素。
3. 输出图像在坐标$(x,y)$上的像素依据输入图像上这4个像素及其与$(x',y')$的相对距离来计算。

双线性插值的上采样可以通过转置卷积层实现，内核由以下`bilinear_kernel`函数构造。
限于篇幅，我们只给出`bilinear_kernel`函数的实现，不讨论算法的原理。

```python
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (np.arange(kernel_size).reshape(-1, 1),
          np.arange(kernel_size).reshape(1, -1))
    filt = (1 - np.abs(og[0] - center) / factor) * \
           (1 - np.abs(og[1] - center) / factor)
    weight = np.zeros((in_channels, out_channels, kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return np.array(weight)
```

```python
#@tab pytorch
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (torch.arange(kernel_size).reshape(-1, 1),
          torch.arange(kernel_size).reshape(1, -1))
    filt = (1 - torch.abs(og[0] - center) / factor) * \
           (1 - torch.abs(og[1] - center) / factor)
    weight = torch.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight
```

```python
#@tab paddle
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = (paddle.arange(kernel_size).reshape([-1, 1]),
          paddle.arange(kernel_size).reshape([1, -1]))
    filt = (1 - paddle.abs(og[0] - center) / factor) * \
           (1 - paddle.abs(og[1] - center) / factor)
    weight = paddle.zeros((in_channels, out_channels,
                          kernel_size, kernel_size))
    weight[range(in_channels), range(out_channels), :, :] = filt
    return weight
```

让我们用[**双线性插值的上采样实验**]它由转置卷积层实现。
我们构造一个将输入的高和宽放大2倍的转置卷积层，并将其卷积核用`bilinear_kernel`函数初始化。

```python
conv_trans = nn.Conv2DTranspose(3, kernel_size=4, padding=1, strides=2)
conv_trans.initialize(init.Constant(bilinear_kernel(3, 3, 4)))
```

```python
#@tab pytorch
conv_trans = nn.ConvTranspose2d(3, 3, kernel_size=4, padding=1, stride=2,
                                bias=False)
conv_trans.weight.data.copy_(bilinear_kernel(3, 3, 4));
```

```python
#@tab paddle
conv_trans = nn.Conv2DTranspose(3, 3, kernel_size=4, padding=1, stride=2,
                                bias_attr=False)
conv_trans.weight.set_value(bilinear_kernel(3, 3, 4));
```

读取图像`X`，将上采样的结果记作`Y`。为了打印图像，我们需要调整通道维的位置。

```python
img = image.imread('../img/catdog.jpg')
X = np.expand_dims(img.astype('float32').transpose(2, 0, 1), axis=0) / 255
Y = conv_trans(X)
out_img = Y[0].transpose(1, 2, 0)
```

```python
#@tab pytorch
img = torchvision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
X = img.unsqueeze(0)
Y = conv_trans(X)
out_img = Y[0].permute(1, 2, 0).detach()
```

```python
#@tab paddle
img = paddlevision.transforms.ToTensor()(d2l.Image.open('../img/catdog.jpg'))
X = img.unsqueeze(0)
Y = conv_trans(X)
out_img = Y[0].transpose([1, 2, 0]).detach()
```

可以看到，转置卷积层将图像的高和宽分别放大了2倍。
除了坐标刻度不同，双线性插值放大的图像和在 相关章节中打印出的原图看上去没什么两样。

```python
d2l.set_figsize()
print('input image shape:', img.shape)
d2l.plt.imshow(img.asnumpy());
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img.asnumpy());
```

```python
#@tab pytorch
d2l.set_figsize()
print('input image shape:', img.permute(1, 2, 0).shape)
d2l.plt.imshow(img.permute(1, 2, 0));
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

```python
#@tab paddle
d2l.set_figsize()
print('input image shape:', img.transpose([1, 2, 0]).shape)
d2l.plt.imshow(img.transpose([1, 2, 0]));
print('output image shape:', out_img.shape)
d2l.plt.imshow(out_img);
```

全卷积网络[**用双线性插值的上采样初始化转置卷积层。对于$1\times 1$卷积层，我们使用Xavier初始化参数。**]

```python
W = bilinear_kernel(num_classes, num_classes, 64)
net[-1].initialize(init.Constant(W))
net[-2].initialize(init=init.Xavier())
```

```python
#@tab pytorch
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.data.copy_(W);
```

```python
#@tab paddle
W = bilinear_kernel(num_classes, num_classes, 64)
net.transpose_conv.weight.set_value(W);
```

### [**读取数据集**]

我们用 相关章节中介绍的语义分割读取数据集。
指定随机裁剪的输出图像的形状为$320\times 480$：高和宽都可以被$32$整除。

```python
#@tab mxnet, pytorch
batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = d2l.load_data_voc(batch_size, crop_size)
```

```python
#@tab paddle
import os    
def load_data_voc(batch_size, crop_size):
    """加载VOC语义分割数据集
    Defined in :numref:`sec_semantic_segmentation`"""
    voc_dir = d2l.download_extract('voc2012', os.path.join(
        'VOCdevkit', 'VOC2012'))
    train_iter = paddle.io.DataLoader(
        d2l.VOCSegDataset(True, crop_size, voc_dir), batch_size=batch_size,
        shuffle=True, return_list=True, drop_last=True, num_workers=0)
    test_iter = paddle.io.DataLoader(
        d2l.VOCSegDataset(False, crop_size, voc_dir), batch_size=batch_size,
        drop_last=True, return_list=True, num_workers=0)
    return train_iter, test_iter

batch_size, crop_size = 32, (320, 480)
train_iter, test_iter = load_data_voc(batch_size, crop_size)
```

### [**训练**]

现在我们可以训练全卷积网络了。
这里的损失函数和准确率计算与图像分类中的并没有本质上的不同，因为我们使用转置卷积层的通道来预测像素的类别，所以需要在损失计算中指定通道维。
此外，模型基于每个像素的预测类别是否正确来计算准确率。

```python
num_epochs, lr, wd, devices = 5, 0.1, 1e-3, d2l.try_all_gpus()
loss = gluon.loss.SoftmaxCrossEntropyLoss(axis=1)
net.collect_params().reset_ctx(devices)
trainer = gluon.Trainer(net.collect_params(), 'sgd',
                        {'learning_rate': lr, 'wd': wd})
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```python
#@tab pytorch
def loss(inputs, targets):
    return F.cross_entropy(inputs, targets, reduction='none').mean(1).mean(1)

num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = torch.optim.SGD(net.parameters(), lr=lr, weight_decay=wd)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```python
#@tab paddle
def loss(inputs, targets):
    return F.cross_entropy(inputs.transpose([0, 2, 3, 1]), targets, reduction='none').mean(1).mean(1)

num_epochs, lr, wd, devices = 5, 0.001, 1e-3, d2l.try_all_gpus()
trainer = paddle.optimizer.SGD(learning_rate=lr, parameters=net.parameters(), weight_decay=wd)
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices[:1])
```

### [**预测**]

在预测时，我们需要将输入图像在各个通道做标准化，并转成卷积神经网络所需要的四维输入格式。

```python
def predict(img):
    X = test_iter._dataset.normalize_image(img)
    X = np.expand_dims(X.transpose(2, 0, 1), axis=0)
    pred = net(X.as_in_ctx(devices[0])).argmax(axis=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```python
#@tab pytorch
def predict(img):
    X = test_iter.dataset.normalize_image(img).unsqueeze(0)
    pred = net(X.to(devices[0])).argmax(dim=1)
    return pred.reshape(pred.shape[1], pred.shape[2])
```

```python
#@tab paddle
def predict(img):
    X = paddle.to_tensor(test_iter.dataset.normalize_image(img),dtype='float32').unsqueeze(0)
    pred = net(X).argmax(axis=1)
    return pred.reshape([pred.shape[1], pred.shape[2]])
```

为了[**可视化预测的类别**]给每个像素，我们将预测类别映射回它们在数据集中的标注颜色。

```python
def label2image(pred):
    colormap = np.array(d2l.VOC_COLORMAP, ctx=devices[0], dtype='uint8')
    X = pred.astype('int32')
    return colormap[X, :]
```

```python
#@tab pytorch
def label2image(pred):
    colormap = torch.tensor(d2l.VOC_COLORMAP, device=devices[0])
    X = pred.long()
    return colormap[X, :]
```

```python
#@tab paddle
def label2image(pred):
    colormap = paddle.to_tensor(d2l.VOC_COLORMAP)
    X = pred.astype(paddle.int32)
    return colormap[X]
```

测试数据集中的图像大小和形状各异。
由于模型使用了步幅为32的转置卷积层，因此当输入图像的高或宽无法被32整除时，转置卷积层输出的高或宽会与输入图像的尺寸有偏差。
为了解决这个问题，我们可以在图像中截取多块高和宽为32的整数倍的矩形区域，并分别对这些区域中的像素做前向传播。
请注意，这些区域的并集需要完整覆盖输入图像。
当一个像素被多个区域所覆盖时，它在不同区域前向传播中转置卷积层输出的平均值可以作为`softmax`运算的输入，从而预测类别。

为简单起见，我们只读取几张较大的测试图像，并从图像的左上角开始截取形状为$320\times480$的区域用于预测。
对于这些测试图像，我们逐一打印它们截取的区域，再打印预测结果，最后打印标注的类别。

```python
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 480, 320)
    X = image.fixed_crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X, pred, image.fixed_crop(test_labels[i], *crop_rect)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```python
#@tab pytorch
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = torchvision.transforms.functional.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.permute(1,2,0), pred.cpu(),
             torchvision.transforms.functional.crop(
                 test_labels[i], *crop_rect).permute(1,2,0)]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

```python
#@tab paddle
voc_dir = d2l.download_extract('voc2012', 'VOCdevkit/VOC2012')
test_images, test_labels = d2l.read_voc_images(voc_dir, False)
n, imgs = 4, []
for i in range(n):
    crop_rect = (0, 0, 320, 480)
    X = paddlevision.transforms.crop(test_images[i], *crop_rect)
    pred = label2image(predict(X))
    imgs += [X.transpose([1,2,0]).astype('uint8'), pred,
             paddlevision.transforms.crop(
                 test_labels[i], *crop_rect).transpose([1, 2, 0]).astype("uint8")]
d2l.show_images(imgs[::3] + imgs[1::3] + imgs[2::3], 3, n, scale=2);
```

### 小结

* 全卷积网络先使用卷积神经网络抽取图像特征，然后通过$1\times 1$卷积层将通道数变换为类别个数，最后通过转置卷积层将特征图的高和宽变换为输入图像的尺寸。
* 在全卷积网络中，我们可以将转置卷积层初始化为双线性插值的上采样。

### 练习

1. 如果将转置卷积层改用Xavier随机初始化，结果有什么变化？
1. 调节超参数，能进一步提升模型的精度吗？
1. 预测测试图像中所有像素的类别。
1. 最初的全卷积网络的论文中 Long 等（2015）还使用了某些卷积神经网络中间层的输出。试着实现这个想法。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/3298)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/3297)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11811)

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-f1e1b2c2 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 第七章 课程作业解答

主  讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第七讲: 课程练习题与项目作业

目录
自动驾驶之心
1, 课堂问题解答。
2, 课程作业的任务要求。
3, 课程作业的代码解答。

目录
自动驾驶之心
1, 课堂问题解答。
2, 课程作业的任务要求。
3, 课程作业的代码解答。

课程作业答案
自动驾驶之心
1,简要介绍RCNN系列方法和Query-Based Transformer方
法,在检测和分割任务上,有哪些相同点与不同点。
- 相同点:框架,输出
- 不同点:anchor的设计,object query,端到端输出。

课程作业答案
自动驾驶之心
2,Deformable DETR中提出的Deformable Attention 和
Transformer的Self-Attention的区别和联系。
- Q,K,V 的定义。
- Deformable Attention 中的Offset的预测,以及多尺度的输出。
- Sparse and Dense。

课程作业答案
自动驾驶之心
3,Mask2Former 是从DETR框架扩展来的,其主要改进的点在哪里。
- 改进的Masked Cross Attention。
- Pixel Decoder。
- 去掉了额外的box head。
-更多的工程优化细节。

课程作业答案
自动驾驶之心
4,相对于RCNN-based方法,使用Query Based Video Instance Segmentation的优
势是什么?
-输出分辨率
-预训练模型
-直接用object query做匹配

课程作业答案
自动驾驶之心
5,简要介绍DETR的工作原理,以及object query的意义和优化方法。
- 基础知识,面试必备

课程作业答案
自动驾驶之心
6,简要介绍Sparse RCNN 中的提出的Dynamic Convolution 和 Cross Attention的联系与区别。
- 本质上是类似的,但是Dynamic Convolution 比CA 更细粒度一些。
- 公式上的不同。

课程作业答案
自动驾驶之心
7,介绍Open Vocabulary Object Detection 的定义与意义。
定义:注意与open-set/zero-shot的区别。
意义:增加识别的范围。
参考文献:https://arxiv.org/pdf/2306.15880.pdf

课程作业答案
自动驾驶之心
8,介绍CLIP的损失函数以及CLIP的用法。如何使用CLIP模
型来实现Open Vocabulary Detection 和 Segmentation。
CLIP:对比损失函数。
CLIP 用到Det和Seg的关键:如何更好地对齐VLM的文本特征空间与图像特征空间。

课程作业答案
自动驾驶之心
9,介绍SAM的模型的基本原理 以及 SAM 可行应用场景有哪些。
1, Promptable Transformer Decoder
2, 应用场景:医疗图像,遥感图像,视频分析

课程作业答案
自动驾驶之心
10,简单总结下基于Transformer的Referring Segmentation的基本框架。
1, Two-stream Framework.
2, Encoder Fusion.
3, Language-aware vision feature fusion.

目录
自动驾驶之心
1, 课堂问题解答。
2, 课程作业的任务要求。
3, 课程作业的代码解答。

课程作业的任务要求
自动驾驶之心
课程作业任务要求:
1,使用mmdet-3.1.0 的框架复现YOSO 论文(CVPR-22)
2,使用YOSO的模型,参考Tube-Link (ICCV-23)论文的开源代码,将其扩展到
Video Instance Segmentation 任务上。

课程作业的任务要求
自动驾驶之心
1,轻量级的全景分割/实例分割模型。
2,使用K-Net的思路,使用轻量级的
cross-attention head 去更新对应的
query。
3,在实时的全景分割任务上取得领
先的效果。

课程作业的任务要求
自动驾驶之心

课程作业的任务要求
自动驾驶之心
Tube-Link: A Flexible Cross Tube Framework for Universal Video Segmentation, ICCV-2023

课程作业的任务要求
自动驾驶之心
复现论文的Tips
-尝试单步调试原始论文代码(YOSO),Detectron2 的代码。
-学习自己的代码框架(mmdet),理解代码框架的输入与输出。
-对齐不同代码库的API。
-对齐两个不同代码库的损失函数,以及模型结构。
-对齐测试函数。

目录
自动驾驶之心
1, 课堂问题解答。
2, 课程作业的任务要求。
3, 课程作业的代码解答。

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-b7cc4356 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 第3节 基于Transformer 的分割与检测方法

主 讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第三讲: 基于Transformer的分割检测方法

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

Outline
1,背景介绍
2,基于Transformer的检测与分割框架的总体架构设计 (重点)
3,基于Transformer的检测方法介绍 (重点)
4,基于Transformer的语义/实例/全景分割方法介绍 (重点)
5,总结与代码实战 (重点)
自动驾驶之心

Goal Of This Lecture
1,理解和掌握基于Transformer的目标检测算法。(重点)
2,理解和掌握基于Transformer的语义分割算法。(重点)
3,理解和掌握基于Transformer的实例分割算法。(重点)
4,理解和掌握基于Transformer的全景分割算法。(重点)
5,系统总结与梳理常用的检测和分割方法的设计技巧。
自动驾驶之心

Outline
1,背景介绍
2,基于Transformer的检测与分割框架的总体架构设计 (重点)
3,基于Transformer的检测方法介绍 (重点)
4,基于Transformer的语义/实例/全景分割方法介绍 (重点)
5,总结与代码实战 (重点)
自动驾驶之心

背景介绍
自动驾驶之心
优点:
1. 纯Transformer的架构
2. 很容易增大模型的容量。
3. 相比于CNN,其效果更强。
缺点:
1. 计算代价大.
2. 需要数据多.
3. 需要更强的优化器以及数据增强.
An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale, ICLR-2021

背景介绍
自动驾驶之心Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction without Convolutions ICCV-2021
1,首次提出了Pyramid Transformer的架构和概念
示意图。
2,提出了Spatial-Reduction Attention 模块来进一
步地减少计算的量。
3,标准化了后续的基于Pyramid Backbone的工作
(实验设计和骨干网络设计)。

背景介绍
自动驾驶之心Pyramid Vision Transformer: A Versatile Backbone for Dense Prediction without Convolutions ICCV-2021

背景介绍
自动驾驶之心Swin Transformer: Hierarchical Vision Transformer using Shifted Windows, ICCV-2021
1,Pyramid 结构(层次结构)
2,提出了Shift Window Attention (减小计算量的同时提升了
上下文建模的能力)

背景介绍
自动驾驶之心Swin Transformer: Hierarchical Vision Transformer using Shifted Windows, ICCV-2021

背景介绍
自动驾驶之心
优点:
1, 简单,不需要anchor。
2, 使用二部图匹配来进行端到端的训练。
3,  可以扩展到全景分割的框架。
缺点:
1, 需要更长的时间才能收敛。
2, 训练分割模型是两阶段训练的策略。
3, 性能上和anchor-based的方法还有不少差距。
End-to-End Object Detection with Transformers ECCV-2020

基于Transformer的检测与分割框架的总体架构设计
自动驾驶之心
1, Modeling Global Context.  -> Transformer 中的Self-Attention Layers
2, Modeling Instance Mask Representation. -> 直接作用与object query 上
3, Modeling Mask-Fusion For Panoptic Segmentation. -> 在Transformer的Decoder段直接融
合Thing 和Stuff 的信息。
4, Encoder-Decoder Architecture.  -> 沿用到了Transformer的框架中,多了object query。
5, Proposal Network Design. -> 直接用Transformer Decoder + object query 替代掉
6, One to Many Label Assignment. -> 使用了One to One Label Assignment + 二部图匹配的
策略

基于Transformer的检测与分割框架的总体架构设计
自动驾驶之心
The Meta-Architecture Components:
1, Backbone(骨干网络) and Neck (FPN)-> feature extraction.
2, Object query to represent each instance. (Query的实例化表示)
3, Decoder for query and feature interaction. (Query和特征在Decoder端的交互)
.
1. Transformer-Based Visual Segmentation: A Survey,
arxiv, 2023.

基于Transformer的检测与分割框架的总体架构设计
自动驾驶之心
4, Cascaded architecture to refine query feature. (级联的检测框架)
5, Pure mask classification loss or With Box Loss. (损失函数均以优化query为目标)
6, Simple extension for video segmentation via carrying out cross-attention between multiple frames
and the same queries. (很容易扩展到Video或者多模态任务)
1. Transformer-Based Visual Segmentation: A Survey,
arxiv, 2023.

Outline
1,背景介绍
2,基于Transformer的检测与分割框架的总体架构设计 (重点)
3,基于Transformer的检测方法介绍 (重点)
4,基于Transformer的语义/实例/全景分割方法介绍 (重点)
5,总结与代码实战 (重点)
自动驾驶之心

Deformable DETR
自动驾驶之心
研究动机:
1,DETR训练收敛较慢问题。(500 epochs to converge)
2,DETR的单一特征尺度问题,导致小目标检测效果变差。
3,Cross Attention的计算复杂度较高,尤其对于高分辨率
的特征图,因此直接使用FPN结构会造成巨大的计算复杂
度。

Deformable DETR
自动驾驶之心
Deformable DETR
1,Deformable Attention.
2,Multi-Scale Deformable Attention in Encoder
and Decoder.
3,A simple and effective iterative bounding box
refinement module.

Deformable DETR
自动驾驶之心
Deformable Attention Module
Reference Point:参考点
输出的attention map

Deformable DETR
自动驾驶之心
Multi-scale Deformable Attention Module
Deformable Transformer Encoder
Deformable Transformer Decoder
适用于多尺度的Deformable Attention 模块

Deformable DETR
自动驾驶之心
额外的一些改进策略
Iterative Bounding Box Refinement
Two-Stage Deformable DETR
each decoder layer refines the bounding boxes based on
the predictions from the previous layer.
1, Deformable DETR for generating region proposals
as the first stage. (remove the decoder and
form an encoder-only Deformable DETR)
2, These proposal will be seen as object queries in
anther
Decoder for further refinement.
训练的损失函数和DETR一样

Deformable DETR
自动驾驶之心

Deformable DETR
自动驾驶之心

Sparse R-CNN
自动驾驶之心
研究动机:
1. DETR 虽然简单,但训练收敛较慢问题。(500 epochs to converge)
2. RCNN 系列训练收敛快,但是还是有不少精细化的设计。

Sparse R-CNN
自动驾驶之心
1,可学习的框设计,Learnable proposal box.
2,可学习的区域特征, Learnable proposal feature.
3,动态交互的头部,Dynamic instance interactive
head.
类似于RPN,用于初始化目标的位置
类似于Object Query,用于表征每个检测的实例
类似于Cross Attention,用于更新Object Query

Sparse R-CNN
自动驾驶之心
动态交互式的预测头部
1,使用RoI的特征和proposal 特征 作为Dynamic
Conventions的输入。
2,用RoI的特征来加权 proposal 特征的。
3,后续每个object feats 仍然经过了Self Attention 建模
全局的信息交互。

Sparse R-CNN
自动驾驶之心

Sparse R-CNN
自动驾驶之心

Cond-DETR
自动驾驶之心
研究动机:
1,可视化实验发现cross attention中的每个 head 的 spatial attention map 都在尝试找物体的一个
extremity 区域。
2, 尝试DETR decoder cross-attention 的功能进行解耦,提出了conditional spatial embedding。

Cond-DETR
自动驾驶之心
如何产生Conditional Query?
1,learn the reference point as a parameter for each candidate
box prediction
2,or generate it from the corresponding object query.
Conditional  DETR Decoder
1,增加额外的spatial embedding,和content query embedding一起组合成
为了conditional query embedding。
2,spatial embedding 是由reference point (用于回顾box)和 content
query embedding 一起产生。

Cond-DETR
自动驾驶之心

DAB-DETR
自动驾驶之心
研究动机
1,Object Query含义并不清楚,不可解释性质。
2,DETR的模型收敛慢。

DAB-DETR
自动驾驶之心
1,传统两阶段检测器中的anchor box可以引入到模型中作
为位置先验。
2,使得Object Query有了可解释性,为模型提供了位置先
验,加速收敛。
3,anchor box中的位置信息可以用来调制注意力图,并且
采用逐层更新的策略。

Hybrid-DETR
自动驾驶之心
研究动机:
1,One-to-many 检测器的特征判别能力很强 (Fig-2 和 Fig-3)。
2,如何把One-to-many 检测器和现有的Transformer-based 的检测器结合?

Hybrid-DETR
自动驾驶之心
Collaborative Hybrid Assignments Training 训练策略
增加额外的One-to-Many的检测头部来进一步的提升网络的判别能力。

Hybrid-DETR
自动驾驶之心
1,在不同的baseline上都可以稳定提升。
2,在很强的baseline上能取得STOA的效果。

Group-DETR
自动驾驶之心

Outline
1,背景介绍
2,基于Transformer的检测与分割框架的总体架构设计 (重点)
3,基于Transformer的检测方法介绍 (重点)
4,基于Transformer的语义/实例/全景分割方法介绍 (重点)
5,总结与代码实战 (重点)
自动驾驶之心

SETR
自动驾驶之心
研究动机和方法
1,第一个尝试用ViT结构来做语义分割的
论文。
2,提了两种不同的简单有效的融合多尺
度特征的方式。
3,在多个语义分割数据集上取得了领先
的效果。

SETR
自动驾驶之心

Query Inst
自动驾驶之心
研究动机:
1,如何把query-based的检测器扩展到实例
分割任务上。
2,如何建模实例分割的mask 表征?
3,如何把先前的Cascaded 实例分割框架和
Query-based detector 结合?

Query Inst
自动驾驶之心
1,使用Dynamic Conv 把instance
query和实例分割的RoI-based mask
head 结合起来。
2,使用shared Object Query 来表征实
例分割掩码和实例的检测框。

Query Inst
自动驾驶之心

SOLQ
自动驾驶之心
研究动机:
1,如何更好扩展 DETR-based的 Instance
Segmentation?
2,探索使用Mask Encoding 的可能性。
方法:
1,直接去把query embedding 编码到一个向
量上,使得这个向量去编码mask信息
2,测试阶段可以直接用学好的字典去解码。
3,论文探索了多个不同的编解码的方式。

SOLQ
自动驾驶之心

Max-Deeplab
自动驾驶之心
研究动机:
1,简化Panoptic Segmentation的
流程。
2,Fig.2 指出了目前两个不同的全
景分割的方法潜在存在的问题。
3,能否设计一个比DETR更简单的
框架。

Max-Deeplab
自动驾驶之心
方法总结:
1,Dual-path transformer: 双路的Transformer 结构。
2,Stacked decoder: 堆叠式的解码器
P2M Attention / M2P Attention / M2M Attention
3,Pure-Mask Output heads: 直接输出Mask,作为损失函数。
4,Auxiliary losses: 辅助损失函数
4.1: Instance discrimination loss
4.2: Semantic segmentation
4.3: Mask-ID cross-entropy loss

Max-Deeplab
自动驾驶之心

Max-Deeplab
自动驾驶之心

MaskFormer
自动驾驶之心
研究动机:
1,重新思考语义/全景分割问题
2,是否Pure Mask的监督就能训练好DETR-based 的分
割算法。
3,Query-based 的语义分割方法能否战胜FCN-based
的密集预测方法。

MaskFormer
自动驾驶之心
方法:
1,修改DETR;去掉复杂的FPN
Decoder,增加了一个Pixel Decoder。
2,直接使用Mask Loss,去掉了复杂
的Box Loss。
3,直接把object query embedding 与
高分辨率的特征做内积输出对应的分
割掩码。

MaskFormer
自动驾驶之心

MaskFormer
自动驾驶之心

K-Net
自动驾驶之心
研究动机:
1,如何构建一个Universal 的分割框架,
能同时做三个不同的分割任务,并且可以
去掉预测框?
2,如何用统一的方式表征不同的分割任
务?
3,如何在建模全景分割的时候可以使得
Thing和Stuff 可以互相促进?

K-Net
自动驾驶之心
方法:
1,Initial Kernel From FPN prediction kernel.
2,Group Feature Assembling / Adaptive Feature Update/ Kernel Interaction.
3,Cascaded Architecture with Pure Mask-based Hungarian Assignment.

K-Net
自动驾驶之心

K-Net
自动驾驶之心

Mask2Former
自动驾驶之心
研究出发点:
1, 探索是否存在一个Universal的框架可以使得各个分割任务上取
得最好的效果。
2, 探索一些优化的工程技巧来把性能进一步地提升。

Mask2Former
自动驾驶之心
具体的方法:
1,Masked attention: 使用Masked Attention 使得训练的时候attention 更关注于前景目标上。
2,High-resolution features:使用高分辨特征来出最终掩码,使用多尺度的特征做Cross Attention。
3,Improving training efficiency:使用点监督的方式来优化训练时的显存。

Mask2Former
自动驾驶之心

Mask2Former
自动驾驶之心

Mask2Former
自动驾驶之心

kMax-Deeplab
自动驾驶之心
研究动机:
1,使用K-Means的思想来替代掉Cross Attention。
2,提出先聚类,在过self-attention的Cross Attention 设
计。

kMax-Deeplab
自动驾驶之心
方法:
1,类似于Mask2Former的设计。
2,axial block 作为 enhanced pixel
decoder。

kMax-Deeplab
自动驾驶之心

kMax-Deeplab
自动驾驶之心

Outline
1,背景介绍
2,基于Transformer的检测与分割框架的总体架构设计 (重点)
3,基于Transformer的检测方法介绍 (重点)
4,基于Transformer的语义/实例/全景分割方法介绍 (重点)
5,总结与代码实战 (重点)
自动驾驶之心

总结
自动驾驶之心
Detection
1,Deformable DETR: Deformable Transformers for End-to-End Object Detection
(Sparse key and value feature sampling)
2,Sparse R-CNN: End-to-End Object Detection with Learnable Proposals
(Use RoI feature to refine Query)
3,Conditional DETR for Fast Training Convergence
(Add positional information into query)
4,DAB-DETR: Dynamic Anchor Boxes are Better Queries for DETR
(Add box information into query)
5,DETRs with Collaborative Hybrid Assignments Training
(Add one to many assignment for better feature localization)

总结
自动驾驶之心
Segmentation
1, MaX-DeepLab: End-to-End Panoptic Segmentation with Mask Transformers
(First direct mask prediction with two-path transformer)
2, MaskFormer: Per-Pixel Classification is Not All You Need for Semantic Segmentation
(Pure mask classification loss is good enough)
3, K-Net: Towards Unified Image Segmentation
(Unified kernel updating and interaction for three different image segmentation)
4, Masked-attention Mask Transformer for Universal Image Segmentation
(Universal MaskFormer using mask cross attention)
5, kMaX-DeepLab: k-Means Mask Transformer
(K-mean operation to replace cross attention in maskformer)

代码实战
自动驾驶之心
1, Conditional DETR for Fast Training Convergence
2, Sparse R-CNN: End-to-End Object Detection with Learnable Proposals
3, K-Net: Towards Unified Image Segmentation
4, Masked-attention Mask Transformer for Universal Image Segmentation
5, kMaX-DeepLab: k-Means Mask Transformer
Talk is Cheap, Show me the Code ! ! !

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
70

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-a24955a1 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 第2节 基于Deep Learning的视觉分割与检测方法

主 讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第二讲: 基于 Deep Learning 的视觉分割与检测方法

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

Outline
1,两阶段检测与分割算法
2,单阶段检测与分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

Goal Of This Lecture
1,理解和掌握基础的目标检测算法。(重点)
2,理解和掌握基础的语义分割算法。(重点)
3,理解和掌握基础的实例分割算法。(重点)
4,理解和掌握基础的点云分割算法。(重点)
5,系统总结与梳理Transformer之前的一些常用分割方法。
自动驾驶之心

Outline
1,两阶段检测与实例分割算法
2,单阶段检测与实例分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

两阶段检测与实例分割算法
自动驾驶之心Pics from cs148
1, Ross Girshick The King of Object Detection.
2, Main developer for two-stage object detection.
3, We also review several representative improvements.

两阶段检测与实例分割算法
自动驾驶之心
Object Detection what objects are in the image and where are they
Next Slides are from Ross Talk in CVPR and cs148
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.
1. 里程碑式的设计。
2. 极大缩短了Selective Search 等
方法的时间

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

两阶段检测与实例分割算法
自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.  两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.
Faster R-CNN
Region Proposal Network (RPN): Faster R-CNN introduced a new component known as the Region Proposal Network (RPN) that shares full-image
convolutional features with the detection network, thus enabling nearly cost-free region proposals. An RPN is a fully convolutional network that
simultaneously predicts object bounds and objectness scores at each position.
Shared Computation: By sharing the convolution computation between the region proposal task and the object detection task, Faster R-CNN
significantly improved the speed of the object detection pipeline.
Speed and Accuracy: Faster R-CNN provides a balance between speed and accuracy. While it's not as fast as some models like YOLO or SSD, it often has
higher precision, making it a popular choice when accuracy is a priority.
Anchor Boxes: Faster R-CNN introduced the concept of 'anchors'. An anchor is a box associated with each sliding window of the image, and at each
position, the model predicts multiple region proposals by adjusting the anchor boxes.
两阶段检测与实例分割算法

自动驾驶之心
A Unified Perspective For R-CNN and Its Variants.
Mask R-CNN
Mask Branch: Mask R-CNN introduces an additional parallel branch that outputs a binary mask for each RoI. This is in addition to the bounding box and
class label predictions that Faster R-CNN already does. This allows Mask R-CNN to effectively do instance segmentation, distinguishing individual objects
within instances of the same class.
RoIAlign Layer: A significant contribution of Mask R-CNN is the RoIAlign layer, which addresses an issue with the RoIPool operation used in Faster R-
CNN. RoIPool can cause misalignments between the extracted features and the input RoIs due to the quantization into discrete spatial bins. RoIAlign fixes
this by removing the harsh quantization, using bilinear interpolation instead to compute the exact values of the input features at four regularly sampled
locations in each RoI bin, and aggregating the result with max or average pooling.
Decoupled Class and Mask Prediction: Mask R-CNN decouples bounding box and mask prediction. Unlike methods that predict segmentation masks in
the space of bounding box proposals, Mask R-CNN predicts masks in the pixel space of the entire image, avoiding the competition among classes.
Generalization: The framework is general and flexible. It's not just limited to object instance segmentation, but can also be used for person keypoint
detection, 3D object detection, and other tasks that involve predicting a complex output.
两阶段检测与实例分割算法

自动驾驶之心
两阶段检测与实例分割算法
How to improve the two stage detection and instance segmentation?
如何提升两阶段检测与分割模型的准确度呢?
1, Cascade R-CNN: Delving into High Quality Object Detection, CVPR-2018
2, Path Aggregation Network for Instance Segmentation, CVPR-2018
3, Hybrid task cascade for instance segmentation, CVPR-2019

自动驾驶之心
Cascade R-CNN: Delving into High Quality Object Detection
Multi-Stage Object Detection: arrange multiple object detection stages sequentially, where each stage is trained with progressively more strict IoU
thresholds to improve the quality of the proposals. This makes the model robust against harder positive/negative samples.
Training Strategy: Each stage of the cascade is trained in sequence, with the output of each stage used as the input for the next. This allows each stage to
handle a narrower range of IoU overlaps, making the training process easier and improving the quality of the final predictions.
Resampling Strategy: The cascade structure also naturally addresses the class imbalance issue, a common problem in object detection. Each stage
operates on a refined set of proposals, which reduces the background samples and makes the training set more balanced.
Performance: Cascade R-CNN has demonstrated significant improvements in detection performance, especially in terms of the quality of the bounding
boxes (often measured in terms of the mean average precision at higher IoU thresholds).
两阶段检测与实例分割算法

自动驾驶之心
两阶段检测与实例分割算法 Path Aggregation Network for Instance Segmentation
Bottom-up Path Augmentation: Unlike traditional methods that only use a top-down pathway for feature aggregation,
PANet introduces a bottom-up path augmentation that enables the top-layer features to gather information from lower-
level features. This addresses a common weakness in pyramid feature networks, where high-level features can lack spatial
detail. The bottom-up path is intended to help retain low-level spatial information.
Adaptive Feature Pooling: PANet introduces an adaptive feature pooling layer, which pulls features from all pyramid levels
to use for predicting the category and box location for each region of interest. This effectively integrates context
information of different scales.
Fully-Connected Fusion: PANet proposes a fully-connected operation to replace the element-wise addition in FPN for
fusing features of different scales. This operation takes feature map

自动驾驶之心
Hybrid task cascade for instance segmentation
两阶段检测与实例分割算法
Multi-stage Cascading: Similar to Cascade R-CNN, HTC applies a multi-stage process where each stage addresses a
specific task of instance segmentation. The stages are organized in increasing order of complexity, starting with
bounding box detection, then object classification, and finally mask prediction.
Inter-task Dependencies: HTC explicitly models the inter-task dependencies, like the relationship between object
detection and mask prediction, across stages in the cascade. Information from earlier stages is utilized to help in the
tasks of later stages, thereby improving overall performance.

两阶段检测与实例分割算法
自动驾驶之心
Hybrid task cascade for instance segmentation

Outline
1,两阶段检测与实例分割算法
2,单阶段检测与实例分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

单阶段检测与实例分割算法
自动驾驶之心
- YOLO is still actively studied right now
- Not the focus of this course.

单阶段检测与实例分割算法
自动驾驶之心
Addressing Class Imbalance: In many object detection tasks, the dataset can be highly
imbalanced, i.e., the number of background samples (or easy negatives) can greatly outnumber
the positive samples. This imbalance can result in the classifier being overwhelmed by the large
number of easy negatives and thus perform poorly on the smaller number of positives.
Focal Loss Function: The Focal Loss function is designed to add a weighting factor to the cross-
entropy loss to decrease the loss contribution from easy negatives while increasing the
importance of correcting misclassified positives. It introduces a modulating factor to the
standard cross-entropy criterion, with the effect of down-weighting the loss assigned to well-
classified examples. This allows the model to focus more on hard, misclassified examples.

单阶段检测与实例分割算法
自动驾驶之心
RetinaNet: a single-stage object detector that uses Focal Loss. RetinaNet
employs a Feature Pyramid Network (FPN) backbone and a two-subnet fully
convolutional network, one subnet for classifying anchor boxes and another
for adjusting their locations.

单阶段检测与实例分割算法
自动驾驶之心
FCOS: Fully Convolutional One-Stage Object
Detection
No Anchor Boxes: One of the most significant aspects of FCOS is that it does away with the need for anchor boxes, which are a central
component of many popular detectors like Faster R-CNN, YOLO, and SSD. Anchor boxes are predefined shapes that the model uses as
reference points for predicting the presence of objects. The need for careful selection and tuning of these anchor boxes can complicate
the training process.
Fully Convolutional Design: FCOS maintains a fully convolutional design, with no separate subnets for different tasks as seen in some
other detectors. This design makes FCOS simpler and more straightforward to implement and understand.
Bounding Box Definition: Instead of using anchor boxes, FCOS defines a bounding box based on the distance from each location to the
four sides of the object. Each location on the feature maps predicts a bounding box by learning these four distances.

单阶段检测与实例分割算法
自动驾驶之心
FCOS: Fully Convolutional One-Stage Object
Detection
Centerness Measure: FCOS introduces a 'centerness' measure to down-
weight the impact of object locations away from the center. This reduces the
possibility of assigning one object to multiple locations and helps the model
to focus more on the central area of objects.
Performance: Despite its simplicity, FCOS performs competitively with other
state-of-the-art two-stage methods on the COCO benchmark.

单阶段检测与实例分割算法
自动驾驶之心
How to extend single stage detector for instance segmentation?
1, YOLACT Real-time Instance Segmentation, ICCV-2019
2, Mask Encoding for Single Shot Instance Segmentation, CVPR-2020
3, SOLO: Segmenting Objects by Locations, ECCV-2020
4, Conditional Convolutions for Instance Segmentation, ECCV-2020

单阶段检测与实例分割算法
自动驾驶之心
YOLACT Real-time Instance Segmentation
Speed and Efficiency: The biggest selling point of YOLACT is its speed. By changing the way instance segmentation is
traditionally handled, YOLACT is able to achieve real-time speeds, which is a significant advantage in many practical
applications, including autonomous driving, robotics, and video analysis.
Direct Mask Prediction: Unlike traditional instance segmentation approaches, which often involve predicting masks on
regions of interest and then stitching them together, YOLACT directly predicts a set of prototype masks in a fully
convolutional manner and then linearly combines these masks using per-instance mask coefficients to produce
instance-specific masks. This approach simplifies the instance segmentation process and contributes to the speed and
efficiency of the model.
Separate Prediction Branches: The model contains separate branches for predicting bounding boxes, class, and mask
coefficients, and these predictions are made in parallel

单阶段检测与实例分割算法
自动驾驶之心
Mask Encoding for Single Shot Instance Segmentation
Problem with Traditional Methods: Traditional instance segmentation methods usually employ a two-stage process, where the
first stage is object detection and the second stage is binary mask prediction. This two-stage process can be computationally
expensive and less efficient.
Mask Encoding: The authors propose a method where an instance mask is encoded as a compact code vector, which can be
directly predicted in a single-stage framework. The original mask can then be reconstructed from the code.
Code Prediction: The authors propose a simple yet effective scheme for code prediction. It transforms mask prediction into a
regression problem, which can be solved by an end-to-end trainable network.

单阶段检测与实例分割算法
自动驾驶之心
SOLO: Segmenting Objects by Locations
Simplicity and Directness: Unlike traditional instance segmentation methods which require predicting masks on
regions of interest (RoIs) or use anchor boxes, SOLO directly predicts the category and instance mask at each
location on a feature map, thereby simplifying the process and eliminating the need for RoIs or anchor boxes.
Matrix Representation: SOLO uses a matrix representation for instances, where instance masks are represented
as a matrix form in the spatial dimension of feature maps, and each instance corresponds to a single column in
the matrix.
Category and Instance Branches: The model uses separate branches for predicting category and instance
information, with each location on the feature maps associated with a fixed learned mask prototype.

单阶段检测与实例分割算法
自动驾驶之心
Conditional Convolutions for Instance Segmentation
Conditional Convolution: CondInst introduces the concept of conditional convolutions, where the convolutional filters are not fixed but
rather conditioned on each instance's specific features. This allows the model to generate unique, instance-specific filters for predicting
instance masks, which can effectively address the problem of overlap and interference between instances.
Dynamic Head: CondInst employs a dynamic head that can generate weights for the convolution kernels according to the location-specific
instance features. This is an improvement over static heads used in traditional methods where the weights are shared across different
locations.
Simplicity and Efficiency: The approach proposed in CondInst simplifies instance segmentation by directly predicting instance masks
without the need for proposals or ROI cropping operations, making it more efficient than many traditional instance segmentation methods.

Outline
1,两阶段检测与实例分割算法
2,单阶段检测与实例分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

自动驾驶之心
语义分割 Semantic Segmentation:
1. classifies each pixel in an image into a certain class
2. not only distinguishes the objects in an image but also
understands the boundaries of these objects at the pixel
level
3. instances of the same class of objects are not individually
labeled.
4. a dense prediction problem.
语义分割算法

语义分割算法
自动驾驶之心
DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution,
and Fully Connected CRFs
Deep Convolutional Nets: DeepLab uses deep CNNs, which have shown remarkable
performance in tasks such as image classification. The use of these deep nets allows for
learning complex features from input images.
Atrous Convolution: Also known as dilated convolution, atrous convolution allows the
model to control the resolution of feature responses computed by deep CNNs. This is
particularly useful for tasks such as semantic image segmentation where detailed
information at the pixel level is required.
Fully Connected Conditional Random Fields (CRFs): DeepLab uses fully connected CRFs
as a post-processing step. These CRFs help to refine the segmentation results, especially
around object boundaries. They can model the fine-grained structure of the image and
improve localization performance.

语义分割算法
自动驾驶之心
Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation
Encoder-Decoder Structure: DeepLabV3+ incorporates an encoder-decoder structure. The encoder module encodes multi-scale
contextual information, while the decoder module refines the segmentation results to recover the object boundaries. This combination
enables precise segmentation while maintaining high-level context.
Atrous Convolution: DeepLabV3+ uses atrous convolution (also known as dilated convolution) to explicitly control the resolution of
features in the encoder module, allowing it to work effectively with images of different scales.
Atrous Spatial Pyramid Pooling (ASPP): DeepLabV3+ uses ASPP at the output of the encoder to capture multi-scale context. ASPP
incorporates parallel atrous convolutional layers with different rates, allowing the model to capture a wide range of information.
Xception Architecture: The Xception model, which is an extension of the Inception

语义分割算法
自动驾驶之心
Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation

语义分割算法
自动驾驶之心
Pyramid Scene Parsing Network
Pyramid Pooling Module: The core of PSPNet is the Pyramid Pooling Module. This module applies pooling operations at different scales and then
concatenates the output. This method effectively captures global context information and aggregates different region-based context.
Auxiliary Loss: PSPNet uses an auxiliary loss during training, which is applied at an intermediate layer of the network. This helps to improve the learning
process and overall performance.
High-Level Feature Representation: PSPNet is built on top of a backbone deep convolutional neural network, like ResNet, to obtain high-level feature
representation. The Pyramid Pooling Module is attached to the last layer of the backbone network to take full advantage of its learned features.

语义分割算法
自动驾驶之心
Pyramid Scene Parsing Network

语义分割算法
自动驾驶之心
ICNet for Real-Time Semantic Segmentation on High-Resolution Images
Cascade Feature Fusion (CFF): ICNet uses CFF to combine features at various resolutions. By using CFF, the model can effectively leverage multi-
resolution features.
Spatial Pyramid Pooling (SPP): ICNet incorporates SPP to extract multi-scale features. The SPP module extracts features at different scales and
concatenates them together to provide a more comprehensive understanding of the image.
Efficiency: ICNet is designed with efficiency in mind. The model is designed to process most of the image at a low resolution while maintaining
high-level semantics in high-resolution, reducing computational cost and making it suitable for real-time applications.

语义分割算法
自动驾驶之心
Dual Pathway Architecture: The BiSeNet model uses a unique dual-pathway architecture. One path is designed for obtaining rich
semantic information, while the other is for fast low-level pixel information. The integration of these two paths allows for an excellent
trade-off between speed and accuracy.
Detail Branch and Context Branch: The dual pathway architecture consists of a detail branch, which captures detailed low-level
information, and a context branch, which captures high-level semantic information. The fusion of these two branches allows BiSeNet to
achieve precise segmentation.
Feature Fusion Module: This module combines features from both branches, ensuring that the network has access to both high-level
and low-level information when making predictions.
Guided Aggregation Layer: This layer guides the feature aggregation to further enhance the performance of the model.
BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation

语义分割算法
自动驾驶之心
BiSeNet: Bilateral Segmentation Network for Real-time Semantic Segmentation

Outline
1,两阶段检测与实例分割算法
2,单阶段检测与实例分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

全景分割算法
自动驾驶之心
全景分割 Panoptic Segmentation:
1. combines semantic segmentation and instance segmentation
to provide a comprehensive understanding of the scene.
2. labeling each pixel with a class label and an instance label.
3. panoptic segmentation assigns a semantic label (e.g., "car," "tree," "road") and differentiates multiple instances
of the same class (e.g., Car 1, Car 2). This means all pixels are assigned a class label, and pixels belonging to
"thing" classes (objects that are countable, like people, cars, etc.) are additionally distinguished into different
instances.
4. "panoptic" refers to "seeing everything," reflecting the aim of this task to integrate the strengths of both
semantic segmentation (which deals well with "stuff" classes, like sky, road, grass, etc.) that are amorphous and
uncountable, and instance segmentation (which handles "thing" classes well) that are countable.

全景分割算法
自动驾驶之心
Panoptic Feature Pyramid Networks
Single Network Backbone: Panoptic FPN uses a unified network structure, leveraging a shared backbone, for both semantic and
instance segmentation. This significantly reduces the complexity and computational overhead usually involved in dealing with two
separate tasks.
Sharing Parameters: Panoptic FPN shares parameters between the semantic segmentation and instance segmentation tasks, making
the model simpler and more efficient.
Heuristic Combination: The final panoptic segmentation results are obtained by combining the instance and semantic segmentation
results using a simple heuristic. This straightforward approach effectively addresses the problem of overlapping instances and class
labels.

全景分割算法
自动驾驶之心
Unified Architecture: UPSNet proposes a unified model to tackle both semantic segmentation and instance segmentation within the same network,
enabling better integration and performance for panoptic segmentation.
Panoptic Head: UPSNet introduces a unique panoptic head that predicts both semantic and instance segmentation. This head is designed to learn the
complex relationships between semantic and instance segmentation tasks.
Parameter-Free Instance-to-Panoptic Fusion: UPSNet introduces a novel, parameter-free module that fuses the instance and semantic segmentation
predictions. This fusion ensures a proper combination of both tasks and helps to reduce conflicts between them.
UPSNet: A Unified Panoptic Segmentation Network

全景分割算法
自动驾驶之心
Attention-guided Unified Network for Panoptic
Segmentation
Unified Architecture: The model is designed to tackle both semantic and instance
segmentation tasks within the same network. This unification allows for a more effective
learning of the complex relationships between the two tasks.
Attention Module: The network incorporates an attention module, which is designed to guide
the process of fusing the instance and semantic segmentation results. The attention module
provides a soft weighting scheme that assists the network in focusing on critical areas and
making more accurate predictions.
Consistent Representation: To reduce the discrepancy between the two tasks, the network
uses a consistent representation for instance and semantic segmentation tasks. This
representation aids in learning shared features and improves the overall performance.

全景分割算法
自动驾驶之心
Panoptic-DeepLab: A Simple, Strong, and Fast Baseline for Bottom-Up Panoptic
Segmentation
Single Model Achieves Strong Performance: Panoptic-DeepLab introduces a single, unified model that performs both semantic
segmentation and instance segmentation. This simplifies the architecture compared to previous methods that needed separate models or
branches.
Dual-ASPP and Dual-Decoder: The model uses dual atrous spatial pyramid pooling (ASPP) and dual-decoder. One ASPP and decoder is
for semantic segmentation, and the other for instance segmentation. This design provides multi-level features beneficial for both tasks.
Pixel-Assignment Head: This is a novel module that assigns pixels to instances, used for separating instances in the 'stuff' regions.
Simplicity and Efficiency: Despite its powerful performance, Panoptic-DeepLab has a relatively simple structure, which makes it easy to
understand and implement. Moreover, it's computationally efficient, making it suitable for practical applications.

全景分割算法
自动驾驶之心
Panoptic-DeepLab: A Simple, Strong, and Fast Baseline for Bottom-Up Panoptic
Segmentation

Outline
1,两阶段检测与实例分割算法
2,单阶段检测与实例分割算法
3,语义分割算法
4,全景分割算法
5,点云分割算法
自动驾驶之心

点云分割算法
自动驾驶之心
PointNet: Deep Learning on Point Sets for 3D Classification and
Segmentation
Directly Processes Point Clouds: PointNet takes raw point clouds as inputs, which is a departure from traditional methods that usually convert
point clouds into other representations like voxel grids or multi-view images.
Symmetry Function: PointNet utilizes a symmetric function (max pooling operation) to ensure that the output of the network remains the same
irrespective of the order of the points in the input point cloud. This is crucial because point clouds are inherently orderless.
Joint Alignment Network: The model uses a spatial transformer network (STN) to learn an affine transformation of the input points, making it
invariant to rotations and translations.
Classification and Segmentation: PointNet can perform both 3D classification tasks (predicting a single label for the whole point cloud) and 3D
segmentation tasks (predicting a label for each point).

点云分割算法
自动驾驶之心
PointWeb: Enhancing Local Neighborhood Features for Point Cloud Processing
Augmented Local Context: Unlike PointNet, which operates on each point independently, PointWeb augments the local context of each point by
exploring the relationships between neighboring points. This design helps capture local geometric structures, leading to better feature representations.
Adaptive PointWeb: PointWeb utilizes an adaptive module to construct a feature enhancing structure that explicitly models the pairwise correlations
among local points. This approach enhances the discriminative power of point features and provides more robust point cloud representations.
Maintains Permutation Invariance: Like PointNet, PointWeb also ensures permutation invariance by incorporating a symmetric function (max pooling
operation), as the order of points in the input point cloud is irrelevant.

点云分割算法
自动驾驶之心
PointGroup: Dual-Set Point Grouping for 3D Instance
Segmentation
Dual-Set Point Grouping: The primary innovation in PointGroup is the dual-set point grouping strategy. It groups the points based on semantic
labels and instance labels, respectively, allowing it to capture both the semantic and instance information.
Score-Based Grouping Criterion: PointGroup introduces a novel score-based criterion for the grouping operation, which measures the
confidence of a point belonging to a specific instance. This score guides the grouping process and helps distinguish between different instances.
Grouping and Ungrouping Operations: These operations help refine the instance prediction iteratively. The grouping operation clusters points
with high scores, while the ungrouping operation removes points with low scores from the clusters. This iterative refinement enhances the quality
of instance segmentation.

点云分割算法
自动驾驶之心
Cylindrical Projection: The authors propose to convert the point clouds into a cylindrical representation to better capture the geometry of
urban environments, which often feature vertical structures like buildings, poles, and trees.
Asymmetrical 3D Convolution: The convolution operation in this network is not identical in all dimensions. The authors design it in such a way
that it captures the inherent asymmetry in the data due to the cylindrical projection.
Multi-Task Learning: The proposed network is designed for multi-task learning. It can perform several perception tasks simultaneously, like
semantic segmentation, object detection, and instance segmentation.
High Efficiency: Despite the sophisticated design, the network architecture is highly efficient and can process large-scale 3D point clouds at a
high frame rate, making it suitable for real-time applications like autonomous driving.
Cylindrical and Asymmetrical 3D Convolution Networks for LiDAR-based
Perception

总结: Relationship with Transformer-based Approaches
自动驾驶之心
1, Modeling Global Context.
2, Modeling Instance Mask Representation.
3, Modeling Mask-Fusion For Panoptic Segmentation.
4, Encoder-Decoder Architecture.
5, Proposal Network Design.
6, One to Many Label Assignment.

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
67

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-c4e2d76e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 五、 分割方法在大模型与开放场景中的应用

主  讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第五讲: 分割方法在大模型与开放场景中的应用

公众号
B站
知识星球
视频号

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

Goal Of This Course
1,了解和掌握视觉基础模型/开放式词汇学习的基本概念、定义。
2,了解和掌握通用视觉基础大模型,骨干网络设计。
3,了解和掌握分割检测的基础模型与大模型。
4,了解和掌握开放式词汇学习在分割与检测中的应用。
5,了解和掌握视觉上下文学习模型的实现。
自动驾驶之心

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

背景知识介绍
自动驾驶之心
问题的概念与定义
1,视觉基础模型-Visual Foundation Model
如何高效地训练视觉基础模型,MIM(Mask Image Modeling),MPM (Mask Point
Modeling)
2,Visual Prompting 技术
视觉上下文学习,根据实际的提示词来进行对于任务的输出。
3,视觉语言模型-Vision Language Model,(VLM)
结合海量的视觉文本对,同时训练视觉模型和语言模型。
4,开放词汇学习-Open Vocabulary Learning
结合VLM模型以及大量的视觉文本对,进行开放式的场景理解(目标检测,语义分割等等)

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
https://kaiyangzhou.github.io/
Prompting 技术首先在NLP里面的
Language Model 出现。
通过给不同的提升(prompt),使得同
一个模型可以执行不同的任务。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
Foundational Models Defining a New Era in Vision: A Survey and Outlook

背景知识介绍
自动驾驶之心
Old days: one model for one purpose
Now: one model for multiple purposes
https://kaiyangzhou.github.io/
不同任务有不同的模型
多个任务共享同一个模型

背景知识介绍
自动驾驶之心
CLIP: Contrastive Language-Image Pre-training
对比式学习方法:CLIP采用了一种对比式学习的方法,通过将来自不同模态(图像和文本)的数据样本
进行比较,来学习图像和文本之间的相似性和差异性。这种方法使模型能够学习到丰富的语义关系。
大规模数据集:CLIP使用了大量的文本和图像数据,从互联网上采集而来,这使得模型可以在更广泛的
语境中学习语义关系。
多任务预训练:CLIP采用多个任务进行预训练,这些任务涵盖了图像和文本之间的不同关系,例如图像
分类、文本分类等,从而使模型学习到更多的语义表示。
零样本学习:CLIP的一个重要特点是可以进行零样本学习,即在没有见过的图像和文本组合上也能进行
准确的推理。

背景知识介绍
自动驾驶之心
Great Zero-shot Ability!!

背景知识介绍
自动驾驶之心
Zero-Shot Object Detection
Base Class:These classes’ labels and boxes are used in
training.
Novel Class:These classes’ labels and boxes are not
seen during the training.
Zero-shot Classification: Semantic Word Embeddings / Attributes
1, Statically Assigned Background (SB) Based Zero-Shot Detection
2, Latent Assignment Based (LAB) Zero-Shot Detection

背景知识介绍
自动驾驶之心
研究动机
1, 提出了Open Vocabulary Object Detection
的概念。
2, 提出了一种Grounding的预训练方法,把
novel class的信息在视觉特征上进行对齐。
3,在COCO-zero shot的测试集合上取得了
显著的提升。
Towards Open Vocabulary Learning: A Survey

背景知识介绍
自动驾驶之心
方法介绍:
1,学习视觉与语言特征的对齐:使用多模态预训练的
方法把视觉特征和语言特征做对齐。
2,使用Base类的数据进行训练一个检测器。
3,使用Base和Novel类的embedding一起进行测试。

背景知识介绍
自动驾驶之心
实验对比:
相比于之前Zero-Shot Detection的工作,Open Vocabulary Detection的结果有显著的提升。

背景知识介绍
自动驾驶之心
1, 首个探索把CLIP的知识蒸馏到
下游检测器上的工作。
2, 探索了不同的蒸馏策略,并构
建了新的open vocabulary的训练
设置条件。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
研究动机
1, 提出了Visual Prompting 的概念。
2, 提出了使用Image Inpainting的策略来做不同任务。
3, 构建了新的数据集,并使用基于MAE模型的策略直接回
归原始的图像表征。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
1,Vision Transformer Pre-Training
2,Visual Prompt Tuning
3,SAM:Segment Anything

视觉基础模型介绍
自动驾驶之心
研究动机:
1,使用原始的ViT 模型来探究Mask Image Modeling 在大
规模数据预训练上的效果。
2,研究发现使用75% masking的策略 也能取得比较好的
预训练效果。
3,原始的ViT 本身就是一个可以扩展的视觉大模型。

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
研究动机:
1,不同于其他的MIM做法,本论文仔细探索了不同的
reconstruction target的对于预训练模型的影响。
2,本论文发现使用HOG特征作为reconstruction target可以获得
更好的下游任务结果。

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
研究动机:
1,使用CLIP的特征作为reconstruction的target就能取得很好的结果。
(simply using
image-text aligned vision features as
the prediction targets in MIM scales up well and achieves
satisfactory performances on a broad range of downstream
benchmarks)
2,论文进行了大量的实验来验证这种预训练的有效性,包括各种下
游任务上表现。

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
Fine-tuning:
Huge Cost For Many Researchers
Prompt Engineering:
Hard to find a good prompt

视觉基础模型介绍
自动驾驶之心
具体实现:
1,插入一个learnable的token,进行joint tuning。
2,在多个下游的数据集上取得比CLIP显著提升的效果。

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
相比于COOP,增加了基于图像的先验

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心
Mask Decoder:
类似于Max-Deeplab Decoder的设计。
其输入是不同的形式Prompt:
ponts,box,text

视觉基础模型介绍
自动驾驶之心

视觉基础模型介绍
自动驾驶之心

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心
Towards Open Vocabulary Learning: A Survey-arxiv
1,Open Vocabulary Learning 相关的工作在近期的研究中属于热点问题。
2,在Detection/Segmentation/video/3D 任务上均有不少论文。

开放式词汇的目标检测与分割
自动驾驶之心
研究动机:
1,提出了使用图像分类数据集来增强Open Vocabulary Learning 并取得不错的效果。
2,提出了一种简单使用伪标签的策略来训练分类头部。

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心
研究动机:
1,通过可视化CLIP的特征,发现CLIP的视觉特征本身就
有聚类的效果。
2,可以直接使用冻住的CLIP的特征,做Open Vocabulary
Detection。

开放式词汇的目标检测与分割
自动驾驶之心
方法:
1,训练使用冻住的CLIP特征,同时训练RPN,RoI
head 等不同的组件。
2,测试的时候使用几何平均的方式把CLIP的视觉特
征和CLIP文本特征直接对齐,并融合两个不同支路
的分割结果。

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心
研究动机:
1,探索Diffusion Model 在 open vocabulary panoptic
segmentation上的应用效果。
2,提出了一种Frozen的DM+Mask2Former Head的结构
同时探索Grounding 能力和Open Vocabulary Proposal
Generation 的能力。
3,测试时同时融合CLIP视觉特征和学习到的query
embedding的特征。

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心

开放式词汇的目标检测与分割
自动驾驶之心
https://arxiv.org/abs/2306.15880

开放式词汇的目标检测与分割
自动驾驶之心
https://arxiv.org/abs/2306.15880
A Good Survey:Towards Open Vocabulary Learning: A Survey
https://arxiv.org/abs/2306.15880

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

视觉的上下文学习
自动驾驶之心
研究动机:
1,第一把Visual In Context Learning 在多个不同任
务的数据集上做work的论文。
2,采用Mask Image Modeling的策略去联合学习一
个大模型结构,可以做到根据输入的图像和任务输
出的结果,来得到对应的任务输出。
3,在多个不同的任务的数据集上进行联合训练,在
多个数据集取得了比其他大模型更好的结果。

视觉的上下文学习
自动驾驶之心
1, The first real in-context learning for 2D dense prediction tasks by
formulating the in-context learning as painting color on each pixel.
2, The key design is MIM and output color encoding for each task.
2.1, depth prediction: linear transform: [0, 10] -> [0, 255] , three
same channels images.
2.2, semantic seg: represent L classes as a 3-digit number with b-
base system.
2.3, keypoint detection: two channel as classification as semantic
seg and one channel as class-agnostic point localization. (Top-down
pose setting)
2.4, panoptic segmentation:
instance seg: Follow SOLO, divide the image into 16×20×20
blocks, assign the instance id by matching the center.
2.5, image restoration: no changes.

视觉的上下文学习
自动驾驶之心
Architecture:
1, ViT-Large. (MAE pretrained model)
2, Loss: smooth L-1 loss.
3, Trained on 8x8 A100 GPUs.

视觉的上下文学习
自动驾驶之心
1, Based on Painter with more focus on universal few shot
segmentation in a more generative and scale-up manner. (提出了两
个不同的改进方法:In-context coloring和Context ensemble)
2, In-context coloring:  propose a random coloring scheme. The
same color refers to either the same category or the same instance.
3, Context ensemble: ensemble more images/features to improve the
ability of in-context learning.
4, In-context tuning:
initialize a learnable image tensor as the input context.

视觉的上下文学习
自动驾驶之心
1, In-context coloring:  propose a random coloring scheme. The same color
refers to either the same category or the same instance.
2, Context ensemble: ensemble more images/features to improve the ability
of in-context learning.

视觉的上下文学习
自动驾驶之心

视觉的上下文学习
自动驾驶之心
研究动机:
1,第一个探索视觉上下文学习在点云数据上应用。
2,构建了一个新的数据集,并指定了多个不同的点云任务:
分割,去噪,旋转等等。
3,提出了一种Joint Sampling 模块来弥补直接使用Mask
Point Modeling 导致的信息泄露问题。

视觉的上下文学习
自动驾驶之心

Outline
1,背景知识介绍
2,视觉基础模型介绍 (重点)
3,开放式词汇的目标检测与分割(重点)
4,视觉的上下文学习(重点)
5,总结与代码实战(重点)
自动驾驶之心

总结与代码实战
自动驾驶之心
1, Large Vision Model:
2, Visual Language Model:
3, Open Vocabulary Object Detection / Segmentation:
4, Visual Prompting / Visual In-context Learning:

总结与代码实战
自动驾驶之心
1, Prompt Learning for Vision-Language Models, CVPR-2022
2, Images Speak in Images: A Generalist Painter for In-Context Visual Learning, CVPR-2023
3, Segment Anything, ICCV-2023
4, Open-Vocabulary Panoptic Segmentation with Text-to-Image Diffusion Models, CVPR-2023
5, Masked Autoencoders Are Scalable Vision Learners, CVPR-2022
Talk is Cheap, Show me the Code ! ! !

总结与代码实战
自动驾驶之心
推荐阅读:
1, On the Opportunities and Risks of Foundation Models.
2, Visual Prompting in CVPR-23 workshop. https://prompting-in-vision.github.io/.
3, A Survey on In-context Learning.
4, Foundational Models Defining a New Era in Vision: A Survey and Outlook

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
77

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-33b740c7 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 第六讲 三维视觉与自动驾驶场景中的应用

主  讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第六讲: 三维视觉与自动驾驶场景中的应用

公众号
B站
知识星球
视频号

Outline
1,背景知识介绍(重点)
2,基于Transformer的点云分割(重点)
3,基于Transformer的点云补全方法
4,基于Transformer的占据网络预测
自动驾驶之心

Goal of this course
1,理解和掌握基于Transformer的点云分割网络常用方法 (重点)
2,理解和掌握基于Transformer的点云补全网络常用方法
3,理解和掌握基于Transformer的占有网络常用方法
自动驾驶之心
由于这个方向比较新,目前的研究的内容不多,本讲主要以论文带读为主,不再进行论文的代码实战。

Outline
1,背景知识介绍(重点)
2,基于Transformer的点云分割(重点)
3,基于Transformer的点云补全方法
4,基于Transformer的占据网络预测
自动驾驶之心

背景知识介绍
自动驾驶之心
1,基于Transformer的点云预训练方法
1.1 监督学习:直接设计新的self-attention 模块通过搭建网络的方式来进行监督学习。
1.2 无监督学习:使用Mask Point Modeling的方式来进行重构点云的方式进行预训练。
2,基于Transformer的点云分割任务基础框架
1,直接把上诉的backbone扩展到室内场景。
2,采用类似于Query-based Detection/Segmentation的方法,类似的Meta-Architecture。

背景知识介绍
自动驾驶之心
1,提出了一种针对点云数据的新型的Self-Attention算子。
2,基于新提出的算子,搭建了Point Transformer结构。
3,在多个点云的场景理解的数据集上取得了SOTA的结果。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
在多个点云分类与点云分割
数据集上取得了领先的效果。

背景知识介绍
自动驾驶之心
与Point Transformer属于同时期的工作,也提出了一种基于Transformer的Point Cloud
Network 并在 多个任务上取得了领先的效果。

背景知识介绍
自动驾驶之心
1, positional embedding is discarded in the encoder.
2, Classification: feed the global feature two cascaded feed-forward neural networks LBRs (combining Linear,
BatchNorm (BN) and ReLU layers).
3, Segmentation / Normal Estimation: combine point feature and global feature for dense prediction.

背景知识介绍
自动驾驶之心
Offset-Attention: 基于Self-Attention的改进模块,计算了经过SA之后的特征差值。
PointNet++
Neighbor Embedding Architecture:
a local neighbor aggregation strategy

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
1, 第一个提出了Masked Point Modeling (MPM) 并在
点云的预训练上取得了不错的效果。
2,使用dVAE的方法把点云encode到visual token上,并
使用Transformer Encoder 去直接预测masked的token。
3,提出了Point Patch Mixing策略,并在出了Mask Point
Prediction 的同时在加上一个额外的Contrastive的损失函数。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
1,基于MAE的思路,该论文首次把MPM做的比较简单有效。
2,使用邻近点采样的策略,把整个patch的embedding送入
到Transformer里面去学习。
3,在多个下游任务上取得了领先的效果。

背景知识介绍
自动驾驶之心
1,和Point Bert 一样,使用Farthest Point
Sampling (FPS) 和 K-Nearest Neighborhood
(KNN) 对点进行采样。
2,Masking的策略和MAE 类似,也是使用了很高
比例的掩码策略。
3,损失函数使用L2 Chamfer Distance。
4,整个Transformer的架构是standard
Transformers。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
Depth aware Video Panoptic Segmentation (DVPS)
A Unified Task for Depth Prediction + Panoptic Segmentation in Video
The method should output Depth + Track id+ Segmentation Class for each Pixel in video clip
Metric:
DSTQ: Depth aware STQ
DQ(Depth Quality) * SQ(Segmentation Quality)  * AQ(Association Quality)
DVPQ: Depth aware VPQ: Depth Weighted version of VPQ

背景知识介绍
自动驾驶之心
(1) monocular depth estimation
(2)  video panoptic segmentation
STOA results on VPS datasets

背景知识介绍
自动驾驶之心
PolyphonicFormer: End-to-End Unified Query Modeling
Unified Query Modeling for
both Depth and  Panoptic
(Things and Stuff)
1, Backbone Feature Extractor
2, Panoptic Path
3, Depth Path
4,  Panoptic Path in next frame for
tracking.
1,第一个统一的DVPS框架。
2,使用每个query预测出来的Mask去同时更新query 特征以及 depth的特征。
3,显示地把每个segmentation的query和depth的query融合一起。

背景知识介绍
自动驾驶之心
Yuan, Li, Yang, Cheng, Zhang, Tong, Zhang and Tao, “PolyphonicFormer: Unified Query Learning for Depth-aware Video Panoptic Segmentation
”
Winner of the ICCV-2021 Semantic KITTI DVPS Challenge

Outline
1,背景知识介绍(重点)
2,基于Transformer的点云分割(重点)
3,基于Transformer的点云补全方法
4,基于Transformer的占据网络预测
自动驾驶之心

基于Transformer的点云分割
自动驾驶之心
1,受到图像的Swin Transformer的Window Attention的启发,本文提
出了基于3D window attention的Stratified Window Attention。
2,提出了可学习的Downsample和Upsample layer 用于更好地融合不
同尺度的特征。
3,提出了Contextual Relative Position Encoding,用于更好地编码
Window内部的位置信息。

基于Transformer的点云分割
自动驾驶之心

基于Transformer的点云分割
自动驾驶之心
三个不同的点云语义分割数据
集取得了领先的效果。
在两个不同的点云数据集上验证了实验模块
的有效性。

基于Transformer的点云分割
自动驾驶之心

基于Transformer的点云分割
自动驾驶之心
采用类似于Mask2Former中的masked attention的做法。

基于Transformer的点云分割
自动驾驶之心
主要贡献点:
- Query-based 3D instance segmenter.
- Compute similarity scores between individual instance
features and all point features in the point cloud.

基于Transformer的点云分割
自动驾驶之心

Outline
1,背景知识介绍(重点)
2,基于Transformer的点云分割(重点)
3,基于Transformer的点云补全方法
4,基于Transformer的占据网络预测
自动驾驶之心

基于Transformer的点云补全方法
自动驾驶之心
VoxFormer: Sparse Voxel Transformer for Camera-based
3D Semantic Scene Completion

基于Transformer的占据网络预测
自动驾驶之心

基于Transformer的点云补全方法
自动驾驶之心
Symphonize 3D Semantic Scene Completion with
Contextual Instance Queries

基于Transformer的点云补全方法
自动驾驶之心

基于Transformer的点云补全方法
自动驾驶之心

总结
自动驾驶之心
推荐阅读:
1,3D Vision with Transformers: A Survey
2,https://github.com/JeffWang987/OpenOccupancy OpenOccupancy: A Large
Scale Benchmark for Surrounding Semantic Occupancy Perception

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
40

<!-- course-full-migration:autodrive:首个基于Transformer的分割检测+视觉大模型视频课程-4449c8cd -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230908-首个基于Transformer的分割检测+视觉大模型视频课程 · 四、Transformer分割在少样本视频多模态场景中的应用

主  讲:Tiger
公众号:自动驾驶之心
基于Transformer的分割检测与视觉大模型
第四讲: Transformer分割在少样本/视频/多模态场景中的应用

自动驾驶之心
全栈知识矩阵
自动驾驶之心,专注自动驾驶与
AI
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量图文教程和
P
aper
分享
视频号
技术视频一站式分享

Outline
1,背景知识介绍。
2,基于Transformer的少样本分割和检测。
3,基于Transformer的视频分割和跟踪。(重点)
4,基于Transformer 的多模态分割任务。(重点)
5,代码实战。(重点)
自动驾驶之心

Goal Of This Course
1,了解少样本分割、视频分割、Referring 分割的定义和指标
2,理解和掌握Transformer在少样本检测与分割任务的常用方法。(重点)
3,理解和掌握Transformer在视频分割任务上的常用算法。(重点)
4,理解和掌握Transformer在Referring 分割任务上的常用算法。(重点)
5,理解和掌握代表性的一些方法的实现细节。
自动驾驶之心

Outline
1,背景知识介绍。
2,基于Transformer的少样本分割和检测。
3,基于Transformer的视频分割和跟踪。(重点)
4,基于Transformer 的多模态分割任务。(重点)
5,代码实战。(重点)
自动驾驶之心

背景知识介绍
自动驾驶之心
Few Shot Object Detection /Instance Segmentation / Semantic Segmentation
少样本检测 (few shot object detection):
1,探索Learning to learn的能力,即使用少量的样本也能使得检测
器/分割器快速适应于新的场景。
2,如图-1所示,少样本的检测的重点是关注于第二个阶段。
3,如何在第二个阶段快速地学习到新类别的知识是目前该领域的
研究重点。
For Support Images
N way K-shot,N 是类别,K是每个support 样本中的个数。

背景知识介绍
自动驾驶之心
基于Meta Learning 的Few Shot Object Detection 方法

背景知识介绍
自动驾驶之心
基于Transfer Learning的Few Shot Object Detection 方法

背景知识介绍
自动驾驶之心
基于Transfer Learning的Few Shot Object Detection 方法

背景知识介绍
自动驾驶之心
少样本分割:Few Shot Segmentation

背景知识介绍
自动驾驶之心
Prior Guided Feature Enrichment Network for Few-Shot Segmentation

背景知识介绍
自动驾驶之心
视频语义分割 Video Semantic Segmentation:
1. classifies each pixel in an image into a certain class along the video.
2. explore the temporal segmentation consistency.
视频实例分割 Video Instance Segmentation:
1. Segment and track foreground object in pixel level.
2. explore the temporal consistency and instance ID consistency.
3. more complex than image instance segmentation because it needs to handle object motion,
changes in appearance, occlusions, and the temporal consistency of labels across frames.
4. algorithm also needs to associate the segmented instances in the current frame with those in
the previous frames to maintain their identities.

背景知识介绍
自动驾驶之心
视频全景分割 Video Panoptic Segmentation
1. identify and classify every pixel in every frame of a video sequence and maintain the identities of
instances (individual objects) across the different frames.
2. is a complex task due to the need to handle motion, changes in appearance, occlusions, and maintaining
temporal consistency of labels across frames.
.

背景知识介绍
自动驾驶之心
Mask Track R-CNN
1,扩展Mask-RCNN到Video领域。
2,对每个RoI 单独加一个Tracking Head来
学习每个实例的判别信息。

背景知识介绍
自动驾驶之心
Mask Propagation:
1, 使用DCN + instance-wised Attention 融合每帧的特征。
2, 使用了High Resolution Refinement 模型进一步 产生更加细粒度的掩码。

背景知识介绍
自动驾驶之心
1,Video Panoptic Quality:VPQ:把PQ扩展到Spatial Temporal 维度。
2,VPSNet:
1,Top-Down 全景分割框架。
2,增加了额外的光流网络来融合多帧信息。
3,增加了额外的基于注意力机制来进一步提升模型的性能。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
核心贡献:
1,重新思考了VPS任务的指标,本文提出了一个解释性更强的指标。
STQ。
2,增加了两个更加专注于Tracking的数据集:KITTI-STEP和MOT-STEP。

背景知识介绍
自动驾驶之心

背景知识介绍
自动驾驶之心
核心贡献:
1,提出了一个更大更通用的视频全景分割数
据集,VIPSeg。
2,提出了一种基于Kernel的Spatial Temporal
VPS 模型。

背景知识介绍
自动驾驶之心
具体做法:
1,修改Panoptic FCN 网络,使其可以适用于多帧视频输入与输出。
2,前后两帧的Tracking 采用计算 Thing Kernel 的相似性来进行 instance id 的
传播。

Outline
1,背景知识介绍。
2,基于Transformer的少样本分割和检测。
3,基于Transformer的视频分割和跟踪。(重点)
4,基于Transformer 的多模态分割任务。(重点)
5,代码实战。(重点)
自动驾驶之心

基于Transformer的少样本分割和检测
自动驾驶之心
1,Meta-DETR: Image-Level Few-Shot Detection with Inter-Class Correlation Exploitation-PAMI-2022
2,Few-Shot Segmentation via Cycle-Consistent Transformer-NeurIPS-2021
3,Mask Matching Transformer for Few-Shot Segmentation-NeurIPS-2022

基于Transformer的少样本分割和检测
自动驾驶之心
1,首个探索DETR-like的检测器在Few Shot Object Detection上的工作。
2,相比于之前CNN based 使用检测框做support example,这个工作直接使
用全图的support 图像 来增强 query image 的特征。

基于Transformer的少样本分割和检测
自动驾驶之心
CAM:
1, Feature Extraction: A Shared Multi-Head Self-Attention and RoI
Align, (using generated class agnostic boxes).
2, Feature Matching:  Eq-1 and Eq-2.
3, Encoding Matching:  add position information into the query

基于Transformer的少样本分割和检测
自动驾驶之心

基于Transformer的少样本分割和检测
自动驾驶之心
1, 系统地回顾了现有的few shot segmentation的方法,并提出了一种使得query 和 support
image 分割效果可以同时(cycle-consistent)获得增益的策略。
2, 使用了Transformer 架构来增强query 和support 图像特效的匹配准确度。

基于Transformer的少样本分割和检测
自动驾驶之心

基于Transformer的少样本分割和检测
自动驾驶之心

基于Transformer的少样本分割和检测
自动驾驶之心
研究动机:
1, 尝试解耦 分割任务和匹配任务,进而把Few Shot
Segmentation 和Query-based 的 Segmentation 方
法结合。
2, 把基于特征匹配的方法建模成为基于Mask
Proposal 匹配的方法。

基于Transformer的少样本分割和检测
自动驾驶之心
1. MaskFormer as Strong Baseline。
2. 提出Cross Align 方法来把Query Image 中
的Mask Proposal 和 Support Image 的特征
进行匹配。

基于Transformer的少样本分割和检测
自动驾驶之心

Outline
1,背景知识介绍。
2,基于Transformer的少样本分割和检测。
3,基于Transformer的视频分割和跟踪。(重点)
4,基于Transformer 的多模态分割任务。(重点)
5,代码实战。(重点)
自动驾驶之心

基于Transformer的视频分割和跟踪
自动驾驶之心
研究动机:
1,先前的VIS 方法流程复杂并且繁琐,能否有一种
更加简单的解法做VIS?
2,使用Transformer 编解码结构+Object Query 是
否能可以简化VIS过程。
3,使用Object Query 去代表一个在较短的帧内部
已经Tracked的实例。

基于Transformer的视频分割和跟踪
自动驾驶之心
设计方法:
1,spatial-temporal transformer
encoder.
2,shared query decoder.
3,post-process with instance
sequence segmentation via 3D
conv

基于Transformer的视频分割和跟踪
自动驾驶之心
VisTR 开启了使用Transformer结构做视频分割的
后续一系列的工作。
很多基于Transformer的VIS 工作都采用了一个
object query 共享多帧特征的输入。

基于Transformer的视频分割和跟踪
自动驾驶之心
1, Joint spatiotemporal masked attention.
2, Joint spatiotemporal mask prediction.

基于Transformer的视频分割和跟踪
自动驾驶之心
The problems of current Video Panoptic Segmentation (VPS):
1. Complex and  hand-crafted Pipeline for VPS.
2. Need the post process or offline tracking.
3. Need optical flow learning and warping.
4. Tackle the segmentation and tracking with specific task head.
研究动机:使用Kernel-based 方法来做VPS 任务

基于Transformer的视频分割和跟踪
自动驾驶之心
作者发现直接用Kernel based的方法(K-Net)中的Kernel
去做Tracking 效果就很好

基于Transformer的视频分割和跟踪
自动驾驶之心
➢ Learning the Kernel Association Embedding
We propose to learn the kernel association embedding on thing kernels.
v kernels in key frame are matched with k kernels (k+ positative,
k− negative) in reference frames via  a  temporal contrastive loss

基于Transformer的视频分割和跟踪
自动驾驶之心
➢ Learning to Link Kernels.
We force to link the kernels along tracking heads for thing
kernel via MSHA to learn the correspondence within thing kernels.
➢ Learning to Fuse Kernels.
We propose to fuse the kernel at the last stage of K-Net via
kernel update to improve temporal segmentation consistency.

基于Transformer的视频分割和跟踪
自动驾驶之心
New state-of-the art results on VPS datasets. Table.2 and Table.3
Best performance and GFlops Trade-off
on KITTI-STEP (a) and Cityscapes VPS (b).

基于Transformer的视频分割和跟踪
自动驾驶之心
Visual Results of Video K-Net on Youtube-VIS-2019 validation set.
Top: input images. Bottom: Predicted Mask.
The same color represents the same instance
Considerable results on VSS and VIS datasets. (Table-4 on VSPW and Table-5 on YouTube-VIS)

基于Transformer的视频分割和跟踪
自动驾驶之心

基于Transformer的视频分割和跟踪
自动驾驶之心
The problems of Video Segmentation Tasks:
不同的视频分割方法通常使用不同的算法和架构。
Current Video Segmentation Tasks. (from A Survey on Deep Learning Technique for Video Segmentation)
Tubeformer:尝试使用同一个网络结构来解决不同的视频分割任务。

基于Transformer的视频分割和跟踪
自动驾驶之心
提出了Hierarchical dual-path transformer Block:
1. latent dual-path transformer:
2. global dual-path transformer:

基于Transformer的视频分割和跟踪
自动驾驶之心

基于Transformer的视频分割和跟踪
自动驾驶之心

基于Transformer的视频分割和跟踪
自动驾驶之心
1,统一了online和semi-line的视频分割方法。
2,提出了cross tube的对比学习损失,使得跟踪更一致。
3,在多个不同的视频分割任务上取得了领先效果。

Outline
1,背景知识介绍。
2,基于Transformer的少样本分割和检测。
3,基于Transformer的视频分割和跟踪。(重点)
4,基于Transformer 的多模态分割任务。(重点)
5,代码实战。(重点)
自动驾驶之心

基于Transformer 的多模态分割
自动驾驶之心
Referring Expression Segmentation:
aims to generate a segmentation mask for the object described by a given language expression
Referring Video Object Segmentation:
segment a specific object in a video sequence given a natural language description. This task builds upon video object segmentation but introduces an
additional language reference to precisely identify the object of interest.

基于Transformer 的多模态分割
自动驾驶之心
方法:
1,采用Encoder Fusing的策略,但是使
用了Vision Transformer作为骨干网络。
2,使用Two-Stream + pixel gated 融合
的方式进而增强多模态的特征表达。

基于Transformer 的多模态分割
自动驾驶之心

基于Transformer 的多模态分割
自动驾驶之心
研究动机:
1,如何简化先前的两阶段的Referring Video 分割方法。
2,如何使用query based video segmentation方法和Referring 分
割方法想结合。
3,如何建模更好的时序特征和语言特征的对齐。

基于Transformer 的多模态分割
自动驾驶之心

基于Transformer 的多模态分割
自动驾驶之心

代码实战
自动驾驶之心
1,End-to-End Video Instance Segmentation with Transformers-CVPR-2021
2,Video K-Net: A Simple, Strong, and Unified Baseline for Video Segmentation-CVPR-2022
3,Mask2Former-VIS, arxiv
4,LAVT: Language-Aware Vision Transformer for Referring Image Segmentation-CVPR-2022
Talk is Cheap, Show me the Code ! ! !

自动驾驶与计算机视觉
日常干货分享
加入自动驾驶之心知识星球,
获取更多硬核干货
公众号
知识星球
自动驾驶与
AI
全栈技术学习
+
领域大咖交流
+
职位内推! 58

## 推荐学习资源

- [动手学深度学习：语义分割章节（在线版）](https://zh.d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html)
- [FCN 论文 (arXiv:1411.4003)](https://arxiv.org/abs/1411.0406)
- [U-Net 论文 (arXiv:1505.04597)](https://arxiv.org/abs/1505.04597)
- [Segment Anything (arXiv:2304.02643)](https://arxiv.org/abs/2304.02643)

## 关联技能点

→ `cv-det`、`cv-feature`、`cv-track`、`ocr`、`pointcloud`、`bev`
