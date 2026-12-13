+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图像分割"
skill_id = "cv-seg"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:02"
version = 5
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

<!-- course-full-migration:hcv:lesson11:start -->

## 动手学计算机视觉 · 第11章 语义分割

我们来看FCN-8s的代码实现。这里，我们选择ResNet101作为模型的主干网络.

```python
from torchvision import models

# 使用 ResNet101 作为主干网络，模型使用ImageNet预训练
pretrained_net = models.resnet101(pretrained='imagenet')
```

```python
import torch.nn as nn

# FCN-8s模型
class FCN8s(nn.Module):
    def __init__(self, num_classes):
        super(FCN8s, self).__init__()
        # 这里使用children()调用ResNet101的部分网络
        # 该深度特征图的大小为输入图像的1/8
        self.stage1 = nn.Sequential(*list(pretrained_net.children())[:-4])
        # 该深度特征图的大小为输入图像的1/16
        self.stage2 = list(pretrained_net.children())[-4]
        # 该深度特征图的大小为输入图像的1/32
        self.stage3 = list(pretrained_net.children())[-3]
        
        # 调整stage3输出的通道数
        self.scores1 = nn.Conv2d(2048, num_classes, 1)
        # 调整stage2输出的通道数
        self.scores2 = nn.Conv2d(1024, num_classes, 1)
        # 调整stage1输出的通道数
        self.scores3 = nn.Conv2d(512, num_classes, 1)
        
        # 对pool3与pool4、pool5的输出进行8倍上采样
        self.upsample_8x = nn.ConvTranspose2d(
            num_classes, num_classes, 16, 8, 4, bias=False)
        self.upsample_8x.weight.data = bilinear_kernel(
            num_classes, num_classes, 16) # 使用双线性 kernel
        
        # 对pool4和pool5融合的特征2倍上采样
        self.upsample_4x = nn.ConvTranspose2d(
            num_classes, num_classes, 4, 2, 1, bias=False)
        self.upsample_4x.weight.data = bilinear_kernel(
            num_classes, num_classes, 4) # 使用双线性 kernel
        
        # 对pool5的输出2倍上采样
        self.upsample_2x = nn.ConvTranspose2d(
            num_classes, num_classes, 4, 2, 1, bias=False)   
        self.upsample_2x.weight.data = bilinear_kernel(
            num_classes, num_classes, 4) # 使用双线性 kernel

        
    def forward(self, x):
        x = self.stage1(x)
        # s1 1/8
        s1 = x
        
        x = self.stage2(x)
        # s2 1/16
        s2 = x

        x = self.stage3(x)
        # s3 1/32
        s3 = x
                
        # 调整pool5输出特征图的通道数
        s3 = self.scores1(s3)
        # 进行两倍上采样
        s3 = self.upsample_2x(s3)
        
        # 调整pool4输出特征图的通道数
        s2 = self.scores2(s2)
        # 融合pool5、pool4的特征图
        s2 = s2 + s3
        
        # 调整pool3输出特征图的通道数
        s1 = self.scores3(s1)
        # 将s2两倍上采样
        s2 = self.upsample_4x(s2)
        # 融合特征图
        s = s1 + s2
        
        # 8倍上采样得到与原图像大小一致的特征图
        s = self.upsample_8x(s2)
        return s
```

```python
import os
import random
import cv2
import d2l.torch as d2l
from PIL import Image
import matplotlib.pyplot as plt

import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data import Dataset
from torch.autograd import Variable
from torchvision.transforms import transforms as tfs
```

根据原论文，使用Pascal Voc作为实验的数据集。

```python
# 数据集地址
# 请读者自行下载数据集
voc_root = './voc/VOCdevkit/VOC2012'

# 定义Pascal Voc类
class VOCSegDataset(Dataset):
    def __init__(self, train, crop_size, transforms):
        # 定义数据大小
        self.crop_size = crop_size
        # 定义数据增强类型
        self.transforms = transforms
        
        # 数据以及对应标签的读取
        data_list, label_list = read_images(voc_root, train=train)
        self.data_list = self._filter(data_list)
        self.label_list = self._filter(label_list)
        print('Read'+str(len(self.data_list))+'images')
        
    def _filter(self, images):
        return [im for im in images if 
                (Image.open(im).size[1] >= self.crop_size[0] and
                Image.open(im).size[0] >= self.crop_size[1])]
    # 定义数据如何进行传输
    def __getitem__(self,idx):
        img = self.data_list[idx]
        label = self.label_list[idx]
        # 读取图像
        img = cv2.imread(img)
        # 将图像通道从BGR转换成RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        label = cv2.imread(label)
        # 因为标签与像素点一一对应，因此也需要将其进行转换
        label = cv2.cvtColor(label, cv2.COLOR_BGR2RGB)
        # 进行数据增强
        img,label = self.transforms(img, label, self.crop_size)
        return img, label
    
    def __len__(self):
        return len(self.data_list)
```

我们对上述类中出现的部分函数进行实现。

```python
# 对上述数据集类的方法进行实现

# 读取数据集
def read_images(root, train=True):
    txt_filename = root + "/ImageSets/Segmentation/" \
        + ('train.txt' if train else 'val.txt')
    with open(txt_filename, 'r') as f:
        images = f.read().split()
    data = [os.path.join(root, 'JPEGImages', i + '.jpg') 
                                    for i in images]
    label = [os.path.join(root, 'SegmentationClass', i+'.png') 
                                    for i in images]
    return data, label

# 进行随机裁剪
def rand_crop(data, label, height,width):
    h, w, _ = data.shape
    top = random.randint(0, h - height)
    left = random.randint(0, w - width)
    # 裁剪数据
    data = data[top:top + height, left:left + width]
    # 裁剪标签
    label = label[top:top + height, left:left + width]
    return data, label

# 为图像增强时的像素点建立对应的标签
def image2label(im):
    data = np.array(im, dtype='int32')
    idx = (data[:,:,0] * 256 + data[:,:,1]) * 256 + data[:,:,2]
    return np.array(cm2lbl[idx], dtype='int64')

# 定义数据增强方法
def img_transforms(im, label, crop_size):
    im,label = rand_crop(im, label, *crop_size)
    im_tfs = tfs.Compose([
        tfs.ToTensor(),
        tfs.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    im = im_tfs(im)
    label = image2label(label)
    label = torch.from_numpy(label)
    return im, label

# 删除双线性插值函数中的输出
def bilinear_kernel(in_channels, out_channels, kernel_size):
    factor = (kernel_size + 1) // 2
    if kernel_size % 2 == 1:
        center = factor - 1
    else:
        center = factor - 0.5
    og = np.ogrid[:kernel_size, :kernel_size]
    filt = (1 - abs(og[0] - center) / factor) * \
        (1 - abs(og[1] - center) / factor)
    weight = np.zeros((in_channels, out_channels,
                       kernel_size, kernel_size), dtype='float32')
    weight[range(in_channels), range(out_channels),:,:] = filt
    return torch.from_numpy(weight)
```

接着，定义一些需要用到的全局变量，如类别信息等，并开始加载数据集，构建数据加载器。

```python
# Pascal Voc的类别
classes = ['background','aeroplane','bicycle','bird','boat',
           'bottle','bus','car','cat','chair','cow','diningtable',
           'dog','horse','motorbike','person','potted plant',
           'sheep','sofa','train','tv/monitor']

# colormap的数量与类别数对应，每一种类别都有其独一无二的颜色，便于绘制图像时进行观察
colormap = [[0,0,0], [128,0,0], [0,128,0], [128,128,0], [0,0,128],
            [128,0,128], [0,128,128], [128,128,128], [64,0,0], 
            [192,0,0], [64,128,0], [192,128,0], [64,0,128], 
            [192,0,128], [64,128,128], [192,128,128], [0,64,0], 
            [128,64,0], [0,192,0], [128,192,0], [0,64,128]]

# 读取数据和标签
data, label = read_images(voc_root)
num_classes = len(classes)

# 将colormap转换成类别
cm2lbl = np.zeros(256**3)
for i, cm in enumerate(colormap):
    cm2lbl[(cm[0]*256+cm[1])*256+cm[2]]=i

# 设置输入图像大小
input_shape = (320,480)
voc_train = VOCSegDataset(True, input_shape, img_transforms)
voc_test = VOCSegDataset(False, input_shape, img_transforms)
```

```python
#设置batch_size，生成数据加载器
BATCH_SIZE = 64
train_data = DataLoader(voc_train, batch_size=BATCH_SIZE, shuffle=True)
test_data = DataLoader(voc_test, batch_size=BATCH_SIZE)
```

先展示数据集中的部分图像与其对应的标签。

```python
for i, (img, label) in enumerate(voc_train):
    plt.figure(figsize=(10, 10))
    plt.subplot(221)
    plt.imshow(img.moveaxis(0, 2))
    plt.subplot(222)
    plt.imshow(label)  
    plt.show()
    plt.close()
    if i ==1:
        break
```

接着，编写相关函数实现计算mIoU。

```python
def _fast_hist(label_true, label_pred, n_class):
    mask = (label_true >= 0) & (label_true < n_class)
    hist = np.bincount(
        n_class * label_true[mask].astype(int) +
        label_pred[mask], minlength=n_class ** 2).reshape(
                                                n_class, n_class)
    return hist

def mIoU(label_trues, label_preds, n_class):
    # 计算mIoU
    hist = np.zeros((n_class, n_class))
    
    for lt, lp in zip(label_trues, label_preds):
        hist += _fast_hist(lt.flatten(), lp.flatten(), n_class)
        
    iu = np.diag(hist) / (hist.sum(axis=1) + 
                          hist.sum(axis=0) - np.diag(hist))
    mean_iu = np.nanmean(iu)

    return mean_iu
```

加载FCN-8s模型，并对其进行训练。

```python
device = device = torch.device('cuda' if torch.cuda.is_available() 
                               else 'cpu')

# 加载模型 
model = FCN8s(num_classes)
model.to(device)
model = nn.DataParallel(model)

# 设置优化器
optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, 
                            weight_decay=1e-4)

# 设置损失函数
criterion = nn.NLLLoss()
```

```python
# 由于没有验证集，这里每训练完一次模型便在测试集上进行测试

# 不显示无关信息
np.seterr(divide='ignore',invalid='ignore')

Epoch = 120
for epoch in range(Epoch):
    
    # 训练损失
    train_loss = 0
    # 训练mIoU
    train_mean_iu = 0
    
    # 开始训练
    model = model.train()

    for data in train_data:
        x = data[0].to(device)
        y = data[1].to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 获得模型预测概率分布
        outputs = model(x)
        # 获得模型预测的标签，大小为(b,n,h,w)
        outputs = F.log_softmax(outputs, dim=1)
        
        # 计算损失
        loss = criterion(outputs, y)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 记录损失
        train_loss += loss.item()
        
        # 获得预测标签
        label_pred = outputs.max(dim=1)[1].data.cpu().numpy()
        label_true = y.data.cpu().numpy()
        
        for lbt, lbp in zip(label_true, label_pred):
            # 返回每张图的pred和gt标签计算mIoU
            mean_iu = mIoU(lbt, lbp, num_classes)
            train_mean_iu += mean_iu
    

    # 测试损失
    eval_loss = 0
    # 测试mIoU
    eval_mean_iu = 0
    
    # 进行模型测试
    model = model.eval()
    
    for data in test_data:
        x_test = data[0].to(device)
        y_test = data[1].to(device)
        outputs_test = model(x_test)
        outputs_test = F.log_softmax(outputs_test, dim=1)
        
        loss = criterion(outputs_test, y_test)
        eval_loss += loss.item()
        
        label_pred = outputs_test.max(dim=1)[1].data.cpu().numpy()
        label_true = y_test.data.cpu().numpy()
        
        for lbt, lbp in zip(label_true, label_pred):
            mean_iu = mIoU(lbt, lbp, num_classes)
            eval_mean_iu += mean_iu
        
    epoch_str = ('Epoch: {}, Train Loss: {:.5f}, Train Mean IU: {:.5f},\
                 Valid Loss: {:.5f}, Valid Mean IU: {:.5f} '.format(
                epoch, train_loss / len(train_data), 
                train_mean_iu / len(voc_train), 
                eval_loss / len(test_data), 
                eval_mean_iu / len(voc_test)))
   
    print(epoch_str)
```

为了方便，在这里不展示具体的训练信息输出。接着，随机选择一些图像，并展示其真实标签与模型的预测标签。

```python
# 将预测的标签映射到colormap上
cm = np.array(colormap).astype('uint8')

def predict(im, label):
    im = Variable(im.unsqueeze(0)).cuda()
    out = model(im)
    pred = out.max(1)[1].squeeze().cpu().data.numpy()
    pred = cm[pred]
    return pred, cm[label.numpy()]

_, figs = plt.subplots(10, 3, figsize=(12, 10))

for i in range(10):
    x, y = voc_test[i]
    x.to(device)
    y.to(device)
    pred, label = predict(x, y)
    figs[i, 0].imshow(Image.open(voc_test.data_list[i]))
    figs[i, 0].axes.get_xaxis().set_visible(False)
    figs[i, 0].axes.get_yaxis().set_visible(False)
    figs[i, 1].imshow(label)
    figs[i, 1].axes.get_xaxis().set_visible(False)
    figs[i, 1].axes.get_yaxis().set_visible(False)
    figs[i, 2].imshow(pred)
    figs[i, 2].axes.get_xaxis().set_visible(False)
    figs[i, 2].axes.get_yaxis().set_visible(False)
```

<!-- course-full-migration:hcv:lesson11:end -->

<!-- course-full-migration:hcv:lesson13:start -->

## 动手学计算机视觉 · 第13章 实例分割

由于Mask R-CNN代码架构过于庞大，我们将直接调用相关接口进行效果展示。我们先导入必要的包。

```python
! git clone https://github.com/matterport/Mask_RCNN.git
! cd Mask_RCNN

import os
import sys
sys.path.append('Mask_RCNN')
os.chdir('./Mask_RCNN')
os.getcwd()

! python setup.py install

from mrcnn.config import Config
from mrcnn import model as modellib
from mrcnn import visualize
import cv2
import colorsys
import argparse
import imutils
import random
import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
```

接着，我们导入模型。这里，模型使用MS COCO数据集进行预训练。

```python
class SimpleConfig(Config):
    # 设定名称
    NAME = "coco_inference"
    # 设定GPU个数，指定每张GPU运行的图像张数
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    # MS COCO数据集的类别数
    NUM_CLASSES = 81
    
    
config = SimpleConfig()
config.display()
model = modellib.MaskRCNN(mode="inference", config=config, model_dir=os.getcwd())
model.load_weights("mask_rcnn_coco.h5", by_name=True)
```

最后，便可以使用Mask R-CNN进行实例分割。先导入一张图像，并使用Mask R-CNN对其进行实例分割。

```python
class_names = ['BG', 'person', 'bicycle', 'car', 'motorcycle', 
               'airplane','bus', 'train', 'truck', 'boat', 
               'traffic light', 'fire hydrant', 'stop sign', 
               'parking meter', 'bench', 'bird', 'cat', 'dog', 
               'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 
               'giraffe', 'backpack', 'umbrella', 'handbag', 'tie',
               'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
               'kite', 'baseball bat', 'baseball glove', 'skateboard',
               'surfboard', 'tennis racket', 'bottle', 'wine glass', 
               'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 
               'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 
               'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 
               'potted plant', 'bed', 'dining table', 'toilet', 'tv', 
               'laptop', 'mouse', 'remote', 'keyboard', 'cell phone', 
               'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 
               'book', 'clock', 'vase', 'scissors', 'teddy bear', 
               'hair drier', 'toothbrush']

image = cv2.imread('1.png')
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image = imutils.resize(image, width=512)
# 进行前向传播，获得预测结果
print("[INFO] making predictions with Mask R-CNN...")
result = model.detect([image], verbose=1)

r1 = result[0]
visualize.display_instances(image, r1['ROIs'], r1['masks'], r1['class_ids'], class_names, r1['scores'])
```

可以观察到，Mask R-CNN可以捕捉到每一个独立的物体，并使用一个掩模来描述出该物体的具体形状。

<!-- course-full-migration:hcv:lesson13:end -->

## 推荐学习资源

- [动手学深度学习：语义分割章节（在线版）](https://zh.d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html)
- [FCN 论文 (arXiv:1411.4003)](https://arxiv.org/abs/1411.0406)
- [U-Net 论文 (arXiv:1505.04597)](https://arxiv.org/abs/1505.04597)
- [Segment Anything (arXiv:2304.02643)](https://arxiv.org/abs/2304.02643)

## 关联技能点

→ `cv-det`、`cv-feature`、`cv-track`、`ocr`、`pointcloud`、`bev`
