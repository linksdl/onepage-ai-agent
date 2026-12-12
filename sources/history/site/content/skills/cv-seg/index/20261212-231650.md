+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图像分割"
skill_id = "cv-seg"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "语义/实例/全景分割、U-Net/Mask R-CNN/SAM"
math = false
source = "sources/content/skills/cv-seg.md"
+++

# 图像分割

> **等级**：基础 ｜ **子领域**：计算机视觉 ｜ **技能 ID**：`cv-seg`

## 技能概述

语义/实例/全景分割、U-Net/Mask R-CNN/SAM

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 2D图像分割.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 图像分割高频知识点.md | MD |
| AI Basics/动手学计算机视觉 | 9-segmentation-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 13-instance-segmentation.ipynb | IPYNB |
| AI Basics/动手学深度学习 | 第九章_图像分割.md | MD |
| AI Basics/动手学深度学习 | modify_log.txt | TXT |
| AI Basics/动手学自然语言处理 | 第12章-语义分析.ipynb | IPYNB |
| AI Basics/动手学机器学习 | spamSample1.txt | TXT |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第11章 语义分割/.ipynb_checkpoints/11-semantic-segmentation-checkpoint.ipynb`（sha `59d546ea84a6`）· 11-semantic-segmentation-checkpoint

语义分割是计算机视觉中的一个基础核心问题，也是一项具有挑战性的视觉识别任务。简单来说，语义分割的目标是为一张图像的每个像素预测一个类别标签，即它是一种像素级别的“图像分类”，如图 11-1 所示。需要注意的是，与第9章中所介绍的无监督图像分割有所不同，语义分割得到的分割是具有语义性的，每个分割对应于给定的标注集中的一个类别。如图 11-2 所示，其中粉红色和玫红色的分割分别对应于“人”和“马”这两种类别。用数学语言来描述语义分割的问题即是：定义图像空间$\mathcal{I}$和预定义的类别集合$\mathcal{C}$。给定数据集$\mathcal{D} = \{(\mathbf{I}^{(n)},\mathbf{Y}^{(n)})\}_{n=1}^N$，其中$\mathbf{I}^{(n)}\in \mathbb{I}$是数据集中的第$n$张图像，$\mathbf{Y}^{(n)}$是这张图像对应的类别标签图（label map），类别标签图中的第$i$个元素$y_i^{(n)}\in\mathcal{C}$是图像中第$i$个像素的类别标签；语义分割的任务是从$\mathcal{D}$中学习得到一个从图像空间到类别标签图空间的映射$f:\mathbb{I} \rightarrow \mathbb{Y}$，其中$\forall n, \mathbf{Y}^{(n)} \in \mathbb{Y}$，从而给定任意一张测试图像$\mathbf{I}$，我们可以用学习得到的映射函数$f$预测其标签：$\hat{\mathbf{Y}}=f(\mathbf{I})$。与图像分类类似，这个学习过程需要建模条件概率$p(\mathbf{Y}|\mathbf{I})$，则$\hat{\mathbf{Y}}=f(\mathbf{I})=\arg\max_{\mathbf{Y}\in\mathcal{Y}}p(\mathbf{Y}|\mathbf{I})$。语义分割能够提供像素级别的类别信息，因此在实际场景中有很多应用，如自动驾驶、缺陷检测、医学影像辅助诊断等。
<center>
    <img style="border-radius: 0.3125em;"
" width=600>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图11-1 语义分割是一种像素级的分类任务。</div>
</center>

<center>
    <img style="border-radius: 0.3125em;"
" width=300>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图11-2 语义分割示例。</div>
</center>

在这一章中，我们将在基于深度学习的图像分类的基础上实现语义分割。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第12章 目标检测/.ipynb_checkpoints/12-object-detection-checkpoint.ipynb`（sha `58e3ee534871`）· 12-object-detection-checkpoint

R-CNN是基于深度学习进行目标检测的开山之作，其流程如图 12-4 所示，可大致分为以下几个步骤：

1. 从每张输入图像提取1000~2000个候选区域（RoI，region of interest），即上述的候选窗口；
2. 利用深度卷积神经网络（CNN）提取每个候选区域的特征；
3. 基于提取的深度卷积特征，利用SVM分类器对每个候选区域进行目标类别识别；
4. 基于提取的深度卷积特征，利用坐标回归器修正候选框位置。

<center>
    <img style="border-radius: 0.3125em;"
" width=600>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图12-4 R-CNN流程。</div>
</center>

R-CNN分为训练和测试两个阶段，这两个阶段大体上遵循上述步骤，但是略有不同。接下来，我们分别详细介绍R-CNN的训练和测试步骤。

在训练阶段，首先利用类别无关目标检测方法，如Selective Search[5]，在每张训练图像上提取1000～2000个候选区域。Selective Search是一个经典的类别无关目标检测方法。该方法先通过第9章中介绍的图像分割方法得到图像中的一些分割区域，然后基于区域特征，如颜色、亮度和纹理等，分层次合并区域，从图像中提取出可能包含有目标的候选区域。接着，把所有候选区域归一化成同一空间分辨率，如$227\times227$，然后再训练一个CNN网络用于提取这些候选区域的特征。训练这个CNN网络一般基于在ImageNet数据集上预训练好的主干网络，如Alexnet、VGG、ResNet等。训练时，需要先对每个候选区域指定其类别标签$u\in\mathcal{C}$。令第$n$张训练图像$\mathbf{I}^{(n)}$中的一个候选区域$R$内的像素集合为$\mathcal{R}$，首先找到与该候选区域$\mathcal{R}$重合度最高的一个真实边界框：$m^\ast=\arg\max_m\texttt{IoU}(\mathcal{R},\mathcal{B}^{(n,m)})$，其中$\mathcal{B}^{(n,m)}$表示真实边界框$\mathbf{b}^{(n,m)}$内的像素集合，该候选区域的类别标签$u$通过如下准则确定

$$u = \left\{\begin{matrix}
  c^{(n,m^\ast)} &  {\rm if} \texttt{IoU}(\mathcal{R},\mathcal{B}^{(n,m^\ast)})>0.5\\
  0 & {\rm otherwise}
\end{matrix}\right.$$

$u=0$说明该候选区域对应背景，因为没有任何一个真实边界框和它的重合度足够大。指定好每个候选区域的类别标签后，便可以基于该指定的类别标签训练CNN网络用于类别分类（训练方法参见第10章中介绍的基于深度学习的图像分类）。然后，利用这个训练好的分类网络提取候选区域的特征。基于CNN网络提取的特征，再对每一个类别训练一个SVM分类器，用于每个候选区域的类别标签预测。除此之外，R-CNN中还使用了边界框坐标的回归器，对候选区域的边界框（候选框）进行位置调整。这里需要对候选框的位置进行调整的原因是候选框的初始位置往往与真实边界框存在偏差。图 12-6显示了一

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第12章 目标检测/.ipynb_checkpoints/12. object detection-checkpoint.ipynb`（sha `55096932eba7`）· 12. object detection-checkpoint

随着我们朝着更完整的图像理解迈进，拥有更精确和详细的目标识别变得至关重要。在这种情况下，人们不仅关心对图像进行分类，还关心精确估计图像中包含的目标的类别和位置，这一问题被称为目标检测。目标检测是一个重要的计算机视觉任务。它由图像分类任务发展而来，区别在于不再只是对一张图像中的单一类型目标进行分类，而是要同时完成一张图像里可能存在的多个目标的分类和定位，其中分类是指给目标分配类别标签，定位是指确定目标的位置也即是外围边界框的中心点坐标和长宽。如图 12-1 所示，目标检测的任务是从该图像中识别出“狗”、“猫”和“鸭子”，并且将其框选出。目标检测也可以作为图像分割、图像描述、动作识别等更复杂的计算机视觉任务的研究基础。在这一章中，我们将一起学习目标检测的相关内容，并动手实现相应的功能。

<center>
    <img style="border-radius: 0.3125em;"
" width=300>
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图12-1 目标检测示例。</div>
</center>

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第12章 目标检测/.ipynb_checkpoints/12. object detection-checkpoint.ipynb`（sha `55096932eba7`）· 12. object detection-checkpoint

在这一章中，我们学习了目标检测的相关知识。我们回顾了目标检测的代表性模型——R-CNN家族的发展脉络，并一起动手实现了相应的功能。作为计算机视觉的重要任务，目标检测为图像分割动作识别等更复杂的计算机视觉任务奠定了基础。接下来，我们将学习图像语义理解中的另一个任务——实例分割。

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第9章 图像分割/.ipynb_checkpoints/9-segmentation-notebook-checkpoint.ipynb`（sha `58be99179231`）· 9-segmentation-notebook-checkpoint

平面设计师在对一些图像进行处理的时候，往往需要提取出图像中的某一个物体，如图 9-1 所示。这种技术被形象地称为“抠图”。“抠图”是图像分割的一个实际应用。在计算机视觉领域，图像分割是最古老也是被研究得最多的一个问题。根据是否基于人为给定的语义监督，图像分割可分为无监督图像分割和有监督图像分割。本章将聚焦于无监督图像分割，而有监督图像分割，包括语义分割和实例分割等，应归类于图像识别问题，将在后续章节介绍。无监督图像分割，其目的是把图像划分成若干互不相交的区域，使得具有相似特征的像素被划分到同一区域，不同特征的像素被划分到不同的区域（如图 9-2）。这一目标完全是通过挖掘图像内在结构信息实现，而不基于人为标注的语义类别，所以无监督图像分割是一个普适性的问题，其结果可以为解决高层视觉识别任务，如语义分割、目标检测、实例分割等，提供基础或者初始条件。

<center>
    <img style="border-radius: 0.3125em;"
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图9-1 “抠图”。</div>
</center>

在这一章中，我们将介绍两种具有代表性的无监督图像分割算法——基于K均值的图像分割算法和基于归一化图割的图像分割算法。
<center>
    <img style="border-radius: 0.3125em;"
    <br>
    <div style="color:orange;
    display: inline-block;
    color: #999;
    padding: 2px;">图9-2 图像分割示例。</div>
</center>

