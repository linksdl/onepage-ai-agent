+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图像分割"
skill_id = "cv-seg"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "图像分割：语义/实例/全景分割的区别、转置卷积与上采样、FCN 全卷积网络、U-Net 编解码跳连，并延伸到 Mask R-CNN、DeepLab 与 Segment Anything(SAM)。以动手学深度学习语义分割章节为主体，含公式、图、代码与面试追问链。"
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
- **Q：FCN 为什么用转置卷积？** → 需要把低分辨率特征图上采样回原图尺寸做逐像素预测。
- **Q：SAM 的意义？** → 大规模预训练的通用分割模型，支持点/框提示，零样本泛化到各类分割任务。

## 推荐学习资源

- [动手学深度学习：语义分割章节（在线版）](https://zh.d2l.ai/chapter_computer-vision/semantic-segmentation-and-dataset.html)
- [FCN 论文 (arXiv:1411.4003)](https://arxiv.org/abs/1411.0406)
- [U-Net 论文 (arXiv:1505.04597)](https://arxiv.org/abs/1505.04597)
- [Segment Anything (arXiv:2304.02643)](https://arxiv.org/abs/2304.02643)

## 关联技能点

→ `cv-det`、`cv-feature`、`cv-track`、`ocr`、`pointcloud`、`bev`
