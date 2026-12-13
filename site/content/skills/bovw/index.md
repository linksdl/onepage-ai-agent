+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "视觉词袋图像分类"
skill_id = "bovw"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 16:05"
version = 2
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

- [视觉词袋模型综述（BoVW, SIFT, SPM）](https://www.cs.cmu.edu/~efros/courses/LHV08/Lectures/BoVW.ppt)
- [Spatial Pyramid Matching 论文 (PAMI 2006)](https://www.cs.cmu.edu/~efros/courses/LHV08/Lectures/spatial_pyramid.pdf)
- [动手学计算机视觉（在线章节）](https://github.com/cnmlcn/handson-cv)
## 关联技能点

→ `cv-feature`、`cv-seg`、`vit`、`ml-cluster`、`ml-svm`
