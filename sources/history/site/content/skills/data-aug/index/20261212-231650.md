+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数据增强"
skill_id = "data-aug"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "Mixup/CutMix/RandAugment/AutoAugment、语义保持约束"
math = false
source = "sources/content/skills/data-aug.md"
+++

# 数据增强

> **等级**：基础 ｜ **子领域**：机器学习 ｜ **技能 ID**：`data-aug`

## 技能概述

Mixup/CutMix/RandAugment/AutoAugment、语义保持约束

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAIs/20250215-视觉语言导航！VLN算法与实战课程（视频+答疑） | 5. VLN中的数据策略.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/22 3.3_X-InstructBLIP.pdf`（sha `6b1b05909afc`）· 第13页

 X-InstructBLIP的数据集：
➢ 指令数据增强(Instruction Data Augmentation):
• 方法：three-stage-query data augmentation technique
X-InstructBLIP的训练
自动驾驶之心

### 来源：`AI Basics/DeepLearning-master/7 深度学习中的正则化.pdf`（sha `bf99af3af433`）· 第10页

深度学习：深度学习中的正则化 朱明超
1.4 作为约束的范数惩罚
考虑参数范数正则化的代价函数：
˜J(θ; X, y) = J(θ; X, y) + αΩ(θ) (22)
如果想约束 Ω(θ) < k，k 是某个常数，可以构造⼴义 Lagrange 函数：
L(θ, α; X, y) = J(θ; X, y) + α(Ω(θ) − k) (23)
该约束问题的解是：
θ∗ = arg min
θ
max
α,α≥0
L(θ, α) (24)
对于该问题，可以通过调节 α 与 k 的值来扩⼤或缩⼩权重的约束区域。较⼤的 α 将得到⼀个较⼩的约束区域；⽽较⼩的 α 将得到⼀个较⼤的约束
区域。
另⼀⽅⾯，重新考虑 1.1 和 1.2 中的正则化，正则化式等价于带约束的⽬标函数中的约束项。例如以平⽅损失函数和 L2 正则化为例，优化模型
如下:
J(θ; X, y) =
n∑
i=1
(yi − θ⊤xi)2
s.t.∥θ∥2 2 <= C
(25)
采⽤拉格朗⽇乘积算⼦法可以转化为⽆约束优化问题，即：
J(θ; X, y) =
n∑
i=1
(yi − θ⊤xi)2 + λ(∥θ∥2 2 − C) (26)
1.5 欠约束问题
机器学习中许多线性模型，如线性回归和 PCA，都依赖于矩阵 X ⊤X 求逆。如果 X ⊤X 不可逆，这些⽅法就会失效。这种情况下，正则化的许多
形式对应求逆 X ⊤X + αI，且这个正则化矩阵是可逆的。⼤多数正则化⽅法能够保证应⽤于⽋定问题的迭代⽅法收敛。
例如线性回归的损失函数是平⽅误差之和：(Xw − y)⊤(Xw − y)。
我们添加 L2 正则项后，⽬标函数变为 (Xw − y)⊤(Xw − y) + 1 2 αw⊤w。
这将普通⽅程的解从 w = (X ⊤X)−1X ⊤y 变为 w = (X ⊤X + αI)−1X ⊤y。
2 数据增强
2.1 数据集增强
数据集增强是解决数据量有限的问题，让机器学习模型泛化得更好的最好办法是使用更多的数据进行训练 (这在对象识别 (object detection) 问
题很有效)。
⽅法:
• 类别不改变，平移不变性。⽐如对图像的平移，旋转，缩放。
• 注⼊噪声，可以使模型对噪声更健壮 (如去噪⾃编码器)。
[11]: class Image(object):
def __init__(self, image):
self._set_params(image)
def _set_params(self, image):
self.img = image
self.row = image.shape[0] # 图像高度
self.col = image.shape[1] # 图像宽度
self.transform = None
def Translation(self, delta_x, delta_y):
"""
平移。
参数说明：
delta_x：控制左右平移，若大于 0 左移，小于 0 右移
10

### 来源：`AI Basics/DeepLearning-master/7 深度学习中的正则化.pdf`（sha `bf99af3af433`）· 第13页

深度学习：深度学习中的正则化 朱明超
3 训练方案
3.1 半监督学习
监督学习指训练样本都是带标记的。然⽽在现实中，获取数据是容易的，但是收集到带标记的数据却是⾮常昂贵的。半监督学习指的是既包含部分
带标记的样本也有不带标记的样本，通过这些数据来进⾏学习。在半监督学习的框架下，P (x) 产⽣的未标记样本和 P (x, y) 中的标记样本都⽤于
估计 P (y | x)。在深度学习的背景下，半监督学习通常指的是学习⼀个表⽰ h = f (x)，学习表示的目的是使相同类中的样本有类似的表示。
我们可以构建这样⼀个模型，其中⽣成模型 P (x) 或 P (x, y) 与判别模型 P (y | x) 共享参数，⽽不⽤分离⽆监督和监督部分。例如，我们可以这么
做深度学习下的半监督学习，在损失函数中同时考虑两部分损失，⼀部分是有监督损失，另⼀部分是⽆监督损失 (⽆监督标签为 Pseudo Label，即
直接取⽹络对⽆标签数据的预测的最⼤值为标签)。如果我们还⿎励⽹络学习数据内在的不变性，则可以构造⽆监督代价是对同⼀个输⼊在不同的
正则和数据增强条件下的⼀致性。即要求在不同的条件下，模型的估计要⼀致。
3.2 多任务学习
多任务学习是基于共享表⽰，把多个相关的任务放在一起学习的⼀种机器学习⽅法。当模型的⼀部分被多个额外的任务共享时，这部分将被约束为
良好的值，通常会带来更好的泛化能力。
从深度学习的观点看，底层的先验知识为：能解释数据变化的因素中，某些因素是跨多个任务共享的。
可以考虑对复杂的问题，分解为简单且相互独⽴的⼦问题来单独解决。做单任务学习时，各个任务之间的模型空间是相互独⽴的，但这忽略了问题
之间所富含的丰富的关联信息；⽽多任务学习便把多个相关的任务放在⼀起学习，学习过程中通过⼀个在浅层的共享表⽰来互相分享、互相补充学
习到的领域相关的信息，互相促进学习，提升泛化的效果。
多任务学习是正则化的⼀种⽅法，对于与主任务相关的任务，可以看作是添加额外信息，数据增强；与主任务不相关的任务，可以看作是引入噪音，
从⽽提⾼泛化。
图 1. 多任务学习框架⽰意图，A, B, C
三个任务共享底层。
3.3 提前终止
当训练次数过多时会经常遭遇过拟合，此时训练误差会随时间推移减少，⽽验证集误差会再次上升。提前终⽌ (Early Stopping) 是⼀种交叉验证
策略，我们将⼀部分训练集作为验证集 (Validation Set)。当我们看到验证集的性能越来越差时，我们⽴即停⽌对该模型的训练。
图 2. 学习曲线与提前终⽌。当测试集准确率下降时，可以提前终⽌。
提前终⽌的步骤如下：
• 将训练数据划分为训练集和测试集。
• 在训练集上训练，并在⼀段时间间隔内在测试集上预测。
• 当验证集上的误差⾼于上次时⽴即停⽌训练。
• 使⽤上⼀时刻中所得的权重来作为最终权重。
具体终⽌实现的策略可以多种：
• 策略⼀: 当泛化损失⼤于某个阈值时⽴即停⽌。
13

### 来源：`AI Basics/DeepLearning-master/contents.txt`（sha `2a9f8089c4a0`）· contents

- 第七章 深度学习中的正则化
  - 1 参数范数惩罚
    - 1.1 L2 正则化
    - 1.2 L1 正则化
    - 1.3 总结 (L2 正则化与L1 正则化的解)
    - 1.4 作为约束的范数惩罚
    - 1.5 欠约束问题
  - 2 数据增强
    - 2.1 数据集增强
    - 2.2 噪声鲁棒性
  - 3 训练方案
    - 3.1 半监督学习
    - 3.2 多任务学习
    - 3.3 提前终止
  - 4 模型表示
    - 4.1 参数绑定与共享
    - 4.2 稀疏表示
    - 4.3 Bagging 及其他集成方法
      - 4.3.1 Bagging 方法
      - 4.3.2 随机森林
      - 4.3.3 方法解决过拟合
    - 4.4 Dropout
  - 5 样本测试
  - 6 补充材料
    - 6.1 Boosting
      - 6.1.1 前向分步加法模型
      - 6.1.2 AdaBoost 算法
      - 6.1.3 Boosting Tree 算法与 GBDT 算法
      - 6.1.4 XGBoost 算法

### 来源：`AI Basics/动手学计算机视觉/Hands-on-CV/第11章 语义分割/11-semantic-segmentation.ipynb`（sha `b789c57abb78`）· 11-semantic-segmentation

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

