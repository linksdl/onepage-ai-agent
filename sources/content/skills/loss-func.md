+++
description = "MSE/Huber/CE/BCE/Focal/KL/InfoNCE 选型、Label Smoothing"
version = 1
updated = "2026-12-12"
math = false
+++

# 损失函数

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`loss-func`

## 技能概述

MSE/Huber/CE/BCE/Focal/KL/InfoNCE 选型、Label Smoothing

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | requirements.txt | TXT |
| LLMs/llm-cookbook | 6.总结 conclusion.md | MD |
| LLMs/LLMs | 51-图解分布式训练（七）—— accelerate 分布式训练 详细解析.pdf | PDF |
| LLMs/LLMs | 24-Denoising Sequence-to-Sequence Pre-training for Natural.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 26 3.5_Florence2代码实战.pdf | PDF |
| AI Basics/DeepLearning-master | reference.txt | TXT |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |
| AI Basics/DeepLearing-Interview-Awesome-2024 | Reference.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/DeepLearning-master/11 实践方法论.pdf`（sha `d8dca8167ee7`）

深度学习：实践⽅法论 朱明超
用 sklearn 实现 ROC 曲线和 AUC 值测试
[16]: from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
fpr, tpr, _ = roc_curve(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred)
plt.scatter(x=fpr,y=tpr,label='(FPR,TPR)',color='k',s=5)
plt.plot(fpr, tpr, 'c',label='AUC = %0.2f'% roc_auc)
plt.legend(loc='lower right')
plt.title('Receiver Operating Characteristic')
plt.plot([(0,0),(1,1)],'r--')
plt.xlim([-0.01,1.01])
plt.ylim([-0.01,01.01])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show()
3 默认基准模型
如开始时提到的，尽快建⽴⼀个有效的端到端系统⾮常重要。根据问题的复杂性，我们甚⾄可能选择从⼀个⾮常简单的模型开始，例如逻辑回归。
但是，如果你要解决的问题属于 “完全 AI” 的，例如图像分类，语⾳识别等，那么从深度学习模型⼊⼿⼏乎总是更好。
⾸先，你要根据数据的结构选择适合的基准模型。如果你的数据由固定⼤⼩的向量组成，并且你打算执⾏监督学习任务，那么可以使⽤多层感知器。
如果你的数据具有固定的拓扑结构，则使⽤卷积神经⽹络可能是最好的⽅法。同样，如果你的数据具有顺序模式，则循环神经⽹络将是理想的起点。
然⽽，深度学习在不断发展，默认的算法可能会改变。例如，3-4 年前，AlexNet 将是基于图像任务的理想起点。但是，现在 ResNets 是⼴泛接受
的默认选择。
为了训练模型，⼀个合理的起点是使⽤ Adam 优化器。除此之外，具有动量和学习率衰减的 SGD 也被⼴泛使⽤，其中，学习率呈指数衰减直⾄⼀
个点，然后每次验证误差稳定时，线性减⼩ 2-10 倍。通常，批标准化可以提供稳定性并允许使⽤更⼤的学习率帮助更快地达到收敛，从⽽提⾼性能。
随着模型复杂度的增加，由于训练数据有限，最终将变得易于过拟合。因此，建议也为模型添加⼀些正则化。常见的选择包括损失函数的 L2 正则
化，Dropout，提前终⽌和批标准化。使⽤批标准化可以不⽤ Dropout。(请详见第七章和第⼋章)
如果你的任务与已有的先前⼯作的⼀些其他任务相似，建议你仅从后者复制模型 (以及权重)，然后将其⽤作任务的初始值。这种训练⽅式称为迁移
学习 (Transfer Learning)。例如，在 Kaggle 上的 Dogs Vs Cats 图像分类挑战中，使⽤ ImageNet 上预训练的包含相似图像的模型作为获得最佳
性能的起点，⽽不是从头开始训练模型。
最后，某些领域 (如⾃然语⾔处理 (NLP)) 在初始化过程中使⽤⽆监督的学习⽅法会极⼤地受益。在当前应⽤于 NLP 的深度学习趋势中，通常将每
11
