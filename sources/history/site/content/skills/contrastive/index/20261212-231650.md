+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "对比学习"
skill_id = "contrastive"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "InfoNCE、MoCo/SimCLR、负样本策略"
math = false
source = "sources/content/skills/contrastive.md"
+++

# 对比学习

> **等级**：高阶 ｜ **子领域**：深度学习 ｜ **技能 ID**：`contrastive`

## 技能概述

InfoNCE、MoCo/SimCLR、负样本策略

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学强化学习 | Time-Contrastive Networks-Self-Supervised Learning from Multi-View Observation.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Contrastive Networks (TCN).
- With an additional self-supervision signal (Fig.
- Method alignment err.
- Inception-ImageNet 27.
- Shufﬂe & Learn 21.
- Random (possible) joints 42.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第3章-文本表示.ipynb`（sha `9277917aa7f1`）· 第3章-文本表示

```python
# 需要提前安装PyTorch
import torch
from torch import nn
import torch.nn.functional as F

# 实现skipgram算法，使用对比学习计算损失
class SkipGramNCE(nn.Module):
    def __init__(self, vocab_size, embed_size, distribution,\
                 neg_samples=20):
        super(SkipGramNCE, self).__init__()
        print(f'vocab_size = {vocab_size}, embed_size = {embed_size}, '+\
              f'neg_samples = {neg_samples}')
        self.input_embeddings = nn.Embedding(vocab_size, embed_size)
        self.output_embeddings = nn.Embedding(vocab_size, embed_size)
        distribution = np.power(distribution, 0.75)
        distribution /= distribution.sum()
        self.distribution = torch.tensor(distribution)
        self.neg_samples = neg_samples

    def forward(self, input_ids, labels):
        i_embed = self.input_embeddings(input_ids)
        o_embed = self.output_embeddings(labels)
        batch_size = i_embed.size(0)
        n_words = torch.multinomial(self.distribution, batch_size * \
            self.neg_samples, replacement=True).view(batch_size, -1)
        n_embed = self.output_embeddings(n_words)
        pos_term = F.logsigmoid(torch.sum(i_embed * o_embed, dim=1))
        # 负采样，用于对比学习
        neg_term = F.logsigmoid(- torch.bmm(n_embed, \
            i_embed.unsqueeze(2)).squeeze())
        neg_term = torch.sum(neg_term, dim=1)
        loss = - torch.mean(pos_term + neg_term)
        return loss
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第3章-文本表示.ipynb`（sha `9277917aa7f1`）· 第3章-文本表示

```python
# 为对比学习负采样准备词频率分布
vocab_size = len(dataset.token2id)
embed_size = 128
distribution = dataset.get_word_distribution()
print(distribution)
model = SkipGramNCE(vocab_size, embed_size, distribution)

from torch.utils.data import DataLoader
from torch.optim import SGD, Adam

# 定义静态方法collate_batch批量处理数据，转化为PyTorch可以需要的张量类型
class DataCollator:
    @classmethod
    def collate_batch(cls, batch):
        batch = np.array(batch)
        input_ids = torch.tensor(batch[:, 0], dtype=torch.long)
        labels = torch.tensor(batch[:, 1], dtype=torch.long)
        return {'input_ids': input_ids, 'labels': labels}

# 定义训练参数以及训练循环
epochs = 100
batch_size = 128
learning_rate = 1e-3
epoch_loss = []

data_collator = DataCollator()
dataloader = DataLoader(data, batch_size=batch_size, shuffle=True,\
    collate_fn=data_collator.collate_batch)
optimizer = Adam(model.parameters(), lr=learning_rate)
model.zero_grad()
model.train()

# 需要提前安装tqdm
from tqdm import trange
import matplotlib.pyplot as plt

# 训练过程，每步读取数据，送入模型计算损失，并使用PyTorch进行优化
with trange(epochs, desc='epoch', ncols=60) as pbar:
    for epoch in pbar:
        for step, batch in enumerate(dataloader):
            loss = model(**batch)
            pbar.set_description(f'epoch-{epoch}, loss={loss.item():.4f}')
            loss.backward()
            optimizer.step()
            model.zero_grad()
        epoch_loss.append(loss.item())

epoch_loss = np.array(epoch_loss)
plt.plot(range(len(epoch_loss)), epoch_loss)
plt.xlabel('training

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/10 多模态大模型的基础模块.pdf`（sha `e929c5396a6f`）· 第15页

图像编码器
 表征学习的预训练任务
➢ 文本预训练任务：
• MLM (Masked Language Modeling)：掩码语言建模
• NSP (Next Sentence Prediction)：句子A和句子B是否在原文中相邻
• LM (Language Modeling)：语言建模，下一个Token的概率预测
➢ 图像预训练任务：
• IC（Image Classification）：图像分类
• MAE（Masked AutoEncoder）：像素重建
• MIM（Masked Image Modeling）：预测Mask掉的离散视觉Token
➢ 图像+文本预训练任务：
• ITM（Image-Text Matching）：图文匹配
• ITC（Image-Text Contrastive Learning）：图文对比学习
• MITM（Masked Image-Text Modeling）：掩码图文建模
• ITG（Image-to-Text Generation）：图片描述，下一个Token的概率预测
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/10 多模态大模型的基础模块.pdf`（sha `e929c5396a6f`）· 第29页

 第一阶段的预训练：
➢ 任务：
• ITM（Image Text Matching）：图文匹配
• ITC（Image Text Contrastive loss）：对比学习
• ITG（Image-grounded Text Generation ）：图片描述生成
➢ Mask机制：
• Bi-directional Self-Attention Mask(双向自注意力掩码): ITM任务，允许Learned Queries与Text的双向交互
• Uni-modal Self-Attention Mask(单模态自注意力掩码): ITC任务，限制模型在一个模态内进行注意力计算
• Multi-modal Causal Self-Attention Mask(多模态因果自注意力掩码): ITG任务，生成文本时只能访问先前的信息
输入投影-Qformer

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/18 3.1_Video-LLaVA.pdf`（sha `820111db27d5`）· 第6页

Video-LLaVA的主体结构
 LanguageBind
➢ ImageBind vs. LanguageBind
• 问题：ImageBind 使用间接对齐，可能导致性能下降。
• 解决思路：直接用语言模态作为不同模态之间的连接桥梁，利用对比学习，实现统一嵌入空间的语义对齐
➢ 实验结果：
• 对齐了视频、深度、红外和音频模态
• 在覆盖视频、音频、深度和红外的 15 个基准测试中取得了优异的性能
• 帮助多模态实现互补
自动驾驶之心

