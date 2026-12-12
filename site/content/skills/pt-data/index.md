+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DataLoader"
skill_id = "pt-data"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "数据管道：Dataset/Sampler/collate、多进程加载、流水线优化"
math = false
source = "sources/content/skills/pt-data.md"
+++

# DataLoader

> **等级**：基础 ｜ **子领域**：深度学习 ｜ **技能 ID**：`pt-data`

## 技能概述

数据管道：Dataset/Sampler/collate、多进程加载、流水线优化

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets.pdf | PDF |
| AI Basics/动手学深度学习 | image-classification-dataset_origin.md | MD |
| AI Basics/动手学深度学习 | image-classification-dataset.md | MD |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions.pdf | PDF |
| Learning/LLMs | A Systematic Study and Comprehensive Evaluation of ChatGPT on  Benchmark Datasets.pdf | PDF |
| Learning/LLMs-Interview | process_dataset.ipynb | IPYNB |
| Learning/LLMs-Interview | A Systematic Study and Comprehensive Evaluation of ChatGPT on Benchmark Datasets.pdf | PDF |
| Learning/LLMs-Git | process_dataset.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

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

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第4章-文本分类.ipynb`（sha `e9506656bc83`）· 第4章-文本分类

```python
import torch
from torch import nn

class LR(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(LR, self).__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, input_feats, labels=None):
        outputs = self.linear(input_feats)

        if labels is not None:
            loss_fc = nn.CrossEntropyLoss()
            loss = loss_fc(outputs, labels)
            return (loss, outputs)

        return outputs

model = LR(len(dataset.token2id), len(dataset.label2id))

from torch.utils.data import Dataset, DataLoader
from torch.optim import SGD, Adam

# 使用PyTorch的DataLoader来进行数据循环，因此按照PyTorch的接口
# 实现myDataset和DataCollator两个类
# myDataset是对特征向量和标签的简单封装便于对齐接口，
# DataCollator用于批量将数据转化为PyTorch支持的张量类型
class myDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return (self.X[idx], self.Y[idx])

class DataCollator:
    @classmethod
    def collate_batch(cls, batch):
        feats, labels = [], []
        for x, y in batch:
            feats.append(x)
            labels.append(y)
        # 直接将一个ndarray的列表转化为张量是非常慢的，
        # 所以需要提前将列表转化为一整个ndarray
        feats = torch.tensor(np.array(feats), dtype=torch.float)
        labels = torch.tensor(np.array(labels), dtype=torch.long)
        return {'input_feats': feats, 'labels': labels}

# 设置训练超参数和优化器，模型初始化
epochs = 50
batch_size = 128
learning_rate = 1e-3

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第8章-预训练语言模型.ipynb`（sha `1c6cfe77d1c6`）· 第8章-预训练语言模型

```python
import torch

del model
del trainer
# 如果你使用了GPU，清空GPU缓存
torch.cuda.empty_cache()

# 使用DataLoader类为模型提供数据
from torch.utils.data import DataLoader

# 将Python列表转为PyTorch张量
def collate(batch):
    input_ids, token_type_ids, attention_mask, labels = [], [], [], []
    for d in batch:
        input_ids.append(d['input_ids'])
        token_type_ids.append(d['token_type_ids'])
        attention_mask.append(d['attention_mask'])
        labels.append(d['label'])
    input_ids = torch.tensor(input_ids)
    token_type_ids = torch.tensor(token_type_ids)
    attention_mask = torch.tensor(attention_mask)
    labels = torch.tensor(labels)
    return {'input_ids': input_ids, 'token_type_ids': token_type_ids,\
        'attention_mask': attention_mask, 'labels': labels}

train_dataloader = DataLoader(small_train_dataset, shuffle=True,\
    batch_size=8, collate_fn=collate)
eval_dataloader = DataLoader(small_eval_dataset, batch_size=8,\
    collate_fn=collate)

# 载入模型，准备优化器（用于优化参数），以及scheduler
# （在训练时调整学习率，以达到更好的微调效果）
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained(\
    "bert-base-cased", num_labels=len(dataset.id2label))

from torch.optim import AdamW
optimizer = AdamW(model.parameters(), lr=5e-5)

from transformers import get_scheduler
num_epochs = 3
num_training_steps = num_epochs * len(train_dataloader)
lr_scheduler = get_scheduler(
    name="linear", optimizer=optimizer, num_warmup_steps=0,\
    num_training_s

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第9章-序列标注.ipynb`（sha `69c8fc844ddc`）· 第9章-序列标注

```python
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torch.optim import SGD, Adam
from copy import deepcopy

# 将数据适配为PyTorch数据集
class SeqLabelDataset(Dataset):
    def __init__(self, tokens, labels):
        self.tokens = deepcopy(tokens)
        self.labels = deepcopy(labels)

    def __getitem__(self, idx):
        return self.tokens[idx], self.labels[idx]

    def __len__(self):
        return len(self.labels)

    # 将每个批次转化为PyTorch张量
    @classmethod
    def collate_batch(cls, inputs):
        input_ids, labels, masks = [], [], []
        max_len = -1
        for ids, tags in inputs:
            input_ids.append(ids)
            labels.append(tags)
            masks.append([1] * len(tags))
            max_len = max(max_len, len(ids))
        for ids, tags, msks in zip(input_ids, labels, masks):
            pad_len = max_len - len(ids)
            ids.extend([0] * pad_len)
            tags.extend([0] * pad_len)
            msks.extend([0] * pad_len)
        input_ids = torch.tensor(np.array(input_ids),\
            dtype=torch.long)
        labels = torch.tensor(np.array(labels), dtype=torch.long)
        masks = torch.tensor(np.array(masks), dtype=torch.uint8)
        return {'input_ids': input_ids, 'masks': masks,\
                'labels': labels}

# 准备数据
train_dataset = SeqLabelDataset(train_X, train_Y)
test_dataset = SeqLabelDataset(test_X, test_Y)

from tqdm import tqdm, trange
import matplotlib.pyplot as plt

def train(model, batch_size

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第9章-序列标注.ipynb`（sha `69c8fc844ddc`）· 第9章-序列标注

```python
# 验证效果

def evaluate(X, Y, model, batch_size):
    dataset = SeqLabelDataset(X, Y)
    dataloader = DataLoader(dataset, batch_size=batch_size,\
        collate_fn=SeqLabelDataset.collate_batch)
    model.eval()
    with torch.no_grad():
        P = []
        for batch in dataloader:
            preds = model.decode(batch['input_ids'], batch['masks'])
            P.extend(preds)

    p, r, f = compute_metric(Y, P)
    print(f'precision = {p}, recall = {r}, f1 = {f}')

evaluate(train_X, train_Y, crf, batch_size)
evaluate(test_X, test_Y, crf, batch_size)
```

