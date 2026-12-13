+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "命名实体识别"
skill_id = "ner"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:11"
version = 3
description = "命名实体识别 NER：BIO/BILOU 标注、BiLSTM-CRF/BERT-CRF、嵌套实体与跨度方法、少样本与大模型抽取，含对比表与面试追问链。"
math = true
+++

# 命名实体识别

> **等级**：进阶 ｜ **子领域**：自然语言处理 ｜ **技能 ID**：`ner`

## 技能概述

命名实体识别（NER）从文本中找出实体（人名/地名/机构/时间等）并分类，是信息抽取、知识图谱构建、搜索问答的基础。主流是**序列标注**（给每个 token 打 BIO 标签），BERT-CRF 是强基线；复杂场景有嵌套实体、少样本、领域迁移，大模型抽取正成为新范式。

主线：**标注体系 → 序列标注模型（BiLSTM-CRF/BERT-CRF）→ 解码 CRF → 嵌套实体 → 少样本/大模型**。

```mermaid
flowchart TD
    A[文本 token 序列] --> B[标注体系 BIO/BILOU]
    B --> C[编码器]
    C --> C1[BiLSTM]
    C --> C2[BERT]
    C1 & C2 --> D[CRF 层<br/>建模标签转移约束]
    D --> E[Viterbi 解码最优标签序列]
    E --> F[实体片段]
    C --> G[嵌套实体<br/>span 枚举/多层]
    C --> H[大模型抽取<br/>指令/结构化输出]
```

## 标注体系

- **BIO**：B-开始、I-内部、O-非实体（如 B-PER/I-PER）；
- **BILOU**：B 开始、I 内部、L 结束、O 外部、U 单字实体，信息更丰富。

标注体系决定了标签间的合法转移（如 I-PER 不能跟在 B-ORG 后），CRF 能建模这些约束。

## 序列标注模型

**BiLSTM-CRF**：BiLSTM 编码每个 token 的上下文，输出各标签分数，CRF 层建模标签间转移，用 Viterbi 解码全局最优序列。CRF 的转移矩阵学习"B-X 后应该是 I-X 而非 O"这类约束，比独立分类更准。

**BERT-CRF / BERT-Softmax**：BERT 提特征后接 CRF 或简单 softmax。BERT 的强上下文表示让 softmax 往往就够好，CRF 提升有限但在小数据/严格约束下仍有用。

CRF 损失（条件随机场）：给定序列 $\mathbf{x}$ 和标签 $\mathbf{y}$：
$$P(\mathbf{y}|\mathbf{x})=\frac{\exp\big(\sum_t s_t(y_t)+\sum_t T_{y_{t-1},y_t}\big)}{\sum_{\mathbf{y}'}\exp(\cdots)}$$
学习发射分数 $s$ 和转移 $T$。

## 嵌套实体与复杂场景

BIO 难处理**嵌套实体**（"中国人民银行行长"里"中国人民银行"是机构、整体也是职位相关）。方法：
- **Span 枚举**：枚举所有候选跨度并分类（用于嵌套/不连续实体）；
- **多层序列标注**：每层标一类实体；
- **MRC（机器阅读理解）式**：用问答抽取每类实体。

**领域迁移**：通用模型在医疗/法律等领域下降，需领域数据微调或继续预训练。**少样本**：原型网络、prompt 方法、数据增强。

## 大模型抽取

用 LLM 做 NER：指令"提取文本中的人名和机构，输出 JSON"，零样本可用、能处理嵌套与新类型；不足是成本/延迟、结构化输出稳定性（用 constrained decoding/JSON schema）。工业上常小模型（BERT-CRF）跑大规模+大模型处理难例。

| 方法 | 特点 |
| --- | --- |
| BiLSTM-CRF | 经典、轻量 |
| BERT-CRF/Softmax | 强基线 |
| Span 方法 | 处理嵌套 |
| LLM 抽取 | 零样本、灵活 |

## 代码：BERT-CRF 骨架

```python
# 概念示意（torchcrf）
# from transformers import AutoModel
# from torchcrf import CRF
bert = AutoModel.from_pretrained("bert-base-chinese")
crf = CRF(num_tags=9, batch_first=True)
# logits = bert(input_ids).last_hidden_state → 分类头 → [B,T,num_tags]
# loss = -crf(logits, labels, mask)         # CRF 负对数似然
# best_path = crf.decode(logits, mask)      # Viterbi 解码
print("NER: BERT 编码 → CRF 约束 → Viterbi 解码")
```

## 面试追问链

- **Q：BIO 和 BIOUL 区别？** → BILOU 额外区分结束(L)和单字(U)，信息更丰富、边界更清晰。
- **Q：为什么用 CRF 而不是 softmax？** → CRF 建模标签间转移约束（B-X→I-X），解码全局最优序列，避免非法标注。
- **Q：BERT 后还需要 CRF 吗？** → BERT 强表示下 softmax 常够用；CRF 在小数据/强约束场景仍有增益。
- **Q：Viterbi 算法做什么？** → 动态规划求 CRF 概率最高的标签序列。
- **Q：嵌套实体怎么处理？** → span 枚举/多层标注/MRC 式抽取，BIO 本身难表达嵌套。
- **Q：领域 NER 效果差怎么办？** → 领域数据微调、继续预训练、术语词典增强（见 `kg`）。
- **Q：大模型做 NER 的优劣？** → 零样本灵活、能处理新类型；成本高、结构化输出需约束。
- **Q：NER 和实体链接/对齐的区别？** → NER 找出并分类实体，实体链接把实体指称关联到知识库条目（见 `kg`）。

<!-- course-full-migration:hnlp:lesson9:start -->

## 动手学自然语言处理 · 第9章 序列标注

下面展示基于隐马尔科夫模型的序列标注监督学习的代码。这里以命名实体识别任务为例，所使用的数据是Books数据集。为简单起见，标签序列采用BIO格式。首先构建数据集和标签集合：

```python
import os
import json
from collections import defaultdict

class NERDataset:
    def __init__(self):
        train_file, test_file, label_file = 'ner_train.jsonl',\
            'ner_test.jsonl', 'ner_labels.json'
        
        def read_file(file_name):
            with open(file_name, 'r', encoding='utf-8') as fin:
                json_list = list(fin)
            data_split = []
            for json_str in json_list:
                raw = json.loads(json_str)
                d = {'tokens': raw['tokens'], 'tags': raw['tags']}
                data_split.append(d)
            return data_split
        
        # 读取JSON文件，转化为Python对象
        self.train_data, self.test_data = read_file(train_file),\
            read_file(test_file)
        self.label2id = json.loads(open(label_file, 'r').read())
        self.id2label = {}
        for k, v in self.label2id.items():
            self.id2label[v] = k
        print(self.label2id)

    # 建立词表，过滤低频词
    def build_vocab(self, min_freq=3):
        # 统计词频
        frequency = defaultdict(int)
        for data in self.train_data:
            tokens = data['tokens']
            for token in tokens:
                frequency[token] += 1
                
        print(f'unique tokens = {len(frequency)}, '+\
              f'total counts = {sum(frequency.values())}, '+\
              f'max freq = {max(frequency.values())}, '+\
              f'min freq = {min(frequency.values())}')
        
        # 由于词与标签一一对应，不能随便删除字符，
        # 因此加入<unk>用于替代未登录词，加入<pad>用于批量训练
        self.token2id = {'<pad>': 0, '<unk>': 1}
        self.id2token = {0: '<pad>', 1: '<unk>'}
        total_count = 0
        # 将高频词加入词表
        for token, freq in sorted(frequency.items(),\
                key=lambda x: -x[1]):
            if freq > min_freq:
                self.token2id[token] = len(self.token2id)
                self.id2token[len(self.id2token)] = token
                total_count += freq
            else:
                break
        print(f'min_freq = {min_freq}, '
              f'remaining tokens = {len(self.token2id)}, '
              f'in-vocab rate = {total_count / sum(frequency.values())}')

    # 将文本输入转化为词表中对应的索引
    def convert_tokens_to_ids(self):
        for data_split in [self.train_data, self.test_data]:
            for data in data_split:
                data['token_ids'] = []
                for token in data['tokens']:
                    data['token_ids'].append(self.token2id.get(token, 1)) 
        
dataset = NERDataset()
```

接下来建立词表，将词元转换为索引，并将数据转化为适合训练的格式。

```python
# 截取一部分数据便于更快训练
dataset.train_data = dataset.train_data[:1000]
dataset.test_data = dataset.test_data[:200]

dataset.build_vocab(min_freq=0)
dataset.convert_tokens_to_ids()
print(dataset.train_data[0]['token_ids'])
print([dataset.id2token[token_id] for token_id in \
       dataset.train_data[0]['token_ids']])

def collect_data(data_split):
    X, Y = [], []
    for data in data_split:
        assert len(data['token_ids']) == len(data['tags'])
        X.append(data['token_ids'])
        Y.append(data['tags'])
    return X, Y

train_X, train_Y = collect_data(dataset.train_data)
test_X, test_Y = collect_data(dataset.test_data)
```

随后实现隐马尔科夫模型，使用最大似然估计得到模型参数，使用维特比算法进行解码。

```python
import numpy as np

class HMM:
    def __init__(self, n_tags, n_tokens):
        self.n_tags = n_tags
        self.n_tokens = n_tokens
    
    # 使用最大似然估计计算模型参数
    def fit(self, X, Y):
        Y0_cnt = np.zeros(self.n_tags)
        YY_cnt = np.zeros((self.n_tags, self.n_tags))
        YX_cnt = np.zeros((self.n_tags, self.n_tokens))
        for x, y in zip(X, Y):
            Y0_cnt[y[0]] += 1
            last_y = y[0]
            for i in range(1, len(y)):
                YY_cnt[last_y, y[i]] += 1
                last_y = y[i]
            for xi, yi in zip(x, y):
                YX_cnt[yi, xi] += 1
        self.init_prob = Y0_cnt / Y0_cnt.sum()
        self.transition_prob = YY_cnt
        self.emission_prob = YX_cnt
        for i in range(self.n_tags):
            # 为了避免训练集过小时除0
            yy_sum = YY_cnt[i].sum()
            if yy_sum > 0:
                self.transition_prob[i] = YY_cnt[i] / yy_sum
            yx_sum = YX_cnt[i].sum()
            if yx_sum > 0:
                self.emission_prob[i] = YX_cnt[i] / yx_sum
    
    # 已知模型参数的条件下，使用维特比算法解码得到最优标签序列
    def viterbi(self, x):
        assert hasattr(self, 'init_prob') and hasattr(self,\
            'transition_prob') and hasattr(self, 'emission_prob')
        Pi = np.zeros((len(x), self.n_tags))
        Y = np.zeros((len(x), self.n_tags), dtype=np.int32)
        # 初始化
        for i in range(self.n_tags):
            Pi[0, i] = self.init_prob[i] * self.emission_prob[i, x[0]]
            Y[0, i] = -1
        for t in range(1, len(x)):
            for i in range(self.n_tags):
                tmp = []
                for j in range(self.n_tags):
                    tmp.append(self.transition_prob[j, i] * Pi[t-1, j])
                best_j = np.argmax(tmp)
                # 维特比算法递推公式
                Pi[t, i] = self.emission_prob[i, x[t]] * tmp[best_j]
                Y[t, i] = best_j
        y = [np.argmax(Pi[-1])]
        for t in range(len(x)-1, 0, -1):
            y.append(Y[t, y[-1]])
        return np.max(Pi[len(x)-1]), y[::-1]
    
    def decode(self, X):
        Y = []
        for x in X:
            _, y = self.viterbi(x)
            Y.append(y)
        return Y

hmm = HMM(len(dataset.label2id), len(dataset.token2id))
hmm.fit(train_X, train_Y)
```

最后验证模型效果

```python
def extract_entity(labels):
    entity_list = []
    entity_start = -1
    entity_length = 0
    entity_type = None
    for token_index, label in enumerate(labels):
        if label.startswith('B'):
            if entity_start != -1:
                # 遇到了一个新的B，将上一个实体加入列表
                entity_list.append((entity_start, entity_length,\
                    entity_type))
            # 记录新实体
            entity_start = token_index
            entity_length = 1
            entity_type = label.split('-')[1]
        elif label.startswith('I'):
            if entity_start != -1:
                # 上一个实体未关闭，遇到了一个新的I
                if entity_type == label.split('-')[1]:
                    # 若上一个实体与当前类型相同，长度+1
                    entity_length += 1
                else:
                    # 若上一个实体与当前类型不同，
                    # 将上一个实体加入列表，重置实体
                    entity_list.append((entity_start, entity_length,\
                        entity_type))
                    entity_start = -1
                    entity_length = 0
                    entity_type = None
        else:
            if entity_start != -1:
                # 遇到了一个新的O，将上一个实体加入列表
                entity_list.append((entity_start, entity_length,\
                    entity_type))
            # 重置实体
            entity_start = -1
            entity_length = 0
            entity_type = None
    if entity_start != -1:
        # 将上一个实体加入列表
        entity_list.append((entity_start, entity_length, entity_type))
    return entity_list

def compute_metric(Y, P):
    true_entity_set = set()
    pred_entity_set = set()
    for sent_no, labels in enumerate(Y):
        labels = [dataset.id2label[x] for x in labels]
        for ent in extract_entity(labels):
            true_entity_set.add((sent_no, ent))
    for sent_no, labels in enumerate(P):
        labels = [dataset.id2label[x] for x in labels]
        for ent in extract_entity(labels):
            pred_entity_set.add((sent_no, ent))
    if len(true_entity_set) > 0:
        recall = len(true_entity_set & pred_entity_set)\
            / len(true_entity_set)
    else:
        recall = 0
    if len(pred_entity_set) > 0:
        precision = len(true_entity_set & pred_entity_set)\
            / len(pred_entity_set)
    else:
        precision = 0
    if precision > 0 and recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = 0
    return precision, recall, f1

train_P = hmm.decode(train_X)
p, r, f = compute_metric(train_Y, train_P)
print(f'precision = {p}, recall = {r}, f1 = {f}')
test_P = hmm.decode(test_X)
p, r, f = compute_metric(test_Y, test_P)
print(f'precision = {p}, recall = {r}, f1 = {f}')
```

下面展示基于条件随机场的序列标注模型。

```python
"""
代码修改自GitHub项目kmkurn/pytorch-crf
（Copyright (c) 2019, Kemal Kurniawan, MIT License（见附录））
"""
import torch
from torch import nn

class CRFLayer(nn.Module):
    def __init__(self, n_tags, n_features):
        super().__init__()
        self.n_tags = n_tags
        self.n_features = n_features
        # 定义模型参数
        self.transitions = nn.Parameter(torch.empty(\
            n_tags, n_tags))
        self.emission_weight = nn.Parameter(torch.empty(\
            n_features, n_tags))
        self.start_transitions = nn.Parameter(torch.empty(n_tags))
        self.end_transitions = nn.Parameter(torch.empty(n_tags))
        self.reset_parameters()
        
    # 使用（-0.1,0.1）之间的均匀分布初始化参数
    def reset_parameters(self):
        nn.init.uniform_(self.transitions, -0.1, 0.1)
        nn.init.uniform_(self.emission_weight, -0.1, 0.1)
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
    
    # 使用动态规划计算得分
    def compute_score(self, emissions, tags, masks):
        seq_len, batch_size, n_tags = emissions.shape
        score = self.start_transitions[tags[0]] + \
            emissions[0, torch.arange(batch_size), tags[0]]
        
        for i in range(1, seq_len):
            score += self.transitions[tags[i-1], tags[i]] * masks[i]
            score += emissions[i, torch.arange(batch_size),\
                tags[i]] * masks[i]
        
        seq_ends = masks.long().sum(dim=0) - 1
        last_tags = tags[seq_ends, torch.arange(batch_size)]
        score += self.end_transitions[last_tags]
        return score
    
    # 计算配分函数
    def computer_normalizer(self, emissions, masks):
        seq_len, batch_size, n_tags = emissions.shape
        # batch_size * n_tags, [起始分数 + y_0为某标签的发射分数 ...]
        score = self.start_transitions + emissions[0]
        
        for i in range(1, seq_len):
            # batch_size * n_tags * 1 [y_{i-1}为某tag的总分]
            broadcast_score = score.unsqueeze(2)
            # batch_size * 1 * n_tags [y_i为某标签的发射分数]
            broadcast_emissions = emissions[i].unsqueeze(1)
            # batch_size * n_tags * n_tags [任意y_{i-1}到y_i的总分]
            next_score = broadcast_score + self.transitions +\
                broadcast_emissions
            # batch_size * n_tags [对y_{i-1}求和]
            next_score = torch.logsumexp(next_score, dim=1)
            # masks为True则更新，否则保留
            score = torch.where(masks[i].unsqueeze(1), next_score, score)
            
        score += self.end_transitions
        return torch.logsumexp(score, dim=1)
    
    def forward(self, features, tags, masks):
        """
        features: seq_len * batch_size * n_features
        tags/masks: seq_len * batch_size
        """
        _, batch_size, _ = features.size()
        emissions = torch.matmul(features, self.emission_weight)
        masks = masks.to(torch.bool)
        
        score = self.compute_score(emissions, tags, masks)
        partition = self.computer_normalizer(emissions, masks)
        
        likelihood = score - partition
        return likelihood.sum() / batch_size
    
    def decode(self, features, masks):
        # 与computer_normalizer类似，sum变为max
        emissions = torch.matmul(features, self.emission_weight)
        masks = masks.to(torch.bool)
        
        seq_len, batch_size, n_tags = emissions.shape
        score = self.start_transitions + emissions[0]
        history = []
        
        for i in range(1, seq_len):
            broadcast_score = score.unsqueeze(2)
            broadcast_emission = emissions[i].unsqueeze(1)
            
            next_score = broadcast_score + self.transitions +\
                broadcast_emission
            next_score, indices = next_score.max(dim=1)
            
            score = torch.where(masks[i].unsqueeze(1), next_score,\
                score)
            history.append(indices)
            
        score += self.end_transitions
        seq_ends = masks.long().sum(dim=0) - 1
        best_tags_list = []
        
        for idx in range(batch_size):
            _, best_last_tag = score[idx].max(dim=0)
            best_tags = [best_last_tag.item()]
            
            for hist in reversed(history[:seq_ends[idx]]):
                best_last_tag = hist[idx][best_tags[-1]]
                best_tags.append(best_last_tag.item())
                
            best_tags.reverse()
            best_tags_list.append(best_tags)
            
        return best_tags_list
```

```python
class CRF(nn.Module):
    def __init__(self, vocab_size, hidden_size, n_tags):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.crf = CRFLayer(n_tags, hidden_size)
        
    def forward(self, input_ids, masks, labels):
        """
        input_ids/masks/labels: batch_size * seq_len
        """
        # 将输入序列转化为词嵌入序列
        # batch_size * seq_len * embed_size
        embed = self.embedding(input_ids)
        embed = torch.transpose(embed, 0, 1)
        masks = torch.transpose(masks, 0, 1)
        labels = torch.transpose(labels, 0, 1)
        # 隐状态和标签、掩码输入条件随机场计算损失
        llh = self.crf(embed, labels, masks)
        return -llh
    
    def decode(self, input_ids, masks):
        embed = self.embedding(input_ids)
        embed = torch.transpose(embed, 0, 1)
        masks = torch.transpose(masks, 0, 1)
        # 调用CRFLayer进行解码
        return self.crf.decode(embed, masks)
```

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

def train(model, batch_size, epochs, learning_rate):
    train_dataloader = DataLoader(train_dataset,
        batch_size=batch_size, shuffle=True, 
        collate_fn=SeqLabelDataset.collate_batch)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    model.zero_grad()
    tr_step = []
    tr_loss = []
    global_step = 0
    
    with trange(epochs, desc='epoch', ncols=60) as pbar:
        for epoch in pbar:
            model.train()
            for step, batch in enumerate(train_dataloader):
                global_step += 1
                loss = model(**batch)
                loss.backward()
                optimizer.step()
                model.zero_grad()
                pbar.set_description(f'epoch-{epoch}, '+\
                    f'loss={loss.item():.2f}')
                
                if epoch > 0:
                    tr_step.append(global_step)
                    tr_loss.append(loss.item())

    # 打印损失曲线
    plt.plot(tr_step, tr_loss, label='train loss')
    plt.xlabel('training steps')
    plt.ylabel('loss')
    plt.legend()
    plt.show()
                
vocab_size = len(dataset.token2id)
hidden_size = 32
n_tags = len(dataset.label2id)
crf = CRF(vocab_size, hidden_size, n_tags)
batch_size = 128
epochs = 20
learning_rate = 1e-2
train(crf, batch_size, epochs, learning_rate)
```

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

这里介绍基于双向长短期记忆-条件随机场（BiLSTM-CRF）结构的代码实现。

```python
import torch
from torch import nn

# 定义模型，将长短期记忆的输出输入给条件随机场，
# 利用条件随机场计算损失和解码
class LSTM_CRF(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers,\
                 dropout, n_tags):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(input_size=hidden_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=False,
                            dropout=dropout,
                            bidirectional=True)
        self.crf = CRFLayer(n_tags, hidden_size * 2)
    
    def forward(self, input_ids, masks, labels):
        """
        input_ids/masks/labels: batch_size * seq_len
        """
        # 将输入序列转化为词嵌入序列
        # batch_size * seq_len * embed_size
        embed = self.embedding(input_ids)
        embed = torch.transpose(embed, 0, 1)
        masks = torch.transpose(masks, 0, 1)
        labels = torch.transpose(labels, 0, 1)
        # 输入长短期记忆得到隐状态
        hidden_states, _ = self.lstm(embed)
        # 隐状态和标签、掩码输入条件随机场计算损失
        llh = self.crf(hidden_states, labels, masks)
        return -llh
    
    def decode(self, input_ids, masks):
        # 输入长短期记忆得到隐状态
        embed = self.embedding(input_ids)
        embed = torch.transpose(embed, 0, 1)
        masks = torch.transpose(masks, 0, 1)
        hidden_states, _ = self.lstm(embed)
        # 调用条件随机场进行解码
        return self.crf.decode(hidden_states, masks)
```

```python
# 准备优化器和模型
vocab_size = len(dataset.token2id)
hidden_size = 32
n_layers = 1
dropout = 0
n_tags = len(dataset.label2id)
batch_size = 128
epochs = 20
learning_rate = 1e-2

lstm_crf = LSTM_CRF(vocab_size, hidden_size, n_layers, dropout, n_tags)
train(lstm_crf, batch_size, epochs, learning_rate)
```

```python
evaluate(train_X, train_Y, lstm_crf, batch_size)
evaluate(test_X, test_Y, lstm_crf, batch_size)
```

<!-- course-full-migration:hnlp:lesson9:end -->

## 推荐学习资源

- [BiLSTM-CRF 论文](https://arxiv.org/abs/1508.01991)
- [Hugging Face NER 教程](https://huggingface.co/docs/transformers/tasks/token_classification)
- [嵌套 NER 综述](https://arxiv.org/abs/2004.12230)

## 关联技能点

→ `kg`、`ie`、`transformer`、`embedding`、`llm-eval`、`mt`

