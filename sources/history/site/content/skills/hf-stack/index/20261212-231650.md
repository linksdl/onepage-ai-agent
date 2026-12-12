+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "HuggingFace"
skill_id = "hf-stack"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "transformers/datasets/accelerate/peft/trl、模型与数据集托管标准"
math = false
source = "sources/content/skills/hf-stack.md"
+++

# HuggingFace

> **等级**：进阶 ｜ **子领域**：大模型工具链 ｜ **技能 ID**：`hf-stack`

## 技能概述

transformers/datasets/accelerate/peft/trl、模型与数据集托管标准

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 51-图解分布式训练（七）—— accelerate 分布式训练 详细解析.pdf | PDF |
| LLMs/LLMs | 13-Efficient Transformers A Survey.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Exploring Embodied Multimodal Large Models Development, Datasets, and Future Directions.pdf | PDF |
| Learning/LLMs | 30-如何使用 PEFT库 中 LoRA？.pdf | PDF |
| Learning/LLMs | 26-大模型（LLMs）参数高效微调(PEFT) 面.pdf | PDF |
| Learning/LLMs-Interview | 09-PEFT与LoRA.md | MD |
| Learning/LLMs-Interview | 09-PEFT与LoRA.pdf | PDF |
| PhyAI-shenlan/34-深蓝-机器人抓取与操作 | L7 sec1 Transformers and Generative Model(1).pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第8章-预训练语言模型.ipynb`（sha `1c6cfe77d1c6`）· 第8章-预训练语言模型

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
from transformers import BertTokenizer, BertForMaskedLM
from torch.nn import functional as F
import torch

# 选用bert-base-uncased模型进行预测，使用相应的分词器
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForMaskedLM.from_pretrained('bert-base-uncased', return_dict=True)

# 准备输入句子“The capital of China is [MASK].”
text = 'The capital of China is ' + tokenizer.mask_token + '.'
# 将输入句子编码为PyTorch张量
inputs = tokenizer.encode_plus(text, return_tensors='pt')
# 定位[MASK]所在的位置
mask_index = torch.where(inputs['input_ids'][0] == tokenizer.mask_token_id)
output = model(**inputs)
logits = output.logits
# 从[MASK]所在位置的输出分布中，选择概率最高的5个并打印
distribution = F.softmax(logits, dim=-1)
mask_word = distribution[0, mask_index, :]
top_5 = torch.topk(mask_word, 5, dim=1)[1][0]
for token in top_5:
    word = tokenizer.decode([token])
    new_sentence = text.replace(tokenizer.mask_token, word)
    print(new_sentence)
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第8章-预训练语言模型.ipynb`（sha `1c6cfe77d1c6`）· 第8章-预训练语言模型

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import sys
from tqdm import tqdm

# 导入前面实现的Books数据集
sys.path.append('./code')
from utils import BooksDataset

dataset = BooksDataset()
# 打印出类和标签ID
print(dataset.id2label)
print(len(dataset.train_data), len(dataset.test_data))

# 接下来使用分词器进行分词，并采样100条数据用于训练和测试
# 为防止运行时间过长，此处为了在CPU上顺利运行，只选用100条数据。
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('bert-base-cased')

def tokenize_function(text):
    return tokenizer(text, padding='max_length', truncation=True)

def tokenize(raw_data):
    dataset = []
    for data in tqdm(raw_data):
        tokens = tokenize_function(data['en_book'])
        tokens['label'] = data['label']
        dataset.append(tokens)
    return dataset

small_train_dataset = tokenize(dataset.train_data[:100])
small_eval_dataset = tokenize(dataset.test_data[:100])
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第8章-预训练语言模型.ipynb`（sha `1c6cfe77d1c6`）· 第8章-预训练语言模型

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import sys

# 导入第3章使用的《小王子》数据集
sys.path.append('../code')
from utils import TheLittlePrinceDataset

full_text = TheLittlePrinceDataset(tokenize=False).text
# 接下来载入GPT2模型的分词器并完成分词。
from transformers import AutoTokenizer
tokenizer = AutoTokenizer.from_pretrained('gpt2')

full_tokens = tokenizer.tokenize(full_text.lower())
train_size = int(len(full_tokens) * 0.8)
train_tokens = full_tokens[:train_size]
test_tokens = full_tokens[train_size:]
print(len(train_tokens), len(test_tokens))
print(train_tokens[:10])
```

### 来源：`AI Basics/动手学自然语言处理/Hands-on-NLP/第8章-预训练语言模型.ipynb`（sha `1c6cfe77d1c6`）· 第8章-预训练语言模型

```python
"""
代码来源于GitHub项目huggingface/transformers
（Copyright (c) 2020, The HuggingFace Team, Apache-2.0 License（见附录））
"""
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2',\
    pad_token_id=tokenizer.eos_token_id)
# 输入文本
input_ids = tokenizer.encode('I enjoy learning with this book',\
    return_tensors='pt')

# 输出文本
greedy_output = model.generate(input_ids, max_length=50)
print("Output:\n" + 100 * '-')
print(tokenizer.decode(greedy_output[0], skip_special_tokens=True))

# 通过束搜索来生成句子，一旦生成足够多的句子即停止搜索
beam_output = model.generate(
    input_ids,
    max_length=50,
    num_beams=5,
    early_stopping=True
)

print("Output:\n" + 100 * '-')
print(tokenizer.decode(beam_output[0], skip_special_tokens=True))

# 输出多个句子
beam_outputs = model.generate(
    input_ids,
    max_length=50,
    num_beams=5,
    no_repeat_ngram_size=2,
    num_return_sequences=5,
    early_stopping=True
)

print("Output:\n" + 100 * '-')
for i, beam_output in enumerate(beam_outputs):
    print("{}: {}".format(i, tokenizer.decode(beam_output,\
        skip_special_tokens=True)))
```

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/chapter6/第六章 大模型训练流程实践.md`（sha `d5e406c3ba2c`）· 6.1.2 初始化 LLM

<div align='center'>
    <p>图6.3 Qwen-2.5-1.5B</p>
</div>

该界面即为 HuggingFace 社区中的 Qwen-2.5-1.5B 模型参数，其中的 `config.json` 文件即是模型的配置信息，包括了模型的架构、隐藏层大小、模型层数等，如图6.4所示：

<div align='center'>
    <p>图6.4 Qwen-2.5-1.5B config.json 文件</p>
</div>

我们可以沿用该模型的配置信息，初始化一个 Qwen-2.5-1.5B 模型来进行训练，也可以在该配置信息的基础上进行更改，如修改隐藏层大小、注意力头数等，来定制一个模型结构。HuggingFace 提供了 Python 工具来便捷下载想使用的模型参数：

```python
import os
# 设置环境变量，此处使用 HuggingFace 镜像网站
# 下载模型
os.system('huggingface-cli download --resume-download Qwen/Qwen2.5-1.5B --local-dir your_local_dir')
```

如图6.5，此处的 “Qwen/Qwen2.5-1.5B”即为要下载模型的标识符，对于其他模型，可以直接复制 HuggingFace 上的模型名即可：

<div align='center'>
    <p>图6.5 模型下载标识</p>
</div>

下载完成后，可以使用 AutoConfig 类直接加载下载好的配置文件：

```python
# 加载定义好的模型参数-此处以 Qwen-2.5-1.5B 为例
# 使用 transforemrs 的 Config 类进行加载
from transformers import AutoConfig

# 下载参数的本地路径
model_path = "qwen-1.5b"
config = AutoConfig.from_pretrained(model_name_or_path)
```

也可以对配置文件进行自定义，然后以同样的方式加载即可。可以使用 AutoModel 类基于加载好的配置对象生成对应的模型：

```python
# 使用该配置生成一个定义好的模型
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_config(config,trust_remote_code=True)
```

由于 LLM 一般都是 CausalLM 架构，此处使用了 AutoModelForCausalLM 类进行加载。如果是用于分类任务训练，可使用 AutoModelForSequenceClassification 类来加载。查看该 model，图6.6可以看到其架构和定义的配置文件相同：

<div align='center'>
    <p>图6.6 模型结构输出结果</p>
</div>

该 model 就是一个从零初始化的 Qwen-2.5-1.5B 模型了。一般情况下，我们很少从零初始化 LLM 进行预训练，较多的做法是加载一个预训练好的 LLM 权重，在自己的语料上进行后训练。这里，我们也介绍如何从下载好的模型参数中初始化一个预训练好的模型。

```python
from transformers import AutoMode

