+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Pandas"
skill_id = "pandas"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:21"
version = 3
description = "Pandas 数据预处理：CSV/表读写、缺失值处理（插值/删除）、类别编码 get_dummies、转张量，并延伸到 groupby 聚合与大规模数据分块读写。以动手学深度学习「数据预处理」一节为主体，含代码与面试追问链。"
math = false
+++

# Pandas 数据预处理

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`pandas`

## 技能概述

真实数据几乎从不干净：有缺失值、类别字段、分散在多个 CSV 文件里。Pandas 是把这些"原始表格"清洗成模型能吃的张量的标准工具。动手学深度学习用房价数据演示了一条完整的预处理链路：**读 CSV → 处理缺失值 → 类别编码 → 转张量**，这条链路是几乎所有表格数据任务的模板。

```mermaid
flowchart LR
    A[CSV 文件] --> B[read_csv<br/>读入 DataFrame]
    B --> C{缺失值?}
    C -->|数值列| D[均值/中位数插值 fillna]
    C -->|类别列| E[get_dummies 独热编码]
    C -->|可丢弃| F[dropna 删除]
    D --> G[数值矩阵]
    E --> G
    F --> G
    G --> H[to_numpy / torch.tensor<br/>转张量喂给模型]
```

## 读取与查看

`pd.read_csv(path)` 读逗号分隔文件成 DataFrame（带列名），`read_excel`/`read_parquet` 读其它格式。常用查看：`head()` 前几行、`info()` 列类型与缺失统计、`describe()` 数值列的均值/方差/分位数。

## 缺失值：插值还是删除

缺失值（NaN）处理两派：
- **删除法** `dropna()`：直接丢掉含缺失的行/列，简单但丢信息，缺失多时用会损失大量样本。
- **插值法** `fillna()`：用替代值填补——数值列常用**均值/中位数**（文档示例即用同列均值替换 NaN），类别列可用众数或专门的"未知"类别。
- 进阶可用模型预测填补、多重插补，或保留缺失指示列（`isna()` 生成掩码作为特征）。

选择依据是缺失机制（完全随机/随机/非随机）与缺失比例，避免引入偏差。

## 类别编码：get_dummies

字符串类别（如巷子类型 "Pave"/"NA"）模型无法直接吃。`pd.get_dummies(df, columns=[...])` 做**独热编码**：每个类别扩成一列 0/1。注意避免"虚拟变量陷阱"——全独热会有完全共线性，线性模型里可 `drop_first=True` 去掉一列。高基数类别（如用户 ID）不适合独热，改用目标编码/嵌入。

## 转换为张量

清洗后的 DataFrame 用 `df.to_numpy()` 转 ndarray，再 `torch.tensor(...)` 转张量。数值特征注意归一化/标准化（大尺度特征会主导训练）；划分 `inputs = data.iloc[:, 0:2]`（特征）、`outputs = data.iloc[:, 2]`（标签）用位置索引 `iloc`。

## groupby 聚合（补充）

`df.groupby('key').agg({'col':'mean'})` 按 key 分组聚合，是特征工程里做"分组统计特征"（如用户历史平均消费）的核心。`pivot_table` 做透视表。

## 大规模数据（补充）

 millions 级数据用 `chunksize` 分块读 `pd.read_csv(path, chunksize=1e5)`，或改用 Parquet 列存格式（读写快、压缩高）。真正超大规模用 Dask / Polars / Spark 替代 Pandas。

## 代码示例（对应文档）

```python
import pandas as pd
import numpy as np

# 1) 读 CSV
data = pd.read_csv('house_tiny.csv')
print(data.head(), data.isna().sum())

# 2) 划分特征/标签，缺失值用均值插值
inputs, outputs = data.iloc[:, 0:2], data.iloc[:, 2]
inputs = inputs.fillna(inputs.mean(numeric_only=True))

# 3) 类别编码：把 NaN 也当作一个类别
inputs = pd.get_dummies(inputs, dummy_na=True)
print(inputs)

# 4) 转张量
X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(outputs.to_numpy(dtype=float))

# 5) groupby 聚合特征
avg_price = data.groupby('Alley')['Price'].mean()
```

## 面试追问链

- **Q：缺失值删除还是填充？** → 看缺失比例与机制：少量且随机可删，较多或关键列用均值/中位数/众数插值，非随机缺失需谨慎（可能本身是信号）。
- **Q：为什么用均值填充有风险？** → 降低方差、扭曲分布；可加缺失指示列保留信息，或用更稳健的中位数。
- **Q：get_dummies 的 drop_first 为什么？** → 避免完全共线性（虚拟变量陷阱），线性模型里全独热会导致设计矩阵不满秩。
- **Q：iloc 和 loc 区别？** → `iloc` 按位置索引（整数），`loc` 按标签索引（列名/行标签）。
- **Q：数据太大 Pandas 吃不下怎么办？** → chunksize 分块、转 Parquet、用 Dask/Polars/Spark。
- **Q：类别特征基数很高怎么编码？** → 独热会维度爆炸，用目标编码、哈希技巧或神经网络里的 embedding。

<!-- course-full-migration:d2l:pandas -->
## 数据预处理

为了能用深度学习来解决现实世界的问题，我们经常从预处理原始数据开始，
而不是从那些准备好的张量格式数据开始。
在Python中常用的数据分析工具中，我们通常使用`pandas`软件包。
像庞大的Python生态系统中的许多其他扩展包一样，`pandas`可以与张量兼容。
本节我们将简要介绍使用`pandas`预处理原始数据，并将原始数据转换为张量格式的步骤。
后面的章节将介绍更多的数据预处理技术。

### 读取数据集

举一个例子，我们首先(**创建一个人工数据集，并存储在CSV（逗号分隔值）文件**)
`../data/house_tiny.csv`中。
以其他格式存储的数据也可以通过类似的方式进行处理。
下面我们将数据集按行写入CSV文件中。

```python
#@tab all
import os

os.makedirs(os.path.join('..', 'data'), exist_ok=True)
data_file = os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('NumRooms,Alley,Price\n')  # 列名
    f.write('NA,Pave,127500\n')  # 每行表示一个数据样本
    f.write('2,NA,106000\n')
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')
```

要[**从创建的CSV文件中加载原始数据集**]，我们导入`pandas`包并调用`read_csv`函数。该数据集有四行三列。其中每行描述了房间数量（“NumRooms”）、巷子类型（“Alley”）和房屋价格（“Price”）。

```python
#@tab all
# 如果没有安装pandas，只需取消对以下行的注释来安装pandas
# !pip install pandas
import pandas as pd

data = pd.read_csv(data_file)
print(data)
```

### 处理缺失值

注意，“NaN”项代表缺失值。
[**为了处理缺失的数据，典型的方法包括*插值法*和*删除法*，**]
其中插值法用一个替代值弥补缺失值，而删除法则直接忽略缺失值。
在(**这里，我们将考虑插值法**)。

通过位置索引`iloc`，我们将`data`分成`inputs`和`outputs`，
其中前者为`data`的前两列，而后者为`data`的最后一列。
对于`inputs`中缺少的数值，我们用同一列的均值替换“NaN”项。

```python
#@tab all
inputs, outputs = data.iloc[:, 0:2], data.iloc[:, 2]
inputs = inputs.fillna(inputs.mean())
print(inputs)
```

[**对于`inputs`中的类别值或离散值，我们将“NaN”视为一个类别。**]
由于“巷子类型”（“Alley”）列只接受两种类型的类别值“Pave”和“NaN”，
`pandas`可以自动将此列转换为两列“Alley_Pave”和“Alley_nan”。
巷子类型为“Pave”的行会将“Alley_Pave”的值设置为1，“Alley_nan”的值设置为0。
缺少巷子类型的行会将“Alley_Pave”和“Alley_nan”分别设置为0和1。

```python
#@tab all
inputs = pd.get_dummies(inputs, dummy_na=True)
print(inputs)
```

### 转换为张量格式

[**现在`inputs`和`outputs`中的所有条目都是数值类型，它们可以转换为张量格式。**]
当数据采用张量格式后，可以通过在 相关章节中引入的那些张量函数来进一步操作。

```python
from mxnet import np

X, y = np.array(inputs.to_numpy(dtype=float)), np.array(outputs.to_numpy(dtype=float))
X, y
```

```python
#@tab pytorch
import torch

X = torch.tensor(inputs.to_numpy(dtype=float))
y = torch.tensor(outputs.to_numpy(dtype=float))
X, y
```

```python
#@tab tensorflow
import tensorflow as tf

X = tf.constant(inputs.to_numpy(dtype=float))
y = tf.constant(outputs.to_numpy(dtype=float))
X, y
```

```python
#@tab paddle
import warnings
warnings.filterwarnings(action='ignore')
import paddle

X, y = paddle.to_tensor(inputs.values), paddle.to_tensor(outputs.values)
X, y
```

### 小结

* `pandas`软件包是Python中常用的数据分析工具中，`pandas`可以与张量兼容。
* 用`pandas`处理缺失的数据时，我们可根据情况选择用插值法和删除法。

### 练习

创建包含更多行和列的原始数据集。

1. 删除缺失值最多的列。
2. 将预处理后的数据集转换为张量格式。

**〔mxnet〕**
[Discussions](https://discuss.d2l.ai/t/1749)

**〔pytorch〕**
[Discussions](https://discuss.d2l.ai/t/1750)

**〔tensorflow〕**
[Discussions](https://discuss.d2l.ai/t/1748)

**〔paddle〕**
[Discussions](https://discuss.d2l.ai/t/11681)

## 推荐学习资源

- [Pandas 官方文档](https://pandas.pydata.org/docs/)
- [动手学深度学习：数据预处理（在线版）](https://zh.d2l.ai/chapter_preliminaries/pandas.html)
- [scikit-learn 官方文档 —— 数据预处理](https://scikit-learn.org/stable/modules/preprocessing.html)

## 关联技能点

→ `linux`、`shell`、`python`、`numpy`、`docker`
