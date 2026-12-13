+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Pandas"
skill_id = "pandas"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [Pandas 官方文档](https://pandas.pydata.org/docs/)
- [动手学深度学习：数据预处理（在线版）](https://zh.d2l.ai/chapter_preliminaries/pandas.html)
- [scikit-learn 官方文档 —— 数据预处理](https://scikit-learn.org/stable/modules/preprocessing.html)

## 关联技能点

→ `linux`、`shell`、`python`、`numpy`、`docker`
