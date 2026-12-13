+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "向量库与检索"
skill_id = "vecdb"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 16
description = "向量库与检索：HNSW/IVF 索引、Milvus/faiss 选型、过滤与召回质量调优。"
math = true
+++

# 向量库与检索

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`vecdb`

## 技能概述

向量库负责在高维 embedding 中快速找到相似项，是 RAG、语义缓存、工具发现和长期记忆的基础。核心矛盾是召回率、延迟、内存和过滤能力：暴力搜索最准但慢；HNSW 快但内存高；IVF/PQ 省内存但有量化误差。选型不能只看 benchmark，还要看元数据过滤、更新频率、运维成本和一致性需求。

主线：** embedding → 索引构建 → 近似检索 → 元数据过滤 → 重排 → 质量监控**。

```mermaid
flowchart TD
    A[文档切分与 embedding] --> B[向量写入索引]
    B --> C[HNSW / IVF / Flat 索引]
    D[查询 embedding] --> C
    C --> E[候选 Top-K]
    F[元数据/权限过滤] --> E
    E --> G[重排序]
    G --> H[返回上下文]
    H --> I[命中率/延迟监控]
```

## 核心机制

### 1. 索引类型

- **Flat**：精确搜索，数据小或评测基线适用。
- **HNSW**：图索引，查询快、召回高，内存占用较大。
- **IVF**：倒排聚类，先选桶再搜索，适合大规模。
- **PQ / SQ**：量化压缩，省内存但引入误差。
- **DiskANN**：面向磁盘的大规模索引。

### 2. 距离度量

余弦相似：
$$
s(q,d)=\frac{q\cdot d}{\|q\|\|d\|}
$$

内积适用于已归一化向量；欧氏距离需注意尺度。 embedding 模型和距离度量必须配套。

### 3. 元数据与权限过滤

真实系统经常需要按租户、时间、文档类型、权限级别过滤。注意：
- 后过滤可能让 Top-K 被过滤为空。
- 预过滤需要在索引层高效支持。
- 权限过滤必须在服务端执行，不能只靠 prompt。

### 4. 参数调优

- HNSW：`M`、`efConstruction`、`efSearch`。
- IVF：`nlist`、`nprobe`。
- 分片：按租户/时间/业务线分片降低搜索空间。
- 重排：先用向量召回较大候选，再用 cross-encoder 精排。

## 代码骨架

```python
def build_index(vectors, dim, metric="cosine", index_type="hnsw"):
    if index_type == "flat":
        index = faiss.IndexFlatIP(dim)
    elif index_type == "hnsw":
        index = faiss.IndexHNSWFlat(dim, 32)
        index.hnsw.efSearch = 128
    faiss.normalize_L2(vectors)
    index.add(vectors)
    return index

def search(index, query_vec, k=50):
    faiss.normalize_L2(query_vec)
    scores, ids = index.search(query_vec, k)
    return [(i, float(s)) for i, s in zip(ids[0], scores[0])]
```

工程要点：
- embedding 版本变化必须重建索引。
- 记录召回率@K、MRR 和端到端答案命中率。
- 删除更新要支持 tombstone 或增量重建。
- 大规模系统要监控 p99 延迟与内存占用。

## 对比表

| 方案 | 召回 | 速度 | 内存 | 适用 |
|---|---:|---:|---:|---|
| Flat | 最高 | 慢 | 高 | 小规模/基线 |
| HNSW | 高 | 快 | 高 | 在线 RAG |
| IVF | 中高 | 快 | 中 | 大规模 |
| PQ | 中 | 快 | 低 | 超大规模 |
| DiskANN | 高 | 中 | 低 | 磁盘常驻 |

## 面试追问链

- **Q：HNSW 为什么快？** → 通过多层近邻图实现近似最近邻搜索，少量跳数即可到达目标区域。
- **Q：IVF 的 nprobe 如何影响结果？** → nprobe 越大搜索桶越多，召回提高但延迟增加。
- **Q：为什么需要重排？** → 向量检索追求速度和召回，cross-encoder 能更准确判断 query-document 相关性。
- **Q：权限过滤有什么坑？** → 后过滤可能让结果为空，且容易在服务层遗漏导致越权。
- **Q：embedding 模型升级怎么办？** → 新模型生成新索引，双写过渡，按版本灰度切换。
- **Q：如何评估向量库？** → 看召回@K、MRR、p99 延迟、内存成本和端到端问答质量。

<!-- course-full-migration:llm-cookbook:选修-Large Language Models-4 -->
## 吴恩达 LLM 课程 · 大语言模型与语义搜索 · 第四章 稠密检索

### 第四章 稠密检索

 - [一、环境配置](#一、环境配置)
 - [二、面向语义检索的向量数据库](#二、面向语义检索的向量数据库)
     - [2.1 基础难度的查询](#2.1-基础难度的查询)
     - [2.2 中等难度的查询功能](#2.2-中等难度的查询功能)
     - [2.3 更复杂的查询功能](#2.3-更复杂的查询功能)
 - [三、从头构建语义向量库](#三、从头构建语义向量库)
     - [3.2 切块 chunking](#3.2-切块-chunking)
     - [3.2 生成 Embeddings](#3.2-生成-Embeddings)
     - [3.3 创建搜索索引](#3.3-创建搜索索引)

#### 一、环境配置
安装必须的 Python 库并且准备好后续内容所需要的 API KEYS

* 安装 Cohere 获取 Embedding
* 使用 Annoy 进行近似最近邻搜索
* dotenv 库是用来检查环境变量的~
* 'COHERE_API_KEY' 需要自己注册获取，网址：https://dashboard.cohere.com/api-keys

```python
# !pip install cohere
# !pip install weaviate-client
# !pip install python-dotenv
# !pip install Annoy
```

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地的 .env 文件
```

```python
import cohere
co = cohere.Client(os.environ['COHERE_API_KEY']) #获取 cohere 服务
```

```python
import weaviate
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY'])
```

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],
    }
)
print(client.is_ready()) #检查服务是否已经连接
```

#### 二、面向语义检索的向量数据库
![4-1.png](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/4-1.png)

如图所示，我们查询：“加拿大的首都是什么？” 假设此时我们有五个可能的回答或句子。我们可以像在 Embeddings 那一节中那样绘制它们。可以看到在图中，意义相似的句子会彼此靠近。因此，如果我们绘制这五个句子，我们会看到有关加拿大和法国首都的句子彼此靠近，而有关颜色的句子聚在右上方。

如果我们使用一个为搜索进行优化的 Embeddings 模型将 query 投影到相同的空间中，query 将最接近他所查询的答案。当我们询问“加拿大的首都是什么”时，它将最接近“加拿大的首都是渥太华”这个句子。

以上就是如何将 Embeddings 中学到的相似性和距离的特性应用于搜索。

```python
def dense_retrieval(query,
                    results_lang='en',
                    properties = ["text", "title", "url", "views", "lang", "_additional {distance}"],
                    num_results=5):
    """
    执行基于给定查询的稠密检索。

    参数：
    - query (str): 用作判断距离和相似性标准的查询。
    - results_lang (str): 过滤结果的语言（默认为英语，'en'）。
    - properties (list): 每个结果要检索的属性列表（默认包括"text"、"title"、"url"、"views"、"lang"和"_additional {distance}"）。
    - num_results (int): 要检索的结果数量。

    返回：
    - result (list): 基于稠密检索的检索到的文章列表。
    """
    nearText = {"concepts": [query]} #这里使用 query 作为评判距离和相似性的标准

    where_filter = {
    "path": ["lang"],
    "operator": "Equal",
    "valueString": results_lang
    }
    response = (
        client.query
        .get("Articles", properties)
        .with_near_text(nearText)
        .with_where(where_filter)
        .with_limit(num_results)
        .do()
    )

    result = response['data']['Get']['Articles']

    return result
```

```python
from utils import print_result #这个函数对结果进行排版，使展示出来的结果更易读
```

##### 2.1 基础难度的查询

在此对输出结果中的部分内容进行解释：_additional:{'distance': -154.75615} 结果中的 distance 代表 query 和 result 之间的距离。

```python
query = "Who wrote Hamlet?"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
query = "谁写了哈姆雷特？"
dense_retrieval_results = dense_retrieval(query,results_lang='zh')
print_result(dense_retrieval_results)
```

##### 2.2 中等难度的查询功能

下边对第一章和这一章中的方法进行了对比。从运行结果中可以看出两种方式的差异，其中 dense_retrieval 识别的结果更加准确。

```python
query = "What is the capital of Canada?"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
query = "山西在哪里？"
dense_retrieval_results = dense_retrieval(query,results_lang='zh')
print_result(dense_retrieval_results)
```

```python
from utils import keyword_search

query = "What is the capital of Canada?"
keyword_search_results = keyword_search(query, client)
print_result(keyword_search_results)
```

```python
from utils import keyword_search

query = "山西"
keyword_search_results = keyword_search(query, client,results_lang='zh')
print_result(keyword_search_results)
```

##### 2.3 更复杂的查询功能

我们问一些更难回答的问题，看看两种检索算法的差异。

```python
from utils import keyword_search

query = "Tallest person in history?"
keyword_search_results = keyword_search(query, client)
print_result(keyword_search_results)
```

```python
query = "Tallest person in history"
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

```python
from utils import keyword_search

query = "历史 最高 人"
keyword_search_results = keyword_search(query, client,results_lang='zh')
print_result(keyword_search_results)
```

```python
query = "历史上最高的人是谁？"
dense_retrieval_results = dense_retrieval(query, results_lang='zh')
print_result(dense_retrieval_results)
```

接下来，我们使用不同语言询问相同的问题，均用英文来回答。

理论上不同语言被 Embeddings 映射后应该在临近的空间内，识别结果应该是相似的。

我们来看一下 dense_retrieval 能否实现这样的效果。

```python
query = "أطول رجل في التاريخ" #历史上最高的人是谁？
dense_retrieval_results = dense_retrieval(query)
print_result(dense_retrieval_results)
```

用日语提问，中文回答

```python
query = "歴史上、最も背が高かった人物は誰ですか？"
dense_retrieval_results = dense_retrieval(query,  results_lang='zh')
print_result(dense_retrieval_results)
```

#### 三、从头构建语义向量库

构建语义向量库需要先对数据进行预处理，之后我们将处理好的文本映射成 Embeddings ，并用 Annoy 库为 Embeddings 构建索引。这样我们就构建了一个完整的语义向量库。

##### 3.1 文本预处理

```python
from annoy import AnnoyIndex
import numpy as np
import pandas as pd
import re
```

```python
text = """
Interstellar is a 2014 epic science fiction film co-written, directed, and produced by Christopher Nolan.
It stars Matthew McConaughey, Anne Hathaway, Jessica Chastain, Bill Irwin, Ellen Burstyn, Matt Damon, and Michael Caine.
Set in a dystopian future where humanity is struggling to survive, the film follows a group of astronauts who travel through a wormhole near Saturn in search of a new home for mankind.

Brothers Christopher and Jonathan Nolan wrote the screenplay, which had its origins in a script Jonathan developed in 2007.
Caltech theoretical physicist and 2017 Nobel laureate in Physics[4] Kip Thorne was an executive producer, acted as a scientific consultant, and wrote a tie-in book, The Science of Interstellar.
Cinematographer Hoyte van Hoytema shot it on 35 mm movie film in the Panavision anamorphic format and IMAX 70 mm.
Principal photography began in late 2013 and took place in Alberta, Iceland, and Los Angeles.
Interstellar uses extensive practical and miniature effects and the company Double Negative created additional digital effects.

Interstellar premiered on October 26, 2014, in Los Angeles.
In the United States, it was first released on film stock, expanding to venues using digital projectors.
The film had a worldwide gross over $677 million (and $773 million with subsequent re-releases), making it the tenth-highest grossing film of 2014.
It received acclaim for its performances, direction, screenplay, musical score, visual effects, ambition, themes, and emotional weight.
It has also received praise from many astronomers for its scientific accuracy and portrayal of theoretical astrophysics. Since its premiere, Interstellar gained a cult following,[5] and now is regarded by many sci-fi experts as one of the best science-fiction films of all time.
Interstellar was nominated for five awards at the 87th Academy Awards, winning Best Visual Effects, and received numerous other accolades"""
```

```python
text_zh = """

大革命时期(1919年—1927年).1919年爆发的五四运动成为新民主主义革命的开端,并直接促成1921年7月23日中国共产党第一次全国代表大会召开,宣告中国共产党的成立.此后,中国共产党不断发起工人暴动,反抗北洋政府统治.1924年国民党“一大”后,国民党与共产党实现第一次合作,促成1926年开始的北伐战争的胜利进行.1927年,国民党右派接连发动“四一二”反革命政变和“七一五”反革命政变,第一次国共合作破裂,国民大革命宣告失败.

土地革命战争时期(1927年—1937年).1927年8月1日,中国共产党领导南昌起义,开始武装反抗国民党的反动统治.1927年9月秋收起义后,确定了“农村包围城市,武装夺取政权”的革命道路,开辟了以井冈山为代表的无数农村革命根据地,并成功粉碎国民党的四次“围剿”.1933年—1934年,由于王明"左倾"错误路线影响,第五次反围剿失败.1934年10月开始中国工农红军被迫进行长征.1936年10月三大主力会师甘肃会宁,标志着长征的胜利结束.其间,日本侵占中国东北并不断向南推进.中共主张停止内战,一致抗日；而国民党采取“攘外必先安内”的不抵抗政策,导致国土沦丧.1936年西安事变和平解决后,国共第二次合作初步形成.

抗日战争时期(1931年—1945年).以1931年“九一八”事变为起点,中国人民进入了艰苦卓绝的14年抗战时期.以国共第二次合作为标志,抗日民族统一战线形成,全国人民团结一心,最终打败了日本侵略者,维护了国家的主权独立,极大地提高了国际地位.中国在此后成为联合国安理会五大常任理事国之一.

解放战争时期(1945年—1949年).1945年抗战胜利后,国共进行重庆谈判,签订关于和平建国问题的协定(即《双十协定》).1946年,蒋介石撕毁《双十协定》,发动内战.在中共的英明领导和人民群众的大力支持下,解放战争最终获得胜利.1949年10月1日,中华人民共和国中央人民政府成立,标志着新民主主义革命的基本结束和社会主义革命的开始.

"""
```

##### 3.2 切块 chunking

**为什么要切块？**
1. GPT 模型大多具有数十亿甚至上百亿的参数。进行一次前向传播需要大量的计算能力和内存。但是，大多数硬件设备（如 GPU ）都有内存限制，文档切块使模型能够在这些限制内工作。
2. GPT 模型有一个固定的最大序列长度，例如 1024 个 token。这意味着模型一次只能处理这么多 token。对于超过这个长度的文档，需要进行切块才能被模型处理。
3. 通过在多个文档块上进行训练，模型可以更好地学习和泛化到各种不同的文本样式和结构。
4. 对文档切块可以为训练数据提供更多的样本。例如，一个长文档可以被切块成多个部分，并分别作为单独的训练样本。

**本节使用两种方式进行切块：**
1. 按照句子进行切块。生成的 Embedding 关注句子级别的信息，基本不会出现超过模型上下文长度的情况。但生成的向量集中在句子的特定含义上，缺失了很多上下文的信息。这也意味着检索时可能会错过在段落或文档中找到的更广泛的上下文信息。

2. 按照段落进行切块。当生成一个完整段落或文档的 Embedding 时，既考虑了整个上下文，也可以考虑到文本中句子和短语之间的关系。这可以产生更全面的向量表示，从而捕获文本的更广泛的含义和主题。但是，较大的输入文本大小可能会引入噪声或淡化单个句子或短语的重要性，从而在查询时难以找到精确的匹配。而且较长的段落依旧可能超出上下文限制。

![4-2.png](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/4-2.png)

如图所示，切块后将 query 以及搜索内容都映射到 Embeddings 空间，对比 query 和搜索内容的相似性以及距离，将会寻找到最符合的答案。

```python
# 对句子进行拆分
texts = text.split('.')

# 清除回车和分行
texts = np.array([t.strip(' \n') for t in texts])

print(texts)
```

```python
# 对句子进行拆分
texts_zh = text_zh.split('.')

# 清除回车和分行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])

print(texts_zh)
```

```python
# 对段落进行拆分
texts = text.split('\n\n')

# 删除空格和新行
texts = np.array([t.strip(' \n') for t in texts])

print(texts)
```

```python
# 对段落进行拆分
texts_zh = text_zh.split('\n\n')

# 删除空格和新行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])

print(texts_zh)
```

```python
# 对句子进行拆分
texts = text.split('.')

# 清楚空格和分行
texts = np.array([t.strip(' \n') for t in texts])
```

```python
# 对句子进行拆分
texts_zh = text_zh.split('.')

# 清楚空格和分行
texts_zh = np.array([t.strip(' \n') for t in texts_zh])
```

为了增加每个分句对模型的可读性，我们为每个句子前添加整段文字的主题内容

```python
title = 'Interstellar (film)'

texts = np.array([f"{title} {t}" for t in texts])
```

```python
print(texts)
```

```python
title_zh = '新民主主义革命4个发展阶段'

texts_zh = np.array([f"{title_zh} {t}" for t in texts_zh])
```

```python
print(texts_zh)
```

##### 3.2 生成 Embeddings

我们将处理后的 texts 传入 cohere 的 embed 函数中生成 Embeddings

```python
response = co.embed(
    texts=texts.tolist()
).embeddings #用 text 生成 Embeddings
```

我们查看一下生成的 embeds 的形状，可以看到不同长度的句子都被映射成相同维度的 Embeddings

```python
embeds = np.array(response)
print(embeds.shape)
```

```python
response_zh = co.embed(
    texts=texts_zh.tolist(),
    model="embed-multilingual-v2.0"
).embeddings #用 text 生成 Embeddings
```

```python
embeds_zh = np.array(response_zh)
print(embeds_zh.shape)
```

使用的模型不同，所以 Embedding 维度会有所不同

##### 3.3 创建搜索索引

在这一小节中我们会用到 Annoy 库构建索引。这里对 Annoy 做一个简单的科普：
* Annoy 算法的目标是建立一个数据结构能够在较短的时间内找到任何查询点的最近点，在精度允许的条件下通过牺牲准确率来换取比暴力搜索要快的多的搜索速度。
* Annoy 的目标是建立一个数据结构，使得查询一个点的最近邻点的时间复杂度是次线性。
* Annoy 通过建立一个二叉树来使得每个点查找时间复杂度是 O(log n)。

```python
search_index = AnnoyIndex(embeds.shape[1], 'angular')# 这里我们使用 Annoy 算法构建与 embeds 相同个数的索引。

# 将所有的向量添加到搜索索引中
for i in range(len(embeds)):
    search_index.add_item(i, embeds[i])

search_index.build(10) # 10 棵树
search_index.save('test.ann')
```

```python
search_index_zh = AnnoyIndex(embeds_zh.shape[1], 'angular')# 这里我们使用 Annoy 算法构建与 embeds 相同个数的索引。

# 将所有的向量添加到搜索索引中
for i in range(len(embeds_zh)):
    search_index_zh.add_item(i, embeds_zh[i])

search_index_zh.build(10) # 10 棵树
search_index_zh.save('test_zh.ann')
```

构建 search 函数的主要操作为：
1. 把 query 映射到 Embeddings 空间
2. 采用最近邻算法搜寻 search_index 中与 query 距离最相近的向量
3. 生成结果

```python
pd.set_option('display.max_colwidth', None)

def search(query):

  # 先把 query 映射到 Embeddings 空间
  query_embed = co.embed(texts=[query]).embeddings

  # 找到映射空间内与 query_embed 最邻近的 text
  similar_item_ids = search_index.get_nns_by_vector(query_embed[0],
                                                    3,
                                                  include_distances=True)
  # 生成结果
  results = pd.DataFrame(data={'texts': texts[similar_item_ids[0]],
                              'distance': similar_item_ids[1]})

  print(texts[similar_item_ids[0]])

  return results
```

```python
query = "How much did the film make?"
search(query)
```

```python
def search_zh(query):

  # 先把 query 映射到 Embeddings 空间
  query_embed = co.embed(texts=[query], model="embed-multilingual-v2.0").embeddings

  # 找到映射空间内与 query_embed 最邻近的 text
  similar_item_ids = search_index_zh.get_nns_by_vector(query_embed[0],
                                                    3,
                                                  include_distances=True)
  # 生成结果
  results = pd.DataFrame(data={'texts': texts_zh[similar_item_ids[0]],
                              'distance': similar_item_ids[1]})

  print(texts_zh[similar_item_ids[0]])

  return results
```

```python
query = "大革命时期是哪几年？"
search_zh(query)
```

将结果存储为 pandas 的 Dataframe 格式，可以让我们更好的分析结果

<!-- course-full-migration:llm-cookbook:必修四-4 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第四章 向量数据库与词向量(Vectorstores and Embeddings)

### 第四章 向量数据库与词向量(Vectorstores and Embeddings)

 - [一、环境配置](#一、环境配置)
 - [二、读取文档](#二、读取文档)
 - [三、Embeddings](#三、Embeddings)
 - [四、Vectorstores](#四、Vectorstores)
     - [4.1 初始化Chroma](#4.1-初始化Chroma)
     - [4.2 相似性搜索(Similarity Search)](#4.2-相似性搜索(Similarity-Search))
 - [五、失败的情况(Failure modes)](#五、失败的情况(Failure-modes))

回顾一下检索增强生成（RAG）的整体工作流程：

![overview.jpeg](/img/llm-cookbook/att/003.jpg)

#### 一、环境配置

在当前文件夹下新建`.env`文件，内容为`OPENAI_API_KEY = "sk-..."`

由于本章节需要使用`PyPDFLoader`、`Chroma`，故需要安装依赖包`pypdf`、`chromadb`

```python
import os
import openai
import sys
sys.path.append('../..')

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地.env文件

openai.api_key  = os.environ['OPENAI_API_KEY']
```

前两节课我们讨论了`Document Loading`（文档加载）和`Splitting`（分割）。

下面我们将使用前两节课的知识对文档进行加载分割。

#### 二、读取文档

下面文档的课程链接 https://see.stanford.edu/Course/CS229 ，可在该网站上下载对应的课程讲义

```python
from langchain.document_loaders import PyPDFLoader

# 加载 PDF
loaders = [
    # 故意添加重复文档，使数据混乱
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture02.pdf"),
    PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture03.pdf")
]
docs = []
for loader in loaders:
    docs.extend(loader.load())
```

下面文档是datawhale官方开源的matplotlib教程链接 https://datawhalechina.github.io/fantastic-matplotlib/index.html ，可在该网站上下载对应的教程

```python
from langchain.document_loaders import PyPDFLoader

# 加载 PDF
loaders_chinese = [
    # 故意添加重复文档，使数据混乱
    PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf"),
    PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf"),
    PyPDFLoader("docs/matplotlib/第二回：艺术画笔见乾坤.pdf"),
    PyPDFLoader("docs/matplotlib/第三回：布局格式定方圆.pdf")
]
docs_chinese = []
for loader in loaders_chinese:
    docs_chinese.extend(loader.load())
```

在文档加载后，我们可以使用`RecursiveCharacterTextSplitter`(递归字符文本拆分器)来创建块。

```python
# 分割文本
from langchain.text_splitter import RecursiveCharacterTextSplitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1500,  # 每个文本块的大小。这意味着每次切分文本时，会尽量使每个块包含 1500 个字符。
    chunk_overlap = 150  # 每个文本块之间的重叠部分。
)
```

```python
splits = text_splitter.split_documents(docs)
```

```python
len(splits)
```

```python
splits_chinese = text_splitter.split_documents(docs_chinese)
```

```python
len(splits_chinese)
```

#### 三、Embeddings

什么是`Embeddings`？

在机器学习和自然语言处理（NLP）中，`Embeddings`（嵌入）是一种将类别数据，如单词、句子或者整个文档，转化为实数向量的技术。这些实数向量可以被计算机更好地理解和处理。嵌入背后的主要想法是，相似或相关的对象在嵌入空间中的距离应该很近。

举个例子，我们可以使用词嵌入（word embeddings）来表示文本数据。在词嵌入中，每个单词被转换为一个向量，这个向量捕获了这个单词的语义信息。例如，"king" 和 "queen" 这两个单词在嵌入空间中的位置将会非常接近，因为它们的含义相似。而 "apple" 和 "orange" 也会很接近，因为它们都是水果。而 "king" 和 "apple" 这两个单词在嵌入空间中的距离就会比较远，因为它们的含义不同。

让我们取出我们的切分部分并对它们进行`Embedding`处理。

```python
from langchain.embeddings.openai import OpenAIEmbeddings
embedding = OpenAIEmbeddings(model='text-embedding-3-small')
```

在使用真实文档数据的例子之前，让我们用几个测试案例的句子来试试，以便了解`embedding`。

下面有几个示例句子，其中前两个非常相似，第三个与之无关。然后我们可以使用`embedding`类为每个句子创建一个`embedding`。

```python
sentence1 = "i like dogs"
sentence2 = "i like canines"
sentence3 = "the weather is ugly outside"
```

```python
embedding1 = embedding.embed_query(sentence1)
embedding2 = embedding.embed_query(sentence2)
embedding3 = embedding.embed_query(sentence3)
```

```python
sentence1_chinese = "我喜欢狗"
sentence2_chinese = "我喜欢犬科动物"
sentence3_chinese = "外面的天气很糟糕"
```

```python
embedding1_chinese = embedding.embed_query(sentence1_chinese)
embedding2_chinese = embedding.embed_query(sentence2_chinese)
embedding3_chinese = embedding.embed_query(sentence3_chinese)
```

然后我们可以使用`numpy`来比较它们，看看哪些最相似。

我们期望前两个句子应该非常相似。

然后，第一和第二个与第三个相比应该相差很大。

我们将使用点积来比较两个嵌入。

如果你不知道什么是点积，没关系。你只需要知道的重要一点是，分数越高句子越相似。

```python
import numpy as np
```

```python
np.dot(embedding1, embedding2)
```

```python
np.dot(embedding1, embedding3)
```

```python
np.dot(embedding2, embedding3)
```

我们可以看到前两个`embedding`的分数相当高，为0.96。

如果我们将第一个`embedding`与第三个`embedding`进行比较，我们可以看到它明显较低，约为0.77。

如果我们将第二个`embedding`和第三个`embedding`进行比较，我们可以看到它的分数大约为0.75。

```python
np.dot(embedding1_chinese, embedding2_chinese)
```

```python
np.dot(embedding1_chinese, embedding3_chinese)
```

```python
np.dot(embedding2_chinese, embedding3_chinese)
```

我们可以看到前两个`embedding`的分数相当高，为0.94。

如果我们将第一个`embedding`与第三个`embedding`进行比较，我们可以看到它明显较低，约为0.79。

如果我们将第二个`embedding`和第三个`embedding`进行比较，我们可以看到它的分数大约为0.78。

#### 四、Vectorstores

##### 4.1 初始化Chroma

Langchain集成了超过30个不同的向量存储库。我们选择Chroma是因为它轻量级且数据存储在内存中，这使得它非常容易启动和开始使用。

```python
from langchain.vectorstores import Chroma
```

```python
persist_directory = 'docs/chroma/cs229_lectures/'
```

```python
!rm -rf './docs/chroma/cs229_lectures'  # 删除旧的数据库文件（如果文件夹中有文件的话），window电脑请手动删除
```

```python
vectordb = Chroma.from_documents(
    documents=splits,
    embedding=embedding,
    persist_directory=persist_directory  # 允许我们将persist_directory目录保存到磁盘上
)
```

```python
print(vectordb._collection.count())
```

```python
persist_directory_chinese = 'docs/chroma/matplotlib/'
```

```python
!rm -rf './docs/chroma/matplotlib'  # 删除旧的数据库文件（如果文件夹中有文件的话）
```

```python
vectordb_chinese = Chroma.from_documents(
    documents=splits_chinese,
    embedding=embedding,
    persist_directory=persist_directory_chinese  # 允许我们将persist_directory目录保存到磁盘上
)
```

```python
print(vectordb_chinese._collection.count())
```

我们可以看到英文版的长度也是209、中文版的长度也是30，这与我们之前的切分数量是一样的。现在让我们开始使用它。

##### 4.2 相似性搜索(Similarity Search)

```python
question = "is there an email i can ask for help"  # "有我可以寻求帮助的电子邮件吗"
```

```python
docs = vectordb.similarity_search(question,k=3)
```

```python
len(docs)
```

```python
docs[0].page_content
```

如果我们查看第一个文档的内容，我们可以看到它实际上是关于一个电子邮件地址，cs229-qa@cs.stanford.edu。

这是我们可以向其发送问题的电子邮件，所有的助教都会阅读这些邮件。

```python
question_chinese = "Matplotlib是什么？" 
```

```python
docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=3)
```

```python
len(docs_chinese)
```

```python
docs_chinese[0].page_content
```

如果我们查看第一个文档的内容，我们可以看到它实际上是关于Matplotlib的介绍

在此之后，我们要确保通过运行vectordb.persist来持久化向量数据库，以便我们在未来的课程中使用。

让我们保存它，以便以后使用！

```python
vectordb.persist()
```

```python
vectordb_chinese.persist()
```

#### 五、失败的情况(Failure modes)

这看起来很好，基本的相似性搜索很容易就能让你完成80%的工作。

但是，可能会出现一些相似性搜索失败的情况。

这里有一些可能出现的边缘情况——我们将在下一堂课中修复它们。

```python
question = "what did they say about matlab?"  # "他们对 matlab 有何评价？"
```

```python
docs = vectordb.similarity_search(question,k=5)
```

```python
question_chinese = "Matplotlib是什么？"
```

```python
docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=5)
```

请注意，我们得到了重复的块（因为索引中有重复的 `MachineLearning-Lecture01.pdf`、`第一回：Matplotlib初相识.pdf`）。

语义搜索获取所有相似的文档，但不强制多样性。

`docs[0]` 和 `docs[1]` 是完全相同的，以及`docs_chinese[0]` 和 `docs_chinese[1]` 是完全相同的。

```python
docs[0]
```

```python
docs[1]
```

```python
docs_chinese[0]
```

```python
docs_chinese[1]
```

我们可以看到一种新的失败的情况。

下面的问题询问了关于第三讲的问题，但也包括了来自其他讲的结果。

```python
question = "what did they say about regression in the third lecture?"  # "他们在第三讲中是怎么谈论回归的？"
```

```python
docs = vectordb.similarity_search(question,k=5)
```

```python
for doc in docs:
    print(doc.metadata)
```

```python
print(docs[4].page_content)
```

```python
question_chinese = "他们在第二讲中对Figure说了些什么？"  
```

```python
docs_chinese = vectordb_chinese.similarity_search(question_chinese,k=5)
```

```python
for doc_chinese in docs_chinese:
    print(doc_chinese.metadata)
```

```python
print(docs_chinese[2].page_content)
```

在下一讲中讨论的方法可以用来解决这两个问题！

<!-- course-full-migration:llm-cookbook:选修-Advanced Retrieval-2 -->
## 吴恩达 LLM 课程 · 基于 Chroma 的高级检索 · 第二章 基于嵌入的检索技术概述

### 第二章 基于嵌入的检索技术概述

<div class="toc">
    <ul class="toc-item">
        <li><span><a href="#一课程notebook注意事项" data-toc-modified-id="一、课程notebook注意事项">一、课程notebook注意事项</a></span></li>
        <li>
        <span><a href="#二课程内容" data-toc-modified-id="二、课程内容">二、课程内容</a></span></li><li>
        <ul class="toc-item">
            <li><span><a href="#21-系统运作原理" data-toc-modified-id="2.1 系统运作原理">2.1 系统运作原理</a></span></li>
            <li><span><a href="#22-系统具体实现" data-toc-modified-id="2.2 系统具体实现">2.2 系统具体实现</a></span></li>
        </ul>
        </li>
    </ul>
</div>

#### 一、课程notebook注意事项

- 在notebook运行的过程中，可能会弹出大量的warning。这是正常现象且并不影响后续结果，可以忽略。
- 部分操作（如调用LLM或使用生成的数据集）可能产生不可预测的返回结果，因此输出结果可能和视频中不同。

#### 二、课程内容
第一节课中，我们将回顾嵌入式检索系统中的一些元素，以及它们如何在一个检索增强的生成循环中与一个大型语言模型（LLM）一起配合使用。
##### 2.1 系统运作原理
Chorma进行检索增强的方式是，用户请求通过用有相同嵌入的模型运行该请求来生成嵌入。
嵌入后，检索系统采用最近邻的方法找到最相关的文档。
最后把查询请求和相关文档一起交给LLM， LLM从检索到的文档中的综合信息来生成答案。
换言之，该过程就像一场开卷考试，RAG通过翻书找答案来应对提问，LLM会根据提问和RAG的参考答案来综合给出回答。

![5ce8f7ab80d2edf5dc5111c4b5f498c.png](/img/llm-cookbook/att/022.png)

#### 2.2 系统具体实现

首先，从工具库中引入一些辅助函数。helper_utils.py 文件可在当前目录中找到。
该函数是一个基础的自动换行函数，它能够以一种美观、整洁的方式查看文档。

```python
from helper_utils import word_wrap
```

```python
# 导入PDF阅读器
from pypdf import PdfReader
# 使用《北京2024年政府工作报告》作为示例文件
reader = PdfReader ("./data/北京2024年政府工作报告.pdf")
# 从该文件中提取文本，并跳过空格
pdf_texts=[p.extract_text().strip() for p in reader.pages]

# 过滤空行，因为检索系统不能接受空行
pdf_texts=[text for text in pdf_texts if text]
# 打印文档第一页作为输出示例
print(word_wrap(pdf_texts[0]))
```

如果想查看该pdf文件的话，请在data目录里查找。

```python
# 在LangChain工具集中，使用递归字符文本拆分器和句子转换器令牌文本拆分器。
# 字符拆分器可以根据特定的分隔符递归地划分文本，使得它可以在文本中查找指定的字符并在这些字符处将文本分割成更小的片段。
# 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：（将1080改为自己的vpn端口号）
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter, SentenceTransformersTokenTextSplitter
import os
os.environ['HTTPS_PROXY']='http://127.0.0.1:1080'
os.environ["HTTP_PROXY"]='http://127.0.0.1:1080'
```

```python
character_splitter = RecursiveCharacterTextSplitter(
    #separators=["\n\n", "\n", ". ", " ", ""],英文文档的分割符示例
    separators=["\n\n", "\n", "。", "，", "、", "；", ""],
    chunk_size=1000,
    chunk_overlap=0
)
character_split_texts = character_splitter.split_text('\n\n'.join(pdf_texts))

print(word_wrap(character_split_texts[10]))
print(f"\nTotal chunks: {len(character_split_texts)}")
```

```python
# 创建分词器实例，假设可以通过某种方式传入model实例
# 这里的代码需要根据实际的API和参数进行调整
# 为了适应中文文档的要求，这里指定多语言模型 all-mpnet-base-v2 其初始化格式如下：
# __init__(chunk_overlap: int = 50, model_name: str = 'sentence-transformers/all-mpnet-base-v2', tokens_per_chunk: Optional[int] = None, **kwargs: Any) → None
token_splitter = SentenceTransformersTokenTextSplitter(chunk_overlap=0,model_name='sentence-transformers/paraphrase-xlm-r-multilingual-v1', tokens_per_chunk=128)

token_split_texts = []
# for text in preprocessed_texts:
for text in character_split_texts:
    token_split_texts += token_splitter.split_text(text)

print(word_wrap(token_split_texts[10]))
print(f"\nTotal chunks: {len(token_split_texts)}")
```

上下文窗口大小限制是一个小陷阱。没有处理过嵌入可能会忽略嵌入模型上下文窗口大小限制。上下文窗口大小很关键，一个嵌入模型固定的上下文窗口大小规定了在给定时间内能够考虑的一定数量的词。也就是模型能够“看到”和处理的文本长度。如果文本超过了模型的上下文窗口大小，模型可能无法捕捉到超出窗口范围的文本信息，这可能会影响嵌入的质量和最终的检索或生成结果的准确性。

```python
# 使用BERT来实现句子转换器
# 句子转换器是出色的嵌入模型，内置于 Chorma 中，开源且所有权重可在线获取。
# 下面的工作是为了创建一个句子转换器嵌入函数，使其能够和 Chorma 一起使用。
import chromadb
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings

# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型（推荐）
embedding_function = embedding_functions.OpenAIEmbeddingFunction(
                api_key=openai_api_key,
                model_name="text-embedding-ada-002"
            )

# 方式3：HuggingFace的嵌入函数，需要下载模型，本地计算，对网络要求高
# embedding_function = embedding_functions.HuggingFaceEmbeddingFunction(
#     api_key="hf_",  # 填入你的 huggingface Access Token
#     model_name="jinaai/jina-embeddings-v2-base-zh"  # 指定模型
# )
## 中文备选模型
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

# print(embedding_function([token_split_texts[10]]))
```

```python
# 接下来是设置Chroma
chroma_client = chromadb.Client()
# 注意这里的名称（beijing_annual_report_2024）可以自己定义，但要求格式是str
chroma_collection = chroma_client.create_collection("beijing_annual_report_2024", embedding_function=embedding_function)

ids = [str(i) for i in range(len(token_split_texts))]

chroma_collection.add(ids=ids, documents=token_split_texts)
chroma_collection.count()
```

```python
# 现在所有内容都加载到了Chorma中，让我们连接一个LLM并构建一个完整的检索增强生成（RAG)系统
# 接下来演示查询、检索和LLM是如何一起工作的
query = "财政总收入是多少?"

# 查询Chorma来获取结果，请求5个结果
results = chroma_collection.query(query_texts=[query], n_results=5)
retrieved_documents = results['documents'][0]

for document in retrieved_documents:
    print(word_wrap(document))
    print('\n')
```

```python
# 接下来，将这些结果与LLM一起使用，来回答查询
# 使GPT进行操作，以便拥有一个OpenAI客户端
# 在此之前需要在当前目录中创建
import os
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
# 在当前目录下创建.env文件（注意该文件没有后缀名）
# 文件内容为 OPENAI_API_KEY="sk-"（引号部分是自己的openai_api_key,通过登录openai官网，找到API keys就可以查询)
_ = load_dotenv(find_dotenv())
openai.api_key = os.environ['OPENAI_API_KEY']

openai_client = OpenAI()
```

```python
# 使用GPT3.5 Turbo完成后续操作
def rag(query, retrieved_documents, model="gpt-3.5-turbo"):
    information = "\n\n".join(retrieved_documents)
    
# 英文prompt
#   messages = [
#        {
#           "role": "system",
#           "content": "You are a helpful expert financial research assistant. Your users are asking questions about information contained in an annual report."
#           "You will be shown the user's question, and the relevant information from the annual report. Answer the user's question using only this information."
#       },
#        {"role": "user", "content": f"Question: {query}. \n Information: {information}"}
#   ]

# 中文prompt
    messages = [
        {
            "role": "system",
            "content": "你是一个有用的专家级财务研究助手。你的用户正在询问年度报告中包含的信息相关的问题。"
                       "你将看到用户的问题和年度报告中的相关信息。请仅使用这些信息回答用户的问题。"
        },
        {"role": "user", "content": f"问题：{query}。\n信息：{information}"}
    ]
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    return content
```

```python
# 得到最终的回答
output = rag(query=query, retrieved_documents=retrieved_documents)

print(word_wrap(output))
```

## 中文备选模型
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

# print(embedding_function([token_split_texts[10]]))
```

```python
# 接下来是设置Chroma
chroma_client = chromadb.Client()
# 注意这里的名称（beijing_annual_report_2024）可以自己定义，但要求格式是str
chroma_collection = chroma_client.create_collection("beijing_annual_report_2024", embedding_function=embedding_function)

ids = [str(i) for i in range(len(token_split_texts))]

chroma_collection.add(ids=ids, documents=token_split_texts)
chroma_collection.count()
```

```python
# 现在所有内容都加载到了Chorma中，让我们连接一个LLM并构建一个完整的检索增强生成（RAG)系统
# 接下来演示查询、检索和LLM是如何一起工作的
query = "财政总收入是多少?"

# 查询Chorma来获取结果，请求5个结果
results = chroma_collection.query(query_texts=[query], n_results=5)
retrieved_documents = results['documents'][0]

for document in retrieved_documents:
    print(word_wrap(document))
    print('\n')
```

```python
# 接下来，将这些结果与LLM一起使用，来回答查询
# 使GPT进行操作，以便拥有一个OpenAI客户端
# 在此之前需要在当前目录中创建
import os
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
# 在当前目录下创建.env文件（注意该文件没有后缀名）
# 文件内容为 OPENAI_API_KEY="sk-"（引号部分是自己的openai_api_key,通过登录openai官网，找到API keys就可以查询)
_ = load_dotenv(find_dotenv())
openai.api_key = os.environ['OPENAI_API_KEY']

openai_client = OpenAI()
```

```python
# 使用GPT3.5 Turbo完成后续操作
def rag(query, retrieved_documents, model="gpt-3.5-turbo"):
    information = "\n\n".join(retrieved_documents)
    
# 英文prompt
#   messages = [
#        {
#           "role": "system",
#           "content": "You are a helpful expert financial research assistant. Your users are asking questions about information contained in an annual report."
#           "You will be shown the user's question, and the relevant information from the annual report. Answer the user's question using only this information."
#       },
#        {"role": "user", "content": f"Question: {query}. \n Information: {information}"}
#   ]

# 中文prompt
    messages = [
        {
            "role": "system",
            "content": "你是一个有用的专家级财务研究助手。你的用户正在询问年度报告中包含的信息相关的问题。"
                       "你将看到用户的问题和年度报告中的相关信息。请仅使用这些信息回答用户的问题。"
        },
        {"role": "user", "content": f"问题：{query}。\n信息：{information}"}
    ]
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    return content
```

```python
# 得到最终的回答
output = rag(query=query, retrieved_documents=retrieved_documents)

print(word_wrap(output))
```

## 中文备选模型
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

# print(embedding_function([token_split_texts[10]]))
```

```python
# 接下来是设置Chroma
chroma_client = chromadb.Client()
# 注意这里的名称（beijing_annual_report_2024）可以自己定义，但要求格式是str
chroma_collection = chroma_client.create_collection("beijing_annual_report_2024", embedding_function=embedding_function)

ids = [str(i) for i in range(len(token_split_texts))]

chroma_collection.add(ids=ids, documents=token_split_texts)
chroma_collection.count()
```

```python
# 现在所有内容都加载到了Chorma中，让我们连接一个LLM并构建一个完整的检索增强生成（RAG)系统
# 接下来演示查询、检索和LLM是如何一起工作的
query = "财政总收入是多少?"

# 查询Chorma来获取结果，请求5个结果
results = chroma_collection.query(query_texts=[query], n_results=5)
retrieved_documents = results['documents'][0]

for document in retrieved_documents:
    print(word_wrap(document))
    print('\n')
```

```python
# 接下来，将这些结果与LLM一起使用，来回答查询
# 使GPT进行操作，以便拥有一个OpenAI客户端
# 在此之前需要在当前目录中创建
import os
import openai
from openai import OpenAI
from dotenv import load_dotenv, find_dotenv
# 在当前目录下创建.env文件（注意该文件没有后缀名）
# 文件内容为 OPENAI_API_KEY="sk-"（引号部分是自己的openai_api_key,通过登录openai官网，找到API keys就可以查询)
_ = load_dotenv(find_dotenv())
openai.api_key = os.environ['OPENAI_API_KEY']

openai_client = OpenAI()
```

```python
# 使用GPT3.5 Turbo完成后续操作
def rag(query, retrieved_documents, model="gpt-3.5-turbo"):
    information = "\n\n".join(retrieved_documents)
    
# 英文prompt
#   messages = [
#        {
#           "role": "system",
#           "content": "You are a helpful expert financial research assistant. Your users are asking questions about information contained in an annual report."
#           "You will be shown the user's question, and the relevant information from the annual report. Answer the user's question using only this information."
#       },
#        {"role": "user", "content": f"Question: {query}. \n Information: {information}"}
#   ]

# 中文prompt
    messages = [
        {
            "role": "system",
            "content": "你是一个有用的专家级财务研究助手。你的用户正在询问年度报告中包含的信息相关的问题。"
                       "你将看到用户的问题和年度报告中的相关信息。请仅使用这些信息回答用户的问题。"
        },
        {"role": "user", "content": f"问题：{query}。\n信息：{information}"}
    ]
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    return content
```

```python
# 得到最终的回答
output = rag(query=query, retrieved_documents=retrieved_documents)

print(word_wrap(output))
```

## 推荐学习资源

- [FAISS 官方文档](https://github.com/facebookresearch/faiss/wiki)
- [Milvus 官方文档](https://milvus.io/docs)
- [HNSW 论文 (arXiv:1603.09320)](https://arxiv.org/abs/1603.09320)
- [RAG 原论文 (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)

## 关联技能点

→ `embedding`、`rerank`、`llm-system`、`data-pipeline`、`semantic-cache`、`quant`

