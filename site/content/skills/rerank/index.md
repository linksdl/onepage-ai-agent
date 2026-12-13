+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "重排序"
skill_id = "rerank"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 23:57"
version = 6
description = "cross-encoder 重排、混合检索融合、RRF 分数归一与 Top-K 质量问题定位。"
math = true
+++

# 重排序

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`rerank`

## 技能概述

重排序是检索系统的第二阶段：召回阶段用向量或关键词快速取回候选，重排阶段用更强的交叉编码模型对 query-document 对逐条打分，再把最相关的少量文档送进大模型。它解决的是"召回够全但前几名不准"的问题，是 RAG 和搜索问答里性价比最高的组件之一。

主线：**多路召回 → 候选合并 → cross-encoder 精排 → 去冗余 → Top-N 上下文**。

```mermaid
flowchart TD
    A[用户查询 q] --> B[向量召回 Top-K]
    A --> C[关键词召回 Top-K]
    B --> D[候选去重与合并]
    C --> D
    D --> E[Cross-Encoder 逐对打分]
    E --> F[按分数重排]
    F --> G[MMR/多样性过滤]
    G --> H[送入 LLM 生成]
```

## 核心机制

### 1. Bi-Encoder 与 Cross-Encoder

- **Bi-Encoder**：query 和 document 分别编码为向量，用内积/余弦相似度检索。可预计算文档向量，速度快。
- **Cross-Encoder**：把 $[q;d]$ 拼接后一起送入 Transformer，注意力能直接建模词项交互，相关性更准，但无法离线缓存全部组合。

打分形式：
$$
s(q,d)=\sigma\big(f_\theta([\\mathrm{CLS}]\,q\,[\\mathrm{SEP}]\,d)\big)
$$

其中 $f_\theta$ 输出相关性 logit。训练数据通常来自点击日志、人工标注或大模型标注的 query-document 对。

### 2. 混合检索融合

向量召回擅长语义近似，BM25 擅长精确术语、编号、人名。常用融合方式：
- 加权分数融合：先对两路分数归一化，再线性加权。
- RRF（Reciprocal Rank Fusion）：只依赖排名，跨系统更稳：
$$
\\mathrm{RRF}(d)=\sum_{r\in R}\frac{1}{k+\mathrm{rank}_r(d)}
$$
- 规则优先：对精确匹配、时间范围、权限过滤做硬约束。

### 3. 重排后的上下文构造

重排不是单纯取前 $N$ 条：
- 去掉高度重复段落，避免上下文被同一文档占满。
- 控制 token 预算，优先保留支持答案的片段。
- 保留来源元信息，便于后续引用与校验。
- 对长文档先切片再重排，避免整篇文档稀释相关段落。

## 代码骨架

```python
from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def hybrid_retrieve(query, vector_index, bm25_index, topk=50):
    vec_hits = vector_index.search(query, topk=topk)
    kw_hits = bm25_index.search(query, topk=topk)
    return reciprocal_rank_fusion([vec_hits, kw_hits], k=60)

def rerank(query, candidates, topn=8):
    pairs = [(query, c.text) for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return deduplicate([c for c, _ in ranked[:topn]])
```

工程注意点：
- cross-encoder 延迟随候选数线性增长，召回 Top-K 需要压到合理范围。
- 领域差异大时要微调重排模型，通用模型会误判内部术语。
- 用 NDCG@10、MRR、答案命中率评估，而不是只看离线 AUC。

## 对比表

| 方案 | 速度 | 相关性 | 是否可缓存文档向量 | 典型用途 |
|---|---:|---:|---:|---|
| BM25 | 快 | 中 | 是 | 关键词精确匹配 |
| Bi-Encoder | 快 | 中高 | 是 | 大规模召回 |
| Cross-Encoder | 慢 | 高 | 否 | Top-50 精排 |
| LLM Reranker | 慢且贵 | 高 | 否 | 复杂判断、解释性排序 |
| ColBERT / 晚交互 | 中 | 高 | 部分可缓存 | 细粒度匹配 |

## 面试追问链

- **Q：为什么召回后还要重排？** → 召回追求高召回率，使用可预计算的双塔向量；重排追求前几名精度，用交叉注意力看 query-document 交互。
- **Q：cross-encoder 为什么不能替代向量检索？** → 它需要对每个候选对单独前向，无法在海量语料中低延迟检索。
- **Q：RRF 为什么适合混合检索？** → 它只用排名，不依赖不同检索器的分数尺度，工程上更稳健。
- **Q：如何选择重排候选数？** → 用端到端指标做消融：候选越多召回上限越高，但延迟与误排风险也上升。
- **Q：重排后送入 LLM 还要注意什么？** → 去重复、控预算、保留来源、按证据强度排序，避免长文档淹没关键片段。
- **Q：怎么评估 RAG 里的重排效果？** → 分层看召回命中率、NDCG、上下文忠实度和最终答案正确率，不能只看相似度指标。

<!-- course-full-migration:llm-cookbook:选修-Large Language Models-5 -->
## 吴恩达 LLM 课程 · 大语言模型与语义搜索 · 第五章、重排

### 第五章、重排

 - [一、配置环境](#一、配置环境)
 - [二、稠密检索](#二、稠密检索)
     - [2.1 稠密检索的不足](#2.1-稠密检索的不足)
     - [2.2 重排模型的训练方式](#2.2-重排模型的训练方式)
 - [三、使用重排改进关键词检索](#三、使用重排改进关键词检索)
 - [四、使用重排改进稠密检索](#四、使用重排改进稠密检索)
     - [4.1 进一步理解重排](#4.1-进一步理解重排)
     - [4.2 搜索系统的评估](#4.2-搜索系统的评估)

关键词检索和稠密检索的主要任务是寻找相关的结果，它们返回的分数只是根据某种度量找到的相关结果，并不能完全反映结果和查询之间的真实相关性。

重排（Rerank）是一种优化关键词检索和稠密检索结果的方法。它是语义检索中除了稠密检索外的重要组成部分。Rerank 让大型语言模型按照与查询相关性对搜索结果从高到低排序。这种方法可以利用语义信息来更准确地评估文档和查询之间的相关性，从而提高搜索结果的质量。

#### 一、配置环境

让我们先准备好需要用到的一些 Python 库和 API：

```python
!pip install cohere 
!pip install weaviate-client
```

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地 .env 文件
```

```python
import cohere
co = cohere.Client(os.environ['COHERE_API_KEY'])
```

创建连接存储所有维基百科条目数据库的客户端。

```python
import weaviate

# 连接到包含 10M 维基百科的用于网络演示的向量数据库
# 使用一个公共的拥有只读权限的API键
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY']) # "76320a90-53d8-42bc-b41d-678647c6672e"
```

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],
    }
)
```

#### 二、稠密检索

##### 2.1 稠密检索的不足

首先我们调用上节课的 `dense_retrieval` 函数，查看稠密检索的结果

```python
from utils import dense_retrieval
```

```python
from utils import print_result
```

```python
query_1 = "What is the capital of Canada?"
```

```python
dense_retrieval_results = dense_retrieval(query_1, client)
```

```python
print_result(dense_retrieval_results)
```

注：经过测试，发现当前数据库中文预料可能较少，对中文检索比较简单，所以对查询（query）进行了简化。(例如只保留关键词，类似主语)

```python
query_1 = "加拿大首都"
```

```python
dense_retrieval_results = dense_retrieval(query_1, client, 'zh')
```

```python
print_result(dense_retrieval_results)
```

让我们查看检索结果：

结果中第二个是正确的，是渥太华。有一些不再是正确答案的结果。多伦多不是加拿大的首都。然后，我们还有魁北克市，这是错误的答案。为什么会发生这种情况呢？

通过一个小例子来帮助理解这个概念。虽然和当前的搜索结果有点不同，但有助于我们理解这个情况。

假设查询的问题是“加拿大的首都是什么？”，可能的回答有以下五个：

- 加拿大的首都是渥太华：这是正确的。

- 多伦多位于加拿大：这也是正确的，但与问题无关。

- 法国的首都是巴黎：这也是正确的，但不是问题的答案。

- 加拿大的首都是悉尼：这是不正确的。

- 安大略的省会是多伦多：这是正确的，但同样未能回答问题。

![Dense Retrieval is also not perfect](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/5-1.png)

进行稠密检索时会发生什么呢？

我们假设五个句子在 embedding 空间的分布如图所示。稠密检索的原理是将查询 生成 embedding，然后返回与之最接近的内容，即“安大略的首都是多伦多”。稠密检索看重**语义相似性**，因此它返回与问题最相似的内容。但这可能不是正确的答案，甚至可能不是真实的陈述，它只是一个在语义上与问题接近的句子。因此，稠密检索有可能返回的并非答案。我们如何修复这个问题呢？这就是重排起作用的地方。

![rerank](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/5-2.png)

假设查询是“加拿大的首都是什么”，此时有10个可能的答案，其中一些与问题相关，而另一些则不相关。因此，当我们使用稠密检索时，它会给我们与查询最相似的五个答案，也就是与查询最相似的五个内容。假设返回内容就是绿色的这些句子。现在我们有五个与查询非常接近的句子，但我们不知道哪一个才是正确答案。这就是 Rerank 发挥作用的地方。

重排模型为每个查询结果对打一个相关得分，告诉您答案相对于查询的相关程度。这 5 个句子最高相关性为 0.9，对应于“加拿大的首都是渥太华”，这就是正确的答案。这就是重排的作用。

##### 2.2 重排模型的训练方式

![rerank_training](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/5-3.png)

重排模型的训练需要大量的高质量样本，这些样本包括与查询高度相关的响应或文档。训练的目标是使模型能够给出高相关性的得分。同时，我们也需要提供一些错误的查询响应作为样本，这些响应可能与查询不完全匹配，可能是接近但不符合的情况，或者是一个可能与查询不匹配的文档。通过训练模型对优质的查询响应给出高分，对不理想的查询响应给出低分，以此获得一个能够分配相关性的重排模型。当查询和响应高度相关时，该模型将给出高得分。

#### 三、使用重排改进关键词检索

我们将导入之前在第一课中使用的关键词检索函数。再次问它，“加拿大的首都是什么”

```python
from utils import keyword_search
```

```python
query_1 = "What is the capital of Canada?"
results = keyword_search(query_1,
                         client,
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=3
                        )

for i, result in enumerate(results):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
```

```python
query_2_zh = "加拿大 首都"
results_zh = keyword_search(query_2_zh,
                         client,
                         results_lang='zh',
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=3
                        )

for i, result in enumerate(results_zh):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
```

- 英文答案输出的前三个答案并不理想。它们涉及加拿大的君主制、早期现代时期和加拿大国旗。
- 中文答案输出的前三个答案相关性更差。它们只考虑了首都，没有关于加拿大的信息。

为什么它们会这样呢？因为关键词检索仅仅是在查找与查询有许多共同单词的文档，但无法真正判断出是否这些文档确实在回答问题。所有这些文章都包含与查询有很多共同单词，但它们并非答案。

让我们扩大下检索规模，要求它返回 500 个结果。为了便于观测，这里不打印文本，只打印标题。

```python
query_1 = "What is the capital of Canada?"
results = keyword_search(query_1,
                         client,
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=500
                        )

for i, result in enumerate(results[:10]): # 您可以自行调整输出的标题数量
    print(f"i:{i}")
    print(result.get('title'))
    #print(result.get('text'))
```

```python
query_1_zh = "加拿大 首都"
results_zh = keyword_search(query_1_zh,
                         client,
                         results_lang='zh',
                         properties=["text", "title", "url", "views", "lang", "_additional {distance}"],
                         num_results=500
                        )

for i, result in enumerate(results_zh[:10]): # 您可以自行调整输出的标题数量
    print(f"i:{i}")
    print(result.get('title'))
    #print(result.get('text'))
```

这里有打分最高的前 500个结果。我们如何才能确定这些结果中是否包含答案呢？这就是重排的作用所在。下面这个函数对响应进行重排，并输出打分最高的 10 个。

```python
import cohere
def rerank_responses(query, responses, num_responses=10, results_lang='en'):
    """
    根据给定的查询，使用指定的模型对响应列表进行重排序。

    Args:
        query (str): 查询。
        responses (list): 响应的列表。
        num_responses (int, optional): 返回的响应数量，默认为10。
        results_lang (str, optional): 指定的语言模型版本，默认为英文（官方只提供英文和多语言两个版本）。

    Returns:
        list: 重排序后的响应列表。
    """
    
    model_name = 'rerank-english-v2.0' if results_lang=='en' else 'rerank-multilingual-v2.0'
    
    reranked_responses = co.rerank(
        model=model_name,
        query=query,
        documents=responses,
        top_n=num_responses,
    )
    return reranked_responses
```

现在，让我们将答案的文本上进行重排。

```python
texts = [result.get('text') for result in results] # 只提取结果中的文本
reranked_text = rerank_responses(query_1, texts)
```

```python
for i, rerank_result in enumerate(reranked_text):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

```python
texts_zh = [result.get('text') for result in results_zh]
reranked_text_zh = rerank_responses_zh(query_1_zh, texts_zh)
```

```python
for i, rerank_result in enumerate(reranked_text_zh):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

在输入查询和结果之后，让我们打印出重排的前 10 个结果。

请注意，其中获得了正确答案。它确定渥太华作为加拿大的首都，并且相关分数非常高，接近 1，达到 0.98。值得注意的是，排名第二的文章也相当不错，它涉及加拿大历史上不同的首都，其相关分数为 0.97。第三个也很出色。重排从关键词检索出的 10 个答案中挑选出相关性最高的 10。

#### 四、使用重排改进稠密检索

##### 4.1 进一步理解重排

我将再次使用稠密检索函数，尝试解决一个稍微困难的问题。我们询问："谁是历史上最高的人？" 对于关键词检索来说，这将是一个有挑战性的问题，因为它更关注包含“历史”或“人物”的文章，并不能捕捉到问题的真实意义。我们希望稠密检索可以做得更好。因此，我们将调用稠密检索函数来获取更准确的结果。

```python
from utils import dense_retrieval
```

```python
query_2 = "Who is the tallest person in history?"
```

```python
results = dense_retrieval(query_2, client)
```

```python
for i, result in enumerate(results):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
    print()
```

```python
query_2_zh = "历史上最高的人?"
```

```python
for i, result in enumerate(results_zh):
    print(f"i:{i}")
    print(result.get('title'))
    print(result.get('text'))
    print()
```

我们发现这里已经获到了正确的答案：历史上最高的人是罗伯特·沃德洛。而且还查询到了其他文件。

不过，我们仍然可以使用重排来帮助我们。

当我们对这些结果应用重排时会发生什么呢？让我们再次调用重新排名函数，它将会给出查询文本的相关性并对结果进行重新排序。

```python
texts = [result.get('text') for result in results]
reranked_text = rerank_responses(query_2, texts)
```

```python
for i, rerank_result in enumerate(reranked_text):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

```python
results_zh = dense_retrieval(query_2_zh, client, results_lang="zh")
```

```python
texts_zh = [result.get('text') for result in results_zh]
reranked_text_zh = rerank_responses_zh(query_2_zh, texts_zh)
```

```python
for i, rerank_result in enumerate(reranked_text_zh):
    print(f"i:{i}")
    print(f"{rerank_result}")
    print()
```

我们发现重排得到的结果中确实是与罗伯特·沃德洛是相关性最高的那个，为 0.97。对于其他文章，它给出的相关性并不高。
- PS: 中文支持确实不太行

重新排名帮助我们确定在稠密检索出现的答案中哪一个才是正确的答案。现在，我们鼓励您在这里暂停，尝试自己的例子。用自己的查询，找到搜索结果，然后使用重排找到正确的答案。

##### 4.2 搜索系统的评估

![](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/5-4.png)

既然我们有了所有这些搜索系统，您可能想知道如何评估它们。有多种[评估方法](https://zhuanlan.zhihu.com/p/351986117)，如:

- 平均精度（MAP）
- 平均倒数排名（MRR）
- 归一化折减累积增益（NDCG）
    
那么，如何创建一个测试集来评估这些模型呢？一个优质的测试集应该包含查询和正确的响应。然后，您可以将这些正确的响应与模型给出的响应进行比较，就像评估分类模型的准确性、精确度或召回率一样。如果您想了解更多关于评估搜索系统的信息，我们将会在资源中提供一些文章链接供您参考。

现在，您已经学会使用搜索和重排来检索包含特定问题答案的文档。在下一课中，您将学习一些更有趣的内容。您将学习如何结合搜索系统和生成模型，以便以人类的方式输出查询的答案。

<!-- course-full-migration:llm-cookbook:选修-Advanced Retrieval-5 -->
## 吴恩达 LLM 课程 · 基于 Chroma 的高级检索 · 第五章 交叉编码器重排序

### 第五章 交叉编码器重排序

本节课，将使用交叉编码器重排序的技术，对检索到的结果进行相关性分析。重排序是一种根据结果与特定查询的相关性来排序和评分的方法。

<div class="toc">
    <ul class="toc-item">
        <li><span><a href="#一底层原理" data-toc-modified-id="一、底层原理">一、底层原理</a></span></li>
        <ul class="toc-item">
            <li><span><a href="#11-重排序" data-toc-modified-id="1.1 重排序">1.1 重排序</a></span></li>
            <li><span><a href="#12-交叉编码器" data-toc-modified-id="1.2 交叉编码器">1.2 交叉编码器</a></span></li>
        </ul>
        </li>
        <li><span><a href="#二实现过程" data-toc-modified-id="二、实现过程">二、实现过程</a></span></li>
        <ul class="toc-item">
            <li><span><a href="#21-导入辅助函数" data-toc-modified-id="2.1 导入辅助函数">2.1 导入辅助函数</a></span></li>
            <li><span><a href="#22-长尾部分的重排序" data-toc-modified-id="2.2 长尾部分的重排序">2.2 长尾部分的重排序</a></span></li>
            <li><span><a href="#23-结合查询扩展的重排序" data-toc-modified-id="2.3 结合查询扩展的重排序">2.3 结合查询扩展的重排序</a></span></li>
        </ul>
        </li>
    </ul>
</div>

#### 一、底层原理

##### 1.1 重排序

在得到特定查询的检索结果后，需要将该结果同查询一起输入到一个重排序模型中，使得最相关的结果具有最高的排名。
也就是说，重排序模型会根据查询来为每个结果打分，排名最高的结果就是与该查询最相关的结果。

![a4e6ab4f945e166e344eb6f026d1976.png](/img/llm-cookbook/att/023.png)

##### 1.2 交叉编码器

BERT交叉编码器是句子转换器的一种模型，可以同时获取查询和文档，通过一个分类器对传入查询和每个检索到的文档打分，最后输出分数。

![88aacf73702f305803f13d199a5bf58.png](/img/llm-cookbook/att/024.png)

#### 二、实现过程

##### 2.1 导入辅助函数

```python
from helper_utils import load_chroma, word_wrap, project_embeddings
import chromadb.utils.embedding_functions as embedding_functions
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
import numpy as np
```

```python
# 使用代理可能出现网络问题，将以下端口号1080全部替换成自己的vpn的端口号
import os
os.environ['HTTPS_PROXY']='http://127.0.0.1:1080'
os.environ["HTTP_PROXY"]='http://127.0.0.1:1080'

# 读取OpenAI的api key
# 在当前目录下创建.env文件（注意该文件没有后缀名）
# 文件内容为 OPENAI_API_KEY="sk-"（引号部分是自己的openai_api_key,通过登录openai官网，找到API keys就可以查询)
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型(推荐)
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

chroma_collection = load_chroma(filename='./data/北京2024年政府工作报告.pdf', collection_name='beijing_annual_report_2024', embedding_function=embedding_function,langcode='zh')
chroma_collection.count()
```

##### 2.2 长尾部分的重排序

```python
# 之前一般设定返回5个结果，现在要求返回10个结果，加入了部分可能有用的的长尾结果
query = "地区生产总值是多少？"
results = chroma_collection.query(query_texts=query, n_results=10, include=['documents', 'embeddings'])

retrieved_documents = results['documents'][0]

for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

```python
# BERT交叉编码器同时渠道查询和文档，通过一个分类器传递，获得一个得分
# 利用该得分作为检索结果的相关性或排名的得分
from sentence_transformers import CrossEncoder
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
```

```python
pairs = [[query, doc] for doc in retrieved_documents]
scores = cross_encoder.predict(pairs)

print("分数和相应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("分数和相应的文本:")
sorted_indices = np.argsort(scores)[::-1]

for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

##### 2.3 结合查询扩展的重排序

```python
# 接下来把之前获得的结果排序前5名传递给LLM
original_query = "推动北京财政收入增长因素是什么"
generated_queries = [
    "什么推动了北京市的财政收入增长？",
    "什么对北京市的财政收入增长作出贡献？",
    "北京市财政收入增长依赖于什么？",
    "什么有助于北京市的财政收入增长？",
    "北京市财政收入增长受到哪些方面的影响？",
]
```

```python
queries = [original_query] + generated_queries

results = chroma_collection.query(query_texts=queries, n_results=10, include=['documents', 'embeddings'])
retrieved_documents = results['documents']
```

```python
# 删除检索文档中的重复数据
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

unique_documents = list(unique_documents)
```

```python
# 再次创建pairs,可以增强查询的检索记过与原始查询的相关性
# 从中选择最佳的5个结果传递给LLM
pairs = []
for doc in unique_documents:
    pairs.append([original_query, doc])
```

```python
scores = cross_encoder.predict(pairs)
```

```python
print("分数和对应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
# 打印新排名和对应的结果
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("\n")
sorted_indices = np.argsort(scores)[::-1]
for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

## 中文备选模型
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

chroma_collection = load_chroma(filename='./data/北京2024年政府工作报告.pdf', collection_name='beijing_annual_report_2024', embedding_function=embedding_function,langcode='zh')
chroma_collection.count()
```

##### 2.2 长尾部分的重排序

```python
# 之前一般设定返回5个结果，现在要求返回10个结果，加入了部分可能有用的的长尾结果
query = "地区生产总值是多少？"
results = chroma_collection.query(query_texts=query, n_results=10, include=['documents', 'embeddings'])

retrieved_documents = results['documents'][0]

for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

```python
# BERT交叉编码器同时渠道查询和文档，通过一个分类器传递，获得一个得分
# 利用该得分作为检索结果的相关性或排名的得分
from sentence_transformers import CrossEncoder
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
```

```python
pairs = [[query, doc] for doc in retrieved_documents]
scores = cross_encoder.predict(pairs)

print("分数和相应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("分数和相应的文本:")
sorted_indices = np.argsort(scores)[::-1]

for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

##### 2.3 结合查询扩展的重排序

```python
# 接下来把之前获得的结果排序前5名传递给LLM
original_query = "推动北京财政收入增长因素是什么"
generated_queries = [
    "什么推动了北京市的财政收入增长？",
    "什么对北京市的财政收入增长作出贡献？",
    "北京市财政收入增长依赖于什么？",
    "什么有助于北京市的财政收入增长？",
    "北京市财政收入增长受到哪些方面的影响？",
]
```

```python
queries = [original_query] + generated_queries

results = chroma_collection.query(query_texts=queries, n_results=10, include=['documents', 'embeddings'])
retrieved_documents = results['documents']
```

```python
# 删除检索文档中的重复数据
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

unique_documents = list(unique_documents)
```

```python
# 再次创建pairs,可以增强查询的检索记过与原始查询的相关性
# 从中选择最佳的5个结果传递给LLM
pairs = []
for doc in unique_documents:
    pairs.append([original_query, doc])
```

```python
scores = cross_encoder.predict(pairs)
```

```python
print("分数和对应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
# 打印新排名和对应的结果
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("\n")
sorted_indices = np.argsort(scores)[::-1]
for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

## 中文备选模型
# jinaai/jina-embeddings-v2-base-zh
# GanymedeNil/text2vec-large-chinese
# BAAI/bge-large-zh-v1.5
# BAAI/bge-small-zh-v1.5

chroma_collection = load_chroma(filename='./data/北京2024年政府工作报告.pdf', collection_name='beijing_annual_report_2024', embedding_function=embedding_function,langcode='zh')
chroma_collection.count()
```

##### 2.2 长尾部分的重排序

```python
# 之前一般设定返回5个结果，现在要求返回10个结果，加入了部分可能有用的的长尾结果
query = "地区生产总值是多少？"
results = chroma_collection.query(query_texts=query, n_results=10, include=['documents', 'embeddings'])

retrieved_documents = results['documents'][0]

for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

```python
# BERT交叉编码器同时渠道查询和文档，通过一个分类器传递，获得一个得分
# 利用该得分作为检索结果的相关性或排名的得分
from sentence_transformers import CrossEncoder
cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
```

```python
pairs = [[query, doc] for doc in retrieved_documents]
scores = cross_encoder.predict(pairs)

print("分数和相应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("分数和相应的文本:")
sorted_indices = np.argsort(scores)[::-1]

for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

##### 2.3 结合查询扩展的重排序

```python
# 接下来把之前获得的结果排序前5名传递给LLM
original_query = "推动北京财政收入增长因素是什么"
generated_queries = [
    "什么推动了北京市的财政收入增长？",
    "什么对北京市的财政收入增长作出贡献？",
    "北京市财政收入增长依赖于什么？",
    "什么有助于北京市的财政收入增长？",
    "北京市财政收入增长受到哪些方面的影响？",
]
```

```python
queries = [original_query] + generated_queries

results = chroma_collection.query(query_texts=queries, n_results=10, include=['documents', 'embeddings'])
retrieved_documents = results['documents']
```

```python
# 删除检索文档中的重复数据
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

unique_documents = list(unique_documents)
```

```python
# 再次创建pairs,可以增强查询的检索记过与原始查询的相关性
# 从中选择最佳的5个结果传递给LLM
pairs = []
for doc in unique_documents:
    pairs.append([original_query, doc])
```

```python
scores = cross_encoder.predict(pairs)
```

```python
print("分数和对应的文本:")

# 打印每个文档的分数和内容
for score, (query, document) in zip(scores, pairs):
    print(f"分数: {score}")
    print("文本:")
    print(word_wrap(document))
    print('')  # 在文档间添加空行以便区分
```

```python
# 打印新排名和对应的结果
print("新排名:")
for o in np.argsort(scores)[::-1]:
    print(o+1)
print("\n")
sorted_indices = np.argsort(scores)[::-1]
for rank, index in enumerate(sorted_indices, start=1):
    # 打印排名和对应的分数
    print(f"排名 {rank}, 分数: {scores[index]}")
    # 打印对应的文档内容，这里假设 pairs[index][1] 是文档内容
    print("文本:")
    print(pairs[index][1])
    print('')  # 在文档之间添加空行以便区分
```

## 推荐学习资源

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)
- [ColBERT: Efficient and Effective Passage Search via Contextualized Late Interaction (arXiv:2004.12832)](https://arxiv.org/abs/2004.12832)
- [Sentence Transformers Cross-Encoder 文档](https://www.sbert.net/docs/cross_encoder/usage/usage.html)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)

## 关联技能点

→ `embedding`、`algo-search`、`llm-system`、`deep-research`、`data-pipeline`、`llm-eval`

