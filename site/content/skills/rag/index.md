+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "RAG"
skill_id = "rag"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 03:15"
version = 29
description = "检索增强生成：让大模型在回答前先从外部知识库检索证据，用证据约束生成，缓解幻觉、时效与私域数据问题。含完整链路、分块/检索/重排优化与评测。"
math = true
+++

# RAG 检索增强生成

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`rag`

## 技能概述

检索增强生成（Retrieval-Augmented Generation，RAG）在模型生成回答之前，先从外部知识库中检索与问题相关的证据，再把证据拼进上下文交给大模型生成。它把「知识」从模型参数里解耦出来，放进可随时更新的外部索引，因此能以低成本解决三类顽疾：**幻觉**（生成无依据的内容）、**时效性**（训练数据有截止日期）、**私域数据**（企业内部文档无法进入通用模型）。

一句话记住 RAG：**先查资料，再写答案**——像开卷考试，而不是闭卷背诵。

## 什么时候用 RAG，什么时候用微调

这是最常被问到的取舍。两者并非对立，解决的是不同问题：

| 维度 | RAG | 监督微调 SFT |
| --- | --- | --- |
| 解决什么 | 缺**知识**：事实、时效、私域文档 | 缺**行为**：风格、格式、固定任务范式 |
| 知识更新 | 改索引即可，秒级生效 | 需重新训练，周期长 |
| 可溯源 | 能给出引用来源，可核验 | 知识固化在参数里，难追溯 |
| 成本 | 索引 + 检索，相对低 | 标注 + 训练算力，相对高 |
| 典型场景 | 企业文档问答、客服知识库 | 固定输出格式、领域语气迁移 |

经验法则：**先试 RAG，除非要改变模型的"说话方式"才上微调**；实践中常两者结合——用微调对齐行为，用 RAG 注入知识。

## 完整工作流程

RAG 分为**索引（离线）**和**查询（在线）**两条链路。理解这两条链是掌握一切优化策略的基础。

```mermaid
flowchart TB
  subgraph 离线索引["① 离线索引链路"]
    A[原始文档<br/>PDF/Word/网页] --> B[文档解析<br/>版面/表格/图片]
    B --> C[分块 Chunking<br/>按语义/固定长度切分]
    C --> D[嵌入 Embedding<br/>文本 → 向量]
    D --> E[(向量数据库<br/>Milvus/FAISS/Chroma)]
  end

  subgraph 在线查询["② 在线查询链路"]
    Q[用户问题] --> R[查询改写/重写<br/>HyDE/多查询]
    R --> S[嵌入为向量]
    S --> T[相似度检索 Top-K]
    T --> U[重排 Rerank<br/>Cross-Encoder]
    U --> V[上下文组装<br/>压缩+去冗余]
    E -.检索.-> T
    V --> G[大模型生成<br/>带引用回答]
  end
```

**离线链路**把文档变成可检索的向量；**在线链路**把问题也变成向量，找出最相似的若干块，重排筛选后拼进提示词，让模型基于证据作答。任何一环掉链子，最终效果都会打折——这也是"RAG 优化"要分模块进行的原因。

## 核心数学：相似度检索

检索的本质是在向量空间里找与查询最相近的文档块。最常用的是**余弦相似度**：

$$
\mathrm{sim}(q, d) = \cos(\theta) = \frac{q \cdot d}{\|q\|\,\|d\|} = \frac{\sum_{i=1}^{n} q_i d_i}{\sqrt{\sum_{i=1}^{n} q_i^2}\,\sqrt{\sum_{i=1}^{n} d_i^2}}
$$

其中 $q$ 是查询向量、$d$ 是文档块向量。值越接近 1 表示越相似。工程上大规模检索常用**内积**（向量归一化后与余弦等价）以加速，在近似最近邻（ANN）索引（如 HNSW）中完成。

检索目标是返回 Top-K 个最相关的块：

$$
D^{*} = \underset{d \in \mathcal{D}}{\operatorname{arg\,top\text{-}K}}\ \mathrm{sim}(q, d)
$$

## 检索器（R）的三层优化

高质量检索要回答三个关键问题，对应三类优化：

### 1. 如何获得准确的语义表示

- **分块策略**：没有万能的最佳块大小，只有最适合的策略。要综合考虑文档特点、嵌入模型的最佳输入长度、查询的预期长度与复杂度。常见做法有固定长度切分、按语义/段落切分、句子滑窗、自动合并检索（Auto-merging）。
- **嵌入模型**：选在大规模语料上预训练过的模型，中文场景常用 BGE、M3E 等，英文常用 OpenAI text-embedding、Voyage 等。

### 2. 如何协调查询与文档的语义空间

用户原始查询往往表达不清或缺少关键信息，需要"对齐"：

- **查询重写**：用大模型把原始问题改写成更清晰的检索式。
- **HyDE（Hypothetical Document Embedding）**：让模型先生成一个"假想答案文档"，再把这个假想文档嵌入去检索——因为"答案与答案"比"问题与答案"在语义空间里更接近。
- **多查询检索（Multi-Query）**：让模型从多个角度生成若干个子查询，并行检索后合并结果，特别适合需要多个小问题共同解决的复杂问题。
- **嵌入变换**：在查询编码器后加一个可微调的适配器，让查询向量更贴合特定任务（如 LlamaIndex、SANTA 的做法）。

### 3. 如何对齐检索结果与大模型偏好

检索命中率高，不代表模型用得好——检索到的文档可能并不是模型需要的。解决思路：

- **监督训练**：如 REPLUG 用检索模型与大模型计算检索文档的概率分布，通过 KL 散度监督检索器，把大模型当作监督信号。
- **外部适配器**：当嵌入模型走 API、算力不足时，在检索模型外部挂一个轻量适配器实现对齐。
- **知识注入**：如 PKG 通过指令微调把知识直接注入白盒模型，甚至替换检索模块。

## 生成器（G）与后检索处理

检索到候选块后，不要直接一股脑塞给模型，先做**后检索处理**：

- **重排（Rerank）**：用 Cross-Encoder 对「查询-文档」对精排，取 Top-N。相比向量检索的"双塔"粗排，Cross-Encoder 交互更充分、精度更高，是性价比极高的提升手段。
- **信息压缩**：去掉冗余、抽取关键句，避免长上下文稀释注意力、推高成本。
- **上下文组装**：按相关度排序、加入来源编号，方便模型输出可核验的引用。

生成器负责把检索信息转化为流畅文本，关键是**忠于证据**：答案中的事实应能回溯到检索块，避免"检索对了但生成时自由发挥"。

## 从零搭一个最小 RAG（代码示例）

下面用 LlamaIndex 展示最小可用链路：加载文档 → 建索引 → 查询。这段代码对应上面流程图的骨架：

```python
from llama_index.core import (
    SimpleDirectoryReader, VectorStoreIndex, ServiceContext
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 1) 加载文档：从目录读入 PDF/Word/Markdown
documents = SimpleDirectoryReader("./data").load_data()

# 2) 配置模型：LLM 用 GPT，嵌入用本地 BGE（中文友好）
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-zh-v1.5")
service_context = ServiceContext.from_defaults(
    llm=llm, embed_model=embed_model, chunk_size=512
)

# 3) 建索引：切块 → 嵌入 → 存入向量库（默认内存 FAISS）
index = VectorStoreIndex.from_documents(
    documents, service_context=service_context
)

# 4) 查询：内部完成 嵌入→检索→组装→生成
query_engine = index.as_query_engine(similarity_top_k=5)
response = query_engine.query("如何开始一个人工智能个人项目？")
print(response)
```

把 `as_query_engine` 换成带 `Reranker` 的检索器，或在 `ServiceContext` 里挂载 `SentenceWindowNodeParser`，就能升级成"高级 RAG 管道"——底层原理与上面一致。

## 如何评测 RAG

RAG 评测要分开看**检索**和**生成**两段，否则出了问题无法定位：

- **检索质量**：召回率（Recall@K）、MRR、NDCG——衡量"该找的块找没找到"。
- **生成质量**：忠实度（Faithfulness，答案是否忠于证据）、答案相关性（Answer Relevancy）——衡量"用证据用得好不好"。
- **框架**：RAGAS、TruLens 提供上述指标的开箱即用实现；RAG 三元组（上下文相关性、忠实度、答案相关性）是常用的评测起点。

务必先测检索再测生成：如果 Recall 本身就低，优化提示词是徒劳的，应该回头改分块或检索策略。

## 常见陷阱

- **块太大或太小**：太大引入噪声并撑爆上下文，太小丢失上下文语义——用评测集校准，而非拍脑袋。
- **中文标点未归一化**：中英文标点混用会导致句子切分错误，进而让滑窗长度失控、超出模型上限。
- **只调生成不调检索**：生成提示词再花哨，也救不回没检索到正确证据的结果。
- **忽略重排**：双塔粗排的精度天花板明显，加一层 Cross-Encoder 重排往往是最划算的优化。

<!-- course-full-migration:llm-cookbook:必修三-5 -->
## 吴恩达 LLM 课程 · 使用 LangChain 开发 LLM 应用 · 第五章 基于文档的问答

### 第五章 基于文档的问答

 - [一、设置OpenAI API Key](#一、设置OpenAI-API-Key)
 - [一、导入embedding模型和向量存储组件](#一、导入embedding模型和向量存储组件)
     - [1.1 创建向量存储](#1.1-创建向量存储)
     - [1.2 使用语言模型与文档结合使用](#1.2-使用语言模型与文档结合使用)
 - [二、 如何回答我们文档的相关问题](#二、-如何回答我们文档的相关问题)

常见的应用场景是使用大语言模型来构建一个能够回答关于给定文档和文档集合的问答系统。对于给定的文档, 比如从PDF、网页、公司主页中提取构建的内部文档集合，我们可以使用大语言模型来回答关于这些文档内容的问题，以帮助用户更有效地获取和使用他们所需要的信息。这种方式非常有效且灵活地适用于实际应用场景，因为它不仅仅利用大语言模型已有的训练集数据信息，它还能使用外部信息。

这个过程，我们会涉及LongChain中的其他组件，比如：表征模型（Embedding Models)和向量储存(Vector Stores)

#### 一、设置OpenAI API Key

登陆 [OpenAI 账户](https://platform.openai.com/account/api-keys) 获取API Key，然后将其设置为环境变量。

- 如果你想要设置为全局环境变量，可以参考[知乎文章](https://zhuanlan.zhihu.com/p/627665725)。
- 如果你想要设置为本地/项目环境变量，在本文件目录下创建`.env`文件, 打开文件输入以下内容。

    <p style="font-family:verdana; font-size:12px;color:green">
    OPENAI_API_KEY="your_api_key" 
    </p>
  
  替换"your_api_key"为你自己的 API Key

```python
import os
import openai
from dotenv import load_dotenv, find_dotenv

# 读取本地/项目的环境变量。

# find_dotenv()寻找并定位.env文件的路径
# load_dotenv()读取该.env文件，并将其中的环境变量加载到当前的运行环境中  
# 如果你设置的是全局的环境变量，这行代码则没有任何作用。
_ = load_dotenv(find_dotenv())

# 获取环境变量 OPENAI_API_KEY
openai.api_key = os.environ['OPENAI_API_KEY']  
```

#### 二、 结合表征模型和向量存储

使用语言模型与文档结合使用时，语言模型一次只能使用几千个单词的信息。如果我们文档比较长，如何让语言模型回答关于其中所有内容的问题呢？我们通过几个通过向量表征（Embeddings）和向量存储(Vector Store)实现

文本表征（Embeddings)是对文本语义的向量表征，相似内容的文本具有相似的表征向量。这使我们可以在向量空间中比较文本的相似性。

向量数据库(Vector Database)用来存储文档的文本块。对于给定的文档，我们首先将其分成较小的文本块（chunks），然后获取每个小文本块的文本表征，并将这些表征储存在向量数据库中。这个流程正是创建索引(index)的过程。将文档分成小文本块的原因在于我们可能无法将整个文档传入语言模型进行处理。

索引创建完成后，我们可以使用索引来查找与传入的查询(Query)最相关的文本片段 - 首先我们为查询获取向量表征，然后我们将其与向量数据库中的所有向量进行比较并选择最相似的n个文本块，最后我们将这些相似的文本块构建提示，并输入到语言模型，从而得到最终答案。

##### 2.1 导入数据

```python
from langchain.chains.retrieval_qa.base import RetrievalQA #检索QA链，在文档上进行检索
from langchain_community.chat_models import ChatOpenAI #openai模型
from langchain.document_loaders import CSVLoader #文档加载器，采用csv格式存储
from langchain.vectorstores import DocArrayInMemorySearch #向量存储
from IPython.display import display, Markdown #在jupyter显示信息的工具
```

```python
#创建一个文档加载器，通过csv格式加载
file = 'data/OutdoorClothingCatalog_1000.csv'
loader = CSVLoader(file_path=file)
docs = loader.load()
```

```python
#查看单个文档，每个文档对应于CSV中的一行数据
docs[0]
```

##### 2.2 文本向量表征模型

```python
#使用OpenAIEmbedding类
from langchain_community.embeddings.openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(model='text-embedding-3-small') #初始化
```

```python
#因为文档比较短了，所以这里不需要进行任何分块,可以直接进行向量表征
#使用初始化OpenAIEmbedding实例上的查询方法embed_query为文本创建向量表征
embed = embeddings.embed_query("Hi my name is Harrison")

#查看得到向量表征的长度
print(len(embed))
```

```python
#每个元素都是不同的数字值，组合起来就是文本的向量表征
print(embed[:5])
```

##### 2.3 基于向量表征创建向量存储

```python
# 将刚才创建文本向量表征(embeddings)存储在向量存储(vector store)中
# 使用DocArrayInMemorySearch类的from_documents方法来实现
# 该方法接受文档列表以及向量表征模型作为输入
db = DocArrayInMemorySearch.from_documents(docs, embeddings)
```

```python
import langchain
langchain.__version__
```

##### 2.4 查询创建的向量存储

```python
query = "Please suggest a shirt with sunblocking"

#使用上面的向量存储来查找与传入查询类似的文本，得到一个相似文档列表
docs = db.similarity_search(query)
```

```python
#打印返回文档的个数
len(docs)
```

```python
#打印返回的第一个文档
docs[0] 
```

我们可以看到一个返回了四个结果。输出的第一结果是一件关于防晒的衬衫，满足我们查询的要求：`请推荐一件防晒功能的衬衫（Please suggest a shirt with sunblocking）`

##### 2.5 使用向量储存回答文档的相关问题

```python
#基于向量储存，创建检索器
retriever = db.as_retriever()
```

```python
#导入大语言模型, 这里使用默认模型gpt-3.5-turbo会出现504服务器超时，因此使用gpt-3.5-turbo-0301
llm = ChatOpenAI(model_name="gpt-3.5-turbo-0301",temperature = 0.0) 
```

```python
#合并获得的相似文档内容
qdocs = "".join([docs[i].page_content for i in range(len(docs))])
```

```python
#将合并的相似文档内容后加上问题（question）输入到 `llm.call_as_llm`中
#这里问题是：以Markdown表格的方式列出所有具有防晒功能的衬衫并总结
response = llm.call_as_llm(f"{qdocs} Question: Please list all your \
shirts with sun protection in a table in markdown and summarize each one.") 
```

```python
display(Markdown(response))
```

在此处打印响应，我们可以看到我们得到了一个表格，正如我们所要求的那样

```python
''' 
通过LangChain链封装起来
创建一个检索QA链，对检索到的文档进行问题回答，要创建这样的链，我们将传入几个不同的东西
1、语言模型，在最后进行文本生成
2、传入链类型，这里使用stuff，将所有文档塞入上下文并对语言模型进行一次调用
3、传入一个检索器
'''

qa_stuff = RetrievalQA.from_chain_type(
    llm=llm, 
    chain_type="stuff", 
    retriever=retriever, 
    verbose=True
)
```

```python
query =  "Please list all your shirts with sun protection in a table \
in markdown and summarize each one."#创建一个查询并在此查询上运行链
```

```python
response = qa_stuff.run(query)
```

```python
display(Markdown(response))#使用 display 和 markdown 显示它
```

这两个方式返回相同的结果

想在许多不同类型的块上执行相同类型的问答，该怎么办？之前的实验中只返回了4个文档，如果有多个文档，那么我们可以使用几种不同的方法
* Map Reduce   
将所有块与问题一起传递给语言模型，获取回复，使用另一个语言模型调用将所有单独的回复总结成最终答案，它可以在任意数量的文档上运行。可以并行处理单个问题，同时也需要更多的调用。它将所有文档视为独立的
* Refine    
用于循环许多文档，际上是迭代的，建立在先前文档的答案之上，非常适合前后因果信息并随时间逐步构建答案，依赖于先前调用的结果。它通常需要更长的时间，并且基本上需要与Map Reduce一样多的调用
* Map Re-rank   
对每个文档进行单个语言模型调用，要求它返回一个分数，选择最高分，这依赖于语言模型知道分数应该是什么，需要告诉它，如果它与文档相关，则应该是高分，并在那里精细调整说明，可以批量处理它们相对较快，但是更加昂贵
* Stuff    
将所有内容组合成一个文档

<!-- course-full-migration:llm-cookbook:必修四-2 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第二章 文档加载

### 第二章 文档加载

 - [一、PDF文档](#一、PDF文档)
     - [1.1 安装相关包 ](#1.1-安装相关包-)
     - [1.2 加载PDF文档](#1.2-加载PDF文档)
     - [1.3 探索加载的数据](#1.3-探索加载的数据)
 - [二、网页文档](#二、网页文档)
     - [2.1 加载网页文档](#2.1-加载网页文档)
     - [2.2 探索加载的数据](#2.2-探索加载的数据)
 - [三、Notion文档](#三、Notion文档)
     - [3.1 加载Notion Markdown文档](#3.1-加载Notion-Markdown文档)
     - [3.2 探索加载的数据](#3.2-探索加载的数据)

同前序课程一样，我们同样需要先配置环境以访问 OpenAI 提供的 API，配置方法如下，详细介绍请参见其他课程

```python
import os
import openai

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 

openai.api_key  = os.environ['OPENAI_API_KEY']
openai.base_url = os.environ['OPENAI_API_BASE']
```

#### 一、PDF文档

首先，我们来加载一个[PDF文档](https://see.stanford.edu/materials/aimlcs229/transcripts/MachineLearning-Lecture01.pdf)。该文档为吴恩达教授的2009年机器学习课程的字幕文件。因为这些字幕为自动生成，所以词句直接可能不太连贯和通畅。

##### 1.1 安装相关包 

##### 1.2 加载PDF文档

```python
from langchain_community.document_loaders.pdf import PyPDFLoader

# 创建一个 PyPDFLoader Class 实例，输入为待加载的pdf文档路径
loader = PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf")

# 调用 PyPDFLoader Class 的函数 load对pdf文件进行加载
pages = loader.load()
```

##### 1.3 探索加载的数据

文档加载后储存在`pages`变量中:
- `page`的变量类型为`List`
- 打印 `pages` 的长度可以看到pdf一共包含多少页

```python
print(type(pages))
```

```python
print(len(pages))
```

`page`中的每一元素为一个文档，变量类型为`langchain.schema.Document`, 文档变量类型包含两个属性
- `page_content` 包含该文档的内容。
- `meta_data` 为文档相关的描述性数据。

```python
page = pages[0]
```

```python
print(type(page))
```

```python
print(page.page_content[0:500])
```

```python
print(page.metadata)
```

#### 二、网页文档

本部分，对于给定网页文档链接(URLs)，我们学习如何对其进行加载。这里我们对Github上的网页文档进行加载，该文档格式为markdown。

##### 2.1 加载网页文档

```python
from langchain.document_loaders import WebBaseLoader

# 创建一个 WebBaseLoader Class 实例
url = "https://github.com/datawhalechina/llm-cookbook/blob/main/README.md"
header = {'User-Agent': 'python-requests/2.27.1', 
          'Accept-Encoding': 'gzip, deflate, br', 
          'Accept': '*/*',
          'Connection': 'keep-alive'}
loader = WebBaseLoader(web_path=url,header_template=header)

# 调用 WebBaseLoader Class 的函数 load对文件进行加载
docs = loader.load()
```

##### 2.2 探索加载的数据

文档加载后储存在`docs`变量中:
- `docs`的变量类型为`List`
- 打印 `docs` 的长度可以看到一共包含多少页

```python
print(type(docs))
```

```python
print(len(docs))
```

`docs`中的每一元素为一个文档，变量类型为`langchain.schema.document.Document`, 文档变量类型包含两个属性
- `page_content` 包含该文档的内容。
- `meta_data` 为文档相关的描述性数据。

```python
doc = docs[0]
```

```python
print(type(doc))
```

```python
print(doc.page_content)
```

langchain现在的版本会自动提取网页中的内容，但上面的文档内容仍包含许多冗余的信息。我们需要进行对这种数据进行进一步处理(Post Processing)。

```python
start_index = doc.page_content.find("面向开发者的大模型手册")
end_index = doc.page_content.find("国际许可协议进行许可。")
print(doc.page_content[start_index:end_index])
```

#### 三、Notion文档

- 点击[Notion示例文档](https://yolospace.notion.site/Blendle-s-Employee-Handbook-e31bff7da17346ee99f531087d8b133f)右上方复制按钮(Duplicate)，复制文档到你的Notion空间
- 点击右上方`⋯` 按钮，选择导出为Mardown&CSV。导出的文件将为zip文件夹
- 解压并保存mardown文档到本地路径`docs/Notion_DB/`

##### 3.1 加载Notion Markdown文档

```python
from langchain.document_loaders import NotionDirectoryLoader
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
```

##### 3.2 探索加载的数据

文档加载后储存在`docs`变量中:
- `docs`的变量类型为`List`
- 打印 `docs` 的长度可以看到一共包含多少页

```python
print(type(docs))
```

```python
print(len(docs))
```

`docs`中的每一元素为一个文档，变量类型为`langchain.schema.document.Document`, 文档变量类型包含两个属性
- `page_content` 包含该文档的内容。
- `meta_data` 为文档相关的描述性数据。

```python
doc = docs[0]
```

```python
print(type(doc))
```

```python
print(doc.page_content[0:500])
```

<!-- course-full-migration:llm-cookbook:必修四-5 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第五章 检索(Retrieval)

### 第五章 检索(Retrieval)

 - [一、向量数据库检索](#一、向量数据库检索)
     - [1.1 相似性搜索](#1.1-相似性搜索)
     - [1.2 解决多样性：最大边际相关性(MMR)](#1.2-解决多样性：最大边际相关性(MMR))
     - [1.3 解决特殊性：使用元数据](#1.3-解决特殊性：使用元数据)
     - [1.4 解决特殊性：在元数据中使用自查询检索器](#1.4-解决特殊性：在元数据中使用自查询检索器)
     - [1.5 其他技巧：压缩](#1.5-其他技巧：压缩)
 - [二、结合各种技术](#二、结合各种技术)
 - [三、其他类型的检索](#三、其他类型的检索)

检索是我们的检索增强生成(RAG)流程的核心。

让我们获得前面课程存储的向量数据库(`VectorDB`)。

#### 一、向量数据库检索

在当前文件夹下新建`.env`文件，内容为`OPENAI_API_KEY = "sk-..."`

本章节需要使用`lark`包，运行以下命令安装

```python
import os
import openai
import sys
sys.path.append('../..')

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file

openai.api_key  = os.environ['OPENAI_API_KEY']
```

##### 1.1 相似性搜索

```python
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
persist_directory = 'docs/chroma/cs229_lectures/'
persist_directory_chinese = 'docs/chroma/matplotlib/'
```

将上节课所保存的向量数据库(`VectorDB`)加载进来

```python
embedding = OpenAIEmbeddings(model='text-embedding-3-small')
```

```python
vectordb = Chroma(
    persist_directory=persist_directory,
    embedding_function=embedding
)
```

```python
print(vectordb._collection.count())
```

```python
vectordb_chinese = Chroma(
    persist_directory=persist_directory_chinese,
    embedding_function=embedding
)
```

```python
print(vectordb_chinese._collection.count())
```

让我们现在来看看最大边际相关性的例子。因此，我们将从下面示例中加载有关蘑菇的信息。

让我们现在运行它与MMR。让我们传入k等于2。我们仍然希望返回两个文档，但让我们设置获取k等于3，其中我们最初获取所有三个文档。我们现在可以看到，我们检索的文档中返回了有毒的信息。

```python
texts = [
    """The Amanita phalloides has a large and imposing epigeous (aboveground) fruiting body (basidiocarp).""",
    """A mushroom with a large fruiting body is the Amanita phalloides. Some varieties are all-white.""",
    """A. phalloides, a.k.a Death Cap, is one of the most poisonous of all known mushrooms.""",
]
```

```python
texts_chinese = [
    """毒鹅膏菌（Amanita phalloides）具有大型且引人注目的地上（epigeous）子实体（basidiocarp）""",
    """一种具有大型子实体的蘑菇是毒鹅膏菌（Amanita phalloides）。某些品种全白。""",
    """A. phalloides，又名死亡帽，是已知所有蘑菇中最有毒的一种。""",
]
```

对于这个例子，我们将创建一个小数据库，我们可以作为一个示例来使用。

```python
smalldb = Chroma.from_texts(texts, embedding=embedding)
```

```python
smalldb_chinese = Chroma.from_texts(texts_chinese, embedding=embedding)
```

下面是我们对于这个示例所提出的问题

```python
question = "Tell me about all-white mushrooms with large fruiting bodies"
```

```python
question_chinese = "告诉我关于具有大型子实体的全白色蘑菇的信息"
```

现在，我们可以运行一个相似性搜索，设置k=2，只返回两个最相关的文档。

我们可以看到，没有提到它是有毒的事实。

```python
smalldb.similarity_search(question, k=2)
```

```python
smalldb_chinese.similarity_search(question_chinese, k=2)
```

现在，让我们运行最大边际相关性(MMR)。

设置k=2，因为我们仍然希望返回两个文档。设置fetch_k=3，fetch_k是我们最初获取的所有文档(3个)。

```python
smalldb.max_marginal_relevance_search(question,k=2, fetch_k=3)
```

```python
smalldb_chinese.max_marginal_relevance_search(question,k=2, fetch_k=3)
```

我们现在可以看到，我们检索的文档中返回了有毒的信息。

##### 1.2 解决多样性：最大边际相关性(MMR)

我们刚刚通过一个示例引出了一个问题：如何加强搜索结果的多样性。
 
最大边际相关性(`Maximum marginal relevance`)试图在查询的相关性和结果的多样性之间实现两全其美。

让我们回到上一节课的一个例子，当我们通过问题对向量数据库进行相似性搜索后

我们可以看看前两个文档，只看前几个字符，可以看到它们是相同的。

```python
question = "what did they say about matlab?"
docs_ss = vectordb.similarity_search(question,k=3)
```

```python
docs_ss[0].page_content[:100]
```

```python
docs_ss[1].page_content[:100]
```

```python
question_chinese = "Matplotlib是什么？"
docs_ss_chinese = vectordb_chinese.similarity_search(question_chinese,k=3)
```

```python
docs_ss_chinese[0].page_content[:100]
```

```python
docs_ss_chinese[1].page_content[:100]
```

注意：使用`MMR`所得出结果的差异。

```python
docs_mmr = vectordb.max_marginal_relevance_search(question,k=3)
```

```python
docs_mmr_chinese = vectordb_chinese.max_marginal_relevance_search(question_chinese,k=3)
```

当我们运行MMR后得到结果时，我们可以看到第一个与之前的相同，因为那是最相似的。

```python
docs_mmr[0].page_content[:100]
```

```python
docs_mmr_chinese[0].page_content[:100]
```

但是当我们进行到第二个时，我们可以看到它是不同的。

它在回应中获得了一些多样性。

```python
docs_mmr[1].page_content[:100]
```

```python
docs_mmr_chinese[1].page_content[:100]
```

##### 1.3 解决特殊性：使用元数据

在上一节课中，我们展示了一个问题，是询问了关于文档中某一讲的问题，但得到的结果中也包括了来自其他讲的结果。

为了解决这一问题，很多向量数据库都支持对`metadata`的操作。

`metadata`为每个嵌入的块(embedded chunk)提供上下文。

```python
question = "what did they say about regression in the third lecture?"
```

```python
question_chinese = "他们在第二讲中对Figure说了些什么？"  
```

现在，我们以手动的方式来解决这个问题，我们会指定一个元数据过滤器`filter`

```python
docs = vectordb.similarity_search(
    question,
    k=3,
    filter={"source":"docs/cs229_lectures/MachineLearning-Lecture03.pdf"}
)
```

```python
docs_chinese = vectordb_chinese.similarity_search(
    question_chinese,
    k=3,
    filter={"source":"docs/matplotlib/第二回：艺术画笔见乾坤.pdf"}
)
```

接下来，我们可以看到结果都来自对应的章节

```python
for d in docs:
    print(d.metadata)
```

```python
for d in docs_chinese:
    print(d.metadata)
    
```

当然，我们不能每次都采用手动的方式来解决这个问题，这会显得不够智能

下一小节将要展示通过LLM来解决这个问题

##### 1.4 解决特殊性：在元数据中使用自查询检索器

我们有一个有趣的挑战：我们通常希望从查询本身来推断元数据。

为了解决这个问题，我们可以使用SelfQueryRetriever，它使用LLM来提取：
 
1. 用于向量搜索的查询(`query`)字符串，即：问题
2. 要一起传入的元数据过滤器

大多数向量数据库支持元数据过滤器，因此不需要任何新的数据库及索引。

```python
from langchain_community.llms.openai import OpenAI
from langchain.retrievers.self_query.base import SelfQueryRetriever
from langchain.chains.query_constructor.base import AttributeInfo
```

```python
llm = OpenAI(temperature=0)
```

`AttributeInfo`是我们可以指定元数据中的不同字段以及它们对应的位置。

在元数据中，我们只有两个字段，`source`和`page`。

我们将填写每个属性的名称、描述和类型的描述。

这些信息实际上将被传递给LLM，所以需要尽可能详细地描述。

```python
metadata_field_info = [
    AttributeInfo(
        name="source",
        description="The lecture the chunk is from, should be one of `docs/cs229_lectures/MachineLearning-Lecture01.pdf`, `docs/cs229_lectures/MachineLearning-Lecture02.pdf`, or `docs/cs229_lectures/MachineLearning-Lecture03.pdf`",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="The page from the lecture",
        type="integer",
    ),
]
```

```python
metadata_field_info_chinese = [
    AttributeInfo(
        name="source",
        description="讲义来源于 `docs/matplotlib/第一回：Matplotlib初相识.pdf`, `docs/matplotlib/第二回：艺术画笔见乾坤.pdf`, or `docs/matplotlib/第三回：布局格式定方圆.pdf` 的其中之一",
        type="string",
    ),
    AttributeInfo(
        name="page",
        description="讲义的那一页",
        type="integer",
    ),
]
```

```python
document_content_description = "Lecture notes"
retriever = SelfQueryRetriever.from_llm(
    llm,
    vectordb,
    document_content_description,
    metadata_field_info,
    verbose=True
)
```

```python
document_content_description_chinese = "课堂讲义"
retriever_chinese = SelfQueryRetriever.from_llm(
    llm,
    vectordb_chinese,
    document_content_description_chinese,
    metadata_field_info_chinese,
    verbose=True
)
```

```python
question = "what did they say about regression in the third lecture?"
```

```python
question_chinese = "他们在第二讲中对Figure说了些什么？"  
```

```python
docs = retriever.get_relevant_documents(question)
```

```python
docs_chinese = retriever_chinese.get_relevant_documents(question_chinese)
```

```python
for d in docs:
    print(d.metadata)
```

```python
for d in docs_chinese:
    print(d.metadata)
```

##### 1.5 其他技巧：压缩

另一种提高检索到的文档质量的方法是压缩。

与查询最相关的信息可能隐藏在具有大量不相关文本的文档中。

在应用程序中传递完整的文档可能会导致更昂贵的LLM调用和更差的响应。

上下文压缩就是为了解决这个问题。

```python
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor
```

```python
def pretty_print_docs(docs):
    print(f"\n{'-' * 100}\n".join([f"Document {i+1}:\n\n" + d.page_content for i, d in enumerate(docs)]))
```

```python
llm = OpenAI(temperature=0)
compressor = LLMChainExtractor.from_llm(llm)  # 压缩器
```

```python
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb.as_retriever()
)
```

```python
compression_retriever_chinese = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb_chinese.as_retriever()
)
```

```python
question = "what did they say about matlab?"
compressed_docs = compression_retriever.get_relevant_documents(question)
pretty_print_docs(compressed_docs)
```

```python
question_chinese = "Matplotlib是什么？"
compressed_docs_chinese = compression_retriever_chinese.get_relevant_documents(question_chinese)
pretty_print_docs(compressed_docs_chinese)
```

现在当我们提出问题后，查看结果文档

我们可以看到两件事。

1. 它们比正常文档短很多
2. 仍然有一些重复的东西，这是因为在底层我们使用的是语义搜索算法。

这就是我们在本课程前面使用MMR解决的问题。

这是一个很好的例子，你可以结合各种技术得到最好的可能结果。

#### 二、结合各种技术

为了做到这一点，我们在从向量数据库创建检索器时，可以将搜索类型设置为MMR。

然后我们可以重新运行这个过程，看到我们返回的是一个过滤过的结果集，其中不包含任何重复的信息。

```python
compression_retriever = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb.as_retriever(search_type = "mmr")
)
```

```python
compression_retriever_chinese = ContextualCompressionRetriever(
    base_compressor=compressor,
    base_retriever=vectordb_chinese.as_retriever(search_type = "mmr")
)
```

```python
question = "what did they say about matlab?"
compressed_docs = compression_retriever.get_relevant_documents(question)
pretty_print_docs(compressed_docs)
```

```python
question_chinese = "Matplotlib是什么？"
compressed_docs_chinese = compression_retriever_chinese.get_relevant_documents(question_chinese)
pretty_print_docs(compressed_docs_chinese)
```

#### 三、其他类型的检索

值得注意的是，vetordb并不是唯一一种检索文档的工具。

`LangChain`检索器抽象包括其他检索文档的方式，如：`TF-IDF` 或 `SVM`。

```python
from langchain.retrievers import SVMRetriever
from langchain.retrievers import TFIDFRetriever
from langchain.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
```

```python
# 加载PDF
loader = PyPDFLoader("docs/cs229_lectures/MachineLearning-Lecture01.pdf")
pages = loader.load()
all_page_text = [p.page_content for p in pages]
joined_page_text = " ".join(all_page_text)

# 分割文本
text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1500,chunk_overlap = 150)
splits = text_splitter.split_text(joined_page_text)
```

```python
# 加载PDF
loader_chinese = PyPDFLoader("docs/matplotlib/第一回：Matplotlib初相识.pdf")
pages_chinese = loader_chinese.load()
all_page_text_chinese = [p.page_content for p in pages_chinese]
joined_page_text_chinese = " ".join(all_page_text_chinese)

# 分割文本
text_splitter_chinese = RecursiveCharacterTextSplitter(chunk_size = 1500,chunk_overlap = 150)
splits_chinese = text_splitter_chinese.split_text(joined_page_text_chinese)
```

```python
# 检索
svm_retriever = SVMRetriever.from_texts(splits, embedding)
tfidf_retriever = TFIDFRetriever.from_texts(splits)
```

```python
question = "What are major topics for this class?"  # 这门课的主要主题是什么？
docs_svm = svm_retriever.get_relevant_documents(question)
docs_svm[0]
```

```python
question = "what did they say about matlab?"  # 他们关于Matlab说了些什么？
docs_tfidf = tfidf_retriever.get_relevant_documents(question)
docs_tfidf[0]
```

```python
# 中文版
svm_retriever_chinese = SVMRetriever.from_texts(splits_chinese, embedding)
tfidf_retriever_chinese = TFIDFRetriever.from_texts(splits_chinese)
```

```python
question_chinese = "这门课的主要主题是什么？" 
docs_svm_chinese = svm_retriever_chinese.get_relevant_documents(question_chinese)
docs_svm_chinese[0]
```

```python
question_chinese = "Matplotlib是什么？"
docs_tfidf_chinese = tfidf_retriever_chinese.get_relevant_documents(question_chinese)
docs_tfidf_chinese[0]
```

<!-- course-full-migration:llm-cookbook:必修四-6 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第六章 问答

### 第六章 问答

 - [一、引言](#一、引言)
 - [二、环境配置](#二、环境配置)
 - [三、加载向量数据库](#三、加载向量数据库)
 - [四、构造检索式问答连](#四、构造检索式问答连)
 - [五、深入探究检索式问答链](#五、深入探究检索式问答链)
     - [5.1 基于模板的检索式问答链](#5.1-基于模板的检索式问答链)
     - [5.2 基于 MapReduce 的检索式问答链](#5.2-基于-MapReduce-的检索式问答链)
     - [5.3 基于 Refine 的检索式问答链](#5.3-基于-Refine-的检索式问答链)
 - [六、实验：状态记录](#六、实验：状态记录)

#### 一、引言

在上一章，我们已经讨论了如何检索与给定问题相关的文档。下一步是获取这些文档，拿到原始问题，将它们一起传递给语言模型，并要求它回答这个问题。在本课程中，我们将详细介绍这一过程，以及完成这项任务的几种不同方法。

我们已经完成了整个存储和获取，获取了相关的切分文档之后，现在我们需要将它们传递给语言模型，以获得答案。这个过程的一般流程如下：首先问题被提出，然后我们查找相关的文档，接着将这些切分文档和系统提示一起传递给语言模型，并获得答案。

默认情况下，我们将所有的文档切片都传递到同一个上下文窗口中，即同一次语言模型调用中。然而，有一些不同的方法可以解决这个问题，它们都有优缺点。大部分优点来自于有时可能会有很多文档，但你简单地无法将它们全部传递到同一个上下文窗口中。MapReduce、Refine 和 MapRerank 是三种方法，用于解决这个短上下文窗口的问题。我们将在该课程中进行简要介绍。

#### 二、环境配置

配置环境方法同前，此处不再赘述

```python
import os
import openai
import sys
sys.path.append('../..')

from dotenv import load_dotenv, find_dotenv

_ = load_dotenv(find_dotenv()) # read local .env file

openai.api_key  = os.environ['OPENAI_API_KEY']
```

在2023年9月2日之后，GPT-3.5 API 会进行更新，因此此处需要进行一个时间判断

```python
import datetime
current_date = datetime.datetime.now().date()
if current_date < datetime.date(2023, 9, 2):
    llm_name = "gpt-3.5-turbo-0301"
else:
    llm_name = "gpt-3.5-turbo"
print(llm_name)
```

#### 三、加载向量数据库

```python
# 加载在之前已经进行持久化的向量数据库
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
persist_directory = 'docs/chroma/cs229_lectures/'
embedding = OpenAIEmbeddings(model='text-embedding-3-small')
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
```

```python
# 可以看见包含了我们之前进行分割的209个文档
print(vectordb._collection.count())
```

我们可以测试一下对于一个提问进行向量检索。如下代码会在向量数据库中根据相似性进行检索，返回给你 k 个文档。

```python
question = "What are major topics for this class?"
docs = vectordb.similarity_search(question,k=3)
len(docs)
```

```python
question = "这节课的主要话题是什么"
docs = vectordb.similarity_search(question,k=3)
len(docs)
```

#### 四、构造检索式问答连

基于 LangChain，我们可以构造一个使用 GPT3.5 进行问答的检索式问答链，这是一种通过检索步骤进行问答的方法。我们可以通过传入一个语言模型和一个向量数据库来创建它作为检索器。然后，我们可以用问题作为查询调用它，得到一个答案。

```python
# 使用 ChatGPT3.5，温度设置为0
from langchain_community.chat_models import ChatOpenAI
llm = ChatOpenAI(model_name=llm_name, temperature=0)
```

```python
# 导入检索式问答链
from langchain.chains.retrieval_qa.base import RetrievalQA
```

```python
# 声明一个检索式问答链
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)
```

```python
# 可以以该方式进行检索问答
question = "What are major topics for this class?"
result = qa_chain({"query": question})
```

```python
result["result"]
```

```python
# 可以以该方式进行检索问答
question = "这节课的主要话题是什么"
result = qa_chain({"query": question})
```

```python
print(result["result"])
```

#### 五、深入探究检索式问答链

通过上述代码，我们可以实现一个简单的检索式问答链。接下来，让我们深入其中的细节，看看在这个检索式问答链中，LangChain 都做了些什么。

##### 5.1 基于模板的检索式问答链

我们首先定义了一个提示模板。它包含一些关于如何使用下面的上下文片段的说明，然后有一个上下文变量的占位符。

```python
from langchain.prompts import PromptTemplate

# Build prompt
template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Use three sentences maximum. Keep the answer as concise as possible. Always say "thanks for asking!" at the end of the answer. 
{context}
Question: {question}
Helpful Answer:"""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
```

```python
# 中文版
from langchain.prompts import PromptTemplate

# Build prompt
template = """使用以下上下文片段来回答最后的问题。如果你不知道答案，只需说不知道，不要试图编造答案。答案最多使用三个句子。尽量简明扼要地回答。在回答的最后一定要说"感谢您的提问！"
{context}
问题：{question}
有用的回答："""
QA_CHAIN_PROMPT = PromptTemplate.from_template(template)
```

```python
# Run chain
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    return_source_documents=True,
    chain_type_kwargs={"prompt": QA_CHAIN_PROMPT}
)
```

```python
question = "Is probability a class topic?"
```

```python
result = qa_chain({"query": question})
```

```python
result["result"]
```

```python
# 中文版
question = "机器学习是其中一节的话题吗"
```

```python
result = qa_chain({"query": question})
```

```python
result["result"]
```

```python
result["source_documents"][0]
```

这种方法非常好，因为它只涉及对语言模型的一次调用。然而，它也有局限性，即如果文档太多，可能无法将它们全部适配到上下文窗口中。我们可以使用另一种技术来对文档进行问答，即MapReduce技术。

##### 5.2 基于 MapReduce 的检索式问答链

在 MapReduce 技术中，首先将每个独立的文档单独发送到语言模型以获取原始答案。然后，这些答案通过最终对语言模型的一次调用组合成最终的答案。虽然这样涉及了更多对语言模型的调用，但它的优势在于可以处理任意数量的文档。

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="map_reduce"
)
```

```python
question = "Is probability a class topic?"
result = qa_chain_mr({"query": question})
```

```python
result["result"]
```

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="map_reduce"
)
# 中文版
question = "概率论是其中一节的话题吗"
result = qa_chain_mr({"query": question})
result["result"]
```

当我们将之前的问题通过这个链进行运行时，我们可以看到这种方法的两个问题。第一，速度要慢得多。第二，结果实际上更差。根据给定文档的这一部分，对这个问题并没有明确的答案。这可能是因为它是基于每个文档单独回答的。因此，如果信息分布在两个文档之间，它并没有在同一上下文中获取到所有的信息。

```python
#import os
#os.environ["LANGCHAIN_TRACING_V2"] = "true"
#os.environ["LANGCHAIN_ENDPOINT"] = "https://api.langchain.plus"
#os.environ["LANGCHAIN_API_KEY"] = "..." # replace dots with your api key
```

我们可导入上述环境变量，然后探寻 MapReduce 文档链的细节。例如，上述演示中，我们实际上涉及了四个单独的对语言模型的调用。在运行完每个文档后，它们会在最终链式中组合在一起，即Stuffed Documents链，将所有这些回答合并到最终的调用中。

##### 5.3 基于 Refine 的检索式问答链

我们可以类似地设置链式类型为Refine。这是一种新的链式类型。Refine 文档链类似于 MapReduce 链，对于每一个文档，会调用一次 LLM，但有所改进的是，我们每次发送给 LLM 的最终提示是一个序列，这个序列会将先前的响应与新数据结合在一起，并请求得到改进后的响应。因此，这是一种类似于 RNN 的概念，我们增强了上下文，从而解决信息分布在不同文档的问题。

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="refine"
)
question = "Is probability a class topic?"
result = qa_chain_mr({"query": question})
result["result"]
```

```python
qa_chain_mr = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever(),
    chain_type="refine"
)
question = "概率论是其中一节的话题吗"
result = qa_chain_mr({"query": question})
result["result"]
```

你会注意到，这个结果比MapReduce链的结果要好。这是因为使用Refined Chain允许你逐个地组合信息，实际上比MapReduce链鼓励更多的信息传递。

#### 六、实验：状态记录

让我们在这里做一个实验。

我们将创建一个QA链，使用默认的stuff。让我们问一个问题，概率论是课程的主题吗？它会回答，概率论应该是先决条件。我们将追问，为什么需要这些先决条件？然后我们得到了一个答案。这门课的先决条件是假定具有计算机科学和基本计算机技能和原理的基本知识。这与之前问有关概率的问题毫不相关。

```python
qa_chain = RetrievalQA.from_chain_type(
    llm,
    retriever=vectordb.as_retriever()
)
```

```python
question = "Is probability a class topic?"
result = qa_chain({"query": question})
result["result"]
```

```python
question = "why are those prerequesites needed?"
result = qa_chain({"query": question})
result["result"]
```

```python
question = "概率论是这节课的一个内容吗"
result = qa_chain({"query": question})
result["result"]
```

```python
question = "为什么需要具备这些知识"
result = qa_chain({"query": question})
result["result"]
```

基本上，我们使用的链式（chain）没有任何状态的概念。它不记得之前的问题或之前的答案。为了实现这一点，我们需要引入内存，这是我们将在下一节中讨论的内容。

<!-- course-full-migration:llm-cookbook:选修-Advanced Retrieval-3 -->
## 吴恩达 LLM 课程 · 基于 Chroma 的高级检索 · 第三章 检索陷阱

### 第三章 检索陷阱

#### 目录
- [ 3.1 - 可视化技巧](#31)
- [ 3.2 - 相似性和干扰项](#32)
- [ 3.3 - 总结](#33)

在对文档进行简单的向量检索时，我们可能会遇到一些问题或陷阱：
- **干扰项**：简单的向量检索可能会返回和查询主题相似的文本，但不包含答案，此时这些检索结果反而会对LLM的回复形成干扰；
- **无关结果**：如果用一个和文档主题毫不相关的查询去检索文档，嵌入模型仍然会返回检索结果，此时LLM可能会被检索结果误导，导致回复结果“牛头不对马嘴”。

此时，简单的向量检索就会失效，无法提供准确有效的检索结果。

接下来我们通过可视化方法来更好地观察和解释为何简单向量检索有时会失效。

#### 3.1 可视化技巧

首先，我们来导入需要用到的库和数据：

```python
import os
import chromadb.utils.embedding_functions as embedding_functions
from helper_utils import load_chroma, word_wrap
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

## 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # 7890改为自己的梯子端口
os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# 读取OpenAI的api key
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型，推荐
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

# 初始化chroma，英文文档
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# 初始化chroma，中文文档
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

接下来我们将用UMAP对嵌入（embedding）矩阵进行可视化，以更好地观察嵌入矩阵元素之间的关系。

UMAP（Uniform Manifold Approximation and Projection）是一种用于降维和数据可视化的算法，类似于 PCA、t-SNE（t-distributed Stochastic Neighbor Embedding）等降维方法，相比 t-SNE 有一些改进，使其在某些情况下更加高效且能够保留数据的全局结构。

安装方式：`pip install umap-learn`。注意是安装`umap-learn`而不是`umap`。

```python
import umap
import numpy as np
from tqdm import tqdm

# 获取整个数据集的嵌入
embeddings     = chroma_collection.get(include=['embeddings'])['embeddings']
# 定义UMAP模型
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    用 UMAP 将高维嵌入向量投影到二维向量空间。
    
    Args:
        embeddings (list): 高维嵌入向量。
        umap_transform (umap.UMAP): UMAP模型。

    Returns:
        umap_embeddings (np.ndarray): 二维嵌入向量矩阵。
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # 为保证结果可复现，逐个进行umap转换
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings   
```

```python
len(embeddings), len(embeddings[0])
```

可以看到`embeddings`矩阵的维度高达1536，是一个典型的高维空间，非常复杂，难以观察。

因此我们用`UMAP`方法将其投影到二维平面，方便可视化。

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

投影到二维平面后，我们就可以通过散点图来观察不同点之间的关系了。

```python
# 绘制散点图
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

一般来说，离得越近的两个点，它们的语义相似度越高，反之越低。

#### 3.2 相似性和干扰项

这一节我们通过几个简单的例子来探究简单向量失效的情况。

首先，我们来问问北京的地区生产总值是多少。

```python
query = "地区生产总值是多少？"

# 输入query，返回 n_results 个最相关的查询结果，results 是一个字典，包含了查询结果的文档和嵌入矩阵（方便后续可视化）
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到其中一个检索结果就是我们想要的答案，但其他结果并不是我们想要的。

接下来我们用UMAP将查询、检索结果、原始数据都投影到二维平面，并绘制散点图。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    绘制投影后的数据集、查询、检索结果的散点图.
    
    Args:
        query (str): 查询文本。
        projected_dataset_embeddings (np.ndarray): 整个数据集的二维嵌入向量。
        projected_query_embedding (np.ndarray): 查询的二维嵌入向量。
        projected_retrieved_embeddings (np.ndarray): 检索的二维嵌入向量。
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # 整个数据集的散点图
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # 查询的散点图
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # 检索的散点图

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

上图中，红色的“×”即为我们的查询（query），绿色圆圈圈住的点为检索结果。

注意：这里我们将高维空间压缩到了二维空间，这个可视化结果并不总是完美的。

可以看到一些检索结果都围绕在查询四周，但也有一些点离得较远。

这些离得远的点就是问题所在，它没有答到点子上。

这是因为**我们问的问题很泛，没有提供足够的背景信息，嵌入模型很难理解我们的意图，难以去完成我们内心期待的特定任务**。

我们换一个问题试试：一般公共预算收入是多少？

```python
query   = "一般公共预算收入是多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到前2个结果与问题较为相关，后面的3个结果的相关性逐渐减弱。

接下来进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到一些检索结果和我们的查询离得非常近，但也有一些结果离得非常远。

我们再来换一个问题试试。

```python
query   = "城镇新增就业人数多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

从检索结果来看，第一个检索结果答到了城镇新增就业人数的具体数字，但后面的几个结果存在不少**干扰项**。

干扰项是指和查询主题相似但不包含答案的文本，**如果将这些信息传递给大型语言模型来完成RAG任务，模型往往会被这些信息分散注意力，导致输出次优的结果**。

干扰项导致的模型不良行为对于用户和开发者来说都很难诊断和调试。

因此，让检索系统更加健壮，返回相关结果而不返回干扰项对于模型来说非常重要。

接下来我们将结果进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

最后我们来尝试换一个与文档无关的话题：乔丹干了啥？

```python
query = "迈克尔·乔丹最近做了什么？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

显而易见，乔丹和北京市政府的年度报告没有任何关联，检索结果里也确实没有提到他。

但是，如果我们将检索结果用作RAG任务的一部分，LLM的回答将完全基于这些**无关结果**得到，这就容易出现牛头不对马嘴的情况。

我们再来看一下投影结果：

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到关于迈克尔·乔丹的结果到处都是，因为查询与我们数据集中的任何数据都毫无关联。

因为这是一种几何类型的数据，想象一下所有的数据是一个位于高维空间中的点云。

**落在点云内部的查询可能会找到最近邻，它们在点云内部密集而紧密地靠在一起，但是落在点云外部的查询可能会找到来自该点云许多不同部分的最近邻，因此它们更加分散。**

而乔丹与我们的文档主题毫不相关，因此这个查询是落在点云外部的查询，故它的查询结果分散在点云四周。

接下来你也可以尝试，换一个查询并可视化一下检索结果，来更好地理解简单向量检索的运行机制和缺点。

<a name='33'></a>
#### 3.3 总结

在这个实验中，我们学到了：

- 如何用`UMAP`将高维Embedding向量投影到二维平面并进行可视化；
- **简单的向量检索可能会返回一些无关答案造成干扰**。

在下一个实验中，我们将向你展示通过使用一种称为查询扩展的技术来改善LLMs查询质量的技巧。

## 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # 7890改为自己的梯子端口
os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# 读取OpenAI的api key
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型，推荐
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

# 初始化chroma，英文文档
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# 初始化chroma，中文文档
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

接下来我们将用UMAP对嵌入（embedding）矩阵进行可视化，以更好地观察嵌入矩阵元素之间的关系。

UMAP（Uniform Manifold Approximation and Projection）是一种用于降维和数据可视化的算法，类似于 PCA、t-SNE（t-distributed Stochastic Neighbor Embedding）等降维方法，相比 t-SNE 有一些改进，使其在某些情况下更加高效且能够保留数据的全局结构。

安装方式：`pip install umap-learn`。注意是安装`umap-learn`而不是`umap`。

```python
import umap
import numpy as np
from tqdm import tqdm

# 获取整个数据集的嵌入
embeddings     = chroma_collection.get(include=['embeddings'])['embeddings']
# 定义UMAP模型
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    用 UMAP 将高维嵌入向量投影到二维向量空间。
    
    Args:
        embeddings (list): 高维嵌入向量。
        umap_transform (umap.UMAP): UMAP模型。

    Returns:
        umap_embeddings (np.ndarray): 二维嵌入向量矩阵。
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # 为保证结果可复现，逐个进行umap转换
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings   
```

```python
len(embeddings), len(embeddings[0])
```

可以看到`embeddings`矩阵的维度高达1536，是一个典型的高维空间，非常复杂，难以观察。

因此我们用`UMAP`方法将其投影到二维平面，方便可视化。

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

投影到二维平面后，我们就可以通过散点图来观察不同点之间的关系了。

```python
# 绘制散点图
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

一般来说，离得越近的两个点，它们的语义相似度越高，反之越低。

#### 3.2 相似性和干扰项

这一节我们通过几个简单的例子来探究简单向量失效的情况。

首先，我们来问问北京的地区生产总值是多少。

```python
query = "地区生产总值是多少？"

# 输入query，返回 n_results 个最相关的查询结果，results 是一个字典，包含了查询结果的文档和嵌入矩阵（方便后续可视化）
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到其中一个检索结果就是我们想要的答案，但其他结果并不是我们想要的。

接下来我们用UMAP将查询、检索结果、原始数据都投影到二维平面，并绘制散点图。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    绘制投影后的数据集、查询、检索结果的散点图.
    
    Args:
        query (str): 查询文本。
        projected_dataset_embeddings (np.ndarray): 整个数据集的二维嵌入向量。
        projected_query_embedding (np.ndarray): 查询的二维嵌入向量。
        projected_retrieved_embeddings (np.ndarray): 检索的二维嵌入向量。
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # 整个数据集的散点图
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # 查询的散点图
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # 检索的散点图

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

上图中，红色的“×”即为我们的查询（query），绿色圆圈圈住的点为检索结果。

注意：这里我们将高维空间压缩到了二维空间，这个可视化结果并不总是完美的。

可以看到一些检索结果都围绕在查询四周，但也有一些点离得较远。

这些离得远的点就是问题所在，它没有答到点子上。

这是因为**我们问的问题很泛，没有提供足够的背景信息，嵌入模型很难理解我们的意图，难以去完成我们内心期待的特定任务**。

我们换一个问题试试：一般公共预算收入是多少？

```python
query   = "一般公共预算收入是多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到前2个结果与问题较为相关，后面的3个结果的相关性逐渐减弱。

接下来进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到一些检索结果和我们的查询离得非常近，但也有一些结果离得非常远。

我们再来换一个问题试试。

```python
query   = "城镇新增就业人数多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

从检索结果来看，第一个检索结果答到了城镇新增就业人数的具体数字，但后面的几个结果存在不少**干扰项**。

干扰项是指和查询主题相似但不包含答案的文本，**如果将这些信息传递给大型语言模型来完成RAG任务，模型往往会被这些信息分散注意力，导致输出次优的结果**。

干扰项导致的模型不良行为对于用户和开发者来说都很难诊断和调试。

因此，让检索系统更加健壮，返回相关结果而不返回干扰项对于模型来说非常重要。

接下来我们将结果进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

最后我们来尝试换一个与文档无关的话题：乔丹干了啥？

```python
query = "迈克尔·乔丹最近做了什么？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

显而易见，乔丹和北京市政府的年度报告没有任何关联，检索结果里也确实没有提到他。

但是，如果我们将检索结果用作RAG任务的一部分，LLM的回答将完全基于这些**无关结果**得到，这就容易出现牛头不对马嘴的情况。

我们再来看一下投影结果：

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到关于迈克尔·乔丹的结果到处都是，因为查询与我们数据集中的任何数据都毫无关联。

因为这是一种几何类型的数据，想象一下所有的数据是一个位于高维空间中的点云。

**落在点云内部的查询可能会找到最近邻，它们在点云内部密集而紧密地靠在一起，但是落在点云外部的查询可能会找到来自该点云许多不同部分的最近邻，因此它们更加分散。**

而乔丹与我们的文档主题毫不相关，因此这个查询是落在点云外部的查询，故它的查询结果分散在点云四周。

接下来你也可以尝试，换一个查询并可视化一下检索结果，来更好地理解简单向量检索的运行机制和缺点。

<a name='33'></a>
#### 3.3 总结

在这个实验中，我们学到了：

- 如何用`UMAP`将高维Embedding向量投影到二维平面并进行可视化；
- **简单的向量检索可能会返回一些无关答案造成干扰**。

在下一个实验中，我们将向你展示通过使用一种称为查询扩展的技术来改善LLMs查询质量的技巧。

## 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # 7890改为自己的梯子端口
os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# 读取OpenAI的api key
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型，推荐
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

# 初始化chroma，英文文档
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# 初始化chroma，中文文档
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

接下来我们将用UMAP对嵌入（embedding）矩阵进行可视化，以更好地观察嵌入矩阵元素之间的关系。

UMAP（Uniform Manifold Approximation and Projection）是一种用于降维和数据可视化的算法，类似于 PCA、t-SNE（t-distributed Stochastic Neighbor Embedding）等降维方法，相比 t-SNE 有一些改进，使其在某些情况下更加高效且能够保留数据的全局结构。

安装方式：`pip install umap-learn`。注意是安装`umap-learn`而不是`umap`。

```python
import umap
import numpy as np
from tqdm import tqdm

# 获取整个数据集的嵌入
embeddings     = chroma_collection.get(include=['embeddings'])['embeddings']
# 定义UMAP模型
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    用 UMAP 将高维嵌入向量投影到二维向量空间。
    
    Args:
        embeddings (list): 高维嵌入向量。
        umap_transform (umap.UMAP): UMAP模型。

    Returns:
        umap_embeddings (np.ndarray): 二维嵌入向量矩阵。
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # 为保证结果可复现，逐个进行umap转换
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings   
```

```python
len(embeddings), len(embeddings[0])
```

可以看到`embeddings`矩阵的维度高达1536，是一个典型的高维空间，非常复杂，难以观察。

因此我们用`UMAP`方法将其投影到二维平面，方便可视化。

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

投影到二维平面后，我们就可以通过散点图来观察不同点之间的关系了。

```python
# 绘制散点图
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

一般来说，离得越近的两个点，它们的语义相似度越高，反之越低。

#### 3.2 相似性和干扰项

这一节我们通过几个简单的例子来探究简单向量失效的情况。

首先，我们来问问北京的地区生产总值是多少。

```python
query = "地区生产总值是多少？"

# 输入query，返回 n_results 个最相关的查询结果，results 是一个字典，包含了查询结果的文档和嵌入矩阵（方便后续可视化）
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到其中一个检索结果就是我们想要的答案，但其他结果并不是我们想要的。

接下来我们用UMAP将查询、检索结果、原始数据都投影到二维平面，并绘制散点图。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    绘制投影后的数据集、查询、检索结果的散点图.
    
    Args:
        query (str): 查询文本。
        projected_dataset_embeddings (np.ndarray): 整个数据集的二维嵌入向量。
        projected_query_embedding (np.ndarray): 查询的二维嵌入向量。
        projected_retrieved_embeddings (np.ndarray): 检索的二维嵌入向量。
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # 整个数据集的散点图
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # 查询的散点图
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # 检索的散点图

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

上图中，红色的“×”即为我们的查询（query），绿色圆圈圈住的点为检索结果。

注意：这里我们将高维空间压缩到了二维空间，这个可视化结果并不总是完美的。

可以看到一些检索结果都围绕在查询四周，但也有一些点离得较远。

这些离得远的点就是问题所在，它没有答到点子上。

这是因为**我们问的问题很泛，没有提供足够的背景信息，嵌入模型很难理解我们的意图，难以去完成我们内心期待的特定任务**。

我们换一个问题试试：一般公共预算收入是多少？

```python
query   = "一般公共预算收入是多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到前2个结果与问题较为相关，后面的3个结果的相关性逐渐减弱。

接下来进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到一些检索结果和我们的查询离得非常近，但也有一些结果离得非常远。

我们再来换一个问题试试。

```python
query   = "城镇新增就业人数多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

从检索结果来看，第一个检索结果答到了城镇新增就业人数的具体数字，但后面的几个结果存在不少**干扰项**。

干扰项是指和查询主题相似但不包含答案的文本，**如果将这些信息传递给大型语言模型来完成RAG任务，模型往往会被这些信息分散注意力，导致输出次优的结果**。

干扰项导致的模型不良行为对于用户和开发者来说都很难诊断和调试。

因此，让检索系统更加健壮，返回相关结果而不返回干扰项对于模型来说非常重要。

接下来我们将结果进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

最后我们来尝试换一个与文档无关的话题：乔丹干了啥？

```python
query = "迈克尔·乔丹最近做了什么？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

显而易见，乔丹和北京市政府的年度报告没有任何关联，检索结果里也确实没有提到他。

但是，如果我们将检索结果用作RAG任务的一部分，LLM的回答将完全基于这些**无关结果**得到，这就容易出现牛头不对马嘴的情况。

我们再来看一下投影结果：

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到关于迈克尔·乔丹的结果到处都是，因为查询与我们数据集中的任何数据都毫无关联。

因为这是一种几何类型的数据，想象一下所有的数据是一个位于高维空间中的点云。

**落在点云内部的查询可能会找到最近邻，它们在点云内部密集而紧密地靠在一起，但是落在点云外部的查询可能会找到来自该点云许多不同部分的最近邻，因此它们更加分散。**

而乔丹与我们的文档主题毫不相关，因此这个查询是落在点云外部的查询，故它的查询结果分散在点云四周。

接下来你也可以尝试，换一个查询并可视化一下检索结果，来更好地理解简单向量检索的运行机制和缺点。

<a name='33'></a>
#### 3.3 总结

在这个实验中，我们学到了：

- 如何用`UMAP`将高维Embedding向量投影到二维平面并进行可视化；
- **简单的向量检索可能会返回一些无关答案造成干扰**。

在下一个实验中，我们将向你展示通过使用一种称为查询扩展的技术来改善LLMs查询质量的技巧。

## 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # 7890改为自己的梯子端口
os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# 读取OpenAI的api key
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型，推荐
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

# 初始化chroma，英文文档
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# 初始化chroma，中文文档
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

接下来我们将用UMAP对嵌入（embedding）矩阵进行可视化，以更好地观察嵌入矩阵元素之间的关系。

UMAP（Uniform Manifold Approximation and Projection）是一种用于降维和数据可视化的算法，类似于 PCA、t-SNE（t-distributed Stochastic Neighbor Embedding）等降维方法，相比 t-SNE 有一些改进，使其在某些情况下更加高效且能够保留数据的全局结构。

安装方式：`pip install umap-learn`。注意是安装`umap-learn`而不是`umap`。

```python
import umap
import numpy as np
from tqdm import tqdm

# 获取整个数据集的嵌入
embeddings     = chroma_collection.get(include=['embeddings'])['embeddings']
# 定义UMAP模型
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    用 UMAP 将高维嵌入向量投影到二维向量空间。
    
    Args:
        embeddings (list): 高维嵌入向量。
        umap_transform (umap.UMAP): UMAP模型。

    Returns:
        umap_embeddings (np.ndarray): 二维嵌入向量矩阵。
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # 为保证结果可复现，逐个进行umap转换
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings   
```

```python
len(embeddings), len(embeddings[0])
```

可以看到`embeddings`矩阵的维度高达1536，是一个典型的高维空间，非常复杂，难以观察。

因此我们用`UMAP`方法将其投影到二维平面，方便可视化。

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

投影到二维平面后，我们就可以通过散点图来观察不同点之间的关系了。

```python
# 绘制散点图
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

一般来说，离得越近的两个点，它们的语义相似度越高，反之越低。

#### 3.2 相似性和干扰项

这一节我们通过几个简单的例子来探究简单向量失效的情况。

首先，我们来问问北京的地区生产总值是多少。

```python
query = "地区生产总值是多少？"

# 输入query，返回 n_results 个最相关的查询结果，results 是一个字典，包含了查询结果的文档和嵌入矩阵（方便后续可视化）
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到其中一个检索结果就是我们想要的答案，但其他结果并不是我们想要的。

接下来我们用UMAP将查询、检索结果、原始数据都投影到二维平面，并绘制散点图。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    绘制投影后的数据集、查询、检索结果的散点图.
    
    Args:
        query (str): 查询文本。
        projected_dataset_embeddings (np.ndarray): 整个数据集的二维嵌入向量。
        projected_query_embedding (np.ndarray): 查询的二维嵌入向量。
        projected_retrieved_embeddings (np.ndarray): 检索的二维嵌入向量。
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # 整个数据集的散点图
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # 查询的散点图
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # 检索的散点图

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

上图中，红色的“×”即为我们的查询（query），绿色圆圈圈住的点为检索结果。

注意：这里我们将高维空间压缩到了二维空间，这个可视化结果并不总是完美的。

可以看到一些检索结果都围绕在查询四周，但也有一些点离得较远。

这些离得远的点就是问题所在，它没有答到点子上。

这是因为**我们问的问题很泛，没有提供足够的背景信息，嵌入模型很难理解我们的意图，难以去完成我们内心期待的特定任务**。

我们换一个问题试试：一般公共预算收入是多少？

```python
query   = "一般公共预算收入是多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到前2个结果与问题较为相关，后面的3个结果的相关性逐渐减弱。

接下来进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到一些检索结果和我们的查询离得非常近，但也有一些结果离得非常远。

我们再来换一个问题试试。

```python
query   = "城镇新增就业人数多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

从检索结果来看，第一个检索结果答到了城镇新增就业人数的具体数字，但后面的几个结果存在不少**干扰项**。

干扰项是指和查询主题相似但不包含答案的文本，**如果将这些信息传递给大型语言模型来完成RAG任务，模型往往会被这些信息分散注意力，导致输出次优的结果**。

干扰项导致的模型不良行为对于用户和开发者来说都很难诊断和调试。

因此，让检索系统更加健壮，返回相关结果而不返回干扰项对于模型来说非常重要。

接下来我们将结果进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

最后我们来尝试换一个与文档无关的话题：乔丹干了啥？

```python
query = "迈克尔·乔丹最近做了什么？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

显而易见，乔丹和北京市政府的年度报告没有任何关联，检索结果里也确实没有提到他。

但是，如果我们将检索结果用作RAG任务的一部分，LLM的回答将完全基于这些**无关结果**得到，这就容易出现牛头不对马嘴的情况。

我们再来看一下投影结果：

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到关于迈克尔·乔丹的结果到处都是，因为查询与我们数据集中的任何数据都毫无关联。

因为这是一种几何类型的数据，想象一下所有的数据是一个位于高维空间中的点云。

**落在点云内部的查询可能会找到最近邻，它们在点云内部密集而紧密地靠在一起，但是落在点云外部的查询可能会找到来自该点云许多不同部分的最近邻，因此它们更加分散。**

而乔丹与我们的文档主题毫不相关，因此这个查询是落在点云外部的查询，故它的查询结果分散在点云四周。

接下来你也可以尝试，换一个查询并可视化一下检索结果，来更好地理解简单向量检索的运行机制和缺点。

<a name='33'></a>
#### 3.3 总结

在这个实验中，我们学到了：

- 如何用`UMAP`将高维Embedding向量投影到二维平面并进行可视化；
- **简单的向量检索可能会返回一些无关答案造成干扰**。

在下一个实验中，我们将向你展示通过使用一种称为查询扩展的技术来改善LLMs查询质量的技巧。

## 如果报错：SSLError:(MaxRetryEror("SOCKSHTTPSomectionpool(host='huggingface.co', port-443)，注意挂上梯子并添加以下代码：
os.environ['HTTPS_PROXY'] = 'http://127.0.0.1:7890' # 7890改为自己的梯子端口
os.environ["HTTP_PROXY"]  = 'http://127.0.0.1:7890'

# 读取OpenAI的api key
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai_api_key = os.environ['OPENAI_API_KEY']

# chromadb支持的嵌入函数有许多种，这里介绍常用的几种：
# 参考资料：https://docs.trychroma.com/embeddings
# 方式1：默认嵌入函数，需要下载模型，本地计算。英文文本表现不错，中文文本表现一般
# embedding_function = SentenceTransformerEmbeddingFunction()

# 方式2：OpenAI的嵌入函数，直接调用OpenAI的接口，无需下载模型，推荐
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

# 初始化chroma，英文文档
# chroma_collection = load_chroma(filename='./data/microsoft_annual_report_2022.pdf', \
#                                 collection_name='microsoft_annual_report_2022', \
#                                 embedding_function=embedding_function,
#                                 langcode='en')

# 初始化chroma，中文文档
chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

接下来我们将用UMAP对嵌入（embedding）矩阵进行可视化，以更好地观察嵌入矩阵元素之间的关系。

UMAP（Uniform Manifold Approximation and Projection）是一种用于降维和数据可视化的算法，类似于 PCA、t-SNE（t-distributed Stochastic Neighbor Embedding）等降维方法，相比 t-SNE 有一些改进，使其在某些情况下更加高效且能够保留数据的全局结构。

安装方式：`pip install umap-learn`。注意是安装`umap-learn`而不是`umap`。

```python
import umap
import numpy as np
from tqdm import tqdm

# 获取整个数据集的嵌入
embeddings     = chroma_collection.get(include=['embeddings'])['embeddings']
# 定义UMAP模型
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
```

```python
def project_embeddings(embeddings, umap_transform):
    """
    用 UMAP 将高维嵌入向量投影到二维向量空间。
    
    Args:
        embeddings (list): 高维嵌入向量。
        umap_transform (umap.UMAP): UMAP模型。

    Returns:
        umap_embeddings (np.ndarray): 二维嵌入向量矩阵。
    """
    
    umap_embeddings = np.empty((len(embeddings),2))
    # 为保证结果可复现，逐个进行umap转换
    for i, embedding in enumerate(tqdm(embeddings)): 
        umap_embeddings[i] = umap_transform.transform([embedding])

    return umap_embeddings   
```

```python
len(embeddings), len(embeddings[0])
```

可以看到`embeddings`矩阵的维度高达1536，是一个典型的高维空间，非常复杂，难以观察。

因此我们用`UMAP`方法将其投影到二维平面，方便可视化。

```python
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
print(f'Before UMAP: {np.array(embeddings).shape}')
print(f'After UMAP: {projected_dataset_embeddings.shape}')
```

投影到二维平面后，我们就可以通过散点图来观察不同点之间的关系了。

```python
# 绘制散点图
import matplotlib.pyplot as plt

plt.figure()
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=5)
plt.gca().set_aspect('equal', 'datalim')
plt.title('Projected Embeddings')
plt.axis('off')
```

一般来说，离得越近的两个点，它们的语义相似度越高，反之越低。

#### 3.2 相似性和干扰项

这一节我们通过几个简单的例子来探究简单向量失效的情况。

首先，我们来问问北京的地区生产总值是多少。

```python
query = "地区生产总值是多少？"

# 输入query，返回 n_results 个最相关的查询结果，results 是一个字典，包含了查询结果的文档和嵌入矩阵（方便后续可视化）
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到其中一个检索结果就是我们想要的答案，但其他结果并不是我们想要的。

接下来我们用UMAP将查询、检索结果、原始数据都投影到二维平面，并绘制散点图。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

```python
def plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings):
    """
    绘制投影后的数据集、查询、检索结果的散点图.
    
    Args:
        query (str): 查询文本。
        projected_dataset_embeddings (np.ndarray): 整个数据集的二维嵌入向量。
        projected_query_embedding (np.ndarray): 查询的二维嵌入向量。
        projected_retrieved_embeddings (np.ndarray): 检索的二维嵌入向量。
    
    Returns:
        None

    """
    plt.figure()
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
    plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray') # 整个数据集的散点图
    plt.scatter(projected_query_embedding[:, 0], projected_query_embedding[:, 1], s=150, marker='X', color='r') # 查询的散点图
    plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=80, facecolors='none', edgecolors='g') # 检索的散点图

    plt.gca().set_aspect('equal', 'datalim')
    plt.title(f'{query}')
    plt.axis('off')
    plt.show()

plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

上图中，红色的“×”即为我们的查询（query），绿色圆圈圈住的点为检索结果。

注意：这里我们将高维空间压缩到了二维空间，这个可视化结果并不总是完美的。

可以看到一些检索结果都围绕在查询四周，但也有一些点离得较远。

这些离得远的点就是问题所在，它没有答到点子上。

这是因为**我们问的问题很泛，没有提供足够的背景信息，嵌入模型很难理解我们的意图，难以去完成我们内心期待的特定任务**。

我们换一个问题试试：一般公共预算收入是多少？

```python
query   = "一般公共预算收入是多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

可以看到前2个结果与问题较为相关，后面的3个结果的相关性逐渐减弱。

接下来进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到一些检索结果和我们的查询离得非常近，但也有一些结果离得非常远。

我们再来换一个问题试试。

```python
query   = "城镇新增就业人数多少？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

从检索结果来看，第一个检索结果答到了城镇新增就业人数的具体数字，但后面的几个结果存在不少**干扰项**。

干扰项是指和查询主题相似但不包含答案的文本，**如果将这些信息传递给大型语言模型来完成RAG任务，模型往往会被这些信息分散注意力，导致输出次优的结果**。

干扰项导致的模型不良行为对于用户和开发者来说都很难诊断和调试。

因此，让检索系统更加健壮，返回相关结果而不返回干扰项对于模型来说非常重要。

接下来我们将结果进行可视化。

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

最后我们来尝试换一个与文档无关的话题：乔丹干了啥？

```python
query = "迈克尔·乔丹最近做了什么？"
results = chroma_collection.query(query_texts=query, n_results=5, include=['documents', 'embeddings'])

# 检索结果
retrieved_documents = results['documents'][0]

# 查看检索结果
for document in results['documents'][0]:
    print(word_wrap(document))
    print('')
```

显而易见，乔丹和北京市政府的年度报告没有任何关联，检索结果里也确实没有提到他。

但是，如果我们将检索结果用作RAG任务的一部分，LLM的回答将完全基于这些**无关结果**得到，这就容易出现牛头不对马嘴的情况。

我们再来看一下投影结果：

```python
query_embedding      = embedding_function([query])[0]  # 查询的嵌入
retrieved_embeddings = results['embeddings'][0]   # 检索的嵌入

# UMAP降维（投影到二维平面）
projected_query_embedding      = project_embeddings([query_embedding], umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)

# 绘制散点图
plot(query, projected_dataset_embeddings, projected_query_embedding, projected_retrieved_embeddings)
```

可以看到关于迈克尔·乔丹的结果到处都是，因为查询与我们数据集中的任何数据都毫无关联。

因为这是一种几何类型的数据，想象一下所有的数据是一个位于高维空间中的点云。

**落在点云内部的查询可能会找到最近邻，它们在点云内部密集而紧密地靠在一起，但是落在点云外部的查询可能会找到来自该点云许多不同部分的最近邻，因此它们更加分散。**

而乔丹与我们的文档主题毫不相关，因此这个查询是落在点云外部的查询，故它的查询结果分散在点云四周。

接下来你也可以尝试，换一个查询并可视化一下检索结果，来更好地理解简单向量检索的运行机制和缺点。

<a name='33'></a>
#### 3.3 总结

在这个实验中，我们学到了：

- 如何用`UMAP`将高维Embedding向量投影到二维平面并进行可视化；
- **简单的向量检索可能会返回一些无关答案造成干扰**。

在下一个实验中，我们将向你展示通过使用一种称为查询扩展的技术来改善LLMs查询质量的技巧。

<!-- course-full-migration:llm-cookbook:选修-Advanced Retrieval-4 -->
## 吴恩达 LLM 课程 · 基于 Chroma 的高级检索 · 第四章 查询扩展 Query Expansion

### 第四章 查询扩展 Query Expansion

#### 目录
- [4.1 - Expansion with generator answers（生成器答案扩展）](#41-expansion-with-generator-answers生成器答案扩展)
- [4.2 - Expansion with multiple queries（多个查询的查询扩展）](#42-expansion-with-multiple-queries多个查询的查询扩展)
- [4.3 - 总结](#43-总结)

我们将通过Expansion with generator answers和Expansion with multiple queries两个例子，学习使用查询增强的方法，来帮助我们改善查询的质量，提供更加精确和丰富的信息。

#### 4.1  Expansion with generator answers（生成器答案扩展）

![Expansion with generated answers.png](/img/llm-cookbook/images/选修-Advanced%20Retrieval%20for%20AI%20with%20Chroma/Expansion%20with%20generated%20answers.png)

我们通过图片了解 Expansion with generator answers 的工作原理：

第一步，我们需要先提出一个查询。

第二步，使用LLM生成问题的答案，以提供相关上下文。

第三步，利用向量数据库（VectorDB）检索原始查询的多个结果，包含附加的上下文。

第四步，再次使用LLM得到最终答案。

让我们开始进行实践。

首先，我们导入要用到的数据。

```python
from helper_utils import load_chroma, word_wrap, project_embeddings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

embedding_function = SentenceTransformerEmbeddingFunction()

chroma_collection = load_chroma(filename='./data/2024年北京市政府工作报告.pdf', \
                                collection_name='beijing_annual_report_2024', \
                                embedding_function=embedding_function,
                                langcode='zh')  # 注意中文文档将langcode改为'zh'
chroma_collection.count()
```

配置`OPENAI_API_KEY`(在`.env`文件中进行设置)。

```python
import os
import openai
from openai import OpenAI

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 
openai.api_key = os.environ['OPENAI_API_KEY']

openai_client = OpenAI()
```

使用`umap`进行投影数据。

```python
import umap.umap_ as umap

embeddings = chroma_collection.get(include=['embeddings'])['embeddings']
umap_transform = umap.UMAP(random_state=0, transform_seed=0).fit(embeddings)
projected_dataset_embeddings = project_embeddings(embeddings, umap_transform)
```

参考paper https://arxiv.org/abs/2305.03653

我们创建名为`augment`的函数，进行生成查询，并传递一个查询，传入模型参数（默认使用`gpt-3.5-turbo`）。

```python
def augment_query_generated(query, model="gpt-3.5-turbo"):
    messages = [
        {
            "role": "system",
            # 设定一个对话场景，模型被告知扮演一个专业的财经研究助理。
            "content": "You are a helpful expert financial research assistant. Provide an example answer to the given question, that might be found in a document like an annual report. " # 系统提示
        },
        {"role": "user", "content": query} # 通过查询作为内容
    ] 
    
    # 定义如何提示模型
    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    return content
```

进行第一次查询。

```python
original_query = "推动北京财政收入增长的因素是什么?"
# 生成假设答案
hypothetical_answer = augment_query_generated(original_query)
# 联合查询
joint_query = f"{original_query} {hypothetical_answer}"
print(word_wrap(joint_query))
```

发送一个查询和假设作为查询响应我们的检索系统。

我们接下来使用Chroma进行查询。

```python
results = chroma_collection.query(query_texts=joint_query, n_results=5, include=['documents', 'embeddings'])
retrieved_documents = results['documents'][0]

for doc in retrieved_documents:
    print(word_wrap(doc))
    print('')
```

将查询结果集的嵌入，原始检索的嵌入，联合查询的嵌入进行投影。

```python
retrieved_embeddings = results['embeddings'][0]
original_query_embedding = embedding_function([original_query])
augmented_query_embedding = embedding_function([joint_query])

projected_original_query_embedding = project_embeddings(original_query_embedding, umap_transform)
projected_augmented_query_embedding = project_embeddings(augmented_query_embedding, umap_transform)
projected_retrieved_embeddings = project_embeddings(retrieved_embeddings, umap_transform)
```

进行可视化。

```python
import matplotlib.pyplot as plt

plt.figure()
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
plt.scatter(projected_retrieved_embeddings[:, 0], projected_retrieved_embeddings[:, 1], s=100, facecolors='none', edgecolors='g')
plt.scatter(projected_original_query_embedding[:, 0], projected_original_query_embedding[:, 1], s=150, marker='X', color='r')
plt.scatter(projected_augmented_query_embedding[:, 0], projected_augmented_query_embedding[:, 1], s=150, marker='X', color='orange')

plt.gca().set_aspect('equal', 'datalim')
plt.title(f'{original_query}')
plt.axis('off')
```

我们可以看到红色的`X`是我们的原始查询，橙色的`X`是我们带有假设答案的查询，绿色的圆圈是我们检索到的查询，可以看出，进行联合查询提高了我们的查询结果。

#### 4.2 Expansion with multiple queries（多个查询的查询扩展）

![Expansion with multiple queries.png](/img/llm-cookbook/images/选修-Advanced%20Retrieval%20for%20AI%20with%20Chroma/Expansion%20with%20multiple%20queries.png)

我们通过图片了解 Expansion with multiple queries 的工作原理：

第一步，我们需要发起一个查询。

第二步，使用大型语言模型（LLM）来生成额外的查询。

第三步，这些新生成的查询被发送到向量数据库（VectorDB）。

第四步，向量数据库检索与原始查询和新查询都相关的结果。

第五步，所有的查询结果被发送回LLM。

第六步，LLM基于所有检索到的信息提供最终的答案。

与上一个方法相同（需要增加更多的系统提示）。

```python
def augment_multiple_query(query, model="gpt-3.5-turbo"):
    messages = [
        {
            "role": "system",
            # 为模型提供指令，告诉它扮演一个有用的财经研究助理。
            # 指令包括基于提供的查询生成最多五个相关的额外查询问题。
            # 提示模型生成的问题应该简短，不包含复合句，并涵盖主题的不同方面。
            # 要确保问题是完整的，并且与原始查询相关联。
            # 输出格式为每行一个问题，不要对问题编号。
            "content": "You are a helpful expert financial research assistant. Your users are asking questions about an annual report. "
            "Suggest up to five additional related questions to help them find the information they need, for the provided question. "
            "Suggest only short questions without compound sentences. Suggest a variety of questions that cover different aspects of the topic."
            "Make sure they are complete questions, and that they are related to the original question."
            "Output one question per line. Do not number the questions."
        },
        {"role": "user", "content": query}
    ]

    response = openai_client.chat.completions.create(
        model=model,
        messages=messages,
    )
    content = response.choices[0].message.content
    content = content.split("\n")
    return content
```

第一次查询。

```python
original_query = "推动北京财政收入增长的因素是什么?"
augmented_queries = augment_multiple_query(original_query)

for query in augmented_queries:
    print(query)
```

我们可以看到LLM生成的其他增强查询问题。

接下来，我们进行构建查询集，使用Chroma并行处理多个查询（原始查询加增强查询）并打印了每个查询及其检索到的文档。

```python
queries = [original_query] + augmented_queries
results = chroma_collection.query(query_texts=queries, n_results=5, include=['documents', 'embeddings'])

retrieved_documents = results['documents']

# 对检索到的文档进行重复数据删除
unique_documents = set()
for documents in retrieved_documents:
    for document in documents:
        unique_documents.add(document)

for i, documents in enumerate(retrieved_documents):
    print(f"Query: {queries[i]}")
    print('')
    print("Results:")
    for doc in documents:
        print(word_wrap(doc))
        print('')
    print('-'*100)
```

计算原始查询和增强查询的嵌入，然后使用`umap`将这些嵌入进行绘制投影。

```python
original_query_embedding = embedding_function([original_query])
augmented_query_embeddings = embedding_function(augmented_queries)

project_original_query = project_embeddings(original_query_embedding, umap_transform)
project_augmented_queries = project_embeddings(augmented_query_embeddings, umap_transform)
```

从查询结果中提取嵌入向量，使用`umap`将这些嵌入进行绘制投影。

```python
result_embeddings = results['embeddings']
result_embeddings = [item for sublist in result_embeddings for item in sublist]
projected_result_embeddings = project_embeddings(result_embeddings, umap_transform)
```

进行数据可视化。

```python
import matplotlib.pyplot as plt

plt.figure()
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # 设置全局字体为微软雅黑，显示中文
plt.scatter(projected_dataset_embeddings[:, 0], projected_dataset_embeddings[:, 1], s=10, color='gray')
plt.scatter(project_augmented_queries[:, 0], project_augmented_queries[:, 1], s=150, marker='X', color='orange')
plt.scatter(projected_result_embeddings[:, 0], projected_result_embeddings[:, 1], s=100, facecolors='none', edgecolors='g')
plt.scatter(project_original_query[:, 0], project_original_query[:, 1], s=150, marker='X', color='r')

plt.gca().set_aspect('equal', 'datalim')
plt.title(f'{original_query}')
plt.axis('off')
```

可以看到红色的`X`是我们的原始查询，橙色的`X`是嵌入增强的LLM生成的新查询，绿色的圆圈代表我们实际返回的结果。

#### 4.3 总结

通过本次Expansion with generator answers和Expansion with multiple queries两个例子，使用Chroma进行检索的增强，这对于我们找到有效的信息是非常好的。

<!-- course-full-migration:llm-cookbook:选修-Building and Evaluating-2 -->
## 吴恩达 LLM 课程 · 构建和评估高级 RAG 应用 · 第二章 高级的RAG管道

### 第二章 高级的RAG管道

```python
import utils

import os
import openai
openai.api_key = utils.get_openai_api_key()
```

载入文本数据

```python
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader(
    input_files=["data/人工智能.pdf"]
).load_data()
```

```python
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
```

```python
from llama_index import SimpleDirectoryReader

documents_en = SimpleDirectoryReader(
    input_files=["data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

```python
print(type(documents_en), "\n")
print(len(documents_en), "\n")
print(type(documents_en[0]))
print(documents_en[0])
```

#### 一、基础RAG通道

这里通过将 documents 中各个文档的文本连接成一个字符串，然后创建了一个 Document 实例，该实例代表了整个文档集合。

```python
from llama_index import Document

document = Document(text="\n\n".join([doc.text for doc in documents]))
document_en = Document(text="\n\n".join([doc.text for doc in documents_en]))
```

```python
# 将中文标点符号替换成英文标点符号，方便后续处理
# 如果是英文文档，可以跳过这一步
# 不处理的话，会导致无法正确切分中文句子，会影响后续sentence_window的大小，导致输入长度大于gpt-3.5-turbo的最大限制
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

llm-使用 OpenAI 类创建了一个 GPT-3.5-turbo 模型的实例，并设置了温度参数为 0.1。  
service_context-使用 ServiceContext 类创建了一个服务上下文实例，包含了前面创建的 GPT-3.5-turbo 模型以及指定的嵌入模型。  
index-使用 VectorStoreIndex.from_documents 方法，基于之前创建的文档和服务上下文，创建了一个向量存储索引。

```python
from llama_index import VectorStoreIndex
from llama_index import ServiceContext
from llama_index.llms import OpenAI

llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
service_context = ServiceContext.from_defaults(
    llm=llm, embed_model="local:BAAI/bge-small-zh-v1.5"
)
index = VectorStoreIndex.from_documents([document],
                                        service_context=service_context)
```

```python
# llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
service_context_en = ServiceContext.from_defaults(
    llm=llm, embed_model="local:BAAI/bge-small-en-v1.5"
)
index_en = VectorStoreIndex.from_documents([document_en],
                                        service_context=service_context_en)
```

将之前创建的向量存储索引转换为查询引擎，以便后续进行查询操作。

```python
query_engine = index.as_query_engine()
query_engine_en = index_en.as_query_engine()
```

使用查询引擎执行了一个查询操作，查询给定的问题。

```python
response = query_engine.query(
    "在寻找项目以积累经验时应采取哪些步骤?"
)
print(str(response))
```

```python
response_en = query_engine_en.query(
    "What are steps to take when finding projects to build your experience?"
)
print(str(response_en))
```

#### 二、使用Trulens进行评测

```python
eval_questions = []
with open('data/eval_questions.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        print(item)
        eval_questions.append(item)
```

```python
eval_questions_en = []
with open('data/eval_questions_en.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        print(item)
        eval_questions_en.append(item)
```

加上自定义问题。

```python
# You can try your own question:
new_question = "什么是适合我的人工智能工作?"
eval_questions.append(new_question)
```

```python
eval_questions
```

```python
# You can try your own question:
new_question_en = "What is the right AI job for me?"
eval_questions_en.append(new_question_en)
eval_questions_en
```

通过调用 reset_database() 方法重置 Trulens 数据库。清空之前的记录和反馈数据。

```python
from trulens_eval import Tru
tru = Tru()

tru.reset_database()
```

使用 get_prebuilt_trulens_recorder 函数创建一个 Trulens 记录器 (tru_recorder)，该记录器与给定的查询引擎 (query_engine) 相关联。同时，指定了应用程序的标识为 "Direct Query Engine"。

```python
from utils import get_prebuilt_trulens_recorder

tru_recorder = get_prebuilt_trulens_recorder(query_engine,
                                             app_id="Direct Query Engine")
tru_recorder_en = get_prebuilt_trulens_recorder(query_engine_en,
                                             app_id="Direct Query Engine_en")
```

使用 tru_recorder 记录器开始记录过程，遍历 eval_questions 列表，对每个问题进行查询，并将查询引擎的响应记录下来。

```python
with tru_recorder as recording:
    for question in eval_questions:
        response = query_engine.query(question)
```

```python
with tru_recorder_en as recording_en:
    for question in eval_questions_en:
        response_en = query_engine_en.query(question)
```

获取 Trulens 记录和反馈数据。用于后续分析和评估。

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```

运行 Trulens 仪表板以可视化评估结果。

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```

#### 三、高级的RAG通道

##### 3.1 滑窗句子检索

创建 OpenAI 的 GPT-3.5-turbo 语言模型实例：

```python
from llama_index.llms import OpenAI

llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

使用辅助函数 build_sentence_window_index 创建基于窗口的句子索引：

```python
from utils import build_sentence_window_index

sentence_index = build_sentence_window_index(
    document,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="sentence_index"
)
```

```python
sentence_index_en = build_sentence_window_index(
    document_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="sentence_index_en"
)
```

使用辅助函数 get_sentence_window_query_engine 获取基于句子窗口的查询引擎：

```python
from utils import get_sentence_window_query_engine

sentence_window_engine = get_sentence_window_query_engine(sentence_index)
```

```python
sentence_window_engine_en = get_sentence_window_query_engine(sentence_index_en)
```

对一个特定的问题进行查询并打印结果：

```python
window_response = sentence_window_engine.query(
    "如何开始人工智能个人项目?"
)
str(window_response)
```

```python
window_response_en = sentence_window_engine_en.query(
    "how do I get started on a personal project in AI?"
)
str(window_response_en)
```

重置 Trulens 数据库，  
使用 Trulens 记录器对基于窗口的句子索引进行评估，记录查询结果：

```python
tru.reset_database()

tru_recorder_sentence_window = get_prebuilt_trulens_recorder(
    sentence_window_engine,
    app_id = "Sentence Window Query Engine"
)
```

```python
tru_recorder_sentence_window_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_en,
    app_id = "Sentence Window Query Engine_en"
)
```

```python
for question in eval_questions:
    with tru_recorder_sentence_window as recording:
        response = sentence_window_engine.query(question)
        print(question)
        print(str(response))
```

```python
for question in eval_questions_en:
    with tru_recorder_sentence_window_en as recording:
        response = sentence_window_engine.query(question)
        print(question)
        print(str(response))
```

获取性能评估的排行榜：

```python
tru.get_leaderboard(app_ids=[])
```

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```

##### 3.2 自动合并检索

```python
from utils import build_automerging_index

automerging_index = build_automerging_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index"
)
```

```python
automerging_index_en = build_automerging_index(
    documents_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_en"
)
```

```python
from utils import get_automerging_query_engine

automerging_query_engine = get_automerging_query_engine(
    automerging_index,
)
```

```python
automerging_query_engine_en = get_automerging_query_engine(
    automerging_index_en,
)
```

```python
auto_merging_response = automerging_query_engine.query(
    "如何开始人工智能个人项目?"
)

print(str(auto_merging_response))
```

```python
auto_merging_response_en = automerging_query_engine_en.query(
    "how do I get started on a personal project in AI?"
)
print(str(auto_merging_response_en))
```

```python
tru.reset_database()

tru_recorder_automerging = get_prebuilt_trulens_recorder(automerging_query_engine,
                                                         app_id="Automerging Query Engine")
```

```python
tru_recorder_automerging_en = get_prebuilt_trulens_recorder(automerging_query_engine_en,
                                                         app_id="Automerging Query Engine_en")
```

```python
for question in eval_questions:
    with tru_recorder_automerging as recording:
        response = automerging_query_engine.query(question)
        print(question)
        print(response)
```

```python
for question in eval_questions_en:
    with tru_recorder_automerging_en as recording:
        response = automerging_query_engine_en.query(question)
        print(question)
        print(response)
```

```python
tru.get_leaderboard(app_ids=[])
```

```python
# launches on http://localhost:8501/
tru.run_dashboard()
```

<!-- course-full-migration:llm-cookbook:选修-Building and Evaluating-3 -->
## 吴恩达 LLM 课程 · 构建和评估高级 RAG 应用 · 第三章 RAG应用评估指标

### 第三章 RAG应用评估指标

#### 一、介绍
本章节主要内容为评估 RAG 应用中常用的三个指标，分别为：
1. Answer relevance：评估RAG系统的输出是否与问题相关；
2. Context relevance：评估RAG系统召回的上下文是否与问题相关；
3. Groundness: 评估RAG系统的输出是否基于召回的上下文；

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_traid.jpg" width="500">

首先需要安装本课程中需要的评估框架，如果已经安装就可以跳过这一步骤。

```python
# requirements
# pip install trulens_eval
```

在这里，为了美观和方便展示，我们设置输出忽略警告信息。

```python
# 忽略警告，避免警告影响输出结果
import warnings
warnings.filterwarnings('ignore')
```

接下来，导入该课程需要的工具包utils，然后设置openai的API密钥。
有三种方式设置API密钥：
1. 在环境变量中设置`OPENAI_API_KEY`，然后使用utils直接获取；
2. 显式设置api_key，直接赋值给openai.api_key；
3. 如果没有openai的密钥的话，也可以选择使用第三方服务，修改openai.api_base即可；

```python
import utils
# 导入自定义的工具包

import os
import openai
# openai.api_key = utils.get_openai_api_key()
# 设置OpenAI的API密钥，从环境变量中获取

# openai.api_key = "" 
# 或者这里填入你的OpenAI API密钥

# openai.api_key = "sk- "  
# openai.api_base = " "
# 或者自定义API密钥和API基础地址，可适用第三方API服务
```

接来下，开始教程的设置环节。
首先需要重置数据库，这会在之后用于存储问题、召回结果和回答，方便管理和评估。

```python
# 导入Tru类
from trulens_eval import Tru

# 实例化Tru类
tru = Tru()

# 重置数据库
# 数据库之后会用来存储问题、中间召回结果、答案以及评估结果
tru.reset_database()
```

接下来，导入读取pdf所需要的SimpleDirectoryReader，读取指定文件夹下的pdf文件。
需要注意的是，默认的参数适合读取英文文档，如果文档为中文，需要在后续将全角字符转换为半角字符。

```python
# 设置Llama Index reader
from llama_index import SimpleDirectoryReader

# 从一个文件夹中读取PDF文档，然后加载到document对象中
# 使用的文档为“人工智能”词条的维基百科页面
documents = SimpleDirectoryReader(
    input_files=["./data/人工智能.pdf"]
).load_data()

documents_en = SimpleDirectoryReader(
    input_files=["./data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

为了方面起见，将读取的pdf文档加载到同一个document对象中，用`"\n\n"`隔开；

```python
from llama_index import Document

# 将documents中的内容合并成一个大文档，而不是每一页都是一个文档
document = Document(text="\n\n".\
                    join([doc.text for doc in documents]))

document_en = Document(text="\n\n".\
                    join([doc.text for doc in documents_en]))
```

```python
# 将中文标点符号替换成英文标点符号，方便后续处理
# 如果是英文文档，可以跳过这一步
# 不处理的话，会导致无法正确切分中文句子，会影响后续sentence_window的大小，导致输入长度大于gpt-3.5-turbo的最大限制
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

设置index存储，首先设置用来评估的大模型为gpt-3.5-turbo，需要注意的是这里使用的版本的上下文窗口为4096，因此需要注意输入的长度。
然后设置embedding模型，我们选择了BAAI/bge-small-zh-v1.5，这里可以根据场景的需要和计算资源的trade off选择模型的大小和语种。

```python
# 设置sentence_index
from utils import build_sentence_window_index

from llama_index.llms import OpenAI

# 设置使用的大模型
# "gpt-3.5-turbo"是模型的名称
# temperature是温度，用来控制文本生成过程中的多样性
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)

# 设置embedding模型
# 这里是在本地使用BAAI/bge-small-zh-v1.5
# document的所有的内容会索引到sentence index对象中
# 国内使用可以切换huggingface镜像站
sentence_index = build_sentence_window_index(
    document,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="sentence_index"
)

sentence_index_en = build_sentence_window_index(
    document_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="sentence_index_en"
)
```

使用工具包中封装好的函数，基于上一步建立好的索引，返回用于之后检索的引擎。

```python
from utils import get_sentence_window_query_engine

# 根据sentence_index对象创建一个搜索引擎
# 之后会被用于在RAG应用中进行召回
sentence_window_engine = \
get_sentence_window_query_engine(sentence_index)
```

```python
sentence_window_engine_en = \
get_sentence_window_query_engine(sentence_index_en)
```

这里我们先测试单个问题来debug，看一下输出是什么。

```python
output = sentence_window_engine.query(
    "AI的核心问题和长远目标是什么？")
```

```python
output_en = sentence_window_engine_en.query(
    "How do you create your AI portfolio?")
# 示例：使用搜索引擎进行召回
```

```python
# 在实际开发中，可以通过查看metadata进行debug
output.metadata
```

```python
output_en.metadata
```

#### 二、 Feedback functions
feedback function是一个衡量RAG系统的问题、上下文、答案三者之间关系的函数。在RAG系统中，feedback function通常是一个评估模型的指标，用于评估RAG系统的各个方面的性能。具体来说，在本教程中，主要为，answer relevance、context relevance、groundness三个指标。

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_feedback.jpg" width="500">

```python
import nest_asyncio

# 保证后续可以使用streamlit进行评估结果管理和可视化
nest_asyncio.apply()
```

```python
from trulens_eval import OpenAI as fOpenAI

# 初始化OpenAI gpt-3.5-turbo模型作为provider
# provider之后会用来辅助评估RAG应用的各个指标：answer relevance, context relevance, groundedness.
provider = fOpenAI()
```

##### 2.1、 Answer Relevance
answer relevance用来评估RAG系统的输出是否与问题相关。

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_answer_rele.jpg" width="500">

answer relevance的feedback function的结构为：

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_structure_answer.jpg" width="500">

这里使用封装好的Feedback函数即可，我们需要做的是：指定评估的方式，指定名称，以及评估的对象。

```python
from trulens_eval import Feedback

# 这里为answer relevance设置feedback
# 使用provider.relevance_with_cot_reasons作为评估函数，即，通过调用LLM使用chain of thought的方式进行评估
# on_input_output()表示在输入和输出上进行评估
f_qa_relevance = Feedback(
    provider.relevance_with_cot_reasons,
    name="Answer Relevance"
).on_input_output()
```

##### 2.2、 Context Relevance
context relevance用来评估RAG系统召回的上下文是否与问题相关。

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_context_rele.jpg" width=500>

其feedback function的结构为：

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_structure_context.jpg" width=500>

```python
from trulens_eval import TruLlama

# 选择召回的上下文
context_selection = TruLlama.select_source_nodes().node.text
```

这里的设置和上一步类似，只需要修改评估的对象即可。
也可以选择修改评估的方式，进行对比。

```python
import numpy as np

# 使用provider.qs_relevance作为评估函数
# on_input()表示在输入上进行评估
# on(context_selection)表示在context_selection上进行评估
# aggregate(np.mean)表示使用np.mean作为聚合函数
# 这里实际的意思是：对于context_selection中的每个句子，都会进行评估，然后取平均值作为最终的评估结果
f_qs_relevance = (
    Feedback(provider.qs_relevance,
             name="Context Relevance")
    .on_input()
    .on(context_selection)
    .aggregate(np.mean)
)
```

```python
import numpy as np

# 同上，对于context_selection中的每个句子进行评估，取平均值作为评估结果
f_qs_relevance = (
    Feedback(provider.qs_relevance_with_cot_reasons,
             name="Context Relevance")
    .on_input()
    .on(context_selection)
    .aggregate(np.mean)
)
```

##### 2.3、 Groundedness

```python
from trulens_eval.feedback import Groundedness

grounded = Groundedness(groundedness_provider=provider)
```

最后是groundedness，用来评估RAG系统的输出是否基于召回的上下文。
设置和之前的类似。

```python
# groundedness的评估，解释同answer relevance和context relevance
f_groundedness = (
    Feedback(grounded.groundedness_measure_with_cot_reasons,
             name="Groundedness"
            )
    .on(context_selection)
    .on_output()
    .aggregate(grounded.grounded_statements_aggregator)
)
```

#### 三、Evaluation of the RAG application

在RAG系统的评估中，feedback function可以通过多种方式实现。
使用人工打分的方法可以获得最准确的评估结果，但是这种方法成本较高，因此在实际应用中，通常使用自动评估的方法。
在本教程中，使用gpt-3.5-turbo来对RAG系统进行评估。
这种方法的好处是，可以快速、低成本地对RAG系统进行评估，但是其评估结果可能不如人工打分准确。

<img src="/img/llm-cookbook/images/选修-Building and Evaluating Advanced RAG Applications/ch03_bench.jpg" width="500">

下面是整个RAG系统的评估流程的实现。

```python
from trulens_eval import TruLlama
from trulens_eval import FeedbackMode

# 实例化TruLlama类，用来记录评估结果
# sentence_window_engine是之前创建的搜索引擎
# app_id是应用的ID，用来标识应用
tru_recorder = TruLlama(
    sentence_window_engine,
    app_id="App_1",
    feedbacks=[
        f_qa_relevance,
        f_qs_relevance,
        f_groundedness
    ]
)

tru_recorder_en = TruLlama(
    sentence_window_engine_en,
    app_id="App_2",
    feedbacks=[
        f_qa_relevance,
        f_qs_relevance,
        f_groundedness
    ]
)
```

读取用来评估的问题，这里为了节约时间并降低调用API的成本，我们只设置了6个问题。
在实际场景中，可以手写或通过prompt seed的方法生成更多的问题，覆盖更多的场景。

```python
eval_questions = []
# 读取评估问题，在./data/eval_questions.txt下，可以自定义
with open('./data/eval_questions.txt', 'r') as file:
    for line in file:
        item = line.strip()
        eval_questions.append(item)
```

```python
eval_questions_en = []
with open('./data/eval_questions_en.txt', 'r') as file:
    for line in file:
        item = line.strip()
        eval_questions_en.append(item)
```

```python
eval_questions
```

```python
eval_questions_en
```

```python
eval_questions.append("如何在人工智能领域获得成功？")
```

```python
eval_questions
```

接下来开始评估，请求RAG系统的输出，然后使用feedback function对输出进行评估。

```python
# 对于每个评估问题，进行评估，并记录结果
# 注意：该过程可能会比较耗时，请耐心等待
for question in eval_questions:
    with tru_recorder as recording:
        sentence_window_engine.query(question)
```

```python
for question in eval_questions_en:
    with tru_recorder_en as recording:
        sentence_window_engine_en.query(question)
```

之后，需要进行编解码，将评估结果转换为中文可读的形式，方便分析。

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])

# 将记录中的unicode转换成中文，方便查看
def decode_unicode(s):
    return s.encode('ascii').decode('unicode-escape')

records['input'] = records['input'].apply(decode_unicode)
records['output'] = records['output'].apply(decode_unicode)

records.head()
```

```python
import pandas as pd

# 展示评估结果
pd.set_option("display.max_colwidth", None)
display(records[["input", "output"] + feedback])
```

```python
# 获取leaderboard
tru.get_leaderboard(app_ids=[])
```

```python
# 运行dashboard
# 注意：请检查端口是否被占用，如果被占用，请修改端口号
tru.run_dashboard()
```

<!-- course-full-migration:llm-cookbook:选修-Building and Evaluating-4 -->
## 吴恩达 LLM 课程 · 构建和评估高级 RAG 应用 · 第四章 句子滑窗检索

### 第四章 句子滑窗检索

```python
import warnings
warnings.filterwarnings('ignore')
```

```python
import utils

import os
import openai
openai.api_key = utils.get_openai_api_key()
```

读取数据库

```python
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader(
    input_files=["data/人工智能.pdf"]
).load_data()
```

```python
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
```

```python
from llama_index import SimpleDirectoryReader

documents_en = SimpleDirectoryReader(
    input_files=["data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

```python
print(type(documents_en), "\n")
print(len(documents_en), "\n")
print(type(documents_en[0]))
print(documents_en[0])
```

这里通过将 documents 中各个文档的文本连接成一个字符串，然后创建了一个 Document 实例，该实例代表了整个文档集合。

```python
from llama_index import Document

document = Document(text="\n\n".join([doc.text for doc in documents]))
document_en = Document(text="\n\n".join([doc.text for doc in documents_en]))
```

```python
# 将中文标点符号替换成英文标点符号，方便后续处理
# 如果是英文文档，可以跳过这一步
# 不处理的话，会导致无法正确切分中文句子，会影响后续sentence_window的大小，导致输入长度大于gpt-3.5-turbo的最大限制
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

#### 一、句子滑窗检索设置

创建了一个名为 node_parser 的解析器对象，指定了窗口大小为3，原始文本元数据键被设置为``original_text``。这样创建的解析器可以用于从文本中提取节点

```python
from llama_index.node_parser import SentenceWindowNodeParser

# create the sentence window node parser w/ default settings
node_parser = SentenceWindowNodeParser.from_defaults(
    window_size=3,
    window_metadata_key="window",
    original_text_metadata_key="original_text",
)
```

定义一个中文文本字符串  
使用 node_parser 的 get_nodes_from_documents 方法从提供的文本中提取节点。

```python
text = "你好. 你怎么样? 我很好!  "

nodes = node_parser.get_nodes_from_documents([Document(text=text)])
```

```python
text_en = "hello. how are you? I am fine!  "

nodes_en = node_parser.get_nodes_from_documents([Document(text=text_en)])
```

每个单独的词

```python
print([x.text for x in nodes])
print([x.text for x in nodes_en])
```

原整句

```python
print(nodes[1].metadata["window"])
print(nodes_en[1].metadata["window"])
```

```python
text = "你好. 吧台. 猫狗. 老鼠"
text_en2 = 'hello. bar. cat. dog. mouse.'

nodes = node_parser.get_nodes_from_documents([Document(text=text)])
nodes_en2 = node_parser.get_nodes_from_documents([Document(text=text_en2)])
```

```python
print([x.text for x in nodes])
print([x.text for x in nodes_en])
```

```python
print(nodes[0].metadata["window"])
print(nodes_en2[0].metadata["window"])
```

##### 2.1 创建索引

使用 `OpenAI` 的 `GPT-3.5-turbo` 模型创建了一个语言模型的实例，设置了温度参数为0.1。

```python
from llama_index.llms import OpenAI

llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

使用 `ServiceContext.from_defaults` 方法创建了一个 `ServiceContext` 对象，该对象包含了用于索引构建的服务相关的上下文信息，包括语言模型、嵌入模型以及节点解析器。

```python
from llama_index import ServiceContext

sentence_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    node_parser=node_parser,
)

sentence_context_en = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    node_parser=node_parser,
)
```

使用 `VectorStoreIndex.from_documents` 方法创建了一个 `VectorStoreIndex` 对象，该对象用于存储和检索与文档相关的向量信息。

```python
from llama_index import VectorStoreIndex

sentence_index = VectorStoreIndex.from_documents(
    [document], service_context=sentence_context
)

from llama_index import VectorStoreIndex

sentence_index_en = VectorStoreIndex.from_documents(
    [document_en], service_context=sentence_context_en
)
```

将创建的索引持久化到指定目录`（"./sentence_index"）`。这样做可以在之后的运行中重新加载索引，而不必重新构建。

```python
sentence_index.storage_context.persist(persist_dir="./sentence_index")
sentence_index_en.storage_context.persist(persist_dir="./sentence_index_en")
```

检查索引文件是否存在，如果不存在则重新构建,如果存在，它将使用 `load_index_from_storage` 方法从已有的索引文件中加载索引，而不是重新构建。

```python
# This block of code is optional to check
# if an index file exist, then it will load it
# if not, it will rebuild it

import os
from llama_index import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index import load_index_from_storage

if not os.path.exists("./sentence_index"):
    sentence_index = VectorStoreIndex.from_documents(
        [document], service_context=sentence_context
    )

    sentence_index.storage_context.persist(persist_dir="./sentence_index")
else:
    sentence_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./sentence_index"),
        service_context=sentence_context
    )

if not os.path.exists("./sentence_index_en"):
    sentence_index_en = VectorStoreIndex.from_documents(
        [document_en], service_context=sentence_context_en
    )

    sentence_index_en.storage_context.persist(persist_dir="./sentence_index_en")
else:
    sentence_index_en = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./sentence_index_en"),
        service_context=sentence_context_en
    )
```

##### 2.2 创建后处理

使用 `MetadataReplacementPostProcessor` 类创建了一个后处理器实例，设置了目标元数据键为 `window`。该后处理器的作用是替换目标元数据键的内容。

```python
from llama_index.indices.postprocessor import MetadataReplacementPostProcessor

postproc = MetadataReplacementPostProcessor(
    target_metadata_key="window"
)
```

使用 `NodeWithScore` 类，将原始节点列表中的每个节点与一个分数关联，形成带分数的节点列表。  
使用 `deepcopy` 函数创建了原始节点列表的深度拷贝，以便后续比较。

```python
from llama_index.schema import NodeWithScore
from copy import deepcopy

scored_nodes = [NodeWithScore(node=x, score=1.0) for x in nodes]
nodes_old = [deepcopy(n) for n in nodes]

scored_nodes_en = [NodeWithScore(node=x, score=1.0) for x in nodes_en2]
nodes_old_en = [deepcopy(n) for n in nodes_en2]
```

```python
print(nodes_old[1].text)
print(nodes_old_en[1].text)
```

使用后处理器的 `postprocess_nodes` 方法，替换了带分数的节点列表中目标元数据键的内容。

```python
replaced_nodes = postproc.postprocess_nodes(scored_nodes)
replaced_nodes_en = postproc.postprocess_nodes(scored_nodes_en)
```

```python
print(replaced_nodes[1].text)
print(replaced_nodes_en[1].text)
```

##### 2.3 增设重新排序块

使用 `SentenceTransformerRerank` 类创建了一个后处理器实例，设置了参数 `top_n` 为 2，以及使用的模型为 "BAAI/bge-reranker-base"。

```python
from llama_index.indices.postprocessor import SentenceTransformerRerank

# BAAI/bge-reranker-base
# link: https://huggingface.co/BAAI/bge-reranker-base
rerank = SentenceTransformerRerank(
    top_n=2, model="BAAI/bge-reranker-base"
)
```

创建了一个包含查询文本的 `QueryBundle` 对象，该查询文本为 "我想要只狗."。  
创建了一个包含两个带分数的节点的列表，这些节点分别表示包含 "这是只猫" 和 "这是只狗" 文本的文本节点，分数分别为 0.6 和 0.4。

```python
from llama_index import QueryBundle
from llama_index.schema import TextNode, NodeWithScore

query = QueryBundle("我想要只狗.")

scored_nodes = [
    NodeWithScore(node=TextNode(text="这是只猫"), score=0.6),
    NodeWithScore(node=TextNode(text="这是只狗"), score=0.4),
]
```

```python
from llama_index import QueryBundle
from llama_index.schema import TextNode, NodeWithScore

query_en = QueryBundle("I want a dog.")

scored_nodes_en = [
    NodeWithScore(node=TextNode(text="This is a cat"), score=0.6),
    NodeWithScore(node=TextNode(text="This is a dog"), score=0.4),
]
```

使用 `SentenceTransformerRerank` 类的 `postprocess_nodes` 方法，对带分数的节点列表进行重新排名，考虑到查询文本。重新排名的节点将基于预训练的句子转换模型。

```python
reranked_nodes = rerank.postprocess_nodes(
    scored_nodes, query_bundle=query
)

reranked_nodes_en = rerank.postprocess_nodes(
    scored_nodes_en, query_bundle=query_en
)
```

输出了重新排名后的节点列表中的文本和分数。这里展示了句子转换模型对节点重新排名的效果。

```python
print([(x.text, x.score) for x in reranked_nodes])
print([(x.text, x.score) for x in reranked_nodes_en])
```

##### 2.4 运行索引引擎

使用 `as_query_engine` 方法将 `sentence_index` 转换为查询引擎对象 `sentence_window_engine`。  
在这里，设置了相似性`（similarity）`的 `top k` 为 6，并传入了 `node_postprocessors` 参数，其中包含了之前创建的 `postproc` 和 `rerank` 后处理器。

```python
sentence_window_engine = sentence_index.as_query_engine(
    similarity_top_k=6, node_postprocessors=[postproc, rerank]
)

sentence_window_engine_en = sentence_index_en.as_query_engine(
    similarity_top_k=6, node_postprocessors=[postproc, rerank]
)
```

使用查询引擎的 `query` 方法执行了一个查询，查询的内容是 "在人工智能领域建功立业的关键是什么?"。查询引擎将使用之前设置的后处理器进行节点后处理。

```python
window_response = sentence_window_engine.query(
    "在人工智能领域建功立业的关键是什么?"
)
```

```python
window_response_en = sentence_window_engine_en.query(
    "What are the keys to building a career in AI?"
)
```

使用 `LLAMA` 框架提供的 `display_response` 函数展示了查询的响应结果。这通常包括与查询匹配的一组节点，以及它们的文本、分数等信息。  
这种方式可以在`Notebook`环境中更好地可视化和理解查询的结果。

```python
from llama_index.response.notebook_utils import display_response

display_response(window_response)
```

```python
from llama_index.response.notebook_utils import display_response

display_response(window_response_en)
```

#### 二、合并上述操作

`documents`: 要构建索引的文档列表。  
`llm`: OpenAI 语言模型实例。  
`embed_model`: 嵌入模型的名称或路径。  
`sentence_window_size`: 句子窗口的大小。  
`save_dir`: 持久化索引的目录。  
  
创建一个句子窗口的节点解析器（node_parser）。  
创建一个包含语言模型和节点解析器等上下文信息的 ServiceContext。  
如果指定的目录中不存在索引，则创建一个基于提供的文档的 VectorStoreIndex 并将其持久化到指定目录。  
如果目录中已存在索引文件，则从文件中加载索引。  
返回构建的句子窗口索引。

```python
import os
from llama_index import ServiceContext, VectorStoreIndex, StorageContext
from llama_index.node_parser import SentenceWindowNodeParser
from llama_index.indices.postprocessor import MetadataReplacementPostProcessor
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index import load_index_from_storage

def build_sentence_window_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    sentence_window_size=3,
    save_dir="sentence_index",
):
    # create the sentence window node parser w/ default settings
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=sentence_window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser,
    )
    if not os.path.exists(save_dir):
        sentence_index = VectorStoreIndex.from_documents(
            documents, service_context=sentence_context
        )
        sentence_index.storage_context.persist(persist_dir=save_dir)
    else:
        sentence_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=sentence_context,
        )

    return sentence_index

def build_sentence_window_index_en(
    documents_en,
    llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    sentence_window_size=3,
    save_dir="sentence_index_en",
):
    # create the sentence window node parser w/ default settings
    node_parser = SentenceWindowNodeParser.from_defaults(
        window_size=sentence_window_size,
        window_metadata_key="window",
        original_text_metadata_key="original_text",
    )
    sentence_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
        node_parser=node_parser,
    )
    if not os.path.exists(save_dir):
        sentence_index_en = VectorStoreIndex.from_documents(
            documents_en, service_context=sentence_context
        )
        sentence_index_en.storage_context.persist(persist_dir=save_dir)
    else:
        sentence_index_en = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=sentence_context,
        )

    return sentence_index_en
```

`sentence_index`: 已构建的句子窗口索引。  
`similarity_top_k`: 相似性查询的 top k。  
`rerank_top_n`: 重新排名的 top n。  
  
定义了两个后处理器：`postproc` 用于替换元数据键，`rerank` 用于使用句子转换模型重新排名节点。  
创建一个查询引擎 `sentence_window_engine`，将句子窗口索引转换为查询引擎，并使用定义的后处理器。  
返回构建的查询引擎。

```python
def get_sentence_window_query_engine(
    sentence_index, similarity_top_k=6, rerank_top_n=2
):
    # define postprocessors
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )

    sentence_window_engine = sentence_index.as_query_engine(
        similarity_top_k=similarity_top_k, node_postprocessors=[postproc, rerank]
    )
    return sentence_window_engine

def get_sentence_window_query_engine_en(
    sentence_index_en, similarity_top_k=6, rerank_top_n=2
):
    # define postprocessors
    postproc = MetadataReplacementPostProcessor(target_metadata_key="window")
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )

    sentence_window_engine_en = sentence_index_en.as_query_engine(
        similarity_top_k=similarity_top_k, node_postprocessors=[postproc, rerank]
    )
    return sentence_window_engine_en
```

调用之前定义的 `build_sentence_window_index` 函数，传入文档列表、语言模型实例和保存目录，以构建句子窗口索引。

```python
from llama_index.llms import OpenAI

index = build_sentence_window_index(
    [document],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./sentence_index",
)

index_en = build_sentence_window_index_en(
    [document_en],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./sentence_index_en",
)
```

调用之前定义的 `get_sentence_window_query_engine` 函数，传入构建的句子窗口索引和相似性 `top k`，以获取句子窗口的查询引擎。  
在这里，`similarity_top_k` 设置为 6。

```python
query_engine = get_sentence_window_query_engine(index, similarity_top_k=6)
query_engine_en = get_sentence_window_query_engine(index_en, similarity_top_k=6)
```

#### 三、TruLens评测

从名为 'generated_questions.text' 的文件中读取生成的问题，将其存储在 `eval_questions` 列表中。

```python
eval_questions = []
with open('data/generated_questions.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        eval_questions.append(item)

eval_questions_en = []
with open('data/generated_questions_en.txt', 'r') as file:
    for line in file:
        # Remove newline character and convert to integer
        item = line.strip()
        eval_questions.append(item)
```

定义了一个函数 `run_evals`，该函数接受生成的问题列表、`TruLens` 记录器和查询引擎作为参数。对于每个问题，使用 `TruLens` 记录器开始记录，然后使用查询引擎执行查询。

```python
from trulens_eval import Tru

def run_evals(eval_questions, tru_recorder, query_engine):
    for question in eval_questions:
        with tru_recorder as recording:
            response = query_engine.query(question)

def run_evals_en(eval_questions_en, tru_recorder, query_engine):
    for question in eval_questions_en:
        with tru_recorder as recording:
            response = query_engine.query(question)
```

使用 Tru 类的 `reset_database` 方法重置 `TruLens` 数据库。

```python
from utils import get_prebuilt_trulens_recorder

from trulens_eval import Tru

tru = Tru()

tru.reset_database()
```

##### 3.1 滑窗尺寸设置为1

调用之前定义的函数 `build_sentence_window_index` 和 `get_sentence_window_query_engine`, 分别构建了句子窗口索引和查询引擎。这里设置了窗口大小为 1，并指定了保存目录为 "sentence_index_1"。

```python
sentence_index_1 = build_sentence_window_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=1,
    save_dir="sentence_index_1",
)
sentence_window_engine_1 = get_sentence_window_query_engine(
    sentence_index_1
)
tru_recorder_1 = get_prebuilt_trulens_recorder(
    sentence_window_engine_1,
    app_id='sentence window engine 1'
)
```

```python
sentence_index_1_en = build_sentence_window_index_en(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=1,
    save_dir="sentence_index_1_en",
)
sentence_window_engine_1_en = get_sentence_window_query_engine(
    sentence_index_1_en
)
tru_recorder_1_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_1_en,
    app_id='sentence window engine 1_en'
)
```

调用之前定义的评估函数 `run_evals`，传入生成的问题列表、`TruLens` 记录器 `tru_recorder_1` 和构建的查询引擎 `sentence_window_engine_1`，运行评估任务。

```python
run_evals(eval_questions, tru_recorder_1, sentence_window_engine_1)
run_evals(eval_questions_en, tru_recorder_1, sentence_window_engine_1_en)
```

```python
tru_recorder_1 = get_prebuilt_trulens_recorder(
    sentence_window_engine_1,
    app_id='sentence window engine 1'
)

tru_recorder_1_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_1_en,
    app_id='sentence window engine 1_en'
)
```

查看结果

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```

##### 3.2 滑窗尺寸设为3

调用之前定义的函数，构建了句子窗口索引、查询引擎和 `TruLens` 记录器。这里设置了窗口大小为 3，并指定了保存目录为 "sentence_index_3"。

```python
sentence_index_3 = build_sentence_window_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=3,
    save_dir="sentence_index_3",
)
sentence_window_engine_3 = get_sentence_window_query_engine(
    sentence_index_3
)

tru_recorder_3 = get_prebuilt_trulens_recorder(
    sentence_window_engine_3,
    app_id='sentence window engine 3'
)
```

```python
sentence_index_3_en = build_sentence_window_index_en(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",  # "local:BAAI/bge-small-en-v1.5" for english
    sentence_window_size=3,
    save_dir="sentence_index_3_en",
)
sentence_window_engine_3_en = get_sentence_window_query_engine(
    sentence_index_3_en
)

tru_recorder_3_en = get_prebuilt_trulens_recorder(
    sentence_window_engine_3_en,
    app_id='sentence window engine 3_en'
)
```

调用 `run_evals` 函数，传入生成的问题列表 `eval_questions`、`TruLens` 记录器 `tru_recorder_3` 和构建的查询引擎 `sentence_window_engine_3`，运行评估任务。

```python
run_evals(eval_questions, tru_recorder_3, sentence_window_engine_3)
run_evals(eval_questions_en, tru_recorder_3_en, sentence_window_engine_3_en)
```

```python
records, feedback = tru.get_records_and_feedback(app_ids=[])
```

```python
records.head()
```

<!-- course-full-migration:llm-cookbook:选修-Building and Evaluating-5 -->
## 吴恩达 LLM 课程 · 构建和评估高级 RAG 应用 · 第五章 自动合并检索

### 第五章 自动合并检索

在本课程中，我们将探索一种高级的检索聚合（RAG）技术——自动合并检索。这种方法解决了使用传统RAG时遇到的一个关键问题：当检索信息块以填充语言模型（LLM）上下文时，如果这些块过于碎片化，将会影响上下文的连贯性，特别是当这些块的大小较小时。为了克服这一挑战，我们将采用一种自动合并启发式方法，该方法通过将较小的信息块合并到更大的父块中，从而保证了上下文的连贯性。接下来，我们将详细介绍如何实现这一技术，并通过实际案例来演示其应用。

首先，我们需要准备环境和导入必要的库。请注意，为了避免不必要的警告信息干扰我们的操作，我们将使用warnings库来忽略它们。

```python
import warnings
warnings.filterwarnings('ignore')
```

接下来，我们将导入一些工具函数，设置OpenAI的API密钥，并准备我们的文档。这些文档将作为我们的检索源。

```python
import utils

import os
import openai
# 通过utils获取OpenAI API密钥并设置
openai.api_key = utils.get_openai_api_key()

# 或者这里填入你的OpenAI API密钥
# openai.api_key = "" 

# 或者自定义API密钥和API基础地址，可适用第三方API服务
# openai.api_key = "sk- "  
# openai.api_base = " "
```

我们将使用 `llama_index` 库来读取和处理文档。在这个例子中，我们将加载一个PDF文件，但鼓励大家尝试使用自己的文档。

```python
from llama_index import SimpleDirectoryReader

documents = SimpleDirectoryReader(
    input_files=["./data/人工智能.pdf"]
).load_data()
```

```python
documents_en = SimpleDirectoryReader(
    input_files=["./data/eBook-How-to-Build-a-Career-in-AI.pdf"]
).load_data()
```

为了验证我们的文档已经被正确加载，让我们打印出文档的类型、数量以及第一个文档的内容。

```python
print(type(documents), "\n")
print(len(documents), "\n")
print(type(documents[0]))
print(documents[0])
```

```python
print(type(documents_en), "\n")
print(len(documents_en), "\n")
print(type(documents_en[0]))
print(documents_en[0])
```

#### 一、自动合并检索的设置

我们将所有文档合并成一个大的文档对象，以便进行自动合并检索。

```python
from llama_index import Document

# 将所有文档文本合并成一个大文档
document = Document(text="\n\n".join([doc.text for doc in documents]))
```

```python
document_en = Document(text="\n\n".join([doc.text for doc in documents_en]))
```

```python
# 将中文标点符号替换成英文标点符号，方便后续处理
# 如果是英文文档，可以跳过这一步
# 不处理的话，会导致无法正确切分中文句子，会影响后续sentence_window的大小，导致输入长度大于gpt-3.5-turbo的最大限制
document.text=document.text.replace('。','. ')
document.text=document.text.replace('！','! ')
document.text=document.text.replace('？','? ')
```

现在，我们将创建一个层次结构节点解析器。这个解析器将帮助我们根据文档内容创建一个层次结构，以便于后续的自动合并操作。

```python
from llama_index.node_parser import HierarchicalNodeParser

# 使用默认设置创建层次结构节点解析器
node_parser = HierarchicalNodeParser.from_defaults(
    chunk_sizes=[2048, 512, 128]
)
```

通过节点解析器，我们得到了文档中的所有节点。

```python
# 从文档中获取节点
nodes = node_parser.get_nodes_from_documents([document])
```

```python
nodes_en = node_parser.get_nodes_from_documents([document_en])
```

为了展示如何具体操作，我们将取出一些叶节点并查看它们的内容。叶节点是层次结构中最小的块，它们将直接参与到后续的合并过程中。

```python
from llama_index.node_parser import get_leaf_nodes

# 获取叶节点并打印其中一个的文本作为示例
leaf_nodes = get_leaf_nodes(nodes)
print(leaf_nodes[30].text)
```

```python
leaf_nodes_en = get_leaf_nodes(nodes_en)
print(leaf_nodes_en[30].text)
```

我们也可以查看这些叶节点的父节点。父节点包含了它的所有子节点的内容，这对于我们理解自动合并的过程非常重要。

```python
# 根据ID获取节点，并打印一个叶节点的父节点文本作为示例
nodes_by_id = {node.node_id: node for node in nodes}

parent_node = nodes_by_id[leaf_nodes[30].parent_node.node_id]
print(parent_node.text)
```

```python
nodes_by_id_en = {node.node_id: node for node in nodes_en}

parent_node_en = nodes_by_id_en[leaf_nodes_en[30].parent_node.node_id]
print(parent_node_en.text)
```

##### 1.1、构建索引

我们将构建索引并定义检索器，以便运行查询引擎并评估自动合并检索的效果。

继续构建我们的自动合并检索系统，我们需要使用 OpenAI 的语言模型和一些自定义组件来构建索引，这些组件将支持我们的自动合并逻辑。

首先，我们将初始化一个 OpenAI 的语言模型，这里我们选择使用 GPT-3.5 Turbo ，这是一个强大的模型，适用于各种NLP任务。

```python
from llama_index.llms import OpenAI

# 使用OpenAI的GPT-3.5 Turbo模型
llm = OpenAI(model="gpt-3.5-turbo", temperature=0.1)
```

接下来，我们将创建一个服务上下文对象。这个对象将包含我们所需的所有服务，例如嵌入模型和节点解析器，以便我们的系统能够正确地执行自动合并检索。

```python
from llama_index import ServiceContext

# 创建服务上下文，包括LLM模型和节点解析器
auto_merging_context = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    node_parser=node_parser,
)
```

```python
# 英文 embeding 模型
auto_merging_context_en = ServiceContext.from_defaults(
    llm=llm,
    embed_model="local:BAAI/bge-small-en-v1.5",
    node_parser=node_parser,
)
```

现在，我们需要将我们的文档节点存储在一个索引中。这个索引将支持快速检索操作，并允许我们根据需要动态合并文档节点。

```python
from llama_index import VectorStoreIndex, StorageContext

# 创建存储上下文并添加文档节点
storage_context = StorageContext.from_defaults()
storage_context.docstore.add_documents(nodes)

# 创建自动合并索引
automerging_index = VectorStoreIndex(
    leaf_nodes, storage_context=storage_context, service_context=auto_merging_context
)

# 持久化索引以便未来使用
automerging_index.storage_context.persist(persist_dir="./merging_index")
```

```python
# 创建存储上下文并添加文档节点
storage_context_en = StorageContext.from_defaults()
storage_context_en.docstore.add_documents(nodes_en)

# 创建自动合并索引
automerging_index_en = VectorStoreIndex(
    leaf_nodes_en, storage_context=storage_context_en, service_context=auto_merging_context_en
)

# 持久化索引以便未来使用
automerging_index_en.storage_context.persist(persist_dir="./merging_index_en")
```

为了确保我们的系统能够在需要时重新加载索引，我们还提供了一个可选的代码块，用于检查索引文件是否存在，并根据需要加载或重新构建它。

```python
# 可选代码块：检查索引文件是否存在，如果不存在则重建
import os
from llama_index import VectorStoreIndex, StorageContext, load_index_from_storage
from llama_index import load_index_from_storage

if not os.path.exists("./merging_index"):
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    automerging_index = VectorStoreIndex(
            leaf_nodes,
            storage_context=storage_context,
            service_context=auto_merging_context
        )

    automerging_index.storage_context.persist(persist_dir="./merging_index")
else:
    automerging_index = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./merging_index"),
        service_context=auto_merging_context
    )
```

```python
if not os.path.exists("./merging_index_en"):
    storage_context_en = StorageContext.from_defaults()
    storage_context_en.docstore.add_documents(nodes_en)

    automerging_index_en = VectorStoreIndex(
            leaf_nodes_en,
            storage_context=storage_context_en,
            service_context=auto_merging_context_en
        )

    automerging_index_en.storage_context_en.persist(persist_dir="./merging_index_en")
else:
    automerging_index_en = load_index_from_storage(
        StorageContext.from_defaults(persist_dir="./merging_index_en"),
        service_context=auto_merging_context_en
    )
```

##### 1.2、定义检索器并运行查询引擎

接下来，我们将定义检索器并运行查询引擎。这个过程中，我们将设置一个自动合并检索器，这个检索器将控制文档节点的合并逻辑，以确保检索到的上下文是连贯的。

```python
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index.retrievers import AutoMergingRetriever
from llama_index.query_engine import RetrieverQueryEngine

# 将自动合并索引转换为检索器
automerging_retriever = automerging_index.as_retriever(
    similarity_top_k=12
)

# 定义自动合并检索器
retriever = AutoMergingRetriever(
    automerging_retriever, 
    automerging_index.storage_context, 
    verbose=True
)

# 定义重新排名模块
rerank = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

# 创建自动合并检索查询引擎
auto_merging_engine = RetrieverQueryEngine.from_args(
    automerging_retriever, node_postprocessors=[rerank]
)
```

```python
# 将自动合并索引转换为检索器
automerging_retriever_en = automerging_index_en.as_retriever(
    similarity_top_k=12
)

# 定义自动合并检索器
retriever_en = AutoMergingRetriever(
    automerging_retriever_en, 
    automerging_index_en.storage_context, 
    verbose=True
)

# 定义重新排名模块
rerank_en = SentenceTransformerRerank(top_n=6, model="BAAI/bge-reranker-base")

# 创建自动合并检索查询引擎
auto_merging_engine_en = RetrieverQueryEngine.from_args(
    automerging_retriever_en, node_postprocessors=[rerank_en]
)
```

为了测试我们的自动合并检索系统，我们将使用一个示例查询：“AI对人类的威胁有哪些？”并展示检索到的响应。

```python
# 使用查询引擎执行查询
auto_merging_response = auto_merging_engine.query(
    "AI对人类的威胁有哪些？"
)
```

```python
# 使用查询引擎执行查询
auto_merging_response_en = auto_merging_engine_en.query(
    "What is the importance of networking in AI?"
)
```

我们可以使用提供的工具函数来美观地展示检索到的响应。

```python
from llama_index.response.notebook_utils import display_response

# 显示查询响应
display_response(auto_merging_response)
```

```python
display_response(auto_merging_response_en)
```

#### 二、整合所有步骤

我们将整合上述所有步骤，并通过 TruLens 对我们的自动合并检索系统进行评估，以验证其性能。

为了将自动合并检索的各个部分整合在一起并进行评估，我们将定义两个高级函数：`build_automerging_index` 和 `get_automerging_query_engine` 。这些函数将帮助我们构建索引并初始化查询引擎，使我们能够以更简洁的方式测试和评估不同的配置。

首先，我们定义 `build_automerging_index` 函数，该函数负责构建自动合并索引。这个函数将接受文档、语言模型、嵌入模型和保存目录作为参数，并构建一个包含所有文档节点的索引。

接下来，我们定义 `get_automerging_query_engine` 函数，该函数负责从自动合并索引中创建查询引擎。它设置了检索器，使之能够根据相似性的 top K 值进行检索，并应用重新排序逻辑来优化检索结果。

```python
import os

from llama_index import (
    ServiceContext,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.node_parser import HierarchicalNodeParser
from llama_index.node_parser import get_leaf_nodes
from llama_index import StorageContext, load_index_from_storage
from llama_index.retrievers import AutoMergingRetriever
from llama_index.indices.postprocessor import SentenceTransformerRerank
from llama_index.query_engine import RetrieverQueryEngine

# 定义构建自动合并索引的函数
def build_automerging_index(
    documents,
    llm,
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index",
    chunk_sizes=None,
):
    chunk_sizes = chunk_sizes or [2048, 512, 128]
    node_parser = HierarchicalNodeParser.from_defaults(chunk_sizes=chunk_sizes)
    nodes = node_parser.get_nodes_from_documents(documents)
    leaf_nodes = get_leaf_nodes(nodes)
    merging_context = ServiceContext.from_defaults(
        llm=llm,
        embed_model=embed_model,
    )
    storage_context = StorageContext.from_defaults()
    storage_context.docstore.add_documents(nodes)

    if not os.path.exists(save_dir):
        automerging_index = VectorStoreIndex(
            leaf_nodes, storage_context=storage_context, service_context=merging_context
        )
        automerging_index.storage_context.persist(persist_dir=save_dir)
    else:
        automerging_index = load_index_from_storage(
            StorageContext.from_defaults(persist_dir=save_dir),
            service_context=merging_context,
        )
    return automerging_index

# 定义获取自动合并查询引擎的函数
def get_automerging_query_engine(
    automerging_index,
    similarity_top_k=12,
    rerank_top_n=6,
):
    base_retriever = automerging_index.as_retriever(similarity_top_k=similarity_top_k)
    retriever = AutoMergingRetriever(
        base_retriever, automerging_index.storage_context, verbose=True
    )
    rerank = SentenceTransformerRerank(
        top_n=rerank_top_n, model="BAAI/bge-reranker-base"
    )
    auto_merging_engine = RetrieverQueryEngine.from_args(
        retriever, node_postprocessors=[rerank]
    )
    return auto_merging_engine
```

使用这两个函数，我们可以方便地构建索引和查询引擎，并通过不同的参数配置来测试自动合并检索的效果。下面是如何使用这些函数的示例：

```python
from llama_index.llms import OpenAI

# 构建自动合并索引
index = build_automerging_index(
    [document],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./merging_index",
)
```

```python
index_en = build_automerging_index(
    [document_en],
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    save_dir="./merging_index_en",
)
```

```python
# 获取自动合并查询引擎
query_engine = get_automerging_query_engine(index, similarity_top_k=6)
```

```python
query_engine_en = get_automerging_query_engine(index_en, similarity_top_k=6)
```

#### 三、TruLens评估

在构建了自动合并索引和查询引擎后，我们将使用 TruLens 来评估自动合并检索器的性能。 TruLens 是一个用于评估 AI 模型的工具，可以提供详细的性能指标。我们将首先重置 TruLens 数据库，然后进行评估。

```python
from trulens_eval import Tru

# 重置TruLens数据库
Tru().reset_database()
```

我们将分别评估两层和三层自动合并结构的性能，并使用 TruLens 来记录和展示评估结果。这将帮助我们理解不同层次结构配置对性能的影响，并为我们提供优化自动合并检索策略的洞见。

在进行 TruLens 评估之前，我们需要为两种不同的层次结构设置自动合并索引和查询引擎。这两种结构分别是两层结构和三层结构。通过比较这两种结构的性能，我们可以更好地理解层次结构深度对自动合并检索效果的影响。

##### 3.1、两层结构的索引构建

首先，我们将构建一个只有两层的自动合并索引。这种结构简化了创建索引的过程，并减少了检索步骤中所需的工作量。

```python
# 构建具有两层结构的自动合并索引
auto_merging_index_0 = build_automerging_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index_0",
    chunk_sizes=[2048,512],
)
```

```python
auto_merging_index_0_en = build_automerging_index(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_0_en",
    chunk_sizes=[2048,512],
)
```

接着，我们为这个两层结构的自动合并索引设置查询引擎，并保持与之前相同的 top K 和重新排名步骤。

```python
# 获取两层结构的自动合并查询引擎
auto_merging_engine_0 = get_automerging_query_engine(
    auto_merging_index_0,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

```python
auto_merging_engine_0_en = get_automerging_query_engine(
    auto_merging_index_0_en,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

为了进行 TruLens 评估，我们需要定义一个 TruLens 录音器，它将记录查询引擎的响应和评估结果。

```python
from utils import get_prebuilt_trulens_recorder

# 使用TruLens记录器准备评估
tru_recorder = get_prebuilt_trulens_recorder(
    auto_merging_engine_0,
    app_id ='app_0'  # 设置应用ID
)
```

```python
# 使用TruLens记录器准备评估
tru_recorder_en = get_prebuilt_trulens_recorder(
    auto_merging_engine_0_en,
    app_id ='app_0_en'  # 设置应用ID
)
```

然后，我们从预先准备好的问题文件中加载评估问题，并定义一个运行评估的函数。这个函数将遍历所有评估问题，并记录每个问题的查询结果。

```python
# 加载评估问题
eval_questions = []
with open('./data/generated_questions.txt', 'r', encoding="utf8") as file:
    for line in file:
        item = line.strip()  # 移除换行符
        eval_questions.append(item)
```

```python
# 加载评估问题
eval_questions_en = []
with open('./data/generated_questions_en.txt', 'r') as file:
    for line in file:
        item = line.strip()  # 移除换行符
        eval_questions_en.append(item)
```

最后，我们使用上面定义的函数运行评估，并通过 TruLens 获取并展示排行榜。

```python
import time
# 定义运行评估的函数
def run_evals(eval_questions, tru_recorder, query_engine):
    for question in eval_questions:
        with tru_recorder as recording:
            response = query_engine.query(question)
            time.sleep(2)
            # 此处运行评估并记录结果
```

```python
# 对两层结构进行评估
run_evals(eval_questions, tru_recorder, auto_merging_engine_0)
```

```python
# 对两层结构进行评估
run_evals(eval_questions_en, tru_recorder_en, auto_merging_engine_0_en)
```

```python
from trulens_eval import Tru

# 获取并显示排行榜
Tru().get_leaderboard(app_ids=[])
```

```python
# 运行TruLens仪表板查看详细评估结果
Tru().run_dashboard()
```

##### 3.2、三层结构的索引构建

接下来，我们将尝试一个更复杂的自动合并索引构建方法，包含三层结构，并可能提高检索的质量。

```python
# 构建具有三层结构的自动合并索引
auto_merging_index_1 = build_automerging_index(
    documents,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-zh-v1.5",
    save_dir="merging_index_1",
    chunk_sizes=[2048, 512, 128],  # 三层结构的块大小设置
)
```

```python
# 构建具有三层结构的自动合并索引
auto_merging_index_1_en = build_automerging_index(
    documents_en,
    llm=OpenAI(model="gpt-3.5-turbo", temperature=0.1),
    embed_model="local:BAAI/bge-small-en-v1.5",
    save_dir="merging_index_1_en",
    chunk_sizes=[2048, 512, 128],  # 三层结构的块大小设置
)
```

为这个三层结构的自动合并索引设置查询引擎。

```python
# 获取三层结构的自动合并查询引擎
auto_merging_engine_1 = get_automerging_query_engine(
    auto_merging_index_1,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

```python
# 获取三层结构的自动合并查询引擎
auto_merging_engine_1_en = get_automerging_query_engine(
    auto_merging_index_1_en,
    similarity_top_k=12,
    rerank_top_n=6,
)
```

同样，我们定义一个 TruLens 记录器，并用相同的评估问题运行评估。

```python
# 为三层结构准备TruLens记录器
tru_recorder = get_prebuilt_trulens_recorder(
    auto_merging_engine_1,
    app_id ='app_1'  # 设置应用ID
)
```

```python
# 为三层结构准备TruLens记录器
tru_recorder_en = get_prebuilt_trulens_recorder(
    auto_merging_engine_1_en,
    app_id ='app_1_en'  # 设置应用ID
)
```

```python
# 对三层结构进行评估
run_evals(eval_questions, tru_recorder, auto_merging_engine_1)
```

```python
# 对三层结构进行评估
run_evals(eval_questions_en, tru_recorder_en, auto_merging_engine_1_en)
```

```python
from trulens_eval import Tru

# 获取并显示排行榜
Tru().get_leaderboard(app_ids=[])
```

```python
# 运行TruLens仪表板查看详细评估结果
Tru().run_dashboard()
```

通过比较两层和三层结构的自动合并索引的 TruLens 评估结果，我们可以深入了解不同层次结构对检索性能的影响，并据此优化我们的自动合并策略。

<!-- course-full-migration:llm-cookbook:选修-Large Language Models-2 -->
## 吴恩达 LLM 课程 · 大语言模型与语义搜索 · 第二章 关键词检索

### 第二章 关键词检索

在本章中，您将学习如何使用关键词检索（Keyword Search）并利用数据库回答问题。搜索在我们的日常生活中很常见，它包括搜索引擎，也包括在应用程序内部进行搜索，比如在 Spotify、YouTube 或 Google 地图中进行搜索。公司和组织也需要使用关键词检索或其他各种搜索方法来搜索其内部文件。关键词检索是构建搜索系统最常用的方法。接下来，让我们看看如何使用关键词检索系统，然后再看看语言模型如何改进这些系统。

在本章教程中，我们需要用到 Weaviate 和 Cohere 的 API key。

#### 目录

- [一、环境配置](#一、)

- [二、Weaviate 数据库](#二、)

  - [2.1 进行身份验证配置](#2.1)
  
  - [2.2 连接数据库](#2.2)
  
- [三、关键词检索](#三、)

  - [3.1 构建关键词检索函数](#3.1)
  
  - [3.2 BM25 算法](#3.2)
  
  - [3.3 使用关键词搜索函数](#3.3)
  
- [四、关键词检索的更深理解](#四、)

- [五、关键词检索的限制](#五、)

#### 一、环境配置  <a id="一、"></a>

让我们先准备好需要用到的一些 Python 库和 API：

```python
!pip install cohere
!pip install weaviate-client
!pip install python-dotenv
```

在开始学习之前，我们需要先申请好 Weaviate 和 Cohere 的 API，然后按照下面的方式将 API 导入到本地的环境变量中。

1、打开本文件目录下的 .env 文件，其中有如下模版：

WEAVIATE_API_KEY="your_weaviate_api_key"

WEAVIATE_API_URL="your_weaviate_api_url"

COHERE_API_KEY="your_cohere_api_key"

2、替换"your_weaviate_api_key"、"your_weaviate_api_url"、"your_cohere_api_key"为你自己的 API Key

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地 .env 文件
```

#### 二、Weaviate 数据库  <a id="二、"></a>

Weaviate 是一个开源数据库。它具有关键词检索功能，也具有依赖于语言模型的向量检索功能。

##### 2.1 进行身份验证配置  <a id="2.1"></a>

```python
import weaviate
auth_config = weaviate.auth.AuthApiKey(
    api_key=os.environ['WEAVIATE_API_KEY'])  # 获取环境变量中的 Weaviate API 密钥，进行身份验证。
```

现在，我们已经设置了身份验证的配置，让我们看一下如何将客户端连接到实际数据库。

##### 2.2 连接数据库  <a id="2.2"></a>

+ weaviate.Client() ：Weaviate 客户端对象。

+ url ：Weaviate 客户端的 URL 属性。这个 URL 指定了与 Weaviate 服务进行通信的位置。

+ auth_client_secret ：Weaviate 客户端的身份验证密钥属性

+ additional_headers ：额外的请求头信息。

```python
client = weaviate.Client(
    url=os.environ['WEAVIATE_API_URL'],  
    auth_client_secret=auth_config,
    additional_headers={
        "X-Cohere-Api-Key": os.environ['COHERE_API_KEY'],  # 这里添加了一个名为 X-Cohere-Api-Key 的请求头，其值为环境变量中的 Cohere API 密钥。
    }
)
```

这个数据库是一个公共数据库，包含了 1000 万条记录。这些记录来自维基百科。每个单元格、每个记录、每一行都是来自维基百科的一个段落。
这 1000 万条记录来自 10 种不同的语言。其中 100 万条是英文的，其余 900 万条是其他语言的。我们可以选择和过滤我们想要查询的语言，这个我们稍后会学到。

运行下面这行代码后，我们确保客户端已经准备好并连接上了。如果返回 True，那就意味着我们的本地 Weaviate 客户端能够连接到远程 Weaviate 数据库。然后我们就能在这个数据集上进行关键词检索了。

```python
print(client.is_ready())
```

#### 三、关键词检索  <a id="三、"></a>

让我们先简单了解一下关键词检索。

假设您有一个 query（即“查询”）：“草是什么颜色？”，并且您在一个非常小的文档集中进行搜索，其中包含了以下五个句子：“明天是星期六”，“草是绿色的”，“加拿大的首都是渥太华”，“天空是蓝色的”，“鲸鱼是哺乳动物”。

这是一个简单的搜索示例。关键词检索的工作原理是比较 **query** 和**文档**之间有多少共同的单词。如果我们比较 query 和第一句话之间有多少共同的单词，我们可以发现它们只有一个共同的词：“是”。
我们可以统计这个文档集中每个句子的词语计数情况。然后我们可以发现第二个句子与 query 有最多的共同词，因此关键词检索可能会将其作为答案返回。

下面我们开始学习如何使用关键词检索。

##### 3.1 构建关键词检索函数  <a id="3.1"></a>

在之前的代码中我们已经连接到数据库，现在让我们构建一个查询数据库的函数。我们将其称为"keyword_search"。

```python
def keyword_search(query,
                   results_lang='en',
                   properties=["title", "url", "text"],
                   num_results=3):
    """
    关键词搜索函数

    参数：
    query：要搜索的关键词
    results_lang：搜索结果的语言，默认为英文（'en'）
    properties：要返回的属性列表，默认为 title（标题）、url 和 text（文本）
    num_results：要返回的结果数量，默认为 3 个

    返回：
    搜索结果列表
    """

    # 构建过滤器，限制搜索结果的语言
    where_filter = {
        "path": ["lang"],
        "operator": "Equal",
        "valueString": results_lang
    }

    # 发送查询请求，获取搜索结果
    response = (
        client.query.get("Articles", properties)
        .with_bm25(
            query=query
        )
        .with_where(where_filter)
        .with_limit(num_results)
        .do()
    )

    # 提取搜索结果
    result = response['data']['Get']['Articles']
    return result
```

这个函数接受四个参数：query（要搜索的关键词）、results_lang（搜索结果的语言，默认为英文）、properties（要返回的属性列表，默认为标题、URL 和文本）、num_results（要返回的结果数量，默认为 3 个）。

让我们逐步地理解这段代码：

（1）构建过滤器：
在函数内部，首先构建了一个过滤器 where_filter ，用于限制搜索结果的语言。这里限制搜索结果的语言与 results_lang 参数相同。

（2）发送查询请求和获取搜索结果：
使用 Weaviate 客户端对象 client ，向数据集中“Articles”类型的数据进行查询操作。查询结果存储在 response 变量中。

    查询操作包括以下几部分：
    - 使用 properties 参数指定的属性列表，来确定我们的搜索结果中需要包含的内容
    - 调用 .with_bm25(query=query) 将关键词查询 query 添加到查询请求中，它将使用 BM25 算法对 query 和文章内容的相关性进行加权计算，以提高搜索结果的相关性。
    - 调用.with_where(where_filter) 来将语言过滤器添加到查询请求中，以限制搜索结果的语言，
    - 调用.with_limit(num_results) 将结果数量限制添加到查询请求中，以指定要返回的搜索结果数量
    - 最后调用 .do() 来执行查询操作。

（3）提取搜索结果并返回：
从 response 中提取搜索结果，具体提取了 response['data']['Get']['Articles'] 部分，存储在 result 变量中。

##### 3.2 BM25 算法  <a id="3.2"></a>

在之前的代码中我们已经连接到数据库，现在让我们构建一个查询数据库的函数。我们将其称为"keyword_search"。

从以上的介绍中我们可以发现，关键词检索函数中使用了 **BM25 算法** ，来计算 query 和文档之间的相关性得分。

我们首先介绍一下 TF-IDF 算法，它是一种常见的文本分析技术，它通过将词频（TF）与逆文档频率（IDF）相乘，来衡量文档中词语的重要性。词频是每个词项（term）在该文档中出现的频率。逆向文件频率是一种表征词项重要性的度量。然而，TF-IDF 算法在计算文档与查询之间的相关性时存在一些不足，例如未考虑文档长度和文档频率对权重的影响。

而 BM25 算法是一种经典的搜索算法，它是对传统的 TF-IDF 算法的改进。BM25 通过考虑词频、文档长度和词项的逆文档频率来计算文档与查询之间的相关性得分，从而更准确地评估文档的相关性。这种改进使得 BM25 在信息检索任务中表现更出色，能够更好地满足实际应用的需求。

以下是 BM25 算法的关键要点：

（1）**文档与 query 之间的相关性计算：**

BM25 算法通过计算文档中的每个词项与 query 中的词项之间的相关性得分来衡量文档的相关性。这一相关性得分是基于每个词项在文档中的频率（TF）以及在整个文档集合中的逆文档频率（IDF）计算得出的。

（2）**TF（词频）因子**：

BM25 考虑了词频的影响，但相比于 TF-IDF ，它使用了一种更平滑的方式来处理词频。具体来说，BM25使用了如下的词频计算公式：

$$ \text{TF}(t, d) = \frac{f(t, d) \times (k_1 + 1)}{f(t, d) + k_1 \times (1 - b + b \times \frac{|d|}{\text{avgdl}})}$$

其中：
- ${f}(t,d)$ 表示词项
- $d$ 表示文档 d 的长度。
- avgdl 表示平均文档长度。
- $k_1$ 和 b 是调节参数，用于平衡 TF 和文档长度的影响。

（3）**IDF（逆文档频率）因子**：

与 TF-IDF 类似，BM25 也考虑了词项的逆文档频率。IDF 的计算方式可以是传统的 $\log(\frac{N - n + 0.5}{n + 0.5})$ ，也可以是其他变种形式。
N表示文档集合中的文档总数。
- N 表示文档集合中的文档总数。
- n 表示包含词项 t 的文档数。

（4）调节参数 $k_1$ 和 b 是 BM25 中的两个调节参数，用于平衡 TF 和文档长度的影响。通常情况下，它们的选择取决于具体的应用和数据集。

（5）最终得分计算：

最终的 BM25 得分是对每个查询词项的 TF 和 IDF 加权求和，然后将所有查询词项的得分相加得到文档的总得分。

##### 3.3 使用关键词检索函数  <a id="3.3"></a>

现在让我们使用这个关键词检索函数，并传递一个 query 给它。
假设我们想搜索"What is the most viewed televised event?"，即“收视率最高的电视节目是什么？”

我们将 query 传递给函数，然后将其打印出来，看看运行后会返回什么。

观察我们得到的搜索结果。它是一大段文本，不太方便我们浏览。但可以看到它是一个字典列表。所以让我们定义一个函数，遍历键值对，以更好的方式打印它。

```python
def print_result(result):
    """
    打印搜索结果。

    参数:
    result: 搜索结果列表，每个元素是一个字典，包含要打印的键值对。

    返回:
    无返回值，仅打印结果。

    """
    for i, item in enumerate(result):
        print(f'item {i}')  # 打印索引
        for key in item.keys():
            print(f"{key}:{item.get(key)}")  # 打印键值对
            print()  # 打印空行，增加可读性
        print()  # 打印空行，用于分隔不同的字典
```

调用这个函数，以更清晰的展现形式查看搜索结果。

```python
print_result(keyword_search_results)
```

item 0
text:The most active Gamergate supporters or "Gamergaters" said that Gamergate was a movement for ethics in games journalism, for protecting the "gamer" identity, and for opposing "political correctness" in video games and that any harassment of women was done by others not affiliated with Gamergate. They argued that the close relationships between journalists and developers demonstrated a conspiracy among reviewers to focus on progressive social issues. Some supporters pointed to what they considered disproportionate praise for games such as "Depression Quest" and "Gone Home", which feature unconventional gameplay and stories with social implications, while they viewed traditional AAA games as downplayed. False claims of the "ethics in game journalism" had started as early as 2012, when Geoff Keighley was accused of such unethical behavior when he was presenting information about "Halo 4" among advertisements for Mountain Dew and Doritos, an event called "Doritosgate" in the gamer culture.

title:Gamergate (harassment campaign)

url:https://en.wikipedia.org/wiki?curid=43758363

item 1
text:"Rolling Stone" stated Jackson's Super Bowl performance "is far and away the most famous moment in the history of the Super Bowl halftime show". "PopCrush" called the performance "one of the most shocking moments in pop culture" as well as a "totally unexpected and unforgettable moment". "Gawker" ranked the performance among the most recent of the "10 Shows that Advanced Sex on Television", commenting the set "had all the elements of a huge story" and "within seconds the world searched furtively for pictures", concluding "it remains so ubiquitous, it's impossible to look at a starburst nipple shield without thinking "Janet Jackson"". "E! Online" ranked it among the top ten most shocking celebrity moments of the prior two decades. A study of television's most impactful moments of the last 50 years conducted by Sony Electronics and the Nielsen Television Research Company ranked Jackson's Super Bowl performance at #26. The incident was the only Super Bowl event on the list and the highest music and entertainment event aside from the death of Whitney Houston. TV Guide Network ranked it at #2 in a 2010 special listing the "25 Biggest TV Blunders". "Complex" stated "It's the Citizen Kane of televised nip-slips—so unexpected, and on such a large stage, that nothing else will ever come close. If Beyoncé were to whip out both breasts and put on a puppet show with them when she performs this year in New Orleans, it would rate as just the second most shocking Super Boob display. Janet's strangely ornamented right nipple is a living legend, and so is Justin Timberlake's terrified reaction." Music channel Fuse listed it as the most controversial Super Bowl halftime show, saying the "revealing performance remains (and will forever remain) the craziest thing to ever happen at a halftime show. Almost immediately after the incident, the FCC received a flood of complaints from parents who just wanted their children to enjoy a nice, wholesome three hours of grown men inflicting damaging and long-lasting pain on each other for sport. Halftime shows would never be the same." Patrick Gipson of "Bleacher Report" ranked it as #1 in its list of the most "Jaw Dropping Moments of the Last Decade", stating Janet "changed the landscape of live television forever". Gipson explained "It prompted a million mothers to cover their eyes, fathers and sons to jump out of their seats in shock and numerous sanctions by the Federal Communications Commission, including a US$550,000 fine against CBS. Talk about a halftime show that will be hard to top." The incident was also declared "the most memorable Super Bowl halftime show in history", as well as "the most controversial", adding "you can't talk about this halftime show, or any subsequent halftime show from here to eternity, without mentioning the wardrobe malfunction".

title:Super Bowl XXXVIII halftime show controversy

url:https://en.wikipedia.org/wiki?curid=498971

item 2
text:West Germany (established in May 1949) was not eligible for the 1950 World Cup (the first after the war), and so all preparations were made with a view toward the 1954 matches in Bern, Switzerland. By that time Adidas's football boots were considerably lighter than the ones made before the war, based on English designs. At the World Cup Adi had a secret weapon, which he revealed when West Germany made the finals against the overwhelmingly favored Hungarian team, which was undefeated since May 1950 and had defeated West Germany 8–3 in group play. Despite this defeat, West Germany made the knock-out rounds by twice defeating Turkey handily. The team defeated Yugoslavia and Austria to reach the final (a remarkable achievement), where the hope of many German fans was simply that the team "avoid another humiliating defeat" at the hands of the Hungarians. The day of the final began with light rain, which brightened the prospects of the West German team who called it ""Fritz Walter-Wetter"" because the team's best player excelled in muddy conditions. Dassler informed Herberger before the match of his latest innovation—"screw in studs." Unlike the traditional boot which had fixed leather spike studs, Dassler's shoe allowed spikes of various lengths to be affixed depending on the state of the pitch. As the playing field at Wankdorf Stadium drastically deteriorated, Herberger famously announced, "Adi, screw them on." The longer spikes improved the footing of West German players compared to the Hungarians whose mud-caked boots were also much heavier. The West Germans staged a come from behind upset, winning 3-2, in what became known as the "Miracle in Bern." Herberger publicly praised Dassler as a key contributor to the win, and Adidas's fame rose both in West Germany, where the win was considered a key post-war event in restoring German self-esteem and abroad, where in the first televised World Cup final viewers were introduced to "the ultimate breakthrough."

title:Adolf Dassler

url:https://en.wikipedia.org/wiki?curid=2373164

得到的第一个结果是一段文本。由正文（text）、标题（title）、地址（url）组成。我们想要查找的是收视率最高的电视节目，这个结果看起来并不完全正确，但包含了许多关键词。
第二个结果是关于“超级碗”的文章，它可能是一个收视率很高的电视节目。
然后在这里还有第三个结果，它提到了“世界杯”。
我们可以看到每篇文章的 URL，单击它，它将引导我们进入文章的维基百科页面。

我们再举一个中文的例子，假设我们想搜索“中国”。

```python
query = "中国"
keyword_search_results = keyword_search(query，results_lang='zh')  # 中文用“zh”
print_result(keyword_search_results)
```

item 0
text:古时“中国”含义不一：或指天子所在的京师为“中国”。《》：“惠此中国，以绥四方。”毛传：“中国，京师也。”《》：“夫而后之中国，践天子位焉。”《集解》：“刘熙曰；‘帝王所都为中，故曰中国’。”或指华夏族、汉族地区为中国（以其在四夷之中）。《》：“《小雅》尽废，则四夷交侵，中国微矣。”又《》：“是以声名洋溢乎中国，施及蛮貊。”而华夏族多建都于黄河南、北，因称其地为“中国”，与“中土”、“中原”、“中州”、“中夏”、“中华”含义相同，初时本指今河南省北部、山西省南部和陕西省南部及附近地区，后来中原王朝的活动范围扩大，黄河中下游一带，也被称为“中国”。或指统辖中原之国，《》：“盂达于是连吴固蜀，潜图中国。”，也把所统辖的地区，包括不属于黄河流域的地方，也全部称为“中国”。《》：“其后秦遂以兵灭六国，并中国。”在统一的情况下，中央王朝常自称为“中国”；而分裂时期，“中国”也能指稱黄河中下游地区（即中原）或延續正統的王朝。《晉書·載記第十四》苻堅對其弟苻融言“劉禪可非漢之遺祚；然終為中國之所並”。此處「中国」指三國時期于華北地區的魏国，原因是魏繼承漢的正統。此外，古時「中國」一詞也具有單獨代指漢民族的用法。<br>

title:中國的稱號

url:https://zh.wikipedia.org/wiki?curid=527278

item 1
text:瑞士银行（中国）有限公司为瑞银子公司，其前身是2004年成立的瑞士银行有限公司北京分行。2012年3月，中国银监会发布《中国银监会关于由瑞士银行有限公司在中国境内分支机构改制的瑞士银行（中国）有限公司开业的批复》，批准瑞士银行（中国）有限公司，英文名为UBS (China) Limited 作为由瑞银单独出资的外商独资银行开业，北京市西城区金融大街7号英蓝国际金融中心1217－1230单元为注册营业地址；注册资本为20亿元人民币，近85%由瑞士银行有限公司拨付，其余部分由原瑞士银行有限公司在中国境内分行的营运资金划转；核准PETER ERIC WALSHE瑞士银行（中国）有限公司董事长的任职资格、金纪湘（SIMON JIXIANG JIN）瑞士银行（中国）有限公司行长的任职资格。允许其经营对各类客户的外汇业务及对除中国境内公民以外客户的人民币业务。 2012年7月，位于北京西城区的瑞士银行（中国）有限公司正式开业。

title:瑞银集团

url:https://zh.wikipedia.org/wiki?curid=556866

item 2
text:独特的外型更引起了时尚界的注意，使得她在Puma的Suede 50活动，Levi’s的新年TVC，以及路易威登2018年的展览和活动中悉数登场；并出现在多个亚洲尖端时尚生活杂志的版面，包括Vogue me（中国）、时尚芭莎（中国）、Nylon（中国/日本）、Ellemen睿士、大都市Numéro（中国）、红秀GRAZIA。（凤凰网音乐）

title:刘柏辛

url:https://zh.wikipedia.org/wiki?curid=6070776

我们总共得到了三个结果，每一个结果都是一段文本。由正文（text）、标题（title）、地址（url）组成。我们想要寻找的是跟中国有关的信息，可以看到三个结果里都多次出现了“中国”这个关键词。我们还可以看到每篇文章的 url，单击它，将进入该篇文章的维基百科页面。

您可以尝试修改查询，以查看数据集中还有什么内容。
在这里，你还可以尝试查看属性。下面是构建该数据集时使用的属性列表，这些属性都存储在数据库中

```python
properties = ["text", "title", "url", "views", "lang"]
# 其他可以尝试的语言：en, de, fr, es, it, ja, ar, zh, ko, hi
```

您可以通过查看属性 views 来查看维基百科页面收到的观看次数，并且用它来进行筛选或排序。

您还可以使用其他语言进行筛选。可以尝试的其他语言包括英语、德语、法语、西班牙语、意大利语、日语、阿拉伯语、中文、韩语和印地语。只需输入其中一种语言，并将其传递给关键词检索，它将以该语言提供结果。但是，在选择语言时，请注意所选语言的文档与 query 之间必须具有共同出现的关键词。这样才能获得相关的结果。

BM25 只需要有一个共同出现的关键词，就可以将其评分为某种程度上相关。而且 query 和文档共享的词越多，文档中重复的次数越多，得分就越高。

以上是一些高级示例。它展示了用 query 查询数据库，并随后查看结果的过程。

#### 四、关键词检索的更深理解  <a id="四、"></a>

接下来让我们从更高的层次上回顾一下**搜索**。

如下图所示，搜索的主要组成部分包括 **Query** 、**搜索系统（Search System）** 和 **搜索系统可以访问的之前处理过的数据库（Document Archive）**。搜索系统会按照数据库中的数据与 query 的相关性从高到低的顺序，给出一系列搜索结果作为响应。

![Alt text](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/2-1.png)

如果我们更细致的看，可以将 **搜索系统（Search System）** 视为具有两个阶段。第一阶段通常是 **Retrieval（检索或搜索）** 阶段，之后还有一个称为 **Reranking（重排）** 的阶段。Retrieval 会根据某种排序算法（比如 TF-IDF、BM25 等）得出初始排序结果，但可能并不总是最符合用户意图的顺序。而 Reranking 指的是在 Retrieval 返回初始排序结果后，对这些结果进行进一步排序的过程。Reranking 可以基于各种因素，例如语义相关性、用户偏好、领域特定信息等。Reranking 通常是必需的，因为我们希望包含或者引入除了文本相关性之外的其他信息。

此外，第一阶段 Retrieval 的实现通常需要 **Inverted Index（倒排索引）** 。Inverted Index 是信息检索领域中一种常用的数据结构，用于快速查找包含特定词项（term）的文档。它的基本思想是将文档集合中每个词项与包含该词项的文档列表建立关联，从而实现通过词项快速定位包含该词项的文档。

在下图中，我们可以看到 Inverted Index 具有两列，一列是关键词，另一列是包含该关键词的文档 ID 。这样的结构使得搜索引擎能够快速地定位包含用户查询词的文档，从而支持高效的信息检索。在实际的应用场景中， Inverted Index 还会记录该词项在文档中的位置信息和出现的频率等等。

![Alt text](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/2-2.png)

当我们输入 query = "What color is the sky?" 时，我们可以看到在 Inverted Index 中，单词"color"对应文档 804 ，而单词"sky"也对应文档 804 。因此，804 将在第一阶段检索的结果中获得很高的评分。

#### 五、关键词检索的限制  <a id="五、"></a>

如下图所示，假设当我们查询"Strong pain in the side of the head"（译为“头部侧面非常痛”）时，如果我们在文档库（Document Archive）中搜索到一个文档，这个文档中有句子可以准确地回答它，比如"Sharp temple headache"（译为“太阳穴剧烈疼痛”）。但由于这个答案使用了不同的关键词，关键词检索就会无法检索到这个文档。

而语言模型（Laguange Model）可以解决这个问题，因为语言模型不仅能够关注关键词，还可以考虑到文档中句子的含义，能够为 query 检索到这样的文档。

![Alt text](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/2-3.png)

Language Model 可以改进搜索的两个阶段（Retrieval 和 Reranking），在接下来的课程中，我们将学习语言模型如何通过 Embedding（嵌入）来改进。

![Alt text](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/2-4.png)

Embedding 将是下一节课要学习的内容。然后我们会看一下 Reranking 是如何进行的，以及 Laguange Model 如何改进它。在本课程的最后，我们还将看一下 LLM（大语言模型）如何根据之前的搜索步骤生成响应。

<!-- course-full-migration:llm-cookbook:选修-Large Language Models-6 -->
## 吴恩达 LLM 课程 · 大语言模型与语义搜索 · 第六章 生成回答

### 第六章 生成回答

 - [一、基础介绍](#一、基础介绍)
     - [1.1 可视化理解](#1.1-可视化理解)
     - [1.2 文章数据](#1.2-文章数据)
 - [二、项目实战](#二、项目实战)
     - [2.1 环境设置](#2.1-环境设置)
     - [2.2 数据处理](#2.2-数据处理)
     - [2.3 搜索文章](#2.3-搜索文章)
     - [2.4 生成回复](#2.4-生成回复)

#### 一、基础介绍

##### 1.1 可视化理解

在本章课程中，我们将在检索系统的最后一个阶段引入 LLM 生成步骤。这样，我们就可以获得对问题的回答，而不仅仅是搜索结果。比如，在一些应用场景中，用户可以与文档、书籍，或者是在本课程中所涉及的文章进行对话。大型语言模型在很多方面都表现出色，但在某些情况下，它们可能需要一些额外的辅助。

```python
question = "Are side projects important when you are starting to learn about AI?"
question_zh = "在你开始探索人工智能的学习之旅时，实战项目对你的学习成效有多大的促进作用？"
```

让我们来看一个例子：假设你有这样一个问题： "在你开始探索人工智能的学习之旅时，实战项目对你的学习成效有多大的促进作用？"

你完全可以将这个问题提交给大型语言模型。尽管这些模型可能会提供一些有趣的答案，但如果你能直接向专家提问或查阅专家的著作，那将更为有益。例如，你可以向吴恩达教授提问，或者查阅他关于这类问题的相关著作。

幸运的是，我们可以获取到吴恩达教授的一些著作。你可以在 DeepLearning AI 中找到一个名为 ["The Batch"](https://www.deeplearning.ai/the-batch/) 的新闻简报，以及一系列关于 ["How to Build a Career in AI.（如何规划 AI 领域的职业生涯）"](https://www.deeplearning.ai/the-batch/tag/letters/) 的文章。

![How to Build a Career in AI.](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/6-1.png)

我们将运用本课程所学的知识，对这篇文章的内容进行搜索，并利用大型语言模型生成答案。

下面，我们通过可视化的方式来深入理解这个过程。

![Search can help LLMs in multiple ways](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/6-2.png)

当我们向大型语言模型提出问题时，它能够生成多种不同的答案。

然而，有时我们可能希望它能够基于特定的文件或文档来生成答案。在这种情况下，你可以在生成答案之前添加一个搜索组件，以优化生成的结果。

![Where is the information stored?](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/6-3.png)

当你完全依赖大型语言模型来获取答案时，你实际上是在利用它内部储存的全球信息。

![Search can add some context](/img/llm-cookbook/images/选修-Large%20Language%20Models%20with%20Semantic%20Search/6-4.png)

接下来我们将看一下如何在代码中实现这一点。这是我们的问题。让我们建立我们的文本档案。对于这个用例，我们只需打开这些文章并复制文本。我们可以把所有的内容都复制进去，我们可以复制三份，因此这是第二篇文章。在这里我们有一个包含三篇文章文本的变量。你可以做更多。这个系列非常值得一读。可能有七八部分，但我们可以用三部分来进行这个示例。

然而，你可以通过预先提供上下文来增强模型的理解，例如在提示（prompt）中提供上下文。这种方法可以提高模型在特定领域、文章或文档中生成内容的质量，同时也能提高生成内容的事实性。

因此，在许多情况下，当你希望从模型中获取事实并将其与特定上下文关联时，这种方法可以提高模型生成内容的事实性。

这两个步骤之间的区别在于，我们首先将问题提交给一个搜索系统，就像我们在本课程中早期构建的那样。然后我们检索其中的一些结果，将它们连同问题一起放入 prompt 中，然后让生成模型根据这些上下文生成相应的回答。

##### 1.2 文章数据

接下来我们将动手实现这部分内容。我们用吴恩达老师的前 3 篇文章作为检索文章。当然我们非常推荐阅读整个系列。

```python
text = """
The rapid rise of AI has led to a rapid rise in AI jobs, and many people are building exciting careers in this field. A career is a decades-long journey, and the path is not always straightforward. Over many years, I’ve been privileged to see thousands of students as well as engineers in companies large and small navigate careers in AI. In this and the next few letters, I’d like to share a few thoughts that might be useful in charting your own course.

Three key steps of career growth are learning (to gain technical and other skills), working on projects (to deepen skills, build a portfolio, and create impact) and searching for a job. These steps stack on top of each other:

Initially, you focus on gaining foundational technical skills.
After having gained foundational skills, you lean into project work. During this period, you’ll probably keep learning.
Later, you might occasionally carry out a job search. Throughout this process, you’ll probably continue to learn and work on meaningful projects.
These phases apply in a wide range of professions, but AI involves unique elements. For example:

AI is nascent, and many technologies are still evolving. While the foundations of machine learning and deep learning are maturing — and coursework is an efficient way to master them — beyond these foundations, keeping up-to-date with changing technology is more important in AI than fields that are more mature.
Project work often means working with stakeholders who lack expertise in AI. This can make it challenging to find a suitable project, estimate the project’s timeline and return on investment, and set expectations. In addition, the highly iterative nature of AI projects leads to special challenges in project management: How can you come up with a plan for building a system when you don’t know in advance how long it will take to achieve the target accuracy? Even after the system has hit the target, further iteration may be necessary to address post-deployment drift.
While searching for a job in AI can be similar to searching for a job in other sectors, there are some differences. Many companies are still trying to figure out which AI skills they need and how to hire people who have them. Things you’ve worked on may be significantly different than anything your interviewer has seen, and you’re more likely to have to educate potential employers about some elements of your work.
Throughout these steps, a supportive community is a big help. Having a group of friends and allies who can help you — and whom you strive to help — makes the path easier. This is true whether you’re taking your first steps or you’ve been on the journey for years.

I’m excited to work with all of you to grow the global AI community, and that includes helping everyone in our community develop their careers. I’ll dive more deeply into these topics in the next few weeks.

Last week, I wrote about key steps for building a career in AI: learning technical skills, doing project work, and searching for a job, all of which is supported by being part of a community. In this letter, I’d like to dive more deeply into the first step.

More papers have been published on AI than any person can read in a lifetime. So, in your efforts to learn, it’s critical to prioritize topic selection. I believe the most important topics for a technical career in machine learning are:

Foundational machine learning skills. For example, it’s important to understand models such as linear regression, logistic regression, neural networks, decision trees, clustering, and anomaly detection. Beyond specific models, it’s even more important to understand the core concepts behind how and why machine learning works, such as bias/variance, cost functions, regularization, optimization algorithms, and error analysis.
Deep learning. This has become such a large fraction of machine learning that it’s hard to excel in the field without some understanding of it! It’s valuable to know the basics of neural networks, practical skills for making them work (such as hyperparameter tuning), convolutional networks, sequence models, and transformers.
Math relevant to machine learning. Key areas include linear algebra (vectors, matrices, and various manipulations of them) as well as probability and statistics (including discrete and continuous probability, standard probability distributions, basic rules such as independence and Bayes rule, and hypothesis testing). In addition, exploratory data analysis (EDA) — using visualizations and other methods to systematically explore a dataset — is an underrated skill. I’ve found EDA particularly useful in data-centric AI development, where analyzing errors and gaining insights can really help drive progress! Finally, a basic intuitive understanding of calculus will also help. In a previous letter, I described how the math needed to do machine learning well has been changing. For instance, although some tasks require calculus, improved automatic differentiation software makes it possible to invent and implement new neural network architectures without doing any calculus. This was almost impossible a decade ago.
Software development. While you can get a job and make huge contributions with only machine learning modeling skills, your job opportunities will increase if you can also write good software to implement complex AI systems. These skills include programming fundamentals, data structures (especially those that relate to machine learning, such as data frames), algorithms (including those related to databases and data manipulation), software design, familiarity with Python, and familiarity with key libraries such as TensorFlow or PyTorch, and scikit-learn.
This is a lot to learn! Even after you master everything in this list, I hope you’ll keep learning and continue to deepen your technical knowledge. I’ve known many machine learning engineers who benefitted from deeper skills in an application area such as natural language processing or computer vision, or in a technology area such as probabilistic graphical models or building scalable software systems.

How do you gain these skills? There’s a lot of good content on the internet, and in theory reading dozens of web pages could work. But when the goal is deep understanding, reading disjointed web pages is inefficient because they tend to repeat each other, use inconsistent terminology (which slows you down), vary in quality, and leave gaps. That’s why a good course — in which a body of material has been organized into a coherent and logical form — is often the most time-efficient way to master a meaningful body of knowledge. When you’ve absorbed the knowledge available in courses, you can switch over to research papers and other resources.

Finally, keep in mind that no one can cram everything they need to know over a weekend or even a month. Everyone I know who’s great at machine learning is a lifelong learner. In fact, given how quickly our field is changing, there’s little choice but to keep learning if you want to keep up. How can you maintain a steady pace of learning for years? I’ve written about the value of habits. If you cultivate the habit of learning a little bit every week, you can make significant progress with what feels like less effort.

In the last two letters, I wrote about developing a career in AI and shared tips for gaining technical skills. This time, I’d like to discuss an important step in building a career: project work.

It goes without saying that we should only work on projects that are responsible and ethical, and that benefit people. But those limits leave a large variety to choose from. I wrote previously about how to identify and scope AI projects. This and next week’s letter have a different emphasis: picking and executing projects with an eye toward career development.

A fruitful career will include many projects, hopefully growing in scope, complexity, and impact over time. Thus, it is fine to start small. Use early projects to learn and gradually step up to bigger projects as your skills grow.

When you’re starting out, don’t expect others to hand great ideas or resources to you on a platter. Many people start by working on small projects in their spare time. With initial successes — even small ones — under your belt, your growing skills increase your ability to come up with better ideas, and it becomes easier to persuade others to help you step up to bigger projects.

What if you don’t have any project ideas? Here are a few ways to generate them:

Join existing projects. If you find someone else with an idea, ask to join their project.
Keep reading and talking to people. I come up with new ideas whenever I spend a lot of time reading, taking courses, or talking with domain experts. I’m confident that you will, too.
Focus on an application area. Many researchers are trying to advance basic AI technology — say, by inventing the next generation of transformers or further scaling up language models — so, while this is an exciting direction, it is hard. But the variety of applications to which machine learning has not yet been applied is vast! I’m fortunate to have been able to apply neural networks to everything from autonomous helicopter flight to online advertising, partly because I jumped in when relatively few people were working on those applications. If your company or school cares about a particular application, explore the possibilities for machine learning. That can give you a first look at a potentially creative application — one where you can do unique work — that no one else has done yet.
Develop a side hustle. Even if you have a full-time job, a fun project that may or may not develop into something bigger can stir the creative juices and strengthen bonds with collaborators. When I was a full-time professor, working on online education wasn’t part of my “job” (which was doing research and teaching classes). It was a fun hobby that I often worked on out of passion for education. My early experiences recording videos at home helped me later in working on online education in a more substantive way. Silicon Valley abounds with stories of startups that started as side projects. So long as it doesn’t create a conflict with your employer, these projects can be a stepping stone to something significant.
Given a few project ideas, which one should you jump into? Here’s a quick checklist of factors to consider:

Will the project help you grow technically? Ideally, it should be challenging enough to stretch your skills but not so hard that you have little chance of success. This will put you on a path toward mastering ever-greater technical complexity.
Do you have good teammates to work with? If not, are there people you can discuss things with? We learn a lot from the people around us, and good collaborators will have a huge impact on your growth.
Can it be a stepping stone? If the project is successful, will its technical complexity and/or business impact make it a meaningful stepping stone to larger projects? (If the project is bigger than those you’ve worked on before, there’s a good chance it could be such a stepping stone.)
Finally, avoid analysis paralysis. It doesn’t make sense to spend a month deciding whether to work on a project that would take a week to complete. You'll work on multiple projects over the course of your career, so you’ll have ample opportunity to refine your thinking on what’s worthwhile. Given the huge number of possible AI projects, rather than the conventional “ready, aim, fire” approach, you can accelerate your progress with “ready, fire, aim.”

"""
```

中文版来自[吴恩达老师的知乎文章](https://www.zhihu.com/people/wu-en-da-89/posts)
1. [吴恩达来信：制定AI职业规划的小 tips](https://zhuanlan.zhihu.com/p/535874295)
2. [吴恩达来信: 做个终身学习者吧！](https://zhuanlan.zhihu.com/p/539093501)
3. [吴恩达来信：发展 AI 职业生涯的重要步骤——项目实践](https://zhuanlan.zhihu.com/p/541565826)

```python
text_zh = """
人工智能的迅速崛起导致了相关工作的迅速增加，许多人开始在这个领域建立起令人兴奋的职业生涯。职业生涯是一个长达几十年的旅程，且道路并不总是一帆风顺的。多年来，我有幸看到成千上万的学生以及来自不同规模公司的工程师在人工智能领域工作。在今天这封信和接下来的几封信中，我将与大家分享一些可能对你制定职业规划有用的想法。

职业发展的三个关键步骤是学习（获得技术和其他技能），参与项目（深化技能，建立一个组合，创造影响）和找到一份合适的工作。将这些步骤叠加在一起：

最初，你需要专注于获得基本的技术技能。
在获得基本技能之后，你开始投入项目工作。在此期间，你可能会继续学习。
之后，你可能偶尔会进行求职。在这个过程中，你可能会继续学习并在有意义的项目上工作。
这些阶段适用于广泛的职业，但人工智能涉及独特的元素。例如:

人工智能刚刚起步，许多技术仍在发展。虽然机器学习和深度学习的基础正在成熟（上课是掌握它们的有效途径），但在这些基础之外，与更成熟的领域相比，与不断变化的技术保持同步在人工智能领域更为重要。
项目实践通常意味着与缺乏 AI 专业知识的利益相关者合作。这使得我们很难找到一个合适的项目、准确估计项目的时间和投资回报以及设定预期。此外，AI 项目的高度迭代特性导致了项目管理中的特殊挑战：当你无法提前知道需要多长时间才能达到目标精度时，如何才能提出一个构建系统的计划？即使系统已经达到目标，进一步的迭代可能是必要的，目的是应对部署后可能发生的漂移问题。
虽然在人工智能领域找工作与在其他领域找工作类似，但也有一些区别。许多公司仍在努力弄清楚他们需要哪些人工智能技能，以及如何雇佣拥有这些技能的人。你实践过的事情可能和面试官看到的有很大的不同，你可能更需要向潜在雇主介绍你工作中的一些细节。

纵观这些步骤，一个可以相互支持的社区也是一个很大的帮助。拥有一群可以帮助你的朋友和盟友（当然你也努力去帮助他们）会让这条路更好走。无论你是刚刚迈出人生的第一步，还是已经在这条路上走了好几年，一个可以共同进步的社区对你来说都是大有裨益的。

我很高兴能与你们所有人一起发展全球人工智能社区，包括帮助我们社区的每个人发展他们的职业生涯。我将在接下来的几周更深入地探讨这些话题。

在上周的来信中，我讨论了关于在人工智能领域建立职业生涯的关键步骤：学习技术技能、开展项目实践和寻找工作，所有这些都是通过成为 AI 社区的一员为支撑的。在本周的来信中，我想更深入地探讨第一步——学习技术技能。

在人工智能领域发表的论文比任何人一生能读到的都要多。因此，在你努力学习的过程中，选择一个专注的方向是至关重要的。我认为机器学习技术行业中最重要的主题是：

基础机器学习技术。例如，了解线性回归、逻辑回归、神经网络、决策树、聚类和异常检测等模型很重要。除了特定模型之外，更重要的是了解机器学习如何及为什么工作的核心概念，例如偏差/方差、损失函数、正则化、优化算法和错误分析。
深度学习。这已经占据了机器学习的很大一部分，如果不了解它，就很难在该领域出类拔萃！了解神经网络的基础知识、使其运作的实用技能（如超参数调整）、卷积网络、序列模型和 transformer 都是非常重要的。
与机器学习相关的数学知识。关键内容包括线性代数（向量、矩阵和它们的各种使用）以及概率和统计学（包括离散和连续概率、标准概率分布、基本规则，如独立性和贝叶斯定理，以及假设测试）。此外，探索性数据分析（exploratory data analysis, EDA，使用可视化和其他方法系统探索数据集）是一种被低估的技术。我发现 EDA 在以数据为中心的人工智能开发中特别实用，在这种开发中，分析错误和获得见解可以真正帮助推动进步！最后，对微积分的基本直观理解也会对你有所帮助。在之前的一封信中，我描述了学好机器学习所需的数学知识是如何随之变化的。例如，尽管有些任务需要微积分，但改进后的自动微分软件使发明和实现新的神经网络架构成为可能，且无需进行任何微积分操作。这在十年前几乎是不可能的。
软件开发。虽然你只需要机器学习建模技能就可以找到工作并做出巨大贡献，但如果你同时能编写好的软件来实现复杂的人工智能系统，那么你的工作机会就会进一步增加。这些技能包括编程基础知识、数据结构（尤其是与机器学习相关的数据结构，如数据帧）、算法（包括与数据库和数据操作相关的算法）、软件设计、熟悉 Python 以及熟悉关键库（如 TensorFlow 或 PyTorch）和 scikit-learn。

我们有很多东西要学！即使你掌握了这份清单中的所有内容，我也希望你能继续学习，继续加深你的技术知识。我认识许多机器学习工程师，他们在很多领域，例如应用领域（如自然语言处理或计算机视觉）或技术领域（如概率图形模型或构建可扩展的软件系统）都 A 得了更高级的技能。

如何获得这些技能？互联网上有很多好的内容，理论上阅读几十个网页都是很有帮助的。但是，当你的目标是深入理解时，阅读不连贯的网页其实是低效的，因为它们往往会相互重复、使用不一致的术语（这会减慢你的学习速度）、内容质量参差不齐等。这就是为什么一门好的课程——在这门课程中，一系列学习材料被组织成一种连贯和逻辑的形式——往往是掌握一个有意义的知识体系最有效的方式。当你吸收了课程中的可用知识后，你可以转向研究论文和其他资源。

最后，请记住，没有人能在一个周末甚至一个月内把他们需要知道的一切塞满大脑。我认识的每一个擅长机器学习的人都是终身学习者。事实上，考虑到我们的领域变化如此之快，如果你想跟上，除了继续学习之外别无他法。如何保持多年稳定的学习节奏？我写过关于“习惯的价值”的文章（The Best Way to Build a New Habit）。如果你养成了每周学习一会的习惯，就能用更少的努力获取显著的进步。

在最近的两封信中，我谈及了有关在人工智能领域发展职业生涯的内容，并分享了获得技术技能的技巧。今天，我想着重讨论一下职业生涯中的一个重要步骤：项目实践。

不言而喻的是，我们应当只从事负责任、合乎道德、有益于大众的项目。但在这些限制下我们依然有很多选择。此前我提到过如何识别和界定人工智能项目。本周的来信和下周的来信会有不同的重点：挑选和执行项目时要着眼于职业发展。

一个富有成果的职业生涯将包括许多项目，我们希望随着时间的推移这些项目能在范围、复杂性和影响力方面不断扩大。因此，从小处着手是较为有利的。利用早期项目进行学习，随着技能的增长，逐步迈向更大的项目。

当你开始创业时，不要寄希望于别人会把好的想法或资源放在盘子里递给你。许多人都是从利用业余时间做一些小项目开始的。随着最初的成功，即便是微小的成功，不断提高的技能也提升了你提出更好想法的能力，并且更容易说服他人帮助你攻克更大的项目。

如果你没有任何项目想法呢？可以考虑从以下几点入手：

加入现有项目。如果你遇到其他有想法的人，请询问是否能加入他们的项目。
保持阅读和与人交谈。每当我花大量时间阅读、学习课程或与领域专家交谈时，我就会迸发出新的灵感。相信你也会的。
关注应用领域。许多研究人员正在努力推进基本的人工智能技术——比如，通过发明下一代 transformers 或进一步扩大语言模型——虽然这是一个令人兴奋的方向，但很切实难做到。但是，机器学习尚未涉足的各种应用是潜力巨大的！幸运的是，我能够将神经网络应用于从无人驾驶直升机到在线广告的所有领域，部分原因是我是在很少有人开发这些应用程序的时候加入的。如果你所在的公司或学校关心某个特定的应用程序，请有针对性地探索机器学习的可能性。这可以让你第一眼看到一个潜在的、其他人还没有做过的创造性应用——一个你可以进行独特操作的应用。
开发副业。即使你拥有一份全职工作，利用业余时间从事一个有趣的项目，不管这个项目最终能不能有大发展，都可以帮你激发创造力，并加强和其他人工智能开发者的合作。当我还是一名全职教授时，从事在线教育并不是我“工作”的一部分，从事研究和授课理论上才是我的本职工作。但出于对教育的热情，这成了我的一个有趣的爱好。早期在家录制视频的经历帮助我后来以更实质性的方式从事在线教育。硅谷有很多创业公司的故事，这些创业公司都是依托辅助项目起步的。只要不与你的雇主产生冲突，这些项目就可以成为重要事情的垫脚石。

如果你有一些项目想法，应该选择哪一个呢？以下是你需要考虑的因素的快速清单：

这个项目会帮助你在技术上成长吗？理想情况下，它应该具有足够的挑战性来拓展你的技能，但也不能太困难，以至于你几乎没有成功的机会。这将使你走上掌握更大技术复杂性的道路。
你有好的队友一起工作吗？如果没有，有人可以和你进行讨论吗？我们从周围的人身上学到了很多，优秀的合作者将对你的成长产生巨大影响。
它能成为垫脚石吗？如果项目获得成功，其技术复杂性和/或业务影响是否会使其成为大型项目的重要垫脚石？（如果这个项目比你以前做过的要大，那么它很有可能成为这样一个垫脚石。）

最后，避免分析瘫痪。耗费一个月的时间来决定是否要完成一个只需一周时间就能完成的项目是没有意义的。在你的职业生涯中，你将从事多个项目，因此你将有足够的机会完善你的思想，了解哪些是值得的。考虑到大量可能的人工智能项目，与其使用传统的“准备、瞄准、发射”方法，你更可以通过“准备、发射、瞄准”的步骤来加快进度。

"""
```

#### 二、项目实战

##### 2.1 环境设置

安装必须的 Python 库并且准备好后续内容所需要的 API-KEY

* Cohere 获取 embedding
* dotenv 库是用来检查环境变量的~
* numpy 对数据进行处理
* warnings 控制警告信息

```python
import os
from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # 读取本地的 .env 文件
```

```python
import cohere

import numpy as np
import warnings
warnings.filterwarnings('ignore') # 忽略不必要的警告信息
```

##### 2.2 数据处理

跟之前课程学到的一样，我们通过下面的步骤对数据完成处理
1. 分块
2. 生成 embedding
3. 构建语义索引

###### 2.2.1 分块 Chunking

```python
# 将文本拆分成段落列表
texts = text.split('\n\n')

# 移除空格和换行符
texts = np.array([t.strip(' \n') for t in texts if t])
```

现在，让我们看一下前三个分块。

```python
print(texts[:3])
```

```python
# 将文本拆分成段落列表
texts_zh = text_zh.split('\n\n')

# 移除空格和换行符
texts_zh = np.array([t.strip(' \n') for t in texts_zh if t])
print(texts_zh[:3])
```

###### 2.2.2 生成 embedding

接下来，我们用 Cohere 生成文本的 embedding

```python
co = cohere.Client(os.environ["COHERE_API_KEY"])

# 获取 embedding
response = co.embed(
    texts=texts.tolist(),
).embeddings
```

```python
response_zh = co.embed(
    texts=texts_zh.tolist(),
    model="embed-multilingual-v2.0"
).embeddings
```

###### 2.2.3构建检索索引

导入对应 Python 库。
Annoy 向量搜索库。
NumPy，Pandas 用来做数据处理。

```python
from annoy import AnnoyIndex
import numpy as np
import pandas as pd
```

这里把 embedding 变成了一个 NumPy 数组。然后建了一个新的向量索引。并将向量插入其中，最后构建它并保存到文件中。

```python
# 将返回的响应转成 array 的数据格式，并且同时对 embedding 的维度进行校验，确保一致
embeds = np.array(response)

# 根据 embedding 的大小创建索引
search_index = AnnoyIndex(embeds.shape[1], 'angular')
# 将 embeddings 添加到搜索索引中
for i in range(len(embeds)):
    search_index.add_item(i, embeds[i])

search_index.build(10) # 10 trees
search_index.save('test.ann')
```

```python
# 将返回的响应转成 array 的数据格式，并且同时对 embedding 的维度进行校验，确保一致
embeds_zh = np.array(response_zh)

# 根据 embedding 的大小创建索引
search_index_zh = AnnoyIndex(embeds_zh.shape[1], 'angular')
# 将 embeddings 添加到搜索索引中
for i in range(len(embeds_zh)):
    search_index_zh.add_item(i, embeds_zh[i])

search_index_zh.build(10) # 10 trees
search_index_zh.save('test_zh.ann')
```

##### 2.3 搜索文章

接下来让我们定义一个函数来对吴恩达老师的文章进行检索。

我们用一个 query 在这个数据集上进行搜索。为了做到这一点，这些步骤正是我们过去所见到的：
1. 对 query 生成 embedding
2. 在文档索引中进行向量检索
3. 比较 query 与文本中每个段落的 embedding 相似度，
4. 返回按照相似度排序的结果。

```python
def search_andrews_article(query):
    """
    根据给定的 query，检索与吴恩达老师文章中与之最相似的内容。

    参数:
    query (str): 用户的查询字符串。

    返回:
    search_results (list): 与查询最相似的文章列表。

    """

    # 获取 query 的 embeddings
    query_embed = co.embed(texts=[query]).embeddings

    # 检索最近的 embedding 结果
    similar_item_ids = search_index.get_nns_by_vector(query_embed[0],
                                                    10,
                                                  include_distances=True)

    # 从文本中获取搜索结果
    search_results = texts[similar_item_ids[0]]

    return search_results
```

```python
def search_andrews_article_zh(query):
    """
    根据给定的 query，检索与吴恩达老师文章中与之最相似的内容。

    参数:
    query (str): 用户的查询字符串。

    返回:
    search_results (list): 与查询最相似的文章列表。

    """

    # 获取 query 的 embeddings
    query_embed = co.embed(texts=[query], model='embed-multilingual-v2.0').embeddings

    # 检索最近的 embedding 结果（使用不同的索引）
    similar_item_ids = search_index_zh.get_nns_by_vector(query_embed[0],
                                                    10,
                                                  include_distances=True)

    # 从文本中获取搜索结果
    search_results = texts_zh[similar_item_ids[0]]

    return search_results
```

现在我们可以向这个搜索系统提问，我们都很想知道吴恩达老师对此会有什么看法。

在这里我们返回了第一个结果。这是一个很长的段落，与我们的问题匹配度最高。这里提到了即使在全职工作的情况下，也可以开发副业项目。这样的项目，无论最终是否能发展成更大的事物，都能激发我们的创造力。

```python
results = search_andrews_article(
    "Are side projects a good idea when trying to build a career in AI?"
)

print(results[0])
```

```python
results = search_andrews_article_zh(
    "在你开始探索人工智能的学习之旅时，实战项目对你的学习成效有多大的促进作用？"
)

print(results[0])
```

下面是英文结果对应的中文片段

```python
context_zh = """
加入现有项目。如果你遇到其他有想法的人，请询问是否能加入他们的项目。
保持阅读和与人交谈。每当我花大量时间阅读、学习课程或与领域专家交谈时，我就会迸发出新的灵感。相信你也会的。
关注应用领域。许多研究人员正在努力推进基本的人工智能技术——比如，通过发明下一代 transformers 或进一步扩大语言模型——虽然这是一个令人兴奋的方向，但很切实难做到。但是，机器学习尚未涉足的各种应用是潜力巨大的！幸运的是，我能够将神经网络应用于从无人驾驶直升机到在线广告的所有领域，部分原因是我是在很少有人开发这些应用程序的时候加入的。如果你所在的公司或学校关心某个特定的应用程序，请有针对性地探索机器学习的可能性。这可以让你第一眼看到一个潜在的、其他人还没有做过的创造性应用——一个你可以进行独特操作的应用。
开发副业。即使你拥有一份全职工作，利用业余时间从事一个有趣的项目，不管这个项目最终能不能有大发展，都可以帮你激发创造力，并加强和其他人工智能开发者的合作。当我还是一名全职教授时，从事在线教育并不是我“工作”的一部分，从事研究和授课理论上才是我的本职工作。但出于对教育的热情，这成了我的一个有趣的爱好。早期在家录制视频的经历帮助我后来以更实质性的方式从事在线教育。硅谷有很多创业公司的故事，这些创业公司都是依托辅助项目起步的。只要不与你的雇主产生冲突，这些项目就可以成为重要事情的垫脚石。

如果你有一些项目想法，应该选择哪一个呢？以下是你需要考虑的因素的快速清单：
"""
```

这就是这篇长篇文章的核心答案。这是一个展示如何利用大型语言模型回答问题的优秀示例。我们可以将问题提交给模型，让它为我们提取出相关的信息。下面，让我们来实践一下。

##### 2.4 生成回复

我们将创建一个新函数，用于向吴恩达老师提出问题。在此函数中，我们会设定一个问题，并设置"num_generations=1"。

我们会先进行搜索，获取文章的相关上下文。简单起见我们选择只使用一个结果作为 prompt。例如，我们可能会使用这样的提示：“摘自吴恩达老师的文章《如何规划 AI 领域的职业生涯》。”通常，提供给模型的上下文越多，模型完成任务的效果就越好。

在此步骤中，我们将注入文章的段落作为上下文，即。

然后，我们向模型提出问题，要求它从提供的文本中提取答案。如果答案不在文本中，模型应告知我们答案不可得。

接下来，我们定义了要发送给模型的预测提示。使用"co.generate"函数，我们传入 prompt，并设置 max_tokens=70。

在某些情况下，我们可能会选择使用较长的模型。例如，我们可能会选择使用名为"command nightly"的模型。这是 Cohere 公司的生成模型，更新速度最快。因此，如果你使用"command nightly"，你将使用平台上最新的模型。虽然这些模型可能是实验性的，但它们通常是最新的，也是最好的。

最后，我们返回模型的生成结果 "prediction.generations"

```python
def ask_andrews_article(question, num_generations=1):
    """
    根据给定的问题，从吴恩达老师的文章中生成答案。

    参数:
    question (str): 用户的 query。
    num_generations (int): 生成答案的次数，默认为1。

    返回:
    prediction.generations (list): 生成的答案列表。

    """

    # 检索文章
    results = search_andrews_article_zh(question)

    # 获取最佳结果
    context = results[0]

    # 准备 prompt
    prompt = f"""
    Excerpt from the article titled "How to Build a Career in AI"
    by Andrew Ng:
    {context}
    Question: {question}

    Extract the answer of the question from the text provided.
    If the text doesn't contain the answer,
    reply that the answer is not available."""

    # 生成预测
    prediction = co.generate(
        prompt=prompt,
        max_tokens=70,
        model="command-nightly",
        temperature=0.5,
        num_generations=num_generations
    )

    return prediction.generations
```

```python
def ask_andrews_article_zh(question, num_generations=1):
    """
    根据给定的问题，从吴恩达老师的文章中生成答案。

    参数:
    question (str): 用户的 query。
    num_generations (int): 生成答案的次数，默认为1。

    返回:
    prediction.generations (list): 生成的答案列表。

    """

    # 检索文章
    results = search_andrews_article_zh(question)

    # 获取最佳结果
    context = results[0] # 中文效果有点差，可以手动指定 context 为英文的中文内容

    # 准备 prompt
    prompt = f"""

    摘自吴恩达老师的文章《如何规划 AI 领域的职业生涯》：
    {context}
    问题：{question}

    从提供的文本中提取问题的答案。
    如果文本不包含答案，
    回答答案不可用。"""
    # 生成预测
    prediction = co.generate(
        prompt=prompt,
        max_tokens=70,
        model="command-nightly",
        temperature=0.5,
        num_generations=num_generations
    )

    return prediction.generations
```

现在，让我们来向模型提问。

```python
results = ask_andrews_article(
    "Are side projects a good idea when trying to build a career in AI?",

)

print(results[0])
```

```python
results = ask_andrews_article_zh(
    "在你开始探索人工智能的学习之旅时，实战项目对你的学习成效有多大的促进作用？"

)

print(results[0])
```

这不仅仅是一个搜索练习，更是一个结合搜索和语言模型的对话练习。

这就是一个快速展示如何使用它的例子。你可以试着向它提问，有些问题可能需要稍微调整提问方式。这里给出一些高级应用的示例。

许多创新者正在尝试新的应用，例如，他们会向 Lex Fridman 的播客提出问题，这正是我们刚刚介绍的流程。他们会对播客的全文进行语义搜索。这种方法也被应用于安德鲁·胡伯曼的播客。你甚至可以在 YouTube 视频和书籍的文字记录中看到这种应用。因此，人们正在利用大型语言模型构建这样的应用，通常是通过搜索和生成的方式实现的，你也可以通过重新排名来优化搜索组件。现在，你可以暂停一下，尝试一下自己运行代码，并更改你想向模型提出的问题，或者获取你感兴趣的另一个数据集。你并不总是需要复制代码，这只是一个快速的示例。

如果你计划进行大规模的项目，可以考虑使用如
LlamaIndex 和 LangChain 等工具，这些工具可以帮助你从 PDF 文件中提取文本。此外，"num_generations"参数也是一个重要的考虑因素。在开发过程中，如果你想要测试模型对同一提示的多种反应，而不是每次都调用 API，那么使用"num_generations"参数是一个有效的策略。我们可以将这个参数传递给"code.generate"函数，即"num_generations=num_generations"。在提出问题时，我们可以设置"num_generations=3"。这样，我们就不仅仅得到一个结果，而是得到三个不同的生成结果。这意味着，我们提供的问题将被语言模型处理，模型将为我们提供三种不同的答案，这些答案将同时生成。

```python
results = ask_andrews_article(
    "Are side projects a good idea when trying to build a career in AI?",
    num_generations=3
)

for gen in results:
    print(gen)
    print('--')
```

```python
results = ask_andrews_article_zh(
    "在你开始探索人工智能的学习之旅时，实战项目对你的学习成效有多大的促进作用？",
    num_generations=3
)

for gen in results:
    print(gen)
    print('--')
```

恭喜您完成课程！

要开始使用 Cohere LLMs 进行构建，请通过[此处](https://dashboard.cohere.ai/welcome/register?utm_source=partner&utm_medium=website&utm_campaign=DeeplearningAI)注册获取您的 API 密钥.

了解更多关于 LLMs 的信息在 Cohere 的 [LLM.University](https://LLM.University).

<!-- course-full-migration:llm-cookbook:必修四-3 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第三章 文档分割

### 第三章 文档分割

 - [一、配置环境](#一、配置环境)
 - [二、文档分割重要性](#二、文档分割重要性)
 - [三、文档分割方式](#三、文档分割方式)
     - [3.1 基于字符的分割方式](#3.1-基于字符的分割方式)
     - [3.2 基于token的分割](#3.2-基于token的分割)
     - [3.3 分割Markdown文档](#3.3-分割Markdown文档)

我们刚刚讨论了如何将文档加载到标准格式中，现在我们要谈论如何将它们分割成较小的块。这听起来可能很简单，但其中有很多微妙之处会对后续工作产生重要影响。

#### 一、配置环境

```python
import os
import openai
import sys
sys.path.append('../..')

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) 

openai.api_key  = os.environ['OPENAI_API_KEY']
```

#### 二、文档分割重要性
数据加载完毕后进行分割，分割完毕后放入向量数据库，进行向量化

![image.png](/img/llm-cookbook/att/000.png)

如果直接按照单个字符进行分割，会丢失文本的语义信息，从而导致无法正确的回答问题。因此，需要尽量保持语义的完整性，分割出具有语义的块。

#### 三、文档分割方式
Langchain中文本分割器都根据chunk_size(块大小)和chunk_overlap(块与块之间的重叠大小)进行分割。

![image.png](/img/llm-cookbook/att/002.png)

* chunk_size指每个块包含的字符或Token（如单词、句子等）的数量

* chunk_overlap指两个块之间共享的字符数量，用于保持上下文的连贯性，避免分割丢失上下文信息

![image.png](/img/llm-cookbook/att/001.png)

Langchain提供多种文档分割方式，区别在怎么确定块与块之间的边界、块由哪些字符/token组成、以及如何测量块大小

##### 3.1 基于字符的分割方式
怎么分割块取决于我们的任务类型，当您拆分代码时，这一点非常明显。所以我们有一个语言文本分割器，它有一堆不同的分隔符，用于各种Python、Ruby、C 等不同语言的版本。在拆分这些文档时，考虑这些不同的语言的差异性。

```python
''' 
* RecursiveCharacterTextSplitter 递归字符文本分割
* CharacterTextSplitter 字符分割
RecursiveCharacterTextSplitter 将按不同的字符递归地分割(按照这个优先级["\n\n", "\n", " ", ""])，这样就能尽量把所有和语义相关的内容尽可能长时间地保留在同一位置
RecursiveCharacterTextSplitter需要关注的是4个参数：

* separators - 分隔符字符串数组
* chunk_size - 每个文档的字符数量限制
* chunk_overlap - 两份文档重叠区域的长度
* length_function - 长度计算函数
CharacterTextSplitter 字符分割
分隔符的参数是单个的字符串。这就会使得RecursiveCharacterTextSplitter比CharacterTextSplitter对文档切割得更加碎片化
'''
#导入文本分割器
from langchain.text_splitter import RecursiveCharacterTextSplitter, CharacterTextSplitter
```

```python
chunk_size = 26 #设置块大小
chunk_overlap = 4 #设置块重叠大小
```

```python
#初始化文本分割器
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
)
```

```python
#使用递归字符文本分割器
text2 = "abcdefghijklmnopqrstuvwxyzabcdefg"
r_splitter.split_text(text2)
```

```python
text3 = "a b c d e f g h i j k l m n o p q r s t u v w x y z"#测试文本
r_splitter.split_text(text3)
```

第二块是从'wxyz'开始的，刚好是我们设定的块重叠大小

```python
#字符文本分割器
c_splitter.split_text(text3)
```

可以看到字符分割器没有分割这个文本，因为字符文本分割器默认以换行符为分隔符，因此需要设置空格为分隔符。

```python
# 设置空格分隔符
c_splitter = CharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap,
    separator=' '
)
c_splitter.split_text(text3)
```

```python
# 递归分割长段落
some_text1 = """When writing documents, writers will use document structure to group content. \
This can convey to the reader, which idea's are related. For example, closely related ideas \
are in sentances. Similar ideas are in paragraphs. Paragraphs form a document. \n\n  \
Paragraphs are often delimited with a carriage return or two carriage returns. \
Carriage returns are the "backslash n" you see embedded in this string. \
Sentences have a period at the end, but also, have a space.\
and words are separated by space."""
```

```python
len(some_text1)
```

```python
# 中文版
some_text2 = """在编写文档时，作者将使用文档结构对内容进行分组。 \
    这可以向读者传达哪些想法是相关的。 例如，密切相关的想法\
    是在句子中。 类似的想法在段落中。 段落构成文档。 \n\n\
    段落通常用一个或两个回车符分隔。 \
    回车符是您在该字符串中看到的嵌入的“反斜杠 n”。 \
    句子末尾有一个句号，但也有一个空格。\
    并且单词之间用空格分隔"""
```

```python
len(some_text2)
```

```python
''' 
依次传入分隔符列表，分别是双换行符、单换行符、空格、空字符，
因此在分割文本时，首先会采用双分换行符进行分割，同时依次使用其他分隔符进行分割
'''

c_splitter = CharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=0,
    separator=' '
)
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=450,
    chunk_overlap=0,
    separators=["\n\n", "\n", " ", ""]
)
```

```python
#分割结果
r_splitter.split_text(some_text1)
```

```python
r_splitter.split_text(some_text2)
```

```python
#如果需要按照句子进行分隔，则还要用正则表达式添加一个句号分隔符
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=0,
    separators=["\n\n", "\n", "(?<=\. )", " ", ""]
)
r_splitter.split_text(some_text1)
```

```python
r_splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=0,
    separators=["\n\n", "\n", "(?<=\. )", " ", ""]
)
r_splitter.split_text(some_text2)
```

这就是递归字符文本分割器名字中“递归”的含义，总的来说，我们更建议在通用文本中使用递归字符文本分割器

##### 3.2 基于token的分割
很多LLM的上下文窗口长度限制是按照Token来计数的。因此，以LLM的视角，按照Token对文本进行分隔，通常可以得到更好的结果。
通过一个实例理解基于字符分割和基于Token分割的区别

```python
# 使用token分割器进行分割，
# 将块大小设为1，块重叠大小设为0，相当于将任意字符串分割成了单个Token组成的列
from langchain.text_splitter import TokenTextSplitter
text_splitter = TokenTextSplitter(chunk_size=1, chunk_overlap=0)
text1 = "foo bar bazzyfoo"
text_splitter.split_text(text1)
```

```python
text1 = "test basecese"
text_splitter.split_text(text1)
```

可以看出token长度和字符长度不一样，token通常为4个字符

##### 3.3 分割Markdown文档
分块的目的是把具有上下文的文本放在一起，我们可以通过使用指定分隔符来进行分隔，但有些类型的文档（例如 Markdown）本身就具有可用于分割的结构（如标题）。

Markdown标题文本分割器会根据标题或子标题来分割一个Markdown文档，并将标题作为元数据添加到每个块中

```python
# 定义一个Markdown文档

from langchain.document_loaders import NotionDirectoryLoader#Notion加载器
from langchain.text_splitter import MarkdownHeaderTextSplitter#markdown分割器

markdown_document = """# Title\n\n \
## Chapter 1\n\n \
Hi this is Jim\n\n Hi this is Joe\n\n \
### Section \n\n \
Hi this is Lance \n\n 
## Chapter 2\n\n \
Hi this is Molly"""
```

```python
markdown_document = """# Title\n\n \
## 第一章\n\n \
李白乘舟将欲行\n\n 忽然岸上踏歌声\n\n \
### Section \n\n \
桃花潭水深千尺 \n\n 
## 第二章\n\n \
不及汪伦送我情"""
```

```python
# 定义想要分割的标题列表和名称
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
```

```python
# 初始化Markdown标题文本分割器，分割Markdown文档
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
md_header_splits = markdown_splitter.split_text(markdown_document)

md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})

md_header_splits[1]
# Document(page_content='Hi this is Lance', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1', 'Header 3': 'Section'})
```

```python
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)#分割文档
md_header_splits = markdown_splitter.split_text(markdown_document)
#第一个块
md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})
```

```python
#第二个块
md_header_splits[1]
```

可以看到，每个块都包含了页面内容和元数据，元数据中记录了该块所属的标题和子标题。

我们已经了解了如何将长文档分割为语义相关的块，并且包含正确的元数据。下一步则是将这些分块后的数据移动到向量存储中，以便进行检索或生成

```python
#加载数据库的内容
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
txt = ' '.join([d.page_content for d in docs])#拼接文档
```

```python
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
#加载文档分割器
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
```

```python
md_header_splits = markdown_splitter.split_text(txt)#分割文本内容
```

```python
md_header_splits[0]#分割结果
```

## Chapter 1\n\n \
Hi this is Jim\n\n Hi this is Joe\n\n \
### Section \n\n \
Hi this is Lance \n\n 
## Chapter 2\n\n \
Hi this is Molly"""
```

```python
markdown_document = """# Title\n\n \
## 第一章\n\n \
李白乘舟将欲行\n\n 忽然岸上踏歌声\n\n \
### Section \n\n \
桃花潭水深千尺 \n\n 
## 第二章\n\n \
不及汪伦送我情"""
```

```python
# 定义想要分割的标题列表和名称
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
```

```python
# 初始化Markdown标题文本分割器，分割Markdown文档
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
md_header_splits = markdown_splitter.split_text(markdown_document)

md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})

md_header_splits[1]
# Document(page_content='Hi this is Lance', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1', 'Header 3': 'Section'})
```

```python
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)#分割文档
md_header_splits = markdown_splitter.split_text(markdown_document)
#第一个块
md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})
```

```python
#第二个块
md_header_splits[1]
```

可以看到，每个块都包含了页面内容和元数据，元数据中记录了该块所属的标题和子标题。

我们已经了解了如何将长文档分割为语义相关的块，并且包含正确的元数据。下一步则是将这些分块后的数据移动到向量存储中，以便进行检索或生成

```python
#加载数据库的内容
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
txt = ' '.join([d.page_content for d in docs])#拼接文档
```

```python
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
#加载文档分割器
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
```

```python
md_header_splits = markdown_splitter.split_text(txt)#分割文本内容
```

```python
md_header_splits[0]#分割结果
```

## Chapter 1\n\n \
Hi this is Jim\n\n Hi this is Joe\n\n \
### Section \n\n \
Hi this is Lance \n\n 
## Chapter 2\n\n \
Hi this is Molly"""
```

```python
markdown_document = """# Title\n\n \
## 第一章\n\n \
李白乘舟将欲行\n\n 忽然岸上踏歌声\n\n \
### Section \n\n \
桃花潭水深千尺 \n\n 
## 第二章\n\n \
不及汪伦送我情"""
```

```python
# 定义想要分割的标题列表和名称
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
]
```

```python
# 初始化Markdown标题文本分割器，分割Markdown文档
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
md_header_splits = markdown_splitter.split_text(markdown_document)

md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})

md_header_splits[1]
# Document(page_content='Hi this is Lance', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1', 'Header 3': 'Section'})
```

```python
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)#分割文档
md_header_splits = markdown_splitter.split_text(markdown_document)
#第一个块
md_header_splits[0]
# Document(page_content='Hi this is Jim  \nHi this is Joe', metadata={'Header 1': 'Title', 'Header 2': 'Chapter 1'})
```

```python
#第二个块
md_header_splits[1]
```

可以看到，每个块都包含了页面内容和元数据，元数据中记录了该块所属的标题和子标题。

我们已经了解了如何将长文档分割为语义相关的块，并且包含正确的元数据。下一步则是将这些分块后的数据移动到向量存储中，以便进行检索或生成

```python
#加载数据库的内容
loader = NotionDirectoryLoader("docs/Notion_DB")
docs = loader.load()
txt = ' '.join([d.page_content for d in docs])#拼接文档
```

```python
headers_to_split_on = [
    ("#", "Header 1"),
    ("##", "Header 2"),
]
#加载文档分割器
markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on
)
```

```python
md_header_splits = markdown_splitter.split_text(txt)#分割文本内容
```

```python
md_header_splits[0]#分割结果
```

<!-- course-full-migration:llm-cookbook:必修四-7 -->
## 吴恩达 LLM 课程 · 使用 LangChain 访问私有数据 · 第七章、聊天 Chat

### 第七章、聊天 Chat

 - [一、环境配置](#一、环境配置)
 - [二、记忆（Memory）](#二、记忆（Memory）)
 - [三、对话检索链（ConversationalRetrievalChain）](#三、对话检索链（ConversationalRetrievalChain）)
 - [四、创建一个适用于您文档的聊天机器人](#四、创建一个适用于您文档的聊天机器人)
 - [五、创建聊天机器人](#五、创建聊天机器人)
 - [六、致谢](#六、致谢)

回想一下检索增强生成 (retrieval augmented generation，RAG) 的整体工作流程：

![overview.jpeg](/img/llm-cookbook/att/004.jpg)

我们已经接近完成一个功能性的聊天机器人了。我们讨论了`文档加载`、`切分`、`存储`和`检索`。我们展示了如何使用`检索 QA`链在 Q+A 中使用`检索`生成输出。

我们的机器人已经可以回答问题了，但还无法处理后续问题，无法进行真正的对话。好消息是，在本章中，我们将解决这个问题。

我们现在将创建一个问答聊天机器人。它与之前非常相似，但我们将添加聊天历史的功能。这是您之前进行的任何对话或消息。这将使机器人在尝试回答问题时能够考虑到聊天历史的上下文。所以，如果您继续提问，它会知道您想谈论什么。

#### 一、环境配置

```python
import os
import openai
import sys
sys.path.append('../..')

import panel as pn  # GUI
pn.extension()

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv()) # read local .env file

openai.api_key  = os.environ['OPENAI_API_KEY']
```

以下代码是为了 openai LLM 版本备案，直至其被弃用（于 2023 年 9 月）。LLM 响应通常会有所不同，但在使用不同模型版本时，这种差异可能会更明显。

```python
import datetime
current_date = datetime.datetime.now().date()
if current_date < datetime.date(2023, 9, 2):
    llm_name = "gpt-3.5-turbo-0301"
else:
    llm_name = "gpt-3.5-turbo"
print(llm_name)
```

如果您想在 `Lang Chain plus` 平台上进行实验：

- 前往 langchain plus 平台并注册

- 从您的帐户设置创建 api 密钥

- 在下面的代码中使用此 api 密钥

```python
#import os
#os.environ["LANGCHAIN_TRACING_V2"] = "true"
#os.environ["LANGCHAIN_ENDPOINT"] = "https://api.langchain.plus"
#os.environ["LANGCHAIN_API_KEY"] = "..."
```

```python
# 加载向量库，其中包含了所有课程材料的 Embedding。
from langchain.vectorstores import Chroma
from langchain.embeddings.openai import OpenAIEmbeddings
persist_directory = 'docs/chroma/'
embedding = OpenAIEmbeddings(model='text-embedding-3-small')
vectordb = Chroma(persist_directory=persist_directory, embedding_function=embedding)
```

```python
# 对向量库进行基本的相似度搜索
question = "What are major topics for this class?"
docs = vectordb.similarity_search(question,k=3)
len(docs)
```

```python
question = "这门课的主要内容是什么？"
docs = vectordb.similarity_search(question,k=3)
len(docs)
```

```python
from langchain.chat_models.openai import ChatOpenAI
llm = ChatOpenAI(model_name=llm_name, temperature=0)
llm.predict("Hello world!")
```

```python
# 初始化一个 prompt 模板，创建一个检索 QA 链，然后传入一个问题并得到一个结果。
# 构建 prompt
from langchain.prompts import PromptTemplate
template = """Use the following pieces of context to answer the question at the end. If you don't know the answer, just say that you don't know, don't try to make up an answer. Use three sentences maximum. Keep the answer as concise as possible. Always say "thanks for asking!" at the end of the answer. 
{context}
Question: {question}
Helpful Answer:"""
QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"],template=template,)

# 运行 chain
from langchain.chains.retrieval_qa.base import RetrievalQA
question = "Is probability a class topic?"
qa_chain = RetrievalQA.from_chain_type(llm,
                                       retriever=vectordb.as_retriever(),
                                       return_source_documents=True,
                                       chain_type_kwargs={"prompt": QA_CHAIN_PROMPT})

result = qa_chain({"query": question})
result["result"]
```

```python
# 构建 prompt
from langchain.prompts import PromptTemplate
template = """使用以下上下文来回答最后的问题。如果你不知道答案，就说你不知道，不要试图编造答案。最多使用三句话。尽量使答案简明扼要。总是在回答的最后说“谢谢你的提问！”。
{context}
问题: {question}
有用的回答:"""
QA_CHAIN_PROMPT = PromptTemplate(input_variables=["context", "question"],template=template,)

# 运行 chain
from langchain.chains import RetrievalQA
question = "概率是课堂主题吗？"
qa_chain = RetrievalQA.from_chain_type(llm,
                                       retriever=vectordb.as_retriever(),
                                       return_source_documents=True,
                                       chain_type_kwargs={"prompt": QA_CHAIN_PROMPT})

result = qa_chain({"query": question})
result["result"]
```

#### 二、记忆（Memory）

现在让我们更进一步，添加一些记忆功能。

我们将使用 `ConversationBufferMemory`。它保存聊天消息历史记录的列表，这些历史记录将在回答问题时与问题一起传递给聊天机器人，从而将它们添加到上下文中。

需要注意的是，我们之前讨论的上下文检索等方法，在这里同样可用。 

```python
from langchain.memory import ConversationBufferMemory
memory = ConversationBufferMemory(
    memory_key="chat_history", # 与 prompt 的输入变量保持一致。
    return_messages=True # 将以消息列表的形式返回聊天记录，而不是单个字符串
)
```

#### 三、对话检索链（ConversationalRetrievalChain）

在检索 QA 链的基础上，对话检索链添加了新步骤，将历史记录和新问题压缩为一个独立的问题，并在向量库中进行相关文档的查找。此外，当有多个答案时，内存记录下所有答案。我们在运行和观察其效果后，可以在UI中查看具体细节。 

对话检索链（ConversationalRetrievalChain）在 QA 检索链的基础上增加了一个新的环节，而不仅仅是 memery。

具体来说，它增加了一个步骤，该步骤将历史记录和新问题浓缩为一个独立的问题，并将其传递给向量存储器以查找相关文档。

我们将在运行后在用户界面中查看其效果。但现在，让我们来试试。我们可以提出一个问题。这是没有任何历史记录的，看看我们得到的结果。然后我们可以针对答案提出一个后续问题。这和之前一样。所以我们问，概率是一个类主题吗？我们会得到一些答案。

```python
from langchain.chains.conversational_retrieval.base import ConversationalRetrievalChain
retriever=vectordb.as_retriever()
qa = ConversationalRetrievalChain.from_llm(
    llm,
    retriever=retriever,
    memory=memory
)
```

```python
question = "Is probability a class topic?"
result = qa({"question": question})
print(result['answer'])
```

```python
question = "概率是一个课堂主题吗？"
result = qa({"question": question})
print(result['answer'])
```

```python
question = "why are those prerequesites needed?"
result = qa({"question": question})
print(result['answer'])
```

```python
question = "为什么需要这些先决条件？"
result = qa({"question": question})
print(result['answer'])
```

#### 四、创建一个适用于您文档的聊天机器人

```python
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter, RecursiveCharacterTextSplitter
from langchain.vectorstores import DocArrayInMemorySearch
from langchain.document_loaders import TextLoader
from langchain.chains.retrieval_qa.base import RetrievalQA
from langchain.memory import ConversationBufferMemory
from langchain.chat_models.openai import ChatOpenAI
from langchain.document_loaders import TextLoader
from langchain.document_loaders import PyPDFLoader
```

跟视频拍摄相比，聊天机器人代码已进行了一些更新。图形用户界面的外观也因运行平台而异。

```python
def load_db(file, chain_type, k):
    """
    该函数用于加载 PDF 文件，切分文档，生成文档的嵌入向量，创建向量数据库，定义检索器，并创建聊天机器人实例。

    参数:
    file (str): 要加载的 PDF 文件路径。
    chain_type (str): 链类型，用于指定聊天机器人的类型。
    k (int): 在检索过程中，返回最相似的 k 个结果。

    返回:
    qa (ConversationalRetrievalChain): 创建的聊天机器人实例。
    """
    # 载入文档
    loader = PyPDFLoader(file)
    documents = loader.load()
    # 切分文档
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    docs = text_splitter.split_documents(documents)
    # 定义 Embeddings
    embeddings = OpenAIEmbeddings(model='text-embedding-3-small')
    # 根据数据创建向量数据库
    db = DocArrayInMemorySearch.from_documents(docs, embeddings)
    # 定义检索器
    retriever = db.as_retriever(search_type="similarity", search_kwargs={"k": k})
    # 创建 chatbot 链，Memory 由外部管理
    qa = ConversationalRetrievalChain.from_llm(
        llm=ChatOpenAI(model_name=llm_name, temperature=0), 
        chain_type=chain_type, 
        retriever=retriever, 
        return_source_documents=True,
        return_generated_question=True,
    )
    return qa 
```

```python
import panel as pn
import param

# 用于存储聊天记录、回答、数据库查询和回复
class cbfs(param.Parameterized):
    chat_history = param.List([])
    answer = param.String("")
    db_query  = param.String("")
    db_response = param.List([])
    
    def __init__(self,  **params):
        super(cbfs, self).__init__( **params)
        self.panels = []
        self.loaded_file = "docs/cs229_lectures/MachineLearning-Lecture01.pdf"
        self.qa = load_db(self.loaded_file,"stuff", 4)
    
    # 将文档加载到聊天机器人中
    def call_load_db(self, count):
        """
        count: 数量
        """
        if count == 0 or file_input.value is None:  # 初始化或未指定文件 :
            return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")
        else:
            file_input.save("temp.pdf")  # 本地副本
            self.loaded_file = file_input.filename
            button_load.button_style="outline"
            self.qa = load_db("temp.pdf", "stuff", 4)
            button_load.button_style="solid"
        self.clr_history()
        return pn.pane.Markdown(f"Loaded File: {self.loaded_file}")

    # 处理对话链
    def convchain(self, query):
        """
        query: 用户的查询
        """
        if not query:
            return pn.WidgetBox(pn.Row('User:', pn.pane.Markdown("", width=600)), scroll=True)
        result = self.qa({"question": query, "chat_history": self.chat_history})
        self.chat_history.extend([(query, result["answer"])])
        self.db_query = result["generated_question"]
        self.db_response = result["source_documents"]
        self.answer = result['answer'] 
        self.panels.extend([
            pn.Row('User:', pn.pane.Markdown(query, width=600)),
            pn.Row('ChatBot:', pn.pane.Markdown(self.answer, width=600, styles={'background-color': '#F6F6F6'}))
        ])
        inp.value = ''  # 清除时清除装载指示器
        return pn.WidgetBox(*self.panels,scroll=True)
    
    # 获取最后发送到数据库的问题
    @param.depends('db_query ', )
    def get_lquest(self):
        if not self.db_query :
            return pn.Column(
                pn.Row(pn.pane.Markdown(f"Last question to DB:", styles={'background-color': '#F6F6F6'})),
                pn.Row(pn.pane.Str("no DB accesses so far"))
            )
        return pn.Column(
            pn.Row(pn.pane.Markdown(f"DB query:", styles={'background-color': '#F6F6F6'})),
            pn.pane.Str(self.db_query )
        )
    
    # 获取数据库返回的源文件
    @param.depends('db_response', )
    def get_sources(self):
        if not self.db_response:
            return 
        rlist=[pn.Row(pn.pane.Markdown(f"Result of DB lookup:", styles={'background-color': '#F6F6F6'}))]
        for doc in self.db_response:
            rlist.append(pn.Row(pn.pane.Str(doc)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)

    # 获取当前聊天记录
    @param.depends('convchain', 'clr_history') 
    def get_chats(self):
        if not self.chat_history:
            return pn.WidgetBox(pn.Row(pn.pane.Str("No History Yet")), width=600, scroll=True)
        rlist=[pn.Row(pn.pane.Markdown(f"Current Chat History variable", styles={'background-color': '#F6F6F6'}))]
        for exchange in self.chat_history:
            rlist.append(pn.Row(pn.pane.Str(exchange)))
        return pn.WidgetBox(*rlist, width=600, scroll=True)
    
    # 清除聊天记录
    def clr_history(self,count=0):
        self.chat_history = []
        return 
```

#### 五、创建聊天机器人

```python
# 初始化聊天机器人
cb = cbfs() 

# 定义界面的小部件
file_input = pn.widgets.FileInput(accept='.pdf') # PDF 文件的文件输入小部件
button_load = pn.widgets.Button(name="Load DB", button_type='primary') # 加载数据库的按钮
button_clearhistory = pn.widgets.Button(name="Clear History", button_type='warning') # 清除聊天记录的按钮
button_clearhistory.on_click(cb.clr_history) # 将清除历史记录功能绑定到按钮上
inp = pn.widgets.TextInput( placeholder='Enter text here…') # 用于用户查询的文本输入小部件

# 将加载数据库和对话的函数绑定到相应的部件上
bound_button_load = pn.bind(cb.call_load_db, button_load.param.clicks)
conversation = pn.bind(cb.convchain, inp) 

jpg_pane = pn.pane.Image( './img/convchain.jpg')

# 使用 Panel 定义界面布局
tab1 = pn.Column(
    pn.Row(inp),
    pn.layout.Divider(),
    pn.panel(conversation,  loading_indicator=True, height=300),
    pn.layout.Divider(),
)
tab2= pn.Column(
    pn.panel(cb.get_lquest),
    pn.layout.Divider(),
    pn.panel(cb.get_sources ),
)
tab3= pn.Column(
    pn.panel(cb.get_chats),
    pn.layout.Divider(),
)
tab4=pn.Column(
    pn.Row( file_input, button_load, bound_button_load),
    pn.Row( button_clearhistory, pn.pane.Markdown("Clears chat history. Can use to start a new topic" )),
    pn.layout.Divider(),
    pn.Row(jpg_pane.clone(width=400))
)
# 将所有选项卡合并为一个仪表盘
dashboard = pn.Column(
    pn.Row(pn.pane.Markdown('# ChatWithYourData_Bot')),
    pn.Tabs(('Conversation', tab1), ('Database', tab2), ('Chat History', tab3),('Configure', tab4))
)
dashboard
```

请随意复制此代码并对其进行修改以添加您自己的功能。您可以通过更改 `load_db` 函数和 `convchain` 方法中的配置来尝试备用内存和检索器模型。[panel](https://panel.holoviz.org/) 和 [Param](https://param.holoviz.org/) 有许多有用的特性和小部件，可以用来扩展GUI。

#### 六、致谢

基于 panel 的聊天机器人的灵感来自 Sophia Yang, [github](https://github.com/sophiamyang/tutorials-LangChain)

<!-- course-full-migration:phyai:41-工业级-RAG系统与Agent应用开发实践-1a2f6007 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 41-工业级 RAG系统与Agent应用开发实践 · 第1讲 大模型与Agent入门_学员版

2026/6/17
1

2026/6/17
2
•
•
•
•
•

2026/6/17
3
•
•
•
•
•
•
•
•
•

2026/6/17
4
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/17
5
•
•
•
•
•
•

2026/6/17
6
•
•
•
•
•
•
•
•

2026/6/17
7
•
•
•
•
•
•

2026/6/17
8
•
•
•
•

2026/6/17
9
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/17
10
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/17
11
•
•

2026/6/17
12
•
•

2026/6/17
13
•
•
•
•
•
•
•

2026/6/17
14
•
•
•
•
•
•
•
•

2026/6/17
15
•
•
•
•

2026/6/17
16
•
•
•
•
•
•

2026/6/17
17
•
•
•
x
y
y
x
yw
yl
•
•
x

2026/6/17
18
•
•
•
•
•

2026/6/17
19
•
•
•
•
•
•
•
•
•
•
•

2026/6/17
20
✓
✓
•
•
•
✓
✓

2026/6/17
21

2026/6/17
22

2026/6/17
23
•
•

2026/6/17
24
•
•
•
•
•
•

2026/6/17
25
•
•
•

2026/6/17
26
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/17
27

<!-- course-full-migration:phyai:41-工业级-RAG系统与Agent应用开发实践-97eaaa73 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 41-工业级 RAG系统与Agent应用开发实践 · 第2讲 提示词与ReAct基础_学员版

2026/6/18
1
•
•
•
•
•
•

2026/6/18
2

2026/6/18
3
•
•
•
•
•
•
•

•

•
•


•
•

2026/6/18
4
•
•
•
•
•
•
•
用示例或伪代码让模型学习格式与逻辑。
• 在提示词中给一个思维过程的示例
• 或者使用这样的提示词分阶段推理:
“请逐步思考,并解释每一步的逻辑。”

2026/6/18
5
•
•

2026/6/18
6
Chatbot
从文本到多模态理解与生成
Agent
注重解决实际问题
RAG
知识库问答系统
•
•
•

2026/6/18
7
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/18
8
•
•
•
•

•
•

•

•
•
• 在大模型记忆有限或知识更新不及时时尤其有用

2026/6/18
9

2026/6/18
10
•
•

2026/6/18
11
•
•
•
•
•
•
•

2026/6/18
12
Plan & Solve
Plan
Action List
Exec Single Action
分步设计,逐步逼近
大模型 外部函数 外部工具API
大模型 外部工具API
•
•

2026/6/18
13
用户
上海今天天气如何
上海今天天气晴...
大模型
调用函数:get_wether
输入参数:Shanghai
上海天气信息
外部函数
Tool response message
Tool call messages
•
•
•
•
Question
Answer
Question
AnswerTool
Question
Answer Database
LLM Agent
...
session1 session2 sessionN
•
•

2026/6/18
14
...
...
embedding
insert
retrieval
Query
LLM

2026/6/18
15

2026/6/18
16
•
•

2026/6/18
17
•
•
•
•
•
•

2026/6/18
18
•
•
•
•
•
•
•

2026/6/18
19
•
•
•
•
•
•

2026/6/18
20
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/6/18
21

<!-- course-full-migration:phyai:41-工业级-RAG系统与Agent应用开发实践-ac649d69 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 41-工业级 RAG系统与Agent应用开发实践 · 第4讲 RAG深度优化_学员版

2026/7/1
1
•
•
•
•
•

2026/7/1
2
➢
➢
•
•
•
•

2026/7/1
3

2026/7/1
4
•
•
•
•
•
•
•

2026/7/1
5
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/7/1
6
➢
•
•
➢
•
•

2026/7/1
7

2026/7/1
8
•
•
•
•
•
•
➢
•
•

2026/7/1
9
➢
•
•
•

2026/7/1
10
•
•

2026/7/1
11
•
•
•
•
•
•
•

2026/7/1
12
•
•
•
•

2026/7/1
13
•
•

2026/7/1
14
➢
•
➢
•
•
•
➢
•
•

2026/7/1
15
➢
•
➢
•
•
•
➢
➢
•
•

2026/7/1
16
•
•
•

2026/7/1
17
•
•
•

2026/7/1
18
•
•
•
•

2026/7/1
19
•
•
•
•

2026/7/1
20

2026/7/1
21

2026/7/1
22

2026/7/1
23

2026/7/1
24

2026/7/1
25
•
•
•
•
•

2026/7/1
26

2026/7/1
27
•
•

2026/7/1
28
•
•

2026/7/1
29
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/7/1
30

<!-- course-full-migration:phyai:41-工业级-RAG系统与Agent应用开发实践-747a4f9a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 41-工业级 RAG系统与Agent应用开发实践 · 第5讲 MCP入门与Agent协议_学员版

2026/7/1
1
•
•
•
•
•

2026/7/1
2
•
•
•
•

2026/7/1
3
•
•
•
•
•
•
•
•
•
•
•

2026/7/1
4

2026/7/1
5
•
•
•
•
•

2026/7/1
6
https://mcp-docs.cn/introduction

2026/7/1
7
➢
➢
➢
•
•
➢
➢
•
➢
•
•
•
➢
•
•
•
•

2026/7/1
8
➢
➢
•
➢
•
•
•
➢
•
•
•
➢
➢
•
•

2026/7/1
9
•
•
•
•

2026/7/1
10
➢
•
JSON-RPC
JSON
➢
•
•
➢
•
•
➢
•
•
•
•
•
•

2026/7/1
11
•
•
•
•

2026/7/1
12
•
•
•
•
•
•
•
•
•

2026/7/1
13
•
•
•
➢
➢
➢
•
•
•

2026/7/1
14
➢
•
•
➢
•
•
➢
•
•
•
➢
•
•
•
•
•
•
•
•
•
•

2026/7/1
15
➢
•
•
➢
•
•
•
•

2026/7/1
16
•
•
•
•
•
•
•
•
•
•
•

2026/7/1
17
•
•
•
•
➢
•
•
➢
•
•
➢
•
•
➢
•
•
•

2026/7/1
18
➢
➢
➢

2026/7/1
19

2026/7/1
20
➢
•
•
•
➢
•
•
•

2026/7/1
21
•
•
•
•
•
•
•
•

2026/7/1
22
UTCP MCP
MCP Server
Manual
MCP Server
HTTP
gRPC
WebSocket
CLI
JSON-RPC
MCP Server

2026/7/1
23
•
•
•

2026/7/1
24

2026/7/1
25
•
•

2026/7/1
26
•
•

2026/7/1
27
•
•

2026/7/1
28

2026/7/1
29

2026/7/1
30

2026/7/1
31
•
•
•
•
➢
•
•
•

2026/7/1
32

2026/7/1
33
•
•
•
•
➢
➢

2026/7/1
34

2026/7/1
35

2026/7/1
36
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/7/1
37

<!-- course-full-migration:phyai:41-工业级-RAG系统与Agent应用开发实践-ea93b59d -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 41-工业级 RAG系统与Agent应用开发实践 · 第6讲 DeepResearch复现_学员版

2026/7/2
1
•
•
•
•
•

2026/7/2
2
•
AI
•
•

2026/7/2
3
Deep Research

2026/7/2
4
•
—
—
—
—
/
/
•
PDF
Python
•
/

2026/7/2
5
•
•

2026/7/2
6
•
•
•

2026/7/2
7
•
•
•
•
•
•
•
•
•
•
•
•
•
•

2026/7/2
8
•
•
•
Deep Research
•
•
API
•
•
工具使用与环境交互
•Web导航与交互
•内容处理技术
•API集成模式
•领域工具使用
通用大模型
(GPT-4、Gemini)
基础模型与推理引擎
•从通用模型到专用模型
•上下文处理与记忆能力
•连贯思维推理
•树状思维架构
任务规划与执行控制
•研究任务拆解
•分层规划方法
•自主执行监控
•多智能体协作
知识综合与内容生成
•信息评估
•来源验证
•结构化报告生成
•交互式呈现
专用模型
(o3、DeepSeek-R1)
任务规划
(OpenAI SDK)
执行控制
(Agent-RL)
Web交互
(Nanobrowser)
API集成
(n8n、Manus)
评估
(grapeot)
生成
(mshumer)
Deep
Research

2026/7/2
9
•
•
•
•

2026/7/2
10
•
•
•

2026/7/2
11
•
•
•
•
•
•

2026/7/2
12
•
•
•

2026/7/2
13
•
•
•
•
•
•

2026/7/2
14
•
•
•
•
响应时间
(Response Time Profiling)
资源利用
(Resource Utilization
Assessment)
...
错误率分析
(Error Rate Analysis)
长期稳定性
(Long-Term Stability)
...
•
•
•
•
•

2026/7/2
15
•
•
•
•
•
•
•

2026/7/2
16

2026/7/2
17
•
•
•
•
•
•
•
•

2026/7/2
18
•
•

2026/7/2
19

2026/7/2
20
•
•
•

2026/7/2
21

2026/7/2
22

2026/7/2
23

2026/7/2
24

2026/7/2
25
•
•
•
•
•
•
•

2026/7/2
26

<!-- course-full-migration:happy-llm:ch7-7.2 -->
## 大模型应用：7.2 RAG

#### 7.2 RAG 

#### 7.2.1 RAG 的基本原理

大语言模型（LLM）在生成内容时，虽然具备强大的语言理解和生成能力，但也面临着一些挑战。例如，LLM有时会生成不准确或误导性的内容，这被称为大模型“幻觉”。此外，模型所依赖的训练数据可能过时，尤其在面对最新的信息时，生成结果的准确性和时效性难以保证。对于特定领域的专业知识，LLM 的处理效率也较低，无法深入理解复杂的领域知识。因此，如何提升大模型的生成质量和效率，成为了当前研究的重要方向。

在这样的背景下，检索增强生成（Retrieval-Augmented Generation，RAG）技术应运而生，成为AI领域中的一大创新趋势。RAG 在生成答案之前，首先从外部的大规模文档数据库中检索出相关信息，并将这些信息融入到生成过程之中，从而指导和优化语言模型的输出。这一流程不仅极大地提升了内容生成的准确性和相关性，还使得生成的内容更加符合实时性要求。

RAG 的核心原理在于将“检索”与“生成”结合：当用户提出查询时，系统首先通过检索模块找到与问题相关的文本片段，然后将这些片段作为附加信息传递给语言模型，模型据此生成更为精准和可靠的回答。通过这种方式，RAG 有效缓解了大语言模型的“幻觉”问题，因为生成的内容建立在真实文档的基础上，使得答案更具可追溯性和可信度。同时，由于引入了最新的信息源，RAG 技术大大加快了知识更新速度，使得系统可以及时吸收和反映最新的领域动态。

#### 7.2.2 搭建一个 RAG 框架

接下来我会带领大家一步一步实现一个简单的RAG模型，这个模型是基于RAG的一个简化版本，我们称之为 Tiny-RAG 。Tiny-RAG只保留了 RAG 的核心功能，即检索和生成，其目的是帮助大家更好地理解 RAG 模型的原理和实现。

##### Step 1: RAG流程介绍

RAG通过在语言模型生成答案之前，先从广泛的文档数据库中检索相关信息，然后利用这些信息来引导生成过程，从而极大地提升了内容的准确性和相关性。RAG有效地缓解了幻觉问题，提高了知识更新的速度，并增强了内容生成的可追溯性，使得大型语言模型在实际应用中变得更加实用和可信。

RAG的基本结构有哪些呢？

- 向量化模块：用来将文档片段向量化。
- 文档加载和切分模块：用来加载文档并切分成文档片段。
- 数据库：存放文档片段及其对应的向量表示。
- 检索模块：根据 Query（问题）检索相关的文档片段。
- 大模型模块：根据检索到的文档回答用户的问题。

上述也就是 TinyRAG 的所有模块内容，如图7.5所示。

![alt text](/img/happy-llm/7-images/7-2-tinyrag.png)

接下来，让我们梳理一下RAG的流程是什么样的呢？

- **索引**：将文档库分割成较短的片段，并通过编码器构建向量索引。
- **检索**：根据问题和片段的相似度检索相关文档片段。
- **生成**：以检索到的上下文为条件，生成问题的回答。

如下图7.6所示的流程图，图片出处 ***[Retrieval-Augmented Generation for Large Language Models: A Survey](https://arxiv.org/pdf/2312.10997.pdf)***

![alt text](/img/happy-llm/7-images/7-2-rag.png)

##### Step 2: 文档加载和切分

接下来我们来实现一个文档加载和切分的类，这个类主要用于加载文档并将其切分成文档片段。

文档可以是文章、书籍、对话、代码等文本内容，例如pdf文件、md文件、txt文件等。完整代码可以在 ***[RAG/utils.py](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter7/RAG/utils.py)*** 文件中找到。该代码支持加载pdf、md、txt等类型的文件，只需编写相应的函数即可。

```python
def read_file_content(cls, file_path: str):
    # 根据文件扩展名选择读取方法
    if file_path.endswith('.pdf'):
        return cls.read_pdf(file_path)
    elif file_path.endswith('.md'):
        return cls.read_markdown(file_path)
    elif file_path.endswith('.txt'):
        return cls.read_text(file_path)
    else:
        raise ValueError("Unsupported file type")
```

文档读取后需要进行切分。我们可以设置一个最大的Token长度，然后根据这个最大长度来切分文档。切分文档时最好以句子为单位（按`\n`粗切分），并保证片段之间有一些重叠内容，以提高检索的准确性。

```python
def get_chunk(cls, text: str, max_token_len: int = 600, cover_content: int = 150):
    chunk_text = []

    curr_len = 0
    curr_chunk = ''

    token_len = max_token_len - cover_content
    lines = text.splitlines()  # 假设以换行符分割文本为行

    for line in lines:
        # 保留空格，只移除行首行尾空格
        line = line.strip()
        line_len = len(enc.encode(line))
        
        if line_len > max_token_len:
            # 如果单行长度就超过限制，则将其分割成多个块
            # 先保存当前块（如果有内容）
            if curr_chunk:
                chunk_text.append(curr_chunk)
                curr_chunk = ''
                curr_len = 0
            
            # 将长行按token长度分割
            line_tokens = enc.encode(line)
            num_chunks = (len(line_tokens) + token_len - 1) // token_len
            
            for i in range(num_chunks):
                start_token = i * token_len
                end_token = min(start_token + token_len, len(line_tokens))
                
                # 解码token片段回文本
                chunk_tokens = line_tokens[start_token:end_token]
                chunk_part = enc.decode(chunk_tokens)
                
                # 添加覆盖内容（除了第一个块）
                if i > 0 and chunk_text:
                    prev_chunk = chunk_text[-1]
                    cover_part = prev_chunk[-cover_content:] if len(prev_chunk) > cover_content else prev_chunk
                    chunk_part = cover_part + chunk_part
                
                chunk_text.append(chunk_part)
            
            # 重置当前块状态
            curr_chunk = ''
            curr_len = 0
            
        elif curr_len + line_len + 1 <= token_len:  # +1 for newline
            # 当前行可以加入当前块
            if curr_chunk:
                curr_chunk += '\n'
                curr_len += 1
            curr_chunk += line
            curr_len += line_len
        else:
            # 当前行无法加入当前块，开始新块
            if curr_chunk:
                chunk_text.append(curr_chunk)
            
            # 开始新块，添加覆盖内容
            if chunk_text:
                prev_chunk = chunk_text[-1]
                cover_part = prev_chunk[-cover_content:] if len(prev_chunk) > cover_content else prev_chunk
                curr_chunk = cover_part + '\n' + line
                curr_len = len(enc.encode(cover_part)) + 1 + line_len
            else:
                curr_chunk = line
                curr_len = line_len

    # 添加最后一个块（如果有内容）
    if curr_chunk:
        chunk_text.append(curr_chunk)

    return chunk_text

```

##### Step 3: 向量化

首先我们来动手实现一个向量化的类，这是RAG架构的基础。向量化类主要用来将文档片段向量化，将一段文本映射为一个向量。

首先我们要设置一个 `BaseEmbeddings` 基类，这样我们在使用其他模型时，只需要继承这个基类，然后在此基础上进行修改即可，方便代码扩展。

```python
class BaseEmbeddings:
    """
    Base class for embeddings
    """
    def __init__(self, path: str, is_api: bool) -> None:
        """
        初始化嵌入基类
        Args:
            path (str): 模型或数据的路径
            is_api (bool): 是否使用API方式。True表示使用在线API服务，False表示使用本地模型
        """
        self.path = path
        self.is_api = is_api
    
    def get_embedding(self, text: str, model: str) -> List[float]:
        """
        获取文本的嵌入向量表示
        Args:
            text (str): 输入文本
            model (str): 使用的模型名称
        Returns:
            List[float]: 文本的嵌入向量
        Raises:
            NotImplementedError: 该方法需要在子类中实现
        """
        raise NotImplementedError
    
    @classmethod
    def cosine_similarity(cls, vector1: List[float], vector2: List[float]) -> float:
        """
        计算两个向量之间的余弦相似度
        Args:
            vector1 (List[float]): 第一个向量
            vector2 (List[float]): 第二个向量
        Returns:
            float: 两个向量的余弦相似度，范围在[-1,1]之间
        """
        # 将输入列表转换为numpy数组，并指定数据类型为float32
        v1 = np.array(vector1, dtype=np.float32)
        v2 = np.array(vector2, dtype=np.float32)

        # 检查向量中是否包含无穷大或NaN值
        if not np.all(np.isfinite(v1)) or not np.all(np.isfinite(v2)):
            return 0.0

        # 计算向量的点积
        dot_product = np.dot(v1, v2)
        # 计算向量的范数（长度）
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        
        # 计算分母（两个向量范数的乘积）
        magnitude = norm_v1 * norm_v2
        # 处理分母为0的特殊情况
        if magnitude == 0:
            return 0.0
            
        # 返回余弦相似度
        return dot_product / magnitude
```

`BaseEmbeddings`基类有两个主要方法：`get_embedding`和`cosine_similarity`。`get_embedding`用于获取文本的向量表示，`cosine_similarity`用于计算两个向量之间的余弦相似度。在初始化类时设置了模型的路径和是否是API模型，例如使用OpenAI的Embedding API需要设置`self.is_api=True`。

继承`BaseEmbeddings`类只需要实现`get_embedding`方法，`cosine_similarity`方法会被继承下来。这就是编写基类的好处。

```python
class OpenAIEmbedding(BaseEmbeddings):
    """
    class for OpenAI embeddings
    """
    def __init__(self, path: str = '', is_api: bool = True) -> None:
        super().__init__(path, is_api)
        if self.is_api:
            self.client = OpenAI()
            # 从环境变量中获取 硅基流动 密钥
            self.client.api_key = os.getenv("OPENAI_API_KEY")
            # 从环境变量中获取 硅基流动 的基础URL
            self.client.base_url = os.getenv("OPENAI_BASE_URL")
    
    def get_embedding(self, text: str, model: str = "BAAI/bge-m3") -> List[float]:
        """
        此处默认使用硅基流动的免费嵌入模型 BAAI/bge-m3
        """
        if self.is_api:
            text = text.replace("\n", " ")
            return self.client.embeddings.create(input=[text], model=model).data[0].embedding
        else:
            raise NotImplementedError
```

> 注：此处我们默认使用国内用户可访问的[硅基流动大模型API服务平台](https://cloud.siliconflow.cn/i/ybUFvmqK)。

##### Step 4: 数据库与向量检索

完成文档切分和Embedding模型加载后，需要设计一个向量数据库来存放文档片段和对应的向量表示，以及设计一个检索模块用于根据Query检索相关文档片段。

向量数据库的功能包括：

- `persist`：数据库持久化保存。
- `load_vector`：从本地加载数据库。
- `get_vector`：获取文档的向量表示。
- `query`：根据问题检索相关文档片段。

完整代码可以在 ***[/VectorBase.py](https://github.com/datawhalechina/happy-llm/blob/main/docs/chapter7/RAG/VectorBase.py)*** 文件中找到。

```python
class VectorStore:
    def __init__(self, document: List[str] = ['']) -> None:
        self.document = document

    def get_vector(self, EmbeddingModel: BaseEmbeddings) -> List[List[float]]:
        # 获得文档的向量表示
        pass

    def persist(self, path: str = 'storage'):
        # 数据库持久化保存
        pass

    def load_vector(self, path: str = 'storage'):
        # 从本地加载数据库
        pass

    def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1) -> List[str]:
        # 根据问题检索相关文档片段
        pass
```

`query` 方法用于将用户提出的问题向量化，然后在数据库中检索相关文档片段并返回结果。

```python
def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1) -> List[str]:
    query_vector = EmbeddingModel.get_embedding(query)
    result = np.array([self.get_similarity(query_vector, vector) for vector in self.vectors])
    return np.array(self.document)[result.argsort()[-k:][::-1]].tolist()
```

##### Step 5: 大模型模块

接下来是大模型模块，用于根据检索到的文档回答用户的问题。

首先实现一个基类，这样可以方便扩展其他模型。

```python
class BaseModel:
    def __init__(self, path: str = '') -> None:
        self.path = path

    def chat(self, prompt: str, history: List[dict], content: str) -> str:
        pass

    def load_model(self):
        pass
```

`BaseModel` 包含两个方法：`chat`和`load_model`。对于本地化运行的开源模型需要实现`load_model`，而API模型则不需要。在此处我们还是使用国内用户可访问的硅基流动大模型API服务平台，使用API服务的好处就是用户不需要本地的计算资源，可以大大降低学习者的学习门槛。

```python
from openai import OpenAI

class OpenAIChat(BaseModel):
    def __init__(self, model: str = "Qwen/Qwen2.5-32B-Instruct") -> None:
        self.model = model

    def chat(self, prompt: str, history: List[dict], content: str) -> str:
        client = OpenAI()
        client.api_key = os.getenv("OPENAI_API_KEY")   
        client.base_url = os.getenv("OPENAI_BASE_URL")
        history.append({'role': 'user', 'content': RAG_PROMPT_TEMPLATE.format(question=prompt, context=content)})
        response = client.chat.completions.create(
                model=self.model,
                messages=history,
                max_tokens=2048,
                temperature=0.1
            )
        return response.choices[0].message.content

```

设计一个专用于RAG的大模型提示词，如下：

```python
RAG_PROMPT_TEMPLATE="""
使用以上下文来回答用户的问题。如果你不知道答案，就说你不知道。总是使用中文回答。
问题: {question}
可参考的上下文：
···
{context}
···
如果给定的上下文无法让你做出回答，请回答数据库中没有这个内容，你不知道。
有用的回答:
"""
```

这样我们就可以利用InternLM2模型来做RAG啦！

##### Step 6: Tiny-RAG Demo

接下来，我们来看看Tiny-RAG的Demo吧！

```python
from VectorBase import VectorStore
from utils import ReadFiles
from LLM import OpenAIChat
from Embeddings import OpenAIEmbedding

# 没有保存数据库
docs = ReadFiles('./data').get_content(max_token_len=600, cover_content=150) # 获得data目录下的所有文件内容并分割
vector = VectorStore(docs)
embedding = OpenAIEmbedding() # 创建EmbeddingModel
vector.get_vector(EmbeddingModel=embedding)
vector.persist(path='storage') # 将向量和文档内容保存到storage目录下，下次再用就可以直接加载本地的数据库

# vector.load_vector('./storage') # 加载本地的数据库

question = 'RAG的原理是什么？'

content = vector.query(question, EmbeddingModel=embedding, k=1)[0]
chat = OpenAIChat(model='Qwen/Qwen2.5-32B-Instruct')
print(chat.chat(question, [], content))
```

也可以从本地加载已处理好的数据库：

```python
from VectorBase import VectorStore
from utils import ReadFiles
from LLM import OpenAIChat
from Embeddings import OpenAIEmbedding

# 保存数据库之后
vector = VectorStore()

vector.load_vector('./storage') # 加载本地的数据库

question = 'RAG的原理是什么？'

embedding = ZhipuEmbedding() # 创建EmbeddingModel

content = vector.query(question, EmbeddingModel=embedding, k=1)[0]
chat = OpenAIChat(model='Qwen/Qwen2.5-32B-Instruct')
print(chat.chat(question, [], content))
```

> 注：7.2 章节的所有代码均可在 [Happy-LLM Chapter7 RAG](https://github.com/datawhalechina/happy-llm/tree/main/docs/chapter7/RAG) 中找到。

## 推荐学习资源

- [RAG 原论文 (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)
- [LlamaIndex 官方文档](https://docs.llamaindex.ai/)
- [LangChain 官方文档](https://python.langchain.com/)

## 关联技能点

→ `embedding`、`vecdb`、`rerank`、`llm-system`、`llm-eval`、`prompt-eng`
