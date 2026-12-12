+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "重排序"
skill_id = "rerank"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "cross-encoder 重排、混合检索融合"
math = false
source = "sources/content/skills/rerank.md"
+++

# 重排序

> **等级**：进阶 ｜ **子领域**：大模型应用与工程 ｜ **技能 ID**：`rerank`

## 技能概述

cross-encoder 重排、混合检索融合

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 5.重排 Rerank.ipynb | IPYNB |
| Learning/LLMs | 5.重排 Rerank.ipynb | IPYNB |
| Learning/LLMs-Interview | 5.重排 Rerank.ipynb | IPYNB |
| LLMs/llm-cookbook | 5. 交叉编码器的重排序 Cross-encoder re-ranking.ipynb | IPYNB |
| Learning/LLMs | 5. 交叉编码器的重排序 Cross-encoder re-ranking.ipynb | IPYNB |
| Learning/LLMs-Interview | 5. 交叉编码器的重排序 Cross-encoder re-ranking.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/Extra-Chapter/CDDRS/readme.md`（sha `0bc92786a22f`）· 重排序优化

系统使用大语言模型对检索结果进行进一步重排序，通过LLM的语义理解能力优化文档的相关性排序。重排序过程中，系统会构造包含查询和候选文档的提示，要求LLM根据相关性对文档进行重新排序。

```python
def _llm_rerank(self, query: str, documents: List[str]) -> List[str]:
    if len(documents) <= 1:
        return documents

    rerank_prompt = f"""
Task: A list of documents is shown below. Each document has a number next to it. A question is also provided. Your task is to return the numbers of ALL documents in order of relevance from MOST to LEAST relevant. MUST include EVERY document number exactly once.

Example format:
    Document 1: <document 1>
    Document 2: <document 2>
    Document 3: <document 3>
    Question: <question>
    Answer: 3,1,2

Now here are the actual documents and question.

"""
    for i, doc in enumerate(documents):
        rerank_prompt += f"Document {i+1}: {doc[:150]}...\n"

    rerank_prompt += f"Question: {query}\nAnswer:"

    try:
        response = self.llm.predict(rerank_prompt)
        order_nums = [int(x.strip()) - 1 for x in response.split(',')
                     if x.strip().isdigit() and 0 <= int(x.strip()) - 1 < len(documents)]

        reranked = [documents[i] for i in order_nums if i < len(documents)]

        # 添加遗漏的文档
        used_indices = set(order_nums)
        for i, doc in enumerate(documents):
            if i not in used_indices:
                reranked.append(doc)

        return reranked[:len(documents)]
    except:
        return documents
```

### 来源：`Learning/LLMs-Git/happy-llm-main/Extra-Chapter/CDDRS/readme.md`（sha `0bc92786a22f`）· 知识引导生成式检索

系统的核心创新在于知识引导的检索框架，整个过程分为三个关键步骤。步骤1为句子级编码，主要负责输入查询句子的初始表示学习，计算查询与知识库chunks间的句子级相似度分数。步骤2为知识引导检索，进一步从查询中提取关键信息，利用这些信息结合文档长度自适应加权等机制，对每个知识库chunk进行更详细的评分。步骤3为重排序与增强，使用大语言模型对步骤2检索的结果进行进一步重排序，并利用精炼的知识来增强原始查询。
![picture](/onepage-ai-agent/techs/4ca39abf5407.png)

首先建立专门针对建筑领域文本分析的深度提取模块，集成领域预训练BERT进行上下文编码，结合双向LSTM进行建筑法规依赖建模。建立三级重要性分类层次：max（最高）、mid（中等）、lit（字面）优先级。本项目直接通过大语言模型进行关键信息提取，如果需要更精准的效果，可以自行训练BERT模型进行专门的关键信息提取。
![picture](/onepage-ai-agent/techs/4bb3ce56c63e.png)

```python
import re
from typing import Dict, Tuple, List

KEY_INFO_EXTRACTION_PROMPT = """
Your task is to extract key information from the query with three different priority levels:

Maximum priority (max): The most important core concepts or entities
Medium priority (mid): Important modifiers or qualifying conditions
Literal priority (lit): Specific values, standards or specifications

Query: {query}
max:
mid:
lit:
"""

class KeyInfoExtractor:
    def __init__(self, llm):
        self.llm = llm

    def extract_key_info(self, query: str) -> Dict[str, Tuple[str, float]]:
        prompt = KEY_INFO_EXTRACTION_PROMPT.format(query=query)
        response = self.llm.predict(prompt)

        lines = response.strip().split('\n')
        key_info = {}
        weights = {'max': 0.5, 'mid': 0.3, 'lit': 0.2}

        for line in lines:
            if line.startswith('max:'):
                key_info['max'] = (line[4:].strip(), weights['max'])
            elif line.startswith('mid:'):
                key_info['mid'] = (line[4:].strip(), weights['mid'])
            elif line

