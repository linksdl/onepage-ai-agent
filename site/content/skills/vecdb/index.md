+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "向量库与检索"
skill_id = "vecdb"
level = "进阶"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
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

## 推荐学习资源

- [FAISS 官方文档](https://github.com/facebookresearch/faiss/wiki)
- [Milvus 官方文档](https://milvus.io/docs)
- [HNSW 论文 (arXiv:1603.09320)](https://arxiv.org/abs/1603.09320)
- [RAG 原论文 (arXiv:2005.11401)](https://arxiv.org/abs/2005.11401)

## 关联技能点

→ `embedding`、`rerank`、`llm-system`、`data-pipeline`、`semantic-cache`、`quant`

