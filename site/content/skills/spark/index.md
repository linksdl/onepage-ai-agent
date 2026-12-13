+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Spark / Hadoop 大数据处理"
skill_id = "spark"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:02"
version = 1
description = "大数据处理框架（Spark/Hadoop/Hive）：内存计算、DAG 调度、宽窄依赖与 shuffle、数据倾斜与调优。"
math = false
+++

# Spark / Hadoop 大数据处理

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`spark`

## 技能概述

大数据处理框架（Spark/Hadoop/Hive）是数据岗与算法工程岗 JD 的常见标签。Spark 用**内存计算 + DAG 调度**把批处理做得比 MapReduce 快一个量级，是离线特征与海量数据预处理的主力。

## 从 DAG 到物理执行

```mermaid
flowchart TD
  A[DataFrame 变换<br/>惰性记录] --> B{依赖类型?}
  B -->|窄依赖| C[流水线执行<br/>map / filter]
  B -->|宽依赖| D[触发 shuffle<br/>join / groupBy]
  D --> E[按 key 重分区]
  E --> F[reduce / 聚合]
  C --> G[action 触发作业]
  F --> G
```

**减少 shuffle 是调优主线**：宽依赖要跨节点按 key 重分区，是网络与磁盘 IO 的主要开销来源。

## 核心概念

| 概念 | 含义 | 要点 |
| --- | --- | --- |
| RDD / DataFrame | 弹性分布式数据集 / 带 schema 的表 | DataFrame 有 Catalyst 优化，优先用 |
| 惰性求值 | transformation 只记录血缘，action 才执行 | count/collect/save 是 action |
| 宽窄依赖 | 是否按 key 重分区 | 宽依赖 = shuffle 边界 |
| 分区数 | 并行度基本单位 | 太少并发不足，太多调度开销大 |

## 常见调优

```python
from pyspark.sql import SparkSession
from pyspark.sql.functions import broadcast

spark = SparkSession.builder.config("spark.sql.shuffle.partitions", "400").getOrCreate()

# 小表广播，把 shuffle join 变成 broadcast join
result = big_df.join(broadcast(small_df), "user_id")
```

- **数据倾斜**：少数 key 数据量极大 → 加盐打散、两阶段聚合、或广播小表。
- **序列化**：用 Kryo 替代默认 Java 序列化，减少体积。
- **谓词下推 / 列剪枝**：只读取需要的列和分区（Parquet 尤其有效）。

## 面试追问链

宽窄依赖区别 → 什么操作触发 shuffle → 数据倾斜怎么定位与解决 → broadcast join 适用条件 → Spark SQL 相比 RDD 为什么更快（Catalyst + Tungsten）。

## 推荐学习资源

- [Spark 官方文档](https://spark.apache.org/docs/latest/)

## 关联技能点

→ `sql`、`data-system`、`feature-store`、`dist-train`
