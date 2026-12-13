+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "SQL"
skill_id = "sql"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 1
description = "结构化查询语言：聚合分组、多表连接、窗口函数、索引与执行计划、事务隔离，数据岗与算法岗的通用硬技能。"
math = false
+++

# SQL

> **等级**：入门 ｜ **子领域**：工具使用 ｜ **技能 ID**：`sql`

## 技能概述

SQL 是与数据打交道的基本功，几乎所有算法/数据岗 JD 都会点名（"熟练掌握 Python/SQL"）。核心是**描述"要什么"而非"怎么做"**，由优化器决定执行路径。

## 一条查询的逻辑执行顺序

```mermaid
flowchart TD
  A[FROM / JOIN<br/>确定数据源] --> B[WHERE<br/>行级过滤]
  B --> C[GROUP BY<br/>分组]
  C --> D[HAVING<br/>组级过滤]
  D --> E[SELECT<br/>投影 / 聚合]
  E --> F[ORDER BY<br/>排序]
  F --> G[LIMIT<br/>截断]
```

理解这个顺序是写出正确 SQL 的关键：`WHERE` 在分组前过滤行，`HAVING` 在分组后过滤组，所以聚合函数的条件必须写在 `HAVING`。

## 多表连接

| JOIN 类型 | 结果 | 典型用途 |
| --- | --- | --- |
| INNER | 两表都匹配的行 | 取交集 |
| LEFT | 左表全保留，右表补 NULL | 统计"左表有、右表无" |
| RIGHT / FULL | 右表全保留 / 并集 | 对称场景较少用 |

一对多 JOIN 会让行数膨胀，做汇总前要先去重或预聚合，否则金额、计数会被重复计算。

```sql
-- 每个用户的订单总额（先聚合再连接，避免明细重复）
SELECT u.user_id, u.name, COALESCE(o.total, 0) AS total
FROM users u
LEFT JOIN (
  SELECT user_id, SUM(amount) AS total
  FROM orders GROUP BY user_id
) o ON u.user_id = o.user_id;
```

## 窗口函数

窗口函数在不折叠行的前提下做组内计算，是取 Top-N、去重的利器：

```sql
SELECT user_id, order_date, amount,
  ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY order_date DESC) AS rn,
  SUM(amount)   OVER (PARTITION BY user_id) AS user_total
FROM orders;
-- rn = 1 即每个用户最近一单；ROW_NUMBER / RANK / DENSE_RANK 处理并列的方式不同
```

## 索引与执行计划

- **B+ 树索引**：默认结构；**最左前缀**决定联合索引能否命中；**覆盖索引**避免回表。
- 用 `EXPLAIN` 看是否走索引、扫描行数、是否出现 `Using filesort` / 全表扫描。
- 索引不是越多越好：拖慢写入、占用空间。

## 事务与隔离级别

ACID 中隔离性分四级：读未提交 / 读已提交 / 可重复读 / 串行化，分别防脏读、不可重复读、幻读。MySQL InnoDB 默认可重复读，靠 MVCC + Next-Key Lock 抑制幻读。

## 面试追问链

窗口函数 vs GROUP BY（是否折叠行）→ 一对多 JOIN 行数膨胀怎么防 → 索引失效的常见场景（函数包裹列、隐式转换、前导通配 LIKE）→ 隔离级别与对应并发问题。

## 推荐学习资源

- [SQL Tutorial — W3Schools](https://www.w3schools.com/sql/)
- 《SQL 必知必会》

## 关联技能点

→ `pandas`、`spark`、`data-system`、`feature-store`
