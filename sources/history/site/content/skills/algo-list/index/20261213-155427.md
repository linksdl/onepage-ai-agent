+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "链表"
skill_id = "algo-list"
level = "入门"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "链表：虚拟头节点、快慢指针（Floyd 环检测/中点）、反转、跳表（Redis ZSet），含对比表与面试追问链。"
math = false
+++

# 链表

> **等级**：入门 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-list`

## 技能概述

链表由节点（值+指针）串联，插入删除 $O(1)$（已知位置）但随机访问 $O(n)$。面试高频技巧：**虚拟头节点**简化头部的插入删除、**快慢指针**找中点/检测环（Floyd 判圈）、**反转链表**（迭代/递归）、以及工程中的**跳表**（Redis ZSet 底层，多层索引实现 $O(\log n)$ 查找）。掌握指针操作的细节（断链顺序、边界）是关键。

主线：**链表基础 → 虚拟头 → 快慢指针 → 反转 → 跳表**。

```mermaid
flowchart TD
    A[链表] --> B[虚拟头节点<br/>简化头操作]
    A --> C[快慢指针]
    C --> C1[找中点]
    C --> C2[Floyd 环检测]
    A --> D[反转<br/>迭代/递归]
    A --> E[跳表<br/>多层索引 O log n]
    E --> F[Redis ZSet]
```

## 虚拟头节点（dummy head）

在头节点前加一个不存实际值的哨兵节点，让"在头部插入/删除"与"在中间"用同一套逻辑，避免对头节点的特殊判断。典型：删除倒数第 k 个、合并两个有序链表、两两交换节点。

## 快慢指针

两个指针以不同速度前进（fast 每次 2 步、slow 每次 1 步）：

- **找中点**：fast 到末尾时 slow 在中点（奇数长度正好，偶数长度按需调初始位置）；
- **Floyd 环检测**：fast 走 2 步、slow 走 1 步，若有环必然相遇（fast 相对 slow 每秒接近 1 步）；相遇后让一个指针回起点，两者同速前进，再次相遇点即**环的入口**；
- **判断链表相交**：两指针分别走完 A+B 和 B+A 路径，相交则在同一点相遇。

快慢指针是 $O(n)$ 时间 $O(1)$ 空间的典范。

## 反转链表

```python
def reverse(head):
    prev, cur = None, head
    while cur:
        nxt = cur.next      # 先存下一个
        cur.next = prev     # 反转指针
        prev = cur          # prev 前移
        cur = nxt           # cur 前移
    return prev
```

关键：先保存 `nxt` 再改 `cur.next`，否则断链找不到后续。递归写法本质是回溯时反转指针。反转部分区间（如每 k 个一组反转）在此基础加边界处理。

## 跳表（Skip List）

在有序链表上建立**多层索引**：底层是完整链表，上层是稀疏的"快速通道"，查找时从顶层开始，能往前就往前、不能就下降一层，期望 $O(\log n)$。

- 插入/删除/查找平均 $O(\log n)$，实现比红黑树简单；
- 层的高度用随机（抛硬币）决定；
- **Redis ZSet** 用跳表 + 哈希表实现有序集合：跳表支持按 score 范围查询，哈希表支持按 member O(1) 定位（见 `algo-adv`、`algo-tree` 的树结构对比）。

## 链表 vs 数组

| 维度 | 链表 | 数组 |
| --- | --- | --- |
| 随机访问 | $O(n)$ | $O(1)$ |
| 头部插入 | $O(1)$ | $O(n)$（移动） |
| 内存 | 分散、有指针开销 | 连续、缓存友好 |
| 缓存局部性 | 差 | 好 |

工程上数组/vector 因缓存友好更常用（见 `cpp-perf`），链表在特定场景（频繁插入、LRU 链表）有价值。

## 面试追问链

1. **Q**：Floyd 判圈为什么快慢指针一定会相遇？
   **A**：进入环后，fast 相对 slow 每秒多走 1 步，相对距离逐圈缩小，最终必然重合。相遇后一指针回起点、两者同速前进，第二次相遇即环入口（数学可证）。
2. **Q**：反转链表为什么要先保存 next？
   **A**：执行 `cur.next=prev` 会覆盖原来的下一个节点指针，不先保存就丢失了后续链表，无法继续遍历。
3. **Q**：虚拟头节点解决什么问题？
   **A**：让头部操作与中间操作逻辑统一——删除头节点、头部插入不需要特殊分支判断，减少边界 bug。
4. **Q**：Redis ZSet 为什么用跳表而不是红黑树？
   **A**：跳表实现简单、支持范围查询（按 score 顺序遍历方便），性能与红黑树相当；配合哈希表实现 member→score 的 O(1) 定位。

## 推荐学习资源

- [VisuAlgo 算法可视化](https://visualgo.net/en/linkedlist)
- [《算法导论》CLRS 官网](https://www.clrs.cc/)
- [LeetCode 题库](https://leetcode.com/)
- [Redis 跳表设计（Zhang 文章）](https://redis.io/blog/)

## 关联技能点

→ `algo-array`、`algo-adv`、`algo-tree`、`algo-stack`、`algo-complexity`

