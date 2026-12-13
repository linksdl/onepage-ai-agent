+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "图论"
skill_id = "algo-graph"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "图论：邻接矩阵/表、BFS/DFS、拓扑排序（Kahn）、最短路（Dijkstra/Bellman-Ford/Floyd）、MST（Kruskal/Prim），含对比表与面试追问链。"
math = false
+++

# 图论

> **等级**：入门 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-graph`

## 技能概述

图由**顶点与边**组成，用来建模网络、依赖、路径等关系。核心内容：**存储**（邻接矩阵/邻接表）、**遍历**（BFS/DFS）、**拓扑排序**（有向无环图的依赖顺序）、**最短路**（Dijkstra/Bellman-Ford/Floyd）、**最小生成树**（Kruskal/Prim）。不同算法适配不同图特性（有向/无向、正/负权、稠密/稀疏），选型的关键是理解各自的前提与复杂度。

主线：**图的表示 → 遍历 → 拓扑排序 → 最短路 → 最小生成树**。

```mermaid
flowchart TD
    A[图] --> B[存储: 邻接矩阵/表]
    B --> C[遍历 BFS/DFS]
    A --> D{有向无环?}
    D -->|是| E[拓扑排序 Kahn]
    A --> F{最短路?}
    F -->|非负权| G[Dijkstra]
    F -->|有负权| H[Bellman-Ford]
    F -->|多源全对| I[Floyd]
    A --> J{最小生成树?}
    J -->|稀疏| K[Kruskal]
    J -->|稠密| L[Prim]
```

## 图的存储

| 方式 | 空间 | 查边 | 适用 |
| --- | --- | --- | --- |
| 邻接矩阵 | $O(V^2)$ | $O(1)$ | 稠密图、需快速判边 |
| 邻接表 | $O(V+E)$ | $O(deg)$ | 稀疏图（更常用） |

边表（记录所有边）用于 Kruskal 等按边排序的算法。

## 遍历：BFS 与 DFS

- **BFS（广度优先）**：队列，按层扩展，适合**无权图最短路径**、层序遍历；
- **DFS（深度优先）**：栈/递归，深入到底再回溯，适合路径枚举、连通性、拓扑排序；
- 两者都能遍历所有节点，visited 防重复。BFS 用队列、DFS 用栈/递归是实现差别（见 `algo-search`）。

## 拓扑排序（Kahn）

对**有向无环图（DAG）**排出依赖顺序：统计每个点入度，把入度为 0 的点入队，弹出后减少其邻接点入度，再入队新产生的 0 入度点。若最后处理的点数 < V，说明有环。用于任务调度、依赖解析、编译顺序。复杂度 $O(V+E)$。

## 最短路算法对比

| 算法 | 适用 | 复杂度 | 特点 |
| --- | --- | --- | --- |
| Dijkstra | 非负权，单源 | $O((V+E)\log V)$（堆优化） | 贪心+优先队列，最常用 |
| Bellman-Ford | 可负权，单源 | $O(VE)$ | 能检测负权环，慢 |
| SPFA | Bellman-Ford 优化 |  avg $O(E)$ | 队列优化，最坏仍差 |
| Floyd | 任意两点（多源） | $O(V^3)$ | 三重循环，简单，适合小规模 |

- Dijkstra 不能处理负权边（贪心前提被破坏）；
- Bellman-Ford 松弛 V-1 轮，第 V 轮还能松弛则有负环；
- Floyd 用动态规划思想（见 `algo-dp`），`dp[k][i][j]` 表示经前 k 个点中转的最短距离，压缩成二维。

## 最小生成树（MST）

连接所有顶点、总权重最小的树（V-1 条边、无环）：

- **Kruskal**：边按权重排序，逐个加入不形成环的边（用并查集判环，见 `algo-adv`），适合稀疏图，$O(E\log E)$；
- **Prim**：从一点出发，每次加连接"已选集合与外部"的最小边（用优先队列维护），适合稠密图，$O((V+E)\log V)$；
- 二者都基于**切分定理**，贪心策略（见 `algo-greedy`），结果总权重相同但树形态可能不同。

## 面试追问链

1. **Q**：BFS 和 DFS 分别适合什么场景？
   **A**：BFS 按层扩展，适合无权图最短路、层序问题；DFS 深入回溯，适合路径枚举、连通分量、拓扑排序。BFS 用队列、DFS 用栈/递归。
2. **Q**：Dijkstra 为什么不能处理负权边？
   **A**：Dijkstra 基于贪心——已确定最短的点不再更新。负权边可能让"已确定"的点通过后续负边变得更短，破坏贪心正确性。有负权用 Bellman-Ford。
3. **Q**：Kruskal 和 Prim 怎么选？
   **A**：Kruskal 按边排序 + 并查集，适合稀疏图；Prim 从点扩展 + 优先队列，适合稠密图。都基于切分定理，都能得到 MST。
4. **Q**：拓扑排序如何检测环？
   **A**：Kahn 算法处理完所有入度为 0 的点后，若已处理点数小于总点数，说明剩余点构成环（都有前驱，无法消解）。

## 推荐学习资源

- [VisuAlgo 算法可视化](https://visualgo.net/en)
- [《算法导论》CLRS 官网](https://www.clrs.cc/)
- [LeetCode 题库](https://leetcode.com/)
- [cp-algorithms 图论](https://cp-algorithms.com/graph/)

## 关联技能点

`algo-adv`（并查集/优先队列）、`algo-dp`（Floyd 的 DP 思想）、`algo-greedy`（MST 贪心）、`algo-search`（BFS/DFS）、`algo-complexity`（复杂度分析）、`gnn`（图神经网络）。
