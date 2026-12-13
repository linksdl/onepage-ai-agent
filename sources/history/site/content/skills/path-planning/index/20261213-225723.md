+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "路径规划"
skill_id = "path-planning"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "路径规划：图搜索（Dijkstra/A*/D*）、采样规划（RRT/RRT*/PRM）、反应式避障（DWA/势场），含算法对比、A* 代码与面试追问链。"
math = true
+++

# path-planning

> **等级**：基础 ｜ **子领域**：规划与控制 ｜ **技能 ID**：`path-planning`

## 技能概述

路径规划回答"机器人/车如何从起点到终点且避开障碍"。三类主流方法：图搜索（栅格/图上找最短路，Dijkstra/A*/D*）、采样规划（高维连续空间随机采样，RRT/PRM）、反应式避障（局部实时，DWA/人工势场）。规划要考虑非完整约束、动力学可行与实时性。

```mermaid
flowchart TD
    A[环境地图 + 起终点] --> B{空间维度}
    B -->|低维栅格| C[图搜索<br/>Dijkstra/A*/D*]
    B -->|高维连续| D[采样规划<br/>RRT/RRT*/PRM]
    B -->|局部实时| E[反应式<br/>DWA/势场]
    C & D --> F[全局路径]
    E --> G[局部避障]
    F & G --> H[平滑/时间参数化 → 跟踪控制]
```

## 图搜索

- **Dijkstra**：无启发、保证最短路、O(E log V)。
- **A***：加启发 f(n)=g(n)+h(n)，h 可采纳（不高估）则最优；启发越强越快。
- **D***：动态环境增量重规划，环境变化时局部修复而非重算。

## 采样规划

- **RRT**：随机树快速扩展，概率完备但路径不优。
- **RRT***：父节点重选 + 重连线，渐近最优。
- **PRM**：先建 roadmap 再查询，适合多查询场景。

## 反应式避障

- **人工势场**：目标吸引、障碍排斥，简单但易陷局部极小。
- **DWA**：在速度空间采样可行轨迹，按目标/障碍/速度打分选最优，局部实时避障。

## 方法对比

| 方法 | 空间 | 最优性 | 实时性 | 适用 |
|---|---|---|---|---|
| Dijkstra | 图 | 最优 | 中 | 小图 |
| A* | 图 | 最优(可采纳h) | 快 | 栅格/拓扑 |
| D* | 图 | 增量最优 | 快 | 动态环境 |
| RRT* | 连续高维 | 渐近最优 | 中 | 机械臂 |
| DWA | 速度空间 | 局部最优 | 很快 | 局部避障 |

## 代码：A* 骨架

```python
import heapq
def astar(grid, start, goal, heuristic):
    open_set = [(heuristic(start), 0, start)]
    g = {start: 0}; parent = {}
    while open_set:
        _, cost, cur = heapq.heappop(open_set)
        if cur == goal:
            path=[]
            while cur in parent: path.append(cur); cur=parent[cur]
            return path[::-1]
        for nb in neighbors(grid, cur):
            ng = cost + 1
            if ng < g.get(nb, float('inf')):
                g[nb]=ng; parent[nb]=cur
                heapq.heappush(open_set,(ng+heuristic(nb),ng,nb))
    return None
```

## 面试追问链

- **Q：A* 和 Dijkstra 的区别？** → Dijkstra 只看已走代价 g，无差别扩展；A* 加启发 h 优先扩展更可能通向目标的节点。
- **Q：A* 的启发函数要满足什么？** → 可采纳性（不高估真实代价）保证最优；曼哈顿/欧氏距离在栅格下常用。
- **Q：RRT 为什么适合高维？** → 不需离散化整个空间，随机采样快速覆盖，避开维度灾难。
- **Q：势场法的局部极小问题？** → 吸引力与排斥力平衡处梯度为 0 卡住；用随机扰动/全局规划引导缓解。
- **Q：DWA 的核心思想？** → 在速度(v,ω)空间采样可行轨迹，按目标对齐/障碍距离/速度打分选最优速度命令。

## 推荐学习资源

- [A* 寻路入门](https://www.redblobgames.com/pathfinding/a-star/introduction.html)
- [Modern Robotics 规划章节](https://modernrobotics.northwestern.edu/)
- [OMPL 规划库](https://ompl.kavrakilab.org/)

## 关联技能点

→ `moveit`、`geo-compute`、`mpc`、`ro-control`、`robot-numopt`、`nav-manip`

