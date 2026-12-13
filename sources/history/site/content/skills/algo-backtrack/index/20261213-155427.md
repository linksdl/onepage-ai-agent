+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "回溯"
skill_id = "algo-backtrack"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "回溯：递归模板、全排列/子集/组合、N 皇后、剪枝优化，含代码模板、复杂度与面试追问链。"
math = false
+++

# 回溯

> **等级**：进阶 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-backtrack`

## 技能概述

回溯是**系统地枚举所有候选解、遇到不满足约束就回退**的搜索方法，本质是带"撤销"的 DFS。它适合"求出所有满足条件的解"类问题：排列、组合、子集、棋盘放置（N 皇后）、路径搜索。关键是理解**递归树**与**状态恢复（撤销选择）**——每往下走一步做选择，返回时撤销，保证不同分支互不污染。剪枝（提前判断不可能）是提升效率的关键。

主线：**递归模板 → 决策树 → 排列/组合/子集 → N 皇后 → 剪枝**。

```mermaid
flowchart TD
    A[进入状态] --> B{满足结束条件?}
    B -->|是| C[记录结果]
    B -->|否| D[遍历选择列表]
    D --> E[做选择]
    E --> F[递归下一层]
    F --> G[撤销选择]
    G --> D
    D --> H{剪枝: 不可能?}
    H -->|是| G
```

## 通用模板

```python
def backtrack(路径, 选择列表):
    if 满足结束条件:
        结果.append(路径[:])   # 注意拷贝
        return
    for 选择 in 选择列表:
        if 不满足约束:        # 剪枝
            continue
        做选择
        backtrack(新路径, 新选择列表)
        撤销选择              # 关键：恢复现场
```

三个要点：**结束条件**、**选择列表**、**撤销选择**。结果收集时注意拷贝路径（否则引用被后续修改）。

## 典型问题对比

| 问题 | 特点 | 去重/剪枝 |
| --- | --- | --- |
| 子集 | 每个元素选或不选 | 按 start 递增遍历避免重复 |
| 组合 | 选 k 个 | start 参数 + 剩余数量剪枝 |
| 全排列 | 全排列，顺序有关 | `used[]` 标记；有重复元素先排序 + 跳过重复 |
| N 皇后 | 每行放一皇后 | 列/主对角线/副对角线占用数组剪枝 |

- **排列 vs 组合**：排列顺序有关（用 used 数组），组合顺序无关（用 start 递增保证不重复选取）；
- **有重复元素**：先排序，同一层跳过重复选择（"树枝去重"用 used，"树层去重"用 `if i>start and nums[i]==nums[i-1] and not used[i-1]`）。

## N 皇后示例

逐行放置，用三个布尔数组记录列、两种对角线是否被占用：

```python
def solve(n):
    res, path = [], []
    cols = set(); diag1 = set(); diag2 = set()  # diag1: r-c, diag2: r+c
    def bt(r):
        if r == n:
            res.append(path[:]); return
        for c in range(n):
            if c in cols or r-c in diag1 or r+c in diag2:
                continue                      # 剪枝
            path.append(c)
            cols.add(c); diag1.add(r-c); diag2.add(r+c)
            bt(r+1)
            path.pop()
            cols.remove(c); diag1.remove(r-c); diag2.remove(r+c)
    bt(0)
    return res
```

对角线用 `r-c` / `r+c` 标识——这是关键技巧。

## 剪枝优化

- **提前判断**：在进入递归前判断剩余元素是否够、当前路径是否已不可能满足（如组合和已超目标）；
- **排序 + 提前终止**：有序数组求和问题，超过目标即 break（后面只会更大）；
- **约束传播**：N 皇后的占用数组、数独的行列宫约束。

剪枝不改变正确性，只砍掉"注定失败"的搜索分支，对指数级问题至关重要。

## 复杂度

回溯通常是指数级：子集 $2^n$，排列 $n!$，剪枝能显著减小常数与实际搜索量但最坏复杂度不变。面试要能说出复杂度来源（决策树节点数 × 每节点工作量）。

## 面试追问链

1. **Q**：回溯和 DFS 的关系？
   **A**：回溯是 DFS 的一种，特别强调"撤销选择、恢复现场"——DFS 走到底返回后，回退时撤销本层做的选择，保证其它分支从干净状态继续搜索。
2. **Q**：排列和组合的回溯实现有什么关键区别？
   **A**：排列顺序有关，用 `used[]` 标记已选元素、每层从头遍历；组合顺序无关，用 `start` 参数只向后选，避免同一组合的不同顺序重复。
3. **Q**：为什么回溯结果要 `path[:]` 拷贝？
   **A**：path 是同一个可变列表，后续撤销选择会修改它。若不拷贝，所有记录的结果最终指向同一被清空/改写的列表。
4. **Q**：N 皇后怎么用集合快速判断冲突？
   **A**：列用 `c`、主对角线用 `r-c`、副对角线用 `r+c` 唯一标识（同一对角线这些值相同），用集合 O(1) 判断是否被占用，实现高效剪枝。

## 推荐学习资源

- [VisuAlgo 算法可视化](https://visualgo.net/en)
- [《算法导论》CLRS 官网](https://www.clrs.cc/)
- [LeetCode 题库](https://leetcode.com/)
- [Labuladong 回溯算法详解](https://labuladong.online/algo/)

## 关联技能点

→ `algo-complexity`、`algo-array`、`algo-divide`、`algo-adv`

