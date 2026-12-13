+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "字符串算法"
skill_id = "algo-string"
level = "入门"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "字符串算法：KMP（next 数组）、Rabin-Karp 滚动哈希、Manacher、回文判断，含对比表与面试追问链。"
math = false
+++

# 字符串算法

> **等级**：入门 ｜ **子领域**：算法与数据结构 ｜ **技能 ID**：`algo-string`

## 技能概述

字符串匹配与回文是面试常考专项：**KMP** 用 next 数组（前缀表）在匹配失败时跳过不可能的位置，实现 $O(n+m)$；**Rabin-Karp** 用滚动哈希快速比较子串；**Manacher** 用奇偶统一与半径复用在线性时间求最长回文子串；回文判断还有中心扩展、DP 等方法。核心是避免暴力匹配/判断的 $O(nm)$。

主线：**暴力匹配的问题 → KMP → Rabin-Karp 滚动哈希 → 回文（中心扩展/DP/Manacher）**。

```mermaid
flowchart TD
    A[字符串问题] --> B{模式匹配?}
    B -->|单模式| C[KMP next数组 O n+m]
    B -->|多模式/哈希| D[Rabin-Karp 滚动哈希]
    B -->|多模式串| E[AC自动机]
    A --> F{回文?}
    F -->|中心扩展| G[O n2]
    F -->|DP| H[O n2 空间O n2]
    F -->|线性| I[Manacher O n]
```

## KMP 算法

**核心**：匹配失败时，利用已匹配部分的信息，把模式串向右"滑动"到可能匹配的位置，而不回退主串指针。

- **next 数组（前缀表/LPS）**：`next[i]` 表示模式串 `pattern[0..i]` 中最长的**相等真前缀与真后缀**长度；
- 匹配时若 `j` 位置失配，令 `j=next[j-1]` 继续比较（主串指针 i 不回退）；
- 构建 next 数组本身是"模式串自我匹配"，$O(m)$；总复杂度 $O(n+m)$。

```python
def build_next(p):
    nxt = [0]*len(p); j = 0
    for i in range(1, len(p)):
        while j and p[i] != p[j]:
            j = nxt[j-1]
        if p[i] == p[j]:
            j += 1
        nxt[i] = j
    return nxt
```

## Rabin-Karp 滚动哈希

把子串映射成哈希值，比较哈希代替比较字符串：

- 预先算模式串哈希，再**滚动**计算文本每个等长窗口的哈希（去掉最高位、加新低位），每次 $O(1)$；
- 哈希相等再逐字符验证（防碰撞）；
- 平均 $O(n+m)$，适合**多模式**匹配与 longer 子串比较；
- 碰撞是关键——用双哈希降低概率。

## 回文判断

| 方法 | 时间 | 空间 | 说明 |
| --- | --- | --- | --- |
| 中心扩展 | $O(n^2)$ | $O(1)$ | 枚举中心向两边扩，解决奇数/偶数长度 |
| 动态规划 | $O(n^2)$ | $O(n^2)$ | `dp[i][j] = a[i]==a[j] and dp[i+1][j-1]` |
| Manacher | $O(n)$ | $O(n)$ | 插入分隔符统一奇偶，复用已知半径 |

**Manacher 关键**：

1. 在字符间插入 `#`（如 `aba` → `#a#b#a#`）统一奇偶回文为奇数长度；
2. 维护 `p[i]`（以 i 为中心的最长半径）与当前最右回文边界 `[center, right]`；
3. 利用对称性 `p[i] = min(p[2*center-i], right-i)` 初始化，再中心扩展，每个位置最多扩展有限次，整体 $O(n)$。

## 方法对比

| 算法 | 用途 | 时间 | 要点 |
| --- | --- | --- | --- |
| KMP | 单模式精确匹配 | $O(n+m)$ | next 数组/前缀函数 |
| Rabin-Karp | 子串哈希匹配 | 平均 $O(n+m)$ | 滚动哈希、防碰撞 |
| AC 自动机 | 多模式串匹配 | $O(n+\sum m)$ | Trie + fail 指针（见 `algo-adv`） |
| Manacher | 最长回文子串 | $O(n)$ | 分隔符 + 半径复用 |

## 面试追问链

1. **Q**：KMP 为什么比暴力匹配快？
   **A**：暴力匹配失配时主串和模式串都回退，重复比较已匹配的内容；KMP 用 next 数组知道已匹配部分的最长相同前后缀，失配时只移动模式串、主串指针不回退，避免重复比较，达成线性。
2. **Q**：next 数组（前缀函数）的含义是什么？
   **A**：`next[i]` 是模式串前缀 `p[0..i]` 中最长的相等真前缀与真后缀长度，表示失配后模式串可以安全跳到的位置（前面这段不用再比）。
3. **Q**：Rabin-Karp 的碰撞怎么处理？
   **A**：哈希相等时逐字符核对确认；用双哈希（两个不同模/基数）使碰撞概率极低。不能只靠哈希值断定相等。
4. **Q**：Manacher 为什么是线性的？
   **A**：插入 `#` 统一奇偶，维护当前最右回文区间，利用对称性让多数位置的半径可直接继承（`min(镜像半径, 到右边界距离)`），只在必要时扩展；每个位置的扩展总量受右边界推进限制，整体 $O(n)$。

## 推荐学习资源

- [VisuAlgo 算法可视化](https://visualgo.net/en)
- [《算法导论》CLRS 官网](https://www.clrs.cc/)
- [LeetCode 题库](https://leetcode.com/)
- [KMP 与字符串算法讲解 (cp-algorithms)](https://cp-algorithms.com/string/)

## 关联技能点

`algo-adv`（Trie/AC 自动机）、`algo-hash`（哈希函数）、`algo-dp`（回文 DP）、`algo-complexity`（复杂度分析）、`cpp-stl`（C++ 标准库）。
