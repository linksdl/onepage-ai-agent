+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "C/C++"
skill_id = "cpp"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "C/C++：智能指针、移动语义、模板与 STL、RAII、内存布局与对齐、并发内存序，含对比表与面试追问链。"
math = false
+++

# C/C++

> **等级**：基础 ｜ **子领域**：编程语言 ｜ **技能 ID**：`cpp`

## 技能概述

C++ 是性能敏感系统（推理引擎、机器人、游戏、高频服务）的主力语言，兼具**底层控制**（内存布局、手动/半自动管理）与**零成本抽象**（模板、STL）。核心知识点：RAII 资源管理、智能指针（unique/shared/weak）、移动语义与完美转发、模板与 STL 容器/算法、对象内存布局与对齐、以及并发的内存模型（原子操作、内存序）。它与 C++ 性能调优（`cpp-perf`）互补：这里讲语言机制，那里讲如何优化。

主线：**RAII 与智能指针 → 移动语义 → 模板与 STL → 内存布局与对齐 → 并发内存序**。

```mermaid
flowchart TD
    A[C++ 核心] --> B[RAII 资源管理]
    B --> C[智能指针<br/>unique/shared/weak]
    A --> D[移动语义<br/>右值引用/转发]
    A --> E[模板与 STL]
    A --> F[内存布局与对齐]
    A --> G[并发内存模型<br/>atomic/内存序]
    C & D & E & F & G --> H[零成本抽象 + 可控性能]
```

## RAII 与智能指针

**RAII（Resource Acquisition Is Initialization）**：把资源（内存、文件、锁）的生命周期绑定到对象生命周期——构造时获取、析构时释放，异常安全、无需手动清理。

| 智能指针 | 所有权 | 特点 |
| --- | --- | --- |
| `unique_ptr` | 独占 | 轻量、不可拷贝可移动，默认首选 |
| `shared_ptr` | 共享（引用计数） | 多所有权，有控制块开销 |
| `weak_ptr` | 弱引用 | 打破 shared_ptr 循环引用 |

- `make_unique` / `make_shared` 优于 `new`（异常安全、shared 只分配一次）；
- `shared_ptr` 循环引用会导致泄漏，用 `weak_ptr` 打破。

## 移动语义

- **右值引用** `T&&` 绑定临时对象，配合移动构造/赋值把资源"转移"而非拷贝（如 vector 移动只搬指针，$O(1)$）；
- `std::move` 把左值转成右值引用（本身不移动，只是类型转换）；
- **完美转发** `std::forward<T>` 保持参数左值/右值属性，用于模板转发（见 `cpp-perf` 的避免拷贝）；
- **Rule of Five**：定义了析构/拷贝构造/拷贝赋值/移动构造/移动赋值时要一并考虑。

## 模板与 STL

- **模板**：泛型编程，`template<typename T>`，编译期实例化，零运行时开销但代码膨胀；特化/偏特化处理特殊类型；
- **STL 容器**：`vector`（连续）、`list`（双向链表）、`deque`、`map/unordered_map`（树/哈希）、`set`；算法 `sort/find/transform` 与迭代器配合（见 `algo-sort`、`algo-hash`、`algo-list`）；
- 选容器的关键是访问模式与复杂度（见 `algo-complexity`）。

## 内存布局与对齐

- **对象布局**：成员函数不占对象空间，虚表指针（+8 字节）、成员按声明排列、编译器可能插入 padding；
- **对齐**：数据地址按倍数对齐（如 8/16 字节），SIMD 指令常需对齐（见 `simd`）；`alignas`/`alignof` 控制；
- **缓存局部性**：连续布局（SoA/AoS，见 `cpp-perf`）影响性能；
- **`sizeof` 与空类**：空类占 1 字节（保证不同对象地址不同）。

## 并发内存序

- **原子操作** `std::atomic<T>` 避免数据竞争；
- **内存序**（memory_order）：`relaxed`（只保证原子性）、`acquire/release`（配对建立同步关系）、`seq_cst`（最严格，全局顺序，默认）；
- 越弱的序性能越好但正确性越难保证；无锁编程需深入理解 happens-before；
- 互斥/锁（`std::mutex`、`lock_guard`）更简单，优先使用（见 `go-lang` 的并发对比）。

## 面试追问链

1. **Q**：`std::move` 真的移动了吗？
   **A**：没有。`std::move` 只是把值强制转成右值引用，是否真正"移动"取决于接收方类型的移动构造/赋值实现。如 `std::vector` 移动是 O(1) 搬指针，但 `std::array` 的移动仍是逐元素拷贝。
2. **Q**：`shared_ptr` 循环引用为什么泄漏，怎么解决？
   **A**：两个对象互持 `shared_ptr` 使引用计数永不为 0，析构不了。把其中一方改为 `weak_ptr`（不增加引用计数）即可打破循环。
3. **Q**：RAII 的好处是什么？
   **A**：资源生命周期绑定对象，构造获取、析构释放，异常时栈展开会自动析构，避免忘记释放/异常泄漏，代码更简洁安全。
4. **Q**：内存序 `acquire/release` 的作用？
   **A**：`release`（写）与 `acquire`（读）配对时，建立 happens-before 同步关系，保证 release 之前的写对 acquire 之后的读可见。比 seq_cst 宽松、性能更好，但需正确配对使用。

## 推荐学习资源

- [cppreference](https://en.cppreference.com/)
- [《Effective Modern C++》(Scott Meyers)](https://www.oreilly.com/library/view/effective-modern-c/9781491908419/)
- [C++ 并发实战 (Anthony Williams)](https://www.oreilly.com/library/view/c-concurrency-in/9781449341955/)
- [Rust 官方教材（对比所有权）](https://doc.rust-lang.org/book/)

## 关联技能点

`cpp-perf`（C++ 性能调优）、`simd`（向量化）、`algo-stl`/`cpp-stl`（标准库）、`go-lang`（并发模型对比）、`cuda`（GPU 编程）、`algo-hash`（unordered_map）、`algo-sort`（std::sort）。
