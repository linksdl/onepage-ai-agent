+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Rust"
skill_id = "rust"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Rust 内存安全与所有权、Send/Sync 并发、零成本抽象，以及 candle/mistral.rs 推理生态。"
math = false
+++

# Rust

> **等级**：高阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`rust`

## 技能概述

Rust 在 AI 工程里的价值不是"替代 Python 写模型"，而是为延迟敏感、内存敏感、并发敏感的执行层提供安全且高效的底座。所有权与借用让内存错误在编译期暴露，trait 与泛型提供零成本抽象，`Send`/`Sync` 把线程安全写进类型系统。candle、mistral.rs 等项目则说明 Rust 已能承担本地推理、边缘部署和高吞吐服务场景。

主线：**所有权/借用 → 生命周期 → trait 泛型 → 并发安全 → FFI/推理运行时**。

```mermaid
flowchart TD
    A[所有权 Ownership] --> B[借用 Borrowing]
    B --> C[生命周期 Lifetimes]
    C --> D[类型与 Trait 抽象]
    D --> E[Send / Sync 并发]
    E --> F[零成本抽象与 SIMD]
    F --> G[本地推理: candle / mistral.rs]
    G --> H[边缘部署 / 高吞吐服务]
    A --> I[无 GC 的内存安全]
```

## 核心机制

### 1. 所有权与借用

Rust 三条核心规则：
- 每个值有且只有一个所有者。
- 所有者离开作用域，值被释放。
- 可以同时有不可变借用，或只有一个可变借用。

这消除了悬垂指针、双重释放和数据竞争的常见来源，不需要垃圾回收。

### 2. 生命周期

生命周期标注描述引用的有效范围，不改变运行时行为：
```rust
fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    if a.len() > b.len() { a } else { b }
}
```

常见策略是尽量用 owned value 跨异步边界，减少复杂生命周期传播。

### 3. Send / Sync

- `Send`：类型可以安全转移到另一个线程。
- `Sync`：类型可以安全被多个线程共享引用。

编译器会在跨线程边界自动检查这些 trait，把数据竞争从运行时事故变成编译期错误。

### 4. AI 推理生态

- **candle**：纯 Rust 张量/神经网络库，支持加载多种模型权重，适合轻量本地推理。
- **mistral.rs**：面向 Mistral 系列模型的 Rust 推理引擎，强调性能与易用 API。
- 常见用途：边缘设备推理、CLI/桌面内置 AI、低延迟服务、Python 前端 + Rust 核心的混合架构。

## 代码骨架：candle 风格推理

```rust
use candle_core::{Device, Tensor};

fn infer(input: &[f32], weight: &Tensor) -> anyhow::Result<Tensor> {
    let device = Device::Cpu;
    let x = Tensor::from_slice(input, (1, input.len()), &device)?;
    let y = x.matmul(weight)?;
    Ok(y.softmax(1)?)
}
```

工程要点：
- Python 负责研究与训练，Rust 负责热路径与服务层是常见组合。
- FFI 调用要定义清晰 ABI 与所有权边界。
- 异步运行时中避免持有跨 `.await` 的非 Send guard。
- 性能分析用 `cargo bench`、flamegraph 和真实 batch 分布。

## 对比表

| 维度 | Rust | C++ | Python |
|---|---|---|---|
| 内存安全 | 编译期保证 | 依赖人工 | GC/运行时 |
| 性能 | 接近 C++ | 高 | 依赖原生扩展 |
| 并发安全 | 类型系统强约束 | 手动 | GIL/多进程 |
| 开发效率 | 中 | 中低 | 高 |
| AI 生态 | 推理增强中 | 底层库强 | 训练与研究主力 |

## 面试追问链

- **Q：Rust 为什么不需要 GC 也安全？** → 所有权与借用检查在编译期管理内存生命周期。
- **Q：可变借用的限制为什么重要？** → 防止同一数据被并发修改导致数据竞争。
- **Q：Send 和 Sync 区别？** → Send 是跨线程移动所有权，Sync 是跨线程共享引用。
- **Q：为什么 AI 工程要关注 Rust？** → 低延迟推理、边缘部署和资源受限场景需要高性能且安全的执行层。
- **Q：candle 适合训练大模型吗？** → 它更偏轻量推理与本地执行，大规模训练仍以 PyTorch 生态为主。
- **Q：Rust 如何与 Python 混合？** → 用 PyO3/FFI 暴露高性能内核，Python 保留数据准备和调用编排。

## 推荐学习资源

- [The Rust Programming Language](https://doc.rust-lang.org/book/)
- [Rustonomicon](https://doc.rust-lang.org/nomicon/)
- [candle 项目](https://github.com/huggingface/candle)
- [mistral.rs 项目](https://github.com/EricLBuehler/mistral.rs)

## 关联技能点

→ `cpp`、`python`、`cuda`、`simd`、`edge-infer`、`vllm`

