+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Triton"
skill_id = "triton"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Triton：Python 级 GPU kernel 编程、tl.load/store 与块编程、算子融合与 FlashAttention 定制、性能调优，含代码与面试追问链。"
math = true
+++

# Triton

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`triton`

## 技能概述

Triton 是 OpenAI 开源的 GPU kernel 编程语言——用 Python 写 kernel，编译器自动处理线程映射、内存合并、共享内存管理，比手写 CUDA 高效得多，性能接近专家手写。它是实现**自定义算子融合**（如 FlashAttention、算子融合、量化 kernel）的利器，PyTorch 2 的 `torch.compile` 底层也用它生成 kernel。

主线：**为什么用 Triton → 块编程模型 → tl 原语 → 算子融合实战 → 调优**。

```mermaid
flowchart TD
    A[Python 函数] --> B[@triton.jit kernel<br/>按 program_id 分块]
    B --> C[tl.load/tl.store<br/>块级访存]
    C --> D[块内计算<br/>tl.dot/算术]
    D --> E[编译为 GPU kernel<br/>自动线程/内存管理]
    E --> F[算子融合<br/>减少显存往返]
    F --> G[FlashAttention/SwiGLU/量化]
```

## 块编程模型

Triton 的核心是**按 program（程序块）编程**：grid 中每个 program 由 `program_id` 标识，负责处理一块数据（BLOCK_SIZE 个元素）。你在 kernel 里写对一个 block 的操作，编译器自动把它映射到线程/warp，管理并行。相比 CUDA 手动管理 threadIdx/blockIdx，Triton 心智负担小得多。

**tl 原语**：`tl.load`/`tl.store`（带 mask 处理边界）、`tl.arange`（块内索引）、`tl.dot`（矩阵乘，用 Tensor Core）、`tl.exp` 等逐元素运算、mask 处理越界。

## 算子融合

深度学习慢常因**显存往返**：多个小算子各自读显存→算→写回，中间结果反复搬运。Triton 把多个操作**融合成一个 kernel**，数据在寄存器/共享内存里连续处理，大幅减少显存 IO。典型：softmax、LayerNorm、SwiGLU、bias+激活 融合。

**FlashAttention** 是经典：把注意力的 QK^T、softmax、AV 融合成一个 kernel，用分块（tiling）避免物化 $N\times N$ 注意力矩阵，显存 $O(N)$、速度快数倍（见 `tf-attention`）。

## 代码示例：向量加 + 注意力思想

```python
import triton, triton.language as tl

@triton.jit
def add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask, other=0.)
    y = tl.load(y_ptr + offs, mask=mask, other=0.)
    tl.store(out_ptr + offs, x + y, mask=mask)

def add(x, y):
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), 1024),)
    add_kernel[grid](x, y, out, x.numel(), BLOCK=1024)
    return out
```

调用 `[grid](...)` 指定 grid，`BLOCK` 等 `tl.constexpr` 编译期常量（不同值触发重编译）。

## 调优

- **BLOCK_SIZE**：影响并行度与每 program 工作量，需 sweep；
- **num_warps**：每 program 的 warp 数；
- **访存合并**：连续地址、对齐；
- **用 `tl.dot`** 触发 Tensor Core 加速矩阵乘；
- **Profiling**：`triton.testing.do_bench` 测速、Nsight 看瓶颈；
- 避免 kernel 内复杂控制流与频繁重编译。

| 维度 | Triton | CUDA |
| --- | --- | --- |
| 语言 | Python | C++ |
| 线程管理 | 编译器自动 | 手动 |
| 上手 | 快 | 难 |
| 性能 | 接近手写 | 极致可控 |

## 面试追问链

- **Q：Triton 相比 CUDA 的优势？** → Python 写、编译器管理线程/内存、上手快、性能接近手写。
- **Q：什么是算子融合？为什么快？** → 把多算子合一 kernel，减少中间结果显存往返（显存 IO 是瓶颈）。
- **Q：FlashAttention 的核心思想？** → 分块计算注意力、不物化 $N\times N$ 矩阵，显存 $O(N)$、速度快。
- **Q：`tl.constexpr` 的作用？** → 编译期常量，不同值生成不同 kernel（影响优化），如 BLOCK_SIZE。
- **Q：mask 在 Triton 里为什么重要？** → 处理非整块边界，避免越界访存。
- **Q：`tl.dot` 为什么快？** → 映射到 GPU Tensor Core 做混合精度矩阵乘。
- **Q：怎么调 Triton kernel 性能？** → sweep BLOCK_SIZE/num_warps、保证访存合并、用 tl.dot、profiling。
- **Q：Triton 和 torch.compile 的关系？** → torch.compile 用 Triton 作为后端生成融合 kernel（Inductor）。

## 推荐学习资源

- [Triton 官方文档与教程](https://triton-lang.org/main/getting-started/tutorials/)
- [FlashAttention 论文](https://arxiv.org/abs/2205.14135)
- [Triton 论文](https://arxiv.org/abs/2003.07428)

## 关联技能点

→ `cuda`（底层对比）、`simd`（CPU 向量化对比）、`tf-attention`（FlashAttention）、`quant`（量化 kernel）、`jetson`（边缘优化）、`llm-system`（推理 kernel）
