+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CUDA"
skill_id = "cuda"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "CUDA 编程：线程层次（thread/block/grid）、内存模型与访存优化、核函数编写、流与异步、Nsight 调优，含代码与面试追问链。"
math = false
+++

# CUDA

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`cuda`

## 技能概述

CUDA 是 NVIDIA GPU 的并行编程模型，是深度学习底层加速的基石（PyTorch/TensorRT 的算子最终都是 CUDA kernel）。掌握 CUDA 能写高性能自定义算子、优化显存与访存、用 Nsight 定位瓶颈。核心：**线程层次结构 → 内存层次 → kernel 编程 → 流与异步 → 性能调优**。

主线：**GPU 线程模型 → 内存层次 → kernel 编程 → 访存/占用率优化 → 流与异步 → Nsight**。

```mermaid
flowchart TD
    A[Grid 网格] --> B[Block 线程块]
    B --> C[Thread 线程]
    C --> D[每个线程处理数据]
    A --> E[内存层次]
    E --> E1[全局显存 大慢]
    E --> E2[共享内存 块内快]
    E --> E3[寄存器 最快]
    E --> E4[常量/纹理内存]
    D --> F[优化]
    F --> F1[合并访存 coalescing]
    F --> F2[占用率 occupancy]
    F --> F3[减少分支发散]
    F --> F4[Stream 异步并发]
    F --> G[Nsight 调优]
```

## 线程层次

- **Thread**：最小执行单元，各有私有寄存器/local memory；
- **Block（thread block）**：一组线程（如 256/1024），可共享 **shared memory**、可同步（`__syncthreads`），调度到一个 SM 上；
- **Grid**：多个 block 组成一次 kernel 启动。

用 `threadIdx`（块内索引）、`blockIdx`（块索引）、`blockDim`（块大小）算全局索引：`i = blockIdx.x*blockDim.x + threadIdx.x`。线程按 **warp**（32 线程）调度执行（SIMT）。

## 内存层次与优化

| 内存 | 作用域 | 特点 |
| --- | --- | --- |
| 寄存器 | 每线程 | 最快、数量有限 |
| 共享内存 | 每 block | 快、块内共享、有限（几十 KB） |
| 全局显存 | 所有线程 | 大但慢（~数百周期） |
| 常量/纹理 | 只读 | 缓存优化 |

优化关键：
- **合并访存（coalescing）**：相邻线程访问相邻地址，一次事务取回，避免strided访问；
- **共享内存**：缓存重用数据（如矩阵乘 tile），减少全局访存；
- **bank conflict**：共享内存分 bank，多线程访问同 bank 会串行化；
- **占用率（occupancy）**：每个 SM 活跃 warp 数，受寄存器/共享内存用量限制，太低隐藏不了访存延迟；
- **分支发散（divergence）**：同 warp 内线程走不同分支会串行执行。

## Kernel 与流

```cuda
__global__ void add_kernel(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];       // 边界检查
}

// host 端启动
int n = 1<<20;
int blocks = (n + 255) / 256;
add_kernel<<<blocks, 256>>>(d_a, d_b, d_c, n);   // grid, block
cudaDeviceSynchronize();
```

**Stream（流）**：一系列按顺序执行的 kernel/拷贝操作，不同 stream 可并发。用异步拷贝 `cudaMemcpyAsync` + stream 重叠数据传输与计算。CUDA Events 计时/同步。

## 调优工具

- **nvprof / Nsight Compute**：单 kernel 详细分析（访存吞吐、占用率、分支效率、指令数）；
- **Nsight Systems**：全局时间线（kernel、拷贝、CPU 间隙），找 CPU-GPU 同步瓶颈；
- **occupancy calculator**：算理论占用率；
- `cudaEventElapsedTime` 精确计时 kernel。

**Triton** 提供 Python 级 kernel 编程（自动管理内存/线程），写自定义算子更高效（见 `simd`/`cuda` 对比）。

## 面试追问链

- **Q：thread/block/grid 的关系？** → grid 含多个 block，block 含多个 thread；block 内可共享内存同步，跨 block 不直接同步。
- **Q：warp 是什么？为什么重要？** → 32 线程的调度单位，分支发散按 warp 发生，访存合并也按 warp。
- **Q：什么是合并访存？** → 相邻线程访问连续内存，一次内存事务服务整个 warp，带宽利用率高。
- **Q：共享内存的作用与限制？** → 块内高速共享、缓存重用数据；容量小、有 bank conflict。
- **Q：占用率是什么？越高越好吗？** → 每 SM 活跃 warp 比例，太低无法隐藏延迟；但过高可能因资源竞争反而变慢，需权衡。
- **Q：为什么分支发散慢？** → 同 warp 线程执行不同分支时，硬件串行执行各分支路径。
- **Q：stream 的作用？** → 让不同操作流并发，用异步拷贝与 kernel 重叠隐藏传输延迟。
- **Q：怎么定位 kernel 瓶颈？** → Nsight Compute 看访存/计算/占用率，Nsight Systems 看全局时间线与同步开销。

## 推荐学习资源

- [NVIDIA CUDA 文档](https://docs.nvidia.com/cuda/)
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [Triton 官方文档](https://triton-lang.org/)

## 关联技能点

→ `simd`（CPU 向量化对比）、`jetson`（边缘 GPU）、`dist-train`（多卡通信）、`tensorflow`/`pytorch`（框架的底层算子）、`llm-system`（推理 kernel 优化）
