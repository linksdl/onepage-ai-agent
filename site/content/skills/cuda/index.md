+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "CUDA"
skill_id = "cuda"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 10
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

<!-- course-full-migration:d2l:hardware -->
## 硬件

很好地理解算法和模型才可以捕获统计方面的问题，构建出具有出色性能的系统。同时，至少对底层硬件有一定的了解也是必不可少的。本节不能替代硬件和系统设计的相关课程。相反，本节的内容可以作为理解某些算法为什么比其他算法更高效以及如何实现良好吞吐量的起点。一个好的设计可以很容易地在性能上造就数量级的差异，这也是后续产生的能够训练网络（例如，训练时间为$1$周）和无法训练网络（训练时间为$3$个月，导致错过截止期）之间的差异。我们先从计算机的研究开始。然后深入查看CPU和GPU。最后，再查看数据中心或云中的多台计算机的连接方式。

![每个程序员都应该知道的延迟数字](/img/d2l/latencynumbers.png)

也可以通过 下图进行简单的了解，图片源自科林·斯科特的[互动帖子](https://people.eecs.berkeley.edu/~rcs/research/interactive_latency.html)，在帖子中很好地概述了过去十年的进展。原始的数字是取自于杰夫迪恩的[Stanford讲座](https://static.googleusercontent.com/media/research.google.com/en//people/jeff/Stanford-DL-Nov-2010.pdf)。下面的讨论解释了这些数字的一些基本原理，以及它们如何指导我们去设计算法。下面的讨论是非常笼统和粗略的。很显然，它并不能代替一门完整的课程，而只是为了给统计建模者提供足够的信息，让他们做出合适的设计决策。对于计算机体系结构的深入概述，建议读者参考 Hennessy 等（2011）或关于该主题的最新课程，例如[Arste Asanovic](http://inst.eecs.berkeley.edu/~cs152/sp19/)。

### 计算机

大多数深度学习研究者和实践者都可以使用一台具有相当数量的内存、计算资源、某种形式的加速器（如一个或者多个GPU）的计算机。计算机由以下关键部件组成：

* 一个处理器（也被称为CPU），它除了能够运行操作系统和许多其他功能之外，还能够执行给定的程序。它通常由$8$个或更多个核心组成；
* 内存（随机访问存储，RAM）用于存储和检索计算结果，如权重向量和激活参数，以及训练数据；
* 一个或多个以太网连接，速度从1GB/s到100GB/s不等。在高端服务器上可能用到更高级的互连；
* 高速扩展总线（PCIe）用于系统连接一个或多个GPU。服务器最多有$8$个加速卡，通常以更高级的拓扑方式连接，而桌面系统则有$1$个或$2$个加速卡，具体取决于用户的预算和电源负载的大小；
* 持久性存储设备，如磁盘驱动器、固态驱动器，在许多情况下使用高速扩展总线连接。它为系统需要的训练数据和中间检查点需要的存储提供了足够的传输速度。

![计算机组件的连接](/img/d2l/mobo-symbol.svg)

如 下图所示，高速扩展总线由直接连接到CPU的多个通道组成，将CPU与大多数组件（网络、GPU和存储）连接在一起。例如，AMD的Threadripper3有$64$个PCIe4.0通道，每个通道都能够双向传输16Gbit/s的数据。内存直接连接到CPU，总带宽高达100GB/s。

当我们在计算机上运行代码时，需要将数据转移到处理器上（CPU或GPU）执行计算，然后将结果从处理器移回到随机访问存储和持久存储器中。因此，为了获得良好的性能，需要确保每一步工作都能无缝链接，而不希望系统中的任何一部分成为主要的瓶颈。例如，如果不能快速加载图像，那么处理器就无事可做。同样地，如果不能快速移动矩阵到CPU（或GPU）上，那么CPU（或GPU）就会无法全速运行。最后，如果希望在网络上同步多台计算机，那么网络就不应该拖累计算速度。一种选择是通信和计算交错进行。接下来将详细地介绍各个组件。

### 内存

最基本的内存主要用于存储需要随时访问的数据。目前，CPU的内存通常为[DDR4](https://en.wikipedia.org/wiki/DDR4_SDRAM)类型，每个模块提供20-25Gb/s的带宽。每个模块都有一条$64$位宽的总线。通常使用成对的内存模块来允许多个通道。CPU有$2$到$4$个内存通道，也就是说，它们内存带宽的峰值在40GB/s到100GB/s之间。一般每个通道有两个物理存储体（bank）。例如AMD的Zen 3 Threadripper有$8$个插槽。

虽然这些数字令人印象深刻，但实际上它们只能说明了一部分故事。当我们想要从内存中读取一部分内容时，需要先告诉内存模块在哪里可以找到信息。也就是说，我们需要先将*地址*（address）发送到RAM。然后我们可以选择只读取一条$64$位记录还是一长串记录。后者称为*突发读取*（burst read）。概括地说，向内存发送地址并设置传输大约需要100ns（细节取决于所用内存芯片的特定定时系数），每个后续传输只需要0.2ns。总之，第一次读取的成本是后续读取的500倍！请注意，每秒最多可以执行一千万次随机读取。这说明应该尽可能地避免随机内存访问，而是使用突发模式读取和写入。

当考虑到拥有多个物理存储体时，事情就更加复杂了。每个存储体大部分时候都可以独立地读取内存。这意味着两件事。一方面，如果随机读操作均匀分布在内存中，那么有效的随机读操作次数将高达4倍。这也意味着执行随机读取仍然不是一个好主意，因为突发读取的速度也快了4倍。另一方面，由于内存对齐是$64$位边界，因此最好将任何数据结构与相同的边界对齐。当设置了适当的标志时，编译器基本上就是[自动化](https://en.wikipedia.org/wiki/Data_structure_alignment)地执行对齐操作。我们鼓励好奇的读者回顾一下[Zeshan Chishti关于DRAM的讲座](http://web.cecs.pdx.edu/~zeshan/ece585_lec5.pdf)。

GPU内存的带宽要求甚至更高，因为它们的处理单元比CPU多得多。总的来说，解决这些问题有两种选择。首先是使内存总线变得更宽。例如，NVIDIA的RTX 2080Ti有一条352位宽的总线。这样就可以同时传输更多的信息。其次，GPU使用特定的高性能内存。消费级设备，如NVIDIA的RTX和Titan系列，通常使用[GDDR6](https://en.wikipedia.org/wiki/GDDR6_SDRAM）芯片，总带宽超过500GB/s。另一种选择是使用HBM（高带宽存储器)模块。它们使用截然不同的接口，直接与专用硅片上的GPU连接。这使得它们非常昂贵，通常仅限于高端服务器芯片，如NVIDIA Volta V100系列加速卡。毫不意外的是GPU的内存通常比CPU的内存小得多，因为前者的成本更高。就目的而言，它们的性能与特征大体上是相似的，只是GPU的速度更快。就本书而言，我们完全可以忽略细节，因为这些技术只在调整GPU核心以获得高吞吐量时才起作用。

### 存储器

随机访问存储的一些关键特性是 *带宽*（bandwidth）和 *延迟*（latency）。存储设备也是如此，只是不同设备之间的特性差异可能更大。

#### 硬盘驱动器

*硬盘驱动器*（hard disk drive，HDD）已经使用了半个多世纪。简单的说，它们包含许多旋转的盘片，这些盘片的磁头可以放置在任何给定的磁道上进行读写。高端磁盘在$9$个盘片上可容纳高达16TB的容量。硬盘的主要优点之一是相对便宜，而它们的众多缺点之一是典型的灾难性故障模式和相对较高的读取延迟。

要理解后者，请了解一个事实即硬盘驱动器的转速大约为7200RPM（每分钟转数）。它们如果转速再快些，就会由于施加在碟片上的离心力而破碎。在访问磁盘上的特定扇区时，还有一个关键问题：需要等待碟片旋转到位（可以移动磁头，但是无法对磁盘加速）。因此，可能需要$8$毫秒才能使用请求的数据。一种常见的描述方式是，硬盘驱动器可以以大约100IOPs（每秒输入/输出操作）的速度工作，并且在过去二十年中这个数字基本上没变。同样糟糕的是，带宽（大约为100-200MB/s）也很难增加。毕竟，每个磁头读取一个磁道的比特，因此比特率只随信息密度的平方根缩放。因此，对于非常大的数据集，HDD正迅速降级为归档存储和低级存储。

#### 固态驱动器

固态驱动器（solid state drives，SSD）使用闪存持久地存储信息。这允许更快地访问存储的记录。现代的固态驱动器的IOPs可以达到$10$万到$50$万，比硬盘驱动器快3个数量级。而且，它们的带宽可以达到1-3GB/s，比硬盘驱动器快一个数量级。这些改进听起来好的难以置信，而事实上受固态驱动器的设计方式，它仍然存在下面的附加条件。

* 固态驱动器以块的方式（256KB或更大）存储信息。块只能作为一个整体来写入，因此需要耗费大量的时间，导致固态驱动器在按位随机写入时性能非常差。而且通常数据写入需要大量的时间还因为块必须被读取、擦除，然后再重新写入新的信息。如今固态驱动器的控制器和固件已经开发出了缓解这种情况的算法。尽管有了算法，写入速度仍然会比读取慢得多，特别是对于QLC（四层单元）固态驱动器。提高性能的关键是维护操作的“队列”，在队列中尽可能地优先读取和写入大的块。
* 固态驱动器中的存储单元磨损得比较快（通常在几千次写入之后就已经老化了）。磨损程度保护算法能够将退化平摊到许多单元。也就是说，不建议将固态驱动器用于交换分区文件或大型日志文件。
* 最后，带宽的大幅增加迫使计算机设计者将固态驱动器与PCIe总线相连接，这种驱动器称为NVMe（非易失性内存增强），其最多可以使用$4$个PCIe通道。在PCIe4.0上最高可达8GB/s。

#### 云存储

云存储提供了一系列可配置的性能。也就是说，虚拟机的存储在数量和速度上都能根据用户需要进行动态分配。建议用户在延迟太高时（例如，在训练期间存在许多小记录时）增加IOPs的配置数。

### CPU

中央处理器（central processing unit，CPU）是任何计算机的核心。它们由许多关键组件组成：*处理器核心*（processor cores）用于执行机器代码的；*总线*（bus）用于连接不同组件（注意，总线会因为处理器型号、各代产品和供应商之间的特定拓扑结构有明显不同）；*缓存*（cach）相比主内存实现更高的读取带宽和更低的延迟内存访问。最后，因为高性能线性代数和卷积运算常见于媒体处理和机器学习中，所以几乎所有的现代CPU都包含*向量处理单元*（vector processing unit）为这些计算提供辅助。

![Intel Skylake消费级四核CPU](/img/d2l/skylake.svg)

 下图描述了Intel Skylake消费级四核CPU。它包含一个集成GPU、缓存和一个连接四个核心的环总线。例如，以太网、WiFi、蓝牙、SSD控制器和USB这些外围设备要么是芯片组的一部分，要么通过PCIe直接连接到CPU。

#### 微体系结构

每个处理器核心都由一组相当复杂的组件组成。虽然不同时代的产品和供应商的细节有所不同，但基本功能都是标准的。前端加载指令并尝试预测将采用哪条路径（例如，为了控制流），然后将指令从汇编代码解码为微指令。汇编代码通常不是处理器执行的最低级别代码，而复杂的微指令却可以被解码成一组更低级的操作，然后由实际的执行核心处理。通常执行核心能够同时执行许多操作，例如， 下图的ARM Cortex A77核心可以同时执行多达$8$个操作。

![ARM Cortex A77微体系结构](/img/d2l/a77.svg)

这意味着高效的程序可以在每个时钟周期内执行多条指令，前提是这些指令可以独立执行。不是所有的处理单元都是平等的。一些专用于处理整数指令，而另一些则针对浮点性能进行了优化。为了提高吞吐量，处理器还可以在分支指令中同时执行多条代码路径，然后丢弃未选择分支的结果。这就是为什么前端的分支预测单元很重要，因为只有最有希望的路径才会被继续执行。

#### 矢量化

深度学习的计算量非常大。因此，为了满足机器学习的需要，CPU需要在一个时钟周期内执行许多操作。这种执行方式是通过向量处理单元实现的。这些处理单元有不同的名称:在ARM上叫做NEON,在x86上被称为[AVX2](https://en.wikipedia.org/wiki/Advanced_Vector_Extensions)。一个常见的功能是它们能够执行单指令多数据（single instruction multiple data，SIMD）操作。 下图显示了如何在ARM上的一个时钟周期中完成$8$个整数加法。

![128位NEON矢量化](/img/d2l/neon128.svg)

根据体系结构的选择，此类寄存器最长可达$512$位，最多可组合$64$对数字。例如，我们可能会将两个数字相乘，然后与第三个数字相加，这也称为乘加融合（fused multiply-add）。Intel的[OpenVino](https://01.org/openvinotoolkit)就是使用这些处理器来获得可观的吞吐量，以便在服务器级CPU上进行深度学习。不过请注意，这个数字与GPU的能力相比则相形见绌。例如，NVIDIA的RTX 2080Ti拥有$4352$个CUDA核心，每个核心都能够在任何时候处理这样的操作。

#### 缓存

考虑以下情况：我们有一个中等规模的$4$核心的CPU，如 下图所示，运行在2GHz频率。此外，假设向量处理单元启用了$256$位带宽的AVX2，其IPC（指令/时钟）计数为1。进一步假设从内存中获取用于AVX2操作的指令至少需要一个寄存器。这意味着CPU每个时钟周期需要消耗$4 \times 256 \text{ bit} = 128 \text{ bytes}$的数据。除非我们能够每秒向处理器传输$2 \times 10^9 \times 128 = 256 \times 10^9$字节，否则用于处理的数据将会不足。不幸的是，这种芯片的存储器接口仅支持20-40Gb/s的数据传输，即少了一个数量级。解决方法是尽可能避免从内存中加载新数据，而是将数据放在CPU的缓存上。这就是使用缓存的地方。通常使用以下名称或概念。

* **寄存器**，严格来说不是缓存的一部分，用于帮助组织指令。也就是说，寄存器是CPU可以以时钟速度访问而没有延迟的存储位置。CPU有几十个寄存器，因此有效地使用寄存器取决于编译器（或程序员）。例如，C语言有一个`register`关键字。
* **一级缓存**是应对高内存带宽要求的第一道防线。一级缓存很小（常见的大小可能是32-64KB），内容通常分为数据和指令。当数据在一级缓存中被找到时，其访问速度非常快，如果没有在那里找到，搜索将沿着缓存层次结构向下寻找。
* **二级缓存**是下一站。根据架构设计和处理器大小的不同，它们可能是独占的也可能是共享的。即它们可能只能由给定的核心访问，或者在多个核心之间共享。二级缓存比一级缓存大（通常每个核心256-512KB），而速度也更慢。此外，我们首先需要检查以确定数据不在一级缓存中，才会访问二级缓存中的内容，这会增加少量的额外延迟。
* **三级缓存**在多个核之间共享，并且可以非常大。AMD的EPYC 3服务器的CPU在多个芯片上拥有高达256MB的高速缓存。更常见的数字在4-8MB范围内。

预测下一步需要哪个存储设备是优化芯片设计的关键参数之一。例如，建议以*向前*的方向遍历内存，因为大多数缓存算法将试图*向前读取*（read forward）而不是向后读取。同样，将内存访问模式保持在本地也是提高性能的一个好方法。

添加缓存是一把双刃剑。一方面，它能确保处理器核心不缺乏数据。但同时，它也增加了芯片尺寸，消耗了原本可以用来提高处理能力的面积。此外，*缓存未命中*的代价可能会很昂贵。考虑最坏的情况，如 下图所示的*错误共享*（false sharing）。当处理器$1$上的线程请求数据时，内存位置缓存在处理器$0$上。为了满足获取需要，处理器$0$需要停止它正在做的事情，将信息写回主内存，然后让处理器$1$从内存中读取它。在此操作期间，两个处理器都需要等待。与高效的单处理器实现相比，这种代码在多个处理器上运行的速度可能要慢得多。这就是为什么缓存大小（除了物理大小之外）有实际限制的另一个原因。

![错误共享（图片由英特尔提供）](/img/d2l/falsesharing.svg)

### GPU和其他加速卡

毫不夸张地说，如果没有GPU，深度学习就不会成功。基于同样的原因，有理由认为GPU制造商的财富由于深度学习而显著增加。这种硬件和算法的协同进化导致了这样一种情况：无论好坏，深度学习都是更可取的统计建模范式。因此，了解GPU和其他加速卡（如TPU Jouppi 等（2017））的具体好处是值得的。

值得注意的是，在实践中经常会有这样一个判别：加速卡是为训练还是推断而优化的。对于后者，我们只需要计算网络中的前向传播。而反向传播不需要存储中间数据。还有，我们可能不需要非常精确的计算（FP16或INT8通常就足够了）。对于前者，即训练过程中需要存储所有的中间结果用来计算梯度。而且，累积梯度也需要更高的精度，以避免数值下溢（或溢出）。这意味着最低要求也是FP16（或FP16与FP32的混合精度）。所有这些都需要更快、更大的内存（HBM2或者GDDR6）和更高的处理能力。例如，NVIDIA优化了[Turing](https://devblogs.nvidia.com/nvidia-turing-architecture-in-depth/) T4 GPU用于推断和V100 GPU用于训练。

回想一下如 下图所示的矢量化。处理器核心中添加向量处理单元可以显著提高吞吐量。例如，在 下图的例子中，我们能够同时执行$16$个操作。首先，如果我们添加的运算不仅优化了向量运算，而且优化了矩阵运算，会有什么好处？稍后我们将讨论基于这个策略引入的张量核（tensor cores）。第二，如果我们增加更多的核心呢？简而言之，以上就是GPU设计决策中的两种策略。 下图给出了基本处理块的概述。它包含$16$个整数单位和$16$个浮点单位。除此之外，两个张量核加速了与深度学习相关的附加操作的狭窄的子集。每个流式多处理器都由这样的四个块组成。

![NVIDIA Turing处理块（图片由英伟达提供）](/img/d2l/turing-processing-block.png)
:width:`150px`

接下来，将$12$个流式多处理器分组为图形处理集群，这些集群构成了高端TU102处理器。充足的内存通道和二级缓存完善了配置。 下图有相关的细节。设计这种设备的原因之一是可以根据需要独立地添加或删除模块，从而满足设计更紧凑的芯片和处理良品率问题（故障模块可能无法激活）的需要。幸运的是，在CUDA和框架代码层之下，这类设备的编程对深度学习的临时研究员隐藏得很好。特别是，只要有可用的资源GPU上就可以同时执行多个程序。尽管如此，了解设备的局限性是值得的，以避免对应的设备内存的型号不合适。

![NVIDIA Turing架构（图片由英伟达提供）](/img/d2l/turing.png)
:width:`350px`

最后值得一提的是*张量核*（tensor core）。它们是最近增加更多优化电路趋势的一个例子，这些优化电路对深度学习特别有效。例如，TPU添加了用于快速矩阵乘法的脉动阵列 Kung（1988），这种设计是为了支持非常小数量（第一代TPU支持数量为1）的大型操作。而张量核是另一个极端。它们针对$4 \times 4$和$16 \times 16$矩阵之间的小型运算进行了优化，具体取决于它们的数值精度。 下图给出了优化的概述。

![NVIDIA Turing架构中的张量核心（图片由英伟达提供）](/img/d2l/tensorcore.jpg)
:width:`400px`

显然，我们最终会在优化计算时做出某些妥协。其中之一是GPU不太擅长处理稀疏数据和中断。尽管有一些明显的例外，如[Gunrock](https://github.com/gunrock/gunrock) Wang 等（2016），但GPU擅长的高带宽突发读取操作并不适合稀疏的矩阵和向量的访问模式。访问稀疏数据和处理中断这两个目标是一个积极研究的领域。例如：[DGL](http://dgl.ai)，一个专为图深度学习而设计的库。

### 网络和总线

每当单个设备不足以进行优化时，我们就需要来回传输数据以实现同步处理，于是网络和总线就派上了用场。我们有许多设计参数：带宽、成本、距离和灵活性。应用的末端有WiFi，它有非常好的使用范围，非常容易使用（毕竟没有线缆），而且还便宜，但它提供的带宽和延迟相对一般。头脑正常的机器学习研究人员都不会用它来构建服务器集群。接下来的内容中将重点关注适合深度学习的互连方式。

* **PCIe**，一种专用总线，用于每个通道点到点连接的高带宽需求（在$16$通道插槽中的PCIe4.0上高达32GB/s），延迟时间为个位数的微秒（5μs）。PCIe链接非常宝贵。处理器拥有的数量：AMD的EPYC 3有$128$个通道，Intel的Xeon每个芯片有$48$个通道；在桌面级CPU上，数字分别是$20$（Ryzen9）和$16$（Core i9）。由于GPU通常有$16$个通道，这就限制了以全带宽与CPU连接的GPU数量。毕竟，它们还需要与其他高带宽外围设备（如存储和以太网）共享链路。与RAM访问一样，由于减少了数据包的开销，因此更适合大批量数据传输。
* **以太网**，连接计算机最常用的方式。虽然它比PCIe慢得多，但它的安装成本非常低，而且具有很强的弹性，覆盖的距离也要长得多。低级服务器的典型带宽为1GBit/s。高端设备（如云中的[C5实例](https://aws.amazon.com/ec2/instance-types/c5/））提供10～100GBit/s的带宽。与以前所有的情况一样，数据传输有很大的开销。请注意，原始以太网几乎从不被直接使用，而是在物理互连之上使用执行的协议（例如UDP或TCP/IP)。这进一步增加了开销。与PCIe类似，以太网旨在连接两个设备，例如计算机和交换机。
* **交换机**，一种连接多个设备的方式，该连接方式下的任何一对设备都可以同时执行（通常是全带宽）点对点连接。例如，以太网交换机可能以高带宽连接$40$台服务器。请注意，交换机并不是传统计算机网络所独有的。甚至PCIe通道也可以是[可交换的](https://www.broadcom.com/products/pcie-switches-bridges/pcie-switches)，例如：[P2实例](https://aws.amazon.com/ec2/instance-types/p2/)就是将大量GPU连接到主机处理器。
* **NVLink**，是PCIe的替代品，适用于非常高带宽的互连。它为每条链路提供高达300Gbit/s的数据传输速率。服务器GPU（Volta V100）有六个链路。而消费级GPU（RTX 2080Ti）只有一个链路，运行速度也降低到100Gbit/s。建议使用[NCCL](https://github.com/NVIDIA/nccl)来实现GPU之间的高速数据传输。

### 更多延迟

 下图和 下图中的小结来自[Eliot Eshelman](https://gist.github.com/eshelman)，他们将数字的更新版本保存到[GitHub gist](https://gist.github.com/eshelman/343a1c46cb3fba142c1afdcdeec17646)。

:常见延迟。

| Action | Time | Notes |
| :----------------------------------------- | -----: | :---------------------------------------------- |
| L1 cache reference/hit                     | 1.5 ns | 4 cycles                                        |
| Floating-point add/mult/FMA                | 1.5 ns | 4 cycles                                        |
| L2 cache reference/hit                     |   5 ns | 12 ~ 17 cycles                                  |
| Branch mispredict                          |   6 ns | 15 ~ 20 cycles                                  |
| L3 cache hit (unshared cache)              |  16 ns | 42 cycles                                       |
| L3 cache hit (shared in another core)      |  25 ns | 65 cycles                                       |
| Mutex lock/unlock                          |  25 ns |                                                 |
| L3 cache hit (modified in another core)    |  29 ns | 75 cycles                                       |
| L3 cache hit (on a remote CPU socket)      |  40 ns | 100 ~ 300 cycles (40 ~ 116 ns)                  |
| QPI hop to a another CPU (per hop)         |  40 ns |                                                 |
| 64MB memory ref. (local CPU)          |  46 ns | TinyMemBench on Broadwell E5-2690v4             |
| 64MB memory ref. (remote CPU)         |  70 ns | TinyMemBench on Broadwell E5-2690v4             |
| 256MB memory ref. (local CPU)         |  75 ns | TinyMemBench on Broadwell E5-2690v4             |
| Intel Optane random write                  |  94 ns | UCSD Non-Volatile Systems Lab                   |
| 256MB memory ref. (remote CPU)        | 120 ns | TinyMemBench on Broadwell E5-2690v4             |
| Intel Optane random read                   | 305 ns | UCSD Non-Volatile Systems Lab                   |
| Send 4KB over 100 Gbps HPC fabric          |   1 μs | MVAPICH2 over Intel Omni-Path                   |
| Compress 1KB with Google Snappy            |   3 μs |                                                 |
| Send 4KB over 10 Gbps ethernet             |  10 μs |                                                 |
| Write 4KB randomly to NVMe SSD             |  30 μs | DC P3608 NVMe SSD (QOS 99% is 500μs)            |
| Transfer 1MB to/from NVLink GPU            |  30 μs | ~33GB/s on NVIDIA 40GB NVLink                 |
| Transfer 1MB to/from PCI-E GPU             |  80 μs | ~12GB/s on PCIe 3.0 x16 link                  |
| Read 4KB randomly from NVMe SSD            | 120 μs | DC P3608 NVMe SSD (QOS 99%)                     |
| Read 1MB sequentially from NVMe SSD        | 208 μs | ~4.8GB/s DC P3608 NVMe SSD                    |
| Write 4KB randomly to SATA SSD             | 500 μs | DC S3510 SATA SSD (QOS 99.9%)                   |
| Read 4KB randomly from SATA SSD            | 500 μs | DC S3510 SATA SSD (QOS 99.9%)                   |
| Round trip within same datacenter          | 500 μs | One-way ping is ~250μs                          |
| Read 1MB sequentially from SATA SSD        |   2 ms | ~550MB/s DC S3510 SATA SSD                    |
| Read 1MB sequentially from disk            |   5 ms | ~200MB/s server HDD                           |
| Random Disk Access (seek+rotation)         |  10 ms |                                                 |
| Send packet CA->Netherlands->CA            | 150 ms |                                                 |

:NVIDIA Tesla GPU的延迟.

| Action | Time | Notes |
| :------------------------------ | -----: | :---------------------------------------- |
| GPU Shared Memory access        |  30 ns | 30~90 cycles (bank conflicts add latency) |
| GPU Global Memory access        | 200 ns | 200~800 cycles                            |
| Launch CUDA kernel on GPU       |  10 μs | Host CPU instructs GPU to start kernel    |
| Transfer 1MB to/from NVLink GPU |  30 μs | ~33GB/s on NVIDIA 40GB NVLink           |
| Transfer 1MB to/from PCI-E GPU  |  80 μs | ~12GB/s on PCI-Express x16 link         |

### 小结

* 设备有运行开销。因此，数据传输要争取量大次少而不是量少次多。这适用于RAM、固态驱动器、网络和GPU。
* 矢量化是性能的关键。确保充分了解加速器的特定功能。例如，一些Intel Xeon CPU特别适用于INT8操作，NVIDIA Volta GPU擅长FP16矩阵操作，NVIDIA Turing擅长FP16、INT8和INT4操作。
* 在训练过程中数据类型过小导致的数值溢出可能是个问题（在推断过程中则影响不大）。
* 数据混叠现象会导致严重的性能退化。$64$位CPU应该按照$64$位边界进行内存对齐。在GPU上建议保持卷积大小对齐，例如：与张量核对齐。
* 将算法与硬件相匹配（例如，内存占用和带宽）。将命中参数装入缓存后，可以实现很大数量级的加速比。
* 在验证实验结果之前，建议先在纸上勾勒出新算法的性能。关注的原因是数量级及以上的差异。
* 使用调试器跟踪调试寻找性能的瓶颈。
* 训练硬件和推断硬件在性能和价格方面有不同的优点。

### 练习

1. 编写C语言来测试访问对齐的内存和未对齐的内存之间的速度是否有任何差异。（提示：小心缓存影响。）
1. 测试按顺序访问或按给定步幅访问内存时的速度差异。
1. 如何测量CPU上的缓存大小？
1. 如何在多个内存通道中分配数据以获得最大带宽？如果有许多小的线程，会怎么布置？
1. 一个企业级硬盘正在以10000转/分的速度旋转。在最坏的情况下，硬盘读取数据所需的最短时间是多少（假设磁头几乎是瞬间移动的）？为什么2.5英寸硬盘在商用服务器上越来越流行（相对于3.5英寸硬盘和5.25英寸硬盘）？
1. 假设HDD制造商将存储密度从每平方英寸1 Tbit增加到每平方英寸5 Tbit。在一个2.5英寸的硬盘上，多少信息能够存储一个环中？内轨和外轨有区别吗？
1. 从$8$位数据类型到$16$位数据类型，硅片的数量大约增加了四倍，为什么？为什么NVIDIA会在其图灵GPU中添加INT4运算？
1. 在内存中向前读比向后读快多少？该数字在不同的计算机和CPU供应商之间是否有所不同？为什么？编写C代码进行实验。
1. 磁盘的缓存大小能否测量？典型的硬盘是多少？固态驱动器需要缓存吗？
1. 测量通过以太网发送消息时的数据包开销。查找UDP和TCP/IP连接之间的差异。
1. 直接内存访问允许CPU以外的设备直接向内存写入（和读取）。为什么要这样？
1. 看看Turing T4GPU的性能数字。为什么从FP16到INT8和INT4的性能只翻倍？
1. 一个网络包从旧金山到阿姆斯特丹的往返旅行需要多长时间？提示：可以假设距离为10000公里。

[Discussions](https://discuss.d2l.ai/t/5717)

<!-- course-full-migration:d2l:selecting-servers-gpus -->
## 选择服务器和GPU

深度学习训练通常需要大量的计算。目前，GPU是深度学习最具成本效益的硬件加速器。与CPU相比，GPU更便宜，性能更高，通常超过一个数量级。此外，一台服务器可以支持多个GPU，高端服务器最多支持8个GPU。更典型的数字是工程工作站最多4个GPU，这是因为热量、冷却和电源需求会迅速增加，超出办公楼所能支持的范围。对于更大的部署，云计算（例如亚马逊的[P3](https://aws.amazon.com/ec2/instance-types/p3/)和[G4](https://aws.amazon.com/blogs/aws/in-the-works-ec2-instances-g4-with-nvidia-t4-gpus/)实例）是一个更实用的解决方案。

### 选择服务器

通常不需要购买具有多个线程的高端CPU，因为大部分计算都发生在GPU上。这就是说，由于Python中的全局解释器锁（GIL），CPU的单线程性能在有4-8个GPU的情况下可能很重要。所有的条件都是一样的，这意味着核数较少但时钟频率较高的CPU可能是更经济的选择。例如，当在6核4GHz和8核3.5GHz CPU之间进行选择时，前者更可取，即使其聚合速度较低。一个重要的考虑因素是，GPU使用大量的电能，从而释放大量的热量。这需要非常好的冷却和足够大的机箱来容纳GPU。如有可能，请遵循以下指南：

1. **电源**。GPU使用大量的电源。每个设备预计高达350W（检查显卡的*峰值需求*而不是一般需求，因为高效代码可能会消耗大量能源）。如果电源不能满足需求，系统会变得不稳定。
1. **机箱尺寸**。GPU很大，辅助电源连接器通常需要额外的空间。此外，大型机箱更容易冷却。
1. **GPU散热**。如果有大量的GPU，可能需要投资水冷。此外，即使风扇较少，也应以“公版设计”为目标，因为它们足够薄，可以在设备之间进气。当使用多风扇GPU，安装多个GPU时，它可能太厚而无法获得足够的空气。
1. **PCIe插槽**。在GPU之间来回移动数据（以及在GPU之间交换数据）需要大量带宽。建议使用16通道的PCIe 3.0插槽。当安装了多个GPU时，请务必仔细阅读主板说明，以确保在同时使用多个GPU时16$\times$带宽仍然可用，并且使用的是PCIe3.0，而不是用于附加插槽的PCIe2.0。在安装多个GPU的情况下，一些主板的带宽降级到8$\times$甚至4$\times$。这部分是由于CPU提供的PCIe通道数量限制。

简而言之，以下是构建深度学习服务器的一些建议。

* **初学者**。购买低功耗的低端GPU（适合深度学习的廉价游戏GPU，功耗150-200W）。如果幸运的话，大家现在常用的计算机将支持它。
* **1个GPU**。一个4核的低端CPU就足够了，大多数主板也足够了。以至少32 GB的DRAM为目标，投资SSD进行本地数据访问。600W的电源应足够。买一个有很多风扇的GPU。
* **2个GPU**。一个4-6核的低端CPU就足够了。可以考虑64 GB的DRAM并投资于SSD。两个高端GPU将需要1000瓦的功率。对于主板，请确保它们具有*两个*PCIe 3.0 x16插槽。如果可以，请使用PCIe 3.0 x16插槽之间有两个可用空间（60毫米间距）的主板，以提供额外的空气。在这种情况下，购买两个具有大量风扇的GPU。
* **4个GPU**。确保购买的CPU具有相对较快的单线程速度（即较高的时钟频率）。可能需要具有更多PCIe通道的CPU，例如AMD Threadripper。可能需要相对昂贵的主板才能获得4个PCIe 3.0 x16插槽，因为它们可能需要一个PLX来多路复用PCIe通道。购买带有公版设计的GPU，这些GPU很窄，并且让空气进入GPU之间。需要一个1600-2000W的电源，而办公室的插座可能不支持。此服务器可能在运行时*声音很大，很热*。不想把它放在桌子下面。建议使用128 GB的DRAM。获取一个用于本地存储的SSD（1-2 TB NVMe）和RAID配置的硬盘来存储数据。
* **8 GPU**。需要购买带有多个冗余电源的专用多GPU服务器机箱（例如，每个电源为1600W时为2+1）。这将需要双插槽服务器CPU、256 GB ECC DRAM、快速网卡（建议使用10 GBE），并且需要检查服务器是否支持GPU的*物理外形*。用户GPU和服务器GPU之间的气流和布线位置存在显著差异（例如RTX 2080和Tesla V100）。这意味着可能无法在服务器中安装消费级GPU，因为电源线间隙不足或缺少合适的接线（本书一位合著者痛苦地发现了这一点）。

### 选择GPU

目前，AMD和NVIDIA是专用GPU的两大主要制造商。NVIDIA是第一个进入深度学习领域的公司，通过CUDA为深度学习框架提供更好的支持。因此，大多数买家选择NVIDIA GPU。

NVIDIA提供两种类型的GPU，针对个人用户（例如，通过GTX和RTX系列）和企业用户（通过其Tesla系列）。这两种类型的GPU提供了相当的计算能力。但是，企业用户GPU通常使用强制（被动）冷却、更多内存和ECC（纠错）内存。这些GPU更适用于数据中心，通常成本是消费者GPU的十倍。

如果是一个拥有100个服务器的大公司，则应该考虑英伟达Tesla系列，或者在云中使用GPU服务器。对于实验室或10+服务器的中小型公司，英伟达RTX系列可能是最具成本效益的，可以购买超微或华硕机箱的预配置服务器，这些服务器可以有效地容纳4-8个GPU。

GPU供应商通常每一到两年发布一代，例如2017年发布的GTX 1000（Pascal）系列和2019年发布的RTX 2000（Turing）系列。每个系列都提供几种不同的型号，提供不同的性能级别。GPU性能主要是以下三个参数的组合：

1. **计算能力**。通常大家会追求32位浮点计算能力。16位浮点训练（FP16）也进入主流。如果只对预测感兴趣，还可以使用8位整数。最新一代图灵GPU提供4-bit加速。不幸的是，目前训练低精度网络的算法还没有普及；
1. **内存大小**。随着模型变大或训练期间使用的批量变大，将需要更多的GPU内存。检查HBM2（高带宽内存）与GDDR6（图形DDR）内存。HBM2速度更快，但成本更高；
1. **内存带宽**。当有足够的内存带宽时，才能最大限度地利用计算能力。如果使用GDDR6，请追求宽内存总线。

对于大多数用户，只需看看计算能力就足够了。请注意，许多GPU提供不同类型的加速。例如，NVIDIA的Tensor Cores将操作符子集的速度提高了5$\times$。确保所使用的库支持这一点。GPU内存应不小于4GB（8GB更好）。尽量避免将GPU也用于显示GUI（改用内置显卡）。如果无法避免，请添加额外的2GB RAM以确保安全。

下图比较了各种GTX 900、GTX 1000和RTX 2000系列的（GFlops）和价格（Price）。价格是维基百科上的建议价格。

![浮点计算能力和价格比较](/img/d2l/flopsvsprice.svg)

由上图，可以看出很多事情：

1. 在每个系列中，价格和性能大致成比例。Titan因拥有大GPU内存而有相当的溢价。然而，通过比较980 Ti和1080 Ti可以看出，较新型号具有更好的成本效益。RTX 2000系列的价格似乎没有多大提高。然而，它们提供了更优秀的低精度性能（FP16、INT8和INT4）；
2. GTX 1000系列的性价比大约是900系列的两倍；
3. 对于RTX 2000系列，浮点计算能力是价格的“仿射”函数。

![浮点计算能力和能耗](/img/d2l/wattvsprice.svg)

下图显示了能耗与计算量基本成线性关系。其次，后一代更有效率。这似乎与对应于RTX 2000系列的图表相矛盾。然而，这是TensorCore不成比例的大能耗的结果。

### 小结

* 在构建服务器时，请注意电源、PCIe总线通道、CPU单线程速度和散热。
* 如果可能，应该购买最新一代的GPU。
* 使用云进行大型部署。
* 高密度服务器可能不与所有GPU兼容。在购买之前，请检查一下机械和散热规格。
* 为提高效率，请使用FP16或更低的精度。

<!-- course-full-migration:autodrive:CUDA与TensorRT部署实战课程-62cecbee -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230715-CUDA与TensorRT部署实战课程 · 第一章 并行处理、GPU体系架构与课程简介

CHAPTER 0
课程介绍
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

自动驾驶之心
全栈知识矩阵
公众号
干货每日放送
B站
不定期直播
+
最新视频
知识星球
海量
图文教程和
P
aper
分享
视频号
技术视频一站式分享

个人简介
韩君
- 2022年在早稻田大学取得Ph.D.
- Program logic and mathematical verification
- Computer architecture and memory optimization
- Program parallelization, automatic parallelizing compiler
- High performance computing
- 2022~ now
- 在日本某自动驾驶头部企业从事深度学习研发
- Multitask training (2D/3D detection, depth, flow, tracking... )
- Deep learning model optimization and deployment
- Active learning, Pseudo labeling
- Apollo, Autoware
- 早稻田大学研究员,讲师
- Transformer accelerator的研发

课程框架
Chapter 1: 并行处理与GPU体系架构
• 1.1 并行处理简介
• 串行处理与并行处理的区别
• 并行处理的概念
• 常见的并行处理
• 1.2 GPU并行处理
• GPU与CPU并行处理的一同
• CPU的优化方式
• GPU的特点
• 1.3 环境搭建
• CUDA, cuDNN, TensorRT的版本选择
• 通过docker与Dockerfile进行环境搭建
• vscode与neovim编辑器的环境搭建

课程框架
Chapter 2: CUDA编程入门
• 2.1 CUDA中的线程与线程束
• 执行第一个CUDA程序
• 理解CUDA中的Grid和Block的概念
• 理解.cu和.cpp的相互引用以及如何构建Makefile
• 2.2 使用CUDA进行矩阵乘法的加速
• GPU对矩阵乘法的加速
• 使用Error handler进行快速的错误排查
• 获取GPU硬件信息

课程框架
Chapter 2: CUDA编程入门
• 2.3 共享内存以及Bank Conflict
• 学习如何使用共享内存
• 理解何时发生bank conflict以及其缓解策略
• 2.4 双线性插值的计算
• 双线性插值的算法介绍
• 如何使用CUDA进行加速以及
• 其他加速技巧
• 2.5 Stream与Event
• CUDA编程中多流的概念
• 使用Event的一些方式

课程框架
Chapter 3: TensorRT基础入门
• 3.1 TensorRT简介
• TensorRT的工作流、优化极限介绍
• 其他DNN优化编译器介绍
• 3.2 TensorRT应用场景
• TensorRT优化的意义
• TensorRT的部署常用方法
• 3.3 TensorRT内部的优化模块
• Layer fusion, Kernel autotuning, quantization介绍
• 3.4 分析如何生成TensorRT推理引擎
• trtexec介绍
• PyTorch -> ONNX -> TRT的模型转换
• 使用nsys以及trtexec的日志学习TensorRT的优化

课程框架
Chapter 4: TensorRT模型部署优化
• 4.1 模型部署的基础知识
• FLOPS与TOPS与FLOPs
• Roofline model与计算密度
• FP32/FP16/FP8/INT8/INT4的介绍
• 4.2 模型部署的几大误区
• FLOPS并不能衡量模型性能
• 不能完全依靠TensorRT
• CUDA Core与Tensor Core的区别
• 1x1 conv和 depthwise conv的部署缺点
• concat和shortcut对memory的不友好

课程框架
Chapter 4: TensorRT模型部署优化
• 4.3 模型部署优化 – 量化
• 量化的基本概念以及优缺点
• 学习PTQ和QAT的区别
• 分析QDQ节点在TensorRT中的优化
• 学习Per-channel和Per-tensor量化
• 学习常见的量化技巧
• 浅谈TensorRT以外的量化方式
• 4.4 模型部署优化 – 剪枝
• 学习模型剪枝的基本概念
• 学习Channel pruning与Filter pruning
• 学习常见的剪枝技巧
• 分析剪枝过程所产生的额外的overhead,以及什么情况适用剪枝

课程框架
Chapter 5: 实战: TensorRT API的基本使用
• 5.1 使用TensorRT API生成推理引擎
• 学习TensorRT sample里的MNIST的推理过程
• 加载ONNX模型并比较PyTorch的结果
• 打印TRT优化后的网络结构与精度
• 以resnet/vgg为例,分析QAT/PTQ的TRT底层优化
• 使用nsight进行模型的详细性能分析
• 学习使用polygraphy分析模型
• 5.2 使用TensorRT对模型进行优化
• 分析不同量化策略的影响
• 查看nsight中kernel函数的技巧
• 构建self-attention模块并使用TRT加速
• 手动实现一个高效的softmax插件的几种方案

课程框架
Chapter 6: 实战: 部署分类器(CNN与Transformer的比较)
• 6.1 经典分类器的部署以及优化
• CNN (ResNet, VGG, EfficientNet, EfficientNetV2, ConvNeXt)
• Transformer (ViT, DeepViT, Swin Transformer, )
• CNN + Transformer (CvT, PiT, MobileViT, Cross-ViT)
• 6.2 模型瓶颈分析
• 分析影响计算密度的因素
• 分析感受野和kernel size的关系
• 深入理解attention并优化
• 6.3 Transformer部署优化
• Overlapping patch embedding
• layerNorm -> BatchNorm
• Faster QKV generation
• Optimzied Softmax

课程框架
Chapter 7: 实战: 部署YOLOv8
• 7.1 YOLOv8的ONNX模型分析
• YOLOv8的模型结构以及ONNX分析,导出方式
• 7.2 YOLOv8的部署-检测
• 创建builder并序列化引擎
• 实现目标检测与分割的基本infer
• 7.3 前处理/后处理优化
• Crop & Resize优化 (CUDA加速)
• Sigmoid优化 (CPU转GPU)
• NMS计算加速 (CUDA加速)
• 使用Halide实现自动并行优化
• 前后处理部分转到DNN优化
• 使用Look up table进行优化

课程框架
Chapter 7: 实战: 部署YOLOv8
• 7.4 YOLOv8的量化
• PTQ量化与calibration
• QAT量化分析
• 7.5 浅谈multi-task模型的异步执行优化
• 分析Multi-task的部署
• 分析如何高效的实现multi-task模型的多线程部署

课程框架
Chapter 8: 实战: 部署BEVFusion模型
• 8.4 分析BEVFusion模型架构
• BEVFusion简介
• 分析Camera backbone与融合部分
• 学习针对LiDAR点云的3D Sparse Convolution Network的加速
• 融合部分Camera + LiDAR的DNN
• 分析BEVFusion的head部分
• 8.4 NVIDIA-AI-IOT的CUDA-BEVFusion的代码分析
• 环境搭建与部署测试
• 代码流程的注释介绍
• 学习RAII接口与模块化的封装技巧
• 学习模型各个模块的拼接方式
• 学习前/后处理的优化方式
• 分析目前在INT8下的bottleneck

课程框架
Chapter 8~: (计划中...)
• ch.9   开源项目学习之 - tensorRT_Pro
• ch.10 开源项目学习之 - tensorrtx
• ch.11 开源项目学习之 – lightNet-TRT
• ch.12 详解TensorRT plugin
• ch.13 针对Point cloud的CUDA加速
• ch.14 TVM介绍
• ch.15 Edge device: Jetson Orin上部署以及高效使用DLA

Thank you !!

CHAPTER1
并行处理与GPU体系架构
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

主要内容
1 并行处理简介
2 GPU并行处理
3 CUDA, CUDNN, TENSOR, NEOVIM环境搭建

并行处理简介01
Goal: 理解并行处理的基本概念,理解SIMD, 以及编程中常见的并行处理方式

串行处理与并行处理的区别
Sequential processing(串行)
- 指令/代码块依次执行
- 前一条指令执行结束以后才能执行下一条语句
- 一般来说,当程序有数据依赖or分支等这些情况下需要串行
data dependency
(BB2中的a依赖BB1中的a)
branch
(COND3执行完了以后才能知
道是执行BB4还是BB5)
(扩展)data dependency的种类
- Flow dependency
- Anti dependency
- Output dependency
- Control dependency

串行处理与并行处理的区别
Sequential processing(串行)
- 使用场景:
- 复杂的逻辑计算(比如:操作系统)
Statement 1 Statement 2 Statement 3 Statement 4
太慢了!
Statement i
赋值语句 (a = b)
条件语句 (if – then – else)
循环语句 (for, while)
I/O (print)
...
Statement 5
statement 2 依赖 statement 1
statement 5 依赖 statement 4
statement 3 是一个 循环,跟所有的statement没有任何关系
有四个core可以使用
时钟周期
- statement 1, statement 2: 5 cycles
- statement 4, statement 5: 8 cycles
- statement 3: 20 cycles
46 cycles

串行处理与并行处理的区别 • statement 2 依赖 statement 1 • statement 5 依赖 statement 4
• statement 3 是一个 循环,跟所有的statement没有任何关系
• 有四个core可以使用
Statement 1 Statement 2 Statement 3 Statement 4 Statement 5
Statement 1 Statement 2
Statement 4 Statement 5
Statement 3
46 cycles
20 cycles

串行处理与并行处理的区别 • statement 2 依赖 statement 1
• statement 5 依赖 statement 4
• statement 3 是一个 循环,跟所有的statement没有任何关系
• 有四个core可以使用
• statement3的循环可以分割成多个子代码执行(每个子代码快 5cycles)
Statement 1 Statement 2
Statement 4 Statement 5
Statement 3
20 cycles
Statement 1 Statement 2
Statement 4 Statement 5
16 cycles
Statement
3-1
Statement
3-2
Statement
3-3
Statement
3-4

串行处理与并行处理的区别 • statement 2 依赖 statement 1
• statement 5 依赖 statement 4
• statement 3 是一个 循环,跟所有的statement没有任何关系
• 有四个core可以使用
• statement 3 的循环可以分割成多个子代码执行(每个子代码快 5cycles)
• statement 5 可以在 statement 4 彻底执行结束前就知道所依赖的结果了
Statement 1 Statement 2
Statement 4 Statement 5
16 cycles
Statement
3-1
Statement
3-2
Statement
3-3
Statement
3-4
Statement 1 Statement 2
Statement 4
Statement 5
14 cycles
( 8 + 8 - 2)
Statement
3-1
Statement
3-2
Statement
3-3
Statement
3-4

串行处理与并行处理的区别
• 回顾一下,我们在这里都做了哪些事情
• 把没有数据依赖的代码分配到各个core各自执行 (schedule, 调度)
• 把一个大的loop循环给分割成多个小代码,分配到各个core执行(loop
optimization)
• 在一个指令彻底执行完以前,如果已经得到了想要得到的数据,可以提前执行下
一个指令(pipeling, 流水线)
• 我们管这一系列的行为,称作parallelization (并行化)。我们得到的可以充分利用多
核多线程的程序叫做parallelized program(并行程序)

并行执行
Parallel processing(并行)
- 指令/代码块同时执行
- 充分利用multi-core(多核)的特性,多个core一起去完成一个或多个任务
- 使用场景:科学计算,图像处理,深度学习等等
Multi-core processor[1]
[1]Multicore Processing

并行执行
Parallel processing(并行)
- Loop parallelization
- 大部分消耗时间长的程序中,要不然就是在I/O上的内存读写消耗时间上长,要不然
就是在loop上。针对loop的并行优化是很重要的一个优化策略
- 在图像处理/深度学习中很多地方都是用到了循环
- 比如说:pre/post process (前处理后处理)
- resize, crop, blur, bgr2rgb, rgb2gray, dbscan, findCounters
- 在比如说:DNN中的卷积(convolution layer)以及全连接层(Fully connected
layer)

并行执行
Parallel processing(并行)
- Loop parallelization
Reordering(*)Default ordering(*) Vectorization Tiling
Tiling in parallel
(*)请注意,不同编程语言的默认的ordering是不同的。这里举几个例子:
• row major: C/C++/Objective-C, Pascal, C#
• column major: Fortran, OpenGL, MATLAB, R, Julia 所以不同语言的reordering效果会不同。这里建议大家测试一下

并行执行
[1]Bilinear interpolation
[2]A guide to convolution arithmetic for deep learning
[3]Fully Connected Layer vs. Convolutional Layer: Explained
Bilinear interpolation[1]
(双线性插值)
Convolution layer[2]
(卷积层)
Fully connected layer[3]
(全连接层)
Parallel processing(并行)
- Image processing and DNN

容易混淆的几个概念
- “并行”与“并发”的区别
- 并行(parallel)
- 物理意义上同时执行
- 并发(concurrent)
- 逻辑意义上同时执行
concurrency (并发)
Parallel (并行)

容易混淆的几个概念
- “进程”与“线程”的关系
- 线程是进程的子集。一个进程可以有多个线程
- “多核”与“加速比”的关系
- 双核的加速不一定就是两倍
- 8核的加速比有时会差于4核

常见的并行处理
• 自古以来的非常非常热门的课题
• 编译器自动化并行优化
• GCC, LLVM, TVM, ...
• 针对For循环的并行优化
• tile, fuse, split, vectorization, ...
• 计算图优化
• CFG, HTG, MTG, ...
• 数据流
• Dataflow compiler
• Dataflow architecture
• Polyhedral
• Polyhedral compiler
• HPC
• High performance computing
• ...

常见的并行处理
• SIMD
• Single Instruction Multiple Data
A1
A2
A3
A4
B1
B2
B3
B4
C1
C2
C3
C4
x
x
x
x
=
=
=
=
取指,读取数据,计算,写回数据
取指,读取数据,计算,写回数据
取指,读取数据,计算,写回数据
取指,读取数据,计算,写回数据
(同样的操作要做四次,是不是很麻烦?)

常见的并行处理
• SIMD
• Single Instruction Multiple Data
A1
A2
A3
A4
B1
B2
B3
B4
C1
C2
C3
C4
x
x
x
x
=
=
=
=
A1
A2
A3
A4
B1
B2
B3
B4
C1
C2
C3
C4
x
x
x
x
=
=
=
=
取指,读取数据,计算,写回数据
(一次就okay了!)
Scalar Operation SIMD Operation

常见的并行处理
[1]Bilinear interpolation
[2]A guide to convolution arithmetic for deep learning
[3]Fully Connected Layer vs. Convolutional Layer: Explained
Bilinear interpolation[1]
(双线性插值)
Convolution layer[2]
(卷积层)
Fully connected layer[3]
(全连接层)
Parallel processing(并行)
- Image processing and DNN

常见的并行处理
在cuda编程与TensorRT中,以及NVIDIA中的tensor core的设计理念中都存在着SIMD(*)
(*)准确来说,CUDA编程中是使用的是SIMT(Single Instruction Multiple Thread),跟SIMD很相像,是SIMD的高级版。这个会在之后详
细讲

常见的并行处理
其他比较常见的并行处理方式(这里以在模型部署中比较常见的方法为举例)
CPU上的并行处理
• OpenMP
• pthread
• MPI
• Halide
(应用场景:图像预处理/后处理,Multi-task模型)
GPU上的并行处理
• CUDA programming
(应用场景:DNN优化)
Heterogeneous Multicore Processor (异构架构)[1]
[1]Multicore Processing

GPU并行处理02
Goal: 理解CPU和GPU并行处理上的不同,以及影响并行处理的基本因素

这个小节会涉及到的关键字
lantency:
• 完成一个指令所需要的时间
memory latency:
• CPU/GPU从memory获取数据所需要的等待时间
• CPU并行处理的优化的主要方向
throughput(吞吐量):
• 单位时间内可以执行的指令数
• GPU并行处理的优化的主要方向
Multi-threading:
• 多线程处理

CPU与GPU在并行处理的优化方向
CPU:
• 目标在于减少memory latency
GPU:
• 目标在于提高throughput

CPU与GPU在并行处理的优化方向
memory latency是什么?
读取数据 读取数据 读取数据计算 计算
读取数据 读取数据计算
cache hit
cache miss
计算
计算
memory access

CPU与GPU在并行处理的优化方向
[1]About memory hierarchy
[1]
越往下走,
memory越远离处理器
memory空间越大,
访问memory的速度越慢,
memory价格越便宜
越往上走,
memory越靠近处理器
memory空间越小,
访问memory的速度越快,
memory价格越贵

CPU与GPU在并行处理的优化方向
memory latency是什么?
读取数据 读取数据 读取数据计算 计算
读取数据 读取数据计算
cache hit
cache miss
计算
计算
如果数据不在cache里,那么就需要往下级
memory中寻找数据,然而访问下级memory是很
耗时的
memory access
这个时候,CPU core由于没有数据,所以
在等待数据的到来。这个状态叫做stall

CPU与GPU在并行处理的优化方向
"Locality is efficiency, Efficiency is power, Power is performance, Performance is King", Bill Dally
[1]Latency number every programmer should know
L1 cache: 0.5 ns
L2 cache: 7 ns
Main memory: 100 ns
不同memory在latency上的比较[1]

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Pipeline
• cache hierarchy
• Pre-fetch
• Branch-prediction
• Multi-threading

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Pipeline (流水线执行)
• 提高throughput的一种优化
IF ID OF EX WB
• IF: Instruction fetch
• 把指令从memory中取出来
• ID: Instruction decode
• 把取出来的指令给解码成机器可以识别的信号
• OF: Operand fetch
• 把数据从memory中取出来放到register中
• EX: Execution
• 使用ALU(负责运算的unit)来进行计算
• WB: write back
• 把计算完的结果写回register
CPU instruction pipeline(CPU流水线执行)

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Pipeline (流水线执行)
• 提高throughput的一种优化
IF ID OF EX WB
CPU instruction pipeline(CPU流水线执行)
IF ID OF EX WB
指令1 指令2

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Pipeline (流水线执行)
• 提高throughput的一种优化
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
CPU instruction pipeline(CPU流水线执行)
指令1
指令2
指令3
指令4

CPU与GPU在并行处理的优化方向
[1]Lab4: Caching
[2]Memory part 2: CPU caches
CPU是如何进行优化的?
• cache hierarchy (多级缓存)
• 减少memory latency的一种优化
[2]without cache hierarchy
[2]with cache hierarchy
(扩展)
• L1: 逻辑核独占
• L2: 物理核独占
• L3: 所有物理核共享
[2]Cache hierarchy

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Pre-fetch
• 减少memory latency的一种优化
读取数据A 读取数据B计算A 计算B
without pre-fetch
读取数据A
读取数据B
计算A 计算B
with pre-fetch
如果预先知道计算A结束后就执行计算B的
话,可以预先(pre)把计算B所需要的指令和
数据取出来(fetch),放入到cache中
(hiding memory latency)
Q:当程序中出现
branch的话,如
何进行pre-fetch?

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Branch-prediction(分支预测)
• 简单来说,就是根据以往的branch得走向,去预测下一次branch的走向
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
CPU instruction pipeline(CPU流水线执行)
指令1
指令2
指令3
指令4
IF IF IF
IF IF IF
IF IF IF

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Branch-prediction(分支预测)
• 简单来说,就是根据以往的branch得走向,去预测(*)下一次branch的走向
CPU instruction pipeline(CPU流水线执行)
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
IF ID OF EX WB
指令1
指令2
指令3
指令4
因为以往一直都是true,所以预测下一次
循环也是true,那么先把数据取出来进行
pipeline。如果预测失败,rollback回去就
好了
(*)CPU硬件上有专门负责分
支预测的Unit

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Multi-threading
• 充分利用计算资源的一种技术
• 让因为数据依赖或者cache miss而stall的core去做一些其他的事情
• 提高throughput的一种技术
IF ID OF EX WB
IF ID OF EX WB
指令1
指令2
IF ID OF EX WB
IF ID OF EX WB
指令1
指令2OF OF
指令1与指令2没有data dependency
指令1与指令2有data dependency

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• Multi-threading
• 充分利用计算资源的一种技术
• 让因为数据依赖或者cache miss而stall的core去做一些其他的事情
• 提高throughput的一种技术
IF ID OF EX WB
IF ID OF EX WB
指令1
指令2
指令1与指令2有data dependency
(由于存在stall,所以可以让它去做一些其他的指令)
IF ID OF EX WB 指令3
IF ID OF EX WB 指令4

CPU与GPU在并行处理的优化方向
CPU是如何进行优化的?
• 减少memory latency
• cache hierarchy
• pre-fetch
• branch prediction
• 提高throuphput
• pipeline
• multi-threading
But...
由于CPU处理的大多数都是一些复杂逻辑的计算,有大量的分支以及难以预测的分支方向,所以增加core的数
量,增加线程数而带来的throughput的收益往往并不是那么高
So ...
去掉复杂的逻辑计算,去掉分支,把大量的简单运算放在一起的话,是不是就可以最大化的提高throughput呢?
答案是yes,这个就是GPU所做的事情。

CPU与GPU在并行处理的优化方向
GPU的特点
• multi-threading技术
• 大量的core,可以支持大量的线程
• CPU并行处理的threads数量规模:数十个
• GPU并行处理的threads数量规模:数千个
• 每一个core负责的运算逻辑十分simple
• CUDA core:
• D = A * B + C
• Tensor core:
• 4x4x4的matrix calculation
• D = A * B + C
[1]Understanding GPU Architecture: GPU Characteristics
[2]NVIDIA CUDA Cores Explained: How are they different?
[3]Programming Tensor Cores in CUDA 9
CPU体系架构与GPU体系架构的不同[1]
CUDA core[2]
Tensor core[3]

CPU与GPU在并行处理的优化方向
GPU的特点
• SIMT
• 类似于SIMD的一种概念
• 将一条指令分给大量的thread去执行
• thread间的调度是由warp来负责管理
• GPU体系架构中有一个warp schedular(*),专门负责管理线程调度的
SISD
(Single Instruction Single Data)
SIMD
(Single Instruction Multiple Data)
SIMT
(Single Instruction Multiple Thread)
warp (32 threads)
(*)Warp schedular是GPU体系
架构中特有的概念,CPU中
没有这个

CPU与GPU在并行处理的优化方向
GPU的特点
• 由于throughput非常的高,所以相比与CPU,cache miss所产生的latency对性能的影响比较小
• GPU主要负责的任务是大规模计算(图像处理、深度学习等等),所以一旦fetch好了数据以后,就会一直连续
处理,并且很少cache miss
Convolution layer[1]
[1]A guide to convolution arithmetic for deep learning

Summary
CPU与GPU的分工不同
• CPU:
• 适合复杂逻辑的运算
• 优化方向在于减少memory latency
• 相关的技术有,cache hierarchy, pre-fetch, branch-prediction, multi-threading
• 不同于GPU,CPU硬件上有复杂的分支预测器去实现branch-prediction
• 由于CPU经常处理复杂的逻辑,过大的增大core的数量并不能很好的提高throughput
• GPU:
• 适合简单单一的大规模运算。比如说科学计算,图像处理,深度学习等等
• 优化方向在于提高throughput
• 相关的技术有,multi-threading,warp schedular
• 不同于CPU,GPU硬件上有复杂的warp schedular去实现多线程的multi-threading
• 由于GPU经常处理大规模运算,所以在throughput很高的情况下,GPU内部的memory latency上带来的性
能损失不是那么明显
• 然而CPU和GPU间通信时所产生的memory latency需要重视

环境搭建03
Goal: 理解CUDA, cuDNN, TensorRT的版本选择, 以及如何使用docker

本课程的环境配置
windows用户
(推荐使用windows
terminal + wsl2)
mac用户
(推荐使用iterm2)
编辑器推荐vscode或
者neovim
server推荐使用
ubuntu22.04 + docker

host端环境配置
mac用户
(推荐使用iterm2)
安装iTerm2
安装Nerd Font

server端环境配置(without docker)
server推荐使用ubuntu22.04
整体的流程(TensorRT, CUDA, cuDNN篇)
1. 配置openssh-server
2. 检查是否有GPU
3. 查看linux系统的版本
4. 根据需求寻找TensorRT版本
5. 从TensorRT官方的release note寻找对应的CUDA和cuDNN版本
6. 安装CUDA (注意,这里建议从官方提供的脚本安装,不要apt-get)
7. 安装cuDNN (看官方的文档)
8. 配置TensorRT的路径
9. 参考opencv官方文档安装opencv4.5.2
10. 安装其他便于开发的软件包 (P.8)

server端环境配置(with docker)
整体的流程(dockerfile篇)
1. 根据官方文档安装NVIDIA Container toolkit
2. 启动一个container查看nvidia-smi的运行状况
3. 从NVIDIA NGC中的官方release note寻找对应版本
4. 根据需求自行创建dockerfile
1. 配置opencv (P.6)
2. 配置openssh-server (P.6)
3. 创建用户组
4. 配置工作目录
5. 安装其他便于开发的软件包 (P.8)

server端环境配置(with/without docker, optional)
整体的流程(提高开发效率篇)
1. 安装fish shell
2. 安装fisher进行fish包的管理
3. 使用z进行目录的高速跳转
4. 安装exa
5. 使用peco快速寻找history以及git版本
6. ssh远程linux是转发X11使用GUI
7. 安装图片浏览器从终端打开图片
8. 安装tmux进行多window多session的管理
9. miniconda的安装进行python环境的隔离
10. 安装netron进行DNN网络架构图的分析

编辑器环境配置(windows/mac/linux host端)
整体的流程(VS Code编辑器篇)
1. 创建compile_commands.json
2. 安装必要的插件
3. 设置c_cpp_properties.json
4. 设置tasks.json
5. 设置launch.json
6. 设置setting.json

编辑器环境配置(linux server端)
整体的流程(neovim编辑器篇, optional)
1. neovim的安装
2. lunarvim编辑器的安装
3. 使用lsp signature进行neovim补全信息的提示
4. 设置lsp server进行编程语言的自动补全
5. 安装trouble.nvim进行代码的diagnostics
6. 安装markdown preview进行远程实时编辑markdown
7. 开启端口允许远程访问markdown preview
8. 通过DAP在neovim中进行C/C++/Python的Debug
9. 扩展neovim的DAP进行GUI上的Debug操作
10. 可以参考的C/C++的DAP环境配置
11. 设置lsp diagnostics的error/warning信息的提示方式
12. 对python lsp server进行python错误显示的级别设定
13. 设置.clangd进行C/C++, CUDA代码实现/声明/使用跳转

<!-- course-full-migration:autodrive:CUDA与TensorRT部署实战课程-fc328f15 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230715-CUDA与TensorRT部署实战课程 · 第二章 CUDA编程入门

CHAPTER2
CUDA编程入门
主  讲:韩君
单 位:早稻田大学
公众号:自动驾驶之心

主要内容
1 CUDA中的线程与线程束
2
3 共享内存以及BANK CONFLICT
4
使用CUDA进行预处理/后处理5
STREAM和EVENT
使用CUDA进行MATMUL计算

CUDA中的线程与
线程束
01
Goal: 理解在CUDA中一维二维三维的grid, block的写法,以及遍历thread的方法

执行一下我们的第一个CUDA程序
2.1-dim_and_index
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
先不要用make,直接手敲一下nvcc指令。
(nvcc是cuda的编译器,定位和gcc, g++是一样的)
执行结果的一部分
(这个是显示一个核函数的grid和block信息的一个程序)

执行一下我们的第一个CUDA程序
跟以往的c/c++程序中不一样的几个点
- 文件的后缀名是.cu
- <<<>>>的出现
- __global__

执行一下我们的第一个CUDA程序
Makefile
(各种变量的声明,比如说编译器,flags等等)
Makefile
(目标和对应的依赖关系,make all, make update, make show...)
Makefile
(使用nvcc对.cu程序进行编译)

CUDA中的grid和block
[1]Thread and block heuristrics in CUDA programming
CUDA编程中的grid和block的概念[1]
启动一个kernel的时候需要指定grid和block

CUDA中的grid和block
[1]Thread and block heuristrics in CUDA programming
一般来说:
• 一个kernel对应一个grid
• 一个grid可以有多个block,一维~三维
• 一个block可以有多个thread,一维~三维

block和thread的遍历(traverse)
block 0 block 1
thread0 thread1 thread2 thread3 thread0 thread1 thread2 thread3

block和thread的遍历(traverse)
可以按照各个维度进行遍历。(各个维度上的索引)
• blockIdx.z, blockIdx.y, blockIdx.x
• threadIdx.z, threadIdx.y, threadIdx.x

block和thread的遍历(traverse)
可以按照各个维度进行遍历。(一维索引)
• blockIdx.z, blockIdx.y, blockIdx.x
• threadIdx.z, threadIdx.y, threadIdx.x
• gridDim.z, gridDim.y, gridDim.x
• blockDim.z, blockDim.y, blockDim.x
先遍历z方向
(每一个z方向都有blockDim.x * blockDim.y的thread)
先遍历y方向
(每一个y方向都有blockDim.x的thread)
先遍历x方向
(threadIdx就是这个thread在当前block下的索引)
z
x
y

block和thread的遍历(traverse) z
x
y
同样的,我们也可以在grid维度下寻找对
应的thread。可以感觉到,在grid中按照
这样的方式寻找thread的一维地址有点麻
烦

block和thread的遍历(traverse, cord) z
x
y
一般来说推荐这样寻找坐标。使用CUDA
在图像中进行寻找坐标的时候推荐这么使
用

.cu和.cpp相互引用
以及Makefile
01
Goal: 理解.cu和.cpp中相互引用时的注意事项,理解Makefile的写法

执行一下我们的第二个CUDA程序
2.2-cpp_cuda_interactive
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
执行trt-cuda的一部分结果
(这个是显示一个核函数的grid和block信息的一个程序)

执行一下我们的第二个CUDA程序
main.cpp
print_index.cu
(具体的核函数的实现部分)
print_index.cu
(给cpp文件提供了一个接口,用来间接执行cuda核函数)

执行一下我们的第二个CUDA程序
main.cpp print_index.cu
(具体的核函数的实现部分)
我们不能够从main.cpp中直接调用cuda语法<<<>>>,<<<>>>是nvcc(cuda编译器)才可以识别的语法,g++不可以

执行一下我们的第二个CUDA程序
在这个案例中,.cu中提供给.cpp的接口函数定义在了.hpp中,这样可以在make的时候通过头文件找到函数的声明
当然,我们也可以把.hpp中函数的声明直接写在.cpp中,这样可以把这个.hpp删掉,让目录结构更简单一点。有兴趣的同
学可以试一下
print_index.hpp

执行一下我们的第二个CUDA程序
print_index.cu
有心的同学已经注意到,这里有一个cudaDeviceSynchronize()
synchronize的中文是“同步”
这个语句的意思就是host和device的同步。也就是cpu和gpu执行的同步
因为kernel函数的执行默认是异步的。所以需要cudaDeviceSynchroize()来强制性的让kernel函数的结果执行结
束之后host再执行下一步。
CUDA_CHECK是一种CUDA程序的排查错误的手段。error handler
有关错误排查后面仔细会讲。

Makefile添加的部分
Makefile
Makefile
添加了一些对.cpp文件的变量
添加了一些对.cpp文件的编译

初步计算matmul02
Goal: 理解使用cuda进行矩阵乘法的加速方法,tile的用意

执行一下我们的第三个CUDA程序
2.3-matmul-basic
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
make之后执行trt-cuda的一部分结果
(这个是显示对于矩阵乘法的cpu和gpu的运行时间)

执行一下我们的第三个CUDA程序
main.cpp
(创建了一个1024x1024大小的矩阵,初
始化,计算,以及验证)
matmul_gpu_basic.cu
(接口的实现。分配grid, block的大小,分配device上的空间)
matmul_gpu_basic.cu
(核函数的实现)

执行一下我们的第三个CUDA程序
Makefile
(因为文件变多了,我们希望能够在编
译的过程中建立依赖关系,这样当有
文件修改了,make的时候只会重新编
译修改了的文件,参考[1])
新添加的东西
utils.cpp
(矩阵的初始化,比较,打印等等。如果想调试的话可以把
范围改小一点)
[1]https://github.com/shouxieai/tensorRT_Pro/blob/main/Makefile

执行一下我们的第三个CUDA程序
新添加的东西
timer.hpp
(一个计时器的实现,需要注意的是这个实现不能够十分精
准的测量gpu的消耗时间。之后的案例会解释为什么)

host端与device端的数据传输
CPU(host)端
• 分配host与device端的内存空间
• 将数据传送到GPU
• 配置核函数的参数
• grid dim
• block dim
• shared memory size
• stream
• 启动核函数
• 将数据从GPU传入回来
GPU(device)端
• 根据配置的参数启动核函数
• 多个thread并行计算
• cudaMalloc (在device端分配空间),是一种cuda runtime api(*)
• cudaMallocHost (在host端的pinned memory上分配空间)
• cudaMemcpy (以同步的方式,将数据在host->device, device->device, device->host进行传输)
• cudaMemcpyAsync (以异步的方式,进行数据传输)
(*)这些以cuda*开头的api一般被称作cuda runtime api,以CU*开头的api被称作cuda
driver api。cuda runtime api对底层的操作做好的封装便于使用,包括
• implicit initialization (隐式初始化)
• context management (上下文管理)
• module management (模块管理)
cuda各类api以及libraries的层级关系[1]
[1]CUDA software stack (NVIDIA, 2007)

CUDA Core的矩阵乘法计算
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B

A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0)
c(0, 0)
= a(0, 0) * b (0, 0)
+ a(0, 1) * b (1, 0)
+ a(0, 2) * b (2, 0)
+ a(0, 3) * b (3, 0)
+ a(0, 4) * b (4, 0)
+ a(0, 5) * b (5, 0)
+ a(0, 6) * b (6, 0)
+ a(0, 7) * b (7, 0)
需要8次FMA(*),所以需要
8个clk才可以完成一个
c(0,0)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
(*)FMA: Fused Multiply-Add

CUDA Core vs Tensor Core
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
要如果所有的thread依次
执行的话,要完成4 x 8与
8x 4 的计算,需要 8 * 16
= 128个clk才可以完成

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
c(0, 0)
= a(0, 0) * b (0, 0)
+ a(0, 1) * b (1, 0)
+ a(0, 2) * b (2, 0)
+ a(0, 3) * b (3, 0)
+ a(0, 4) * b (4, 0)
+ a(0, 5) * b (5, 0)
+ a(0, 6) * b (6, 0)
+ a(0, 7) * b (7, 0)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
要如果我们分配16个
thread,每一个thread负
责c中的一个元素...

A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
所有的thread一起同时执
行的话,要完成4 x 8与 8x
4 的计算,和一个1x8与
8x1的计算所需要的时间是
一样的。8个clk就可以完成
了
CUDA Core的矩阵乘法计算

A(8 x 16)
B(16 x 8)
C(8 x 8)
CUDA Core的矩阵乘法计算
对于8x8的c,我们可以尝试这么切分:
blockDim(4, 4)
gridDim(2, 2)

A(8 x 16)
B(16 x 8)
C(8 x 8)
CUDA Core的矩阵乘法计算
对于8x8的c,我们可以尝试这么切分:
blockDim(4, 4)
gridDim(2, 2)

A(8 x 16)
B(16 x 8)
C(8 x 8)
CUDA Core的矩阵乘法计算
对于8x8的c,我们可以尝试这么切分:
blockDim(4, 4)
gridDim(2, 2)

A(8 x 16)
B(16 x 8)
C(8 x 8)
CUDA Core的矩阵乘法计算
对于8x8的c,我们也可以尝试这么切分:
blockDim(8, 8)
gridDim(1, 1)

A(8 x 16)
B(16 x 8)
C(8 x 8)
CUDA Core的矩阵乘法计算
对于8x8的c,我们也可以尝试这么切分:
blockDim(8, 8)
gridDim(1, 1)
CUDA中有个规定,就是一个block中可以分配的
thread的数量最大是1,024个线程。如果大于
1,024会显示配置错误

CUDA中的error
handler
02
Goal: 养成使用cuda的error handler进行良好的编程习惯

2.4-error-handler
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
make之后执行trt-cuda的一部分结果
(这里显示了当cuda配置错误的时候显示的错误提示信息)
执行一下我们的第四个CUDA程序

执行一下我们的第四个CUDA程序
utils.hpp
(这里添加了两个宏定义,一个是对
cuda runtime api使用的error handling,
一个是对最近的核函数的error handling)
新添加的东西
matmul_gpu_basic.cu
(对于每一个cuda runtime api的时候都
进行了错误检查,以及kernel执行结束
以后对kernel进行错误排查)

为什么需要有error handler
没有error handling的时候
有error handling的时候
我们人为的设定了一个错误。block里面的thread数量是64*64 = 4,096

为什么需要有error handler
一般来说,我们习惯把cuda的error handler定义成宏。因为这样可以避免在执行的时候发生调用error handler
而引起的overhead。
• __FILE__: 编译器内部定义的一个宏。表示的是当前文件的文件名
• __LINE__: 编译器内部定义的一个宏。表示的是当前文件的行
一个良好的cuda编程习惯里,我们习惯在调用一个cuda runtime api时,我们就用error handler进行包装。这样
可以方便我们排查错误的来源

为什么需要有error handler
两者差别在于错误是否传播。
对于不可恢复的错误(*),如果发生了错误的话并且不把系统的状态进行reset的话,错误会一直传播下去,导致后面的即便正
确的api使用也会产生同样的错误。
一般来说我们可以将错误分为:
• synchronous/asynchronous error
• sticky/non-sticky error
(*)“不可恢复的(non-recoverable/sticky)”,一般指的是核函
数内部的执行错误,比较典型的例子就是内存访问越界。
相比之下,比如像block size以及shared memory size这种配
置错误,是属于”可恢复的(recoverable/non-sticky)”错误
[1]NVIDIA, cuda toolkit documentation(cuda v12.2.0)
NVIDIA官方对于两者的区别的解释[1]

获取GPU的硬件信息02
Goal: 学习如何使用cuda runtime api显示GPU硬件信息,
以及理解GPU硬件信息的重要性

2.5-device-info
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
make之后执行trt-cuda的一部分结果
(这里显示了GPU当前的各种硬件信息)
执行一下我们的第五个CUDA程序

main.cpp
(这里展示了一些比较重要的device info,比如说shared memory大小,
SM数量,thread per block的最大值,
还有很多其他的没有展示。建议大家去自行调查和使用一下)
执行一下我们的第五个CUDA程序

utils.hpp
(把打印日志的方法定义成了一个宏,方便使用)
__VA_ARGS__:编译器内部的定义的一个
宏。表示的是变参。配合vsnprintf可以讲
LOG中的变参信息存入到msg的这个buffer
中。最终在一起打印出来
执行一下我们的第五个CUDA程序
新添加的东西

为什么要注意硬件信息
我们需要知道我们的GPU的compute capability。nvcc的参数中有时会需要

为什么要注意硬件信息
我们需要知道我们在启动核函数的时候,配置信息的规定都有哪些
shared memory的使用对cuda程序的加速很重要。
当我们在使用shared memory是需要知道它的大小上限是多少。
这里需要注意的是,我们其实是可以调整shared memory和L1 cache在缓存中的空间。
warp scheduler是cuda中对大量thread的一个调度器。
我们需要知道一个warp是由多少个thread组成的

为什么要注意硬件信息
当我们在进行性能调优的时候,内存的大小和内存的带宽是我们需要考虑的一个很重要的因素。结合
roofline model(后面的章节会讲),我们需要寻找想要隐藏memory的数据传输所造成的overhead,需要多少
的计算量和计算效率
[1]Roofline Performance Model

Nsight system and
Nsight compute03
Goal: 学习如何使用NVIDIA提供的Profiling tool进行性能分析

今天我们使用两个非常重要的软件(Nsight systems)

今天我们使用两个非常重要的软件(Nsight Compute)

比较常用的分析
e.g. 对kernel执行和memory进行timeline分
析,尝试寻找是否可以优化
• 隐藏memory access
• 多流调度
• 删除冗长的memory access
• 融合kernel减少kernel launch的overhead
• CPU与GPU的overlapping
e.g. 分析DRAM以及PCIe带宽的使用率
• 可以从中分析到哪些带宽没有被充分利
用,从而进行优化
e.g. 分析SM中warp的占有率
• 可以从中知道一个SM中资源是否被用
满

比较常用的分析
e.g. roofline analysis
对核函数进行roofline analysis,
并且根据base line进行优化比较
e.g. occupancy analysis
对核函数的各个指标进
行估算一个warp的占有
率的变化
baseline: matmulKernel<<<(256,256,1), (4,4,1)>>>
current:   matmulKernel<<<(64, 64, 1), (16, 16, 1)>>>

e.g. memory bindwidth analysis
针对核函数中对各个memory的数
据传输的带宽进行分析。可以比较
好的理解memory架构
e.g. shared memory analysis
针对核函数中对shared memory访
问以及使用效率的分析
比较常用的分析

如何使用(推荐使用ssh远程)
方法一:在host端使用Nsight进行ssh远程profiling
方法二:在remote端使用Nsight进行直接profiling
方法三:在remote端通过CUI获取statistics之后传输到
host端进行查看(*)
方法四:在remote端直接使用CUI进行分析(*)
(*)主要用在当host端的nsight不能够直接ssh到
target device情况下使用。比如说Jetson的profiling

两者的不同
Nsight systems
• 偏重于可视化application的整体的profiling以及各个细节指标,比如说
• PCIe bindwidth
• DRAM bindwidth
• SM Warp occupancy
• 所有核函数的调度信息
• 所有核函数的执行时间,以及占用整体时间的比例
• 多个Stream之间的调度信息
• 同一个stream中的多个队列的调度信息
• CPU和GPU之间的数据传输耗时
• Application整体上的各个核函数以及操作的消耗时间排序
• 捕捉同一个stream中的多个event
• 整体上会提供一些比较全面的信息,我们一般会从这里得到很多信息进而进行优化

两者的不同
Nsight compute
• 偏重于可视化每一个CUDA kernel的profiling以及各个细节指标,比如说
• SM中计算吞吐量
• L1 cache数据传输吞吐量
• L2 cache数据传输吞吐量
• DRAM数据传输吞吐量
• 当前核函数属于计算密集型还是访存密集型
• Roofline model分析
• 核函数中的L1 cache的cache hit几率, cache miss几率的多少
• 核函数中各个代码部分的延迟
• 精确到代码部分进行highlight
• 核函数的load bandwidth, store bandwith, load次数, store次数
• L1 cache/shared memory, L2 cache, global memory中的memory access scheduling
• 设置baseline,来进行核函数的优化前后的效率对比
• 整体上能够得到一个针对某一个kernel的非常精确的profiling,源码级别的性能捕捉,以及优化推荐
• (个人经验而言,NVIDIA在这些profiling tool上非常的下功夫,使用过其他SDK的人通过对比会深有感触)

shared memory03
Goal: 理解如何使用shared memory,为什么使用shared memory会有加速效果
以及在shared memory中使用动态/静态变量的注意事项

2.7-matmul-shared-memory
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
make之后执行trt-cuda的一部分结果
(这里显示了对于一个4096x4096大小的矩阵进行mamtul时,
使用shared memory的加速效果比较)
执行一下我们的第七个CUDA程序

main.cpp
(使用cuda以<<<256, 16>>>的大小执行matmul的三种不同方式)
• 普通的不使用shared memory
• 使用shared memory,并使用静态变量
• 使用shared memory,并使用动态变量
执行一下我们的第六个CUDA程序

执行一下我们的第六个CUDA程序
新添加的东西
timer.hpp timer.cpp
为了实现更加精准的kernel测速,这里采用了event进行标记。
event中文名字叫做”事件”,可以用来标记cuda的stream中某一个执行点。一般用在多个stream同步或者监听某个stream的
执行(有关stream和event,在之后的案例中会细讲)

执行一下我们的第六个CUDA程序
新添加的东西
matmul_gpu_shared.cu
(使用静态共享变量)
matmul_gpu_shared.cu
(使用动态共享变量)

CUDA Core的矩阵乘法计算
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
c(0, 0)
= a(0, 0) * b (0, 0)
+ a(0, 1) * b (1, 0)
+ a(0, 2) * b (2, 0)
+ a(0, 3) * b (3, 0)
+ a(0, 4) * b (4, 0)
+ a(0, 5) * b (5, 0)
+ a(0, 6) * b (6, 0)
+ a(0, 7) * b (7, 0)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
要如果我们分配16个
thread,每一个thread负
责c中的一个元素...

A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
所有的thread一起同时执
行的话,要完成4 x 8与 8x
4 的计算,和一个1x8与
8x1的计算所需要的时间是
一样的。8个clk就可以完成
了
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0) b(0,1)
b(1,0) b(1,1)
b(2,0) b(2,1)
b(3,0) b(3,1)
b(4,0) b(4,1)
b(5,0) b(5,1)
b(6,0) b(6,1)
b(7,0) b(7,1)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
从global memory中重复
的去loadA的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0) b(0,1) b(0,2)
b(1,0) b(1,1) b(1,2)
b(2,0) b(2,1) b(2,2)
b(3,0) b(3,1) b(3,2)
b(4,0) b(4,1) b(4,2)
b(5,0) b(5,1) b(5,2)
b(6,0) b(6,1) b(6,2)
b(7,0) b(7,1) b(7,2)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
从global memory中重复
的去loadA的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0) b(0,1) b(0,2) b(0,3)
b(1,0) b(1,1) b(1,2) b(1,3)
b(2,0) b(2,1) b(2,2) b(2,3)
b(3,0) b(3,1) b(3,2) b(3,3)
b(4,0) b(4,1) b(4,2) b(4,3)
b(5,0) b(5,1) b(5,2) b(5,3)
b(6,0) b(6,1) b(6,2) b(6,3)
b(7,0) b(7,1) b(7,2) b(7,3)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
从global memory中重复
的去loadA的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
从global memory中重复
的去loadB的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
从global memory中重复
的去loadB的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
思考:这个过程是否存在冗长的操作?如果有怎么办?
从global memory中重复
的去loadB的同一块空间

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
b(0,0)
b(1,0)
b(2,0)
b(3,0)
b(4,0)
b(5,0)
b(6,0)
b(7,0)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
使用CUDA Core
计算 C = A * B
CUDA Core的矩阵乘法计算
一直访问glogal memory的话有点慢
如果数据可以在多次被复用的话,可以把他们放在可以
快速访问的shared memory中
从global memory中重复
的去loadB的同一块空间

Shared memory vs Global memory
Shared memory: on-chip memory
Global memory:  off-chip memory (DRAM)
L1/L2 cache和shared memory都是属于on-chip memory,memory
load/store的overhead会比较小,是可以高速访问的memory
Global memory的延迟是最高的,我们一般在cudaMalloc时都是在global
memory上进行访问的
[1]NVIDIA Ampere Architecture In-Depth

Shared memory vs Global memory
[1]Is Data Placement Optimization Still Relevant On Newer GPUs, SC’18
不同架构的不同memory的bandwidth的不同[1]

Shared memory vs Global memory
register:                  线程独享,访问最快大小最小,on-chip
L1 cache:              SM内共享, on-chip
shared memory:     SM内共享, on-chip
L2 cache:                SM间共享, on-chip
local memory:        线程独享,寄存器不足的时候使用,off-chip
Global memory:     设备内所有线程共享, off-chip
constant memory:  只读内存,用与避免线程独数据冲突,off-chip
texture memory:    只读内存,tex可以实现硬件插值, off-chip

CUDA Core的矩阵乘法计算
matmul_gpu_basic.cu
(不使用shared memory)
matmul_gpu_shared.cu
(使用shared memory)
两者主要在遍历M(A), 和N(B)的方式不同

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
a(3,0) a(3,1) a(3,2) a(3,3) a(3,4) a(3,5) a(3,6) a(3,7)
b(0,0) b(0,1) b(0,2) b(0,3)
b(1,0) b(1,1) b(1,2) b(1,3)
b(2,0) b(2,1) b(2,2) b(2,3)
b(3,0) b(3,1) b(3,2) b(3,3)
b(4,0) b(4,1) b(4,2) b(4,3)
b(5,0) b(5,1) b(5,2) b(5,3)
b(6,0) b(6,1) b(6,2) b(6,3)
b(7,0) b(7,1) b(7,2) b(7,3)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
a(3,0) a(3,1) a(3,2) a(3,3) a(3,4) a(3,5) a(3,6) a(3,7)
b(0,0) b(0,1) b(0,2) b(0,3)
b(1,0) b(1,1) b(1,2) b(1,3)
b(2,0) b(2,1) b(2,2) b(2,3)
b(3,0) b(3,1) b(3,2) b(3,3)
b(4,0) b(4,1) b(4,2) b(4,3)
b(5,0) b(5,1) b(5,2) b(5,3)
b(6,0) b(6,1) b(6,2) b(6,3)
b(7,0) b(7,1) b(7,2) b(7,3)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
CUDA Core的矩阵乘法计算

a(0,0) a(0,1) a(0,2) a(0,3) a(0,4) a(0,5) a(0,6) a(0,7)
a(1,0) a(1,1) a(1,2) a(1,3) a(1,4) a(1,5) a(1,6) a(1,7)
a(2,0) a(2,1) a(2,2) a(2,3) a(2,4) a(2,5) a(2,6) a(2,7)
a(3,0) a(3,1) a(3,2) a(3,3) a(3,4) a(3,5) a(3,6) a(3,7)
b(0,0) b(0,1) b(0,2) b(0,3)
b(1,0) b(1,1) b(1,2) b(1,3)
b(2,0) b(2,1) b(2,2) b(2,3)
b(3,0) b(3,1) b(3,2) b(3,3)
b(4,0) b(4,1) b(4,2) b(4,3)
b(5,0) b(5,1) b(5,2) b(5,3)
b(6,0) b(6,1) b(6,2) b(6,3)
b(7,0) b(7,1) b(7,2) b(7,3)
c(0,0) c(0,1) c(0,2) c(0,3)
c(1,0) c(1,1) c(1,2) c(1,3)
c(2,0) c(2,1) c(2,2) c(2,3)
c(3,0) c(3,1) c(3,2) c(3,3)
A(4 x 8)
B(8 x 4)
C(4 x 4)
CUDA Core的矩阵乘法计算

CUDA Core的矩阵乘法计算
如果使用动态共享变量,方法流程跟静态是
一样的,但需要注意几个点:
• 动态申请的时候需要是一维的
• 动态申请的变量地址都是一样的
使用动态共享变量速度会慢一点

bank conflict03
Goal: 理解什么在shared memory中的bank是什么,
什么时候会发生bank conflict,以及如何减缓bank conflict

2.8-bank-conflict
(先不要管compile_commands.json,这
个是neovim下进行c++函数定义声明调
用跳转的东西。类似与.vscode)
make之后执行trt-cuda的一部分结果
(这里显示了使用shared memory中没有bank conflict和有
bank conflict时的速度差异)
执行一下我们的第八个CUDA程序

matmul_gpu_bank_conflict.cu (左:静态, 右: 动态)
(在matmul的过程中,矩阵的遍历方式从行优先转为列优先。从而
人为的让matmul的过程发生bank conflict)
执行一下我们的第七个CUDA程序

matmul_gpu_bank_conflict_pad.cu (左:静态, 右: 动态)
(通过在shared memory申请内存时人为的进行padding,从而防止bank conflict发生)
执行一下我们的第七个CUDA程序

shared memory中存放数据的特殊方式
回顾一下:
在cuda编程中,32个threads组成一个warp,一
般程序在执行的时候是以warp为单位去执行,
也就是说每32个threads一起执行同一个指令
[1]CUDA – Streaming Multiprocessors

shared memory中存放数据的特殊方式
[1]avoiding bank conflicts in shared memory
[2]Shared Memory Banks and Conflicts
所以,为了能够高效的访存,shared memory中也对应了分成了32个存储体。我们称之为
“bank”,分别对应warp中32个线程
bank的宽度,代表的是一个bank所存储的数据的大小宽度。
• 可以是4个字节(32 bit,  单精度浮点数)
• 也可以是8个字节(64bit,双精度浮点数)
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
thread bank
(*)由于PPT空间有限,
这个图以16个bank为例子

shared memory中存放数据的特殊方式
每31个bank,就会进行一次stride。
比如说bank的宽度是4字节。我们在shared memory中申请了float A[256]大小的空间,那么
A[0], A[1], ..., A[31]分别在bank0, bank1, ..., bank31中
A[32], A[33], ..., A[63]也分在了bank0, bank1, ..., bank31中
所以A[0], A[32]是共享同一个bank的
[1]avoiding bank conflicts in shared memory
[2]Shared Memory Banks and Conflicts

bank conflict
[1]avoiding bankconflicts in shared memory
[2]Shared Memory Banks and Conflicts
一个很理想的情况就是,32个thread,分别访问shared memory中的32个不同的bank
没有bank conflict,一个memory周期完成所有的memory read/write
(row major/行优先矩阵访问)
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
thread bank

bank conflict
[1]avoiding bankconflicts in shared memory
[2]Shared Memory Banks and Conflicts
一个最不理想的情况就是,32个thread,访问shared memory中的同一个bank
bank conflict最大化,需要32个memory周期才能完成所有的memory read/write
(column major列优先矩阵访问)
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
0
1
2
3
4
5
6
7
8
9
10
11
12
13
14
15
thread bank

使用padding缓解bank conflict
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
为了方便解释,这里使用了8个bank一次stride进行举例。
在实际CUDA设计时,依然是32个bank一次stride
发生bank conflict 申请shared memory的时候多添加一列
thread0 thread1 thread2 thread3 thread4 thread5 thread6 thread7
padding

使用padding缓解bank conflict
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
0 1 2 3 4 5 6 7 -
为了方便解释,这里使用了8个bank一次stride进行举例。
在实际CUDA设计时,依然是32个bank一次stride
发生bank conflict 每8个bank进行一次stride,所以最终memory的布局发生改变
thread0 thread1 thread2 thread3 thread4 thread5 thread6 thread7
更改布局
0 1 2 3 4 5 6 7
- 0 1 2 3 4 5 6
7 - 0 1 2 3 4 5
6 7 - 0 1 2 3 4
5 6 7 - 0 1 2 3
4 5 6 7 - 0 1 2
3 4 5 6 7 - 0 1
2 3 4 5 6 7 - 0
1 2 3 4 5 6 7 -
thread0 thread1 thread2 thread3 thread4 thread5 thread6 thread7

Stream and Event04
Goal: 理解什么是stream,cuda编程中的显示隐式同步,
以及如何利用多流进行隐藏访存和核函数执行延迟的调度

2.9-stream-and-event
make之后执行trt-cuda的一部分结果
(这里显示了单流以及多流的实验结果,可以根据block
size, grid size进行内部修改)
执行一下我们的第九个CUDA程序

执行一下我们的第九个CUDA程序
为了能够平衡mempry以及kernel的执
行,这里在kernel内部设定了等待
多流进行异步的计算流程

执行一下我们的第九个CUDA程序
添加了一个GELU的CUDA实现,为后面
课程中搭建Plugin做铺垫

Stream是什么
“A sequence of operation that execute in issue-order in GPU”
同一个流的执行顺序和各个kernel以及mempry operation的启动的顺序是一致的
但是,只要资源没有被占用,不同流之间的执行是可以overlap的。
• PCIe是共享的,所以memcpy只能够在同一个时间执行一个
• SM计算资源是有限的,所以如果计算资源占满了,多流和单流是差不多的

Stream是什么
默认流
• 当我们不指定核函数以及memcpy的流式,cuda会使用默认流(default stream)
[1]NVIDIA: Stream and concurrency webinar
HtoD和DtoH是在同一
个stream中的不同队
列

Stream是什么
显示的指定流进行操作
• 当我们显式的指定流的时候,核函数是可能overlap
[1]NVIDIA: Stream and concurrency webinar
计算资源没有被占满的时候计算资源被占满的时候

Streams实验(单流vs多流)
使用nsight进行单流多流的分析(左:单流, 右: 多流)
(这个时候grid, block都很小,GPU上有空余的资源,所以多流有效)
5 steams: 2.32x speedup

使用nsight进行单流多流的分析(左:单流, 右: 多流)
(同理,扩大了block size可以让warp的填充率提升,但计算资源还是有很多,所以速度跟刚才是一样的)
Streams实验(单流vs多流)
5 steams: 2.25x speedup

使用nsight进行单流多流的分析(左:单流, 右: 多流)
(同理,扩大了block size可以让warp的填充率提升,资源占有率继续提升)
Streams实验(单流vs多流)
5 steams: 2.47x speedup

使用nsight进行单流多流的分析(左:单流, 右: 多流)
(当计算资源已经占满的时候,核函数不能够在overlapping了,只能够一个一个的等)
Streams实验(单流vs多流)
5 steams: 1.33x speedup

如何隐藏延迟(memory)
H2D1
H2D2
KERNEL1
D2H1
D2H2
H2D1
H2D2
KERNEL1
D2H1
D2H2
H2D1
H2D2
KERNEL1
D2H1
D2H2 H2D1
H2D2
KERNEL1
D2H1
D2H2
方案1
(按照正常的方式去调度)
方案1
(把D2H2放在最一开始issue,可以减少
D2H Queue的等待时间)
Memcpy HtoD队列
Memcpy DtoH队列

如何隐藏延迟(kernel)
KernelA1
KernelB1
KernelA2
KernelB2
KernelA1
KernelB1 KernelA2
KernelB2
KernelA1
KernelB1
KernelA2
KernelB2
KernelA1
KernelB1
KernelA2
KernelB2
KernelA1
KernelB1
KernelB2
KernelA2
KernelA1
KernelB1
KernelB2
KernelA2
KernelA1
KernelB1
KernelB2
KernelA2
KernelA1
KernelB1
KernelB2
KernelA2
KernelA1
KernelB1
KernelB2
KernelA2
KernelA1
KernelB1
KernelB2
KernelA2
方案1
(按照正常的方式去调度)
方案2
(在KernelA1执行等待时launchKernelA2)
方案1
(按照正常的方式去调度)
方案3
(在KernelA1执行等待的时候启动A2)
方案2
(A2先执行完发现可以启动B2)

如何隐藏延迟(kernel + memory)
H2D1
H2D2
H2D3
KERNEL1
KERNEL2
KERNEL3
D2H1
D2H2
D2H3
H2D1
KERNEL1
D2H1
H2D2
KERNEL2
D2H2
H2D3
KERNEL3
D20H3
哪个好?

如何隐藏延迟(kernel + memory)
H2D1
H2D2
H2D3
KERNEL1
KERNEL2
KERNEL3
D2H1
D2H2
D2H3
H2D1
KERNEL1
D2H1
H2D2
KERNEL2
D2H2
H2D3
KERNEL3
D20H3
H2D1
H2D2
H2D3
KERNEL1
KERNEL2
KERNEL3
D2H1
D2H2
D2H3
H2D1
H2D2
H2D3
KERNEL1
KERNEL2
KERNEL3
D2H1
D2H2
D2H3

bilinear interpolation
的cuda实现
05
Goal: 理解如何使用cuda进行opencv的图像处理的加速,
理解双线性插值进行图像大小调整的算法流程

2.10-bilinear-interpolation make之后执行trt-cuda的一部分结果
(这里显示了使用shared memory中没有bank conflict和有
bank conflict时的速度差异)
执行一下我们的第十个CUDA程序
fox.png
fox_resized_blinear_gpu.png
fox_resized_blinear_letterbox_
gpu.png
fox_resized_blinear_letterbox_
center_gpu.png

执行一下我们的第八个CUDA程序
preprocess.cpp
(bilinear resize的opencv实现)
preprocess.cpp
(bilinear resize的cuda实现(接口部分))

Bilinear interpolation
中文叫做”双线性插值”,是一种对图像进行缩放/放大的一种计算方法。opencv默认的resize方式
1000 x 600 256 x 256
src
_height
tar_width
src_width
tar
_height

Bilinear interpolation
中文叫做”双线性插值”,是一种对图像进行缩放/放大的一种计算方法。opencv默认的resize方式
1000 x 600 256 x 256
src
_height
tar_width
src_width
tar
_height

Bilinear interpolation
中文叫做”双线性插值”,是一种对图像进行缩放/放大的一种计算方法。opencv默认的resize方式
1000 x 600
src
_height
src_width

Bilinear interpolation
中文叫做”双线性插值”,是一种对图像进行缩放/放大的一种计算方法。
opencv默认的resize方式
a00 a01
a10 a11
(200.14, 100.11)
(200, 100) (200, 101)
(201, 101)(201, 100)
tttttt 70 63
=
ssttss 100 200 ∗ ttaa +
ssttss 101 200 ∗ ttaa +
ssttss 100 201 ∗ ttaa +
ssttss 101 201 ∗ ttaa
(62, 70)

letter box
如果我们想要缩放后依然保持比例的话,我们对宽和高的缩放比保持一致就可以了
1000 x 600 256 x 256
src
_height
tar_width
src_width
tar
_height
max(ssttss_wwwwwwttw tttttt_wwwwwwttw , ssttss_weewweewtt tttttt_weewweewtt)
min(tttttt_wwwwwwttw ssttss_wwwwwwttw , tttttt_weewweewtt ssttss_weewweewtt)

letter box(center)
一般来说,在进行缩放以后我们希望让图像居中,所以需要让图像的中心坐
标shift一定的像素
256 x 256
tar_width
tar
_height
256 x 256
256 x 256

BGR2RGB
opencv读取完图片以后,默认的格式是BGR的。如果要将读取的图片传给DNN进行推理的话,我们需要将channel
的方向改变一下。在CUDA中可以这么更改:
其实,如果需要的话,我们也可以在BGR2RGB的同时,实现BHWC2BCHW的转变。类似于PyTorch中的transpose

最终的实现效果
可以看到,不同于opencv,在CUDA编程
中我们可以把很多操作放在一起写。这
样可以避免多次调用kernel,同时可以实
现内存复用,这样可以提高效率。
比如说这一核函数实现了:
bilinear interpolation
+ BGR2RGB
+ shift
这里其实也将可以将这一系列操作写成
一个affine transformation(仿射变换),这
个在之后的案例中会讲到
通过cuda可以达到65倍的加速

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-cdfe056e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · CUDA C编程及GPU基本知识

CUDA C编程
及GPU基本知识

课程目标
理论部分
学习认识GPU以及如何使用CUDA
如何编程和维护
技能部分
并行计算的基本准则和样式
并行处理器特征和限制
使用方法

CPU和GPU架构
CPU
延迟导向内核
Chip
Compute Unit
Cache/Local Mem
Registers
SIMD
Unit
Threading
Chip
Core
Local Cache
Registers
SIMD Unit
Control
GPU
吞吐导向内核
补充:显卡、GPU和CUDA的联系
参考资料 https://blog.csdn.net/wu_nan_nan/article/details/45603299

CPUs: 延迟导向设计
内存大
• 多级缓存结构提高访存速度
控制复杂
• 分支预测机制
• 流水线数据前送
运算单元强大
• 整型浮点型复杂运算速度快

缓存小
• 提高内存吞吐
控制简单
• 没有分支预测
• 没有数据转发
精简运算单元
• 多长延时流水线以实现高吞吐量
• 需要大量线程来容忍延迟
GPUs: 吞吐导向设计
补充:显存与内存的联系
显存其实和内存一样,也是用来暂存资料的存储空间,不过显存是帮GPU存储的,而内存是帮CPU存储的。

GPU&CPU特点
CPUs: 连续计算部分,延迟优先
• CPU比 GPU ,单条复杂指令延迟快10倍以上
GPUs: 并行计算部分,吞吐优先
• GPU比 CPU ,单位时间内执行指令数量10倍以上

计算密集:数值计算的比例要远大于内存操作,因此内存访问的延时可以被计算掩盖。
数据并行: 大任务可以拆解为执行相同指令的小任务,因此对复杂流程控制的需求较低。
GPU编程:什么样的问题适合GPU

CPU
(1)流水线前传机制
通过调研计算机体系结构的书籍,深入理解流水线前传机制,以及该机制如何使CPU的效率显著增加的。
(2)CPU的三级缓存
CPU中有L1 Cache(一级缓存)、L2 Cache(二级缓存)、L3 Cache(三级缓存)共3级缓存,这3级缓存的特点是什么,哪些
内容适合放在哪一级别的缓存上。
(3)什么样的问题适合GPU
思考自己日常编程解决的任务中,哪些适合交给GPU处理。
作业 1.1

GPU编程与CUDA
CUDA(Compute Unified Device Architecture),由英伟达公司2007年开始推出,初衷是为GPU增加一个易用的编程
接口,让开发者无需学习复杂的着色语言或者图形处理原语。
OpenCL(Open Computing Languge)是2008年发布的异构平台并行编程的开放标准,也是一个编程框架。OpenCL
相比CUDA,支持的平台更多,除了GPU还支持CPU、DSP、FPGA等设备。

void GPUkernel(float* A, float* B, float* C, int n)
{
1. // Allocate device memory for A, B, and C
// copy A and B to device memory
2. // Kernel launch code – to have the device
// to perform the actual vector addition
3. // copy C from the device memory
// Free device vectors
}
CPU
Host Memory
GPU
Part 2
Device Memory
Part 1
Part 3
CUDA编程并行计算整体流程

• Device=GPU
• Host=CPU
• Kernel=GPU上运行的函数
CUDA编程术语:硬件

• CUDA中的内存模型分为以下几个层次:
• 每个线程处理器(SP)都用自己的registers(寄存器)
• 每个SP都有自己的local memory(局部内存),register和local memory只能被线程自己访问
• 每个多核处理器(SM)内都有自己的shared memory(共享内存),shared memory 可以被线程块内所有线
程访问
• 一个GPU的所有SM共有一块global memory(全局内存),不同线程块的线程都可使用
CUDA编程术语:内存模型

• CUDA中的内存模型分为以下几个层次:
• 线程处理器(SP)对应线程(thread)
• 多核处理器(SM)对应线程块(thread block)
• 设备端(device)对应线程块组合体(grid)
• 一个kernel其实由一个grid来执行
• 一个kernel一次只能在一个GPU上执行
CUDA编程术语:软件

线程块:可扩展的集合体
将线程数组分成多个块
• 块内的线程通过共享内存、原子操作和屏障同步进行协作( shared memory, atomic operations and barrier
synchronization )
• 不同块中的线程不能协作
i = blockIdx.x * blockDim.x +
threadIdx.x;
C_d[i] = A_d[i] + B_d[i];
...
0 1 2 254 255
...

网格(grid):并行线程块组合
CUDA 核函数由线程网格(数组)执行
– 每个线程都有一个索引,用于计算内存地址和做出控制决策
i = blockIdx.x * blockDim.x +
threadIdx.x;
C_d[i] = A_d[i] + B_d[i];
...
0 1 2 254 255
Thread Block 0
...
1 2 254 255
Thread Block 1
0
i = blockIdx.x * blockDim.x +
threadIdx.x;
C_d[i] = A_d[i] + B_d[i];
...
1 2 254 255
Thread Block N-1
0
i = blockIdx.x * blockDim.x +
threadIdx.x;
C_d[i] = A_d[i] + B_d[i];
...
...... ...

Host
Kernel
1
Kernel
2
Device
Grid 1
Block
(0, 0)
Block
(1, 0)
Block
(0, 1)
Block
(1, 1)
Grid 2
Courtesy: NDVIA
Block (1,  1)
T h r ea d
(0,1,0)
T h r ea d
(1,1,0)
T h r ea d
(2,1,0)
T h r ea d
(3,1,0)
T h r ea d
(0,0,0)
T h r ea d
(1,0,0)
T h r ea d
(2,0,0)
T h r ea d
(3,0,0)
(0,0,1) (1,0,1) (2,0,1) (3,0,1)
线程块id&线程id:定位独立线程的门牌号
每个线程使用索引来决定要处理的数据
– blockIdx: 1D, 2D, or 3D
– threadIdx: 1D, 2D, or 3D

• dim3 dimGrid(M, N);
• dim3 dimBlock(P, Q, S);
• threadId.x = blockIdx.x*blockDim.x+
threadIdx.x;
• threadId.y = blockIdx.y*blockDim.y+
threadIdx.y;
Host
Kernel
1
Kernel
2
Device
Grid 1
Block
(0, 0)
Block
(1, 0)
Block
(0, 1)
Block
(1, 1)
Grid 2
Courtesy: NDVIA
Block (1,  1)
T h r ea d
(0,1,0)
T h r ea d
(1,1,0)
T h r ea d
(2,1,0)
T h r ea d
(3,1,0)
T h r ea d
(0,0,0)
T h r ea d
(1,0,0)
T h r ea d
(2,0,0)
T h r ea d
(3,0,0)
(0,0,1) (1,0,1) (2,0,1) (3,0,1)
线程id计算

• SM采用的SIMT(Single-Instruction, Multiple-Thread,单指令多线程)架构,warp(线程束)是最基本的执行单元,一个
warp包含32个并行thread,这些thread以不同数据资源执行相同的指令。warp本质上是线程在GPU上运行的最小单
元。
• 当一个kernel被执行时,grid中的线程块被分配到SM上,一个线程块的thread只能在一个SM上调度,SM一般可以
调度多个线程块,大量的thread可能被分到不同的SM上。每个thread拥有它自己的程序计数器和状态寄存器,并
且用该线程自己的数据执行指令,这就是所谓的Single Instruction Multiple Thread(SIMT)。
• 由于warp的大小为32,所以block所含的thread的大小一般要设置为32的倍数。
线程束( warp )
thread
Warp
(包含32个并行thread)
Block
(此处block包含128个并行thread)
Grid

Host
Kernel
1
Kernel
2
Device
Grid 1
Block
(0, 0)
Block
(1, 0)
Block
(0, 1)
Block
(1, 1)
Grid 2
Courtesy: NDVIA
Block (1,  1)
T h r ea d
(0,1,0)
T h r ea d
(1,1,0)
T h r ea d
(2,1,0)
T h r ea d
(3,1,0)
T h r ea d
(0,0,0)
T h r ea d
(1,0,0)
T h r ea d
(2,0,0)
T h r ea d
(3,0,0)
(0,0,1) (1,0,1) (2,0,1) (3,0,1)
GPU
(1)线程束warp
GPU的控制单元与计算单元是如何结合的,或者说warp
线程束是如何在软件和硬件端被执行的,为什么说线程
束是执行核函数的最基本单元。
作业 1.2
(2)线程ID
计算下图中Thread(3,0,0)的线程ID。

并行计算实例:向量相加
A[0]vector  A
vector  B
vector  C
A[1] A[2] A[3] A[4] A[N-1]
B[0] B[1] B[2] B[3]
...
B[4] ... B[N-1]
C[0] C[1] C[2] C[3] C[4] C[N-1]...
+ + + + + +

并行计算实例:向量相加
// Compute vector sum C = A+B
void vecAdd(float* A, float* B, float* C, int n)
{
for (i = 0, i < n, i++)
C[i] = A[i] + B[i];
}
int main()
{
// Memory allocation for A_h, B_h, and C_h
// I/O to read A_h and B_h, N elements
...
vecAdd(A_h, B_h, C_h, N);
}
CPU中数组相加

并行计算实例:向量相加
#include <cuda.h>
void vecAdd(float* A, float* B, float* C, int n)
{
int size = n* sizeof(float);
float* A_d, B_d, C_d;
...
1. // Allocate device memory for A, B, and C
// copy A and B to device memory
2. // Kernel launch code – to have the device
// to perform the actual vector addition
3. // copy C from the device memory
// Free device vectors
}
CPU
Host Memory
GPU
Part 2
Device Memory
Part 1
Part 3

并行计算实例:向量相加
设备端代码:
• 读写线程寄存器
• 读写Grid中全局内存
• 读写block中共享内存
主机端代码:
• Grid中全局内存拷贝转移
(Device) Grid
Global
Memory
Block (0, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Block (1, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Host

并行计算实例:向量相加
cudaMalloc( )
• cudaError_t cudaMalloc (void **devPtr, size_t size)
• 在设备全局内存中分配对象
• 两个参数
• 地址
• 申请内存大小
cudaFree( )
• cudaError_t cudaFree ( void* devPtr )
• 从设备全局内存中释放对象
• 指向释放对象的指针
(Device) Grid
Global
Memory
Block (0, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Block (1, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Host

并行计算实例:向量相加
cudaMemcpy( )
• cudaError_t cudaMemcpy (void *dst, const void *src, size_t count, cudaMemcpyKind kind)
• 内存数据复制传递
• 目前支持的四种选项
• cudaMemcpyHostToDevice
• cudaMemcpyDeviceToHost
• cudaMemcpyDeviceToDevice
• cudaMemcpyDefault
• 调用cudaMemcpy( )传输内存是同步的
Host
(Device) Grid
Global
Memory
Block (0, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Block (1, 0)
Thread (0, 0)
Registers
Thread (1, 0)
Registers

并行计算实例:向量相加
void vecAdd(float* A, float* B, float* C, int n)
{
int size = n * sizeof(float);
float* A_d, *B_d, *C_d;
1. // Transfer A and B to device memory
cudaMalloc((void **) &A_d, size);
cudaMemcpy(A_d, A, size, cudaMemcpyHostToDevice);
cudaMalloc((void **) &B_d, size);
cudaMemcpy(B_d, B, size, cudaMemcpyHostToDevice);
// Allocate device memory for
cudaMalloc((void **) &C_d, size);
2.   // Kernel invocation code – to be shown later
...
3.    // Transfer C from device to host
cudaMemcpy(C, C_d, size, cudaMemcpyDeviceToHost);
// Free device memory for A, B, C
cudaFree(A_d); cudaFree(B_d); cudaFree (C_d);
}
CPU
Host Memory
GPU
Part 2
Device Memory
Part 1
Part 3

并行计算实例:向量相加
A[0]vector  A
vector  B
vector  C
A[1] A[2] A[3] A[4] A[N-1]
B[0] B[1] B[2] B[3]
...
B[4] ... B[N-1]
C[0] C[1] C[2] C[3] C[4] C[N-1]...
+ + + + + +

并行计算实例:向量相加
核函数调用
• 在GPU上执行的函数。
• 一般通过标识符__global__修饰。
• 调用通过<<<参数1,参数2>>>,用于说明内核函数中的线程数量,以及线程是如何组织的。
• 以网格(Grid)的形式组织,每个线程格由若干个线程块(block)组成,而每个线程块又由若干个线程
(thread)组成。
• 调用时必须声明内核函数的执行参数。
• 在编程时,必须先为kernel函数中用到的数组或变量分配好足够的空间,再调用kernel函数,否则在GPU计算
时会发生错误。

CUDA编程标识符号
__global__ 标志核函数
• 核函数必须返回 void
__device__ & __host__ 可以一起用
hosthost__host__ float HostFunc()
hostdevice__global__ void  KernelFunc()
devicedevice__device__ float DeviceFunc()
被调用地点工作地点

并行计算实例:向量相加
// Compute vector sum C = A+B
// Each thread performs one pair-wise addition
__global__
void vecAddKernel(float* A_d, float* B_d, float* C_d, int n)
{
int i = threadIdx.x + blockDim.x * blockIdx.x;
if(i<n) C_d[i] = A_d[i] + B_d[i];
}
int vectAdd(float* A, float* B, float* C, int n)
{
// A_d, B_d, C_d allocations and copies omitted
// Run ceil(n/256) blocks of 256 threads each
vecAddKernel<<<ceil(n/256), 256>>>(A_d, B_d, C_d, n);
}
Device Code
Host Code
GPU中thread id
可类比CPU中数组位置

并行计算实例:向量相加
__global__
void vecAddKernel(float *A_d,
float *B_d, float *C_d, int n)
{
int i = blockIdx.x * blockDim.x
+ threadIdx.x;
if( i<n ) C_d[i] = A_d[i]+B_d[i];
}
__host__
Void vecAdd()
{
dim3 DimGrid = (ceil(n/256),1,1);
dim3 DimBlock = (256,1,1);
vecAddKernel<<<DimGrid,DimBlock>>>
(A_d,B_d,C_d,n);
}
Kernel
Blk 0
Blk N-1
• • •
GPU
M0
RAM
Mk• • •
Schedule onto multiprocessors

CUDA编程流程
带有 CUDA 扩展的集成 C 程序
NVCC编译器
主机端 C 编译器/链接器
主机端代码 设备端代码
设备端即时编译器
异构计算平台
CPUs, GPUs

参考资料
1. D. Kirk and W. Hwu, “Programming Massively Parallel Processors – A Hands-on Approach, Second Edition”
2. CUDA by example, Sanders and Kandrot
3. Nvidia CUDA C Programming Guide
https://docs.nvidia.com/cuda/cuda-c-programming-guide/
4. CS/EE217 GPU Architecture and Programming

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-e0922e6a -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · ：【】矩阵乘法（新）

CUDA C编程:
矩阵乘法

2
理论部分
进一步认识GPU并行原理
技能部分
基本并行的矩阵乘法实现
进阶版矩阵乘法实现
课程目标

A[0]vector  A
vector  B
vector  C
A[1] A[2] A[3] A[4] A[N-1]
B[0] B[1] B[2] B[3]
...
B[4] ... B[N-1]
C[0] C[1] C[2] C[3] C[4] C[N-1]...
+ + + + + +
并行计算实例:向量相加

// Compute vector sum C = A+B
// Each thread performs one pair-wise addition
__global__
void vecAddKernel(float* A_d, float* B_d, float* C_d, int n)
{
int i = threadIdx.x + blockDim.x * blockIdx.x;
if(i<n) C_d[i] = A_d[i] + B_d[i];
}
int vectAdd(float* A, float* B, float* C, int n)
{
// A_d, B_d, C_d allocations and copies omitted
// Run ceil(n/256) blocks of 256 threads each
vecAddKernel<<<ceil(n/256), 256>>>(A_d, B_d, C_d, n);
}
Device Code
Host Code
并行计算实例:向量相加

int vecAdd(float* A, float* B, float* C, int n)
{
// A_d, B_d, C_d allocations and copies omitted
// Run ceil(n/256) blocks of 256 threads each
dim3 DimGrid(n/256, 1, 1);
if (n%256) DimGrid.x++;
dim3 DimBlock(256, 1, 1);
vecAddKernnel<<<DimGrid,DimBlock>>>(A_d, B_d, C_d, n);
}
并行计算实例:向量相加

C = A * B (A[m,k], B[k, n ], C[m, n])
一个线程负责计算C中的一个元素
矩阵乘法

// Matrix multiplication on the (CPU) host
void main(){
define A, B, C
for i = 0 to M-1 do
for j = 0 to N-1 do
/* compute element C(i,j) */
for k = 0 to K-1 do
C(i,j) <= C(i,j) + A(i,k) * B(k,j)
end
end
end
}
矩阵乘法:CPU实现

void main(){
define A_cpu, B_cpu, C_cpu in the CPU memory
define A_gpu, B_gpu, C_gpu in the GPU memory
memcopy A_cpu to A_gpu
memcopy B_cpu to B_gpu
dim3 dimBlock(16, 16)
dim3 dimGrid(N/dimBlock.x, M/dimBlock.y)
matrixMul<<<dimGrid, dimBlock>>>(A_gpu,B_gpu,C_gpu,K)
memcopy C_gpu to C_cpu
}
核心核函数
矩阵乘法:CPU实现

__global__ void matrixMul(A_gpu,B_gpu,C_gpu,K){
temp <= 0
i <= blockIdx.y * blockDim.y + threadIdx.y // Row i of matrix C
j <= blockIdx.x * blockDim.x + threadIdx.x // Column j of matrix C
for k = 0 to K-1 do
accu <= accu + A_gpu(i,k) * B_gpu(k,j)
end
C_gpu(i,j) <= accu
}
矩阵乘法:CPU实现(核函数)

C = A * B (A[m,k], B[k, n ], C[m, n])
• 一个线程负责计算C中的一个元素
• A中的每一行从全局内存中载入N次
• B中的每一列从全局内存中载入M次
矩阵乘法

• C = AB ([m*k],[k*n])的矩阵乘法运算,每个线程都要读取A的一整行和B的一整列。A矩
阵中的每个点需要被读N次,B矩阵中的每个点需要被读M次。
• 可以将多次访问的数据放到共享内存中,减少重复读取的次数,并充分利用共享内存
的延迟低的优势。
矩阵乘法

• 每个线程读写速度对比:
• 各自线程寄存器(~1 周期)
• 线程块共享内存(~5 周期)
• Grid全局内存(~500 周期)
• Grid常量内存(~5 周期)
CUDA内存读写速度
Grid
Global Memory
Block (0, 0)
Shared Memory
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Block (1, 0)
Shared Memory
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Host
Constant Memory

• 一种特殊类型的内存,其内容在源代码中被显式声明和使用
• 位于处理器中
• 以更高的速度访问(延迟&吞吐)
• 仍然被内存访问指令访问
• 在计算机体系结构中通常称为暂存存储器
• 共享内存特点
• 读取速度等同于缓存,在很多显卡上,缓存和共享内存使用的是同一块硬
件,并且可以配置大小
• 共享内存属于线程块,可以被一个线程块内的所有线程访问
• 共享内存的两种申请空间方式,静态申请和动态申请
• 共享内存的大小只有几十K,过度使用共享内存会降低程序的并行性
Grid
Global Memory
Block (0, 0)
Shared Memory
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Block (1, 0)
Shared Memory
Thread (0, 0)
Registers
Thread (1, 0)
Registers
Host
Constant Memory
CUDA中的共享内存

1.申请
• __shared__关键字
• 静态申请
• 动态申请
2.使用
• 将每个线程从全局索引位置读取元素,将它存储到共享内存之中。
• 注意数据存在着交叉,应该将边界上的数据拷贝进来。
• 块内线程同步: __syncthreads()。
CUDA中的共享内存使用方法

• __syncthreads()是cuda的内建函数,用于块内线程通信。
• 可以到达__syncthreads()的线程同步,而不是等待块内所有其他线程再同步。
__share__ val[];
if(index < n) {
if(tid condition) {
do something with val;
}
__syncthreads();
do something with val;
__syncthreads();
}
__syncthreads()线程同步函数使用方法

共享内存大小明确:
__global__ void staticReverse(int *d, int n) {
__shared__ int s[64];
int t = threadIdx.x;
int tr = n-t-1;
s[t] = d[t];
__syncthreads();
d[t] = s[tr];
}
staticReverse<<<1,n>>>(d_d, n);
申请共享内存的两种方式:静态方式

申请共享内存的两种方式:动态方式
共享内存大小不明确:
__global__ void dynamicReverse(int *d, int n) {
extern __shared__ int s[];
int t = threadIdx.x;
int tr = n-t-1;
s[t] = d[t];
__syncthreads();
d[t] = s[tr];
}
dynamicReverse<<<1,n,n*sizeof(int)>>>(d_d, n);

• 每个输入元素被WIDTH个线程读取
• 将每个元素加载到共享内存中并让多个线程使用
本地版本以减少内存带宽
M
N
P
WIDTHWIDTH
WIDTH WIDTH
ty
tx
思路:使用共享内存复用全局内存数据

将内核的执行分解为多个阶段,使每个阶段的
数据访问集中在一个子集上(tile) of Md and Nd
Md
Nd
Pd
Pdsub
TILE_WIDTH
WIDTHWIDTH
TILE_WIDTHTILE_WIDTH
bx
tx
01 TILE_WIDTH-12
0 1 2
by ty 210
TILE_WIDTH-1
2
1
0
TILE_WIDTHTILE_WIDTHTILE_WIDTHE
WIDTH WIDTH
平铺矩阵乘法

• CUDA中同步的API
• __syncthreads()
• 同一线程块中所有线程必须到达运行 __synctrheads()之后才可以做其余操作
• 最适合用于协调平铺算法
• 确保加载平铺矩阵块中的所有元素
• 确保平铺矩阵块中的所有元素都被使用
平铺矩阵同步

• 第一个平铺矩阵元素
• M[Row][tx]
• N[ty][Col]
• 下一个平铺矩阵元素
• M[Row][1*TILE_WIDTH+tx]
• N[1*TILE_WIDTH+ty][Col]
Md
Nd
Pd
Pdsub
TILE_WIDTH
WIDTHWIDTH
TILE_WIDTHTILE_WIDTH
bx
tx
01 TILE_WIDTH-12
0 1 2
by ty
2
1
0
TILE_WIDTH-1
2
1
0
TILE_WIDTHTILE_WIDTHTILE_WIDTHE
WIDTH WIDTHbx
by
m
k
k
平铺矩阵读取

__global__ void matrixMul(A_gpu,B_gpu,C_gpu,K){
__shared__ float A_tile(blockDim.y, blockDim.x)
__shared__ float B_tile(blockDim.x, blockDim.y)
accu <= 0
// core part /* Accumulate C tile by tile. */
// Row i of matrix C
i <= blockIdx.y * blockDim.y + threadIdx.y
// Column j of matrix C
j <= blockIdx.x * blockDim.x + threadIdx.x
// Store accumulated value to C(i,j)
C_gpu(i,j) <= accu
}
平铺矩阵乘法核函数

/* Accumulate C tile by tile. */
for tileIdx = 0 to (K/blockDim.x - 1) do
/* Load one tile of A and one tile of B into shared mem */
i <= blockIdx.y * blockDim.y + threadIdx.y // Row i of matrix A
j <= tileIdx * blockDim.x + threadIdx.x // Column j of matrix A
A_tile(threadIdx.y, threadIdx.x) <= A_gpu(i,j) // Load A(i,j) to shared mem
B_tile(threadIdx.x, threadIdx.y) <= B_gpu(j,i) // Load B(j,i) to shared mem
__sync() // Synchronize before computation
/* Accumulate one tile of C from tiles of A and B in shared mem */
for k = 0 to threadDim.x do
accu <= accu + A_tile(threadIdx.y,k) * B_tile(k,threadIdx.x)
end
__sync()
end
平铺矩阵乘法核函数(伪代码)

64*64 512*512
CPU
GPU ori(P40)
GPU tiled(P40)
时间对比

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-fc45be29 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · ：【】CUDA C编程：cuda stream and envet

CUDA Stream和Event

课程目标
理论部分
学习使用CUDA Stream和Event
学习使用NVVP工具
技能部分
CUDA Stream和Event的使用技巧和经验
NVVP的使用技巧和经验

CUDA Stream
CUDA stream是GPU上task 的执行队列,所有CUDA操作(kernel,内存拷贝等)都是在stream上执行的。
CUDA stream有两种
• 隐式流,又叫默认流,NULL流
所有的CUDA操作默认运行在隐式流里。隐式流里的GPU task和CPU端计算是同步的。
举例:nn = 1这行代码,必须等上面三行都执行完,才会执行它。
cpu
stream
kernel
顺序的,同步的执行

CUDA Stream
CUDA stream是GPU上task 的执行队列,所有CUDA操作(kernel,内存拷贝等)都是在stream上执行的。
CUDA stream有两种
• 显式流:显式申请的流
显式流里的GPU task和CPU端计算是异步的。不同显式流内的GPU task执行也是异步的。
cpu
stream
并行的,异步的执行

CUDA Stream API
• 定义
cudaStream_t stream;
• 创建
cudaStreamCreate(&stream);
• 数据传输
cudaMemcpyAsync(dst, src, size, type, stream)
• kernel在流中执行
kernel_name<<<grid, block, sharedMemSize, stream>>>(argument list);
• 同步和查询
cudaError_t cudaStreamSynchronize(cudaStream_t stream)
cudaError_t cudaStreamQuery(cudaStream_t stream);
• 销毁
cudaError_t cudaStreamDestroy(cudaStream_t stream);

CUDA Stream demo
定义
cudaStream_t stream;

CUDA Stream demo
创建
cudaStreamCreate(&stream);

CUDA Stream demo
数据传输
cudaMemcpyAsync(dst, src, size, type, stream)

CUDA Stream demo
kernel在流中执行
kernel_name<<<grid, block, sharedMemSize, stream>>>();

CUDA Stream demo
同步
cudaError_t cudaStreamSynchronize(cudaStream_t stream)

CUDA Stream demo
销毁
cudaError_t cudaStreamDestroy(cudaStream_t stream);

CUDA Stream 优点
• CPU计算和kernel计算并行
• CPU计算和数据传输并行
• 数据传输和kernel计算并行
• kernel计算并行

CUDA Stream 优点
• CPU计算和kernel计算并行
• CPU计算和数据传输并行
• 数据传输和kernel计算并行
• kernel计算并行
强调知识点
显式流里的GPU task与CPU端 task 的执行是异步的,使用stream一定要注意同步!
cudaStreamSynchronize() 同步一个流
cudaDeviceSynchronize() 同步该设备上的所有流
cudaStreamQuery()             查询一个流任务是否完成

CUDA Stream-数据传输和GPU计算重叠 demo
Serial
CUDA stream
Serial
CUDA stream
Tips:数据量和计算量要足够大

CUDA Stream-数据传输和GPU计算重叠
Serial
CUDA stream
H2D 和 D2H 为什么没有重叠?它们已经在不同stream上了。
因为CPU和GPU的数据传输是经过PCIe总线的,PCIe上的操作是顺序的。
带有双工PCIe总线的设备可以重叠两个数据传输,但它们必须在不同的流和不同的方向上。

GPU 算力 3.5 及以上,即Kepler架构及以上
API
cudaError_t cudaStreamCreateWithPriority(cudaStream_t* pStream, unsigned int flags, int
priority);
cudaError_t cudaDeviceGetStreamPriorityRange(int *leastPriority,
int *greatestPriority);
• 只对kernel有效
• 较低的整数值表示较高的流优先级。
CUDA Stream 优先级

多流为什么会有效,流越多越好么?
一、PCIe总线传输速度慢,是瓶颈,会导致传输数据的时候GPU处于空闲等待状态。
多流可以实现数据传输与kernel计算的并行。
二、一个kernel往往用不了整个GPU的算力。多流可以让多个kernel同时计算,充分利用GPU算力。
三、不是流越多越好。GPU内可同时并行执行的流数量是有限的。
CUDA加速,kernel合并,将小任务合并成大任务,更有效。
CUDA Stream 为什么有效?

CUDA加速,kernel合并,将小任务合并成大任务,更有效。
为什么?
CUDA Stream 为什么有效?
思考: GPU kernel耗时最大在哪里?
计算密集型:耗时在计算,一次访存,数十次甚至上百次计算
访存密集型:耗时在访存,一次访存,几次计算

CUDA加速,kernel合并,将小任务合并成大任务,更有效。
CUDA Stream 为什么有效?
思考: GPU kernel耗时最大在哪里?
计算密集型:耗时在计算,一次访存,数十次甚至上百次计算
访存密集型:耗时在访存,一次访存,几次计算
GPU一般处理简单可并行计算,大部分kernel都是访存密集型

CUDA加速,kernel合并,将小任务合并成大任务,更有效。
CUDA Stream 为什么有效?
向量AA、BB、CC,大小都为nn。
AA ∗ BB = DD; AA ∗ CC = EE; EE + DD = OO;

CUDA加速,kernel合并,将小任务合并成大任务,更有效。
CUDA Stream 为什么有效?
默认方案
A * B = D A * C = E E + D = O
多流方案
A * B = D
A * C = E E + D = O
同步
访问两次A,一次B,一次C,
两次E,两次D,一次O
共9次读写
三次计算
向量AA、BB、CC,大小都为nn。
AA ∗ BB = DD; AA ∗ CC = EE; EE + DD = OO;

CUDA加速,kernel合并,将小任务合并成大任务,更有效。
CUDA Stream 为什么有效?
默认方案
A * B = D A * C = E E + D = O
多流方案
A * B = D
A * C = E E + D = O
同步
A * B  + A * C = O;
合并成一个kernel方案
访问两次A,一次B,一次C,
两次E,两次D,一次O
共9次读写
三次计算
访问一次A,一次B,一次C,
一次O
共4次读写
三次计算
向量AA、BB、CC,大小都为nn。
AA ∗ BB = DD; AA ∗ CC = EE; EE + DD = OO;

https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
nvcc ./stream_test.cu -o stream_legacy
CUDA Stream 默认流的表现

https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
nvcc ./stream_test.cu -o stream_legacy
CUDA Stream 默认流的表现
期望运行结果

单线程内,默认流的执行是同步的,显式流的执行是异步的
https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
nvcc ./stream_test.cu -o stream_legacy
CUDA Stream 默认流的表现
实际运行结果

单线程内,编译加上--default-stream per-thread 后
默认流的执行是异步的,显式流的执行是异步的
https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
nvcc --default-stream per-thread ./stream_test.cu -o stream_per-thread
CUDA Stream 默认流的表现

多线程下,默认流的表现是什么呢?是一个默认流还是多个默认流?
https://developer.nvidia.com/blog/gpu-pro-tip-cuda-7-streams-simplify-concurrency/
nvcc --default-stream per-thread ./pthread_test.cu -o pthreads_per_thread
nvcc ./pthread_test.cu -o pthreads_legacy
默认多线程共享一个默认流
每个线程都有一个默认流
CUDA Stream 默认流的表现

CUDA Event API
CUDA Event,在stream中插入一个事件,类似于打一个标记位,用来记录stream是否执行到
当前位置。Event有两个状态,已被执行和未被执行。
• 定义
cudaEvent_t event
• 创建
cudaError_t cudaEventCreate(cudaEvent_t* event);
• 插入流中
cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream = 0);
• 销毁
cudaError_t cudaEventDestroy(cudaEvent_t event);
• 同步和查询
cudaError_t cudaEventSynchronize(cudaEvent_t event);
cudaError_t cudaEventQuery(cudaEvent_t event);
• 进阶同步函数
cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event);

最常用的用法是测时间
CUDA Event

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
cpu
stream1
stream2
stream3
kernel
kernel lanch
CUDA 同步操作
cpu
stream1
stream2
stream3
kernel
cudaDeviceSynchronize

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
cudaDeviceSynchronize
cpu
stream1
stream2
stream3
cpu
stream1
stream2
stream3
kernel
cudaDeviceSynchronize
CUDA 同步操作
cpu
stream1
stream2
stream3
kernel
kernel lanch

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
CUDA 同步操作
cpu
stream1
stream2
stream3
kernel
kernel lanch

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
CUDA 同步操作
cpu
stream1
stream2
stream3
kernel
cudaStreamSynchronize stream3

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
cudaStreamSynchronize stream3
cpu
stream1
stream2
stream3
CUDA 同步操作
cpu
stream1
stream2
stream3
kernel
cudaStreamSynchronize stream3

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
• event synchronize 影响CPU,更细粒度的同步
cudaEventSynchronize
cpu
stream
insert event1 in
stream
lanch stream
CUDA 同步操作

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
• event synchronize 影响CPU,更细粒度的同步
cudaEventSynchronize
cpu
stream
insert event1 in
stream
lanch stream event
CUDA 同步操作

CUDA中的显式同步按粒度可以分为四类
• device synchronize  影响很大
• stream synchronize 影响单个流和CPU
• event synchronize 影响CPU,更细粒度的同步
• synchronizing across streams using an event
CUDA 同步操作

cudaError_t cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event);
该函数会指定该stream等待特定的event,该event可以关联到相同或者不同的stream
Stream2会等待stream1中的event完成后继续执行。
CUDA 同步操作

NVIDIA Visual Profiler(NVVP)是NVIDIA推出的跨平台的CUDA程序性能分析工具。
• 随CUDA安装,不需要额外安装。
• 可自定义配置+图形化界面,可以快速找到程序中的性能瓶颈。
• 以时间线的形式展示CPU和GPU操作。
• 可以查看数据传输和kernel的各种软件参数(速度,kernel启动时间等)和硬件参数(L1 cache命中率等)。
NVVP

图形化界面用法
Windows linux通用
• 打开nvvp
• File->New Session
• 在File里选择CUDA程序bin
• 选择执行
NVVP基本用法

Linux命令行用法
1. nvprof ./cuda_bin
2. nvprof -o cuda_bin.nvvp ./cuda_bin
将cuda_bin.nvvp传回windows,使用NVVP打开
3.使用 nvprof 进行远程分析
NVVP基本用法

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:21-CUDA入门与深度神经网络加速-a16f955f -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 21-CUDA入门与深度神经网络加速 · 1：【】CUDA C编程：卷积实现与cudnn、cublas

CUDA C编程:
cublas与cudnn介绍与使用

2
理论部分
进一步认识GPU并行原理
技能部分
Cublas常用函数
Cudnn常用函数
课程目标

Md
Nd
Pd
Pdsub
TILE_WIDTH
WIDTHWIDTH
TILE_WIDTHTILE_WIDTH
bx
tx
01 TILE_WIDTH-12
0 1 2
by ty
210
TILE_WIDTH-1
2
1
0
TILE_WIDTHTILE_WIDTHTILE_WIDTHE
WIDTH WIDTHbx
by
m
k
k
并行计算实例:矩阵乘法

for tileIdx = 0 to (K/blockDim.x - 1) do
/* Load one tile of A and one tile of B into shared mem */
i <= blockIdx.y * blockDim.y + threadIdx.y // Row i of matrix A
j <= tileIdx * blockDim.x + threadIdx.x // Column j of matrix A
A_tile(threadIdx.y, threadIdx.x) <= A_gpu(i,j) // Load A(i,j) to shared mem
B_tile(threadIdx.x, threadIdx.y) <= B_gpu(j,i) // Load B(j,i) to shared mem
__sync() // Synchronize before computation
/* Accumulate one tile of C from tiles of A and B in shared mem */
for k = 0 to threadDim.x do
accu <= accu + A_tile(threadIdx.y,k) * B_tile(k,threadIdx.x)
end
__sync()
end
平铺矩阵乘法核函数(伪代码)

• cuBLAS背景:是一个BLAS的实现,允许用户使用NVIDIA的GPU的计算资源。使用cuBLAS 的时候,应用程
序应该分配矩阵或向量所需的GPU内存空间,并加载数据,调用所需的cuBLAS函数,然后从GPU的内存空
间上传计算结果至主机,cuBLAS API也提供一些帮助函数来写或者读取数据从GPU中。
• 列优先的数组,索引以1为基准
• 头文件 include "cublas_v2.h“
• 三类函数(向量标量、向量矩阵、矩阵矩阵)
• 学习网站: https://docs.nvidia.com/cuda/cublas/index.html
Cublas实现矩阵乘法
• 30个数:12, 9, 8, 23, 3, 40, 60, 9, 6, 8, 29, 87, 0, 2, 3, 8, 4, 0, 9, 5, 7, 3, 0, 6, 56, 43, 11, 31, 89, 40
12 9 8
40 60 9
29 87 0
23
6
2
3
8
3
8 4 0
7 3 0
43 11 31
9 5
6 56
89 40
12 60 0
9 9 2
8 6 3
9
5
7
56
43
11
23 8 8
3 29 4
40 87 0
3 31
0 89
6 40
主机端: cuBLAS:

• ...// 准备 A, B, C 以及使用的线程网格、线程块的尺寸
• // 创建句柄
• cublasHandle_t handle;
• cublasCreate(&handle);
• // 调用计算函数
• cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, *B, n, *A, k, &beta, *C, n);
• // 销毁句柄
• cublasDestroy(handle);
• ...// 回收计算结果,顺序可以和销毁句柄交换
Cublas实现矩阵乘法

cuBLAS 辅助函数
• 句柄管理函数cublasCreate( ), cublasDestroy( )
• cublasStatus_t cublasCreate(cublasHandle_t *handle)
• cublasStatus_t cublasDestroy(cublasHandle_t handle)
• 初始化CUBLAS库,并为保存CUBLAS库上下文创建一个句柄。 它在主机和设备上分配硬件资源,并且
在进行任何其他CUBLAS库调用时必须使用它。 CUBLAS库上下文绑定到当前CUDA设备。要在多个设
备上使用该库, 需要为每个设备创建一个CUBLAS句柄。
• 创建句柄的函数 cublasCreate( ) 会返回一个 cublasStatus_t 类型的值,用来判断句柄是否创建成功
• 流管理函数cublasSetStream(), cublasGetStream()
• cublasStatus_t cublasSetStream(cublasHandle_t handle, cudaStream_t streamId)
• cublasStatus_t cublasGetStream(cublasHandle_t handle, cudaStream_t *streamId)
Cublas实现矩阵乘法

• cublasStatus_t cublasIsamax(cublasHandle_t handle, int n, const float *x, int incx, int *result)
• cublasStatus_t cublasIsamin(cublasHandle_t handle, int n, const float *x, int incx, int *result)
• 实现功能: result = max/min( x )
• 参数意义
• Incx:x的存储间隔
Cublas level1函数:标量

• cublasStatus_t cublasSgemv(cublasHandle_t handle, cublasOperation_t trans,
int m, int n, const float *alpha, const float *A, int lda, const float *x, int incx, const float
*beta, float *y, int incy)
• 实现功能: y = alpha * op ( A ) * x + beta * y
• 参数意义
• Lda:A的leading dimension,若转置按行优先,则leading dimension为A的列数
• Incx/incy:x/y的存储间隔
Cublas level2函数:矩阵向量

• cublasStatus_t cublasSgemm(cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,
const float *alpha, const float *A, int lda, const float *B, int ldb,
const float *beta, float*C, int ldc)
• 实现功能: C = alpha * op ( A ) * op ( B ) + beta * C
• 参数意义
• alpha和beta是标量, A B C是以列优先存储的矩阵
• 如果 transa的参数是CUBLAS_OP_N 则op(A) = A ,如果是CUBLAS_OP_T 则op(A)=A的转置
• 如果 transb的参数是CUBLAS_OP_N 则op(B) = B ,如果是CUBLAS_OP_T 则op(B)=B的转置
• Lda/Ldb:A/B的leading dimension,若转置按行优先,则leading dimension为A/B的列数
• Ldc:C的leading dimension,C矩阵一定按列优先,则leading dimension为C的行数
Cublas level3函数:矩阵矩阵

float *d_A, *d_B, *d_C;
unsigned int size_C = ms.wc * ms.hc;
unsigned int mem_size_C = sizeof(float) * size_C;
float *h_CUBLAS = (float *) malloc(mem_size_C);
cudaMalloc((void **) &d_A, mem_size_A);
cudaMalloc((void **) &d_B, mem_size_B);
cudaMemcpy(d_A, h_A, mem_size_A, cudaMemcpyHostToDevice);
cudaMemcpy(d_B, h_B, mem_size_B, cudaMemcpyHostToDevice);
cudaMalloc((void **) &d_C, mem_size_C);
dim3 threads(1,1);
dim3 grid(1,1);
Cublas实现矩阵乘法

//cuBLAS代码
const float alpha = 1.0f;
const float beta  = 0.0f;
int m = A.row, n = B.col, k = A.col;
cublasHandle_t handle;
cublasCreate(&handle);
cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, d_B, n,
d_A, k, &beta, d_C, n);//C=AB->C_T=B_T*A_T
cublasDestroy(handle);
cudaMemcpy(h_CUBLAS, d_C, mem_size_C, cudaMemcpyDeviceToHost);
Cublas实现矩阵乘法

• cublasStatus_t cublasSgemmBatched(cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,
const float *alpha, const float*Aarray[], int lda,
const float *Barray[], int ldb, const float *beta,
float*Carray[], int ldc,
int batchCount)
• 实现功能: C[i] = alpha * op ( A[i] ) * op ( B[i] ) + beta * C[i]
• 参数意义
• Lda/Ldb:A/B的leading dimension,若转置按行优先,则leading dimension为A/B的列数
• Ldc:C的leading dimension,C矩阵一定按列优先,则leading dimension为C的行数
• Batchcount:批处理数量
Cublas实现矩阵乘法

• cublasStatus_t cublasSgemmStridedBatched(cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,
const float *alpha, const float *A, int lda, long long int strideA,
const float  *B, int ldb, long long int  strideB, const float *beta,
float *C, int ldc, long long int strideC,
int batchCount)
• 实现功能: C +i*strideC= alpha * op ( A+i*strideA) * op ( B +i*strideB) + beta * (C +i*strideC)
• 参数意义
• alpha和beta是标量, A B C是以列优先存储的矩阵
• 如果 transa的参数是CUBLAS_OP_N 则op(A) = A ,如果是CUBLAS_OP_T 则op(A)=A的转置
• 如果 transb的参数是CUBLAS_OP_N 则op(B) = B ,如果是CUBLAS_OP_T 则op(B)=B的转置
Cublas实现矩阵乘法

• cublasStatus_t cublasGemmEx(cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,
const void *alpha, const void *A, cudaDataType_t Atype, int lda,
const void *B, cudaDataType_t Btype, int ldb, const void *beta,
void *C, cudaDataType_t Ctype, int ldc, cudaDataType_t computeType,
cublasGemmAlgo_t algo)
• 实现功能: C = alpha * op ( A ) * op ( B ) + beta * C
• 参数意义
• alpha和beta是标量, A B C是以列优先存储的矩阵
• 如果 transa的参数是CUBLAS_OP_N 则op(A) = A ,如果是CUBLAS_OP_T 则op(A)=A的转置
• 如果 transb的参数是CUBLAS_OP_N 则op(B) = B ,如果是CUBLAS_OP_T 则op(B)=B的转置
Cublas实现矩阵乘法

• cublasStatus_t cublasGemmEx(cublasHandle_t handle,
cublasOperation_t transa, cublasOperation_t transb,
int m, int n, int k,
const void *alpha, const void *A, cudaDataType_t Atype, int lda,
const void *B, cudaDataType_t Btype, int ldb, const void *beta,
void *C, cudaDataType_t Ctype, int ldc, cudaDataType_t computeType,
cublasGemmAlgo_t algo)
• 实现功能: C = alpha * op ( A ) * op ( B ) + beta * C
• 参数意义
• alpha和beta是标量, A B C是以列优先存储的矩阵
• 如果 transa的参数是CUBLAS_OP_N 则op(A) = A ,如果是CUBLAS_OP_T 则op(A)=A的转置
• 如果 transb的参数是CUBLAS_OP_N 则op(B) = B ,如果是CUBLAS_OP_T 则op(B)=B的转置
Cublas实现矩阵乘法

(f∗g)(m,n)
= �
kk=0
2
�
h=0
2
ff h, kk gg(mm − h, nn − kk)
https://mlnotebook.github.io/post/CNN1/
卷积、常量内存与cudnn

• NVIDIA cuDNN是用于深度神经网络的GPU加速库。它强调性能、易用性和低内存开销
• NVIDIA cuDNN可以集成到更高级别的机器学习框架中
• 常用神经网络组件
• 常用语前向后向卷积网络
• 前像后向pooling
• 前向后向softmax
• 前向后向神经元激活
• Rectified linear (ReLU)、Hyperbolic tangent (TANH)
• Tensor transformation functions
• LRN, LCN and batch normalization forward and backward
• 头文件 include "cudnn.h“
• 学习网站: https://docs.nvidia.com/deeplearning/cudnn/
Cudnn实现卷积神经网络

创建cuDNN句柄
• cudnnStatus_t cudnnCreate(cudnnHandle_t *handle)
以Host方式调用在Device上运行的函数
• 比如卷积运算:cudnnConvolutionForward等
释放cuDNN句柄
• cudnnStatus_t cudnnDestroy(cudnnHandle_t handle)
将CUDA流设置&返回成cudnn句柄
• cudnnStatus_t cudnnSetStream( cudnnHandle_t handle, cudaStream_t streamId)
• cudnnStatus_t cudnnGetStream( cudnnHandle_t handle, cudaStream_t *streamId)
Cudnn实现卷积神经网络

#include <iostream>
#include <cudnn.h>
int main(int argc, const char **argv){
cudnnStatus_t cudnn_re;
cudnnHandle_t h_cudnn;
cudnn_re = cudnnCreate(&h_cudnn);
if(cudnn_re != CUDNN_STATUS_SUCCESS){
std::cout << "创建cuDNN上下文失败!" << std::endl;
}
// =========================================cudnn操作
// 释放cuDNN
cudnnDestroy(h_cudnn);
}
Cudnn实现卷积神经网络

cudnnStatus_t cudnnConvolutionForward(
cudnnHandle_t handle,
const void                         *alpha,
const cudnnTensorDescriptor_t xDesc,
const void                         *x,
const cudnnFilterDescriptor_t wDesc,
const void                         *w,
const cudnnConvolutionDescriptor_t convDesc,
cudnnConvolutionFwdAlgo_t algo,
void                               *workSpace,
size_t workSpaceSizeInBytes,
const void                         *beta,
const cudnnTensorDescriptor_t yDesc,
void                               *y)
Cudnn实现卷积神经网络

void cudnn_conv(){
cudnnStatus_t status; cudnnHandle_t h_cudnn; cudnnCreate(&h_cudnn);
cudnnTensorDescriptor_t ts_in, ts_out; // 1. 定义一个张量对象
status = cudnnCreateTensorDescriptor(&ts_in); // 2. 创建输入张量
if(CUDNN_STATUS_SUCCESS == status){ std::cout << “创建输入张量成功!” << std::endl; }
status = cudnnSetTensor4dDescriptor(// 3. 设置输入张量数据
ts_in,                            // 张量对象
CUDNN_TENSOR_NHWC,                // 张量的数据布局
CUDNN_DATA_FLOAT,                 // 张量的数据类型
1,                                // 图像数量
3,                                // 图像通道
1080,                             // 图像高度
1920                              // 图像宽度);
if(CUDNN_STATUS_SUCCESS == status) std::cout << "创建输出张量成功!" << std::endl;
Cudnn实现卷积神经网络

cudnnCreateTensorDescriptor(&ts_out); // 设置输出张量
status = cudnnSetTensor4dDescriptor(ts_out, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, 1, 3, 1080,
1920);
cudnnFilterDescriptor_t kernel;
cudnnCreateFilterDescriptor(&kernel); // 创建卷积核
status = cudnnSetFilter4dDescriptor(kernel, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, 3, 3, 3, 3);
cudnnConvolutionDescriptor_t conv; // 创建卷积
status = cudnnCreateConvolutionDescriptor(&conv); // 设置卷积
status = cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
CUDNN_DATA_FLOAT);
cudnnConvolutionFwdAlgo_t algo;
status = cudnnGetConvolutionForwardAlgorithm(h_cudnn, ts_in, kernel, conv, ts_out,
CUDNN_CONVOLUTION_FWD_PREFER_FASTEST, 0, &algo); // 设置算法
Cudnn实现卷积神经网络

cudnnCreateTensorDescriptor(&ts_out); // 设置输出张量
status = cudnnSetTensor4dDescriptor(ts_out, CUDNN_TENSOR_NHWC, CUDNN_DATA_FLOAT, 1, 3, 1080,
1920);
cudnnFilterDescriptor_t kernel;
cudnnCreateFilterDescriptor(&kernel); // 创建卷积核
status = cudnnSetFilter4dDescriptor(kernel, CUDNN_DATA_FLOAT, CUDNN_TENSOR_NHWC, 3, 3, 3, 3);
cudnnConvolutionDescriptor_t conv; // 创建卷积
status = cudnnCreateConvolutionDescriptor(&conv); // 设置卷积
status = cudnnSetConvolution2dDescriptor(conv, 1, 1, 1, 1, 1, 1, CUDNN_CROSS_CORRELATION,
CUDNN_DATA_FLOAT);
cudnnConvolutionFwdAlgo_t algo;
status = cudnnGetConvolutionForwardAlgorithm(h_cudnn, ts_in, kernel, conv, ts_out,
CUDNN_CONVOLUTION_FWD_PREFER_FASTEST, 0, &algo); // 设置算法
Cudnn实现卷积神经网络

size_t workspace_size = 0;
status = cudnnGetConvolutionForwardWorkspaceSize(h_cudnn, ts_in, kernel, conv, ts_out, algo,
&workspace_size);
void * workspace;
cudaMalloc(&workspace, workspace_size);
float alpha = 1.0f; float beta  = -100.0f;
status =  cudnnConvolutionForward(// 卷积执行
h_cudnn, &alpha, ts_in,
img_gpu,                      // 输入
kernel,
kernel_gpu,                      // 核
conv, algo, workspace, workspace_size, &beta,
ts_out, conv_gpu // 输出
);
cudnnDestroy(h_cudnn);
}
Cudnn实现卷积神经网络

cudnnStatus_t cudnnRNNForward(
cudnnHandle_t handle, cudnnRNNDescriptor_t rnnDesc, cudnnForwardMode_t fwdMode,
const int32_t devSeqLengths[],
cudnnRNNDataDescriptor_t xDesc, const void *x,
cudnnRNNDataDescriptor_t yDesc, void *y,
cudnnTensorDescriptor_t hDesc,
const void *hx, void *hy,
cudnnTensorDescriptor_t cDesc,
const void *cx, void *cy,
size_t weightSpaceSize, const void *weightSpace, size_t workSpaceSize, void *workSpace,
size_t reserveSpaceSize, void *reserveSpace);
Cudnn实现递归神经网络

Softmax
cudnnStatus_t cudnnActivationForward( cudnnHandle_t handle, cudnnActivationDescriptor_t
activationDesc, const void *alpha, const cudnnTensorDescriptor_t xDesc, const void *x,
const void *beta, const cudnnTensorDescriptor_t yDesc, void *y)
Batchnorm
cudnnStatus_t cudnnBatchNormalizationForwardInference( cudnnHandle_t handle,
cudnnBatchNormMode_t mode, const void *alpha, const void *beta, const
cudnnTensorDescriptor_t xDesc, const void *x, const cudnnTensorDescriptor_t yDesc, void
*y, const cudnnTensorDescriptor_t bnScaleBiasMeanVarDesc, const void *bnScale, const
void *bnBias, const void *estimatedMean, const void *estimatedVariance, double epsilon)
Cudnn实现不同激活函数

28
理论部分
进一步认识GPU并行原理
技能部分
Cublas常用函数
Cudnn常用函数
课程目标

感谢聆听
Thanks for Listening

## 推荐学习资源

- [NVIDIA CUDA 文档](https://docs.nvidia.com/cuda/)
- [Triton 官方文档](https://triton-lang.org/)

## 关联技能点

→ `simd`、`jetson`、`dist-train`、`tensorflow`、`pytorch`、`llm-system`

