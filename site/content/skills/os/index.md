+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "操作系统"
skill_id = "os"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "操作系统：进程与线程、调度、虚拟内存、进程间通信与同步，以及死锁的四个必要条件。"
math = false
+++

# 操作系统

> **等级**：基础 ｜ **子领域**：计算机基础 ｜ **技能 ID**：`os`

## 概念

操作系统管理计算机的处理器、内存、外设等硬件资源，并为程序提供运行环境。它主要做四件事：进程调度、内存管理、文件系统管理、设备管理，并通过系统调用向程序提供接口。

## 进程与线程

- **进程**是资源分配的基本单位，拥有独立的虚拟地址空间、文件描述符等。
- **线程**是处理器调度的基本单位，同一进程内的线程共享地址空间和文件，各自有栈和寄存器。

进程切换要切换页表并刷新缓存，开销大；线程切换在同一个地址空间内进行，开销小。线程之间共享数据，因此需要同步机制来避免竞态。

```mermaid
flowchart TB
    R[运行队列中的多个线程] --> S{调度器}
    S -- 时间片用完或被抢占 --> W[就绪]
    S -- 等待 I/O 或锁 --> B[阻塞]
    W --> R
    B -- 等待的事件发生 --> W
```

## 虚拟内存

每个进程看到的是一段连续的虚拟地址空间，由内存管理单元通过页表把它翻译成物理地址。

| 机制 | 作用 |
|---|---|
| 分页 | 把虚拟地址和物理地址切成固定大小的页，按页映射 |
| 多级页表 | 页表太大时分级存储，只为用到的区域建表 |
| TLB | 缓存最近的地址翻译结果，避免每次都查页表 |
| 缺页中断 | 访问的页不在内存时，由操作系统从磁盘调入 |
| 写时复制 | 父子进程先共享物理页，任一方写入时才复制 |

## 进程间通信与同步

| 方式 | 特点 |
|---|---|
| 管道 | 父子或有亲缘关系的进程间单向字节流 |
| 共享内存 | 最快，由程序自己用信号量做好同步 |
| 套接字 | 可跨机器，双向通信 |
| 信号 | 通知进程某个事件发生 |

常用同步原语有互斥锁、读写锁、信号量和条件变量。

**死锁**同时满足四个条件：互斥、占有并等待、不可抢占、循环等待。破坏其中任意一个条件即可预防，例如让所有线程按相同顺序申请锁，破坏循环等待。

## 代码：多进程与多线程的选择

```python
import time
from multiprocessing import Pool
from concurrent.futures import ThreadPoolExecutor

def cpu_work(n):
    return sum(i * i for i in range(n))

if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:          # 计算密集：线程受解释器锁限制
        t = time.perf_counter()
        list(ex.map(cpu_work, [10_000_000] * 4))
        print(f"线程池 {time.perf_counter() - t:.2f}s")

    with Pool(4) as pool:                       # 计算密集：多进程可利用多核
        t = time.perf_counter()
        pool.map(cpu_work, [10_000_000] * 4)
        print(f"进程池 {time.perf_counter() - t:.2f}s")
```

计算密集型任务适合多进程，等待密集型任务（如网络请求）适合多线程。

## 参考来源

- [Operating Systems: Three Easy Pieces（OSTEP）](https://pages.cs.wisc.edu/~remzi/OSTEP/)
- [Python 官方文档 multiprocessing](https://docs.python.org/3/library/multiprocessing.html)
