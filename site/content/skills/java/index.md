+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Java"
skill_id = "java"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Java 与 JVM 生态：字节码与 JIT、GC 与内存模型、并发、Spring 企业开发及大数据栈。"
math = false
+++

# Java

> **等级**：进阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`java`

## 技能概述

Java 的核心不只是语言语法，而是 JVM 生态：源码编译成字节码，由 JVM 解释/JIT 执行，并通过自动内存管理、成熟并发库和企业框架支撑大规模后端与大数据系统。它适合长生命周期服务、企业平台和批处理/流式计算，但需要理解 GC、内存模型与类加载机制才能稳定调优。

主线是：**语言与字节码 → JVM 运行时 → 内存与 GC → 并发 → 框架与大数据生态**。

```mermaid
flowchart LR
    SRC[Java 源码] --> BYTE[字节码 class]
    BYTE --> CL[类加载/验证/初始化]
    CL --> JVM[JVM 运行时]
    JVM --> JIT[JIT 编译]
    JVM --> GC[堆与垃圾回收]
    JVM --> THREAD[线程与内存模型]
    JVM --> APP[Spring / Flink / Spark]
```

## 语言与运行时基础

- **类型与泛型**：静态强类型，泛型通过类型擦除实现；集合 API 庞大。
- **异常**：受检异常与非受检异常的边界影响 API 设计。
- **集合框架**：List/Set/Map 实现与复杂度差异直接影响性能。
- **字节码**：class 文件是跨语言 JVM 生态的公共中间层，Kotlin/Scala/Groovy 都编译到 JVM。
- **类加载**：双亲委派、命名空间、热部署与容器隔离都依赖类加载器模型。
- **模块系统**：JPMS 提供更强封装，但迁移成本较高。

## JVM 内存与 GC

常见运行时数据区：

| 区域 | 内容 | 问题 |
| --- | --- | --- |
| 堆 | 对象实例 | GC 压力、泄漏 |
| 方法区/元空间 | 类元数据、常量池 | 类加载泄漏 |
| 栈 | 局部变量、调用帧 | StackOverflow |
| 程序计数器 | 当前指令位置 | 线程私有 |
| 本地内存 | Direct Buffer、JNI | 堆外泄漏 |

GC 演进：

- Serial/Parallel：简单吞吐型；
- CMS：低停顿但已淘汰；
- G1：面向大堆、可预测停顿；
- ZGC/Shenandoah：并发整理，低延迟大堆。

调优重点不是盲目调参，而是先看对象分配速率、存活集大小、晋升情况和停顿分布。

## 并发模型

Java 并发能力强大也更易误用：

- `Thread`、`ExecutorService`、线程池；
- `synchronized`、ReentrantLock、StampedLock；
- `volatile` 保证可见性但不保证复合操作原子性；
- JMM（Java Memory Model）定义 happens-before 关系；
- CAS/Atomic、LongAdder；
- CompletableFuture、虚拟线程（Loom）；
- ThreadLocal 与内存泄漏风险。

常见问题：死锁、活锁、可见性错误、线程池耗尽、上下文切换过多、伪共享。

## 企业生态

| 领域 | 技术 | 说明 |
| --- | --- | --- |
| Web 服务 | Spring Boot / Spring MVC / WebFlux | 主流企业应用框架 |
| 持久层 | JDBC / MyBatis / JPA | ORM 与 SQL 控制力权衡 |
| 微服务 | Spring Cloud / gRPC | 注册、配置、网关、调用 |
| 构建 | Maven / Gradle | 依赖管理与构建生命周期 |
| 测试 | JUnit / Mockito | 单元与集成测试 |
| 可观测 | Micrometer / Actuator |  metrics、 health、 tracing |

## 大数据生态

Java/JVM 在大数据基础设施中仍占重要位置：

- Hadoop：HDFS 与 MapReduce；
- Spark：JVM 上的内存计算，Scala API 常见；
- Flink：流批一体，状态化计算与事件时间；
- Kafka：JVM 生态中的高吞吐消息系统；
 Hive/HBase：SQL 与列式存储。

使用这类系统时，需要理解序列化、 JVM GC、对象分配和网络/shuffle 开销，不能只调 SQL。

## 性能排查

常用路径：

1. 明确症状：吞吐低、P99 高、OOM、死锁还是 CPU 高；
2. 采集证据：GC 日志、jstack、jmap/heap dump、async-profiler、JFR；
3. 区分瓶颈：CPU、内存、锁、IO、外部依赖；
4. 小步验证：一次只改一个参数；
5. 回归压测：看吞吐、P95/P99、GC pause 与错误率。

典型误判：把数据库慢查询当作 JVM 问题；把 GC 停顿当作网络抖动；把线程池加大当作万能解法。

## 面试追问链

1. **Q**：Java 为什么需要 JVM 而不是直接编译成机器码？
   **A**：JVM 提供跨平台字节码、自动内存管理、JIT、安全沙箱与成熟运行时服务，代价是启动、内存和调优复杂度。

2. **Q**：volatile 能保证线程安全吗？
   **A**：它保证可见性和一定有序性，但不保证复合操作原子性。比如 `count++` 仍需 AtomicInteger 或锁。

3. **Q**：G1 和 ZGC 如何取舍？
   **A**：G1 是通用大堆选择，吞吐与停顿较均衡；ZGC 更偏低延迟大堆，但环境和版本要求更高。最终要基于实际 GC 日志和 SLA 选择。

4. **Q**：为什么线程池不是越大越好？
   **A**：线程过多会增加上下文切换、内存占用和锁竞争，还可能压垮下游依赖。应按 CPU/IO 密集度、队列策略和外部容量设置。

5. **Q**：Java 在大数据栈为什么仍然常见？
   **A**：Hadoop/Spark/Flink/Kafka 等基础设施长期建立在 JVM 上，生态成熟、类型稳定、库丰富；但性能调优必须理解 JVM 内存与 GC。

## 推荐学习资源

- [Oracle Java 官方文档](https://docs.oracle.com/en/java/)
- [JVM 规范](https://docs.oracle.com/javase/specs/jvms/se21/html/)
- [Spring Boot 官方文档](https://docs.spring.io/spring-boot/docs/current/reference/html/)
- [Apache Flink 文档](https://nightlies.apache.org/flink/flink-docs-stable/)
- [Java Concurrency in Practice 相关资源](https://jcip.net/)

## 关联技能点

`docker`（容器化）、`k8s`（容器编排）、`linux`（系统基础）、`git`（版本控制）、`tracing`（追踪）、`data-pipeline`（数据管线）、`latency-tuning`（延迟优化）。
