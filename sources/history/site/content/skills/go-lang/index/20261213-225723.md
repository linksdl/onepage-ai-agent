+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Go"
skill_id = "go-lang"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "Go 语言：goroutine/channel 并发模型、context 取消、sync 原语与云原生推理服务实践，含对比表与面试追问链。"
math = false
+++

# Go

> **等级**：进阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`go-lang`

## 技能概述

Go 以**轻量并发（goroutine）+ 通道（channel）+ 简洁工程化**著称，是云原生基础设施（Docker、Kubernetes、etcd）和高性能网络服务的首选语言之一。在 AI 工程里，Go 常用于**推理服务的网关/编排层**：模型网关、请求路由、批处理调度、流式响应转发——利用它高并发、低延迟、单二进制部署的优势。核心要掌握 CSP 并发模型、`context` 取消传播、`sync` 原语、以及 goroutine 泄漏与竞态的排查。

主线：**并发模型 → channel 与 select → context → sync 原语 → 工程实践（推理服务）**。

```mermaid
flowchart TD
    A[Inference Request] --> B[HTTP Handler goroutine]
    B --> C[context 超时/取消]
    C --> D[channel 传递任务]
    D --> E[Worker Pool<br/>调用推理后端]
    E --> F[结果 channel]
    F --> G[流式/JSON 响应]
    C -.取消.-> E
    B & E --> H[sync.WaitGroup/Mutex<br/>共享状态]
```

## goroutine 与 channel

- **goroutine**：用户态轻量线程，初始栈仅几 KB，由 Go runtime 调度（GMP 模型）到 OS 线程，创建/切换成本远低于系统线程；
- **channel**：类型安全的通信管道，遵循 CSP（Communicating Sequential Processes）——"不要通过共享内存通信，而要通过通信共享内存"；
  - 无缓冲 channel：发送接收同步阻塞（ rendezvous ）；
  - 有缓冲 channel：容量满才阻塞，可作队列；
  - `close(channel)` 后接收端用 `v, ok := <-ch` 判断是否关闭；
- **select**：同时等待多个 channel 操作，`case <-ctx.Done()` 常用于取消；
- **方向性**：`chan<- T`（只发）/ `<-chan T`（只收）能在编译期约束误用。

## context：取消与超时

`context.Context` 是 Go 并发控制的基石，用于传递**取消信号、 deadline、request-scoped 值**。

```go
ctx, cancel := context.WithTimeout(r.Context(), 5*time.Second)
defer cancel()
select {
case res := <-resultCh:
    handle(res)
case <-ctx.Done():
    // 超时或客户端断开，停止下游推理调用
    return ctx.Err()
}
```

- 所有可能阻塞的操作（HTTP 请求、DB 查询、channel 等待）都应响应 `ctx.Done()`；
- **goroutine 泄漏**常因忘记 `cancel()` 或等待一个永不关闭的 channel——用 `defer cancel()` 保证释放。

## sync 原语对比

| 原语 | 用途 | 注意 |
| --- | --- | --- |
| `sync.Mutex` / `RWMutex` | 保护共享状态 | 读多写多用 RWMutex；临界区尽量小 |
| `sync.WaitGroup` | 等待一组 goroutine 结束 | `Add` 在启动前，`Done` 用 defer |
| `sync.Once` | 单次初始化 | 线程安全 lazy init |
| `sync.Pool` | 复用临时对象 | 减轻 GC 压力，对象可能随时被回收 |
| `atomic` | 无锁计数器/标志 | 简单场景比 Mutex 快 |
| channel | goroutine 间通信/同步 | 表达"数据流"比显式锁更清晰 |

**竞态检测**：`go test -race` / `go run -race` 用 ThreadSanitizer 找数据竞争，是并发代码必备检查。

## 云原生推理服务实践

- **高并发网关**：一个请求一个 goroutine，用 worker pool 限制并发打后端（GPU 推理）的数量，避免打爆显存（见 `latency-tuning`）；
- **超时与熔断**：`context` 超时 + 断路器（如 `sony/gobreaker`），下游慢时不拖垮整体；
- **流式响应**：SSE / WebSocket 逐 token 转发（对应 LLM 的 decode 阶段），channel 天然适合串联；
- **部署**：静态编译单二进制 + Docker 多阶段构建，配合 K8s HPA 按 QPS 扩缩容（见 `k8s`）；
- **可观测性**：`pprof` 做 CPU/内存/goroutine 剖析，`net/http/pprof` 一行接入，配合 Prometheus 指标（见 `observability`）。

## 面试追问链

1. **Q**：goroutine 和线程的区别？
   **A**：goroutine 是 Go runtime 调度的用户态协程，栈可动态伸缩（初始几 KB），创建切换成本低；OS 线程由内核调度、栈固定较大、切换需陷入内核。GMP 模型把大量 goroutine 复用到少量 OS 线程上。
2. **Q**：无缓冲和有缓冲 channel 的区别？
   **A**：无缓冲要求收发同时就绪（同步），有缓冲在容量未满时发送不阻塞（异步队列）。无缓冲保证"消息已被接收"，有缓冲解耦收发但可能积压。
3. **Q**：什么是 goroutine 泄漏，如何避免？
   **A**：goroutine 永久阻塞（等一个没人发的 channel、下游不返回且无超时）且不退出，堆积耗尽资源。避免：`context` 超时、用 `select` 监听 `ctx.Done()`、`defer cancel()`、确保 channel 被关闭。
4. **Q**：什么时候用 Mutex，什么时候用 channel？
   **A**：保护一小块共享状态用 Mutex 更直接；表达 goroutine 间的数据流/任务队列、需要同步与解耦时用 channel 更符合 Go 习惯。
5. **Q**：`sync.Pool` 为什么能减轻 GC？
   **A**：复用临时对象减少分配次数，从而降低 GC 频率；但 Pool 中的对象可能被 GC 清掉，不能依赖它保存状态。

## 推荐学习资源

- [Go 官方Tour](https://go.dev/tour/)
- [Effective Go](https://go.dev/doc/effective_go)
- [Go Concurrency Patterns (Rob Pike)](https://go.dev/blog/pipelines)
- [Go 并发实战：《Concurrency in Go》](https://www.oreilly.com/library/view/concurrency-in-go/9781491941294/)

## 关联技能点

→ `k8s`、`llm-system`、`latency-tuning`、`observability`、`cpp-perf`、`agent-lowcode`

