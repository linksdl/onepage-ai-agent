+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "NodeJs"
skill_id = "nodejs"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Node.js：事件循环与异步 I/O、libuv 与微任务宏任务、npm 生态、流式与服务端工程，含事件循环阶段、对比表、代码与面试追问链。"
math = false
+++

# nodejs

> **等级**：高阶 ｜ **子领域**：编程语言 ｜ **技能 ID**：`nodejs`

## 技能概述

Node.js 是基于 V8 + libuv 的 JavaScript 运行时，核心特征是单线程事件循环 + 非阻塞 I/O，擅长高并发 I/O 密集型服务。理解事件循环（宏任务/微任务阶段）、异步编程模型（callback/promise/async-await）与 npm 生态，是 Node 服务端工程的基础。

```mermaid
flowchart TD
    A[调用栈空] --> B[微任务队列<br/>Promise.then]
    B --> C[事件循环阶段]
    C --> C1[timers]
    C --> C2[pending callbacks]
    C --> C3[poll: I/O]
    C --> C4[check: setImmediate]
    C --> C5[close callbacks]
    C1 & C2 & C3 & C4 & C5 --> B
```

## 事件循环

Node 事件循环分阶段：timers（setTimeout/setInterval）→ pending callbacks → poll（I/O 回调）→ check（setImmediate）→ close callbacks。每个阶段之间清空微任务队列（Promise.then、process.nextTick）。关键点：

- `process.nextTick` 优先级高于 Promise 微任务。
- `setTimeout(0)` vs `setImmediate`：执行顺序取决于调用上下文。
- CPU 密集任务会阻塞事件循环——需 worker_threads 或拆分成异步。

## 异步模型演进

| 方式 | 特点 | 问题 |
|---|---|---|
| Callback | 最基础 | 回调地狱 |
| Promise | 链式、可组合 | 仍需 then 链 |
| async/await | 同步写法 | 错误处理需 try/catch |
| Stream | 流式处理大数据 | 背压管理 |

## npm 与工程化

- npm/yarn/pnpm 包管理，`package.json` 管依赖与脚本。
- 服务端框架：Express/Koa/Fastify；类型安全用 TypeScript。
- 工程要点：日志、错误处理、配置管理、进程守护（PM2）、容器化。

## 代码：事件循环顺序验证

```javascript
console.log('start');
setTimeout(() => console.log('timeout'), 0);
Promise.resolve().then(() => console.log('promise'));
process.nextTick(() => console.log('nextTick'));
setImmediate(() => console.log('immediate'));
console.log('end');
// 典型输出: start, end, nextTick, promise, timeout, immediate
```

## 面试追问链

- **Q：Node.js 为什么适合 I/O 密集场景？** → 单线程事件循环 + 非阻塞 I/O，用少量线程处理大量并发连接，避免线程切换开销。
- **Q：微任务和宏任务的执行顺序？** → 同步代码 → nextTick → Promise 微任务 → 事件循环各阶段宏任务；微任务在每个阶段间清空。
- **Q：为什么 CPU 密集任务是 Node 的短板？** → 单线程被 CPU 计算占满时事件循环阻塞，无法响应其他请求；用 worker_threads/集群拆分。
- **Q：Stream 的背压是什么？** → 生产速度快于消费速度时数据堆积；通过 backpressure 机制（pause/resume、pipe）协调，避免内存暴涨。
- **Q：CommonJS 和 ESM 区别？** → CommonJS 用 require/module.exports（同步、运行时加载），ESM 用 import/export（静态、编译时解析、支持 tree-shaking）。

## 推荐学习资源

- [Node.js 官方文档：事件循环](https://nodejs.org/en/learn/asynchronous-work/event-loop-timers-and-nexttick)
- [npm 官方文档](https://docs.npmjs.com/)
- [Node.js 设计模式](https://www.packtpub.com/)

## 关联技能点

→ `python`、`java`、`cpp`、`rust`、`js-ts`

