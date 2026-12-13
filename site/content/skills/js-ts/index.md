+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "JavaScript/TypeScript"
skill_id = "js-ts"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "JavaScript/TypeScript：Node.js 生态、Web 交互与可视化、Agent 前端与工具链，含代码与面试追问链。"
math = false
+++

# JavaScript / TypeScript

> **等级**：基础 ｜ **子领域**：编程语言 ｜ **技能 ID**：`js-ts`

## 技能概述

JavaScript/TypeScript 是 Web 与 Node 生态的通用语言。对 AI 工程师而言，它主要用在三处：**做 Web demo/可视化**（把模型算法展示成人人可交互的页面）、**Agent 前端**（聊天界面、工具调用可视化）、以及**Node 工具链**（脚本、API 服务）。TypeScript 在 JS 上加静态类型，大型项目更稳。

主线：**JS 基础 → TypeScript 类型 → Node 生态 → 前端框架 → AI 场景应用**。

```mermaid
flowchart TD
    A[JavaScript] --> B[语言核心<br/>异步/Promise/事件循环]
    A --> C[TypeScript<br/>静态类型/泛型]
    B & C --> D[Node.js<br/>npm/ESM/服务端]
    C --> E[前端框架<br/>React/Vue]
    D --> F[AI 应用]
    E --> F
    F --> F1[Web demo/可视化]
    F --> F2[Agent 前端 chat UI]
    F --> F3[Node 工具/API]
```

## 语言核心

- **异步编程**：回调 → Promise → async/await，事件循环（event loop）与宏/微任务队列是理解执行顺序的关键；
- **模块**：ES Modules（import/export）、CommonJS（require）；
- **类型**：JS 动态类型，TS 提供静态类型、接口、泛型、类型推导，编译期查错。

## TypeScript 要点

类型标注、interface/type、联合/交叉类型、泛型、可选链 `?.`、类型守卫。TS 编译成 JS 运行，配 `tsconfig.json`。对 AI 工程师，TS 让 API 数据结构、配置更可靠，大型前端项目必备。

## Node 与前端生态

- **Node.js**：服务端 JS 运行时，npm/yarn/pnpm 包管理，`package.json` 管依赖与脚本；
- **前端框架**：React（组件化、hooks、状态管理）、Vue（响应式）、防抖节流、fetch/Axios 调 API；
- **可视化**：ECharts/D3/Three.js 做图表与 3D 展示；
- **全栈**：Next.js/NestJS。

## AI 场景应用

- **Web demo**：Gradio/Streamlit（Python）之外，用 React + 后端 API 做定制 demo 展示模型；
- **Agent 前端**：聊天界面（消息流、Markdown/代码高亮渲染、工具调用展示）、SSE/WebSocket 流式输出；
- **Node 工具**：调用 LLM API 的脚本、MCP server（很多用 TS 写）、前端埋点。

```typescript
// TS 示例：调用 LLM API 的流式请求
async function chat(prompt: string): Promise<void> {
  const res = await fetch("/api/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt }),
  });
  const reader = res.body!.getReader();      // 流式读取（SSE）
  const decoder = new TextDecoder();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    process.stdout?.write?.(decoder.decode(value)); // 浏览器里更新 UI
  }
}
```

## 面试追问链

- **Q：JS 事件循环？** → 同步任务→微任务(Promise)→宏任务(setTimeout)循环，理解异步执行顺序。
- **Q：Promise/async-await 解决什么？** → 异步代码的同步化写法，避免回调地狱、统一错误处理。
- **Q：TS 相比 JS 的价值？** → 静态类型编译期查错、更好的 IDE 提示、大型项目可维护性。
- **Q：为什么 AI 项目要懂 JS/TS？** → 做 Web demo、Agent 前端、可视化、Node 工具链（MCP server）。
- **Q：React 的核心思想？** → 组件化 + 声明式 UI + 状态驱动，hooks 管理状态与副作用。
- **Q：SSE 和 WebSocket 区别？** → SSE 单向服务端推流（适合 LLM 流式输出），WebSocket 双向通信。
- **Q：npm 依赖版本怎么管？** → package.json 语义化版本（^~）、lock 文件锁版本、pnpm 省空间。
- **Q：前端怎么调后端模型？** → fetch/Axios 发 HTTP 请求，流式用 SSE/WebSocket 逐 token 渲染。

## 推荐学习资源

- [MDN Web Docs](https://developer.mozilla.org/)
- [TypeScript 官方文档](https://www.typescriptlang.org/docs/)
- [React 文档](https://react.dev/)

## 关联技能点

→ `python`（后端主力对比）、`cpp-perf`（性能对比）、`agent-lowcode`（低代码前端）、`mcp`（TS 工具）、`llm-system`（API 服务）
