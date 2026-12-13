+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "可观测性"
skill_id = "observability"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "可观测性：OpenTelemetry、指标/日志/追踪三大支柱、指令级关联（task_id/command_id/世界版本）、关键时间点记录、五类故障来源区分，含架构、对比表与面试追问链。"
math = false
+++

# observability

> **等级**：高阶 ｜ **子领域**：工程与部署 ｜ **技能 ID**：`observability`

## 技能概述

可观测性（Observability）让系统"internal state 可由外部输出推断"，三大支柱：**指标（Metrics）、日志（Logs）、追踪（Traces）**。在复杂系统（尤其机器人/Agent 系统）里，光看日志不够，需要把一次请求的完整调用链串起来、带上下文关联（task_id/command_id/世界版本）、记录关键时间点，才能定位故障根因。

```mermaid
flowchart TD
    A[请求/指令] --> B[分配 task_id/command_id]
    B --> C[埋点: OpenTelemetry]
    C --> D[指标: 延迟/错误率/吞吐]
    C --> E[日志: 结构化事件]
    C --> F[追踪: span 调用链]
    D & E & F --> G[关联: trace_id + 世界版本]
    G --> H[关键时间点记录]
    H --> I[故障定位: 五类来源]
```

## 三大支柱

| 支柱 | 数据形态 | 回答的问题 | 工具 |
|---|---|---|---|
| 指标 | 时间序列数值 | "有多少/多快/多少错" | Prometheus/Grafana |
| 日志 | 结构化事件 | "发生了什么" | ELK/Loki |
| 追踪 | span 调用链 | "请求经过哪些环节" | Jaeger/Zipkin |

OpenTelemetry 统一三者的采集与导出，避免重复埋点。

## 指令级关联与时间点

复杂系统要能回答"这条指令为什么失败"：
- **关联 ID**：每个 task_id/command_id 贯穿全链路，日志/指标/追踪都带它。
- **世界版本**：记录决策时的环境/世界状态版本，便于复现。
- **关键时间点**：指令下发、规划完成、动作执行、异常发生的精确时间戳，用于时延归因。

## 五类故障来源

1. 数据问题（输入异常/漂移）
2. 模型问题（推理错误/性能衰减）
3. 系统问题（超时/资源不足）
4. 执行问题（ actuator 故障/接触异常）
5. 环境问题（场景变化/外部干扰）

区分这五类是定位的根基——把"模型不行"和"数据没到"混为一谈会导致错误修复方向。

## 代码：带关联 ID 的结构化日志骨架

```python
import logging, time
from contextvars import ContextVar
trace_id = ContextVar('trace_id', default='')

def log_event(event, **fields):
    logging.info({'trace_id': trace_id.get(),
                  'ts': time.time(),
                  'event': event, **fields})

def handle_command(cmd):
    token = trace_id.set(cmd['command_id'])
    t0 = time.time()
    try:
        result = execute(cmd)
        log_event('command_done', latency=time.time()-t0,
                  world_version=cmd.get('world_version'))
        return result
    except Exception as e:
        log_event('command_failed', error=str(e))
        raise
    finally:
        trace_id.reset(token)
```

## 面试追问链

- **Q：可观测性和日志的区别？** → 日志只是记录事件；可观测性强调能从外部输出推断系统内部状态，靠指标/日志/追踪三位一体 + 上下文关联。
- **Q：为什么需要 trace_id 贯穿全链路？** → 分布式/异步系统里一次请求跨多个服务，没有统一 ID 就无法把散落日志拼成完整调用链。
- **Q：为什么要记录"世界版本"？** → 决策依赖当时的环境状态，记录版本才能事后复现"当时为什么这么决策"。
- **Q：指标/日志/追踪怎么配合？** → 指标发现异常（错误率升高）、追踪定位到具体环节、日志看该环节的详细上下文。
- **Q：为什么要区分五类故障来源？** → 不同来源对应不同修复策略；混在一起会导致盲目调模型而忽略真正的数据或系统问题。

## 推荐学习资源

- [OpenTelemetry 官方文档](https://opentelemetry.io/docs/)
- [Google SRE Book：监控与告警](https://sre.google/sre-book/monitoring-distributed-systems/)
- [Prometheus 官方文档](https://prometheus.io/docs/)

## 关联技能点

→ `tracing`、`model-monitor`、`mlops`、`rt-loop`、`agent-eval`

