+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "量产落地能力"
skill_id = "production"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "生产级系统：算力预算、容量规划、失效模式分析（FMEA）、安全冗余与降级、SLA 保障，含方法论、对比表与面试追问链。"
math = false
+++

# production

> **等级**：资深 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`production`

## 技能概述

生产级系统（Production）关注"能不能稳定可靠地长期运行"：算力预算与容量规划、失效模式分析（FMEA）、冗余与降级设计、SLA 保障。它把实验室里能跑的系统变成能扛住真实流量、故障、成本约束的系统。核心思维：**假设一切都会失败，提前设计兜底**。

```mermaid
flowchart TD
    A[系统上线] --> B[算力/容量规划]
    A --> C[失效模式分析 FMEA]
    C --> D[冗余设计<br/>主备/多副本]
    C --> E[降级策略<br/>功能裁剪]
    D & E --> F[监控 + 告警]
    F --> G[故障恢复]
    G --> H[SLA 保障]
```

## 算力预算与容量规划

- 估算 QPS × 单次成本 → 算力需求；考虑峰值冗余（如 2-3 倍）。
- GPU 推理场景：显存、吞吐、并发、批大小的权衡；成本与延迟的平衡。
- 预留增长空间与降本手段（缓存、分级路由、量化）。

## 失效模式分析（FMEA）

对每个组件问：怎么失败？影响多大？多常见？可检测吗？按 **严重度 × 发生概率 × 可检测性** 排序风险，优先处理高风险项。

| 策略 | 做法 | 目的 |
|---|---|---|
| 冗余 | 主备/多副本/多可用区 | 消除单点故障 |
| 降级 | 关非核心功能、简化模型 | 保核心可用 |
| 熔断 | 下游故障时快速失败 | 防雪崩 |
| 限流 | 控制请求速率 | 保护系统 |

## 安全冗余

关键系统需冗余设计：双电源、多传感器、异构备份。自动驾驶/机器人还有功能安全（ISO 26262）与失效-安全（fail-safe）设计——故障时进入安全状态。

## 代码：降级策略骨架

```python
def serve_with_fallback(request):
    try:
        return primary_model(request)        # 主模型
    except TimeoutError:
        return fallback_model(request)       # 降级到快模型
    except Exception:
        return cached_or_default(request)    # 兜底缓存/默认值
```

## 面试追问链

- **Q：什么是 FMEA？** → 失效模式与影响分析，系统性地枚举每个组件如何失败、影响与概率，按风险优先级处理。
- **Q：冗余和降级的区别？** → 冗余是准备备份（故障切换），降级是裁剪功能保核心可用；前者保完整度，后者保可用性。
- **Q：为什么要熔断和限流？** → 熔断防止下游故障沿调用链雪崩，限流防止流量洪峰打垮系统。
- **Q：容量规划怎么估？** → 按峰值 QPS × 单次资源消耗 × 冗余系数估算，结合压测验证与监控动态调整。
- **Q：fail-safe 和 fail-operational 区别？** → fail-safe 故障后进入安全状态（停车），fail-operational 故障后仍能维持基本功能；后者要求更高冗余。

## 推荐学习资源

- [Google SRE Book](https://sre.google/sre-book/table-of-contents/)
- [Release It!（Michael Nygard）](https://pragprog.com/titles/mnee2/release-it-second-edition/)
- [ISO 26262 功能安全概览](https://www.iso.org/standard/68383.html)

## 关联技能点

→ `model-monitor`、`observability`、`model-routing`、`safety-layer`、`fault-tolerance`、`cost-ctrl`

