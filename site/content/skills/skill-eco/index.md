+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "技能生态设计"
skill_id = "skill-eco"
level = "资深"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Agent 技能生态：能力抽象、技能包分发、版本治理、发现机制与回归评测。"
math = false
+++

# 技能生态设计

> **等级**：资深 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`skill-eco`

## 技能概述

技能生态把 Agent 能力从"一次性 prompt"变成可复用、可组合、可治理的软件资产。一个技能包应包含明确的能力边界、输入输出契约、依赖与权限声明、触发条件、评测样例和版本历史。生态层面还要解决发现、分发、升级、冲突与安全审计，否则技能越多，系统越乱。

主线：**能力抽象 → 技能包规范 → 注册与发现 → 组合编排 → 版本治理 → 回归评测**。

```mermaid
flowchart TD
    A[能力边界与触发条件] --> B[技能包: 指令/脚本/资源]
    B --> C[Manifest: 输入输出/依赖/权限]
    C --> D[注册中心与发现]
    D --> E[Agent 选择技能]
    E --> F[组合编排与执行]
    F --> G[trace/评测/反馈]
    G --> H[版本升级与弃用]
    H --> D
```

## 核心机制

### 1. 能力抽象

好技能应满足：
- 单一职责：一个技能解决一类明确任务。
- 契约清晰：输入、输出、失败状态都有 schema。
- 可组合：能被其他技能调用，也能调用工具。
- 可评测：有固定样例与指标。
- 最小权限：只声明真正需要的文件和网络权限。

### 2. Manifest

典型字段：
```yaml
name: pdf-extract
version: 1.3.0
description: 从 PDF 提取结构化文本与表格
inputs:
  - name: file
    type: path
outputs:
  - name: markdown
    type: text
permissions:
  filesystem: read-only
  network: none
dependencies:
  - python>=3.10
evals:
  - case: scanned_report
    metric: table_f1
```

### 3. 发现与组合

发现机制可以基于：
- 关键词/标签。
- 能力向量检索。
- 任务-技能历史成功率。
- 显性路由规则。

组合时要避免：
- 技能目标冲突。
- 重复副作用。
- 循环调用。
- 权限叠加超过用户授权。

### 4. 版本治理

- 语义化版本：破坏契约必须 major 升级。
- 弃用周期：旧版本保留过渡期与迁移说明。
- 兼容性测试：新版本必须通过历史评测集。
- 可追溯：执行记录写技能版本与依赖版本。
- 回滚：失败升级能快速切回稳定版本。

## 代码骨架：技能执行记录

```python
def invoke_skill(registry, skill_id, inputs, user_scope):
    skill = registry.resolve(skill_id)
    assert skill.permissions.satisfied_by(user_scope)
    record = {"skill": skill_id, "version": skill.version,
              "inputs_hash": hash_inputs(inputs)}

    try:
        output = skill.run(inputs)
        record["status"] = "ok"
    except SkillError as exc:
        record["status"] = "error"
        record["error"] = exc.code
        raise
    finally:
        registry.log(record)
    return output
```

工程要点：
- 技能描述既是给模型看的文档，也是可执行契约的一部分。
- 把评测样例纳入版本控制，防止"升级后悄悄变差"。
- 权限声明必须在执行前检查，而不是失败后补救。
- 技能间共享状态要有 schema 与生命周期，避免全局污染。

## 对比表

| 形态 | 复用性 | 治理成本 | 适用 |
|---|---:|---:|---|
| Prompt 片段 | 低 | 低 | 一次性任务 |
| 技能包 | 高 | 中 | 稳定重复任务 |
| 工具/API | 高 | 中高 | 外部系统交互 |
| 子 Agent | 高 | 高 | 复杂自主任务 |
| 工作流 | 中高 | 高 | 多步骤确定性流程 |

## 面试追问链

- **Q：技能和工具的区别？** → 工具是原子能力，技能通常封装工具、流程、约束和领域知识。
- **Q：为什么技能需要 manifest？** → 让系统能在执行前校验契约、依赖和权限。
- **Q：如何避免技能越多越乱？** → 统一命名、标签、契约、评测和弃用机制。
- **Q：技能组合的最大风险？** → 副作用重复、权限叠加和目标冲突。
- **Q：如何做技能发现？** → 关键词/标签、embedding 检索、历史成功率与规则路由结合。
- **Q：技能版本升级如何保证安全？** → 通过历史评测集回归、灰度发布和快速回滚。

## 推荐学习资源

- [Agent Skills 相关实践文档](https://docs.anthropic.com/en/docs/agents-and-tools/agent-skills)
- [Model Context Protocol 文档](https://modelcontextprotocol.io/)
- [OpenAI Function Calling 文档](https://platform.openai.com/docs/guides/function-calling)
- [Semantic Versioning](https://semver.org/)

## 关联技能点

→ `agent-skills`、`a2a`、`agent-framework`、`agent-handoff`、`agentops`、`sandbox`

