+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "权限分级"
skill_id = "perm-tiers"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "权限分级：最小授权、作用域控制、角色与能力分级、Agent 工具权限策略，含模型、对比表与面试追问链。"
math = false
+++

# perm-tiers

> **等级**：进阶 ｜ **子领域**：质量与安全 ｜ **技能 ID**：`perm-tiers`

## 技能概述

权限分级（Permission Tiers）确保 Agent/系统只拥有完成任务所必需的最小权限（最小授权原则），并按作用域与风险分级。对能调用工具的 Agent 尤其关键——只读查询 Agent 不该有删库权限。核心：按角色/能力/作用域划分权限，默认拒绝、按需授予、可审计。

```mermaid
flowchart TD
    A[Agent/用户请求] --> B[身份认证]
    B --> C[权限检查<br/>角色/能力/作用域]
    C -->|拒绝| D[拒绝访问 + 审计日志]
    C -->|允许| E[执行 + 记录]
    E --> F[越权检测/异常告警]
```

## 分级模型

| 层级 | 权限 | 示例 |
|---|---|---|
| 只读 | 查询、读取 | 搜索文档、查数据库 |
| 受限写 | 特定范围写 | 修改自己创建的记录 |
| 高危操作 | 需审批 | 删除、转账、发邮件 |
| 管理 | 系统配置 | 改权限、部署 |

最小授权：默认给最小权限集合，需要更高时显式申请/审批。作用域控制：权限绑定资源范围（哪个库、哪个目录）。

## Agent 权限策略

- **能力令牌**：每个工具调用携带能力令牌，声明能做什么、作用范围、有效期。
- **工具白名单**：Agent 只能调用配置内工具，按任务动态授予。
- **高危二次确认**：删除/支付等操作走 HITL（人工确认门）。
- **沙箱隔离**：不可信操作在受限环境执行。

## 代码：权限检查骨架

```python
TIERS = {'read':0, 'write':1, 'admin':2}
def check_permission(agent, action, resource):
    required = TIERS[action.tier]
    grant = agent.permissions.get(resource.scope, -1)
    if grant < required:
        log_denied(agent.id, action, resource)
        raise PermissionError('insufficient permission')
    if action.tier == 'admin' and not action.approved:
        raise PermissionError('admin action needs approval')
    return True
```

## 面试追问链

- **Q：什么是最小授权原则？** → 主体只拥有完成任务必需的最小权限，减少误操作与攻击面。
- **Q：为什么 Agent 特别需要权限分级？** → Agent 能自主调用工具，权限过大可能造成不可逆损害；必须按任务精确授予。
- **Q：作用域控制解决什么？** → 即使有写权限也限制在指定资源范围，避免跨租户/跨用户数据污染。
- **Q：高危操作为什么要二次确认？** → 不可逆操作需人类确认（HITL），防止 Agent 误判或提示注入导致的滥用。
- **Q：权限和沙箱的关系？** → 权限控制"能不能做"，沙箱控制"影响范围多大"；二者纵深防御。

## 推荐学习资源

- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)
- [NIST 最小权限原则](https://csrc.nist.gov/)
- [Agent 权限与安全实践](https://www.anthropic.com/research)

## 关联技能点

→ `hitl`、`sandbox`、`injection-defense`、`guardrails`、`agent-safety`、`observability`

