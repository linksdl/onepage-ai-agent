+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "沙箱执行"
skill_id = "sandbox"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Agent 工具执行沙箱：容器隔离、资源限制、文件系统边界与网络最小权限。"
math = false
+++

# 沙箱执行

> **等级**：高阶 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`sandbox`

## 技能概述

当 Agent 可以执行代码、调用 shell 或访问外部工具时，沙箱决定"它能碰到什么、能用多少资源、能运行多久"。容器级隔离通过 namespace 隔离进程/网络/文件系统视图，通过 cgroup 限制 CPU、内存和进程数，通过 seccomp/capability 缩小系统调用面。安全的目标不是让沙箱万能，而是让最坏情况的影响范围可控、可审计、可终止。

主线：**最小权限 → 资源上限 → 文件系统边界 → 网络边界 → 审计与超时终止**。

```mermaid
flowchart TD
    A[Agent 生成工具调用] --> B[策略判定: 是否需要沙箱]
    B --> C[创建一次性容器]
    C --> D[只读根文件系统]
    D --> E[资源限制: CPU/MEM/PID/时间]
    E --> F[网络策略: 默认拒绝/白名单]
    F --> G[执行代码或命令]
    G --> H[收集输出与审计日志]
    H --> I{成功且未越界?}
    I -->|是| J[返回结构化结果]
    I -->|否| K[终止并降级]
    K --> L[销毁容器与临时文件]
    J --> L
```

## 核心机制

### 1. Namespace 与 Cgroup

- PID namespace：隔离进程视图。
- Mount namespace：隔离挂载点。
- Network namespace：隔离网络栈。
- IPC/UTS namespace：隔离通信与主机名。
- cgroup：限制 CPU、内存、pids、IO。

### 2. 文件系统边界

推荐策略：
- 根文件系统只读。
- 只挂载任务必需的临时目录。
- 输入文件按需复制，不挂载宿主敏感目录。
- 输出目录单独挂载并限制大小。
- 容器销毁时清理所有临时数据。

### 3. 系统调用与权限

- 非 root 用户运行。
- `--cap-drop ALL`，只按需添加 capability。
- `no-new-privileges` 阻止提权。
- seccomp profile 限制危险 syscall。
- 禁止 privileged 与 Docker socket 挂载。

### 4. 网络策略

默认拒绝出站；需要联网时：
- 只允许白名单域名或代理。
- 禁止访问内网元数据服务。
- 对下载内容进行校验。
- 记录所有网络请求。

## 代码骨架：受限容器启动

```bash
docker run --rm \
  --network none \
  --read-only \
  --user 65534:65534 \
  --cap-drop ALL \
  --security-opt no-new-privileges \
  --cpus 1 \
  --memory 512m \
  --pids-limit 64 \
  --tmpfs /tmp:rw,size=64m \
  -v "$WORKDIR:/work:rw" \
  agent-runtime python /work/task.py
```

工程要点：
- 超时必须外部强制终止，不能依赖容器内进程自觉退出。
- 输出要做大小限制与敏感信息扫描。
- 每个任务使用一次性容器，避免状态污染。
- 审计日志记录调用来源、命令、资源消耗和终止原因。

## 对比表

| 隔离级别 | 机制 | 强度 | 成本 |
|---|---|---:|---:|
| 进程内 | 类型/权限检查 | 低 | 最低 |
| 子进程 | rlimit + seccomp | 中 | 低 |
| 容器 | namespace + cgroup | 中高 | 中 |
| 微虚拟机 | 独立内核 | 高 | 高 |
| 远程专用机 | 物理/租户隔离 | 最高 | 最高 |

## 面试追问链

- **Q：容器是不是绝对安全？** → 不是。容器共享内核，仍需 capability/seccomp/非 root 等加固。
- **Q：为什么要只读根文件系统？** → 阻止代码篡改运行时或持久化恶意文件。
- **Q：为什么默认禁止网络？** → 防止数据外泄、访问元服务和下载未审计代码。
- **Q：资源限制防的是什么？** → 防止死循环、内存爆炸、fork bomb 和磁盘占满。
- **Q：Agent 沙箱如何审计？** → 记录工具调用、命令、网络、文件访问、资源消耗和终止原因。
- **Q：什么时候需要 microVM？** → 执行不可信代码且租户隔离要求高时，容器共享内核风险不可接受。

## 推荐学习资源

- [Docker 官方安全文档](https://docs.docker.com/engine/security/)
- [Linux namespaces 文档](https://man7.org/linux/man-pages/man7/namespaces.7.html)
- [cgroup v2 文档](https://www.kernel.org/doc/html/latest/admin-guide/cgroup-v2.html)
- [OWASP Top 10 for LLM Applications](https://owasp.org/www-project-top-10-for-large-language-model-applications/)

## 关联技能点

→ `linux`、`docker`、`k8s`、`code-as-action`、`agent-safety`、`agentops`

