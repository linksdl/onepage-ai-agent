+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Shell"
skill_id = "shell"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Shell 工程能力：管道与重定向、文本处理、脚本编程、进程管理与安全执行。"
math = false
+++

# Shell

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`shell`

## 技能概述

Shell 是把命令组合成工作流的胶水层。AI 工程里常见场景包括批量数据预处理、日志排查、Git 操作、容器管理和定时任务。掌握 Shell 的核心不是记住所有命令，而是理解流、退出码、引用、正则、进程与权限，能写出可复现、可调试、不会误删数据的脚本。

主线：**命令与退出码 → 管道与重定向 → 文本三剑客 → 脚本控制流 → 安全与可复现**。

```mermaid
flowchart TD
    A[命令 command] --> B[stdin/stdout/stderr]
    B --> C[管道 pipe]
    C --> D[grep/sed/awk 文本处理]
    D --> E[重定向与日志]
    A --> F[退出码 $?]
    F --> G[条件与错误处理]
    G --> H[脚本函数与参数]
    H --> I[权限/超时/幂等]
```

## 核心机制

### 1. 流与退出码

- stdin/stdout/stderr 分别是输入、标准输出、错误输出。
- 管道 `|` 把前一个命令 stdout 连接到后一个 stdin。
- `>` 覆盖写，`>>` 追加写，`2>&1` 合并错误流。
- 退出码 0 表示成功，非 0 表示失败；脚本必须用 `set -euo pipefail` 严格处理。

### 2. 文本处理

- `grep`：按模式筛行，常用 `-n`、`-R`、`-E`。
- `sed`：流式文本替换，常用于批量改名/改配置。
- `awk`：按列处理与聚合，适合日志统计。
- `find`：按路径/时间/类型查找文件，配合 `-print0` 与 `xargs -0` 处理空格路径。

### 3. 脚本控制流

- 变量与参数：`$1`、`$@`、`${VAR:-default}`。
- 条件：`if [[ ... ]]`。
- 循环：`for item in "${items[@]}"`，避免空格拆分错误。
- 函数：封装重复步骤并显式返回退出码。
- 临时目录：`mktemp -d`，退出时 trap 清理。

### 4. 安全执行

- 永远先 `echo`/`dry-run` 再执行破坏性操作。
- 使用绝对路径或明确工作目录。
- 文件名含空格时使用数组和引号。
- 避免 `rm -rf` 宽泛通配；优先移动到回收站或临时目录。
- 对网络/外部输入做校验，避免命令注入。

## 代码骨架：安全批处理脚本

```bash
#!/usr/bin/env bash
set -euo pipefail

ROOT="$1"
OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

find "$ROOT" -type f -name '*.log' -print0 |
  xargs -0 grep -h -E 'ERROR|WARN' |
  awk '{ count[$3]++ } END { for (k in count) print k, count[k] }' \
  > "$OUT/summary.txt"

cat "$OUT/summary.txt"
```

要点：
- `set -euo pipefail` 让错误不会被管道吞掉。
- `-print0` + `xargs -0` 正确处理空格文件名。
- 临时输出与工作产物分离，便于清理。

## 对比表

| 工具 | 适合 | 不适合 |
|---|---|---|
| Shell | 文件/进程/流水线编排 | 复杂数据结构与算法 |
| Python | 数据处理、API、复杂逻辑 | 极简单命令 |
| awk/sed | 流式文本处理 | 多行复杂解析 |
| Makefile | 任务依赖与可复现构建 | 动态业务流程 |

## 面试追问链

- **Q：为什么需要 `pipefail`？** → 默认管道只返回最后一个命令状态，前面失败会被忽略。
- **Q：`$@` 和 `$*` 区别？** → 引号包裹时 `"$@"` 保留每个参数边界，`"$*"` 合成一个字符串。
- **Q：为什么 `find | xargs` 要用 `-print0`？** → 避免空格、换行文件名导致的拆分错误。
- **Q：`>` 和 `>>` 区别？** → 前者覆盖，后者追加。
- **Q：如何调试脚本？** → `bash -x`、打印关键变量、分阶段执行与检查退出码。
- **Q：如何写出幂等脚本？** → 执行前检查状态、使用唯一目标路径、避免重复追加与非条件覆盖。

## 推荐学习资源

- [GNU Bash 手册](https://www.gnu.org/software/bash/manual/)
- [ShellCheck 在线检查](https://www.shellcheck.net/)
- [Linux man pages](https://man7.org/linux/man-pages/)
- [The Art of Command Line](https://github.com/jlevy/the-art-of-command-line)

## 关联技能点

→ `linux`、`python`、`git`、`docker`、`k8s`、`observability`

