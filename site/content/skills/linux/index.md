+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Linux"
skill_id = "linux"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Linux 系统基础：文件与权限、进程与服务、网络与日志、性能排查和安全操作习惯。"
math = false
+++

# Linux

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`linux`

## 技能概述

Linux 是大多数服务端、机器人和训练集群的底座。掌握 Linux 不只是记命令，而是理解文件、进程、权限、网络和服务之间的关系，并能在系统变慢、服务不可用或资源异常时有条不紊地定位问题。

主线是：**文件与权限 → 进程与资源 → 服务与日志 → 网络 → 性能排查**。

```mermaid
flowchart TD
    A[文件系统/权限] --> B[Shell 与进程]
    B --> C[systemd 服务]
    C --> D[日志 journalctl]
    B --> E[CPU/内存/IO 指标]
    E --> F[top/ps/perf/iostat]
    C --> G[网络 ss/curl/tcpdump]
```

## 文件系统与权限

关键概念：

- 一切皆文件：普通文件、目录、设备、管道、socket；
- 权限三段：owner/group/other，读/写/执行；
- `umask` 决定新文件默认权限；
- 硬链接与软链接差异；
- 挂载点与文件系统类型；
- 路径、符号链接与相对路径解析。

常见命令：`ls -l`、`stat`、`chmod`、`chown`、`find`、`du`、`df`、`ln`。

安全习惯：

- 对重要目录先确认路径再执行批量操作；
- 使用 trash 或备份，而不是直接删除；
- 使用 `find` 先预览匹配项，再决定是否处理；
- 注意通配符展开和空格路径；
- 配置 `sudo` 最小权限。

## 进程管理

- 进程与线程：PID、PPID、状态、优先级；
- 前台/后台作业与会话；
- 信号：SIGTERM 优雅停止、SIGKILL 强制、SIGHUP 重载；
- 资源限制：ulimit、cgroup；
- 进程树：pstree；
- 僵尸进程与孤儿进程。

常用命令：

```bash
ps aux
top
htop
kill -TERM <pid>
systemctl status <service>
```

排查思路：先看进程状态与 CPU/内存，再看打开文件和网络连接，最后结合日志确认业务触发路径。

## 系统服务

systemd 是现代发行版常见 init 系统：

- unit 类型：service、timer、socket、target；
- 常用命令：`systemctl status/start/stop/restart/enable`、`journalctl -u`；
- 服务文件重点：ExecStart、WorkingDirectory、User、Restart、Environment、LimitNOFILE；
- timer 可替代简单 crontab，并纳入 systemd 日志体系；
- 服务失败要看退出码、信号和日志，而不只是看“active/inactive”。

## 网络基础

- IP/端口/协议、TCP 与 UDP；
- DNS 解析与 hosts；
- 路由与网关；
- 防火墙与代理；
- TLS 证书链。

常用排查命令：

```bash
ip addr
ip route
ss -lntp
curl -v https://example.com
dig example.com
ping host
```

排查顺序：本机监听 → 本机路由 → 防火墙 → DNS → 目标服务 → TLS/HTTP 层。

## 日志

- `/var/log` 与传统 syslog；
- `journalctl` 查询 systemd 日志；
- 应用日志结构化：时间、级别、请求 ID、错误码；
- 日志轮转 logrotate；
- 避免记录密码、token 和个人敏感信息；
- 时间同步 NTP/chrony 对跨机器排障很关键。

## 性能排查

| 症状 | 先查 | 工具 |
| --- | --- | --- |
| CPU 高 | 哪个进程/线程占用 | top, ps, perf |
| 内存高 | RSS/缓存/泄漏 | free, ps, smem |
| IO 慢 | 等待、吞吐、设备 | iostat, iotop |
| 网络慢 | 丢包、延迟、连接数 | ss, ping, tcpdump |
| 负载高但 CPU 低 | IO wait/锁/睡眠 | top, iostat, strace |
| 服务超时 | 下游依赖与连接池 | journalctl, curl, ss |

通用方法：先建立基线，再对比异常时刻；一次只改一个变量；保留证据链。不要一上来就重启或调内核参数。

## 面试追问链

1. **Q**：软链接和硬链接有什么区别？
   **A**：硬链接指向同一 inode，删除原名仍可访问；软链接存路径，目标删除后失效。硬链接不能跨文件系统，也不能指向目录。

2. **Q**：SIGTERM 和 SIGKILL 区别是什么？
   **A**：SIGTERM 可被进程捕获，适合优雅退出；SIGKILL 不可捕获，强制终止，可能留下不一致状态。应先 TERM 后 KILL。

3. **Q**：服务显示 active 但请求失败，怎么查？
   **A**：检查监听端口、健康检查、应用日志、下游依赖、防火墙、代理和返回码。`systemctl active` 只说明 unit 在运行，不代表业务可用。

4. **Q**：负载高但 CPU 使用率不高，可能是什么原因？
   **A**：常见是 IO wait、锁等待、网络阻塞、大量睡眠线程或外部依赖慢。需要看 iostat、进程状态、strace 和调用链。

5. **Q**：为什么日志要带 request id？
   **A**：它把跨进程、跨服务、跨线程的日志串成一条链，便于定位一次请求的完整路径，尤其是在并发和微服务环境中。

## 推荐学习资源

- [Linux 内核文档](https://www.kernel.org/doc/)
- [The Linux Documentation Project](https://www.tldp.org/)
- [systemd 官方文档](https://systemd.io/)
- [Linux Performance 工具图](https://www.brendangregg.com/linuxperf.html)
- [Docker 官方文档](https://docs.docker.com/)

## 关联技能点

`docker`（容器化）、`k8s`（容器编排）、`git`（版本控制）、`ipc`（进程间通信）、`java`（JVM 生态）、`tracing`（追踪）、`edge-infer`（边缘推理）。
