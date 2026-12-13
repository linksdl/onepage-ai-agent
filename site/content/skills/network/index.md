+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "计算机网络"
skill_id = "network"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "计算机网络：分层模型、TCP 三次握手与四次挥手、TCP 与 UDP 对比、HTTP 各版本和套接字编程。"
math = false
+++

# 计算机网络

> **等级**：基础 ｜ **子领域**：计算机基础 ｜ **技能 ID**：`network`

## 概念

计算机网络把分层作为组织方式：每一层只向上一层提供服务，并使用下一层的服务。常见的五层模型如下。

| 层 | 职责 | 典型协议 |
|---|---|---|
| 应用层 | 为应用程序提供服务 | HTTP、DNS、SMTP |
| 传输层 | 进程到进程的端到端通信 | TCP、UDP |
| 网络层 | 主机到主机的寻址与转发 | IP、ICMP、路由协议 |
| 链路层 | 相邻节点之间的帧传输 | 以太网、ARP |
| 物理层 | 比特的传输 | 网线、光纤、无线 |

## TCP 连接的建立与关闭

TCP 是面向连接的可靠传输协议。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as 服务端
    C->>S: SYN，序号 x
    S->>C: SYN + ACK，序号 y，确认号 x+1
    C->>S: ACK，确认号 y+1
    Note over C,S: 数据传输
    C->>S: FIN，请求关闭
    S->>C: ACK
    S->>C: FIN，服务端数据发送完毕
    C->>S: ACK
```

三次握手的目的是让双方都确认对方收到了自己的消息，并同步初始序号。关闭连接需要四次，是因为 TCP 是全双工的，一个方向关闭后另一个方向可能还有数据要发。

## TCP 与 UDP

| 对比项 | TCP | UDP |
|---|---|---|
| 连接 | 面向连接 | 无连接 |
| 可靠性 | 确认、重传、按序交付 | 不保证 |
| 传输单位 | 字节流 | 数据报 |
| 拥塞控制 | 有 | 无 |
| 典型应用 | 网页、文件传输 | 音视频通话、域名查询 |

网络性能常用**带宽时延积**估计在途数据量：

$$
\text{带宽时延积}=\text{带宽}\times\text{往返时延}
$$

它表示把链路填满所需的发送窗口大小。

## HTTP 各版本

| 版本 | 主要变化 |
|---|---|
| HTTP/1.0 | 每个请求建立一个连接 |
| HTTP/1.1 | 持久连接、分块传输、管道化 |
| HTTP/2 | 二进制分帧、多路复用、头部压缩 |
| HTTP/3 | 基于 QUIC（UDP），减少连接建立的往返次数 |

## 代码：TCP 回显服务与客户端

```python
# 服务端
import socket
server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(("0.0.0.0", 9000))
server.listen(5)
conn, addr = server.accept()
data = conn.recv(1024)
conn.sendall(data)          # 原样返回
conn.close()

# 客户端
client = socket.create_connection(("127.0.0.1", 9000))
client.sendall(b"hello")
print(client.recv(1024))    # b"hello"
client.close()
```

高并发服务器通常用 I/O 多路复用（select、poll、epoll）让一个线程同时处理大量连接，而不是为每个连接开一个线程。

## 参考来源

- [Python 官方文档 socket](https://docs.python.org/3/library/socket.html)
