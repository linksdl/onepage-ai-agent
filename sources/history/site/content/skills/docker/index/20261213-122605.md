+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Docker"
skill_id = "docker"
level = "基础"
status = "mastered"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "Docker：镜像与容器、Dockerfile 多阶段构建、分层缓存、compose 编排、GPU 容器与最佳实践，含对比表与面试追问链。"
math = false
+++

# Docker

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`docker`

## 技能概述

Docker 把应用及依赖打包成**容器**，实现"一次构建、到处运行"，是 ML/AI 工程环境复现、服务部署、CI/CD 的基石。**镜像（image）**是只读模板（分层文件系统），**容器（container）**是镜像的运行实例。核心实践：**多阶段构建**减小镜像体积、**分层缓存**加速构建、**compose** 编排多容器、**GPU 容器**支持深度学习训练/推理（见 `k8s`、`mlops`、`llm-system`）。

主线：**镜像与容器 → Dockerfile 与分层 → 多阶段构建 → compose 编排 → GPU 容器与最佳实践**。

```mermaid
flowchart TD
    A[Dockerfile] --> B[构建镜像<br/>分层缓存]
    B --> C[镜像仓库]
    C --> D[运行容器]
    D --> E{多服务?}
    E -->|是| F[compose 编排]
    E -->|GPU?| G[NVIDIA Container Toolkit]
    F & G --> D
```

## 镜像、容器与分层

- **镜像**：由多层只读文件系统叠加而成，每层对应 Dockerfile 一条指令；**分层**让复用与缓存高效（相同层共享）；
- **容器**：镜像 + 可写层 + 运行进程/资源隔离（基于 Linux namespace/cgroup）；
- **vs 虚拟机**：容器共享宿主内核（轻量、秒级启动），虚拟机含完整 OS（重、隔离更强）（见 `linux`）。

## Dockerfile 与构建优化

```dockerfile
FROM python:3.11-slim AS builder
COPY requirements.txt .
RUN pip install --user -r requirements.txt   # 依赖层单独，利用缓存

FROM python:3.11-slim
COPY --from=builder /root/.local /root/.local  # 多阶段：只带运行时需要的
COPY app.py .
CMD ["python", "app.py"]
```

**多阶段构建**：builder 阶段装编译工具/依赖，运行阶段只拷产物，去掉构建工具，镜像更小、攻击面更小。

**分层缓存优化**：

- 把**不常变**的放前面（requirements 先 COPY 再 install），代码放后面——改代码不重装依赖；
- 合并 RUN 减少层数、清理缓存/apt lists；
- `.dockerignore` 排除无关文件（如 `.git`、数据）；
- 用具体版本 tag 而非 `latest`（可复现）。

## compose 与编排

- **docker compose**：用 YAML 定义多容器应用（服务、网络、卷），一条命令起停（如 app + db + redis）；
- 适合本地开发/小规模部署；大规模用 Kubernetes（见 `k8s`）；
- 数据卷（volume）持久化、网络隔离、环境变量注入配置。

## GPU 容器

- **NVIDIA Container Toolkit**（nvidia-docker）：把宿主机 GPU 驱动/设备暴露给容器，容器内可用 CUDA（见 `cuda`）；
- 运行时加 `--gpus all` 或 compose 配置 `deploy.resources.reservations.devices`；
- 基础镜像用官方 `nvidia/cuda` 或 PyTorch/TensorFlow GPU 镜像；
- 注意驱动版本与 CUDA 版本匹配、显存隔离。

## ML 场景实践

- **环境复现**：固定依赖版本，镜像即环境（解决"我这里能跑"问题，见 `mlops`）；
- **训练**：GPU 容器跑训练，挂载数据卷，配合分布式（见 `dist-train`、`k8s`）；
- **推理服务**：容器化模型服务 + 编排伸缩（见 `llm-system`、`go-lang`、`latency-tuning`）；
- **CI/CD**：构建镜像作为制品，灰度部署（见 `agentops`）；
- **安全**：最小基础镜像、非 root 运行、镜像扫描（见 `agent-safety`）。

## 面试追问链

1. **Q**：镜像分层为什么能加速构建？
   **A**：每条指令生成一层，Docker 缓存未变化的层。把不常变的（依赖安装）放前面、常变的（代码）放后面，改代码时复用依赖层缓存，不必重装。
2. **Q**：多阶段构建解决什么问题？
   **A**：编译/依赖阶段需要大量工具，运行阶段不需要。多阶段只在最终镜像保留运行必需的产物，去掉构建工具和中间文件，显著减小镜像体积和攻击面。
3. **Q**：容器和虚拟机的区别？
   **A**：容器共享宿主内核、通过 namespace/cgroup 隔离，轻量、秒级启动；虚拟机含完整 Guest OS，隔离更强但重、启动慢。容器适合应用打包部署，VM 适合强隔离。
4. **Q**：Dockerfile 里为什么不建议用 `latest` tag？
   **A**：`latest` 指向的镜像内容会变，导致构建不可复现、不同时间构建出不同环境。固定具体版本 tag 保证可复现与可追溯。

## 推荐学习资源

- [Docker 官方文档](https://docs.docker.com/)
- [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/)
- [Dockerfile 最佳实践](https://docs.docker.com/develop/develop-images/dockerfile_best-practices/)
- [Kubernetes 官方文档](https://kubernetes.io/docs/)

## 关联技能点

`k8s`（容器编排）、`linux`（系统基础）、`cuda`（GPU 编程）、`mlops`（MLOps）、`llm-system`（推理系统）、`dist-train`（分布式训练）、`agentops`（Agent 运维）、`edge-infer`（端侧推理）。
