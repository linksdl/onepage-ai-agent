+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Kubernetes"
skill_id = "k8s"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "Kubernetes：容器编排核心概念、GPU 调度、推理服务部署与弹性伸缩，含 YAML 示例与面试追问链。"
math = false
+++

# Kubernetes

> **等级**：进阶 ｜ **子领域**：工具使用 ｜ **技能 ID**：`k8s`

## 技能概述

Kubernetes（K8s）是容器编排的事实标准，负责把容器化应用部署、伸缩、管理到集群。对 AI 工程师，K8s 主要用于**推理服务部署**（模型服务多副本、GPU 调度、弹性扩缩、滚动更新与回滚）和**训练任务编排**。核心概念：Pod/Deployment/Service/ConfigMap、调度与资源限制、GPU 直通。

主线：**容器基础 → K8s 核心对象 → GPU 调度 → 推理服务部署 → 弹性与运维**。

```mermaid
flowchart TD
    A[Docker 镜像] --> B[Pod<br/>最小调度单元]
    B --> C[Deployment<br/>副本/滚动更新]
    C --> D[Service<br/>稳定网络入口]
    B --> E[ConfigMap/Secret<br/>配置与密钥]
    B --> F[资源 limits/requests<br/>GPU CPU 内存]
    F --> G[GPU 调度<br/>device plugin]
    C --> H[HPA 弹性伸缩]
    D --> I[推理服务<br/>vLLM/TGI/Triton]
    H --> I
```

## 核心对象

- **Pod**：最小调度单元，含一个或多个共享网络/存储的容器；
- **Deployment**：声明 Pod 副本数、镜像、更新策略，支持滚动更新与回滚；
- **Service**：给一组 Pod 提供稳定 IP/DNS 与负载均衡；
- **ConfigMap/Secret**：配置与外部密钥；
- **Namespace/Ingress/PV/PVC**：隔离、外部访问、持久化存储。

用 YAML 声明式描述期望状态，K8s controller 持续调和（reconcile）到该状态。

## GPU 调度

GPU 通过 **NVIDIA device plugin** 暴露为资源 `nvidia.com/gpu`，在 Pod 的 `resources.limits` 申请。调度器按节点 GPU 可用性分配。要点：GPU 整卡分配（默认不可细分，MIG 可切分）、驱动/CUDA 版本与节点匹配、GPU 节点打 taint/toleration 专用化、显存与算力隔离。训练任务常用 `Job`/`CronJob` 或 Kubeflow/Volcano（ gang scheduling）。

## 推理服务部署

把模型服务（vLLM/Triton/TGI，见 `llm-system`）打成镜像，用 Deployment 起多副本 + Service 暴露 + Ingress 对外。滚动更新实现无中断升级，健康检查（liveness/readiness）保障可用。配置放 ConfigMap，密钥放 Secret。流式输出要注意连接保持。

```yaml
apiVersion: apps/v1
kind: Deployment
metadata: { name: llm-serve }
spec:
  replicas: 3
  selector: { matchLabels: { app: llm-serve } }
  template:
    metadata: { labels: { app: llm-serve } }
    spec:
      containers:
      - name: vllm
        image: myrepo/vllm:latest
        resources:
          limits: { nvidia.com/gpu: 1, memory: "32Gi" }
        ports: [{ containerPort: 8000 }]
        readinessProbe:
          httpGet: { path: /health, port: 8000 }
```

## 弹性与运维

- **HPA（Horizontal Pod Autoscaler）**：按 CPU/GPU/自定义指标（QPS）自动增减副本；
- **VPA**：垂直调整资源；**Cluster Autoscaler**：增减节点；
- **滚动更新/回滚**：`kubectl rollout`，失败快速回退；
- **可观测**：日志（ELK/Loki）、指标（Prometheus/Grafana）、链路（见 `observability`）；
- **成本**：GPU 节点贵，用抢占式实例、错峰缩容、bin packing 提升利用率。

## 面试追问链

- **Q：Pod 和容器区别？** → Pod 是 K8s 最小调度单元，可含多个共享网络/存储的容器，容器是运行实例。
- **Q：Deployment 的作用？** → 声明副本数与更新策略，支持滚动更新、自愈、回滚。
- **Q：K8s 怎么做 GPU 调度？** → NVIDIA device plugin 暴露 `nvidia.com/gpu` 资源，Pod 在 limits 里申请，调度器分配。
- **Q：liveness 和 readiness 探针区别？** → liveness 失败重启容器（自愈），readiness 失败摘流量（没准备好）。
- **Q：HPA 怎么工作？** → 监控指标（CPU/QPS）超阈值自动增减 Pod 副本。
- **Q：滚动更新如何保证可用？** → 逐步替换旧 Pod，新 Pod ready 后才切流量，失败可回滚。
- **Q：ConfigMap 和 Secret 区别？** → ConfigMap 存明文配置，Secret 存敏感信息（base64 编码），都挂载进 Pod。
- **Q：K8s 部署 LLM 服务的挑战？** → GPU 资源贵/难细分、模型加载慢、显存大、流式连接保持、冷启动延迟。

## 推荐学习资源

- [Kubernetes 官方文档](https://kubernetes.io/docs/)
- [NVIDIA GPU Operator](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/)
- [KServe 文档（模型服务）](https://kserve.github.io/website/)

## 关联技能点

→ `llm-system`、`mlops`、`dist-train`、`cuda`、`observability`、`cost-ctrl`

