+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "自动驾驶硬件与计算平台"
skill_id = "ad-hw"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "自动驾驶硬件与计算平台：线控底盘、Orin/Thor/DriveOS、华为 MDC/地平线 J6 算力格局，含对比表与面试追问链。"
math = false
+++

# 自动驾驶硬件与计算平台

> **等级**：基础 ｜ **子领域**：系统与工程 ｜ **技能 ID**：`ad-hw`

## 技能概述

自动驾驶是**软件跑在特定硬件上**的系统工程：线控底盘（drive-by-wire）把控制指令变成转向/制动/驱动动作；车载计算平台提供感知/规划所需算力，并满足车规级可靠性、功耗、散热与功能安全要求。当前主流平台有 NVIDIA Orin/Thor + DriveOS、华为 MDC、地平线 J6 等，算力格局直接决定能跑多大的模型与多少路传感器。理解硬件边界是做**算法落地与性能优化**的前提（见 `jetson`、`edge-infer`、`latency-tuning`）。

主线：**线控执行 → 车载计算平台 → 算力/功耗格局 → 功能安全与部署**。

```mermaid
flowchart TD
    A[感知/规划算法] --> B[车载计算平台<br/>Orin/Thor/MDC/J6]
    B --> C[DriveOS / 中间件]
    C --> D[线控底盘<br/>转向/制动/驱动]
    D --> E[车辆执行]
    F[多路传感器] --> B
    B --> G[功能安全监控<br/>ASIL/冗余]
```

## 线控底盘（Drive-by-Wire）

线控指用**电信号**替代传统机械/液压连接来控制转向、制动、油门：

- **线控转向（SBW）**、**线控制动（EMB/EHB）**、**线控驱动（油门）**；
- 优点：响应快、控制精度高、便于软件定义与冗余设计；
- 要求：失效安全（fail-safe）与失效可运行（fail-operational），需**双电源、双通信、双控制器**冗余；
- 与控制算法接口：控制层输出目标转角/加速度，线控系统执行并回传状态（见 `ad-control`、`ad-filter`）。

## 主流计算平台对比

| 平台 | 厂商 | 定位 | 特点 |
| --- | --- | --- | --- |
| Orin | NVIDIA | 主流高算力 SoC | 高 TOPS，配套 DriveOS/CUDA 生态 |
| Thor | NVIDIA | 新一代旗舰 | 更大算力，支持舱驾一体 |
| DriveOS | NVIDIA | 车规软件栈 | ASIL-D 安全、实时调度、CUDA 兼容 |
| MDC | 华为 | 昇腾算力平台 | 全栈方案（芯片+OS+工具链） |
| 地平线 J6 | 地平线 | 高性价比车规芯片 | 征程系列，BPU 架构、工具链完善 |

**算力格局**：从 L2+（几十 TOPS）到 L4（数百上千 TOPS），算力决定能并行处理多少路相机/LiDAR、能跑多大的网络。但要警惕"TOPS 不等于实用性能"——**实际吞吐还取决于内存带宽、算子支持、软件栈成熟度与功耗散热**（见 `latency-tuning`、`edge-infer`）。

## 工程约束

- **功能安全**：ASIL-D 级要求（失效概率极低），硬件冗余 + 锁步核 + 安全监控；
- **功耗与散热**：车规温度范围宽（-40~85℃），被动散热为主，算力受功耗墙限制；
- **实时性**：感知/控制有硬实时 deadline，需要实时 OS 与确定性调度；
- **传感器接口**：多路 GMSL/FPD-Link 相机、CAN/Ethernet 车载总线（见 `can-tools`）；
- **OTA 与版本管理**：软件迭代与回滚、功能安全认证（见 `k8s` 之外的车规流程、`mlops`）。

## 面试追问链

1. **Q**：TOPS 高就一定代表自动驾驶性能好？
   **A**：不一定。实际性能还取决于内存带宽、算子/精度支持、软件栈效率、功耗散热与传感器路数。TOPS 是峰值理论算力，真实利用率可能很低。
2. **Q**：为什么线控底盘需要冗余设计？
   **A**：转向/制动失效直接危及生命，必须做到失效安全或失效可运行，因此关键部件（电源、通信、控制器）做双冗余，单一故障不导致失控。
3. **Q**：DriveOS 和普通 Linux 的区别？
   **A**：DriveOS 是车规级安全 OS，满足 ASIL-D、提供硬实时确定性调度、功能安全机制和硬件冗余管理；普通 Linux 缺乏这些车规安全保证。
4. **Q**：Orin/Thor、MDC、地平线 J6 的生态差异？
   **A**：NVIDIA 凭 CUDA/DriveOS 生态最成熟、迁移成本低；华为 MDC 是昇腾全栈方案；地平线 J6 主打性价比与 BPU 专用架构。选型看算力需求、生态与供应链。

## 推荐学习资源

- [NVIDIA DRIVE Orin 平台](https://www.nvidia.com/en-us/auto/drive-orin/)
- [NVIDIA DRIVE OS](https://developer.nvidia.com/drive/drive-os-6)
- [华为 MDC 平台](https://www.huawei.com/cn/industries/automotive/mdc)
- [地平线征程系列](https://www.horizon.ai/)
- [Baidu Apollo 开源平台](https://apollo.auto/)

## 关联技能点

`jetson`（边缘 GPU）、`edge-infer`（端侧推理）、`latency-tuning`（时延吞吐调优）、`can-tools`（车载总线）、`ad-control`（车辆控制）、`ad-guardrail`（安全护栏）、`cuda`（GPU 编程）。
