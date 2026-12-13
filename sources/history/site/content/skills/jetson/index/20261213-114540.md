+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Jetson"
skill_id = "jetson"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "NVIDIA Jetson 边缘计算：JetPack 工具链、TensorRT 推理部署、功耗与性能模式、传感器驱动与相机Pipeline，含代码命令与面试追问链。"
math = false
+++

# Jetson

> **等级**：进阶 ｜ **子领域**：机器人工具链 ｜ **技能 ID**：`jetson`

## 技能概述

NVIDIA Jetson 是机器人和边缘 AI 的主流嵌入式计算平台（Nano / Orin Nano / Orin NX / AGX Orin），在端侧提供 GPU 算力做实时感知与推理。工程核心是：**用 JetPack 刷机配好环境 → 用 TensorRT 把模型优化到能实时跑 → 管好功耗与散热 → 接好相机/传感器驱动**。

主线：**硬件选型 → JetPack 环境 → 模型部署（TensorRT/DeepStream）→ 功耗性能调优 → 外设驱动**。

```mermaid
flowchart TD
    A[Jetson 设备<br/>Nano/Orin] --> B[JetPack SDK<br/>L4T + CUDA + cuDNN + TRT]
    B --> C[模型部署]
    C --> C1[ONNX → TensorRT engine<br/>FP16/INT8 量化]
    C --> C2[DeepStream<br/>多路视频分析]
    C1 --> D[推理应用]
    C2 --> D
    A --> E[功耗管理<br/>nvpmodel 模式 / 散热]
    A --> F[外设驱动<br/>GMSL/USB 相机 CSI]
    E --> D
    F --> D
```

## JetPack 与开发环境

JetPack SDK 是刷机镜像 + 工具链套装：底层 L4T（Linux for Tegra，基于 Ubuntu）、CUDA、cuDNN、TensorRT、VPI（视觉性能库）以及多媒体 API。用 **SDK Manager** 在 x86 主机上刷机（NVIDIA 账号登录、选板卡与 JetPack 版本），刷完后板端是 Ubuntu 系统。

环境核验命令：`nvcc -V`（CUDA）、`dpkg -l | grep tensorrt`（TRT 版本）、`jetson_clocks --show` 或 `tegrastats`（实时看 CPU/GPU/内存/温度/功耗）。**JetPack 版本与 CUDA/cuDNN/TensorRT 强绑定**，跨版本升级要重装对应 wheel（如 PyTorch 需装 NVIDIA 官方 Jetson 版，不是 PyPI 通用版）。

## 模型部署：TensorRT 与量化

端侧算力有限，直接用 PyTorch 推理往往跑不满实时。标准做法是导出 **ONNX** 再转 **TensorRT engine**：TensorRT 做层融合、精度校准、内核自动选择，显著提速。精度可用 FP32/FP16/INT8；INT8 需要校准数据集标定量化参数，速度快 but 精度可能掉，需评估。

```bash
# ONNX 转 TensorRT engine（trtexec 官方工具）
trtexec --onnx=model.onnx --saveEngine=model.engine \
        --fp16 --workspace=2048

# INT8（需校准）
trtexec --onnx=model.onnx --saveEngine=model.int8.engine \
        --int8 --calib=calib.cache
```

部署时用 `tensorrt` Python/C++ API 加载 engine、建 context、异步执行。**多模型/多路视频**场景用 DeepStream（基于 GStreamer），一条 pipeline 完成解码→推理→追踪→输出，避免手写多线程。

## 功耗与性能模式

Jetson 是功耗受限平台，**性能/功耗/温度**必须平衡：
- `sudo nvpmodel -m <mode>` 切换功率模式（如 Orin 的 15W/25W/MAXN），模式越低越省电但算力越弱；
- `sudo jetson_clocks` 锁频到最大（跑分/极限性能用，但发热耗电大，长期运行慎用）；
- 散热：`tegrastats` 监控温度，过热会降频（thermal throttling），需散热片/风扇；
- 内存：统一内存架构，CPU/GPU 共享，注意显存占用（Orin Nano 只有 4/8GB）。

| 平台 | 算力(TOPS) | 典型场景 |
| --- | --- | --- |
| Nano | ~0.5 | 入门、轻量视觉 |
| Orin Nano | 20~40 | 中小模型感知 |
| Orin NX | 70~100 | 多路感知/机器人 |
| AGX Orin | 200+ | 高阶自动驾驶/L4 |

## 传感器驱动

机器人/自动驾驶常接 GMSL/FPD-Link 相机（通过 CSI）或 USB 相机，还有 IMU/LiDAR。CSI 相机用 **v4l2** 或 NVIDIA 的 `nvarguscamerasrc`（GStreamer）采集；GMSL 相机常需厂商驱动 + 设备树配置。VPI 提供硬件加速的图像预处理（resize/光流/立体匹配），把预处理从 GPU 卸载到专用硬件（ISP/PVA）可省算力。采集→推理→控制要和 `ros2_control`（见 `robot-sdk`）打通，注意时间戳同步与零拷贝。

## 代码：TensorRT 推理骨架

```python
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit   # 初始化 CUDA context

logger = trt.Logger(trt.Logger.WARNING)
with open("model.engine", "rb") as f:
    engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())

ctx = engine.create_execution_context()
# 绑定输入输出 buffer（实际需按 engine 的 binding 维度分配）
h_in = cuda.pagelocked_empty(trt.volume(engine.get_binding_shape(0)), dtype=trt.nptype(trt.float32))
d_in = cuda.mem_alloc(h_in.nbytes)
stream = cuda.Stream()
# 推理：H2D → execute_async → D2H
# cuda.memcpy_htod_async(d_in, h_in, stream)
# ctx.execute_async_v3(stream.handle)
```

## 面试追问链

- **Q：为什么边缘部署要转 TensorRT？** → 层融合、精度量化、内核自动调优，比原生框架推理快数倍、延迟低。
- **Q：INT8 量化为什么需要校准？** → 要把浮点激活范围映射到 8 位，校准集统计分布以定标度，避免精度大幅下降。
- **Q：`nvpmodel` 和 `jetson_clocks` 区别？** → 前者切功耗模式（长期策略），后者锁频到最大（短期性能，发热大）。
- **Q：Jetson 为什么会降频？** → 温度过高触发 thermal throttling 保护，需改善散热。
- **Q：PyTorch 在 Jetson 为什么不能直接 pip 装？** → 需要匹配 JetPack/CUDA 的 NVIDIA 官方 Jetson wheel，通用 PyPI 包架构/依赖不匹配。
- **Q：多路视频推理怎么优化？** → 用 DeepStream  pipeline 批量解码+推理+追踪，共享底层硬件解码器，避免重复开销。
- **Q：Jetson 和云端训练的关系？** → 云端训练大模型→导出→端侧量化部署，端侧只做推理（见 `dist-train`/`mlops`）。
- **Q：如何测端侧真实 FPS？** → 用 `tegrastats` 看利用率 + 应用内计时（含预处理/推理/后处理端到端），注意功耗模式固定后测。

## 推荐学习资源

- [NVIDIA Jetson 开发者中心](https://developer.nvidia.com/embedded/jetson-developer-kit)
- [TensorRT 文档](https://docs.nvidia.com/deeplearning/tensorrt/)
- [DeepStream SDK](https://developer.nvidia.com/deepstream-sdk)

## 关联技能点

→ `cuda`（GPU 计算基础）、`robot-sdk`（机器人本体控制）、`carla`（仿真验证）、`t2i`/`cv-det`（端侧推理的模型来源）、`mlops`（模型部署流水线）
