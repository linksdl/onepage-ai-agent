+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ONNX/TensorRT"
skill_id = "onnx-trt"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 2
description = "ONNX 导出转换与 TensorRT/TensorRT-LLM 引擎、OpenVINO、INT8 量化与部署优化，含转换流程、对比表、代码与面试追问链。"
math = false
+++

# onnx-trt

> **等级**：进阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`onnx-trt`

## 技能概述

训练好的模型要落地，必须跨过"框架 → 部署引擎"这道坎。ONNX 作为中间表示把 PyTorch 等训练框架的模型导出为标准格式，再由 TensorRT（NVIDIA GPU）、OpenVINO（Intel CPU/GPU）等推理引擎做图优化、算子融合、精度量化，生成高性能推理引擎。这是推理部署链路的核心。

主线：**导出 ONNX → 图优化/算子融合 → 精度转换（FP16/INT8）→ 引擎构建 → 推理与调优**。

```mermaid
flowchart TD
    A[PyTorch 模型] --> B[导出 ONNX<br/>固定 shape / dynamic axes]
    B --> C[ONNX Simplifier 简化]
    C --> D{目标硬件}
    D -->|NVIDIA GPU| E[TensorRT 引擎<br/>层融合 + 精度校准]
    D -->|Intel| F[OpenVINO IR]
    D -->|LLM| G[TensorRT-LLM]
    E & F & G --> H[推理服务 + 性能调优]
```

## ONNX 导出要点

- **追踪 vs 脚本**：`torch.onnx.export` 用 observability，控制流会被固定；动态结构用 scripting 或动态轴。
- **dynamic_axes**：batch/序列长度设动态轴，避免多份引擎。
- **算子支持**：自定义算子需注册 symbolic；导出后用 onnx.checker 校验、onnxsim 简化。

## 推理引擎对比

| 引擎 | 硬件 | 特点 |
|---|---|---|
| TensorRT | NVIDIA GPU | 层融合、kernel 自动调优、INT8/FP16 |
| TensorRT-LLM | NVIDIA GPU | LLM 专用：KV cache、in-flight batching、量化 |
| OpenVINO | Intel CPU/iGPU/VPU | 跨平台、CPU 推理优化 |
| ONNX Runtime | 多平台 | 通用、易集成 |

## 精度量化

- **FP16**：几乎无损、吞吐翻倍。
- **INT8**：需要校准（calibration）确定量化范围，用代表性数据集统计激活分布；精度损失可控、吞吐再提升。
- **TensorRT INT8 校准**：Entropy/MinMax 校准方法，校准集要覆盖真实分布。

## 代码：PyTorch 导出 ONNX + TensorRT 推理骨架

```python
import torch
# 1. 导出 ONNX
dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(model, dummy, 'model.onnx',
                  input_names=['input'], output_names=['output'],
                  dynamic_axes={'input': {0: 'batch'}},
                  opset_version=17)

# 2. TensorRT 构建引擎（用 trtexec 或 Python API）
# trtexec --onnx=model.onnx --saveEngine=model.plan --fp16 --int8 --calib=calib.cache

# 3. 推理
import tensorrt as trt
# ... 加载 plan、创建 context、copy 输入输出、execute ...
```

## 面试追问链

- **Q：为什么要导出 ONNX 而不是直接部署 PyTorch？** → ONNX 是标准中间表示，解耦训练框架；推理引擎能针对硬件做图优化和量化，性能远超原生 PyTorch。
- **Q：ONNX 动态轴的作用？** → 让同一引擎支持不同 batch/序列长度，避免为每种 shape 生成单独引擎。
- **Q：TensorRT 如何加速？** → 层融合（减少 kernel launch）、精度校准（INT8/FP16）、kernel 自动选择、显存优化。
- **Q：INT8 量化为什么需要校准集？** → 要统计激活值的分布范围来确定量化缩放因子；校准集需代表真实数据分布，否则精度损失大。
- **Q：TensorRT-LLM 相比通用 TensorRT 的特别之处？** → 针对 LLM 优化 KV cache 管理、in-flight batching、分页注意力与权重/激活量化，支持大模型高效服务。

## 推荐学习资源

- [ONNX 官方文档](https://onnx.ai/onnx/intro/)
- [NVIDIA TensorRT 文档](https://docs.nvidia.com/deeplearning/tensorrt/)
- [TensorRT-LLM 文档](https://nvidia.github.io/TensorRT-LLM/)

## 关联技能点

→ `quant`、`pt-amp`、`vllm`、`infer-kv`、`simd`、`edge-infer`

