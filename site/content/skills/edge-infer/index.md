+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "端侧推理框架"
skill_id = "edge-infer"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "端侧推理框架：MLC-LLM/MNN/llama.cpp/ExecuTorch/Ollama 与 NPU 适配，量化、算子融合与跨平台部署，含对比表与面试追问链。"
math = false
+++

# 端侧推理框架

> **等级**：进阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`edge-infer`

## 技能概述

端侧推理指在**资源受限的设备**（手机、嵌入式、PC、车机）上运行模型，追求低时延、低功耗、离线可用与隐私。与云端相比，端侧算力/内存/带宽都有限，核心手段是**模型压缩（量化/剪枝）+ 算子融合 + 针对硬件后端的代码生成**。框架生态按目标分：通用 DNN（MNN/TNN/ExecuTorch）、LLM 专用（llama.cpp/MLC-LLM/Ollama）、NPU 厂商栈（高通 QNN、Apple Core ML、联发科 NeuroPilot）。

主线：**模型导出 → 量化压缩 → 算子融合/代码生成 → 硬件后端适配 → 实测调优**。

```mermaid
flowchart TD
    A[训练模型 PyTorch] --> B[导出中间表示<br/>ONNX/TorchScript]
    B --> C[量化 INT4/INT8<br/>GPTQ/AWQ/INT8]
    C --> D[算子融合 + 常量折叠]
    D --> E{目标硬件?}
    E -->|CPU/x86-ARM| F[llama.cpp/MNN<br/>手写kernel+SIMD]
    E -->|GPU/Android| G[MLC-LLM<br/>TVM代码生成]
    E -->|NPU| H[QNN/Core ML<br/>厂商SDK]
    F & G & H --> I[端侧App集成<br/>实测时延/功耗]
```

## 关键技术

- **量化**：把 FP16/FP32 权重压成 INT8/INT4，减显存、提访存效率。LLM 常用 GPTQ/AWQ（权重 4bit）+ KV Cache 量化；端侧 NPU 多为 INT8；
- **算子融合**：把 LayerNorm+MatMul+激活等融合成一个 kernel，减少中间张量的访存和调度开销；
- **KV Cache 管理**：端侧内存紧张，用分页/量化/滑动窗口（见 `llm-system`、`cost-ctrl`）控制增长；
- **代码生成**：MLC-LLM 基于 TVM/Apache TVM Unity，为不同 GPU/CPU 后端自动生成优化 kernel，避免手写每种硬件；
- **内存映射（mmap）**：llama.cpp 用 mmap 加载 GGUF 模型，按需换页，降低启动内存占用。

## 框架对比

| 框架 | 定位 | 后端 | 特点 |
| --- | --- | --- | --- |
| llama.cpp | LLM CPU/混合推理 | x86/ARM(NEON)、CUDA、Metal | GGUF 格式、纯 C/C++、生态最广 |
| MLC-LLM | LLM 跨平台 GPU | Vulkan/Metal/CUDA/WebGPU | TVM 代码生成、支持手机 GPU 与浏览器 |
| MNN | 通用 DNN（阿里） | CPU/GPU/NPU | 移动端成熟、算子全、支持量化 |
| ExecuTorch | PyTorch 官方端侧 | CPU/XNNPACK/Core ML | 与 PyTorch 生态无缝、`.pte` 格式 |
| Ollama | LLM 本地服务封装 | 基于 llama.cpp | 一条命令跑模型、带模型管理与 API |
| Core ML / QNN | 厂商 NPU | Apple ANE / 高通 Hexagon | 极致能效、需厂商工具链转换 |

## 端侧部署流程（以 LLM 为例）

```bash
# llama.cpp：量化模型并本地推理
./quantize model-f16.gguf model-q4_k_m.gguf Q4_K_M
./main -m model-q4_k_m.gguf -p "你好" -n 128 -t 4
```

1. **选模型**：优先小参数（0.5B~7B）+ 端侧优化版本（如 Qwen2.5-3B、Phi）；
2. **转格式**：HF → GGUF（llama.cpp）或 `.pte`（ExecuTorch）或 `.tflite`（TensorFlow Lite）；
3. **量化**：Q4_K_M 是 LLM 常见平衡点，NPU 走 INT8；
4. **集成**：移动端通过 JNI/Swift 绑定，PC 端直接命令行/API；
5. **实测**：关注首 token 延迟、token/s、内存峰值、功耗与发热（会触发降频）。

## 面试追问链

1. **Q**：端侧推理和云端推理优化重点有何不同？
   **A**：云端追求高并发吞吐（连续批处理、KV 分页），端侧单用户、内存和功耗受限，更依赖量化压缩、算子融合与针对特定芯片的 kernel 优化。
2. **Q**：为什么 NPU 能效高但适配难？
   **A**：NPU 为固定算子/精度设计，能效高；但算子支持有限、工具链碎片化，模型需按厂商要求转换与量化，新算子支持滞后。
3. **Q**：GGUF 的 mmap 有什么好处？
   **A**：不必把整个模型加载进内存，按需从磁盘换页，显著降低启动内存，多进程可共享同一份物理页。
4. **Q**：INT4 量化为什么常配 anthropomorph 的 per-group 量化？
   **A**：per-group / per-channel 量化对每组权重用独立的缩放因子，能更好覆盖不同的权重分布，比 per-tensor 精度损失小；group size（如 32/128）是精度与开销的权衡。

## 推荐学习资源

- [llama.cpp GitHub](https://github.com/ggml-org/llama.cpp)
- [MLC-LLM 文档](https://llm.mlc.ai/docs/)
- [MNN GitHub](https://github.com/alibaba/MNN)
- [PyTorch ExecuTorch](https://pytorch.org/executorch/)
- [Ollama 官网](https://ollama.com/)
- [GGUF 格式说明](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)

## 关联技能点

`llm-system`（推理系统）、`latency-tuning`（时延吞吐调优）、`quantization`（模型量化）、`triton`（kernel 优化）、`simd`（向量化）、`cost-ctrl`（成本治理）、`jetson`（边缘计算硬件）、`cpp-perf`（C++ 性能调优）。
