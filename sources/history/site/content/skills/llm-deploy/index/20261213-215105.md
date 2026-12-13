+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "大模型推理框架与部署"
skill_id = "llm-deploy"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 21:51"
version = 1
description = "大模型推理框架与部署：自回归解码与 KV 缓存、连续批处理、分页注意力、量化，以及主流推理框架对比。"
math = true
+++

# 大模型推理框架与部署

> **等级**：进阶 ｜ **子领域**：推理与部署 ｜ **技能 ID**：`llm-deploy`

## 概念

大语言模型推理是自回归过程：每生成一个 Token 都要把之前的全部 Token 重新送入模型。为了不重复计算，把每一层注意力的键和值缓存起来，这就是 **KV 缓存**。推理部署要解决三个问题：显存够不够、吞吐高不高、延迟低不低。

```mermaid
flowchart LR
    R[请求到达] --> Q[调度器<br/>连续批处理]
    Q --> P[块管理器<br/>把 KV 缓存切成固定大小的块]
    P --> M[模型前向<br/>分页注意力读取缓存]
    M --> O[输出一个 Token]
    O -- 未结束 --> Q
    O -- 结束 --> D[流式返回给客户端]
```

## KV 缓存的显存

对批次大小为 $B$、序列长度为 $S$ 的请求，KV 缓存占用的字节数为：

$$
2\times L\times H\times D\times B\times S\times b
$$

其中 $L$ 是层数，$H$ 是注意力头数，$D$ 是每头维度，$b$ 是每个元素的字节数，系数 2 对应键和值两项。序列越长、并发越多，缓存增长越快，它是长上下文推理的主要显存开销。

## 关键技术

| 技术 | 解决的问题 | 做法 |
|---|---|---|
| 连续批处理 | 请求长短不一，整批等待浪费算力 | 每一步调度，请求结束即移出，新请求即时加入 |
| 分页注意力（PagedAttention） | 缓存按最大长度预留造成碎片和浪费 | 借鉴操作系统分页，把缓存切成小块按需分配 |
| 量化 | 权重和缓存占用大 | 用 INT8、INT4 等低精度存储权重 |
| 多查询注意力 | 缓存随头数线性增长 | 多个查询头共享一组键值头 |
| 投机解码 | 逐个生成慢 | 小模型先起草多个 Token，大模型一次验证 |

## 主流框架

| 框架 | 定位 | 特点 |
|---|---|---|
| vLLM | 通用 GPU 推理服务 | 以分页attention 和连续批处理获得高吞吐 |
| TensorRT-LLM | NVIDIA GPU | 与硬件深度结合的优化 |
| llama.cpp | 本机和边缘设备 | 支持 CPU 与多种低精度量化 |
| ONNX Runtime、OpenVINO | 通用与特定硬件 | 跨平台部署经典网络和部分大模型 |

## 代码：用 vLLM 批量生成

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", dtype="float16", gpu_memory_utilization=0.9)
params = SamplingParams(temperature=0.7, top_p=0.9, max_tokens=256)
outputs = llm.generate(["介绍一下分页注意力。", "把这句话翻译成英文：今天天气很好。"], params)

for out in outputs:
    print(out.outputs[0].text)
```

`gpu_memory_utilization` 控制预留给模型权重和 KV 缓存的显存比例，批处理与调度由框架自动完成。

## 参考来源

- [Efficient Memory Management for Large Language Model Serving with PagedAttention（arXiv 2309.06180）](https://arxiv.org/abs/2309.06180)
- [vLLM 官方文档](https://docs.vllm.ai/)
