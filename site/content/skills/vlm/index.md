+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLM"
skill_id = "vlm"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "视觉语言模型 VLM：视觉编码器 + 投影层 + LLM 架构、两阶段训练、高分辨率与视觉 token 压缩、评测与代表模型，含代码与面试追问链。"
math = false
+++

# VLM（视觉语言模型）

> **等级**：进阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`vlm`

## 技能概述

视觉语言模型（VLM）让大语言模型"看懂图像"——标准架构是**视觉编码器（ViT）+ 投影层（Projector）+ LLM**：图像经视觉编码器变成视觉 token，投影到 LLM 的词嵌入空间，和文本 token 拼在一起输入 LLM，就能做看图问答、描述、推理。LLaVA 是开源代表。它与 `omni`（全模态）、`vla`（视觉语言动作）一脉相承。

主线：**架构三件套 → 视觉-语言对齐训练 → 视觉 token 与高分辨率 → 评测与幻觉**。

```mermaid
flowchart TD
    A[图像] --> B[视觉编码器 ViT<br/>见 vit]
    B --> C[视觉 token 序列]
    C --> D[投影层 Projector<br/>MLP/Q-Former/Perceiver]
    D --> E[视觉 embedding<br/>对齐到词嵌入空间]
    F[文本] --> G[Tokenizer → 文本 token]
    E & G --> H[拼接 → LLM]
    H --> I[输出: 描述/问答/推理]
    J[训练两阶段] --> J1[阶段1 对齐<br/>冻结ViT+LLM 训Projector]
    J --> J2[阶段2 指令微调<br/>微调LLM/全参]
```

## 架构三件套

1. **视觉编码器**：通常用 CLIP ViT（见 `vit`/`embedding`），把图像切成 patch 编码成视觉 token，自带图文对齐先验；
2. **投影层（Projector/Connector）**：把视觉 token 的维度映射到 LLM 词嵌入维度。简单线性/MLP（LLaVA）、Q-Former（BLIP-2，压缩 token）、Perceiver Resampler（Flamingo）——投影层设计决定信息传递效率与 token 数；
3. **LLM**：基座语言模型（LLaMA/Qwen 等），负责理解与生成。

## 训练两阶段

- **阶段一（对齐预训练）**：冻结 ViT 与 LLM，只训投影层，用图文对（Image-Caption）让视觉 token 对齐到语言空间——少量数据即可；
- **阶段二（视觉指令微调）**：用视觉问答/指令数据微调 LLM（LoRA 或全参），教会模型按指令回答关于图像的问题（见 `sft`/`lora`）。

高质量视觉指令数据是关键（LLaVA 用 GPT-4 生成）。还有偏好对齐（DPO/RLHF，见 `dpo`）减少幻觉。

## 视觉 Token 与高分辨率

视觉 token 数量直接影响上下文长度与算力：一张图可能几百 token。**高分辨率图像**处理：切图 tiling（切成多个子图分别编码）、动态分辨率、 token 压缩（Q-Former/Perceiver/像素 shuffle 减少 token）。要平衡细节（高分辨率看得清小字/小物体）与成本（token 多）。

**位置/交错**：多图与图文交错输入时要加图像位置标记（`<image>` token）区分。

## 评测与幻觉

评测基准：VQAv2（视觉问答）、COCO Caption（描述）、MMMU/MMBench（多模态理解）、POPE（幻觉评测）。**幻觉**是 VLM 主要问题——描述图中不存在的物体/属性，缓解手段：高质量数据、对齐训练、对比解码、事实一致性约束。

| 模型 |  projector | 特点 |
| --- | --- | --- |
| LLaVA | MLP | 简单、开源可复现 |
| BLIP-2 | Q-Former | token 压缩强 |
| Flamingo | Perceiver | 多图/视频、少样本强 |
| Qwen-VL | 压缩投影 | 中文强、高分辨率 |

## 代码：LLaVA 推理骨架

```python
from transformers import AutoProcessor, LlavaForConditionalGeneration
import torch

mid = "llava-hf/llava-1.5-7b-hf"
model = LlavaForConditionalGeneration.from_pretrained(
    mid, torch_dtype=torch.float16, device_map="auto")
proc = AutoProcessor.from_pretrained(mid)

prompt = "USER: <image>\n描述这张图。ASSISTANT:"
inputs = proc(text=prompt, images=image, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=128)
print(proc.decode(out[0], skip_special_tokens=True))
```

## 面试追问链

- **Q：VLM 三大组件？** → 视觉编码器（ViT）+ 投影层 + LLM；图像转视觉 token 对齐到语言空间后输入 LLM。
- **Q：投影层为什么必要？** → 视觉特征维度/分布与词嵌入不匹配，投影层做桥接对齐。
- **Q：为什么要两阶段训练？** → 先对齐模态（少量图文对训 projector），再学指令任务（视觉指令微调），直接全训不稳定。
- **Q：Q-Former/Perceiver 的作用？** → 压缩视觉 token 数量，降低 LLM 上下文成本、提效率。
- **Q：高分辨率图像怎么处理？** → 切图 tiling / 动态分辨率 / token 压缩，平衡细节与算力。
- **Q：VLM 幻觉是什么？怎么缓解？** → 描述图中不存在的东西；高质量数据、对齐、事实约束、对比解码。
- **Q：CLIP 在 VLM 里扮演什么角色？** → 常作视觉编码器，提供图文对齐先验（见 `embedding`/`omni`）。
- **Q：VLM 和 VLA 的区别？** → VLM 看懂图并回答；VLA 进一步输出动作控制机器人（见 `vla`）。

## 推荐学习资源

- [LLaVA 论文](https://arxiv.org/abs/2304.08485)
- [BLIP-2 论文](https://arxiv.org/abs/2301.12597)
- [Visual Instruction Tuning（LLaVA）项目页](https://llava-vl.github.io/)

## 关联技能点

→ `vit`（视觉编码器）、`omni`（全模态）、`vla`（视觉语言动作）、`embedding`（CLIP 对齐）、`sft`/`dpo`（对齐训练）、`t2i`（图像生成对照）
