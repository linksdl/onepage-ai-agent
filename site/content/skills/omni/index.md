+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "全模态模型"
skill_id = "omni"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "全模态大模型：文本/图像/音频/视频统一建模、多模态架构（LLaVA/Qwen-VL/Gemini）、跨模态对齐与指令微调，含对比表与面试追问链。"
math = false
+++

# 全模态模型

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`omni`

## 技能概述

全模态（Omni-modal）模型把文本、图像、音频、视频统一到一个模型里理解和生成，代表如 GPT-4o、Gemini、Qwen-VL/Omni。它的目标是像人一样"看、听、说"——不再是几个独立模型拼接，而是在统一的表示空间里跨模态推理。核心工程是**模态编码器 + 连接器 + LLM 主干**的架构，以及跨模态对齐训练。

主线：**模态编码 → 对齐/连接器 → LLM 主干 → 指令微调 → 统一生成**。

```mermaid
flowchart TD
    A[输入] --> A1[文本 Tokenizer]
    A --> A2[图像 ViT/CLIP]
    A --> A3[音频 Whisper/Mel]
    A --> A4[视频 帧采样]
    A1 & A2 & A3 & A4 --> B[连接器<br/>MLP/Q-Former/Perceiver<br/>映射到LLM词嵌入空间]
    B --> C[LLM 主干<br/>统一自回归]
    C --> D[输出<br/>文本 / 图像token / 语音]
    D --> E[指令微调 + 对齐<br/>见 sft/rlhf]
```

## 架构范式

主流架构 = **模态编码器 + 连接器（Projector）+ LLM**：
- **视觉编码器**：ViT/CLIP 把图像切成 patch 得到视觉 token（见 `vit`/`embedding`）；
- **音频编码器**：Mel 频谱 + Whisper 类编码器得到音频 token；
- **连接器**：把各模态特征映射到 LLM 的词嵌入空间——简单线性层/MLP（LLaVA）或 **Q-Former**（BLIP-2）、Perceiver 重采样；
- **LLM 主干**：统一自回归建模所有模态 token。

**LLaVA** 用简单 MLP 映射视觉特征到 LLM 空间，简洁有效；**Qwen-VL/Omni**、**GPT-4o** 走向原生多模态（统一 token 空间端到端训练），能理解并生成图像/语音。

## 训练流程

1. **对齐预训练**：冻结 LLM 与视觉编码器，只训连接层（projection），让视觉特征对齐到语言空间（BLIP-2 的 Q-Former 阶段）；
2. **指令微调**：用多模态指令数据（图文问答、视频理解）微调，让模型听懂任务（见 `sft`）；
3. **偏好对齐**：DPO/RLHF 让回答符合人类偏好（见 `dpo`/`rlhf`）；
4. 全模态模型还需处理**模态平衡**（避免_text_主导）与**交错数据**（图文混排）。

## 关键技术

- **跨模态对齐**：对比学习（CLIP 式）让图像/文本嵌入对齐；
- **位置编码扩展**：视频帧加时序位置编码；
- **高分辨率处理**：切图（tiling）、动态分辨率避免细节丢失；
- **原生全模态**：Gemini/GPT-4o 从训练时就统一建模文本/图像/音频，而非后期拼接，响应更快、跨模态推理更强。

| 模型 | 模态 | 特点 |
| --- | --- | --- |
| LLaVA | 图+文 | 简单投影对齐、开源可复现 |
| Qwen-VL | 图+文 | 中文强、高分辨率 |
| GPT-4o / Gemini | 文+图+音+视频 | 原生全模态、端到端 |
| CLIP | 图+文 | 对比对齐、embedding 基础 |

## 代码：多模态输入骨架

```python
from transformers import AutoProcessor, AutoModelForCausalLM
import torch

mid = "Qwen/Qwen2.5-VL-3B-Instruct"
proc = AutoProcessor.from_pretrained(mid)
model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype="auto", device_map="auto")

msgs = [{"role": "user", "content": [
    {"type": "image", "image": "cat.jpg"},
    {"type": "text", "text": "图里是什么？"}]}]
inputs = proc.apply_chat_template(msgs, return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=64)
print(proc.batch_decode(out, skip_special_tokens=True)[0])
```

## 面试追问链

- **Q：多模态大模型怎么把图像接入 LLM？** → 视觉编码器提特征，经投影层/连接层映射到 LLM 的词嵌入空间，作为特殊 token 输入。
- **Q：为什么先训连接层再指令微调？** → 先对齐模态空间（少量数据），再教任务，避免直接全量微调不稳定。
- **Q：CLIP 的作用？** → 对比学习对齐图文嵌入，常作视觉编码器/对齐初始化（见 `embedding`）。
- **Q：原生全模态和拼接式区别？** → 原生从训练起统一建模各模态、端到端、跨模态推理强；拼接式后期接适配器，灵活但对齐弱。
- **Q：视频理解怎么处理时序？** → 帧采样 + 时序位置编码，或时序注意力聚合（见 `video-underst`）。
- **Q：高分辨率图像怎么处理？** → 切块 tiling / 动态分辨率，避免下采样丢失细节。
- **Q：模态不平衡怎么解决？** → 数据配比调整、损失加权、门控，防止文本 dominates。
- **Q：全模态模型的应用？** → 视觉问答、视频理解、语音对话、GUI Agent、机器人多模态感知（见 `vla`/`omni`）。

## 推荐学习资源

- [LLaVA 论文](https://arxiv.org/abs/2304.08485)
- [BLIP-2 论文](https://arxiv.org/abs/2301.12597)
- [Qwen-VL 技术报告](https://arxiv.org/abs/2308.06689)

## 关联技能点

→ `embedding`（CLIP 对齐）、`llava`/`vla`（视觉语言动作）、`sft`/`dpo`（对齐）、`video-underst`（时序）、`asr`/`tts`（音频模态）、`mm-fusion`（传感器级融合）
