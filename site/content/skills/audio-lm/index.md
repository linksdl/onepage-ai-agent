+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "音频语言模型"
skill_id = "audio-lm"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "音频语言模型：音频 token 化（SoundStream/EnCodec）、语音对话架构（SpeechGPT/Qwen-Audio）、实时语音交互与音频理解生成，含对比表与面试追问链。"
math = false
+++

# 音频语言模型

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`audio-lm`

## 技能概述

音频语言模型把声音当作一种"语言"来建模——核心是**音频 token 化**：用神经音频编解码器（SoundStream/EnCodec）把波形离散成一串 token，就能像文本 token 一样喂给语言模型，实现语音理解、生成、语音对话。GPT-4o 的语音、SpeechGPT、Qwen-Audio 都是这条路线。它让模型"听懂"和"说出"，走向自然语音交互。

主线：**音频 token 化 → 架构范式 → 语音对话 → 实时交互 → 与 ASR/TTS 对比**。

```mermaid
flowchart TD
    A[音频波形] --> B[神经音频 codec<br/>SoundStream/EnCodec]
    B --> C[离散音频 token<br/>残差量化 RVQ]
    C --> D[语言模型<br/>自回归建模 token]
    D --> E[输出音频 token]
    E --> F[codec 解码 → 波形]
    D --> G[文本 token 交错<br/>语音对话]
    H[Whisper 特征] --> D
```

## 音频 Token 化

**神经音频编解码器**（SoundStream、EnCodec、DAC）把波形压缩成离散 token：编码器提取连续表示，用**残差向量量化（RVQ）**把连续向量映射多个码本的组合，得到离散 token 序列；解码器从 token 重建波形。关键权衡：码本大小/量化层数决定重建质量与 token 率（每秒 token 数）——token 率越低，LLM 建模越省上下文，但音质可能降。

## 架构范式

- **语音理解**：音频 codec/Whisper 特征 → 投影到 LLM 空间 → LLM 做识别/问答（见 `asr`/`omni`）；
- **语音生成**：LLM 自回归生成音频 token → codec 解码成波形（类似 `tts` 但更统一）；
- **语音对话**：文本 token 与音频 token 在同一序列里交错建模，模型能直接听语音、生成语音回复（SpeechGPT/GLM-4-Voice），保留语气/情感。

**优势**：端到端统一建模，比"ASR→LLM→TTS"级联延迟低、信息损失少（语气/情感不丢）。

## 实时语音交互

实时对话要求**低延迟**（端到端几百 ms）：流式 ASR 边听边识别、音频 token 流式生成、边生成边解码播放（无需等整句）。工程上要处理**全双工**（同时听和说）、打断（用户说话时模型停止）、回声消除、端侧部署（见 `jetson`/`simd`）。

| 方案 | 延迟 | 信息保留 |
| --- | --- | --- |
| 级联 ASR+LLM+TTS | 高 | 丢语气/情感 |
| 音频 LM 端到端 | 低 | 保留韵律/情感 |

## 代码：音频 token 概念

```python
# 概念示意：用 EnCodec 把音频离散化为 token
# from encodec import EncodecModel
# model = EncodecModel.encodec_model_24khz()
# audio = load_wav("speech.wav")                 # [1, T]
# encoded = model.encode(audio.unsqueeze(0))     # RVQ 量化结果 [B, q, T']
# tokens = encoded[0][0]                          # 离散 token [q, T'] → 喂给 LM
# wav = model.decode(encoded)                     # token → 波形
print("音频 token 化：波形 → 离散 token → LM 建模 → 生成 → 波形")
```

## 面试追问链

- **Q：为什么要把音频 token 化？** → 离散 token 能像文本一样被语言模型自回归建模，统一理解与生成。
- **Q：RVQ 残差向量量化是什么？** → 用多层码本逐级量化残差，少量 token 组合表达丰富声学细节，压缩率高。
- **Q：音频 LM 和 ASR+TTS 级联区别？** → 端到端延迟低、保留语气/情感；级联模块化解耦但信息损失、延迟高。
- **Q：语音对话为什么难实时？** → 需流式识别/生成、全双工、打断处理、低延迟编解码。
- **Q：token 率高低有什么权衡？** → 低 token 率省 LLM 上下文、延迟低，但音质可能下降；高则反之。
- **Q：音频 LM 怎么做语音生成？** → LLM 自回归生成音频 token，codec 解码器重建波形。
- **Q：音频 token 和文本 token 能混用吗？** → 可以，语音对话模型把二者交错在同一序列建模，实现语音输入输出。
- **Q：音频 LM 的应用？** → 语音助手、实时翻译、语音克隆、多模态对话（见 `asr`/`tts`/`omni`）。

## 推荐学习资源

- [SoundStream 论文](https://arxiv.org/abs/2107.03312)
- [EnCodec 论文](https://arxiv.org/abs/2210.13438)
- [SpeechGPT 论文](https://arxiv.org/abs/2305.11000)

## 关联技能点

→ `asr`（语音识别）、`tts`（语音合成）、`omni`（全模态）、`embedding`（离散表征）、`distill`（codec 压缩）、`jetson`（端侧部署）
