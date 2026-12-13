+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "语音合成"
skill_id = "tts"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "语音合成：声道/扩散/自回归模型、声音克隆、情感控制与合规使用。"
math = true
+++

# 语音合成

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`tts`

## 技能概述

TTS（Text-to-Speech）把文本转换为自然语音，核心流程是文本前端、声学模型和声码器。现代系统从拼接/参数合成演进到自回归与扩散生成，能够控制音色、韵律、语速和情感。声音克隆能力必须以授权为前提，输出应加水印或可追溯标识，避免冒充与欺诈。

主线：**文本规范化 → 音素/韵律 → 声学特征 → 波形生成 → 质量与合规校验**。

```mermaid
flowchart TD
    A[文本] --> B[文本前端: 分词/多音字/数字]
    B --> C[音素序列 + 韵律标注]
    C --> D[声学模型: 自回归/扩散/Flow]
    D --> E[Mel 频谱/声学 token]
    E --> F[声码器/音频解码器]
    F --> G[波形输出]
    H[参考说话人 + 授权] --> D
    I[情感/风格控制] --> D
    G --> J[质量评测与安全标识]
```

## 核心机制

### 1. 文本前端

中文 TTS 的难点：
- 多音字：重、行、长等需结合上下文。
- 数字、日期、单位读法。
- 标点与停顿层级。
- 中英混排与专有名词。

前端错误会直接导致"读错字"，即使声学模型再强也无法修复。

### 2. 声学模型

- 自回归：逐帧/逐 token 生成，自然度高但延迟大。
- 非自回归/Flow：并行生成，速度快。
- 扩散声学模型：质量高，适合细粒度控制。
- 音频 token 化：与语言模型统一建模，适合语音对话。

### 3. 声码器

声码器把 Mel 频谱或离散音频 token 转成波形：
- 传统信号处理：稳定但音质有限。
- GAN 声码器：快，但可能有伪影。
- Diffusion 声码器：音质高，计算更重。

### 4. 声音克隆与情感控制

声音克隆依赖少量参考音频提取 speaker embedding。合规要求：
- 明确授权与用途范围。
- 不冒充他人进行欺诈。
- 输出加水印/元数据标识。
- 对敏感请求拒绝。

情感控制可通过 style token、自然语言指令、参考音频或 prosody 参数实现。

## 代码骨架

```python
def synthesize(text, speaker=None, style="neutral"):
    normalized = frontend.normalize(text)
    phonemes, prosody = frontend.g2p_prosody(normalized)
    cond = build_condition(speaker, style)
    acoustic = acoustic_model.generate(phonemes, prosody, cond)
    wav = vocoder.decode(acoustic)
    return watermark.attach(wav, metadata={"synthetic": True})
```

工程要点：
- 先评估可懂度再优化自然度。
- 用固定测试集监控多音字和韵律回归。
- 流式 TTS 要控制首包延迟和句尾自然度。
- 克隆声音必须做授权校验和审计。

## 对比表

| 方案 | 自然度 | 延迟 | 控制性 |
|---|---:|---:|---:|
| 拼接合成 | 低 | 低 | 低 |
| 参数合成 | 中 | 低 | 高 |
| 自回归神经 TTS | 高 | 高 | 中 |
| 非自回归/Flow | 中高 | 低 | 中 |
| 扩散 TTS | 高 | 中高 | 高 |

## 面试追问链

- **Q：中文 TTS 最常见的错误是什么？** → 多音字、数字读法和韵律停顿错误。
- **Q：自回归和非自回归 TTS 如何取舍？** → 自回归自然度高但延迟大；非自回归速度快但韵律可能弱。
- **Q：声码器的作用？** → 将声学特征转换成实际波形。
- **Q：声音克隆为什么需要合规？** → 可能被用于冒充、诈骗和侵犯人格权。
- **Q：如何控制情感？** → style token、自然语言描述、参考音频或显式 prosody 参数。
- **Q：如何评测 TTS？** → MOS、可懂度、说话人相似度、韵律自然度和流式首包延迟。

## 推荐学习资源

- [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/)
- [Whisper 论文 (arXiv:2212.04356)](https://arxiv.org/abs/2212.04356)
- [NaturalSpeech 2 (arXiv:2304.09135)](https://arxiv.org/abs/2304.09135)
- [VITS (arXiv:2106.06103)](https://arxiv.org/abs/2106.06103)

## 关联技能点

→ `asr`、`audio-lm`、`llm`、`edge-infer`、`vllm`、`prompt-eng`

