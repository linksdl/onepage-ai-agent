+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "语音识别"
skill_id = "asr"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "语音识别 ASR：声学特征、CTC/Attention/Transducer 端到端架构、Whisper 与流式识别、热词与领域适配，含对比表与面试追问链。"
math = true
+++

# 语音识别

> **等级**：进阶 ｜ **子领域**：多模态 ｜ **技能 ID**：`asr`

## 技能概述

语音识别（ASR）把音频转成文字，是语音助手、字幕、语音输入的基础。传统方法分声学模型+语言模型+发音词典，现代主流是**端到端**架构（CTC / Attention Encoder-Decoder / Transducer），Whisper 用大规模弱监督数据做通用鲁棒识别。工程难点是**流式识别**（边说边出字）、热词增强、噪声/口音鲁棒性。

主线：**声学特征 → 端到端架构（CTC/AED/RNN-T）→ Whisper → 流式与热词 → 评估**。

```mermaid
flowchart TD
    A[音频波形] --> B[声学特征<br/>Mel频谱 / FBANK]
    B --> C{端到端架构}
    C --> C1[CTC<br/>帧级对齐 单调]
    C --> C2[Attention Enc-Dec<br/>非自回归/自回归]
    C --> C3[RNN-T/Transducer<br/>流式 联合建模]
    C --> D[Whisper<br/>大规模多任务 Transformer]
    D --> E[文本输出]
    C1 & C2 & C3 --> E
    E --> F[工程: 流式/热词/领域适配]
    F --> G[评估 WER/CER]
```

## 声学特征

原始波形先转成**Mel 频谱图**（人耳感知相关的频域表示）或 FBANK、MFCC。通常用 25ms 窗、10ms 步长做 STFT，再过 Mel 滤波器组。这是 ASR 模型的标准输入。

## 端到端架构

**CTC（Connectionist Temporal Classification）**：引入 blank 符号，允许帧与字符单调对齐，用前向-后向算法求和所有合法对齐的概率，损失 $L=-\log p(\mathbf{y}|\mathbf{x})$。优点简单、可流式；缺点条件独立假设、不能注意力对齐。

**Attention Encoder-Decoder（AED / Listen-Attend-Spell）**：编码器把声学序列编码，解码器经注意力自回归生成文字，对齐灵活、精度高；但非单调、难流式（需等完整输入）。

**RNN-T / Transducer**：编码器 + 预测网络 + 联合网络，显式联合声学与语言信息，天然支持**流式**（逐帧输出），工业界（Google）主流。

| 架构 | 对齐 | 流式 | 特点 |
| --- | --- | --- | --- |
| CTC | 单调 | 支持 | 简单、条件独立 |
| AED/Attention | 灵活 | 难 | 精度高、非单调 |
| RNN-T | 单调联合 | 天然支持 | 工业流式主流 |

## Whisper 与大模型 ASR

**Whisper** 用 68 万小时弱监督音频训练的大型 Transformer（encoder-decoder），多语言、抗噪、鲁棒，还能做翻译/语音活动检测。它把任务统一成 "transcribe/translate + 条件 token" 的多任务格式。不足：非流式（需整段输入）、大模型延迟高，实时场景需流式变体或专用模型（如 Conformer-CTC/streaming Whisper）。

## 工程要点

- **流式识别**：用 chunk-based 编码、因果卷积/注意力、CTC/RNN-T 前缀解码，权衡延迟与准确率（等待更多上下文更准但更慢）；
- **热词/领域适配**：把领域词（人名/术语）注入解码（热词 boosting、上下文偏置），或用领域数据微调；
- **VAD（语音活动检测）**：先切出有人声的片段再识别，省算力、提准确率；
- **hookword/关键词唤醒**：见 `asr`/`audio-lm`。

评估用 **WER（词错误率）**（中文用 CER 字错误率）：$WER=(S+D+I)/N$（替换+删除+插入 / 总词数）。

## 代码：Whisper 推理

```python
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

mid = "openai/whisper-small"
model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, torch_dtype=torch.float16)
proc = AutoProcessor.from_pretrained(mid)

# 概念：加载音频 → 提取特征 → 生成文字
# audio = load_audio("speech.wav", sampling_rate=16000)
inputs = proc(audio, sampling_rate=16000, return_tensors="pt")
ids = model.generate(inputs.input_features, language="chinese", task="transcribe")
print(proc.batch_decode(ids, skip_special_tokens=True)[0])
```

## 面试追问链

- **Q：CTC 的 blank 符号作用？** → 允许帧不对应字符（重复/空白），解决输入输出长度不等的对齐问题。
- **Q：CTC 和 Attention 架构区别？** → CTC 单调可流式但有条件独立假设；Attention 对齐灵活精度高但难流式。
- **Q：为什么 RNN-T 适合流式？** → 逐帧联合声学编码与已生成文本，无需等完整输入即可输出。
- **Q：Whisper 为什么鲁棒？** → 大规模多语言弱监督训练、多任务格式、抗噪能力强。
- **Q：Whisper 为什么难做实时？** → 需整段输入的非流式架构、大模型延迟高，需流式变体。
- **Q：什么是热词增强？** → 把领域专有词注入解码偏置，提升其识别概率（人名/术语/产品名）。
- **Q：WER 怎么算？** → (替换+删除+插入)/总词数，中文常用 CER。
- **Q：Mel 频谱为什么作输入？** → 模拟人耳听觉的非线性频率感知，压缩信息、突出语音特征。

## 推荐学习资源

- [Whisper 论文](https://arxiv.org/abs/2212.04356)
- [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/)
- [CTC 论文](https://dl.acm.org/doi/10.1145/1142953.1142987)

## 关联技能点

→ `audio-lm`（音频大模型）、`tts`（语音合成）、`omni`（全模态）、`tf-attention`（注意力机制）、`asr`→`data-aug`（音频增强）、`nlp-cls`（语言模型基础）
