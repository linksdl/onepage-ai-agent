+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "小模型专训"
skill_id = "slm"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 19:20"
version = 3
description = "小语言模型 SLM：1B-7B 高质量数据精选、Phi/Qwen/Llama 小模型、蒸馏与裁剪、端侧部署与够用即好的取舍，含对比表与面试追问链。"
math = true
+++

# 小模型专训

> **等级**：进阶 ｜ **子领域**：轻量化与压缩 ｜ **技能 ID**：`slm`

## 技能概述

小语言模型（SLM，通常指 1B–7B 参数）的思路和大模型"堆规模"相反：**用精心筛选的高质量数据 + 充分训练，让小模型在特定能力上逼近大模型**。代表如微软 Phi 系列（"教科书级"数据）、Qwen2.5-3B/7B、Llama-3.2-3B。优势是推理便宜、延迟低、可端侧部署、可私有化，适合垂域与资源受限场景。

主线：**为什么小模型可行（数据质量 > 规模）→ 数据精选与合成 → 训练/蒸馏 → 量化部署 → 与大模型的取舍**。

```mermaid
flowchart TD
    A[大模型能力] -->|蒸馏/合成数据| B[高质量数据集<br/>教科书级/去重/难度分层]
    B --> C[训练 1B-7B 模型]
    C --> C1[预训练<br/>充分 token]
    C --> C2[SFT 指令微调]
    C --> C3[知识蒸馏<br/>teacher→student]
    C1 & C2 & C3 --> D[SLM]
    D --> E[量化 INT8/INT4<br/>见 lora/压缩]
    E --> F[端侧/私有化部署]
    F --> G[够用即好<br/>垂域专用]
```

## 为什么小模型可行

核心洞察（Phi 论文）：**模型能力上限很大程度由数据质量决定，而非单纯参数量**。用过滤后的高质量语料（教科书、代码、经过验证的推理链）训练的小模型，在常识/数学/代码上能匹敌用海量低质语料训练的大得多的模型。此外小模型**过拟合风险更低、训练/推理成本呈平方级下降**，且便于快速迭代与部署。

## 数据精选与合成

数据是小模型的胜负手：
- **质量过滤**：去重（MinHash/SimHash）、启发式规则（长度/语言/质量分类器）、去毒去隐私；
- **数据类型**：教科书/百科/代码/经过验证的数学推理（如 Phi 用"教科书式"语料）；
- **合成数据**：用强模型（GPT-4 级）生成高质量指令/解释/推理链，再筛选（见 `data-synth`），把大模型能力"压缩"进小模型；
- **难度与分布**：覆盖多样任务、合理难度分层、避免单一来源偏置。

训练策略：充分预训练（小模型可训练更多 epoch 而不易过拟合）→ SFT 指令对齐 → 偏好对齐（DPO/RLHF，见 `rlhf`/`dpo`）→ 知识蒸馏（teacher 的 logits 或输出作为软标签，见 `distill`）。

## 主流小模型对比

| 模型 | 参数 | 特点 |
| --- | --- | --- |
| Phi-3/3.5 | 3.8B | 微软，高质量"教科书"数据，推理/数学强 |
| Qwen2.5 | 0.5B–7B | 阿里，中文强、多尺寸、生态完善 |
| Llama-3.2 | 1B/3B | Meta，端侧优化、许可宽松 |
| Gemma | 2B/7B | Google，轻量、多语言 |

## 部署与取舍

小模型常配合量化（INT8/INT4，见 `quant`/`lora`）部署在 CPU/边缘设备（见 `jetson`），延迟低、成本可控、数据不出域。取舍原则是**够用即好**：垂域任务（客服、分类、抽取、端侧助手）小模型 + 精调往往比通用大模型更划算；需要复杂推理/广博知识/创造力的任务仍需大模型。

评估要看**任务级指标**而非榜单：在特定业务集上对比大小模型的准确率/延迟/成本，选性价比拐点（见 `llm-eval`）。

## 代码：加载与量化推理

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

mid = "Qwen/Qwen2.5-3B-Instruct"
tok = AutoTokenizer.from_pretrained(mid)
# 4bit 量化加载（需 bitsandbytes），端侧省显存
model = AutoModelForCausalLM.from_pretrained(
    mid, torch_dtype=torch.float16,
    load_in_4bit=True, device_map="auto")

msg = [{"role": "user", "content": "用一句话解释过拟合"}]
inp = tok.apply_chat_template(msg, return_tensors="pt", add_generation_prompt=True)
out = model.generate(inp, max_new_tokens=64, do_sample=False)
print(tok.decode(out[0][inp.shape[-1]:], skip_special_tokens=True))
```

## 面试追问链

- **Q：小模型凭什么能逼近大模型？** → 数据质量与训练充分度是关键，高质量/合成数据 + 充分训练让参数利用率更高。
- **Q：Phi 系列的核心思想？** → 用"教科书级"高质量语料 + 合成数据，小而精，在推理/数学上超越大得多的模型。
- **Q：合成数据怎么保证质量？** → 强模型生成 + 规则/模型筛选 + 去重 + 人工抽检，避免错误累积。
- **Q：知识蒸馏怎么做？** → teacher（大模型）输出软标签/logits 或推理链，student（小模型）学习，传递"暗知识"。
- **Q：小模型一定优于大模型吗？** → 否，复杂推理/广博知识仍需大模型；小模型胜在垂域、成本、延迟、隐私。
- **Q：小模型为什么端侧友好？** → 参数少 + 量化后体积小，可在 CPU/边缘设备实时推理，数据不出域。
- **Q：怎么选模型尺寸？** → 按任务难度与资源约束，在业务验证集上对比准确率/延迟/成本，取性价比拐点。
- **Q：小模型如何补齐能力短板？** → RAG 外挂知识（见 `rag`）、工具调用（见 `func-call`）、垂域 SFT 与蒸馏。

<!-- course-full-migration:ml-books:start -->

## 推荐学习资源

- [Phi-3 技术报告](https://arxiv.org/abs/2404.14219)
- [Qwen2.5 模型卡](https://huggingface.co/Qwen)
- [知识蒸馏综述](https://arxiv.org/abs/2006.05525)

## 关联技能点

→ `distill`、`quant`、`lora`、`sft`、`jetson`、`rag`

