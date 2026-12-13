+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "FAST"
skill_id = "fast-token"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "FAST：动作序列 token 化压缩、DCT 变换与离散化，提升自回归/VLA 动作生成的效率与精度，含对比表与面试追问链。"
math = false
+++

# FAST

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`fast-token`

## 技能概述

FAST（Frequency-space Action Sequence Tokenization）是一类**动作序列压缩 token 化**方法：把连续的高频动作序列用 **DCT（离散余弦变换）**转到频域，保留主要低频系数并量化成离散 token，让自回归模型/VLA 能用少量 token 表示长动作序列。动机：机器人控制频率高（50Hz+），若逐时刻逐维度离散化动作，序列极长、自回归生成慢且误差累积；频域压缩后用少量 token 覆盖长时间动作，**提效又提精度**（见 `act` 的动作分块、`dp`、`openvla`）。

主线：**动作 token 化的挑战 → DCT 频域压缩 → 量化与 token 化 → 自回归生成 → 与分块/扩散对比**。

```mermaid
flowchart TD
    A[连续动作序列 a_t..a_t+k] --> B[DCT 变换<br/>时域→频域]
    B --> C[保留低频系数<br/>压缩]
    C --> D[量化 → 离散 token]
    D --> E[自回归/VLA 生成 token]
    E --> F[逆 DCT → 动作序列]
    F --> G[机器人执行]
```

## 动作 token 化的挑战

- **序列长**：50Hz × 动作块（如 1 秒 = 50 步）× 自由度（7-20）→ token 数量巨大；
- **精度损失**：简单分桶离散化损失细节，影响控制精度；
- **自回归误差**：逐 token 生成慢且误差累积（见 `act` 的复合误差）；
- **多模态**：动作本身多峰（见 `dp`、`dl-gen`）。

## DCT 频域压缩

DCT 把时域信号 $x[n]$ 变换成频域系数 $X[k]$，能量集中在**低频系数**（平滑运动主要由低频决定），高频多为细节/噪声。

- **压缩**：丢弃大部分高频系数，只保留前几个低频——用少量系数近似整段动作（类似 JPEG 的思想）；
- **量化**：把保留的浮点系数离散化成 token（可 per-系数码本）；
- **逆变换**：生成端把 token 还原成系数，逆 DCT 得到动作序列；
- **优势**：用 M 个 token（M ≪ 原始步数×维度）表示长动作序列，自回归生成快、感受野长、平滑性好。

## 与其它动作表示对比

| 表示 | 方法 | 特点 |
| --- | --- | --- |
| 逐维分桶 | 每维动作离散成 token | 简单但序列长、精度有限 |
| FAST（DCT） | 频域压缩 + 量化 | token 少、长程平滑、高效 |
| 动作分块 | 直接回归一段连续动作（见 `act`） | 非自回归、平滑 |
| 扩散动作 | 扩散生成连续动作（见 `dp`） | 多模态强、采样慢 |

FAST 特别适合**自回归 VLA**（把机器人动作当"语言 token"生成，见 `rt-2`、`openvla`）——压缩后 token 少，生成快且与语言 token 统一。

## 工程要点

- **保留系数数**：M 越小压缩越强但精度降，需按动作平滑度调（见 `algo-arch` 的权衡）；
- **量化码本**：码本大小影响精度与 token 数（类似 VQ-VAE，见 `lam`）；
- **归一化**：动作量纲不同，DCT 前要归一化；
- **重建误差**：验证逆变换后的动作精度是否满足控制（见 `eval-protocol`、`bench-embodied`）；
- **与 VLA 集成**：FAST token 与语言 token 统一词表，端到端自回归生成（见 `vlm`、`openvla`）。

## 面试追问链

1. **Q**：为什么机器人动作要做 token 压缩？
   **A**：高频控制的动作序列维度高、步数多，逐时刻离散化会产生极长 token 序列，自回归生成慢且误差累积。压缩后用少量 token 表示长动作，提效且减少累积误差。
2. **Q**：DCT 为什么适合压缩动作序列？
   **A**：平滑动作的能量集中在低频系数，高频多为细节/噪声。丢弃高频、保留少量低频系数即可近似整段动作（类似 JPEG），压缩比高且重建平滑。
3. **Q**：FAST 和扩散策略（Diffusion Policy）的动作表示区别？
   **A**：FAST 把动作压缩成离散 token 用自回归生成（快、与语言 token 统一）；扩散策略把动作当连续信号用迭代去噪生成（多模态强但采样慢）。前者适合自回归 VLA，后者表达力更强。
4. **Q**：FAST 的保留系数数怎么定？
   **A**：权衡压缩率与重建精度——保留越少 token 越少、生成越快，但动作细节丢失影响控制。需按任务动作平滑度与精度要求调，并用重建误差/下游成功率验证（见 `eval-protocol`）。

## 推荐学习资源

- [FAST 论文 (arXiv:2406.xxxxx 相关)](https://arxiv.org/search/?query=FAST+action+tokenization+DCT+robot&searchtype=all)
- [DCT 教程](https://en.wikipedia.org/wiki/Discrete_cosine_transform)
- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [RT-2 论文 (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)

## 关联技能点

`openvla`（开源 VLA）、`act`（动作分块）、`dp`（Diffusion Policy）、`vlm`（视觉语言模型）、`rt-2`（视觉语言动作）、`lam`（离散潜在动作）、`bench-embodied`（具身评测基准）、`dl-tensor`（矩阵分解）。
