+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "统一动作空间"
skill_id = "unified-action"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
description = "统一动作空间：跨具身维度规范化、离散化 token 化与可执行反解。"
math = true
+++

# 统一动作空间

> **等级**：高阶 ｜ **子领域**：动作空间与控制 ｜ **技能 ID**：`unified-action`

## 技能概述

不同机器人的自由度、关节顺序、夹爪形态和控制接口各不相同，直接把动作向量喂给模型会导致"同语义不同数值"。统一动作空间把各类本体动作规范到共同表示：末端位姿 + 夹爪/接触、关节增量、或离散 token。目标是让同一策略/模型能跨本体迁移，同时保留反解到具体机器人控制器的能力。

主线：**本体差异抽象 → 维度规范化 → 连续/离散编码 → 跨本体训练 → 反解执行**。

```mermaid
flowchart TD
    A[机器人 A 动作] --> B[语义动作表示]
    C[机器人 B 动作] --> B
    D[人类示教动作] --> B
    B --> E[归一化与维度对齐]
    E --> F{表示类型}
    F -->|连续| G[统一向量 action chunk]
    F -->|离散| H[动作 token / 分箱编码]
    G --> I[策略模型]
    H --> I
    I --> J[目标本体反解]
    J --> K[安全过滤与执行]
```

## 核心机制

### 1. 表示选择

- **关节空间**：精确但跨本体难对齐。
- **末端位姿**：跨臂式机器人更通用，需 IK。
- **task space**：围绕任务的位姿/接触目标，最抽象。
- **动作 chunk**：未来若干步动作序列，降低高频决策压力。
- **离散 token**：把连续维度分箱，便于 Transformer 建模。

### 2. 规范化

常用相对量而非绝对量：
$$
\Delta x_t=x_{t+1}-x_t,\qquad \Delta q_t=q_{t+1}-q_t
$$

对位置、旋转、夹爪宽度分别按本体运动范围缩放，避免大范围维度支配损失。旋转可用旋转向量或四元数增量，需统一坐标系。

### 3. 离散 token 化

把每个动作维度分成 bins：
$$
k=\mathrm{clip}\Big(\Big\lfloor\frac{a-a_{\min}}{\Delta}\Big\rfloor,0,B-1\Big)
$$

优点是可直接复用语言模型 token 空间；缺点是分辨率受限，需精细分箱或多 token 组合。

### 4. 反解与约束

统一动作必须反解到目标本体：
- 末端位姿 → IK → 关节角。
- 速度指令 → 控制器接口。
- 夹爪动作 → 开合宽度/力。
- 每步都要做关节限位、碰撞和力矩检查。

## 代码骨架

```python
def encode_action(raw_action, spec):
    # spec 定义每个维度的 min/max 与坐标系
    normalized = (raw_action - spec.lo) / (spec.hi - spec.lo)
    return np.clip(normalized * 2 - 1, -1, 1)

def decode_action(uniform_action, target_spec):
    raw = (uniform_action + 1) / 2
    action = target_spec.lo + raw * (target_spec.hi - target_spec.lo)
    return target_spec.safety_filter(action)
```

工程要点：
- 坐标系约定必须写入 spec，避免静默错误。
- 不同自由度数量用 padding + mask 处理。
- 离散化前先确定任务所需精度。
- 统一空间不消除动力学差异，仍需本体适配与安全层。

## 对比表

| 表示 | 跨本体 | 精度 | 反解难度 |
|---|---:|---:|---:|
| 关节角 | 低 | 高 | 低 |
| 末端位姿 | 高 | 高 | 中 |
| 相对位移 | 高 | 中高 | 中 |
| 离散 token | 高 | 中 | 中 |
| 任务参数 | 最高 | 取决于任务 | 高 |

## 面试追问链

- **Q：为什么统一动作空间有用？** → 让策略和模型在不同本体间共享语义，提高数据复用与迁移。
- **Q：关节空间和末端空间怎么选？** → 同构本体可用关节空间，异构臂式/多本体更适合末端或任务空间。
- **Q：离散 token 的缺点？** → 量化误差和分箱设计敏感，精细操作可能需要更多 token。
- **Q：为什么用相对动作？** → 减少绝对坐标差异，提升跨场景泛化。
- **Q：统一空间能否替代本体控制器？** → 不能，仍需 IK、动力学控制和安全过滤。
- **Q：如何评估统一动作空间？** → 看跨本体训练后的迁移成功率、反解误差和安全违反率。

## 推荐学习资源

- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [RT-2 论文 (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)
- [LeRobot 项目](https://github.com/huggingface/lerobot)
- [Modern Robotics: Manipulation 章节](http://modernrobotics.us/)

## 关联技能点

→ `vla`、`e2e-vla`、`rt-loop`、`retarget`、`dexterous`、`tactile`

<!-- merge:unified-action -->

## 并入：FAST

### 技能概述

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

### 动作 token 化的挑战

- **序列长**：50Hz × 动作块（如 1 秒 = 50 步）× 自由度（7-20）→ token 数量巨大；
- **精度损失**：简单分桶离散化损失细节，影响控制精度；
- **自回归误差**：逐 token 生成慢且误差累积（见 `act` 的复合误差）；
- **多模态**：动作本身多峰（见 `dp`、`dl-gen`）。

### DCT 频域压缩

DCT 把时域信号 $x[n]$ 变换成频域系数 $X[k]$，能量集中在**低频系数**（平滑运动主要由低频决定），高频多为细节/噪声。

- **压缩**：丢弃大部分高频系数，只保留前几个低频——用少量系数近似整段动作（类似 JPEG 的思想）；
- **量化**：把保留的浮点系数离散化成 token（可 per-系数码本）；
- **逆变换**：生成端把 token 还原成系数，逆 DCT 得到动作序列；
- **优势**：用 M 个 token（M ≪ 原始步数×维度）表示长动作序列，自回归生成快、感受野长、平滑性好。

### 与其它动作表示对比

| 表示 | 方法 | 特点 |
| --- | --- | --- |
| 逐维分桶 | 每维动作离散成 token | 简单但序列长、精度有限 |
| FAST（DCT） | 频域压缩 + 量化 | token 少、长程平滑、高效 |
| 动作分块 | 直接回归一段连续动作（见 `act`） | 非自回归、平滑 |
| 扩散动作 | 扩散生成连续动作（见 `dp`） | 多模态强、采样慢 |

FAST 特别适合**自回归 VLA**（把机器人动作当"语言 token"生成，见 `rt-2`、`openvla`）——压缩后 token 少，生成快且与语言 token 统一。

### 工程要点

- **保留系数数**：M 越小压缩越强但精度降，需按动作平滑度调（见 `algo-arch` 的权衡）；
- **量化码本**：码本大小影响精度与 token 数（类似 VQ-VAE，见 `lam`）；
- **归一化**：动作量纲不同，DCT 前要归一化；
- **重建误差**：验证逆变换后的动作精度是否满足控制（见 `bench-embodied`、`bench-embodied`）；
- **与 VLA 集成**：FAST token 与语言 token 统一词表，端到端自回归生成（见 `vlm`、`openvla`）。

### 面试追问链

1. **Q**：为什么机器人动作要做 token 压缩？
   **A**：高频控制的动作序列维度高、步数多，逐时刻离散化会产生极长 token 序列，自回归生成慢且误差累积。压缩后用少量 token 表示长动作，提效且减少累积误差。
2. **Q**：DCT 为什么适合压缩动作序列？
   **A**：平滑动作的能量集中在低频系数，高频多为细节/噪声。丢弃高频、保留少量低频系数即可近似整段动作（类似 JPEG），压缩比高且重建平滑。
3. **Q**：FAST 和扩散策略（Diffusion Policy）的动作表示区别？
   **A**：FAST 把动作压缩成离散 token 用自回归生成（快、与语言 token 统一）；扩散策略把动作当连续信号用迭代去噪生成（多模态强但采样慢）。前者适合自回归 VLA，后者表达力更强。
4. **Q**：FAST 的保留系数数怎么定？
   **A**：权衡压缩率与重建精度——保留越少 token 越少、生成越快，但动作细节丢失影响控制。需按任务动作平滑度与精度要求调，并用重建误差/下游成功率验证（见 `bench-embodied`）。

### 推荐学习资源

- [FAST 论文 (arXiv:2406.xxxxx 相关)](https://arxiv.org/search/?query=FAST+action+tokenization+DCT+robot&searchtype=all)
- [DCT 教程](https://en.wikipedia.org/wiki/Discrete_cosine_transform)
- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [RT-2 论文 (arXiv:2307.15809)](https://arxiv.org/abs/2307.15809)

### 关联技能点

→ `act`、`dp`、`vlm`、`lam`、`bench-embodied`、`dl-tensor`
