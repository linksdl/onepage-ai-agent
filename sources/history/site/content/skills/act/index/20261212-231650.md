+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "ACT"
skill_id = "act"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "CVAE 动作分块、高频双臂模仿（Action Chunking）"
math = false
source = "sources/content/skills/act.md"
+++

# ACT

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`act`

## 技能概述

CVAE 动作分块、高频双臂模仿（Action Chunking）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 15-action-recognition-checkpoint.ipynb | IPYNB |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Smolvla A vision-language-action model for affordable and efficient robotics.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | CoT-VLA_Visual_Chain-of-Thought_Reasoning_for_Vision-Language-Action_Models_CVPR_2025_paper.pdf | PDF |
| Learning/LLMs | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| Learning/LLMs-Interview | 5. 标记和提取 Tagging and Extraction.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 协同推理和行动 ReAct.ipynb | IPYNB |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- Sorbonne University, v valeo.
- Figure 1 ∣ SmolVLA.
- SmolVLA consists of a compact pretrained vision-language model, discarding the last L − N layers (scissors icon).
- The remaining layers embed three inputs: (i) language instruction, (ii) RGB image(s), and (iii) robot sensorimotor state.
- SmolVLA is pretrained on public community datasets and evaluated on low-cost robots.
- In particular, robotic policies (Zhao et al.
- We evaluate SmolVLA on both simulated environments and real-world settings on multiple tasks.
- Vision-language models (VLMs).
- Typically, VLMs (Alayrac et al.
- Other works have shown the benefits of not relying on pretrained vision encoders (Bavishi et al.
- Several works aim to reduce training costs by using smaller, more diverse datasets (Liu et al.
- Korrapati, 2024; Yao et al.
- Vision-language-action models (VLAs).
- Early efforts such as Octo (Team et al.
- In this, both Black et al.
- Recently, Pertsch et al.

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第三章/3-1.pdf`（sha `10c84732918b`）· 第12页

Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
Framework of ACT
• 动作分块（Action Chunking）：将连续的动作序列（长度为 k）作为预测目标，减
少每次决策的频率，相当于降低任务的“有效时长”，从而减轻误差积累。
• 时间集成（Temporal Ensemble）：在每个时间步都预测未来 k 步动作，通过加权
平均重叠的预测块来平滑输出，确保动作平稳流畅。

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第四次课/L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf`（sha `ee49686f237c`）· 第15页

RT-2
Encoders and VLM backbone:
• VLM: PaLM-E, PaLI-X
Action Output
• each action dimension in RT-1 is discretized into 256
bins
• 1-3Hz for base model; 5Hz for small model
• Language style action output format: “terminate
Δpos𝑥 Δpos𝑦 Δpos𝑧 Δrot𝑥 Δrot𝑦 Δrot𝑧
gripper_extension”
• Only predict one-step action (not trajectories as in
ACT and DP), as tokens.

### 来源：`PhyAIs/20250330-Diffusion Policy算法与实战教程（视频课）-ok/Diffusion Policy算法与实战教程/PPT汇总/第三章/3-1.pdf`（sha `10c84732918b`）· 第11页

Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
Framework of ACT
CVAE（条件变分自编码器）建模
• 使用 Transformer 编码器+解码器结构
• 编码器处理 joint + action 序列生成风格变量 z
• 解码器输入 z + 当前图像+ joint 状态，预测 k 个未来 joint 位置
• 使用L1 loss用于重建损失，直接使用target joint positions而不是delta joint positions
总参数约 80M，训练时间约 5 小时

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/第七章/第七章第四次课/L7 sec5 VLA：RT系列、Octo与OpenVLA.pdf`（sha `ee49686f237c`）· 第3页

VLA: Vision-Language-Action Model
Visuomotor policy
• For 1 or a few tasks (skills)
• Could work with language (with modifications)
• Not able to reason complex instructions
• Focus on skill-level learning, generalize to same task
(or similar task) with different scenarios
• Examples:
• ACT, Diffusion Policy, Behavior transformer and their
variants
• Training with hundred level of data
VLA
• For general purpose robotic tasks, usually many tasks
• Work with language
• Able to reason complex instructions,
• Able to generalize to: New tasks; New scenarios; New
robots
• Examples:
• RT1, RT2, Octo, OpenVLA, RDT, Pi0, GR2, and etc
• Very large size data pre-training, and optional
finetuning
Visuomotor Policy + VLM&LLM Planning ≈ VLA

### 来源：`PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok/具身大小脑算法综述/VLA综述/2505.04769v1.pdf`（sha `23d301187820`）· 第6页

2022 2023
CLIPort
[157]
Gato
[141]
RT-1
[18]
VIMA
[86]
ACT
[216]
RT-2
[224]
VoxPoser
[78]
Diffusion Policy
[34]
Octo
[167]
OpenVLA
[94]
2024 2024Deer-VLA
[202]
Uni-NaVid
[210]
ReVLA
[39]
Occllama
[183]
Pi-0
[14]
RDT-1B
[112]
CogAct
[102]
EdgeVLA
[19]
ShowUI
[108]
NaviLa
[32]
Quar-VLA
[43]
Bi-VLA
[59]
RoboMamba
[111]
Otter
[75]
PointVLA
[96]
CombatVLA
[29]
HybridVLA
[110]
2025 2025
CoVLA
[5]
OpenDriveVLA
[220]
ORION
[56]
ObjectVLA
[223]
ConRFT
[31]
Hi Robot
[155]
TLA
[70]
RaceVLA
[153]
DexVLA
[185]
Humanoid-VLA
[42]
SafeVLA
[205]
MoManipVLA
[190]
VLA-Cache
[195]
TinyVLA
[186]
Gr00t N1
[13]
NORA
[79]
SpatialVLA
[136]
MoLe-VLA
[213]
Figure 6: Comprehensive timeline of Vision-Language-Action models (2022–2025), showing evolution from foundation to 45 specialized VLA systems. Organized
chronologically with thematic grouping.
transformed into a sequence of prefix tokens that establish
the model’s initial understanding of the goal and environ-
mental layout. This shared representation enables cross-
modal grounding, allowing the system to resolve spatial
references (e.g., “on the left,” “next to the blue cup”) and
object semantics (“green blocks”) across both modalities.
• State Tokens: Embedding the Robot’s Configuration:
In addition to perceiving external stimuli, VLAs must be
aware of their internal physical state [186, 111]. This
is achieved through the use of state tokens, which en-
code real-time information about the agent’s configura-
tion—joint positions, force-torque readi

