# 前沿论文台账（Frontier Papers）—— 唯一数据源，VSCode 直接编辑

> **本表是前沿论文导航页的唯一数据源**：收录值得跟踪的前沿研究论文，
> 手动调整直接改本表，改完运行 `python3 scripts/sync.py && hugo -s site`，
> `/papers` 前沿导航页自动刷新；改动版本自动快照到 `sources/history/`。
> 维护流程见 `agents/frontier-papers/SKILL.md`（信息源/字段/标签映射约定）。

## 字段说明（12 列）

| 列 | 说明 |
| --- | --- |
| 简写 | 论文/模型通行简称，唯一键（如 VGGT） |
| 标题（英文）/ 标题（中文） | 原文全称 / 意译（术语保留英文） |
| 日期 | 发表或 arXiv v1 日期，YYYY-MM-DD，未知填 — |
| 来源 | 首次看到该论文的信息源（alphaxiv / arXiv / 用户投喂…） |
| 作者 / 机构 | 原文作者列表（可截断"等"）/ 所属机构（顿号分隔） |
| 论文链接 / GitHub / 项目主页 | URL 均为用户投喂或确证的一手链接，**没有就填 —，不编造** |
| 内容简介 | 2-3 句：问题 + 方法 + 关键结果 |
| 领域标签 | 技能点 id（分号分隔）——页面据此直达技能墙对应技能；无贴切技能时可用自由标签 |

当前共 **9** 篇（种子数据，待 alphaxiv 等信息源持续投喂扩充）。

## 论文清单

（表按日期新→旧排序）

| 简写 | 标题（英文） | 标题（中文） | 日期 | 来源 | 作者 | 机构 | 论文链接 | GitHub | 项目主页 | 内容简介 | 领域标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| OmniBrain-0 | OmniBrain-0: A Unified Agentic Model for Embodied Intelligence | OmniBrain-0：统一具身智能体模型 | 2026-10-26 | arXiv | Xiaomi Embodied Intelligence Team（Y. Luo, C. He, F. Li, S. Xu 等） | 小米 · 澳门大学 · 清华大学 | https://arxiv.org/abs/2610.36013 | — | https://public-bots.github.io/OmniBrain-0 | 紧凑统一具身 Agent（Qwen3.5-9B）：以工具调用为统一高层动作协调操作/导航，具身预训练→领域专家蒸馏→MOPD 多教师 on-policy 蒸馏三段式训练，RSI 数据飞轮持续自举；LIBERO-Pro 65.5%/R2R-CE SR 65.0%，任务耗时较闭源教师最高加速 8.6× | harness;vla;vln;distill |
| WAM-Brain | From World Action Models to Embodied Brains: A Roadmap for Open-World Physical Intelligence | 从世界动作模型到具身大脑：开放世界物理智能路线图 | 2026-07-13 | alphaxiv | Y. Liang, X. Zhan, H. Huang, C. Zhang 等（X. Li 通讯） | — | https://arxiv.org/abs/2607.11689 | — | — | 立场/路线图综述：诊断 WAM 研究三耦合差距（模型与表征、目标与标准化、生态与系统），主张「具身大脑（意图层）+ 物理 harness（落地执行）」分层契约——WAM 预测契约声明后果/视界/坐标系/不确定性，Embodiment/Task/Trace 三卡让异构物理经验可回放可归因，形成可累积的物理智能栈 | wam;harness;wfm |
| VGGT | Visual Geometry Grounded Transformer and Large-Scale Comparison of Long-Sequence 3D Models | 视觉几何奠基 Transformer 与长序列三维模型大规模对比 | 2025-03-13 | alphaxiv | J. Wang, M. Karaev 等 | Oxford VGG · Meta | https://arxiv.org/abs/2503.11651 | https://github.com/facebookresearch/vggt | https://vggt.github.io/ | 单个 Transformer 一次前馈同时输出相机参数/深度/点图/轨迹，无需 Bundle Adjustment，CVPR 2025 Best Paper；把几何重建从迭代优化推向前馈化 | ff-3d;depth-est;pointcloud |
| DUSt3R | DUSt3R: Geometric 3D Vision Made Easy | DUSt3R：让几何三维视觉变简单 | 2023-12-21 | arXiv | S. Wang, V. Leroy 等 | Naver | https://arxiv.org/abs/2312.14132 | https://github.com/naver/dust3r | — | 端到端回归图像对点图，摆脱传统 SfM 管线对高重叠与迭代优化的依赖，前馈几何基础模型路线的开端 | ff-3d |
| 3DGS | 3D Gaussian Splatting for Real-Time Radiance Field Rendering | 三维高斯泼溅：实时辐射场渲染 | 2023-08-26 | arXiv | B. Kerbl, G. Kopanas 等 | INRIA · MPI | https://arxiv.org/abs/2308.15240 | https://github.com/graphdeco-inria/gaussian-splatting | — | 各向异性 3D 高斯 + 可微 splatting 光栅化实现实时新视角合成（训练分钟级/渲染 30FPS），取代 NeRF 成为三维表示主流 | gs |
| Voyager | Voyager: An Open-Ended Embodied Agent with Large Language Models | Voyager：基于大语言模型的开放式具身 Agent | 2023-05-26 | arXiv | G. Wang, Y. Xie 等 | NVIDIA · Caltech 等 | https://arxiv.org/abs/2305.16291 | https://github.com/MineDojo/Voyager | https://voyager.minedojo.org/ | Minecraft 终身学习 Agent 三件套：自动课程 + 可执行技能库 + 迭代提示，无梯度积累程序性知识的代表工作 | code-as-action;agent-skills |
| Diffusion Policy | Diffusion Policy: Visuomotor Policy Learning via Action Diffusion | 扩散策略：基于动作扩散的视觉运动策略学习 | 2023-03-07 | arXiv | C. Chi, S. Feng 等 | Columbia · Toyota Research | https://arxiv.org/abs/2303.04137 | https://github.com/real-stanford/diffusion_policy | — | 把机器人 visuomotor policy 建模为动作序列扩散去噪，多模态动作分布表达与平稳动作块输出，具身操作基线范式 | dp |
| ReAct | ReAct: Synergizing Reasoning and Acting in Language Models | ReAct：语言模型中推理与行动的协同 | 2022-10-06 | arXiv | S. Yao, J. Zhao 等 | Princeton · Google | https://arxiv.org/abs/2210.03629 | https://github.com/ysymyth/ReAct | — | Thought-Action-Observation 交织的推理行动范式：推理给行动规划、行动给推理证据，Agent 推理循环的事实标准 | react |
| CLIP | Learning Transferable Visual Models From Natural Language Supervision | 从自然语言监督学习可迁移视觉模型 | 2021-02-26 | arXiv | A. Radford 等 | OpenAI | https://arxiv.org/abs/2103.00020 | https://github.com/openai/CLIP | — | 4 亿图文对对比学习对齐视觉与语言表示，零样本图像分类能力，多模态与开放词汇检测/分割的地基 | vlm |
