---
name: paper-deep-read
description: 核心技术深度解读（论文精读/解读）。按七维框架（问题定义/核心思想/架构详解/训练策略/关键结果/局限性分析/对工作的启发）撰写深度解读文章，多源支撑 + 批判视角；图表公式抽取复用 pdf-figure-extractor / pdf-e2c 等既有技能；论文先入 sources/papers.md 台账，文章落 sources/content/paper-notes/（挂 paper=abbr），sync 自动发布后 /papers 论文卡片出现「精读」链接直达。当用户说"精读/深度解读这篇论文/技术"或从解读清单点名条目时使用。写作须用户发起，勿编造占位。
---

# paper-deep-read：核心技术深度解读（论文精读/解读）

对具身智能与自动驾驶领域核心技术做深度解读：不停留在概念介绍，
深入到**架构细节、训练策略、实验分析和局限性讨论**。
写作原则 = **多源支撑 + 批判视角**。

数据流：**论文素材（用户投喂 PDF/文本/链接）→ 台账登记（未收录时走
frontier-papers）→ 解读文章落 `sources/content/paper-notes/`（挂
paper=abbr）→ `python3 scripts/sync.py` → /papers 论文卡片「精读 →」
链接直达 + 文章页版本条**。

先读仓库根 `AGENTS.md`（全局约定）与 `sources/content/README.md`
（内容库命名/字段/版本规则），再操作。

## 解读框架（每篇必含七个维度）

每维度 200-500 字，中文叙述 + 英文术语，公式 `$…$` / `$$…$$`
（paper-notes 板块 KaTeX 默认开）：

1. **问题定义**：这项技术要解决什么问题？为什么现有方法解决不了？
2. **核心思想**：一句话概括这个方法的本质（电梯演讲）
3. **架构详解**：模型的输入/输出、关键模块、数据流向（配合架构图）
4. **训练策略**：数据来源、损失函数、训练超参、对比消融实验
5. **关键结果**：在哪些 benchmark 上超越了 baseline？超越的幅度是多少？
6. **局限性分析**：这个方法在什么场景下会失败？作者有没有诚实讨论？
7. **对工作的启发**：这项技术如何映射到我们的实际工作？

## 质量门槛（发布前逐条自检）

- **至少引用 2 个独立来源**：论文原文 + 至少一个独立渠道
  （他人博客/解读/对比实验/复现报告）
- **至少 1 条批判性观点**：局限性、替代方案、或未解决的问题
- 引用链接一律**最原始一手出处**，没有就填 `—`，**严禁编造 URL**
  （含 arXiv 编号、GitHub、实验数字——不确定的写"待补"）
- 一篇解读 = 一个技术；标题即"XX 深度解读/精读"；slug 英文原生命名

## 图表与公式素材（复用既有 Agent 技能）

| 需求 | 复用技能 | 依赖 |
|---|---|---|
| 论文图表检测裁切 + Markdown 索引 | agents/pdf-figure-extractor | TF-ID（Conda/Florence2） |
| 图表/公式像素级裁切 + 重排 | agents/pdf-e2c | pymupdf/reportlab/pillow |
| PDF 深度摘要 + 关键图抽取归档 | agents/paper-summary | Poppler/TF-ID |
| 纯文本结构化中文摘要 | agents/paper-summary-simple | 无 |

- 论文 PDF 原文归档 `materials/`（不进站点）；抽取产物随素材留档
- **站内纯文本约束**：文章正文以文字 + markdown 表格承载架构/数据流/
  实验数字（如模块表、benchmark 对比表）；嵌图片待用户另行发起
- 无法跑上述工具时（依赖缺失）：请用户粘贴关键图的数据/文字描述

## 发布流程（五步）

1. **查台账**：读 `sources/papers.md`，按简写比对；未收录 →
   先走 `agents/frontier-papers/` 登记全文 12 字段（标签映射技能点 id）
2. **落盘**：`sources/content/paper-notes/<yyyy-mm-dd>-<slug>.md`；
   front matter：`title`（XX 深度解读）/ `date`（与文件名一致）/
   `description`（一句话导读）/ `paper = "<台账简写>"` / `version = 1`；
   正文 = 七维度骨架 + 来源清单
3. **校验构建**：`python3 scripts/sync.py && hugo -s site`
   （paper=abbr ∈ 台账、文件名日期 = date 由 sync 校验）
4. **验证**：/papers 对应论文卡片出现「精读 →」链接；文章页渲染
   版本条（内容源 + v1 + 论文 chip 回链 `/papers/#pp-<abbr>`）；
   KaTeX 公式渲染正常
5. **更新清单**：本文件下方待解读清单该条「状态」→ 已解读（附 slug
   与日期）；修订 = 改源头 → `version` +1 → `updated` 改当天 → sync
   （旧版自动快照进 `sources/history/content/paper-notes/`）

## 待解读清单（用户 2026-11-25 投喂目标池；状态更新在本表）

**VLA / WAM 清单**（研究路线：VLA 线 → 具身大脑；世界模型线 → 物理AI）：

| 编号 | 模型/技术 | 机构 | 年份 | 核心贡献 | 状态 |
| --- | --- | --- | --- | --- | --- |
| 01 | RT-2 | Google DeepMind | 2023 | 首个大规模 VLA，将 LLM 扩展为机器人策略 | 待解读 |
| 02 | OpenVLA | Stanford / MIT | 2024 | 开源 VLA 模型，Llama 2 + SigLIP 架构 | 待解读 |
| 03 | Pi0 / Pi-0.5 | Physical Intelligence | 2024-25 | 通用具身基础模型，Flow Matching 动作头 | 待解读 |
| 04 | Diffusion Policy | Columbia / MIT | 2023 | 扩散模型用于机器人操作策略学习 | 待解读（论文已在台账，标签 dp） |
| 05 | ACT (ALOHA) | Tony Zhao et al. | 2023 | 动作分块 Transformer + 低成本双臂遥操作 | 待解读 |
| 06 | 3D Diffusion Policy | Stanford / MIT | 2024 | 3D 点云输入的扩散策略，提升泛化性 | 待解读 |
| 07 | Octo | UC Berkeley | 2024 | 通用机器人策略框架，支持多种具身形态 | 待解读 |
| 08 | SERL | UC Berkeley | 2024 | 样本高效机器人强化学习 | 待解读 |
| 09 | World Models (Ha 2018) | Google Brain | 2018 | 潜在空间世界模型开创性工作 | 待解读 |
| 10 | Genie | Google DeepMind | 2024 | 可交互世界模型，从视频学习环境动态 | 待解读 |
| 11 | HiMem-WAM | — | 2025 | 层次记忆的世界-动作模型 | 待解读（机构/一手链接待补） |
| 12 | LingBot-VLA 2.0 | 灵初智能 | 2025 | 跨具身统一动作空间（55 维规范化） | 待解读 |

**自动驾驶清单**（研究路线：BEV 感知 → 端到端驾驶线；归属见下节）：

| 编号 | 模型/技术 | 机构 | 年份 | 核心贡献 | 状态 |
| --- | --- | --- | --- | --- | --- |
| A-01 | BEVFormer | 上海 AI Lab | 2022 | BEV 感知 Transformer 范式开创 | 待解读 |
| A-02 | UniAD | 上海 AI Lab | 2023 | 统一感知-预测-规划端到端框架 | 待解读 |
| A-03 | VAD / VADv2 | 华为 / Megvii | 2023-24 | 向量化场景表征的端到端驾驶 | 待解读 |
| A-04 | MapTR / MapTRv2 | 地平线 / HKU | 2022-23 | 向量化在线高精地图构建 | 待解读 |
| A-05 | Occ3D | 清华 / 地平线 | 2023 | 3D 占据感知基准与方案 | 待解读 |
| A-06 | GenAD | — | 2024 | 生成式端到端自动驾驶 | 待解读 |
| A-07 | Tesla E2E Driving | Tesla | 2023 | 端到端神经网络驾驶范式工业落地 | 待解读 |

新增解读目标：直接在上表加行（编号沿用前缀），无需改代码。

## 研究路线归属（2026-11-25 分析，用户问"是否同一研究路线、
能否加入 research 的论文精读系列"）

- **VLA 线（01-08、12）与 `sources/research.md`「具身大脑」方向同路线**
  （该方向已挂 VLA综述 / VLA论文精读 外部系列）；**世界模型线
  （09-11）与「物理AI」方向同**（世界模型系列）。关系是互补：
  外部系列 = 路线导航，本清单 = 逐篇精读目标
- **自动驾驶线（A-01~A-07）**：领域 = 自动驾驶，但**九大研究方向里
  暂无「自动驾驶」方向** → 目前只走 /papers 精读；若要在 research
  tab 呈现，需用户增设「自动驾驶」研究方向（research.md 方向说明 +
  方向计数）后再挂
- **自产解读不进 research.md「系列清单」**（那里 = 外部一手系列链接
  导航，与 resources.md 专栏交叉校验）；学习留痕走「学习记录」表
  （`| 日期 | 方向 | 标题 | 分钟 |`，解读当日一条）

## 铁律

- 写作须**用户发起**（点名论文/技术，或投喂素材）——勿编造占位文章
- 严禁编造 URL/作者/实验数字；批判观点须有来源支撑，观点与事实分开写
- 修订不改文件名（URL 发布即冻结）；版本规则见 `sources/content/README.md`
