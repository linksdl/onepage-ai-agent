---
name: frontier-papers
description: 前沿研究论文采集与入库。从 alphaxiv/arXiv/OpenReview 等第一手信息源抽取论文核心信息（中英文标题/简写/链接/作者/机构/GitHub/项目主页/简介/研究领域标签），写入 sources/papers.md，渲染到 /papers 前沿导航页。当用户投喂论文链接/标题/摘要并说"收录论文/入库这篇/记下这篇前沿工作"时使用。素材提取链路免确认直执。
---

# frontier-papers：前沿研究论文采集、抽取、入库

把一篇前沿论文变成可检索、可直达、可与技能图谱联动的结构化记录。
数据流：**信息源 → 抽取 12 个核心字段 → `sources/papers.md`（唯一数据源）→
`python3 scripts/sync.py` → `site/data/papers.toml` → `/papers` 前沿导航页**。

先读仓库根 `AGENTS.md`（全局约定）与本文件，再操作。

## 第一手信息源（优先级从高到低）

| 信息源 | 用途 | 内网可达 |
|---|---|---|
| https://www.alphaxiv.org | arXiv 论文社区讨论版：一手的作者回复、社区评级与勘误，看"这个工作被同行怎么看" | 否（用户外网查阅后投喂） |
| https://arxiv.org | 预印本原文（标题/作者/摘要/v 日期） | **部分可达（2026-11-25 实测 curl 直连下载 PDF 成功；alphaxiv/项目主页仍不可达）。优先 Agent 直连抽取，失败回落用户投喂** |
| OpenReview / 会议官网 | 已投稿/已录用版本与评审意见 | 否 |
| HuggingFace Papers | 模型/代码/Demo 联动热度 | 否 |
| GitHub / 项目主页 | 代码、权重、项目地址 | 否 |
| 用户直接粘贴 | 论文页面/alphaxiv 讨论文本粘贴给 Agent | **是（主通道）** |

**内网约束**：开发机无法访问上述站点（WebFetch/WebSearch 不可用）。
标准工作模式 = **用户在外网查到信息 → 粘贴给 Agent → Agent 抽取入库**。
用户只给标题不给细节时，不要凭记忆补字段：不确定的一律填 `—`，
等用户提供。**严禁编造 URL**（含 GitHub 仓库、项目主页、arXiv 编号）。

## 抽取字段（12 列，与 sources/papers.md 表列一一对应）

| 列 | 要求 | 示例 |
|---|---|---|
| 简写 | 论文/模型的通行简称，唯一键 | `VGGT` |
| 标题（英文） | 原文全称 | `Visual Geometry Grounded Transformer…` |
| 标题（中文） | 自译意译，术语保留英文 | `视觉几何奠基 Transformer…` |
| 日期 | 发表/arXiv v1 日期 `YYYY-MM-DD`，未知填 `—` | `2025-03-13` |
| 来源 | 首次看到该论文的信息源 | `alphaxiv` / `arXiv` / `用户投喂` |
| 作者 | 逗号/顿号分隔，多作者可用"等"，保留原文 | `J. Wang, M. Karaev 等` |
| 机构 | 顿号分隔，可多机构 | `Oxford VGG · Meta` |
| 论文链接 | arXiv abs / 会议 DOI / OpenReview，未知 `—` | `https://arxiv.org/abs/2503.11651` |
| GitHub | 代码仓库，无代码填 `—` | `https://github.com/facebookresearch/vggt` |
| 项目主页 | Project page，无填 `—` | `https://vggt.github.io/` |
| 内容简介 | 2-3 句：解决什么问题 + 核心方法 + 关键结果 | 见表 |
| 领域标签 | **技能点 id**（分号分隔多个） | `ff-3d;depth-est;pointcloud` |

## 领域标签 = 技能图谱映射（关键环节）

标签优先使用 `sources/skills.md` 中**已有的技能点 id**，这样
`/papers` 页面的标签可以直接链接到技能墙对应技能（直达）。

- 先在 `sources/skills.md` 里查语义匹配的技能 id（如 VGGT → `ff-3d`）
- 找不到贴切技能时用**自由标签**（小写英文连字符，如 `embodied-harness`），
  sync 校验会给出提示性警告（非错误）；后续技能库补点后可改回 id
- **不要为了论文而新建技能点**——技能点必须走 skill-extractor 流程
  （有素材支撑才入库）；本技能只做论文 ↔ 已有技能的关联
- 一篇论文 1-4 个标签为宜，跨域工作正是映射的价值所在
  （如 VGGT 同时挂 `ff-3d;depth-est;pointcloud`）

## 入库流程（免确认直执，同 skill-extractor 约定）

1. **查重**：读 `sources/papers.md`，按简写 + 英文标题比对；已存在 →
   更新缺失字段（用户提供新信息时），不重复建行
2. **抽取**：按上表 12 列从用户投喂内容提取；不确定的字段填 `—`，
   严禁编造 URL/日期/作者
3. **标签映射**：查 `sources/skills.md` 技能 id，选 1-4 个
4. **写入**：在 `sources/papers.md`「## 论文清单」表末追加一行
   （新论文在前还是在后：表按**日期新→旧**排序，插到合适位置）
5. **同步构建**：`python3 scripts/sync.py && hugo -s site`，
   校验通过、快照自动归档；hugo server 运行中会热重建
6. **汇报**：新增/更新了什么、标签映射到哪些技能、缺什么字段待补

## 维护约定

- `sources/papers.md` 是唯一数据源（VSCode 直接编辑，纯文本，
  避开内网加密软件）；`site/data/papers.toml` 勿手改
- 删除/改论文：直接改表格行，sync 后页面自动更新
- 深度摘要（精华/背景/方法/实验）不放本表——用
  `agents/paper-summary-simple/` 技能另存 `paper-summaries/`，
  两边用简写互相关联
- 每次会话结束把新增论文要点记入 memory（协作约定）
