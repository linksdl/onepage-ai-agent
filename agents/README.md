# agents —— Agent 技能库

本站 99.99% 由 AI Agent 维护，Agent 用到的技能统一放在这个目录下，
每个技能一个文件夹，入口为 `SKILL.md`（YAML front matter + 操作流程）。

## 本项目原生技能

| 技能 | 用途 |
|---|---|
| [blog-ops](blog-ops/SKILL.md) | 构建预览、新增文章、更新技能树、故障排查 |
| [skill-extractor](skill-extractor/SKILL.md) | 技能点提取·归类·撰写专家：判断新技能点 → 归类领域/子领域/体系 → 入库 → 撰写理论文档 |
| [frontier-papers](frontier-papers/SKILL.md) | 前沿研究论文采集与入库：从 alphaxiv/arXiv 等第一手信息源抽取论文核心信息 → `sources/papers.md` → 前沿导航页 |
| [jd-extractor](jd-extractor/SKILL.md) | 岗位 JD 采集与技能栈关联：解析参考年薪（月薪×薪数，未标按 12 薪保守折算）→ JD 要求映射技能库真实 id → `sources/positions.md` → 首页 A 轨领域卡 + 「薪资·技能·水平」散点图 |
| [paper-deep-read](paper-deep-read/SKILL.md) | 核心技术深度解读（论文精读）：七维框架（问题/思想/架构/训练/结果/局限/启发）+ 多源支撑 + 批判视角 → `sources/content/paper-notes/`（挂 paper=abbr）→ /papers 卡片「精读」链接；图表公式复用 pdf-figure-extractor/pdf-e2c；含 VLA/WAM 12 条 + 自动驾驶 7 条待解读清单 |

## 借鉴技能（2026-11-25 自 Tyndall-Skills-main.zip 迁入，未经修改）

论文与研究流程：

| 技能 | 用途 | 内网可用 |
|---|---|---|
| [paper-summary-simple](paper-summary-simple/SKILL.md) | 论文标题/链接 → 结构化中文摘要（精华/背景/方法/实验），写入 `paper-summaries/` | 用户提供文本时可用（WebFetch 需外网） |
| [paper-summary](paper-summary/SKILL.md) | PDF 深度摘要 + 关键图自动抽取归档 | 需 Poppler/TF-ID 环境与本地 PDF |
| [paper-insert](paper-insert/SKILL.md) | 论文摘要归档插入综述文章并稳定锚点编号 | 是（本地 Python） |
| [vln-paper-insert](vln-paper-insert/SKILL.md) | VLN 论文清单一次插入（分节/筛选标签/引用/榜单行） | 是（本地 Python） |
| [vln-feed](vln-feed/SKILL.md) | arXiv/微信 RSS 抓取 → 增量资料库 + 中文研究周报 | 抓取需外网，周报结构与过滤规则可借鉴 |
| [pdf-figure-extractor](pdf-figure-extractor/SKILL.md) | TF-ID 模型检测并裁切论文图表 + Markdown 索引 | 需 Conda 环境（Florence2） |
| [pdf-e2c](pdf-e2c/SKILL.md) | 英文论文重排为单栏中文 PDF（图表公式像素级裁切） | 需 pymupdf/reportlab/pillow |
| [pdf-compressor](pdf-compressor/SKILL.md) | 超限 PDF 四档压缩 + 自动备份 | 需 Ghostscript |

仓库与协作：

| 技能 | 用途 | 内网可用 |
|---|---|---|
| [project-summary](project-summary/SKILL.md) | 仓库（本地/URL）→ `architecture.md` 架构文档（Mermaid+ASCII 双图） | 是（本地仓库） |
| [speak-human](speak-human/SKILL.md) | 把技术结论讲成用户能联系自己项目的说明 | 是 |

未迁移（内网不可用或与本项目无关）：video-*（需 yt-dlp/外网）、
obsidian-excalidraw（需 Obsidian）、xiaohongshu、statusline-buddy
（Claude Code 个人配置）、claude-design-to-open-design（Windows 专用）、
memory-keeper（与 Claude auto-memory 重复）、claude-html、vln-instruction
（VLN 数据集指令写作）、third-party/ 全部（anthropic/mattpocock/openspec
等元技能库，需要时再从 zip 取）。

新增技能时：`agents/<skill-name>/SKILL.md`，并在本表登记。
Agent 侧的入口说明见仓库根目录 `AGENTS.md`。

