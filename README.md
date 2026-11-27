# onepage_ai_agent —— 《一个具身智能算法工程师的觉悟》

个人技术博客：具身智能算法工程师的技能点进阶之路。
**Hugo 静态站 + 自研 skillpath 主题（科幻 HUD 风 · 中英双语）+ GitHub Pages 部署**，
内容 99.99% 由 AI Agent 维护。

## Contributors

| 贡献者 | 角色 |
|---|---|
| [Daolin Sheng](https://github.com/linksdl) | 项目作者 · 内容判断与方向把关 |
| <img src="assets/claude-code.svg" width="18" alt="Claude Code"> [Claude Code](https://claude.ai/code) | AI Agent · 站点代码与 99.99% 内容维护 |

- 知识体系：四层（领域 → 子领域 → 技能体系 → 原子技能）× 五级（入门/基础/进阶/高阶/资深）
  八大领域：人工智能 / 大小模型 / 自动驾驶 / 具身智能 / 物理 AI / AI Agent / 工具平台 / 算法基础
  （算法基础 = 数学基础 + 算法与数据结构，2026-11-25 从人工智能独立成域；
  物理 AI 为 2026-11-25 新增第 8 域，空占位待填充）
- **仓库三层结构**：`sources/`（markdown 源数据，唯一手改处）→
  `materials/`（原始素材归档）→ `site/`（Hugo 站点本体）
- Agent 维护手册：`AGENTS.md`、`agents/`
- **数据一律纯文本 markdown**（内网 Windows 加密软件会破坏二进制文件，详见 AGENTS.md）

## 站点板块一览

| 页面 | 内容 | 数据源 |
|---|---|---|
| 首页 `/` | hero 系统面板 · 双轨学习路线 · 技能金字塔 · 点亮矩阵 · 图谱入口 | `data/skilltree.toml` |
| 技能 `/skills` | 技能标签墙（领域 → 子领域分组）+ 技能点文档（每技能一篇讲解，版本条 + 参考资源） | `sources/skills.md` + `sources/content/skills/` |
| 图谱 `/graph` | SVG 分区连线图：领域分列、技能 chip 常显、父子弧线 | 同上 |
| 研究 `/research` | 文献学习清单（方向 tab）+ 论文解读文章双栏 | `sources/research.md` |
| 论文 `/papers` | 前沿论文导航（领域标签分组，悬停卡片）+ **论文精读**（卡片「精读」链接直达 `/paper-notes/` 正文，页底全部精读列表） | `sources/papers.md` + `sources/content/paper-notes/` |
| 资源 `/resources` | 外部参考资源导航（一手链接 + 技能点关联；论文组联动 /papers） | `sources/resources.md` |
| 博客 `/posts` | 行业博文（专栏/文章/行业报告） | `sources/content/posts/` |
| 面试 `/interview` | 面试题库 / 面经 | `sources/content/interview/` |
| 关于 `/about` | 站点运行说明 | — |

## 数据流（改一处，全站同步）

```
sources/*.md（纯文本表格，唯一手改处）
   → python3 scripts/sync.py（五表校验 + 生成 toml + 快照归档 sources/history/）
   → site/data/*.toml（生成物，勿手改）
   → hugo -s site（构建）

sources/content/（内容库：技能讲解 / 论文精读 / 博客 / 研究 / 面试题）
   → 同一脚本自动发布为 site/content/ 对应板块文章（校验命名/字段/版本；
     幂等 + 僵尸清理 + 旧版快照 sources/history/content/）
   → 文章页渲染版本条（内容源路径 + v{version} + 修订规则）
```

## 目录速览

```
sources/           ★ 数据源（手改这里）：skills.md / positions.md / research.md / papers.md
                     / resources.md（外部资源导航）+ content/（★ 内容库：技能讲解/论文精读/
                     博客/研究/面试题，站内文章的唯一原始源头）
                     + history/ 快照归档（版本追溯）
materials/         ★ 原始素材归档（用户投喂原文 + 提取决策）
site/              ★ Hugo 站点：hugo.toml / content / data（脚本生成）/ themes
scripts/sync.py    五源同步 + 内容库自动发布（校验 + 快照 + 僵尸清理）
agents/            Agent 技能库（见下节）
.github/           GitHub Actions 部署工作流
```

## Agent 技能库（agents/）

| 技能 | 用途 |
|---|---|
| `blog-ops` | 博客日常运维：构建、预览验证、发文章、更新图谱、素材投喂 |
| `skill-extractor` | 从 JD / 文章 / 口述提取技能点，归类写入 `sources/skills.md` |
| `frontier-papers` | 前沿论文采集入库（alphaxiv/arXiv）→ `sources/papers.md` → `/papers` |
| `paper-deep-read` | 核心技术深度解读（七维框架）→ `sources/content/paper-notes/` → /papers 卡片「精读」链接（含 VLA/WAM + 自动驾驶待解读清单） |
| `paper-summary` / `paper-summary-simple` | 论文 PDF → 结构化中文摘要（含图表提取 / 快速版） |
| `paper-insert` / `vln-paper-insert` | 把论文摘要插入综述 / VLN 论文列表博文 |
| `vln-feed` | VLN / VLA 领域 RSS 抓取 + 中文研究周报 |
| `pdf-compressor` / `pdf-e2c` / `pdf-figure-extractor` | PDF 压缩 / 英文转中文版 / 图表提取 |
| `project-summary` / `speak-human` | GitHub 项目架构分析 / 把技术回复讲成人话 |

## 本地运行

```bash
python3 scripts/sync.py   # 若改过 sources/ 下的表（校验 + 生成 toml + 快照归档）
hugo -s site              # 构建验证
cd site && hugo server    # 预览：http://localhost:1313/onepage-ai-agent/
```

Hugo 安装位置：`~/.local/bin/hugo`（源码编译版 v0.170.1）。

## 外网部署到 GitHub Pages（手动，一次性）

内网无法访问 GitHub，以下步骤请在有外网的机器上执行：

1. 在 GitHub 创建仓库 `onepage-ai-agent`
2. 全局替换 `site/hugo.toml`、`AGENTS.md` 中的 `linksdl` 为你的 GitHub 用户名；
   同步替换 `README.md`、`site/content/about.md` 里的联系方式占位符
3. 把本目录推上去（`.gitignore` 已配置好）：

   ```bash
   git init -b main
   git add .
   git commit -m "init: hugo blog with skillpath theme"
   git remote add origin git@github.com:linksdl/onepage-ai-agent.git
   git push -u origin main
   ```

4. GitHub 仓库 → Settings → Pages → Source 选 **GitHub Actions**
   （`.github/workflows/hugo.yml` 已就位，push main 自动构建发布）
5. 访问 `https://linksdl.github.io/onepage-ai-agent/`

> 注意：`site/public/` 目录是构建产物，已被 gitignore，无需推送。

## 常用维护（AI Agent 或人工）

| 操作 | 命令 / 位置 |
|---|---|
| 改技能库 / 岗位 / 研究 / 论文 | 编辑 `sources/*.md` 对应表格 → `python3 scripts/sync.py` |
| 写任何文章（技能讲解/论文精读/博客/研究/面试题） | 落 `sources/content/<板块>/`（命名见其 README）→ `python3 scripts/sync.py` 自动发布 |
| 本地构建 | `hugo -s site` |
| 本地预览 | `cd site && hugo server`（访问 `/onepage-ai-agent/` 子路径） |
| 新建文章 | `cd site && hugo new posts/文章名.md` |
| 新建技能点文档 | `cd site && hugo new skills/<id>/index.md`（一技能一文件夹） |
| 更新学习进度 | 改 `sources/skills.md` 状态列 → `python3 scripts/sync.py` |
| 回溯历史版本 | `ls sources/history/<文件名>/`（每次改动自动存快照） |
| 表格损坏重建 | `python3 scripts/sync.py --init-md` |
