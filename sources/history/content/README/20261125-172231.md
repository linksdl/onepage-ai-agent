# content/ —— 内容库（唯一原始内容源头）

**所有正式文章的最原始 markdown 全部落在这里**：技能讲解 / 论文精读 /
个人博客 / 研究文章 / 面试题。站内 `site/content/<板块>/` 一律是
`scripts/sync.py` 自动生成的**发布副本（勿手改）**——改内容只改本目录，
然后 `python3 scripts/sync.py && hugo -s site`。

## 板块映射（子目录名 = 站内 section）

| 子目录 | 内容 | 发布到 | 命名 |
| --- | --- | --- | --- |
| skills/ | 每个技能点一篇讲解（375 点逐篇建） | site/content/skills/\<id\>/index.md | `<技能id>.md` |
| paper-notes/ | 论文精读文章（导航并入 /papers：卡片「精读」链接 + 底部文章列表） | site/content/paper-notes/ | `yyyy-mm-dd-<slug>.md` |
| posts/ | 个人博客 / 专栏 / 行业报告 | site/content/posts/ | `yyyy-mm-dd-<slug>.md` |
| research/ | 研究方向文章（综述/精读长文） | site/content/research/ | `yyyy-mm-dd-<slug>.md` |
| interview/ | 面试题库 / 面经 / 高频考点（一文件一主题，topics 挂「面试题库」） | site/content/interview/ | `yyyy-mm-dd-<slug>.md` |

- slug 用小写英文数字连字符（即 URL 名）；**文件名日期必须与 front matter
  `date` 一致**（sync 校验）；版本升级不改文件名（URL 一次发布即冻结）
- 全库 slug 唯一；`draft = true` 不发布（未完成稿留在库里）
- `source` 字段由发布链自动注入，**禁手填**

## front matter 约定（TOML `+++`）

**通用**：`title`（research 须与 sources/research.md 学习记录条目精确匹配）、
`date`、`description`（建议填）、`version`（可省默认 1，修订时 +1）、
`updated`（可省默认 = date，须 ≥ date）、`draft`（可省）、`math`
（可省，逐篇 KaTeX 开关，四板块默认开）。

**板块特有**：

| 板块 | 特有字段 | 校验 |
| --- | --- | --- |
| skills/ | 无（title/skill_id/level/status 由 sync 从 skilltree 注入，禁填） | 文件名 = 技能点 id，必须存在于 sources/skills.md |
| paper-notes/ | `paper`（可选 = 论文 abbr） | 填则必须存在于 sources/papers.md |
| posts/ | 五维：categories/levels/topics/tags/series | categories ⊆ 八大领域、levels ⊆ 五级、topics ⊆ 四专题 |
| research/ | `direction`（必填）、`minutes`（可选） | direction ∈ sources/research.md 九方向 |

skills/ 正文骨架参考 `site/archetypes/skills.md`：核心知识点 → 验收自测 →
学习资源 → 学习顺序 → 跨领域交叉。

## 版本管理

1. 修订 = 改源头文件 → `version` +1 → `updated` 改当天 → sync
2. 每次成功 sync 自动做两件事：**重发布**（站内副本刷新）+ **快照归档**
   （旧版进 `sources/history/content/<板块>/<文件名去后缀>/<时间戳>.md`，
   与五源表同一套 sha256 账本机制，全程可回溯）
3. 页面渲染版本条：内容源路径 + v{version} + updated 日期 + 修订规则说明

## 技能 ↔ 资源关联（双向）

- 正向：`sources/resources.md` 每条资源「关联技能点」列挂技能 id
  （`sources/papers.md` 论文走「标签」列）——唯一手工源
- 反向：sync 聚合生成反向索引，**技能讲解文章页自动渲染「参考资源」
  chips**（关联该技能的全部资源 + 论文）——改资源表挂技能即自动出现，
  零双份维护

## 铁律

- 链接一律最原始一手出处，没有就填 —，不编造（同 papers/resources 台账）
- **勿编造占位文章**：文章一律用户写作/口述/明确发起后由 Agent 落盘
- 正文：中文叙述 + 英文术语，公式 `$…$` / `$$…$$`（KaTeX 已本地化）
