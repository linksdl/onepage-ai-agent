---
name: blog-ops
description: 维护《一个具身智能算法工程师的觉悟》Hugo 博客的日常操作：构建、本机预览验证、新增文章、更新技能图谱（skilltree）、素材投喂落盘知识库文档。当用户要求"发文章/更新路线图/预览博客/构建站点/处理素材"时使用。
---

# blog-ops：博客运维技能

适用于仓库 `onepage_ai_agent/`（Hugo + 自研 skillpath 主题 + GitHub Pages）。
先读仓库根目录的 `AGENTS.md` 了解全局约定，再按下面流程操作。

**仓库三层结构（2026-11-25）**：`sources/`（markdown 源数据，唯一手改处）/
`materials/`（原始素材归档）/ `site/`（Hugo 站点本体，data/ 下 toml 均为生成物）。
所有数据改动：改 `sources/*.md` → `python3 scripts/sync.py` → `hugo -s site`。

## 流程 1：新增一篇文章

1. `cd site && hugo new posts/<kebab-案例文件名>.md` 生成模板
2. 填写 front matter：
   - `categories` = 技能树领域名（如 `["大小模型"]`）
   - `levels` = 入门/基础/进阶/高阶/资深 之一
   - `tags` = 本文覆盖的技能点
   - `description` = 一句话摘要（列表页展示）
3. 正文：中文叙述 + 英文术语，站内引用用 `{{< relref "目标文件名" >}}`
4. 构建：`hugo -s site`（0 报错 0 警告才算过）
5. 把 `sources/skills.md` 对应技能点行「状态」改为
   学习中/已点亮（如需关联文章，备注在 学习要点 或后续按需扩展），
   跑 `python3 scripts/sync.py`（自动校验 + 快照归档旧版）
6. 再 `hugo -s site` 一次 → 请用户 `cd site && hugo server` 过目

## 流程 2：更新技能树（技术知识图谱）

**唯一数据源是 `sources/skills.md`（markdown 表格技能库文档）**——链路：
`sources/skills.md`（VSCode 直接编辑）→ `python3 scripts/sync.py`
（校验+同步+快照）→ `site/data/skilltree.toml`（渲染数据，勿手改）→ `hugo -s site`。

**知识体系四层**：领域（人工智能/大小模型/自动驾驶/具身智能/AI Agent/工具平台/算法基础）
→ 子领域（如 机器学习/感知/大脑/工具调用，可跨领域）→ 技能体系（复合技能）
→ 原子技能；每个技能点带等级（入门/基础/进阶/高阶/资深）与状态。

- 表格结构：等级五节的技能点表（id/技能/学习要点/状态/**父节点**/**子节点**/
  **所属子领域**/来源）+ 文末学习序列表（→ 有序）+ 子领域表 + 领域表
- 父/子节点双向显式声明体系组合关系（分号分隔），同步取两方向并集为 subskills
- 子领域可跨领域（「所属领域」列分号分隔）；领域技能成员由子领域聚合反查生成
- Agent 改库：直接编辑 md 表格（行级增删改）→ 跑同步 → hugo；
  **不改 site/data/ 的 toml**（生成物）
- 用户改表格后：跑 `python3 scripts/sync.py && hugo -s site`；校验错误会列出
  具体行问题，修复后重跑；表格损坏用 `--init-md` 从 toml 重建
- ⚠ 内网加密软件会破坏被 Excel/WPS 等打开过的二进制文件（xlsx 已两次损坏），
  技能库一律用 markdown 表维护，严禁转存 xlsx

`site/data/skilltree.toml` 模型（生成物）：**四层粒度**——
- 原子技能 `[[skill]]`（拆到最基本，如 linux/git/docker，`subdomains` 挂子领域）
- 技能体系 = 带 `subskills` 的复合技能（如 PyTorch = pt-autograd+pt-data+pt-amp+pt-ckpt）
- `[[subdomain]]` 子领域（areas 所属领域可跨）+ `[[domain]]` 领域（聚合反查）
- `[[module]]` 学习序列（有序）
- 改完 `hugo -s site` 构建；标签墙、首页矩阵与统计自动刷新

### 岗位 / 研究数据（同链路）

- 岗位：`sources/positions.md`（`| 领域 | 岗位 | 说明 | 技能点 |`）→ sync →
  `site/data/positions.toml` → 首页 A 轨领域卡岗位 chips
- 研究：`sources/research.md`（`## 学习记录` 日期/方向/标题/分钟 +
  `## 方向说明`）→ sync → `site/data/research.toml` → /research 页；
  用户口述「读完 XX 综述 N 分钟」即在 学习记录 追加一行
- 三表共用 `scripts/sync.py`，快照归档同步发生

## 流程 2b：素材投喂（用 skill-extractor 技能执行）

1. 判断新技能点 → 归类（领域/子领域/技能体系）→ 入库 → 按需撰写文档，
   全流程见 `agents/skill-extractor/SKILL.md`
2. 素材原文留档 `materials/`（不进 site/content/），提取决策记录在素材文件后
   （入库清单 + 不提取原因，参考 materials/embodied_ai_glossary.md 格式）
3. `python3 scripts/sync.py && hugo -s site` → 标签数确认 → 汇报提取清单
4. **禁止**：给没有素材支撑的技能点编造文档内容；posts/research 文章一律等真实素材
5. 演进方向：后续自动检索论文补充图谱节点（用户已定的长期愿景）

## 流程 3：本机预览验证

```bash
cd site && hugo server --bind 127.0.0.1 --port 1313   # 后台运行（勿传 --baseURL 覆盖）
# 页面在子路径下（与生产一致）：
curl -s http://127.0.0.1:1313/onepage-ai-agent/ | head -50
```

必查页面：`/onepage-ai-agent/`（首页）、`/skills/`（知识库）、`/skills/<id>/`、
`/graph/`、`/research/`、`/posts/`。KaTeX 验证（skills 文档页公式渲染）：
chrome-headless `--dump-dom` 后 grep `class="katex` 应大于 0。
验证完停掉 server（`pkill -x hugo`，勿用 pkill -f "hugo server"——会误杀
自己的 shell）。**内网无法 push，部署由用户外网完成。**

## 流程 4：故障排查

| 症状 | 排查 |
|---|---|
| `hugo: command not found` | `~/.local/bin/hugo` 软链是否还在；重装见 AGENTS.md |
| 页面 404 | front matter 是否 draft；`levels/categories` 拼写 |
| 路线图空白 | `site/data/skilltree.toml` TOML 语法错误（数组表嵌套层级） |
| 预览首页变白 | server 是否被传过 `--baseURL`（模板热重建后会打回子路径）；重启不带该参数，从子路径访问 |
| 样式失效 | 主题内 static/css 三个文件是否齐全 |

## 输出规范

- 每次维护结束，向用户报告：改了哪些文件、构建结果、预览地址
- 按用户要求把本次对话要点写入 memory（见用户偏好）
