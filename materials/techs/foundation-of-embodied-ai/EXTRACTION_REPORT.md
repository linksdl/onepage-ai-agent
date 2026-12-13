# skill-extractor 提取决策留档：具身智能基础（Foundation of Embodied AI）

- **信息源**：南科大 zengxiong《具身智能基础》公开课程（24 主题 / 理论 1–12 + 工程 13–19 + Agent 20–24）
- **仓库**：https://github.com/zengxiong111/Foundation_of_Embodied_AI （CC BY-NC-SA 4.0）
- **本地压缩包**：`~/Downloads/Foundation_of_Embodied_AI-main.zip`
- **原文归档**：本目录 `md/`（50 文件 / 24 主题中英双语）+ `pdf/` + `syllabus/` + `materials.json`
- **提取日期**：2026-12-13
- **执行 Skill**：`agents/skill-extractor/SKILL.md`（流程 0/1/1.5/6）

## 提取结论（一句话）

课程 24 主题共映射到 **86 个已存在技能点**，**无新建技能点、无遗漏**；
正文此前已 1:1 完整迁入 24 篇技能文档（`course-full-migration` 标记），
信息源与技能点的关系此前已挂接完毕。本次复核确认状态完整，不改动现有数据。

## 流程 0：信息源路由登记

- 台账：`sources/resources.md` 第 104 行 `feai-course`（课程类，一手 URL 已填）。
- 关联字段：挂 5 个代表技能 `vla;rl-ppo;sac;model-rl;agent-framework`（与其他课程行惯例一致，
  只挂核心代表点，全景映射由 `course_chapters.md` 承载）。

## 流程 1–3：技能点判定（三关）

- **领域过滤**：课程 24 主题均属 8 大领域中的「具身智能 / 人工智能 / 大小模型 / AI Agent / 工具平台 / 算法基础 / 物理 AI」，全部在收。
- **查重**（对照 `sources/skills.md` 394 点）：课程涉及的 86 个技能 id **全部已存在**，
  id/名称无全等冲突、无该建未建的兄弟点。
- **粒度**：课程讲解的原子概念（PPO 推导、Flow Matching、DAgger、EtherCAT、手眼标定等）均已拆到原子级并入现有 394 点，无需再拆。
- **入库清单**：无（新建 0）。
- **不提取清单及原因**：
  - 模型名 / 数据集名 / 论文名（GR00T、SONIC、π0.5、DreamZero、Dream-1、RLinf、SHAC、SuperMimic 等）→ 按规则「模型名/论文名不入库」，其技术原理归入所属技能点正文。
  - 英文版讲义 24 篇 → 与中文版同主题重复，正文迁移采用中文版（内容更完整），英文版仅归档。
  - Agents 总览 `Embodied_AI_Agents_ZH.md`（81K）→ 与 Part 01–05 拆分版标题 147↔147 一一对应、零独有内容，用拆分版已覆盖，不重复提取。

## 流程 1.5：已存在点补充完善

- **学习要点 / 来源 / 关系挂接**：课程已通过 `course_chapters.md`（24 主题 → 86 技能点）
  + 24 篇技能文档正文 + `resources.md` 课程行三处完成挂接，无需追加。
- **文档增量**：24 篇正文已 1:1 完整迁移（公式 / 表格 / 推导 / 代码 / 案例全保留），
  不做二次提炼，避免破坏原文完整性。

## 流程 6：技能点清单（86 个，按课程 24 主题）

见回复正文逐条列表（id + 中文名 + 等级 + 子领域），本留档不重复。

## 构建与提交

本次为复核型提取，未改动任何源表 / 正文 / 数据文件，故无新提交。
站点状态沿用上次提交 `7bbb3325`（正文 1:1 迁移）+ 规则更新 `e19c87d5`。
