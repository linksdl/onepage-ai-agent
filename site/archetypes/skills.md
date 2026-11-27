+++
# 技能点文档模板（每个技能一个文件夹：site/content/skills/<id>/index.md）
# 生成：cd site && hugo new skills/<id>/index.md（或 Agent 直接创建）
# <id> 必须与 sources/skills.md 表里的 id 一致。
title = "{{ replace .File.ContentBaseName "-" " " | title }}"
description = ""
skill_id = ""
# level：入门 / 基础 / 进阶 / 高阶 / 资深（与表格一致）
level = ""
# status：planned / learning / mastered（与表格一致）
status = "planned"
draft = false
+++

## 核心知识点

（章节化，每章 2-5 个知识点；公式用 `$…$` / `$$…$$`，KaTeX 已本地化）

## 验收自测

（每章末 3-5 个问题，能答出 = 过关）

## 学习资源

| 类型 | 名称 | 说明 |
| --- | --- | --- |
| 论文 | | |

（只列真实存在的资源；不确定 URL 留「外网补链」，严禁编造）

## 学习顺序

先学什么 → 后学什么

## 跨领域交叉

（用技能点 id 引用其他子领域相关技能）
