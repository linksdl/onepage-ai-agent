+++
# 新文章模板（`hugo new posts/<文件名>.md` 自动生成）
# AI Agent 新增文章时：填全 front matter，正文用中文写，技术名词保留英文。
title = "{{ replace .File.ContentBaseName "-" " " | title }}"
date = "{{ .Date }}"
description = ""
# categories：领域，必须取自 data/skilltree.toml 中的 domain name
categories = []
# levels：等级，只允许 入门 / 基础 / 进阶 / 高阶 / 资深
levels = []
# topics：专题，只允许 前沿研究 / 工程优化 / 行业跟踪 / 面试题库
topics = []
# tags：本文覆盖的技能点（与 data/skilltree.toml 中的 skill name 对应）
tags = []
# series：同一条学习路径下的文章归为一个系列
series = []
# draft = true
+++
