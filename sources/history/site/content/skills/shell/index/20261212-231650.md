+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Shell"
skill_id = "shell"
level = "基础"
status = "mastered"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "bash/zsh、管道与重定向、grep/sed/awk、脚本编程"
math = false
source = "sources/content/skills/shell.md"
+++

# Shell

> **等级**：基础 ｜ **子领域**：工具使用 ｜ **技能 ID**：`shell`

## 技能概述

bash/zsh、管道与重定向、grep/sed/awk、脚本编程

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 2. 基于嵌入的检索技术概述 Overview of embeddings-based retrieval.ipynb | IPYNB |
| AI Basics/动手学强化学习 | Simulation Tools for Model-Based Robotics.pdf | PDF |
| AI Basics/动手学强化学习 | Unsupervised Perceptual Rewards.pdf | PDF |
| AI Basics/动手学深度学习 | transposed-conv_origin.md | MD |
| AI Basics/动手学深度学习 | transposed-conv.md | MD |
| AutoDrive/03-规划控制与预测 | 5_14. game_theory_based_interactive_planning.pptx.pptx | PPTX |
| AutoDrive/03-规划控制与预测 | 012.4. game_theory_based_interactive_planning.pptx | PPTX |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Large VLM-based Vision-Language-Action Models for Robotic Manipulation A Survey.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`Learning/LLMs-Git/happy-llm-main/docs/学习与环境准备.md`（sha `dfdcf5ed8b96`）· 5.1 创建独立环境

推荐为第八章单独创建 Python 3.13 环境：

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r docs/chapter8/requirements.txt
```

如果尚未安装 uv，可以先执行 `python -m pip install --upgrade uv`。Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1` 激活环境。安装完成后，可以确认本章锁定的 PyTRIO 版本：

```bash
python -c "from importlib.metadata import version; print(version('pytrio'))"
```

