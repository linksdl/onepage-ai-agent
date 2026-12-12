+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "LAM"
skill_id = "lam"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "无动作标注视频学习潜在动作表征"
math = false
source = "sources/content/skills/lam.md"
+++

# LAM

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`lam`

## 技能概述

无动作标注视频学习潜在动作表征

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | lamini安装使用教程.md | MD |
| LLMs/llm-cookbook | lamini安装使用教程.pdf | PDF |
| LLMs/LLMs | 34-基于lora的llama2二次预训练.pdf | PDF |
| LLMs/LLMs | The Llama 3 Herd of Models.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | OccLLaMA.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 35 4.3_LLaMA-Adapter-V1V2.pdf | PDF |
| AI Basics/Deep-Learning-Interview-Book | SLAM.md | MD |
| Learning/LLMs | lamini安装使用教程.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 本课程中我们会看到很多`from llama import BasicModelRunner`这样的代码，可能很多同学以为要安装`llama`库，其实不然，<b>我们要安装的是`lamini`库</b>，`llama`只是`lamini`库的一个子集。
- 以下为`lamini`库的安装和使用说明。
- `lamini`库的安装非常简单，只需要执行以下命令即可：
- ai/)注册一个账号获取api key，才能使用`lamini`库的全部功能。
- 账号注册可以使用谷歌邮箱（默认）或者其他邮箱。
- 注册完成后点击官网左上角的`Account`即可看到自己的 api key 以及剩余额度。
- `lamini`默认需要在你的用户目录下创建一个配置文件 `~/.
- yaml`，然后按如下方式写入配置信息：
- 用户目录在Windows系统一般为`C:\Users\Administrator`， 在 Linux/maxOS 一般为`~/`。
- 鉴于默认方式较为麻烦，我们给大家提供一种更为方便的方法。
- 当我们需要用到`llama`的`LLMEngine`或`BasicModelRunner`类时，直接将`production.
- key`写入类的参数`config`中即可，比如：
- 只需将`<YOUR-KEY-HERE>`替换为我们在`lamini`官网的api key即可。
- 如果担心代码泄露api key的话，可以仿照使用ChatGPT的方式，用一个配置文件来存储`production.
- 基于lora的llama2二次预训练
- 宁静致远 2024年01月27日 20:47

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
