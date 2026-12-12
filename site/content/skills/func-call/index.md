+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Function Calling"
skill_id = "func-call"
level = "基础"
status = "learning"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "工具 schema 设计、错误处理、循环终止条件"
math = false
source = "sources/content/skills/func-call.md"
+++

# Function Calling

> **等级**：基础 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`func-call`

## 技能概述

工具 schema 设计、错误处理、循环终止条件

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 4. 在 LangChain 中调用 OpenAI Function Calling.ipynb | IPYNB |
| LLMs/llm-cookbook | 2. OpenAI函数调用 OpenAI Function Calling.ipynb | IPYNB |
| Learning/LLMs | 4. 在 LangChain 中调用 OpenAI Function Calling.ipynb | IPYNB |
| Learning/LLMs | 2. OpenAI函数调用 OpenAI Function Calling.ipynb | IPYNB |
| Learning/LLMs-Interview | 4. 在 LangChain 中调用 OpenAI Function Calling.ipynb | IPYNB |
| Learning/LLMs-Interview | 2. OpenAI函数调用 OpenAI Function Calling.ipynb | IPYNB |
| LLMs/LLMs | 64-大模型推理加速工具 —— vLLM.pdf | PDF |
| AI Basics/动手学强化学习 | 机器人流水线自动装卸平台虚拟实验设计与强化学习初探_陈荣川.caj | CAJ |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/深蓝大模型微调与部署-ok/第五章 微调后的模型评估/第四期Project2大作业-模型工具调用.pdf`（sha `9b47e2ff3d15`）· 第1页

大作业：工具调用微调作业说明
在前四节课程中，大家已系统掌握微调核心流程，包括：基座模型下载、领域数据收集与微调数据集生
成、基于 FireFly 框架微调 Qwen 模型以增强归纳总结能力，以及微调后的能力验证与批量生成操作。至
此，大家已具备完整的模型微调基础能力。
工具调用（Function Calling）是大模型作为智能体（Agent）的核心功能之一 —— 例如，当你让大模型
查询 “今日天气” 时，由于大模型未内置实时天气数据，需调用外部天气查询工具，这种主动调用工具的
能力即为 Function Calling 能力。那么，能否沿用此前的微调流程，让模型具备工具调用能力呢？
答案是肯定的。工具调用微调的整体流程与前序 “归纳总结能力微调” 基本一致，核心差异仅两点：微调
数据集的格式不同、效果评估以 “准确率” 为核心指标。
一、数据格式说明
工具调用微调数据集需包含关键交互逻辑与工具定义，以下为完整的数据示例，可直接参考构建自有数
据集：
二、训练操作步骤
2.1 执行训练命令
直接运行以下 bash 命令启动训练，核心参数已封装在配置文件中，可根据需求修改：
{
    "conversations": [
        {"from": "human", "value": "我需要一个新的密码。你能帮我生成一个吗？"},
        {"from": "gpt", "value": "当然可以！您希望您的密码有多长？您是否希望它包含数字和符
号？"},
        {"from": "human", "value": "我想让它变成12个字符长，包含数字但不含符号。"},
        {"from": "function_call", "value": "{\"name\":
\"generate_random_password\", \"arguments\": {\"length\": 12,
\"include_numbers\": true, \"include_symbols\": false}}"},
        {"from": "observation", "value": "{\"password\": \"a3b5c7d9e1f2\"}"},
        {"from": "gpt", "value": "这里是你新的密码：a3b5c7d9e1f2。请确保将其保存在一个安
全的位置。"}
    ],
    "tools": "[{\"name\": \"generate_random_password\", \"description\": \"生成一
个随机密码，并提供自定义选项\", \"parameters\": {\"type\": \"object\", \"properties\":
{\"length\": {\"type\": \"integer\", \"description\": \"密码的长度\"},
\"include_numbers\": {\"type\": \"boolean\", \"description\": \"密码中包含数字\"},
\"include_symbols\": {\"type\": \"boolean\", \"description\": \"密码中包含符号\"}},
\"required\": [\"length\"]}}]"
}
bash train_tools.sh train_args/sft/lora/qwen2-

