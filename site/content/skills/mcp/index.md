+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "MCP"
skill_id = "mcp"
level = "基础"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "工具/资源/提示三大原语与服务器开发、WebMCP（浏览器端原生语义交互）、MHS（物理硬件接口规范）"
math = false
source = "sources/content/skills/mcp.md"
+++

# MCP

> **等级**：基础 ｜ **子领域**：工具与协议 ｜ **技能 ID**：`mcp`

## 技能概述

工具/资源/提示三大原语与服务器开发、WebMCP（浏览器端原生语义交互）、MHS（物理硬件接口规范）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践 | 37第5讲课件 MCP入门与Agent协议_学员版.pdf | PDF |
| LLMs/llm-cookbook | 3. 提示优化工具.ipynb | IPYNB |
| LLMs/llm-cookbook | 6. 工具和路由 Tools and Routing.ipynb | IPYNB |
| LLMs/LLMs | 64-大模型推理加速工具 —— vLLM.pdf | PDF |
| AI Basics/动手学自然语言处理 | 第2章-文本规范化.ipynb | IPYNB |
| AI Basics/动手学自然语言处理 | 第2章-文本规范化-checkpoint.ipynb | IPYNB |
| Learning/LLMs | 3. 提示优化工具.ipynb | IPYNB |
| Learning/LLMs | 6. 工具和路由 Tools and Routing.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「基础」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/08-3D场景重建/20250128-面向科研落地的3DGS全栈实战教程（视频+答疑）/第八章：升学和求职模块/第八章：升学和求职.pdf`（sha `f76c5acc9f87`）· 第5页

3DGS实际落地场景和未来趋势
自动驾驶之心
www.zdjszx.com
1.动态场景与4DGS的深化：当前动态3DGS（4DGS）通过时间维度建模运动轨迹，但仍需优化长期序列的连续性。未
来可能结合物理引擎或时序预测模型，实现更复杂的动态交互场景，如交通流模拟或人体运动分析；
2.生成式AI与3DGS融合：通过扩散模型（如Wonderland）或大语言模型生成3DGS场景，降低创作门槛。例如，单图
生成广阔视角场景的技术将进一步普及，推动元宇宙内容生态的自动化；
3.跨平台与轻量化部署：3DGS的低计算需求（单卡训练、分钟级优化）使其在移动端、XR设备中更具优势。未来可能
出现更多轻量化框架，如PICO的3DGS渲染插件，支持头显端实时渲染；
4.标准化与行业应用扩展：随着工具链完善（如Blender插件，MCP协议），3DGS将渗透至建筑、医疗（如内窥镜重
建）、教育等领域。数字孪生结合多源数据融合组成成智慧城市核心；
5.与NeRF的互补与融合：3DGS（显式点云）与NeRF（隐式辐射场）并非替代关系，而是互补。例如，NeRF用于高质
量静态场景，3DGS用于动态实时渲染，两者结合可能催生混合表示方法，平衡质量与效率。

### 来源：`Learning/LLMs-Git/happy-llm-main/Extra-Chapter/vlm-concatenation-finetune/README.md`（sha `f834c01ee779`）· 第一处改动：SmolVLM2的Tokenizers部分

首先需要改动的就是需要改动的是SmolVLM2的Tokenizers部分，这里面主要是涉及两个问题：

* 第一个问题是要将SmolVLM2用于指示图像位置的特殊令牌（Special Token）加入到Qwen3的Tokenizer当中，这么做的目的是防止SmolVLM2的图像Token`<image>`被切分为`<`、`image`、`>`三块。幸运的是，Qwen3本身在Tokenizers中预留了未来用于多模态的特殊特殊令牌`<|image_pad|>`。因此读者直接使用了`<|image_pad|>`代替了`<image>`。用于在文本中预留图像特征的插入点。

* 第二个问题是：SmolVLM2的chat_template和Qwen3的chat_template差别极大。chat_template的作用是通过格式化文本让模型清楚知道不同Token所代表的背景信息。用最近比较流行的话来说就是“上下文工程”（Context Engineering）。

这里我列举了一下Qwen3、SmolVLM2、Qwen2.5-VL在聊天场景下的上下文，供读者参考。

**Qwen3聊天上下文格式**

以给一张图片，问题是“你的名字是什么?”，模型回答是“我的名字是Qwen”为例子。模型的上下文如下：

```txt
<|im_start|>user
你的名字是什么?<|im_end|>
<|im_start|>assistant
<think>

</think>

我的名字是Qwen<|im_end|>

```

注意Qwen3上下文是没有预留图像位置的，但相比于一般的LLM和VLM多了一个用于插入模型思考过程的`<think><\think>`，以及包含额外的函数调用控制文本。为了便于读者理解，读者在在下面举了一个函数调用的例子。这些函数调用上下文用于控制模型调用外部函数、API或者MCP接口和接收其返回的信息。

考虑到篇幅限制，本文就不粘贴带函数调用、推理、思考等一系列上下文的信息了（笔者打印了下发现实在太长了）。感兴趣的读者可以在Qwen3的官方文处了解详细设计

可以说正是这些复杂的上下文信息让模型有可能实现推理、调用函数等多样化的能力。包括多模态理解任务也需要先对上下文进行设计。

**SmdwadwdoVLM2聊天上下文格式：**

以给一张图片，问题是“How many dog in there.”，模型回答是“There are Three dogs.”为例子。三种不同模型的上下文如下：

```txt
<|im_start|>User:<fake_token_around_image><row_1_col_1><image>...<image><fake_token_around_image><row_1_col_2><image>...<image><fake_token_around_image><row_1_col_3><image>...<image>...<fake_token_around_image><row_4_col_4><image>...<image>

<fake_token_around_image><global-img><image>...<image><fake_token_around_image>How many dog in there.<end_of_utterance>
Assistant: There are Three dogs.<end_of_utterance>
Assistan

### 来源：`PhyAI-shenlan/41-工业级 RAG系统与Agent应用开发实践/第1章 大模型与Agent入门/1.Agent第三期开班.pdf`（sha `540e960ac0ed`）· 第7页

《工业级RAG系统与Agent应用开发实践》- 第三期
第一周 6月18日 第1章：大模型与Agent入门
第二周 6月26日 第2章：提示词与ReAct基础
第三周 7月3日 第3章：朴素RAG搭建与评估
第四周 7月10日 第4章：RAG深度优化
第五周 7月17日 第5章：MCP入门与Agent协议
第六周 7月24日 第6章：DeepResearch复现
第七周 7月31日 第7章：多Agent架构与常用工具集成
第八周 8月7日 第8章：通用智能体Manus类应用实现
课程内容：见目录
更新时间：每周五晚7点（北京时间）
更新速度：每周更新1章，如果章节内容较多会分2次
更新
视频时长：每次1-2小时左右
课程周期：3个月左右
服务（答疑+批改作业）周期：同课程周期（约3个月）
注：如遇特殊情况，每周具体更新时间及内容以群内通知为准。
课程安排

