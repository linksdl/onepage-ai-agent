+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "场景生成"
skill_id = "scenario-gen"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "驾驶场景合成、危险场景构造与回放"
math = false
source = "sources/content/skills/scenario-gen.md"
+++

# 场景生成

> **等级**：高阶 ｜ **子领域**：数据与仿真 ｜ **技能 ID**：`scenario-gen`

## 技能概述

驾驶场景合成、危险场景构造与回放；世界场景图结构化条件、天气/光照/时辰条件化重生成

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 6.生成回答 Generating_Answers.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |
| LLMs/LLMs | 2023年  【100页】从CHAT-GPT到生成式AI(Generative AI)：人工智能新范式，重新定义生产力.pdf | PDF |
| LLMs/LLMs | 41-大模型（LLMs）LLM生成SFT数据方法面.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 2.5-生成方法串讲.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 3D数字人生成基础.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 2D数字人生成基础.md | MD |
| AI Basics/动手学强化学习 | 基于生成对抗网络与逆向强化学习的机器人汉字笔画书写方法研究_吕骥图.caj | CAJ |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/07-论文带读/20240115-世界模型与自动驾驶论文带读课程（视频+答疑）/世界模型与自动驾驶论文带读课程（ 视频+答疑）/015.第八讲课件.pdf`（sha `5c57a2837be5`）· 第7页

背景
自动驾驶之心
自动驾驶的发展
两点观察
• 传统的分模块化的方式可解释性较强:
• 感知
• 预测
• 规划
• 控制
• 人类驾驶员通过视觉信息以端到端的方
式调整方向和油门（刹车）
• 人类驾驶员能够预测 near feature
• 思考: 能否像人类驾驶员一样直接输出控
制信号并且预测将来的场景.
方法
1. 利用MLLM & LLM的推理能力和泛化能力
2. 受MLLM中interleaved document 影响 , 提出the interleaved
vision-action pair:  统一视觉features和控制信号的格式.
3. 将控制信号用文本来表达
4. 把历史 vision-action pairs 和当前的视觉tokens 作为输入, 预测
当前桢的 控制信号
5. 再基于历史的 vision-action pairs 和预测的控制信号 用VDM 预
测接下来的frames. 【意味着预测的action会直接影响将来的
场景生成】

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20250815-端到端与VLA自动驾驶小班课（视频+答疑）-OK/端到端与VLA自动驾驶小班课/课件资料/4.3 基于世界模型的一段式端到端.pdf`（sha `1e635269f73d`）· 第16页

4.3.2 OccLLaMA: An Occupancy-Language-Action Generative World Model
for Autonomous Driving
• 复旦，清华，2024
• 将LLM引入
• 用VQVAE式的做法，将场景的embedding离散化，
也即token化
• 将轨迹动作也离散化，token化
• 对话文本正常token化
• 构建了一个occupancy-language-action的
vocabulary
• 输入和训练LLaMA
• 场景生成、轨迹规划、对话都可以通过next
token prediction的方式完成
自动驾驶之心

