+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "扩散策略 RL 微调"
skill_id = "diffusion-rl"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "DPPO（去噪链 MDP 化+链内 PPO-Clip）、ReinFlow（注入噪声算精确似然、BC→RL）、FPO/FQL 免似然路线"
math = false
source = "sources/content/skills/diffusion-rl.md"
+++

# 扩散策略 RL 微调

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`diffusion-rl`

## 技能概述

DPPO（去噪链 MDP 化+链内 PPO-Clip）、ReinFlow（注入噪声算精确似然、BC→RL）、FPO/FQL 免似然路线

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/40-人形机器人运动控制 | 21-2实践4：蹲姿行走策略，G1速度+骨盆高度MDP设计.pdf | PDF |
| LLMs-Re/大模型微调.pdf | 大模型微调.pdf | PDF |
| RL Books/RLbook2020.pdf | RLbook2020.pdf | PDF |
| LLMs/llm-cookbook | 2. 为什么要微调 Why finetune.ipynb | IPYNB |
| LLMs/llm-cookbook | 4. 指令微调 Instruction finetuning.ipynb | IPYNB |
| LLMs/LLMs | 60-怎么让英文大语言模型支持中文？（三） —— 对预训练模型进行指令微调.pdf | PDF |
| LLMs/LLMs | GPT4 GPTs are GPTs- An Early Look at the Labor Market Impact Potential of Large Language Models.pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | AI视频训练与微调技术.md | MD |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 实践4：蹲姿⾏⾛策略，G1速度+⻣盆⾼度MDP
- 深蓝学院《⼈形机器⼈运动控制》课程第3章
- 本作业在mjlab框架中完成MDP设计→并⾏训练→Viser可视化验证
- 的完整RL⼯作流，为UnitreeG1设计并实现速度+⻣盆⾼度双指令MDP，训练策略使其能在平地
- mjlab是⾯向⼈形/⾜式机器⼈的轻量级RL训练框架，底层基于MuJoCo物
- MuJoCo在接触动⼒学建模上精度⾼，Warp则⽀持在单块GPU
- 上同时rollout并⾏环境，⼤幅缩短策略训练时间。
- 近年来RSS、CoRL、RA-L等⼈形机器⼈⽅向的顶
- 会/期刊⼯作中，越来越多团队采⽤mjlab或其上游⽣态进⾏locomotion研究——掌握mjlab的任务
- 注册、MDP配置、train/play命令是进⼊该⽅向研究的实⽤技能。
- 主任务（完成全部TODO后训练）：
- 掌握mjlab⼯作流 会使⽤ list-envs / train / play ，理解任务
- 理解双指令MDP 掌握velocity+base_height联合指令空间的设计与采样
- 实现⾼度指令逻辑 在 height_command.
- 完成环境接线 在 env_cfgs.
- 实现⾼斯跟踪奖励 编写 track_base_height 及速度跟踪奖励的误差与

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。
