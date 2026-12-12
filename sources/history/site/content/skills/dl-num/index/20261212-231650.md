+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "数值方法"
skill_id = "dl-num"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "FP16/BF16/FP32、Loss Scaling、LogSumExp、PTQ/QAT 量化数学"
math = false
source = "sources/content/skills/dl-num.md"
+++

# 数值方法

> **等级**：进阶 ｜ **子领域**：数学基础 ｜ **技能 ID**：`dl-num`

## 技能概述

FP16/BF16/FP32、Loss Scaling、LogSumExp、PTQ/QAT 量化数学

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/LLMs | 19-Scaling Language Models  Methods, Analysis.pdf | PDF |
| LLMs/LLMs | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf | PDF |
| PhyAIs/20250915-具身大脑+小脑算法与实战全栈教程-ok | Scaling diffusion policy in transformer to 1 billion parameters for robotic manipulation.pdf | PDF |
| Learning/LLMs | 19-Scaling Language Models  Methods, Analysis.pdf | PDF |
| Learning/LLMs | 16-Scaling Down to Scale Up A Guide to Parameter-Efficient Fine-Tuning.pdf | PDF |
| Learning/LLMs-Interview | 17-Pythia A Suite for Analyzing Large Language Models Across Training and Scaling.pdf | PDF |
| Learning/LLMs-Interview | 19-Gopher Scaling Language Models Methods Analysis and Insights from Training Gopher.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/ppt汇总/机器人抓取与操作介绍.pdf`（sha `c8b92e6c7f3c`）· 第19页

p 雅可比矩阵和IK位置求解方法
p 伪代码：
p 注意Jacobian求逆的数值方法
• LM，SVD，QP等
p 注意local minimum的处理方法
• Line search等
IK LM方法求Jacobian逆
19
????? = ????? + ?−1????
经典方法-逆运动学

