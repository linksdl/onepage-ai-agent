+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "HMI"
skill_id = "hmi"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "人机共驾、接管请求设计（TOR）"
math = false
source = "sources/content/skills/hmi.md"
+++

# HMI

> **等级**：高阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`hmi`

## 技能概述

人机共驾、接管请求设计（TOR）

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学深度学习 | Hochreiter 和 Schmidhuber - 1997 - Long Short-Term Memory.pdf | PDF |
| LLMs/llm-cookbook | 4. 向量数据库与词向量 Vectorstores and Embeddings.md | MD |
| LLMs/llm-cookbook | 6. 嵌入适配器 Embedding Adaptors.ipynb | IPYNB |
| LLMs/LLMs | 50-图解分布式训练（六）—— Pytorch的 DeepSpeed 详细解析.pdf | PDF |
| LLMs/LLMs | PyTorch模型训练调优&GPU并行加速宝典.pdf | PDF |
| AI Basics/动手学强化学习 | 第10章-Actor-Critic算法.ipynb | IPYNB |
| AI Basics/动手学强化学习 | Deep-Learning-with-PyTorch.pdf | PDF |
| AI Basics/动手学深度学习 | d2l-zh-pytorch.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- All content following this page was uploaded by Sepp Hochreiter on 03 April 2016.
- The user has requested enhancement of the downloaded file.
- This pap er will review an analysis of the problem and suggest a remedy/.
- With conventional /\Back/-Propagation Through Time/" /(BPTT/, e/.
- Outline of pap er/.
- Section /2 will brie/
y review previous work/.
- Section /6 will discuss LSTM/'s limitations and advantages/.
- Gradient/-descent variants/.
- Sections /1 and /3/)/.
- Neural Networks /(Lang et al/.
- Ring/'s approach/.
- Ring /(/1/9/9/3/) also prop osed a metho d for bridging long time lags/.
- See also b eginning of Section /5/.
- Filter Trained Recurrent Networks will b e useful for very long minimal time lags/.
- Second order nets/.
- It is not the /rst recurrent net metho d using MUs though/.

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive/00-产品与开发/20250110-自动驾驶产品经理全栈教程（视频+答疑）/自动驾驶产品经理全栈教程（视频+答疑）.pdf`（sha `8afb4a36477a`）· 第3页

智能驾驶与其它⾏业的差异有哪些？
智能驾驶产品不同于互联⽹等其他⾏业的产品，在技术深度、跨学科协作、产品复杂性、市场环境、⽤户群
体特性等⽅⾯，都具有明显不同，主要体现在：
（1）技术深度要求更⾼：智能驾驶涉及复杂的技术栈，如计算机视觉、深度学习、⾃动控制、⻋联⽹、传
感器融合等，产品经理需要理解算法原理、硬件接⼝和系统架构，以便与研发团队深⼊沟通；互联⽹等⾏业
更多关注前端产品开发（如互联⽹、消费应⽤），技术⻔槛相对较低，偏向需求挖掘与功能设计。
（2）跨学科协作需求更强：智能驾驶产品的实现，需要同时与软件团队（算法、数据）、硬件团队（传感
器、芯⽚）、系统集成团队（ECU开发、通信协议）等多个团队合作，协调不同领域的研发进度和技术挑
战；互联⽹等⾏业多以软件开发为主，团队协作涉及的学科较少，产品⽣命周期管理相对简单。
（3）产品复杂性更⾼：智能驾驶产品涉及软硬件协同，复杂的功能验证、冗余设计，以及安全法规的合规
性测试（如ISO 26262、ASPICE）。且实际应⽤需要应对各种复杂的真实场景（天⽓、交通状况等）；互联⽹
等⾏业通常只需要考虑⽤户需求，环境变量和系统复杂度的不可控性较低。
（4）市场和⽤户导向的差异：智能驾驶市场的决策链条更⻓，B端客户（⻋企、出⾏公司）和C端⽤户的需
求需同时考虑，此外，技术发展周期⻓，⾏业趋势对产品战略的影响巨⼤；互联⽹等⾏业的⽤户需求更明
确，产品可以快速迭代以适应市场变化。
（5）⽤户体验设计的差异：智能驾驶需要重点关注安全性、可靠性和⽤户对⾃动驾驶的信任感，同时需兼
顾复杂驾驶场景中的体验优化（如HMI设计）；互联⽹等⾏业更注重⽤户界⾯的美观性和交互流程的流畅
性，⽤户对错误的容忍度较⾼。
（6） 法规和伦理的挑战：智能驾驶产品受到严格的法规和政策约束（如不同国家对⾃动驾驶功能的分级和
审批），并且需要解决伦理问题（如事故责任划分）；互联⽹等⾏业的合规性关注较少，更多是⾏业惯例或公
司策略的限制。
由于产品特点的不同，智能驾驶相⽐于互联⽹等⾏业，对产品经理⼈员的综合素质要求更⾼：智能驾驶产品
经理的⻆⾊是技术与市场的桥梁，需要深刻理解技术逻辑，同时具有全局思维来规划产品路线图；相⽐之
下，其他⾏业的产品经理更偏向于需求导向，技术复杂性较低，关注点集中于⽤户体验和商业价值。

