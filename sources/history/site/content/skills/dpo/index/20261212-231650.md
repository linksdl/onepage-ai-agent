+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "DPO"
skill_id = "dpo"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "直接偏好优化、无奖励模型的推导与应用、IPO/KTO/ORPO/SimPO 变体"
math = false
source = "sources/content/skills/dpo.md"
+++

# DPO

> **等级**：进阶 ｜ **子领域**：后训练与对齐 ｜ **技能 ID**：`dpo`

## 技能概述

直接偏好优化、无奖励模型的推导与应用、IPO/KTO/ORPO/SimPO 变体

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 39 4.5_DPO代码实战.pdf | PDF |
| LLMs/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |
| AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA） | 41 4.6_KTO.pdf | PDF |
| Learning/LLMs | 77-思维链 Chain-of-Thought（COT）变体篇.pdf | PDF |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- • 保持训练模型与reference model的分布一致
- ➢ 含义：KL散度通常用于比较一个概率分布与另一个参考概率分布的接近程度
- ➢ 假设我们有两个概率分布 P 和 Q，其中 P 是真实分布，而 Q 是模型或估计分布。
- • 非负性：KL散度总是非负的，即 DKL(P∣∣Q)≥0；
- • 零值条件：只有当 P 和 Q完全相同时，KL散度才等于零，即 DKL(P∣∣Q)=0，当且仅当 P=Q；
- • 不对称性：KL散度不是距离度量，因为它不满足对称性和三角不等式。
- • 假设有两个离散的概率分布 P 和 Q，它们分别定义为P={0.
- • 可以将这些概率分布看作是三个可能事件的发生概率，
- • 那么分布 P 和 Q 之间的差异程度为0.
- • 简单版本：将KL散度带入RLHF的目标函数
- 可以求解出最优策略，再将最优策略的公
- ➢ Bradley-Terry model是一种用于比较和排序多个项目或实体的统计模型。
- 它最初由Ralph Bradley和Milton Terry在
- 1952年提出，主要用于体育比赛中的胜负预测。
- • 每个项目或实体都有一个潜在的能力值，这个值反映了该项目在与其他项目比较时获胜的概率；
- • 每个项目 i 有一个潜在的能力值 αi，当项目 i 和项目 j 进行比较时，项目 i 获胜的概率为：

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AI Basics/动手学强化学习/DeepLearning-master/DeepLearning-master/Books/Deep-Learning-with-PyTorch.pdf`（sha `923eba59ed66`）· 第3页

'PSPOMJOFJOGPSNBUJPOBOEPSEFSJOHPGUIJTBOEPUIFS.BOOJOHCPPLT
QMFBTFWJTJU
XXXNBOOJOHDPN5IFQVCMJTIFSPGGFSTEJTDPVOUTPOUIFTFCPPLTXIFOPSEFSFEJORVBOUJUZ
'PSNPSFJOGPSNBUJPO
QMFBTFDPOUBDU
4QFDJBM4BMFT%FQBSUNFOU
.BOOJOH1VCMJDBUJPOT$P
#BMEXJO3PBE
10#PY
4IFMUFS*TMBOE
/:
&NBJM&SJO5XPIFZ
DPSQTBMFT!NBOOJOHDPN
¥CZ.BOOJOH1VCMJDBUJPOT$P"MMSJHIUTSFTFSWFE
/PQBSUPGUIJTQVCMJDBUJPONBZCFSFQSPEVDFE
TUPSFEJOBSFUSJFWBMTZTUFN
PSUSBOTNJUUFE
JO
BOZGPSNPSCZNFBOTFMFDUSPOJD
NFDIBOJDBM
QIPUPDPQZJOH
PSPUIFSXJTF
XJUIPVUQSJPSXSJUUFO
QFSNJTTJPOPGUIFQVCMJTIFS
.BOZPGUIFEFTJHOBUJPOTVTFECZNBOVGBDUVSFSTBOETFMMFSTUPEJTUJOHVJTIUIFJSQSPEVDUTBSF
DMBJNFEBTUSBEFNBSLT8IFSFUIPTFEFTJHOBUJPOTBQQFBSJOUIFCPPL
BOE.BOOJOH
1VCMJDBUJPOTXBTBXBSFPGBUSBEFNBSLDMBJN
UIFEFTJHOBUJPOTIBWFCFFOQSJOUFEJOJOJUJBMDBQT
PSBMMDBQT
3FDPHOJ[JOHUIFJNQPSUBODFPGQSFTFSWJOHXIBUIBTCFFOXSJUUFO
JUJT.BOOJOHTQPMJDZUPIBWF
UIFCPPLTXFQVCMJTIQSJOUFEPOBDJEGSFFQBQFS
BOEXFFYFSUPVSCFTUFGGPSUTUPUIBUFOE
3FDPHOJ[JOHBMTPPVSSFTQPOTJCJMJUZUPDPOTFSWFUIFSFTPVSDFTPGPVSQMBOFU
.BOOJOHCPPLT
are printed on paper that is at least 15 percent recycled and processed without the use of
elemental chlorine.
Manning Publications Co.
20 Baldwin Road Technical
PO Box 761
Shelter Island, NY 11964
Cover designer: Leslie Haimes
ISBN: 9781617297120
Printed in the United States of America
1 2 3 4 5 6 7 8 9 10 - EBM - 24 23 22 21 20 19

### 来源：`AutoDrive/00-产品与开发/20250930-面向自动驾驶的C++实战教程-OK/16.面向自动驾驶的C++实战教程（视频 答疑）/面向自动驾驶的C++实战_第4章.pdf`（sha `e61023414d16`）· 第8页

1. 自动驾驶代码是怎么命名的？
自动驾驶之心
www.zdjszx.com
1.2 命名规范：驼峰法和下划线法
命名法 具体方式 常用场景 示例
小驼峰命名法
第一个单词以小写字母开
头，后续单词的首字母大
写
变量、函数、方法
firstName, lastName, age,
getUserProfile(),
calculateTotalAmount()
大驼峰命名法 每个单词的首字母都大写 类、接口、构造函数、枚 举 Person, UserService, DatabaseManager, FileUtils, MainActivity
全小写下划线命名法 所有字母都小写，单词之 间用下划线 _ 分隔 变量、函数、方法（主要 在 Python、Ruby 等语言中 使用） first_name, last_name, age, get_user_profile(), calculate_total_amount()
全大写下划线命名法
（Upper Snake Case
）
所有字母都大写，单词之
间用下划线 _ 分隔 常量、枚举值 MAX_SIZE, API_ENDPOINT, DEFAULT_CURRENCY, COLOR_BLUE
短横线命名法
（Kebab Case）
所有字母都小写，单词之
间用短横线 - 分隔 CSS 类名、HTML 属性名 user-avatar, main-content, header-logo, btn-success
匈牙利命名法
在变量名前面加上一个或
多个字母，表示变量的类
型或用途
在老旧的 Win32 API 编程
中使用，现代编程中已不
太常用
strFirstName, iAge, bIsActive,
pEmployee, fpSalary

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/01 第一章、多模态大模型算法介绍.pdf`（sha `3c55875975a2`）· 第19页

自动驾驶之心
 多模态模型的训练范式：
➢ 预训练阶段(Pre-training)
➢ 指令微调(Instruction-tuning/SFT)
➢ 对齐微调(Alignment tuning)
• 目的：对齐人类偏好/个性化、减少幻觉
• 主流技术： Reinforcement Learning with Human Feedback(RLHF)、DPO等等
• 公开数据集：
多模态大模型的训练范式

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/39 4.5_DPO代码实战.pdf`（sha `ea9747f419b4`）· 第7页

 DPO的创新点：
 RLHF的目标函数：
➢ 公式：
➢ 奖励函数：
• x-prompt | y-response
• 训练模型获得尽可能多的奖励
➢ KL散度：
• 保持训练模型与reference model的分布一致
DPO的算法pipline梳理
自动驾驶之心

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20241209-多模态大模型与自动驾驶实战课程（视频+答疑）-OK/多模态大模型与自动驾驶实战课程/39 4.5_DPO代码实战.pdf`（sha `ea9747f419b4`）· 第8页

 KL散度(KL Divergence)回顾：
➢ 含义：KL散度通常用于比较一个概率分布与另一个参考概率分布的接近程度
➢ 假设我们有两个概率分布 P 和 Q，其中 P 是真实分布，而 Q 是模型或估计分布。KL散度定义为(x 表示随机
变量的所有可能取值) ：
➢ 性质：
• 非负性：KL散度总是非负的，即 DKL(P∣∣Q)≥0；
• 零值条件：只有当 P 和 Q完全相同时，KL散度才等于零，即 DKL(P∣∣Q)=0，当且仅当 P=Q；
• 不对称性：KL散度不是距离度量，因为它不满足对称性和三角不等式。
➢ 举个栗子：
• 假设有两个离散的概率分布 P 和 Q，它们分别定义为P={0.1,0.2,0.7}，Q={0.3,0.4,0.3}；
• 可以将这些概率分布看作是三个可能事件的发生概率，
• 代入具体的数值：
• 那么分布 P 和 Q 之间的差异程度为0.3431
DPO的算法pipline梳理
自动驾驶之心

