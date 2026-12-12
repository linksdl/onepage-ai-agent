+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练稳定性"
skill_id = "train-stability"
level = "高阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "loss spike 处理、梯度裁剪、QK-Norm/QK-Clip、Adam β2=0.95、自动回滚"
math = false
source = "sources/content/skills/train-stability.md"
+++

# 训练稳定性

> **等级**：高阶 ｜ **子领域**：预训练 ｜ **技能 ID**：`train-stability`

## 技能概述

loss spike 处理、梯度裁剪、QK-Norm/QK-Clip、Adam β2=0.95、自动回滚

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 5. 处理输入-思维链推理 Chain of Thought Reasoning.md | MD |
| LLMs/llm-cookbook | 6. 处理输入-链式 Prompt Chaining Prompts.md | MD |
| LLMs/LLMs | 自然语言处理白皮书&发展现状.pdf | PDF |
| LLMs/LLMs | ChatGPT 调研报告 (哈尔滨工业大学自然语言处理研究所) (Z-Library).pdf | PDF |
| AI Basics/Interview-for-Algorithm-Engineer | 数据处理知识点.md | MD |
| AI Basics/Interview-for-Algorithm-Engineer | 图像处理基础.md | MD |
| AI Basics/Deep-Learning-Interview-Book | 自然语言处理.md | MD |
| AI Basics/Deep-Learning-Interview-Book | 传统图像处理.md | MD |

## 学习路径

结合上表本地课程与论文实战，按「高阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251130-面向量产的端到端实战小班课（视频+答疑）-OK/自动驾驶之心面向量产的端到端实战小班课/三、一段式端到端算法介绍.pdf`（sha `c5fc572d1b7d`）· 第11页

一段式端到端优缺点介绍
自动驾驶之心
www.zdjszx.com
 一段式端到端缺点是什么？
完全不可解释性
• 特征是 fused latent，没有
中间检测/语义 map：
 无法定位错在检测/预测/规控 哪
一层
 debug 复杂度极高
• 训练稳定性差：
 感知任务、nn planner等子任务
相互作用会影响端到端联训性能
路口交互

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251130-面向量产的端到端实战小班课（视频+答疑）-OK/自动驾驶之心面向量产的端到端实战小班课/五、强化学习算法介绍.pdf`（sha `0abae50ada71`）· 第14页

自动驾驶之心
www.zdjszx.com
 当前训练框架问题
RL算法框架详解
目前训练RL存在的主要问题是训练稳定性差、训练样本效率不够高、存在计算资源浪费、对于超参数敏感等
 训练稳定性差：
• 现象描述：训练过程中奖励值剧烈波动，无法收敛或者网络学习较差的现象
• 问题原因：模型优化目标是提升整个序列的期望奖励（如正确回答问题），但实际训
练中需将奖励分配到每个Token（如每个字的损失），容易导致梯度方向混乱。
• 解决方案：
动态梯度校正：在训练过程中，根据“当前学习是否不稳定”，动态调整梯度的方向或幅度，用来抑
制发散、减小偏置、提高稳定性。
组策略梯度优化：不是用“单一策略产生的数据 + 单一梯度”来更新，而是用“一组策略 / 一组轨迹 /
一组分布统计”来共同决定一次策略更新。
HybridFlow训练框架：通过将探索、自举和策略更新解耦为多条异质训练流，并采用软融合与动
态权重机制，有效抑制了非静态分布与自举误差耦合导致的强化学习训练不稳定性

### 来源：`AutoDrive-VLA/04-端到端与VLA（端到端-多模态-大模型-VLA）/20251130-面向量产的端到端实战小班课（视频+答疑）-OK/自动驾驶之心面向量产的端到端实战小班课/五、强化学习算法介绍.pdf`（sha `0abae50ada71`）· 第19页

RL算法框架详解
自动驾驶之心
www.zdjszx.com
 训练框架总结
• OpenRLHF：高性能、可扩展、工程级的 RLHF 训练框架，支持大规模语言模型（如 70B+ 参数）在分布式集群上进行 RLHF 训练
 训推分离，分布式可扩展：将 RLHF 中的训练计算与推理/rollout采样彻底解耦，用不同的 GPU/分片策略异步执行，
从而提高 GPU 利用率、降低显存占用并支持大模型训练
 高性能：得益于“分布式异步架构 + 高效 Rollout / 推理优化 + 大模型显存优化 + 多流梯度融合”，使得大模型 RLHF
训练在吞吐量、显存利用率和训练稳定性上都达到工业级水平
• 推理加速方法：vLLM 加速，支持 batch 生成、prefix caching、streaming，生成吞吐量提升 2–5 倍，显存消耗降低
• 显存消耗降低：
• DeepSpeed ZeRO系列：Optimizer state、梯度、参数分片
• FlashAttention：高效的注意力计算实现
• gradient checkpointing：不存储所有层的前向激活值，而是在反向传播时重新计算部分前向结果以节省显存
• offload：将部分数据（如参数、梯度、优化器状态）从 GPU 内存“卸载”到 CPU 内存或 NVMe 存储，只在需要
时加载到 GPU 进行计算

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-2第4章 强化学习与运动控制-电子书.pdf`（sha `a1d2fcf7f377`）· 第14页

动手学四足机器人 第 4 章 强化学习与运动控制
• 动作平滑: 相邻动作差的 L2 范数。直接抑制高频抖动，对 sim-to-real 至关重要——实机的 PD
控制器对高频动作响应不良。
4.4.2 Trot 步态约束
xg 自由训练（仅以 表 4.1 训练）多数情况下会自主收敛到 trot 步态。但有概率收敛到 bounding
或左右摇摆等低效模式。引入显式 trot 约束让训练更可控：
定义 4.2: Trot 步态约束
Trot 步态的特征是对角足同相（FL+RR 同时摆动 / 着地，FR+RL 同步）。设理想接触相位
为周期函数
ctrot i (t) =



1 t mod Tg < Tg/2 (i ∈ {FL, RR})
0 otherwise
(4.6)
Tg ≈ 0.4 s 为步态周期。Trot 约束奖励项为
rtrot(t) = −
4∑
i=1
(
ci(t) − ctrot i (t) )2. (4.7)
权重取 −1.0。
式 (4.7) 直接把” 想要的接触模式” 塞入奖励——既不是软指导（权重过小则失效），也不是
硬约束（过大则训练不收敛）。Tg 也可以作为指令的一部分，让策略学多种步态周期。
4.4.3 奖励权重的工程量级
表 4.1 的权重数量级有规律：
• 主任务（速度跟踪）权重 ∼ O(1)
• 形状项（姿态、平滑）权重 ∼ O(0.01) 至 O(1)
• 物理罚项（能耗、关节限位）权重需要根据物理量级反推，使其总贡献为 O(0.01) 至 O(0.1)
注记 4.4: 奖励调参的主要原则
不要逐个调整权重的数值。先按 表 4.1 的量级取值跑一次训练，观察哪些奖励项的贡献占
据主导（用 wandb 等工具记录每项的均值）。如果某项占据 90% 的奖励，说明它要么权重
过大，要么策略已陷入 reward hacking。逐项归一化到 O(0.1) 至 O(1) 量级。这一原则比”
调成功一组参数后照搬” 更可靠。
§4.5 PPO 算法
PPO 是 式 (4.2) 中策略梯度方法的工程化版本。其核心改进是策略更新的截断机制——在重
要性采样的基础上限制单步更新幅度，提升训练稳定性。
56

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/28-1Project3：XG 四足机器人 Trot 步态训练.pdf`（sha `240135ac0138`）· 第7页

# 或使⽤训练脚本
bash scripts/train.sh
训练参数说明：
参数 默认值 说明
--max_iteration  3000 训练总迭代数
--num_envs  4096 并⾏环境数（显存不⾜时减⼩）
--seed  42 随机种⼦（换种⼦看训练稳定性）
--resume  - 从checkpoint恢复训练
⽤TensorBoard监控训练：
1
2
3
4
5
6
7
8
9
10
11
12
1
2
3
4
5

