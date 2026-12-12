+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "训练调参与诊断"
skill_id = "tuning"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "loss 看诊：过拟合、梯度爆炸、学习率策略"
math = false
source = "sources/content/skills/tuning.md"
+++

# 训练调参与诊断

> **等级**：进阶 ｜ **子领域**：工程优化 ｜ **技能 ID**：`tuning`

## 技能概述

loss 看诊：过拟合、梯度爆炸、学习率策略

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 8. 入门注意事项 Consideration on getting started now.md | MD |
| LLMs/llm-cookbook | requirements.txt | TXT |
| LLMs/LLMs | 06-Universal Language Model Fine-tuning for Text Classification.pdf | PDF |
| LLMs/LLMs | 22-Fine-Tuning Language Models from Human Preferences.pdf | PDF |
| AI Basics/动手学深度学习 | fine-tuning_origin.md | MD |
| AI Basics/动手学深度学习 | fine-tuning.md | MD |
| Learning/LLMs | 8. 入门注意事项 Consideration on getting started now.md | MD |
| Learning/LLMs | requirements.txt | TXT |

## 核心知识点（本地资料摘录）

> 由关联课程讲义/PDF 自动摘录整合，供复习参考；完整内容以原文档为准。

- 好的，你已经上了最后一课，下面将为你介绍一些入门的注意事项、一些实用技巧，以及一些更高级的训练方法。
- 概括地说，首先，你要弄清自己的任务，收集与任务输入和输出相关的数据，并将其结构化。
- 如果你没有足够的数据，也没有问题，只需生成一些数据或使用提示模板来创建更多数据。
- 我建议使用一个 4 亿到 10 亿参数的模型，以了解该模型的性能如何。
- 你应该改变模型的实际数据量，以了解有多少数据会影响模型的走向。
- 然后，你就可以对模型进行评估，看看哪些地方做得好，哪些地方做得不好。
- 最后，你要收集更多的数据，通过评估来改进模型。
- 在此基础上，你现在可以增加任务的复杂度，这样就可以让任务变得更难。
- 然后，你还可以增加模型的大小，以提高在更复杂任务上的性能。
- 在任务微调方面，你已经了解了阅读任务和写作任务。
- 写作任务要难得多，这些任务的范围更广，比如聊天、写邮件、写代码，这是因为模型会产生更多的token。
- 因此，对模型来说，这是一项更难的任务。
- 更难的任务往往需要更大的模型来处理。
- 另一种更难的任务是任务组合，要求模型做一系列事情，而不是只做一项任务。
- 这可能意味着让一个agent灵活地同时做几件事，或者只做一步而不是多步。
- 现在，你对任务复杂度所需的模型大小已经有了一定的了解，基本上也有了运行模型所需的硬件方面的计算要求。

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-2第4章 强化学习与运动控制-电子书.pdf`（sha `a1d2fcf7f377`）· 第21页

动手学四足机器人 第 4 章 强化学习与运动控制
4.8.2 APG vs PPO 的工程对比
维度 PPO (采样) APG (解析)
梯度方差 高（采样估计） 低（精确反传）
单步训练成本 1× 仿真 + 网络 forward 1× 仿真 forward + backward
收敛所需仿真步数 ∼ 107–108 ∼ 105–106
对仿真器要求 不可微也行
必须可微
长时域稳定性 稳定
梯度爆炸/消失（T > 100 步）
对接触不连续的处理 不影响 需要软接触平滑梯度
当前工业采用 99% locomotion 项目 学术研究为主，少数工业试点
表 4.4: PPO 与 APG 的工程对比
表 4.4 的关键观察：APG 的吞吐效率优势（收敛步数少 1–2 个数量级）在长时域 episode 上
被梯度爆炸/消失抵消。代表性研究：SHAC [16] 通过截断 BPTT（每 32 步重置梯度链）规避此
问题；PODS [17] 在策略与轨迹优化之间交替。这些方法在简单地形（平地、阶梯）上的训练时
间已比 PPO 短一个数量级，但在复杂接触场景（碎石、跳跃）下的鲁棒性仍在演进。
4.8.3 APG 在 MJX 中的最小实现
完整的 APG 训练循环远比 PPO 简单——核心是把” 采集轨迹 + 估计优势 + 截断更新” 换
成”rollout + 反传”：
1 def apg_loss(policy_params, model, init_state, n_steps=32):
2 """APG 损 失 ： 把 整 个 rollout 视 为 可 微 计 算 图 。 """
3 state = init_state
4 total_return = 0.0
5 for t in range(n_steps):
6 obs = compute_observation(state)
7 action = policy_apply(policy_params, obs)
8 torques = K_p * (theta_nom + action - state.qpos[-12:]) - K_d * state.
qvel[-12:]
9 state = mjx.step(model, state.replace(ctrl=torques))
10 reward = compute_reward(state, action)
11 total_return += (gamma ** t) * reward
12 return -total_return # 最 小 化 -J
13
14 # jax.grad 自 动 通 过 整 个 rollout 反 传
15 grad_fn = jax.grad(apg_loss)
16
17 for iteration in range(5000):
63

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-2第4章 强化学习与运动控制-电子书.pdf`（sha `a1d2fcf7f377`）· 第22页

动手学四足机器人 第 4 章 强化学习与运动控制
18 grads = grad_fn(policy_params, model, init_state)
19 updates, opt_state = optimizer.update(grads, opt_state)
20 policy_params = optax.apply_updates(policy_params, updates)
21 init_state = reset_random_init_state() # 每 次 随 机 重 置 初 始 条 件
表 4.4 中”T > 100 步梯度爆炸” 的工程对策即上面代码的 n_steps=32 ——把长时域 episode
切成短窗口，每个窗口内做 BPTT，窗口间断开梯度。这就是 SHAC 方法的核心。
注记 4.6: APG 在本课的位置
本课主线为 PPO，因为 PPO 是工业标准、学生学完直接进入主流工作流。APG 在本节作为
简介，原因有二：(1) 兑现 定理 1.1 (iii) 的解析梯度版本——若不讲 APG，主定理 (iii) 没有
真正落地；(2) 让学生知道学术前沿走向。具体的 APG 工程实践不在本课考核范围内；有
研究兴趣的学生可读 [16, 17] 与 Brax APG 教程。
§4.9 完整 pipeline 与 Project 3 预告
4.9.1 xg locomotion 训练完整 pipeline
把本章所有要素串成一条工程链路：
1. 加载辨识结果. 从 第三章 Project 2 中得到的 ˆϕ = (ˆb, ˆfc)，注入 MJCF 模型的 dof_damping
与 dof_frictionloss。
2. 配置仿真. 仿真步长 0.005 s，控制频率 200 Hz（即每 5 步仿真给 1 次新动作）；4096 个并行
环境。
3. 初始化. 策略 / 价值网络（MLP 2 × 256）；动作 log-std 初始化为 −0.5（对应 σ ≈ 0.6 rad）。
4. 训练循环. 每次外循环采集 4096 × 24 ≈ 98K transition；用 GAE 估计 At；5 个 epoch、12 个
minibatch 优化 PPO 损失（式 (4.11)）；总 2000 次外循环（约 5000 万 transition）。
5. 监控. episode reward, episode length, value loss, policy entropy, 6 项 reward 各自占比。
6. 收敛验证. 在固定指令 vcmd B = (1.0, 0.0) m/s 下评估：episode reward 平均、足端 trot 周期、能
耗均值。
预期总训练时间：4096 envs / RTX 4090 / MJX 后端，约 1 小时；Isaac Gym 在同一硬件下约
30 分钟。
4.9.2 Project 3：xg trot 训练
任务. 在 第三章 Project 2 辨识得到的仿真器上，训练 PPO 策略，使 xg 在固定地形（平地）
实现以下行为：
• 给定指令 vcmd B = (1.0, 0.0) m/s 时，xg 以 trot 步态前进。
64

