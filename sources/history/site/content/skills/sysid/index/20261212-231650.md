+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "系统辨识"
skill_id = "sysid"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "参数估计、灰箱建模、Real2Sim"
math = false
source = "sources/content/skills/sysid.md"
+++

# 系统辨识

> **等级**：进阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`sysid`

## 技能概述

参数估计、灰箱建模、Real2Sim

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| PhyAI-shenlan/39-四足机器人从动力学建模到强化学习 | 13-2第3章 模型精度与系统辨识-电子书.pdf | PDF |
| PhyAI-shenlan/39-四足机器人从动力学建模到强化学习 | 20-1Project 2：XG 四足机器人摩擦参数辨识.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/36-2第6章 Sim-to-Real 迁移-电子书.pdf`（sha `ed6b0359fb15`）· 第10页

动手学四足机器人 第 6 章 Sim-to-Real 迁移
§6.1 引言
第五章 的 Project 4 训出了在仿真中跨四种地形 + 物理参数扰动下都能 trot 的策略。这一策
略在仿真测试集上的表现已接近最优。但部署到实机的第一步——把 cwd 从仿真器切到实机 SDK
接口——通常以策略瞬间崩溃告终。
这一现象的根源不在 RL 算法，也不在策略训练，而在仿真器与实机之间的物理与信息差距，
统称 sim-to-real gap。
本章命题. sim-to-real gap 不是单一现象，而是多个独立来源的叠加：物理参数误差、未
建模动态、观测噪声、执行器延迟。每一类来源对应不同的工程化对策，且每一类对策都
在前几章已建立的框架（辨识、DR、PPO 训练）下有自然位置。本章把这些工具组装成
完整的部署流水线。
本章在主定理框架下的位置.
定理 1.1 给出三种用法：(i) 系统辨识，(ii) 可微 MPC，(iii) RL 策略训练。前面几章已分别落
地：
• 第三章：(i) 辨识——得到 ˆϕ。
• 第四章：(iii) PPO 训练——得到 πθ。
• 第五章：(iii) + (i) 协同——DR 范围由 ˆϕ 缩紧，鲁棒训练得到 πrob θ 。
本章引入 sim-to-real 的工程层，并在 第 6.5 节 完成主定理三种用法的最终协同——把” 离线
辨识 + 离线训练” 扩展为” 在线辨识 + 在线策略适应”。
MATRiX 平台. 本课的实机部署基于 MATRiX——智身科技开发的四足机器人平台，提供统
一的开发界面：仿真模式（基于 MJX 后端）与实机模式共享同一套 SDK 接口。这意味着同一份
控制代码可以无修改地在两种模式下运行。本章正文以 MATRiX SDK 为部署接口示范，但所讨
论的 sim-to-real 工程概念与具体平台无关。
记号约定. 沿用前章。本章额外约定：上标 (·)real 与 (·)sim 区分实机量与仿真量。ˆϕ 为 第三章
离线辨识得到的参数估计； ˆϕt 为本章 第 6.5 节 引入的在线辨识时变估计。
§6.2 sim-to-real gap 的系统性分解
6.2.1 数学化分解
考虑同一控制指令 τt 在仿真与实机上的状态演化。设两者的初始状态完全一致，则下一时
刻的状态差异可分解为：
84

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/36-2第6章 Sim-to-Real 迁移-电子书.pdf`（sha `ed6b0359fb15`）· 第19页

动手学四足机器人 第 6 章 Sim-to-Real 迁移
20
21 # 部 署 时 的 在 线 循 环
22 identifiers = [OnlineIdentifier(init_phi=hat_phi[i]) for i in range(12)]
23
24 while robot.is_running():
25 obs = robot.get_observation()
26 action = policy_apply(policy_params, obs)
27
28 # 标 准 摩 擦 前 馈 （ 用 当 前 的 在 线 估 计 ）
29 dq = robot.get_joint_velocities()
30 hat_b_t = np.array([ id.phi[0] for id in identifiers])
31 hat_fc_t = np.array([ id.phi[1] for id in identifiers])
32 tau_ff = hat_b_t * dq + hat_fc_t * np.tanh(100 * dq)
33
34 tau_pd = K_p * (theta_nom + action - obs.theta) - K_d * dq
35 tau_cmd = tau_pd + tau_ff
36 robot.send_torques(safe_clip(tau_cmd))
37
38 # 在 线 辨 识 ： 用 RNEA 算 非 摩 擦 项 ， 得 到 摩 擦 残 差
39 ddv_estimated = compute_ddv_from_imu_and_diff(obs)
40 tau_non_friction = mjx.rne(model, obs.q, obs.dq, ddv_estimated)
41 tau_residual = robot.get_torques() - tau_non_friction[-12:]
42 for i in range(12):
43 identifiers[i].update(dq[i], tau_residual[i])
44
45 robot.wait_next_step()
6.5.4 兑现主定理三种用法的协同
定理 1.1 给出三种用法（系统辨识、轨迹优化、策略训练），本章前三节已分别 deploy 了 (i)
与 (iii)：
• 第 6.3 节 摩擦前馈：(i) 离线辨识结果作为前馈基线。
• 第 6.4 节 教师-学生：(iii) 策略以仿真训练为基础。
本节的在线辨识 + 策略适应是两者实时协同：
• 式 (6.3) 在线执行 (i)——参数估计 ˆϕt 持续更新。
• 式 (6.5) 让 (iii) 的策略输出基于最新的 (i) 估计。
完整闭环. 在线辨识与策略适应让 定理 1.1 的三种用法形成完整闭环：仿真器参数被实
时修正（i），策略在仿真器上训练（iii），策略在实机部署时使用最新的仿真器参数估计。
这一闭环是 sim-to-real 的最高级形式，也是本课程主定理的最终落脚点。
93

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/44-1Project5：策略部署与摩擦补偿.pdf`（sha `b7b8fe4a6bb3`）· 第4页

├── mujoco_env.py                  ← MuJoCo 部署环境封装（可调
frictionloss）
        ├── trot_gait.py                   ← CPG 开环 trot 步态⽣成器
        ├── run_sysid.py                   ← 摩擦参数系统辨识脚本
        └── plot_results.py                ← 可视化（⽣成 4 张图）
你需要重点关注的⽂件：
1. src/deploy.py ―实验参数（PD增益、摩擦倍率、推⼒强度）和主循环
2. src/friction_model.py ―摩擦补偿的核⼼算法
3. src/mujoco_env.py ―如何通过修改 frictionloss 创造sim-to-realgap
5背景知识
5.1实验原理：Sim-to-SimTransfer
代码块
┌─────────────────────────┐            ┌─────────────────────────┐
│  "名义模型"（低摩擦）     │    GAP     │  "部署环境"（⾼摩擦）     │
│                         │  ════════  │                         │
│  frictionloss = 0.2 Nm  │            │  frictionloss = 1.6 Nm  │
│  (控制器设计假设)         │           │  (模拟真实电机摩擦)        │
│                         │            │  + 周期性外⼒扰动         │
└─────────────────────────┘            └─────────────────────────┘
本项⽬使⽤同⼀MuJoCo模型但修改关节 frictionloss 参数（放⼤8倍），等效模拟从理想模
型到真实硬件的部署场景。这与在MATRiX平台上部署的概念完全⼀致——MATRiX的MuJoCo后端同
样存在更⾼的关节摩擦来模拟真实物理。
5.2关节摩擦模型
MuJoCo的 frictionloss 实现的是Coulomb⼲摩擦：
τ

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第6章 Sim-to-Real 迁移/44-1Project5：策略部署与摩擦补偿.pdf`（sha `b7b8fe4a6bb3`）· 第6页

观察输出的对⽐表，确认A>B>C的跟踪误差递减趋势。
6.2Step2：系统辨识
代码块
python src/run_sysid.py --duration 10.0 --output results/sysid_params.json
观察各关节的辨识结果（Coulomb系数），理解辨识精度与激励时⻓的关系。
思考：
•
哪些关节的辨识 较⾼？为什么？R2
•
增加激励时⻓（如20s）后精度是否提⾼？
•
辨识结果与真实frictionloss差多少？
6.3Step3：调节摩擦倍率
代码块
# 较⼩ gap（4x）— 三组差异应更⼩
python src/deploy.py --config all --num_trials 10 --friction_mult 4.0

### 来源：`PhyAI-shenlan/34-深蓝-机器人抓取与操作/ppt汇总/L2-2 控制算法介绍.pdf`（sha `18b858e4f673`）· 第13页

 流程
• Receding horizon
• 预测多步；控制器一步
• 系统辨识要求一定精度
 实现方法
• 构建系统和状态空间
• 构建优化目标和约束
• 优化求解器求解控制量
 应用
• 控制器
• 轨迹优化
• 轨迹追踪
MPC Controller

