+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "域随机化"
skill_id = "domain-rand"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "视觉/物理参数扰动、泛化训练"
math = false
source = "sources/content/skills/domain-rand.md"
+++

# 域随机化

> **等级**：进阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`domain-rand`

## 技能概述

视觉/物理参数扰动、泛化训练

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| AI Basics/动手学计算机视觉 | 6-corner-notebook.ipynb | IPYNB |
| AI Basics/动手学计算机视觉 | 8-stitch-notebook.ipynb | IPYNB |
| AI Basics/Deep-Learning-Interview-Book | 计算机视觉.md | MD |
| AI Basics/动手学深度学习 | Ch8 计算机视觉.ipynb | IPYNB |
| AutoDrive/08-3D场景重建 | 第一章课件.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 多传感器融合：毫米波雷达和视觉融合感知全栈教程（深度学习+传统方式）.pdf | PDF |
| AutoDrive/02-传感器标定与融合 | 021.毫米波雷达视觉融合的2D检测任务PPT.pdf | PDF |
| AutoDrive/01-感知与融合 | 国内首个基于Transformer的分割检测+视觉大模型课程.pdf | PDF |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第5章 强化学习与运动控制（下）/29-1第5章 强化学习与运动控制-课件.pdf`（sha `9fbc1048263b`）· 第2页

本讲路线
1 第 4 讲策略的局限 固定 ˆϕ ・固定平地
2 域随机化 (DR) 单点 → 期望优化
3 辨识值 → DR 中心 有辨识 vs 无辨识对照实验
4 课程学习 阶段渐进与自适应推进
5 地形生成 四种基础地形
6 教师-学生 privileged → proprioception 蒸馏
本讲核心任务
将第 4 讲中 XG 的运动策略从” 固定地形 + 固定 ˆϕ” 扩展到” 任意地形 + 物理参数扰动” 下的鲁棒控制。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第5章 强化学习与运动控制（下）/29-2第5章 强化学习与运动控制-电子书.pdf`（sha `9d25dcb62c50`）· 第9页

Chapter 5
强化学习与运动控制（下）：鲁棒性扩展
A policy that walks on flat ground but falls on a 5 mm bump is not a policy.
It is a curiosity.
本章目标
把 第四章 训出的策略从” 固定地形 + 固定 ˆϕ” 扩展
到任意地形 + 物理参数扰动下的鲁棒控制。引入域
随机化、课程学习、地形生成、教师-学生四种工程
手段；定量比较有辨识与无辨识时的 sim-to-real 性能
差异。
学完你应当能
• 设计 DR 参数范围矩阵
• 解释为何辨识让 DR 收紧
• 配置渐进 curriculum 调度器
• 生成四种基础地形的高度场
• 推导 teacher-student 的蒸馏损失
• 完成 Project 4（多地形多扰动训练）
本章结构
§5.1 引言：第四章 策略的局限 三种鲁棒性工程手段
§5.2 域随机化 (DR) 单点优化到期望优化
§5.3 辨识值 → DR 中心 有辨识 vs 无辨识对照实验
§5.4 课程学习 阶段渐进与自适应推进
§5.5 地形生成 四种基础地形与 randomization 原则
§5.6 教师-学生方法（半节） privileged → proprioception 蒸馏
§5.7 完整 pipeline + Project 4 预告 多地形多扰动训练
67

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第1章 导论：四足控制的演进/1.第1章 导论：四足控制的演进-课件.pdf`（sha `c1eac0854a69`）· 第14页

RL 的局限：对环境保真度的极端依赖
核心挑战：黑盒采样下的“Sim-to-Real”域偏移
以机器人主流算法 PPO 为例：该类范式在训练中缺乏对物理规律的解析利用，其策略演化完全驱动于仿真环境下的海
量随机采样。这意味着：仿真模型精度直接影响 RL 算法的性能上界。
传统对策：域随机化 (DR)
原理：通过大规模覆盖物理参数空间来寻求鲁棒性。
· 收敛极慢：随机化导致环境分布变宽，模型搜索压力
倍增。
· 性能保守：为兼容极端参数，往往牺牲了最优性能。
进阶路径：辨识 (SysID)
原理：利用可微物理引擎，在训练前或在线精准锁定真机参数。
· 训练提速：确定的分布使策略能迅速收敛于物理最优解。
· 高保真对齐：消除由于“猜参数”导致的搜索方向错误。
结论：SysID 闭合参数环路，是提升 RL 训练效率与实机表现的必经之路
→ 从“暴力覆盖参数空间 (DR)”转向“解析定位物理真实 (SysID)”，核心在于可微物理仿真器。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/28-1Project3：XG 四足机器人 Trot 步态训练.pdf`（sha `240135ac0138`）· 第3页

cd project_3_trot_training/code
注意：后续每次打开终端进⾏训练或推理前，都需要先执⾏condaactivateMJX激活环境。
3.3验证安装
代码块
python -c "import jax; print(f'JAX {jax.__version__}, devices:
{jax.devices()}')"
python -c "import mujoco; import mujoco.mjx; print('MJX OK')"
如果输出中包含 CudaDevice 设备，说明GPU加速可⽤。
4项⽬⽂件结构
代码块
project_3_trot_training/code/
├── README.md                          ← 本⽂档
├── requirements.txt                   ← Python 依赖
├── scripts/
│   ├── train.sh                       ← 训练启动脚本
│   └── play.sh                        ← 推理/可视化启动脚本
├── assets/
│   ├── bot_model/xg/
│   │   ├── xg.xml                     ← XG 机器⼈ MJCF 模型
│   │   └── meshes/                    ← 17 个 STL ⽹格⽂件
│   └── nn_model/mlp/
│       ├── iteration_1800.pkl         ← 预训练模型（1800 轮）
│       └── iteration_3000_PITA.pkl    ← 预训练模型（3000 轮，推荐）
└── src/
    ├── train.py                       ← 训练⼊⼝
    ├── play.py                        ← 推理/可视化⼊⼝
    ├── cfg/
    │   ├── xg_config.py               ← 【核⼼】环境 + PPO 超参数
    │   └── experiments/               ← 实验注册表
    ├── components/
    │   ├── base.py                    ← BaseComponent 抽象基类
    │   ├── mechanical_base.py         ← 机械层默认实现
    │   ├── subcomponents/
    │   │   ├── control.py             ← PD ⼒矩控制
    │   │   ├── domain_randomization.py← 域随机化（基础）
1
2
1
2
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
13
14
15
16
17
18
19
20
21
22
23
24
25

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第5章 强化学习与运动控制（下）/29-1第5章 强化学习与运动控制-课件.pdf`（sha `9fbc1048263b`）· 第4页

回顾：第 4 讲策略的局限
第 4 讲优化的目标
J(θ) = Eπθ


T∑
t=0
γt r(st, at)


期望仅对策略的随机性求平均
物理参数 ϕ 与地形 η 在训练时是固定常数
将会导致：
■ 地面摩擦轻微变化 → 打滑摔倒
■ 地表有 5 mm 凸起 → 脚被绊住
■ 负载质量变化 → 重心偏移失稳
本讲的解决方案
Jrob(θ) = E(ϕ,η)∼P(ϕ,η) Eπθ


T∑
t=0
γt rϕ,η (st, at)


把环境参数也拉进期望
P(ϕ, η) 称为域分布，其设计是本章核心
四种工程手段
1 域随机化 2 辨识引导 DR
3 课程学习 4 教师-学生蒸馏

