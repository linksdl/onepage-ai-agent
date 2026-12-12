+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "JAX"
skill_id = "jax"
level = "进阶"
status = "planned"
date = "2026-12-12"
updated = "2026-12-12"
version = 1
description = "jit/vmap/grad 变换、XLA 编译、Flax/Equinox"
math = false
source = "sources/content/skills/jax.md"
+++

# JAX

> **等级**：进阶 ｜ **子领域**：工具使用 ｜ **技能 ID**：`jax`

## 技能概述

jit/vmap/grad 变换、XLA 编译、Flax/Equinox

## 本地知识库资料

> 以下资料来自本地知识库 `/Users/shengdaolin/Techs/`（按语义关联，视频不计入）；文档为课程讲义/论文原文。

| 来源课程/书籍/题库 | 关联文档 | 格式 |
| --- | --- | --- |
| LLMs/llm-cookbook | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |
| LLMs/llm-cookbook | 2. 图片总结应用 Image captioning app.ipynb | IPYNB |
| AI Basics/动手学深度学习 | autograd.md | MD |
| AI Basics/动手学深度学习 | autograd_origin.md | MD |
| PhyAIs/20241101-具身智能算法与实战课程-ok | 机器人基础——坐标系与位姿变换.pdf | PDF |
| Learning/LLMs | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |
| Learning/LLMs | 2. 图片总结应用 Image captioning app.ipynb | IPYNB |
| Learning/LLMs-Interview | 4. 图像生成应用程序 Image Generation APP.ipynb | IPYNB |

## 学习路径

结合上表本地课程与论文实战，按「进阶」难度循序渐进；相关技能见同子领域其它技能点。

## 来自本地知识库（第一手资料）

> 以下内容按原文摘录自本地知识库 `/Users/shengdaolin/Techs/`，按目录顺序同步并去重；公式、代码与图片引用均保留。

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第3章 模型精度与系统辨识/20-1Project 2：XG 四足机器人摩擦参数辨识.pdf`（sha `8a869e1e357f`）· 第6页

代码块
python friction_identification.py --level standard --skip_ls
Step3：查看结果
运⾏结束后会⽣成：
•
终端输出：每个参数的真值/辨识值/误差对⽐
•
results_{level}.png ：三合⼀图表
◦
(a)损失曲线（应下降2-3个数量级）
◦
(b)梯度范数（应趋近零）
◦
(c)φ/g0vsφ*柱状图对⽐
5. 核⼼代码解读
5.1 可微摩擦模型 friction_model
可微辨识的核⼼——⽤JAX定义摩擦函数， jax.grad ⾃动求梯度：
代码块
def friction_model(phi, dq, ddv):
    """换模型时只改这个函数，梯度由 jax.grad ⾃动计算。"""
    b, fc = phi[:12], phi[12:24]
    return b * dq + fc * jnp.tanh(100.0 * dq)
⼯程要点：
•
经典⽅法换模型（如LuGre/Stribeck）须重推整个W矩阵
•
可微⽅法换模型只改这⼀处函数体， jax.grad ⾃动适配
•
扩展到完整仿真器时，可替换为 mjx.step() （整个物理引擎作为可微函数）
5.2 损失函数 loss_fn
代码块
def loss_fn(phi):
    pred = jax.vmap(lambda dq, ddv: friction_model(phi, dq, ddv))(dq_jax,
ddv_jax)
1
1
2
3
4
1
2

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第3章 模型精度与系统辨识/20-1Project 2：XG 四足机器人摩擦参数辨识.pdf`（sha `8a869e1e357f`）· 第2页

标准  (b, f  )c 24维 相对误差 < 5%
进阶 全部 φ 36维 相对误差 < 10%
1.4 交付物
1. Python脚本：数据加载+模型注⼊+loss+Adam
2. 三张图：损失曲线/梯度范数/ vs
 φ^ φ∗
3. ≤4⻚报告
1.5 评分重点
不是"达到最低误差阈值"
⽽是：
①解释每⼀步的⼯程权衡
②诊断收敛失败的原因
③经典baseline对⽐是否合理
2. 环境准备
2.1 复⽤Project1环境
代码块
conda activate freefall
2.2 安装额外依赖（可微辨识需要）
代码块
pip install jax jaxlib mujoco-mjx optax
注意：如果有GPU，建议安装JAX的CUDA版本以加速vmap：
代码块
pip install jax[cuda12]
纯CPU也可以运⾏，只是慢⼀些（标准档约5-10分钟）。
1
1
1

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-2第4章 强化学习与运动控制-电子书.pdf`（sha `a1d2fcf7f377`）· 第17页

动手学四足机器人 第 4 章 强化学习与运动控制
30 """计 算 PPO 总 损 失 ， 对 (policy_params, value_params) 可 微 。 """
31 obs, actions, advantages, returns, old_log_probs = batch
32 # 重 新 计 算 log pi
33 mu, log_std = policy_apply(policy_params, obs)
34 log_pi = -0.5 * jnp. sum(((actions - mu) / jnp.exp(log_std))**2, axis=-1)
35 # 比 率 与 截 断
36 ratio = jnp.exp(log_pi - old_log_probs)
37 surrogate1 = ratio * advantages
38 surrogate2 = jnp.clip(ratio, 1 - eps, 1 + eps) * advantages
39 L_clip = -jnp.mean(jnp.minimum(surrogate1, surrogate2))
40 # 价 值 损 失
41 values = value_apply(value_params, obs)
42 L_v = jnp.mean((values - returns) ** 2)
43 # 熵 (高 斯 策 略 的 解 析 形 式)
44 H = jnp. sum(log_std + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
45 return L_clip + c_v * L_v - c_e * H
46
47 # 主 训 练 循 环
48 optimizer = optax.adam(3e-4)
49 opt_state = optimizer.init((policy_params, value_params))
50 for iteration in range(2000):
51 rollouts = collect_rollouts(policy_params, model)
52 advantages, returns = compute_gae(rollouts, value_params, gamma=0.99, lam
=0.95)
53 # 多 个 minibatch epoch
54 for epoch in range(5):
55 for batch in iterate_minibatches(rollouts, advantages, returns, mb_size
=8192):
56 grads = jax.grad(ppo_loss, argnums=(0, 1))(policy_params,
value_params, batch)
57 updates, opt_state = optimizer.update(grads, opt_state)
58 policy_params, value_params = optax.apply_updates((policy_params,
value_params), updates)
每次外循环采集 nenvs × nsteps = 4096 × 24 ≈ 98K 个 transition；每批训练 5 个 epoch，每个
epoch 把这些 transition 切成 12 个 minibatch（mb_

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第4章 强化学习与运动控制（上）/21-2第4章 强化学习与运动控制-电子书.pdf`（sha `a1d2fcf7f377`）· 第18页

动手学四足机器人 第 4 章 强化学习与运动控制
4.6.1 两条路线的设计差异
第一章 的 表 1.2 已概括过两者的属性。本节聚焦在大规模并行训练上的差异：
• Isaac Gym: GPU 显存中维护 N 个 env 的状态张量；PhysX 内核在 CUDA 上同时推进 N 个仿
真。优势是接触求解高度优化，劣势是不可微，PPO 之外的算法（特别是 APG）无法实现。
• MJX: 通过 JAX 的 vmap 把 MuJoCo 仿真函数向量化为 batch 版本。底层由 XLA 编译为 GPU
kernel。优势是可微且硬件无关，劣势是接触求解的 GPU 优化不如 PhysX 成熟。
4.6.2 xg 训练的吞吐量对比
表 4.2 给出 xg 训练的典型吞吐量。数字综合了公开论文 [4, 14]、MuJoCo 官方 benchmark 与
本课程组的实测数据；具体数值依硬件版本、CUDA 版本、JAX 版本而定，下表仅作量级参考。
指标 Isaac Gym MJX 说明
单 env 仿真步耗时 ∼ 5 µs ∼ 8 µs 单步 0.005 s 物理时间
4096 envs 并行步耗时 ∼ 1.5 ms ∼ 2.5 ms 受 GPU 内核启动开销
影响
吞吐量 (env-steps/s) ∼ 2.5M ∼ 1.5M RTX 4090 实测量级
训练 5000 万步耗时 ∼ 0.5 小时 ∼ 1 小时 4096 envs 并行
显存占用 (4096 envs) ∼ 8 GB ∼ 6 GB 含模型参数
非性能维度
可微性 否 是 决定能否做 APG
硬件支持 仅 NVIDIA NVIDIA / AMD / TPU MJX 通过 XLA 抽象
接触模型 刚体硬接触 软约束 (MuJoCo) MJX 接触梯度更稳
表 4.2: Isaac Gym 与 MJX 在 xg PPO 训练上的工程对比（数量级参考）
4.6.3 选型建议（对接 第 1.5 节）
表 4.2 末三行是关键决策点：
• 若任务仅做 PPO 等采样式 RL，且团队完全在 NVIDIA 生态，Isaac Gym 仍是吞吐量首选。
• 若需要做系统辨识（第三章）、APG（第 4.8 节）或第 6 章的可微 sim-to-real，必须选可微引
擎，MJX 是当前最成熟的开源选项。
• 若硬件含 AMD GPU 或 TPU，仅 MJX/Brax 可用。
第一章 选 MJX 是为了在同一套代码上演示主定理 定理 1.1 的三种用法。本章 PPO 训练吞
吐量略低于 Isaac Gym 是这一统一性的工程代价。
60

### 来源：`PhyAI-shenlan/39-四足机器人从动力学建模到强化学习/第5章 强化学习与运动控制（下）/35-1Project4：多地形+DR 下的 Trot 步态训练作业说明.pdf`（sha `cbcd06cb6975`）· 第9页

python src/play.py --exp xg_velocity \
    --checkpoint
checkpoints/xg_velocity/checkpoints_<timestamp>/iteration_5000.pkl \
    --cmd_vel_x 1.0 --cmd_vel_y 0.0 \
    --save_video --video_path dr_trot.mp4
⽤TensorBoard监控训练：
代码块
tensorboard --logdir checkpoints/xg_velocity/ --port 6006
关注指标：
•
episode_reward ：总episode奖励（应持续上升后平稳）
•
episode_length ：episode⻓度（应趋近1000=不摔倒跑满20秒）
•
各项 reward/xxx ：判断哪些奖励在主导学习
•
对⽐不同DR配置下的收敛速度与最终性能
7核⼼代码解读
7.1分层组件架构
本项⽬采⽤分层组件化架构，与Project3的单⼀环境类不同：
代码块
BaseComponent (ABC)            — 7 个任务抽象⽅法
  └─ MechanicalBase            — 机械层默认实现（物理、接触、历史、重置）
       └─ VelocityComponent    — 速度跟踪任务具体实现
•
GenericEnv只负责MJX数据⽣命周期和 step() 编排
•
9个⼦组件封装可复⽤的机械逻辑（control,domain_randomization,feet,history,kinematics,
perturbation,physics,reset,topology）
•
EnvInfo（ flax.struct.dataclass ）替代裸dict，保证JAXpytree兼容
7.2DR实现机制
DR在两个层⾯⽣效：
模型参数随机化（ domain_randomization.py ，在 reset() 时采样）：
3
4
5
6
1
1
2
3

