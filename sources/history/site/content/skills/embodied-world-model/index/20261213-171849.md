+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "具身世界模型"
skill_id = "embodied-world-model"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "具身世界模型：潜在动态模型、Dreamer 潜想象、序列决策与观测模型、视频预测规划、世界模型中的 KL 散度与奖励预测，含公式、对比表、代码与面试追问链。"
math = true
+++

# 具身世界模型

> **等级**：进阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`embodied-world-model`

## 技能概述

具身世界模型让智能体在"想象"中学习：不直接靠真实环境试错，而是学一个环境的潜在动态模型，在潜空间里预测"我这样做会发生什么"，再用预测训练策略。Dreamer 系列是这条线的代表——**Dream to Control: Learning Behaviors by Latent Imagination**。核心是序列决策的建模：状态 $s_t$、动作 $a_t$、奖励 $r_t$，动力学 $s_{t+1}\sim p(\cdot|s_t,a_t)$，观测 $x_t\sim h(\cdot|s_t)$。

```mermaid
flowchart TD
    A[真实经验 x_t, a_t, r_t] --> B[编码器: x_t → 潜在状态 z_t]
    B --> C[潜在动态模型<br/>z_{t+1} ~ p(z_{t+1}|z_t,a_t)]
    C --> D[奖励预测器 r̂_t]
    C --> E[观测解码器 x̂_t]
    D & E --> F[潜想象 rollout<br/>在模型里模拟轨迹]
    F --> G[在想象轨迹上训练策略<br/>Actor-Critic]
    G --> H[部署到真实环境]
```

## 序列决策的形式化

- 状态 $s_t\in S$、动作 $a_t\in A$、奖励 $r_t\in R$
- 状态转移：$s_{t+1}\sim p(\cdot\mid s_t,a_t)$（系统动力学）
- 观测模型：$x_t\sim h(\cdot\mid s_t)$（状态到观测）
- 目标：学策略 $\pi(a_t\mid x_{\le t})$ 最大化累计折扣奖励

世界模型的关键是用神经网络近似 $p$ 和 $h$，把高维观测（图像）压到低维潜在状态 $z_t$，在潜空间做规划与想象。

## 潜在动态与训练目标

Dreamer 的世界模型由三部分组成：
1. **表示模型**：$z_t \sim q(z_t\mid x_t, z_{t-1}, a_{t-1})$（编码器/后验）
2. **转移模型**：$\hat z_t \sim p(z_t\mid z_{t-1}, a_{t-1})$（先验）
3. **奖励/解码器**：预测 $\hat r_t$、$\hat x_t$

训练损失把先验拉近后验（KL 散度约束）+ 观测重构 + 奖励预测：
$$
\mathcal{L}=\sum_t\big(\beta\,\mathrm{KL}(q(z_t|\cdot)\,\|\,p(z_t|\cdot)) - \log p(x_t\mid z_t) - \log p(r_t\mid z_t)\big)
$$

**KL 散度**在这里起正则作用：防止后验与先验偏离太大，保证潜动态是一致、可想象的（否则想象轨迹会漂移）。

## 方法对比

| 方法 | 空间 | 规划方式 | 特点 |
|---|---|---|---|
| Dreamer | 潜在空间 | 潜想象 + Actor-Critic | 样本高效、可扩展 |
| PlaNet | 潜在空间 | MPC over latent | 在线规划 |
| 视频预测规划 | 像素/视频 | 生成未来帧选动作 | 直观但计算重 |
| 世界模型自驾/具身 | 潜/视频 | 生成式仿真 + 策略 | 与仿真/数据飞轮结合 |

## 代码：世界模型损失骨架

```python
def world_model_loss(x_seq, a_seq, r_seq, enc, trans, dec, rew, beta=0.5):
    z, kl_sum, rec, rew_loss = None, 0.0, 0.0, 0.0
    for t in range(len(x_seq)):
        # 后验 q 与先验 p
        z_post = enc(x_seq[t], z, a_seq[t-1] if t else None)
        z_prior = trans(z, a_seq[t-1]) if t else z_post
        kl_sum += kl_divergence(z_post, z_prior)
        rec += recon_loss(dec(z_post), x_seq[t])
        rew_loss += mse(rew(z_post), r_seq[t])
        z = z_post
    return rec + rew_loss + beta * kl_sum
```

## 面试追问链

- **Q：世界模型为什么样本高效？** → 它在学到的模型里"想象"大量轨迹训练策略，减少对真实环境交互的依赖。
- **Q：为什么要压缩到潜在空间？** → 高维像素动态难建模、想象代价高；潜空间低维、计算省、结构更抽象。
- **Q：KL 散度在世界模型里做什么？** → 约束后验与先验一致，保证潜动态可作一致的多步想象，防止想象漂移。
- **Q：Dreamer 和 model-free RL 的区别？** → Dreamer 先用经验学模型，再在模型里用 Actor-Critic 学策略；model-free 直接从经验学策略/价值。
- **Q：世界模型的局限？** → 模型误差在长程想象里累积（compounding error）、对分布外场景泛化差，需定期用真实数据校正。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：世界动作模型（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 11「世界动作模型」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`世界动作模型：从 DreamZero 到 Dream-1`、`1. 什么是世界动作模型？`、`1.1 从直接预测动作到利用未来信息`、`1.2 四种常见范式`、`1.3 三个不要混淆的概念`、`2. WAM 如何训练？`、`2.1 数据需要同时回答“看到了什么”和“执行了什么”`、`2.2 从视频先验到机器人动作`、`2.3 三种部署路径`、`3. DreamZero：联合生成与实时闭环`、`3.1 联合架构为什么不同于“先生成视频再运行 IK”？`、`3.2 数据规模、时间尺度与零样本结论`、`3.3 150 ms 与 7 Hz 如何实现？`、`4. Dream-1：零样本跨本体与能力边界`、`4.1 让不同机器人使用同一种动作语言`、`4.2 为什么视觉先验可能有助于跨本体？`、`4.3 Zero-shot 不等于不需要后训练`、`5. 高效 WAM：推理时究竟需要多少未来信息？`、`5.1 Fast-WAM：视频共训练，推理只保留动作`、`5.2 Faster-WAM（Ma 等）：轻量动作头`、`5.3 Faster-WAM（Zhao 等）：稀疏未来条件化`、`6. VLA 与 WAM：如何公平比较与选择？`、`6.1 先比较学习信号，不按名称贴标签`、`6.2 算力与延迟应该怎样核算？`

**讲义核心判断**：
- 机器人不仅要识别“现在有什么”，还要选择“做什么才会让场景按目标变化”。世界动作模型（World Action Model, WAM）把视频中的时序变化与可执行动作联系起来，学习从视觉、机器人状态和语言指令到动作的策略。本文将 WAM 视为机器人策略。

完整推导、公式与案例见课程原文：[世界动作模型 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [DreamerV3: Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104)
- [Dream to Control: Learning Behaviors by Latent Imagination](https://arxiv.org/abs/1912.01603)
- [World Models (Ha & Schmidhuber)](https://arxiv.org/abs/1803.10122)

## 关联技能点

→ `world-model`、`cosmos`、`rl-mdp`、`rl-pg`、`driving-fm`、`e2e-vla`
