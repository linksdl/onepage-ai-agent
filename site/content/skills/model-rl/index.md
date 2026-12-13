+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "模型基强化学习"
skill_id = "model-rl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
version = 2
description = "模型基强化学习：DreamerV3/TD-MPC2/Dreamer 4 世界模型 RL、MuZero 表征学习、RSSM 与想象 rollout、规划与学习的结合，含架构、对比表、代码与面试追问链。"
math = true
+++

# 模型基强化学习

> **等级**：高阶 ｜ **子领域**：强化学习 ｜ **技能 ID**：`model-rl`

## 技能概述

模型基强化学习（Model-Based RL）先学环境动力学模型，再在模型里做规划或生成数据训练策略，样本效率远高于无模型方法。代表路线：**Dreamer 系列**（在 RSSM 潜空间里想象 rollout 训练 Actor-Critic）、**MuZero**（学一个用于预测的隐状态模型 + MCTS 规划）、**TD-MPC2**（潜空间模型预测控制）。核心对立面是 model-free RL（PPO/SAC 等直接从经验学策略）。

```mermaid
flowchart TD
    A[真实经验] --> B[学世界模型<br/>RSSM / 隐动态]
    B --> C{怎么用模型}
    C -->|想象训练| D[Dreamer: 潜空间 rollout<br/>训练 Actor-Critic]
    C -->|在线规划| E[TD-MPC2: MPC over latent]
    C -->|MCTS| F[MuZero: 隐状态 + 树搜索]
    D & E & F --> G[输出动作到真实环境]
```

## 世界模型与 RSSM

RSSM（Recurrent State Space Model）是 Dreamer 的核心：隐状态 $h_t$（确定性，GRU 递推）+ 随机状态 $z_t$（随机，建模不确定性）：
$$
h_t = f(h_{t-1}, z_{t-1}, a_{t-1}),\quad z_t\sim p(z_t\mid h_t)
$$
模型预测奖励 $\hat r_t$、价值 $\hat v_t$ 和重构观测 $\hat x_t$，整体用 KL + 重构 + 奖励/价值预测联合训练。想象 rollout 就是从当前隐状态出发，用模型连续预测未来，在想象轨迹上训练策略。

## 主流方法对比

| 方法 | 模型 | 规划/学习 | 特点 |
|---|---|---|---|
| DreamerV3 | RSSM 潜世界模型 | 想象轨迹训练 Actor-Critic | 样本高效、跨域通用 |
| MuZero | 隐动态 + 奖励/价值预测 | MCTS 规划 | 无需显式环境模型、棋类/Atari 强 |
| TD-MPC2 | 潜动力学 + Terminal 价值 | 潜空间 MPC（MPPI） | 连续控制、规划实时 |
| Dreamer 4 | 更强世界模型 + 蒸馏策略 | 想象 + 快速推理 | 兼顾训练效率与部署速度 |

## Model-Based vs Model-Free

| 维度 | Model-Based | Model-Free |
|---|---|---|
| 样本效率 | 高（模型里造数据） | 低（靠真实交互） |
| 计算开销 | 训练/规划重 | 推理轻 |
| 模型误差 | 累积误差、分布外失真 | 无模型误差问题 |
| 代表 | Dreamer/MuZero/TD-MPC2 | PPO/SAC/DQN |

## 代码：想象 rollout 训练骨架

```python
def imagine_train(world_model, actor, critic, h0, horizon=15, gamma=0.99):
    h, z = h0, sample_prior(h0)
    lambda_returns = 0.0
    actor_loss = 0.0
    for t in range(horizon):
        a = actor(torch.cat([h.detach(), z.detach()]))
        h, z = world_model.transition(h, z, a)      # 潜空间转移
        r_hat = world_model.reward(h, z)
        v_hat = critic(h, z)
        # λ-return 反向累积
        lambda_returns = r_hat + gamma * (0.95 * lambda_returns + 0.05 * v_hat.detach())
        actor_loss += -lambda_returns.mean()
    return actor_loss
```

## 面试追问链

- **Q：Model-Based RL 为什么样本效率高？** → 学到环境模型后可在模型里生成大量想象数据训练策略，减少对真实环境交互的依赖。
- **Q：Dreamer 的 RSSM 为什么要分确定性和随机状态？** → 确定性状态 $h$ 记忆历史，随机状态 $z$ 建模环境随机性与观测不确定性，二者结合既能记忆又能表达多模态未来。
- **Q：MuZero 为什么不需要真实环境模型？** → 它学的是"对规划有用"的隐动态（预测奖励/价值/策略），不要求重建观测，因此更聚焦于决策。
- **Q：模型误差怎么处理？** → 短程 rollout、定期用真实数据校正、模型集成量化不确定性、价值函数兜底长程回报。
- **Q：TD-MPC2 和 Dreamer 的区别？** → Dreamer 用想象数据训练策略（学习为主）；TD-MPC2 在潜空间做在线 MPC 规划（规划为主），实时性靠 MPPI 与蒸馏。

## 推荐学习资源

- [DreamerV3: Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104)
- [MuZero: Mastering Atari, Go, chess and shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265)
- [TD-MPC2: Scalable, Robust World Models for Continuous Control](https://arxiv.org/abs/2310.16828)

## 关联技能点

→ `rl-mdp`（MDP 基础）、`embodied-world-model`（具身世界模型）、`world-model`（视频生成式世界模型）、`rl-ppo`（对照 model-free）、`mc-td`（价值估计基础）、`planning`（规划）、`mpc`（模型预测控制）
