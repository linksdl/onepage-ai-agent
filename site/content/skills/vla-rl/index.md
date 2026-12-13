+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "VLA 在线 RL 后训练"
skill_id = "vla-rl"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 17:18"
version = 3
description = "VLA 在线 RL 后训练：成功信号组内优势、Flow-Noise/SDE、专家干预与数字孪生抗过拟合。"
math = true
+++

# VLA 在线 RL 后训练

> **等级**：高阶 ｜ **子领域**：模型与学习范式 ｜ **技能 ID**：`vla-rl`

## 技能概述

VLA 模仿学习受限于示范覆盖，遇到新物体、姿态和扰动容易失败。在线强化学习用任务成功信号继续优化策略，但真实机器人采样昂贵且安全约束强。SimpleVLA-RL 用 0/1 成功信号做组内相对优势，πRL 通过 Flow-Noise/Flow-SDE 处理流匹配动作生成，HIL-SERL 引入专家干预，数字孪生和生成式场景用于扩大覆盖并抑制过拟合。

主线：**示范预训练 → 在线采样 → 成功/干预信号 → 组内优势或流匹配 RL → 真机安全验证**。

```mermaid
flowchart TD
    A[VLA 模仿预训练] --> B[真机/仿真在线采样]
    B --> C{结果}
    C -->|成功| D[0/1 reward = 1]
    C -->|失败| E[reward = 0 或专家干预]
    D --> F[组内相对优势估计]
    E --> F
    F --> G[策略梯度/GRPO 更新]
    H[Flow-Noise / Flow-SDE] --> G
    I[数字孪生/生成式场景] --> B
    G --> J[真机评测与安全过滤]
```

## 核心机制

### 1. 0/1 成功信号与组内优势

对同一任务采样一组轨迹 $\{y_1,\dots,y_G\}$，成功率奖励 $r_i\in\{0,1\}$：
$$
\hat A_i=\frac{r_i-\mathrm{mean}(r)}{\mathrm{std}(r)+\epsilon}
$$

这与 GRPO/RLVR 思路相似：无需价值网络，用组内相对成功衡量哪条动作更好。局限是组内全成功或全失败时没有有效梯度。

### 2. Flow-Noise / Flow-SDE

流匹配 VLA 动作头不是简单高斯策略，动作通过 ODE/SDE 生成。在线 RL 可通过：
- Flow-Noise：在流过程中注入结构化噪声，增加探索。
- Flow-SDE：把确定性流扩展为随机微分过程，使似然与策略梯度可计算。

关键是在保持动作平滑的同时获得足够探索。

### 3. 专家干预与 HIL-SERL

人类可在失败前接管：
- 干预片段成为高价值正样本。
- 干预前后状态标记危险边界。
- 策略学习"何时停止/求助"而不只是模仿动作。

HIL-SERL 类方案强调 human-in-the-loop 与离线/在线样本结合，提高样本效率。

### 4. 数字孪生与生成式场景

真实采样昂贵，需补充：
- 真机场景重建的数字孪生。
- 生成式场景扩展物体、光照和初始状态。
- 随机化 dynamics 避免仿真过拟合。
- 只在仿真中验证的动作仍需真机小步确认。

## 代码骨架

```python
def vla_rl_group_update(policy, tasks, group_size=6):
    for task in tasks:
        rollouts = [policy.rollout(task) for _ in range(group_size)]
        rewards = [float(r.success) for r in rollouts]
        advantages = group_normalize(rewards)
        loss = policy.grpo_action_loss(rollouts, advantages)
        policy.update(loss)
```

工程要点：
- 真机 RL 必须有安全层与人工急停。
- 成功判定器要可靠，错误 verifier 会直接教坏策略。
- 记录每组成功率，过滤全 0/全 1 无梯度组。
- 仿真增益必须通过真机 heldout 任务验证。

## 对比表

| 方法 | 信号 | 优点 | 风险 |
|---|---|---|---|
| 成功信号 GRPO | 0/1 完成 | 简单客观 | 稀疏、无梯度组 |
| Flow-Noise/SDE | 流模型探索 | 适配连续动作 | 数学与实现复杂 |
| 专家干预 | 人类接管 | 高效纠错 | 人力成本 |
| 数字孪生 RL | 仿真扩展 | 可大规模 | 迁移偏差 |

## 面试追问链

- **Q：VLA 在线 RL 为什么难？** → 采样昂贵、奖励稀疏、安全约束强、动作分布复杂。
- **Q：0/1 组内优势的来源？** → 类似 GRPO，用同任务多条轨迹的相对成功替代 critic。
- **Q：全成功或全失败怎么办？** → 过滤该组、调整任务难度或增加探索噪声。
- **Q：Flow-SDE 为什么适合流匹配动作头？** → 它在保持流生成结构的同时引入可控随机性，便于探索与似然计算。
- **Q：专家干预如何避免只学人类动作？** → 用干预点标记风险状态，并结合自主成功轨迹更新。
- **Q：数字孪生会不会导致过拟合？** → 会，需要动力学随机化和真机 heldout 验证。


<!-- course-integrated:foundation-of-embodied-ai -->
## 课程拓展：VLA 和 WAM 的后训练（整合自《具身智能基础》）
> 本节整合公开课程《具身智能基础》主题 12「VLA 和 WAM 的后训练」的独到讲解脉络，与上文基础讲解互补；来源见文末资源。
**讲义知识脉络**（课程展开顺序，可作为深入学习的路线）：
`VLA和WAM的后训练`、`1. 后训练究竟训练什么？`、`2. SFT 与 RL：目标函数及相互关系`、`2.1 监督微调：最大化示教或成功轨迹的可解释性`、`2.2 强化学习：用奖励决定“哪个动作更好”`、`3. VLA 的 SFT 后训练`、`3.1 模型和可训练层`、`3.2 怎样组织 SFT 数据`、`4. VLA 的 RL 后训练：保留原课程的六类路线`、`4.1 直接更新生成器 / Action Expert`、`4.2 冻结生成器，训练轻量模块`、`4.3 VLA 方法对照`、`5. WAM 的结构和 SFT 后训练`、`5.1 WAM 为什么不是“另一种 VLA Action Head”？`、`5.2 预训练后的 WAM SFT 有两个监督接口`、`5.3 为什么需要潜空间 KL 正则化？`、`6. WAM 的 RL 后训练：以 WAM-RL 为核心案例`、`6.1 奖励针对“想象是否被执行出来”`、`6.2 怎样把 Flow Action Model 接到策略梯度？`、`6.3 两部分怎样共同进步？`、`6.4 论文证据、对照和局限`、`7. VLA 与 WAM 后训练：系统比较`、`8. 两种模型共用的 Online RL 与 Actor–Critic 闭环`、`9. RLinf：保留原有 VLA 基础设施讨论，补充 WAM 边界`

**讲义核心判断**：
- SFT 解决“如何从高质量轨迹学习”，RL 解决“如何用反馈超越示教”；VLA 主要面向动作生成器及其接口，而 WAM-RL 面向未来预测和动作落地的双组件协同。是否需要 RL、哪部分可以冻结、以及训练成本如何，均取决于目标任务与模型架构，不能凭 VLA/WAM 名称一概而论。

完整推导、公式与案例见课程原文：[VLA 和 WAM 的后训练 · 课程主页](https://github.com/zengxiong111/Foundation_of_Embodied_AI)（CC BY 4.0 · Xiong Zeng and contributors）。

## 推荐学习资源

- [OpenVLA 论文 (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [HIL-SERL 相关工作](https://arxiv.org/abs/2405.14777)
- [GRPO / DeepSeekMath (arXiv:2402.03300)](https://arxiv.org/abs/2402.03300)
- [Diffusion Policy (arXiv:2303.04137)](https://arxiv.org/abs/2303.04137)

## 关联技能点

→ `vla`、`rlvr`、`grpo`、`rl-robot`、`teleop`、`safety-layer`
