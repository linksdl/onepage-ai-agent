+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Sim2Real"
skill_id = "sim2real"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "Sim2Real：域随机化、系统辨识、不变表征、师生蒸馏与真机闭环校准。"
math = false
+++

# Sim2Real

> **等级**：高阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`sim2real`

## 技能概述

Sim2Real 的目标是把仿真中训练的策略迁移到真机。难点不在"仿真得像"，而在真实系统的动力学、接触、视觉和延迟分布与仿真不同。主流路线有两条：域随机化用广泛覆盖换取鲁棒性；系统辨识用真机数据校准仿真参数。实践中还会结合不变表征、师生蒸馏、在线自适应和 Real2Sim2Real 迭代。

主线：**差距建模 → 随机化/辨识 → 策略鲁棒训练 → 真机小步验证 → 数据回流校准**。

```mermaid
flowchart TD
    A[真机数据与失败样本] --> B[系统辨识/参数校准]
    B --> C[仿真器参数更新]
    C --> D[域随机化训练]
    D --> E[鲁棒策略]
    E --> F[真机受限验证]
    F --> G{是否成功?}
    G -->|是| H[逐步扩大场景]
    G -->|否| I[记录失败与回放]
    I --> B
    E --> J[教师-学生蒸馏/在线自适应]
    J --> F
```

## 核心机制

### 1. 域随机化

随机化范围包括：
- 视觉：纹理、光照、相机参数、颜色。
- 动力学：质量、摩擦、阻尼、电机延迟。
- 接触：刚度、恢复系数、表面材质。
- 任务：初始状态、目标位置、障碍物布局。

范围是偏差与覆盖的权衡：太小迁移差，太大策略过于保守。

### 2. 系统辨识

用真机轨迹拟合仿真参数：
$$
\min_\phi\sum_i\|x_i^{\mathrm{real}}-\hat x_i^{\mathrm{sim}}(\phi)\|^2
$$

参数包括质量、惯性、摩擦、执行器延迟和接触参数。辨识后要保留参数不确定区间，并在训练时继续随机化。

### 3. 不变表征与师生蒸馏

- 不变表征：去掉易变的外观/纹理，保留几何、相对位置和任务相关特征。
- 教师-学生：教师在特权仿真状态上训练，学生只用真机可观测信号模仿教师。
- 在线自适应：部署时估计环境参数或 latent context，快速调整策略。

### 4. Real2Sim2Real

真机失败回放 → 重建场景 → 仿真复现 → 修改策略 → 真机验证。这个循环比一次性随机化更可靠，因为每一轮都基于真实失败模式。

## 代码骨架：随机化训练配置

```python
def sample_domain_params(rng):
    return {
        "mass_scale": rng.uniform(0.8, 1.2),
        "friction": rng.uniform(0.5, 1.5),
        "action_delay_ms": rng.uniform(0, 30),
        "camera_exposure": rng.uniform(0.7, 1.3),
        "contact_stiffness": rng.uniform(0.6, 1.4),
    }

def train_step(env_factory, policy, rng):
    params = sample_domain_params(rng)
    env = env_factory(params)
    rollout = env.rollout(policy)
    policy.update(rollout)
    return policy
```

工程要点：
- 随机化参数要有物理范围，不能凭感觉扩大。
- 记录每轮参数与成功率，定位迁移失败的具体因素。
- 真机验证必须限速、限力，并有人值守。
- 延迟和执行器饱和常被低估，却最容易造成迁移失败。

## 对比表

| 方法 | 核心思想 | 优点 | 局限 |
|---|---|---|---|
| 域随机化 | 广泛覆盖差异 | 实现直接 | 策略可能保守 |
| 系统辨识 | 缩小参数差距 | 样本效率高 | 依赖可辨识性 |
| 不变表征 | 去掉变化因素 | 泛化好 | 设计困难 |
| 师生蒸馏 | 特权信息教学 | 学生可用真机观测 | 教师误差会传递 |
| 在线自适应 | 部署时估计 | 应对新环境 | 稳定性风险 |

## 面试追问链

- **Q：Sim2Real 失败最常见的隐含原因？** → 延迟、执行器动力学和接触参数未被建模，比视觉差异更容易导致策略崩。
- **Q：域随机化范围越大越好吗？** → 不是。过大会让策略学到过度保守行为，应按真机分布设定范围。
- **Q：系统辨识能完全解决迁移吗？** → 不能。真实系统存在时变和非建模因素，仍需随机化与安全兜底。
- **Q：为什么用特权教师？** → 仿真中可获得真机不可见的状态，教师先在理想信息下学策略，再蒸馏给学生。
- **Q：如何评估 Sim2Real 进展？** → 看仿真-真机性能相关性、真机成功率、失败模式覆盖与安全事件。
- **Q：真机数据如何回流？** → 记录状态轨迹、控制命令和失败上下文，用于辨识、回放和重新训练。

## 推荐学习资源

- [Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: A Survey (arXiv:2109.13946)](https://arxiv.org/abs/2109.13946)
- [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World (arXiv:1703.06907)](https://arxiv.org/abs/1703.06907)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [NVIDIA Isaac Sim 文档](https://docs.nvidia.com/isaac-sim/)

## 关联技能点

→ `domain-rand`、`sysid`、`s2r-gap`、`sensor-sim`、`physics-eval`、`mujoco`

