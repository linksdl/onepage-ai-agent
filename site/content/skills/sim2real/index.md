+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "Sim2Real"
skill_id = "sim2real"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:31"
version = 3
description = "Sim2Real：域随机化、系统辨识、不变表征、师生蒸馏与真机闭环校准。"
math = true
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

→ `domain-rand`、`sysid`、`sim2real`、`sensor-sim`、`bench-embodied`、`mujoco`

<!-- merge:sim2real -->

## 并入：仿真—现实差距度量

### 技能概述

Sim2Real 的关键不是"仿真看起来像"，而是**仿真中的排名、误差和失败模式能否预测真机**。Reality Gap 度量把视觉差异、动力学差异、轨迹误差和策略表现相关性拆开：视觉层看 FID/SSIM，轨迹层看 MAE/RMSE，策略层看 SRCC（仿真成绩与真机成绩的相关性），数据层看离线回放误差。没有这些指标，域随机化只是在"感觉上更真实"。

主线：**差距分层 → 指标计算 → 误差归因 → 随机化校准 → 真机回归验证**。

```mermaid
flowchart TD
    A[仿真场景与真机场景配对] --> B[视觉差异: FID/SSIM]
    A --> C[轨迹差异: MAE/RMSE]
    A --> D[策略表现: SRCC]
    A --> E[离线回放误差]
    B --> F[差距归因]
    C --> F
    D --> F
    E --> F
    F --> G[调整随机化范围/动力学参数]
    G --> H[真机小步验证]
```

### 核心指标

#### 1. 轨迹 MAE / RMSE

对齐时间或里程后计算状态轨迹误差：
$$
\mathrm{MAE}=\frac1N\sum_{i=1}^N\|\hat x_i-x_i\|,\qquad
\mathrm{RMSE}=\sqrt{\frac1N\sum_{i=1}^N\|\hat x_i-x_i\|^2}
$$

RMSE 更惩罚大偏差，适合抓偶发失稳；MAE 更稳健。

#### 2. SRCC

Spearman 等级相关系数衡量"仿真排名能否预测真机排名"：
$$
\rho=1-\frac{6\sum d_i^2}{n(n^2-1)}
$$

即使绝对成功率不同，只要仿真能正确区分策略优劣，SRCC 仍然高，这对策略筛选非常关键。

#### 3. 离线回放误差

在同一初始状态与控制序列下比较仿真和真机状态演化，误差来自：
- 动力学参数不准：质量、摩擦、延迟。
- 接触模型不准：碰撞、滚动、抓取。
- 传感噪声分布不同。

#### 4. 视觉 FID / SSIM

- FID 比较生成/仿真图像与真实图像的特征分布：
$$
d^2=\|\mu_s-\mu_r\|^2+\mathrm{Tr}(\Sigma_s+\Sigma_r-2(\Sigma_s\Sigma_r)^{1/2})
$$
- SSIM 比较局部结构、亮度和对比度，适合同场景对齐后的图像。

### 代码骨架

```python
def trajectory_error(sim_traj, real_traj, align="time"):
    a, b = align_trajectories(sim_traj, real_traj, mode=align)
    diff = np.asarray(a) - np.asarray(b)
    return {"mae": np.mean(np.linalg.norm(diff, axis=-1)),
            "rmse": np.sqrt(np.mean(np.sum(diff ** 2, axis=-1)))}

def spearman_from_scores(sim_scores, real_scores):
    return spearmanr(sim_scores, real_scores).statistic
```

工程要点：
- 配对场景必须有相同初始条件和任务定义。
- 轨迹误差要先做时间/相位对齐，否则延迟会被误判为动力学差距。
- SRCC 需要足够多策略或场景样本，样本少时方差很大。
- 视觉相似不等于物理相似，二者必须分别评估。

### 对比表

| 指标 | 衡量对象 | 优点 | 局限 |
|---|---|---|---|
| MAE/RMSE | 状态轨迹 | 直观、易解释 | 依赖对齐 |
| SRCC | 策略排名 | 直接关联筛选价值 | 不反映绝对误差 |
| 离线回放误差 | 动力学一致性 | 可定位模型偏差 | 控制序列需一致 |
| FID | 图像分布 | 分布级视觉真实度 | 不保证局部对齐 |
| SSIM | 图像结构 | 同场景比较有效 | 对视角变化敏感 |

### 面试追问链

- **Q：为什么 SRCC 比绝对成功率更重要？** → 策略筛选关心"仿真里更好的策略在真机上也更好"，绝对数值可通过校准修正。
- **Q：MAE 和 RMSE 怎么选？** → RMSE 对大错误敏感，适合安全场景；MAE 反映整体水平。
- **Q：FID 高说明什么？** → 仿真图像分布与真实分布差异大，但在同场景结构中仍可能可用。
- **Q：离线回放误差大一定是动力学问题吗？** → 不一定，也可能是状态估计、时间同步或控制延迟不一致。
- **Q：如何缩小 Reality Gap？** → 系统辨识、域随机化、执行器延迟建模、接触参数校准和真机数据回流。
- **Q：Sim2Real 什么时候不该用？** → 接触高度敏感、人类交互复杂且无法采样的任务，需增加真机在环验证。

### 推荐学习资源

- [Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: A Survey (arXiv:2109.13946)](https://arxiv.org/abs/2109.13946)
- [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World (arXiv:1703.06907)](https://arxiv.org/abs/1703.06907)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [Isaac Sim 官方文档](https://docs.nvidia.com/isaac-sim/)

### 关联技能点

→ `sim2real`、`domain-rand`、`sensor-sim`、`synthetic-data`、`bench-embodied`、`bench-embodied`
