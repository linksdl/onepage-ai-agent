+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "仿真—现实差距度量"
skill_id = "s2r-gap"
level = "高阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "仿真到现实的差距度量：SRCC、离线回放误差、轨迹 MAE/RMSE、视觉 FID/SSIM。"
math = true
+++

# 仿真—现实差距度量

> **等级**：高阶 ｜ **子领域**：评测与安全 ｜ **技能 ID**：`s2r-gap`

## 技能概述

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

## 核心指标

### 1. 轨迹 MAE / RMSE

对齐时间或里程后计算状态轨迹误差：
$$
\mathrm{MAE}=\frac1N\sum_{i=1}^N\|\hat x_i-x_i\|,\qquad
\mathrm{RMSE}=\sqrt{\frac1N\sum_{i=1}^N\|\hat x_i-x_i\|^2}
$$

RMSE 更惩罚大偏差，适合抓偶发失稳；MAE 更稳健。

### 2. SRCC

Spearman 等级相关系数衡量"仿真排名能否预测真机排名"：
$$
\rho=1-\frac{6\sum d_i^2}{n(n^2-1)}
$$

即使绝对成功率不同，只要仿真能正确区分策略优劣，SRCC 仍然高，这对策略筛选非常关键。

### 3. 离线回放误差

在同一初始状态与控制序列下比较仿真和真机状态演化，误差来自：
- 动力学参数不准：质量、摩擦、延迟。
- 接触模型不准：碰撞、滚动、抓取。
- 传感噪声分布不同。

### 4. 视觉 FID / SSIM

- FID 比较生成/仿真图像与真实图像的特征分布：
$$
d^2=\|\mu_s-\mu_r\|^2+\mathrm{Tr}(\Sigma_s+\Sigma_r-2(\Sigma_s\Sigma_r)^{1/2})
$$
- SSIM 比较局部结构、亮度和对比度，适合同场景对齐后的图像。

## 代码骨架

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

## 对比表

| 指标 | 衡量对象 | 优点 | 局限 |
|---|---|---|---|
| MAE/RMSE | 状态轨迹 | 直观、易解释 | 依赖对齐 |
| SRCC | 策略排名 | 直接关联筛选价值 | 不反映绝对误差 |
| 离线回放误差 | 动力学一致性 | 可定位模型偏差 | 控制序列需一致 |
| FID | 图像分布 | 分布级视觉真实度 | 不保证局部对齐 |
| SSIM | 图像结构 | 同场景比较有效 | 对视角变化敏感 |

## 面试追问链

- **Q：为什么 SRCC 比绝对成功率更重要？** → 策略筛选关心"仿真里更好的策略在真机上也更好"，绝对数值可通过校准修正。
- **Q：MAE 和 RMSE 怎么选？** → RMSE 对大错误敏感，适合安全场景；MAE 反映整体水平。
- **Q：FID 高说明什么？** → 仿真图像分布与真实分布差异大，但在同场景结构中仍可能可用。
- **Q：离线回放误差大一定是动力学问题吗？** → 不一定，也可能是状态估计、时间同步或控制延迟不一致。
- **Q：如何缩小 Reality Gap？** → 系统辨识、域随机化、执行器延迟建模、接触参数校准和真机数据回流。
- **Q：Sim2Real 什么时候不该用？** → 接触高度敏感、人类交互复杂且无法采样的任务，需增加真机在环验证。

## 推荐学习资源

- [Sim-to-Real Transfer in Deep Reinforcement Learning for Robotics: A Survey (arXiv:2109.13946)](https://arxiv.org/abs/2109.13946)
- [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World (arXiv:1703.06907)](https://arxiv.org/abs/1703.06907)
- [MuJoCo 官方文档](https://mujoco.readthedocs.io/)
- [Isaac Sim 官方文档](https://docs.nvidia.com/isaac-sim/)

## 关联技能点

→ `sim2real`、`domain-rand`、`sensor-sim`、`synthetic-data`、`physics-eval`、`eval-protocol`

