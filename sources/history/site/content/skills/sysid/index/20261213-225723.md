+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "系统辨识"
skill_id = "sysid"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 2
description = "系统辨识：参数估计、激励轨迹设计、灰箱建模与 Real2Sim 校准。"
math = true
+++

# 系统辨识

> **等级**：进阶 ｜ **子领域**：数据与训练基建 ｜ **技能 ID**：`sysid`

## 技能概述

系统辨识用真实运行数据估计动力学模型参数：质量、惯量、摩擦、阻尼、执行器延迟、接触刚度等。它是 Real2Sim 的核心步骤。相比盲目扩大域随机化范围，辨识能缩小仿真与真机的系统性偏差，提高样本效率和迁移可靠性。关键是设计能充分激励参数的轨迹，并区分可辨识参数与耦合混淆。

主线：**实验设计 → 数据采集 → 参数估计 → 残差分析 → 仿真校准 → 不确定性保留**。

```mermaid
flowchart TD
    A[设计激励轨迹] --> B[真机执行并记录]
    B --> C[状态/控制/时间戳同步]
    C --> D[参数估计: 最小二乘/最大似然]
    D --> E[残差与可辨识性分析]
    E --> F{残差可接受?}
    F -->|否| A
    F -->|是| G[更新仿真参数]
    G --> H[保留参数不确定区间]
    H --> I[Sim2Real 训练]
```

## 核心机制

### 1. 模型形式

机器人动力学：
$$
M(q,p)\ddot q+C(q,\dot q,p)\dot q+g(q,p)=\tau(p)+d
$$

其中 $p$ 是待辨识参数，$d$ 是扰动。白箱模型结构已知，只估参数；黑箱模型直接用神经网络拟合；灰箱保留物理结构并学习未知残差。

### 2. 激励轨迹

参数只有在"被激发"时可辨识。设计要点：
- 覆盖工作空间与速度范围。
- 包含加减速、转向和接触事件。
- 避免长时间静止或单一周期运动。
- 输入信号可用 chirp、PRBS 或优化轨迹。

### 3. 参数估计

线性化后可写：
$$
y=\Phi(q,\dot q,\ddot q,\tau)\,p+\epsilon
$$

最小二乘：
$$
\hat p=(\Phi^\top\Phi)^{-1}\Phi^\top y
$$

非线性模型用 Levenberg-Marquardt 或最大似然；存在约束时用带界优化。

### 4. 残差与不确定性

残差应接近传感器噪声水平；若残差有结构，说明模型缺项。参数估计值应给置信区间，仿真训练时继续在区间内随机化，避免过拟合单次辨识结果。

## 代码骨架

```python
def estimate_linear_params(phi, y, bounds=None):
    # phi: [N, k] 回归矩阵，y: [N]
    if bounds:
        from scipy.optimize import least_squares
        return least_squares(lambda p: phi @ p - y,
                             x0=np.zeros(phi.shape[1]), bounds=bounds).x
    return np.linalg.lstsq(phi, y, rcond=None)[0]

def residual_diagnostic(phi, y, p):
    r = y - phi @ p
    return {"rmse": np.sqrt(np.mean(r ** 2)), "bias": np.mean(r)}
```

工程要点：
- 数据必须先做时间同步和滤波，避免延迟污染估计。
- 共线参数不能同时可靠辨识，需要重新设计轨迹或增加约束。
- 摩擦模型常有死区与速度符号切换，需分段处理。
- 辨识结果要在独立轨迹上验证，而不是只用训练轨迹。

## 对比表

| 方法 | 说明 | 优点 | 局限 |
|---|---|---|---|
| 白箱辨识 | 物理模型 + 参数估计 | 可解释 | 模型结构需准确 |
| 灰箱残差 | 物理模型 +  learned residual | 灵活 | 需防止过拟合 |
| 黑箱模型 | 直接拟合输入输出 | 覆盖复杂效应 | 外推差、难解释 |
| 在线辨识 | 运行时更新 | 适应变化 | 稳定性风险 |

## 面试追问链

- **Q：系统辨识和域随机化的关系？** → 辨识缩小系统性偏差，随机化覆盖剩余不确定性，二者互补。
- **Q：为什么激励轨迹重要？** → 参数没被激发就无法从数据中区分。
- **Q：残差有结构说明什么？** → 模型结构缺项或数据存在未建模延迟/摩擦。
- **Q：参数不可辨识怎么办？** → 增加激励、固定部分参数或引入先验约束。
- **Q：为什么要保留参数不确定性？** → 真机参数随负载、温度和磨损变化，单点估计会过拟合。
- **Q：灰箱模型为什么常用于机器人？** → 保留物理结构提升泛化，用残差学习补偿难以建模的效应。

## 推荐学习资源

- [System Identification: Theory for the User](https://www.sciencedirect.com/book/9780138816400/system-identification)
- [Featherstone: Rigid Body Dynamics Algorithms](https://royfeatherstone.org/spatial/index.html)
- [Modern Robotics 参数与动力学章节](http://modernrobotics.us/)
- [SciPy optimize 文档](https://docs.scipy.org/doc/scipy/reference/optimize.html)

## 关联技能点

→ `ro-dyn`、`ro-control`、`sim2real`、`sim2real`、`bench-embodied`、`math-opt`

