+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "李群与李代数"
skill_id = "ro-lie"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "SO(3)/SE(3)、hat/vee、指数与对数映射、Rodrigues 公式、伴随表示。"
math = true
+++

# 李群与李代数

> **等级**：基础 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-lie`

## 技能概述

李群把"连续对称性"和"矩阵乘法"结合起来。机器人里最重要的两个李群是 $SO(3)$（旋转）与 $SE(3)$（刚体位姿），它们的切空间在单位元处分别是李代数 $so(3)$ 与 $se(3)$。通过 hat/vee、指数映射和对数映射，可以在"局部线性空间"和"全局流形元素"之间往返，从而把优化、插值和微分统一起来。

主线：**群元素 → 李代数向量 → 指数映射 → 对数映射 → 伴随变换**。

```mermaid
flowchart TD
    A[旋转/位姿矩阵 R,T] --> B[李群 SO(3)/SE(3)]
    B --> C[hat: 向量 -> 反对称矩阵]
    C --> D[李代数 so(3)/se(3)]
    D --> E[exp 映射: 局部速度 -> 有限位姿]
    E --> B
    B --> F[log 映射: 位姿差 -> 切向量]
    F --> D
    B --> G[伴随表示 Ad_T: 坐标变换]
```

## 核心机制

### 1. SO(3) 与 so(3)

旋转矩阵满足 $R^\top R=I,\det R=1$。其李代数是反对称矩阵：
$$
[\omega]_\times=\begin{bmatrix}0&-\omega_3&\omega_2\\\omega_3&0&-\omega_1\\-\omega_2&\omega_1&0\end{bmatrix}
$$

Rodrigues 公式：
$$
\exp([\omega]_\times)=I+\frac{\sin\theta}{\theta}[\omega]_\times+\frac{1-\cos\theta}{\theta^2}[\omega]_\times^2
$$
其中 $\theta=\|\omega\|$。

对数映射把旋转矩阵转回旋转向量，用于计算位姿误差。

### 2. SE(3) 与 se(3)

刚体变换：
$$
T=\begin{bmatrix}R&p\\0&1\end{bmatrix}
$$

其李代数元素为 $\xi=(v,\omega)$，矩阵形式：
$$
[\xi]=\begin{bmatrix}[\omega]_\times&v\\0&0\end{bmatrix}
$$

指数映射生成刚体运动；对数映射提取 6 维 twist。

### 3. 伴随表示

伴随矩阵 $\mathrm{Ad}_T$ 描述 twist 从一种坐标系到另一种坐标系的变换：
$$
V_b=\mathrm{Ad}_{T^{-1}}V_s
$$

它也用于雅可比的空间/体表示转换，以及误差传播。

## 代码骨架

```python
def hat_so3(w):
    wx, wy, wz = w
    return np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]])

def exp_so3(w):
    theta = np.linalg.norm(w)
    if theta < 1e-8:
        return np.eye(3) + hat_so3(w)
    A = hat_so3(w) / theta
    return np.eye(3) + np.sin(theta) * A + (1 - np.cos(theta)) * A @ A

def log_so3(R):
    # 提取旋转向量，需处理 theta≈0 与 theta≈π 的特殊情况
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if theta < 1e-8:
        return np.zeros(3)
    return (theta / (2 * np.sin(theta))) * np.array([
        R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]
    ])
```

工程要点：
- 小角度近似可提升数值稳定性。
- 四元数适合存储与插值，李代数适合局部优化与速度表示。
- 位姿平均应在流形上进行，不要直接平均矩阵元素。
- $\theta\approx\pi$ 时 log 映射数值敏感，需要特殊处理。

## 对比表

| 表示 | 维度 | 优点 | 缺点 |
|---|---:|---|---|
| 旋转矩阵 | 9 | 无奇异、组合方便 | 冗余、需正交化 |
| 欧拉角 | 3 | 直观 | 万向节死锁 |
| 四元数 | 4 | 插值方便、紧凑 | 有正负双重覆盖 |
| 旋转向量 | 3 | 优化友好 | 大角度不唯一 |
| 李群/李代数 | 矩阵 + 切向量 | 统一局部线性与全局变换 | 数学门槛较高 |

## 面试追问链

- **Q：为什么需要李代数？** → 李群是流形，不能直接做向量加减；李代数是其在单位元处的切空间，适合局部线性运算。
- **Q：hat 和 vee 分别做什么？** → hat 把 $\mathbb{R}^3$ 向量变成反对称矩阵，vee 做逆操作。
- **Q：指数映射的物理意义？** → 常值角速度/空间速度积分有限时间得到的旋转或刚体变换。
- **Q：为什么要使用伴随表示？** → 它描述不同坐标系下 twist/wrench 的正确变换关系，比简单旋转平移更严谨。
- **Q：位姿优化为什么用 log 误差？** → 把流形上的位姿差映射到切空间，得到可加的 6 维误差向量。
- **Q：四元数和旋转向量如何取舍？** → 存储/插值用四元数，局部优化/速度计算用旋转向量或李代数。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Lie Theory for Robotics 相关讲义](https://www.cs.cmu.edu/~15326/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Sophus 库文档](https://github.com/strasdat/Sophus)

## 关联技能点

→ `math-linear`、`coord`、`ro-diffgeo`、`ro-kin`、`slam`、`kinematics`

