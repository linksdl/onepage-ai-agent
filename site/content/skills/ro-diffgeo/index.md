+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "微分几何"
skill_id = "ro-diffgeo"
level = "进阶"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 20:03"
version = 2
description = "流形/坐标卡、切空间/切丛、微分映射与雅可比推广、黎曼度量、完整与非完整约束。"
math = true
+++

# 微分几何

> **等级**：进阶 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-diffgeo`

## 技能概述

机器人状态空间往往不是欧氏空间：旋转矩阵属于 $SO(3)$，刚体位姿属于 $SE(3)$，轮式机器人构型受非完整约束限制。微分几何提供描述这类空间的统一语言：用流形表示合法构型，用切空间表示速度，用映射的微分表示雅可比，用黎曼度量定义"距离"和"能量"，用分布与李括号判断约束是否可积。

主线：**构型流形 → 坐标卡 → 切向量/速度 → 微分映射/雅可比 → 度量与约束**。

```mermaid
flowchart TD
    A[构型流形 M] --> B[局部坐标卡 φ]
    B --> C[切空间 T_qM: 速度]
    C --> D[微分映射 dF: 雅可比推广]
    D --> E[黎曼度量: 距离/惯性]
    E --> F[完整约束 f(q)=0]
    E --> G[非完整约束 A(q)qdot=0]
    F --> H[降维构型空间]
    G --> I[可达性/李括号分析]
```

## 核心概念

### 1. 流形与坐标卡

$n$ 维流形 $M$ 在每点附近看起来像 $\mathbb{R}^n$。坐标卡是局部映射：
$$
\phi:U\subset M\to\mathbb{R}^n
$$
机器人中的典型例子：
- $SO(3)$：3 维旋转流形，不能用 3 个全局无奇异参数完美表示。
- $SE(3)$：6 维刚体位姿流形，局部可用平移向量加旋转向量参数化。
- 机械臂构型空间：关节角张成的环面 $\mathbb{T}^n$。

### 2. 切空间与切丛

点 $q$ 处的切空间 $T_qM$ 存放"在该点合法的速度"。构型空间中 $\dot q$ 是切向量；位姿流形上角速度/空间速度是切向量。所有点的切空间组成切丛 $TM$。

映射 $F:M\to N$ 的微分：
$$
dF_q:T_qM\to T_{F(q)}N
$$
在坐标下就是雅可比矩阵：
$$
J=\frac{\partial F}{\partial q}
$$

### 3. 黎曼度量

黎曼度量 $g_q(\cdot,\cdot)$ 定义切向量的内积，从而定义长度、角度与测地距离。机器人动力学中，质量矩阵 $M(q)$ 可视为构型空间上的 Riemannian metric：
$$
T=\frac{1}{2}\dot q^\top M(q)\dot q
$$

### 4. 完整与非完整约束

- **完整约束**只依赖位置：$f(q)=0$，可把构型空间降到子流形，例如闭链机构。
- **非完整约束**依赖速度且不可积：$A(q)\dot q=0$，例如轮式车横向无侧滑。
- Frobenius 条件与李括号判别：若约束分布不对合，则系统可能通过机动达到更高维构型。

## 代码骨架：切向量与约束投影

```python
def jacobian_fd(F, q, eps=1e-6):
    # 数值雅可比：dF_q 的局部坐标表示
    J = []
    for i in range(len(q)):
        dq = np.zeros_like(q)
        dq[i] = eps
        J.append((F(q + dq) - F(q - dq)) / (2 * eps))
    return np.stack(J, axis=1)

def project_to_constraint(qdot, A):
    # 将速度投影到 A qdot = 0 的零空间
    return qdot - np.linalg.pinv(A) @ (A @ qdot)
```

工程注意：
- 坐标卡只在局部有效，跨图需要转换函数。
- 用角度表示时须处理 $2\pi$ 周期性。
- 非完整约束不能简单积分成位置约束。
- 优化时优先在李群流形上更新，避免投影回合法集合的额外误差。

## 对比表

| 概念 | 数学对象 | 机器人含义 |
|---|---|---|
| 流形 | 局部欧氏的拓扑空间 | 合法构型集合 |
| 坐标卡 | $M\to\mathbb{R}^n$ 的局部映射 | 姿态参数化方式 |
| 切空间 | $T_qM$ | 瞬时速度空间 |
| 微分映射 | $dF_q$ | 雅可比/速度映射 |
| 黎曼度量 | $g_q$ | 惯性矩阵/能量度量 |
| 非完整约束 | 速度分布 | 无侧滑、滚动约束 |

## 面试追问链

- **Q：为什么旋转不能用三个数全局表示？** → $SO(3)$ 拓扑上不同于 $\mathbb{R}^3$，任何三参数表示都会出现奇异或覆盖歧义。
- **Q：雅可比在微分几何里是什么？** → 是映射微分 $dF_q$ 在具体坐标下的矩阵表示。
- **Q：质量矩阵为什么算度量？** → 它给切向量定义内积 $\dot q^\top M(q)\dot q$，对应动能。
- **Q：完整和非完整约束怎么区分？** → 能否只写成 $f(q)=0$；若必须依赖 $\dot q$ 且不可积，就是非完整约束。
- **Q：非完整约束为什么影响可达性？** → 瞬时速度受限，但通过李括号方向多次机动仍可能产生净位移。
- **Q：微分几何对控制有什么用？** → 它让状态更新、速度映射和优化自然落在正确流形上，减少坐标奇异和约束违反。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Featherstone: Rigid Body Dynamics Algorithms](https://royfeatherstone.org/spatial/index.html)
- [MIT OpenCourseWare: Differential Geometry 相关课程](https://ocw.mit.edu/)

## 关联技能点

→ `math-linear`、`math-calc`、`coord`、`ad-geo`、`ro-kin`、`ro-dyn`

