+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "运动学（POE/雅可比）"
skill_id = "ro-kin"
level = "基础"
status = "planned"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 13:42"
version = 2
description = "POE 旋量正运动学、逆运动学、空间/体雅可比、奇异性与可操作度。"
math = true
+++

# 运动学（POE/雅可比）

> **等级**：基础 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`ro-kin`

## 技能概述

运动学研究"关节角与末端位姿之间如何映射"，不关心力和时间。POE（Product of Exponentials）用旋量和矩阵指数统一描述转动关节、移动关节和刚体位姿；雅可比把关节速度映射到末端空间/体速度；逆运动学则反过来求满足末端目标的关节角。奇异性分析决定机器人在哪些构型会丢失某个方向的运动能力。

主线：**旋量轴 → 指数积正运动学 → 雅可比 → 逆解 → 奇异性与可操作度**。

```mermaid
flowchart TD
    A[关节轴旋量 S_i 与零位形 M] --> B[正运动学 T(q)=∏exp(S_i θ_i)M]
    B --> C[空间雅可比 / 体雅可比]
    C --> D[速度映射: V=J qdot]
    D --> E[逆速度: qdot≈J^+ V]
    B --> F[逆运动学: 求 q 使 T(q)=T_target]
    F --> G[数值迭代 / 解析解]
    C --> H[奇异值与可操作度]
```

## 核心机制

### 1. 指数积正运动学

对每个关节定义 6 维旋量 $S_i=(v_i,\omega_i)$，则：
$$
T(q)=e^{[S_1]\theta_1}e^{[S_2]\theta_2}\cdots e^{[S_n]\theta_n}M
$$

其中 $M$ 是零位形末端位姿。优点是无需为每个连杆单独建立 DH 坐标，旋转/移动关节形式统一，且适合李群优化。

### 2. 雅可比

空间雅可比 $J_s$ 把关节速度映射到空间速度：
$$
V_s=J_s(q)\dot q
$$

体雅可比 $J_b$ 映射到末端坐标系速度，二者通过伴随变换相关：
$$
J_s=\mathrm{Ad}_{T}J_b
$$

### 3. 逆运动学

数值解常用阻尼最小二乘：
$$
\Delta q=J^\top(JJ^\top+\lambda^2 I)^{-1}e
$$

其中 $e=\log(T_{\mathrm{target}}^{-1}T(q))$ 是位姿误差的李代数表示。$\lambda$ 越大越稳，但收敛变慢。

### 4. 奇异性与可操作度

当 $J$ 秩下降时，机器人失去某些瞬时运动方向。可操作度：
$$
w(q)=\sqrt{\det(JJ^\top)}
$$

条件数越大，速度放大越严重。近奇异区域需要用阻尼、任务优先级或重新规划姿态规避。

## 代码骨架：阻尼最小二乘 IK

```python
def ik_step(T_current, T_goal, J_space, lam=0.05):
    # 位姿误差的 se(3) 向量
    e = se3_log(np.linalg.inv(T_goal) @ T_current)
    JJt = J_space @ J_space.T
    dq = J_space.T @ np.linalg.solve(JJt + lam**2 * np.eye(6), e)
    return -dq

def solve_ik(fk, jac, q0, T_goal, steps=100):
    q = q0.copy()
    for _ in range(steps):
        T = fk(q)
        if se3_error(T, T_goal) < 1e-4:
            break
        q += ik_step(T, T_goal, jac(q))
    return q
```

工程要点：
- 逆解可能有多组，需按关节限位、姿态偏好和连续性选择。
- 目标位姿必须落在可达工作空间内。
- 对冗余机械臂加入零空间项优化避障或姿态。
- 雅可比最好解析计算，有限差分在近奇异时噪声大。

## 对比表

| 方法 | 描述 | 优点 | 局限 |
|---|---|---|---|
| DH 参数 | 连杆坐标系链式变换 | 经典、资料多 | 坐标系约定繁琐 |
| POE / 旋量 | 关节轴指数积 | 统一、适合李群 | 需理解李群基础 |
| 解析 IK | 闭式求解 | 快且精确 | 依赖特殊结构 |
| 数值 IK | 迭代优化 | 通用 | 需初值、可能局部最优 |
| 学习式 IK | 数据驱动 | 可学多解与偏好 | 精度与安全性需验证 |

## 面试追问链

- **Q：空间雅可比和体雅可比有什么区别？** → 前者在基座坐标系表达末端速度，后者在末端坐标系表达，两者通过位姿伴随变换关联。
- **Q：为什么近奇异时关节速度会爆炸？** → 某些任务方向对应很小的奇异值，伪逆会放大所需关节速度。
- **Q：阻尼最小二乘为什么能缓解奇异？** → 给 $JJ^\top$ 加 $\lambda^2 I$，避免除以接近零的奇异值。
- **Q：冗余机械臂如何利用零空间？** → 在满足末端任务的同时，用零空间投影优化避障、关节限位或能耗。
- **Q：POE 相比 DH 的优势？** → 关节轴统一表示，少依赖中间坐标系约定，便于几何直觉和优化。
- **Q：逆运动学解不存在怎么办？** → 检查可达性、放宽姿态约束、重规划基座位置或改用最优位姿近似。

## 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [ROS 2 Control 官方文档](https://control.ros.org/)
- [MoveIt 官方文档](https://moveit.picknik.ai/)

## 关联技能点

→ `coord`、`ro-lie`、`ro-diffgeo`、`kinematics`、`ro-dyn`、`path-planning`

