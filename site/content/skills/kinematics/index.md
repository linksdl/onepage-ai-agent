+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "运动学"
skill_id = "kinematics"
level = "入门"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 3
description = "机器人运动学：正/逆运动学、坐标变换、URDF 建模、雅可比矩阵、奇异性与数值 IK。"
math = false
+++

# 运动学

> **等级**：入门 ｜ **子领域**：机器人数学 ｜ **技能 ID**：`kinematics`

## 技能概述

运动学研究机器人“如何动”，但不关心力和力矩。核心是建立关节变量与末端位姿之间的映射：正运动学从关节角算末端位姿，逆运动学从目标位姿反求关节角。雅可比矩阵把关节速度映射到末端速度，是控制器、奇异性分析和轨迹优化的基础。

主线是：**坐标系与变换 → URDF 链 → 正运动学 → 逆运动学 → 雅可比与奇异性**。

```mermaid
flowchart TD
    J[关节变量 q] --> FK[正运动学 FK]
    FK --> T[末端位姿 T]
    TGOAL[目标位姿 T*] --> IK[逆运动学 IK]
    IK --> Q[关节目标 q*]
    J --> JAC[雅可比 J(q)]
    JAC --> V[末端速度 v]
```

## 坐标变换

机器人位姿通常用齐次变换矩阵表示：

`T = [R  p; 0 0 0 1]`

- `R`：旋转矩阵，描述朝向；
- `p`：平移向量，描述位置；
- 多个坐标系串联通过矩阵乘法组合。

常见约定：

- 世界系 world / map；
- 机器人基座 base；
- 连杆 link；
- 工具末端 tool / end-effector；
- 相机 optical frame。

坐标顺序写错是机器人开发中最常见的错误之一。必须明确 `T_AB` 表示“从 B 到 A”还是“从 A 到 B”。

## 正运动学 FK

给定关节角和连杆参数，依次计算连杆变换：

`T_0^n = T_0^1 · T_1^2 · ... · T_{n-1}^n`

串联机器人可用 DH 参数或现代 URDF 树描述。URDF 包含：

- link：刚体及视觉/碰撞几何；
- joint：父子 link 的约束（revolute/continuous/prismatic/fixed）；
- axis、origin、limit、dynamics、calibration 等参数；
- 树结构可包含多分支，如人形机器人左右臂和腿。

FK 是确定性的，是仿真、可视化和控制的基础。

## 逆运动学 IK

IK 求 `q` 使末端位姿接近目标 `T*`。方法：

| 方法 | 思路 | 优点 | 局限 |
| --- | --- | --- | --- |
| 解析解 | 利用几何结构推导公式 | 快、精确 | 只适合特殊结构 |
| 数值迭代 | 最小化位姿误差 | 通用 | 依赖初值、可能局部解 |
| 雅可比伪逆 | `Δq = J⁺Δx` | 实时性好 | 近奇异不稳定 |
| 阻尼最小二乘 | `(JᵀJ + λI)⁻¹Jᵀ` | 更稳 | 牺牲精度 |
| 优化式 IK | 加关节限位/避碰约束 | 可处理复杂约束 | 计算成本高 |

自由度不足时无法达到任意 6D 位姿；自由度冗余时存在无穷多解，需要 secondary objective，如最小关节变化、避碰或关节中心化。

## 雅可比矩阵

雅可比描述关节速度到末端速度：

`v = J(q) q̇`

- 前 3 行：线速度；
- 后 3 行：角速度；
- 行对应任务空间维度，列对应关节。

用途：

1. IK 迭代；
2. 速度控制；
3. 奇异性分析；
4. 力域对偶：`τ = Jᵀ F`；
5. 冗余度分解：`q̇ = J⁺v + (I - J⁺J)q̇_null`。

## 奇异性

奇异位形是雅可比秩下降的状态，末端某些方向无法运动或关节速度趋于无穷。典型例子：

- 机械臂完全伸直；
- 两轴共线；
- 腕部轴对齐；
- 关节接近限位导致有效自由度下降。

处理策略：

- 可操作度指标监控；
- 阻尼伪逆（DLS）；
- 任务重构或避奇异路径；
- 冗余机器人利用零空间避开奇异；
- 规划阶段加入姿态约束。

## 工程要点

- URDF 必须与真机关节方向、origin 和限位一致；
- 用可视化工具检查 TF 树，避免“位姿看着对但坐标系错”；
- IK 结果必须做关节限位、速度/加速度和碰撞检查；
- 目标位姿超出工作空间时应明确失败，而不是让优化产生畸形解；
- 对腕部/末端工具更换要更新 TCP 与质量参数；
- 与动力学和控制衔接时，运动学可行不代表动力学可行。

## 面试追问链

1. **Q**：正运动学和逆运动学有什么区别？
   **A**：FK 从关节变量求末端位姿，通常唯一且直接；IK 从目标位姿求关节变量，可能无解、多解或需迭代，需处理限位、奇异和冗余。

2. **Q**：齐次变换矩阵为什么用 4×4？
   **A**：它把旋转和平移统一到一个矩阵，使坐标系串联可通过乘法表达，点变换也可用同一个线性形式处理。

3. **Q**：雅可比矩阵有什么物理意义？
   **A**：它描述关节空间的微小变化如何映射到末端速度；转置还把末端力映射为关节力矩，是控制和分析的核心工具。

4. **Q**：什么是奇异位形，为什么要避免？
   **A**：雅可比秩下降导致某些末端方向不可控，伪逆 IK 会产生巨大关节速度。需通过监控可操作度、阻尼和路径规划避免。

5. **Q**：冗余机械臂 IK 怎么选解？
   **A**：在满足末端目标的基础上用零空间优化次要目标，如避碰、避关节限位、最小能量或保持姿态自然。

## 推荐学习资源

- [Modern Robotics 教材](https://modernrobotics.northwestern.edu/)
- [ROS2 URDF 文档](https://docs.ros.org/en/rolling/Tutorials/Intermediate/URDF.html)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Kinematics and Dynamics of Machinery](https://www.mitpress.mit.edu/)
- [Drake 官方文档](https://drake.mit.edu/)

## 关联技能点

→ `coord`、`geo-compute`、`grasp-6dof`、`hri-safety`、`ilqr`、`rt-loop`

<!-- merge:kinematics -->

## 并入：运动学（POE/雅可比）

### 技能概述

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

### 核心机制

#### 1. 指数积正运动学

对每个关节定义 6 维旋量 $S_i=(v_i,\omega_i)$，则：
$$
T(q)=e^{[S_1]\theta_1}e^{[S_2]\theta_2}\cdots e^{[S_n]\theta_n}M
$$

其中 $M$ 是零位形末端位姿。优点是无需为每个连杆单独建立 DH 坐标，旋转/移动关节形式统一，且适合李群优化。

#### 2. 雅可比

空间雅可比 $J_s$ 把关节速度映射到空间速度：
$$
V_s=J_s(q)\dot q
$$

体雅可比 $J_b$ 映射到末端坐标系速度，二者通过伴随变换相关：
$$
J_s=\mathrm{Ad}_{T}J_b
$$

#### 3. 逆运动学

数值解常用阻尼最小二乘：
$$
\Delta q=J^\top(JJ^\top+\lambda^2 I)^{-1}e
$$

其中 $e=\log(T_{\mathrm{target}}^{-1}T(q))$ 是位姿误差的李代数表示。$\lambda$ 越大越稳，但收敛变慢。

#### 4. 奇异性与可操作度

当 $J$ 秩下降时，机器人失去某些瞬时运动方向。可操作度：
$$
w(q)=\sqrt{\det(JJ^\top)}
$$

条件数越大，速度放大越严重。近奇异区域需要用阻尼、任务优先级或重新规划姿态规避。

### 代码骨架：阻尼最小二乘 IK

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

### 对比表

| 方法 | 描述 | 优点 | 局限 |
|---|---|---|---|
| DH 参数 | 连杆坐标系链式变换 | 经典、资料多 | 坐标系约定繁琐 |
| POE / 旋量 | 关节轴指数积 | 统一、适合李群 | 需理解李群基础 |
| 解析 IK | 闭式求解 | 快且精确 | 依赖特殊结构 |
| 数值 IK | 迭代优化 | 通用 | 需初值、可能局部最优 |
| 学习式 IK | 数据驱动 | 可学多解与偏好 | 精度与安全性需验证 |

### 面试追问链

- **Q：空间雅可比和体雅可比有什么区别？** → 前者在基座坐标系表达末端速度，后者在末端坐标系表达，两者通过位姿伴随变换关联。
- **Q：为什么近奇异时关节速度会爆炸？** → 某些任务方向对应很小的奇异值，伪逆会放大所需关节速度。
- **Q：阻尼最小二乘为什么能缓解奇异？** → 给 $JJ^\top$ 加 $\lambda^2 I$，避免除以接近零的奇异值。
- **Q：冗余机械臂如何利用零空间？** → 在满足末端任务的同时，用零空间投影优化避障、关节限位或能耗。
- **Q：POE 相比 DH 的优势？** → 关节轴统一表示，少依赖中间坐标系约定，便于几何直觉和优化。
- **Q：逆运动学解不存在怎么办？** → 检查可达性、放宽姿态约束、重规划基座位置或改用最优位姿近似。

### 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [ROS 2 Control 官方文档](https://control.ros.org/)
- [MoveIt 官方文档](https://moveit.picknik.ai/)

### 关联技能点

→ `coord`、`ad-geo`、`ad-geo`、`kinematics`、`ro-dyn`、`path-planning`
