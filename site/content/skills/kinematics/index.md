+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "运动学"
skill_id = "kinematics"
level = "入门"
status = "learning"
date = "2026-12-13"
updated = "2026-12-14"
updated_at = "2026-12-14 00:15"
version = 8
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

<!-- course-full-migration:phyai:15-工业机器人控制课程-725d090e -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第三讲_机械臂运动学 (1)

工业机器人控制
宾夕法尼亚大学博士
刘 超 主讲人
——第二讲: 机械臂运动学(上)

1. 刚体在空间中运动
任务:抓娃娃
控制手爪:
初始状态
抓娃娃状态
如何描述手爪的状态?

1. 刚体在空间中运动
 手爪是刚体
 在正交坐标系里描述刚体的运动

1. 刚体在空间中运动
• 刚体
• 理想刚体(rigid body)是一种有限尺寸,可以忽略形变的固体。
[维基百科]

1. 刚体在空间中的运动 – 参考系
x
y
z a1
a2
a3
b3
b2
b1
参考系:为了确定物体的位置和描述物体运动而被选作参考的物体或物体系。
任何位置和姿态都是基于某个参考系 v
每一个参考系都可以找到三个线性不相关的基向量,参考系中的
任意向量都可以写成这三个基向量的线性组合

1. 刚体在空间中的运动
x
y
z a1
a2
a3
b3
b2
b1
a2
a1 a3
刚体变换或者刚体位移

1. 刚体在空间中的运动 – 刚体位移
g :刚体位移(变换)
g
p
q g(q)
g(p)
v
g∗(v)
g∗        作用在向量上
g的充要条件是什么?

1. 刚体在空间中的运动 – 刚体位移
长度不变
g
p
q g(q)
g(p)
v
g∗(v)

1. 刚体在空间中的运动 – 刚体位移
g
p
q g(q)
g(p)
v
g∗(v) w
g∗(w)
r
g(r)
向量叉乘不变
向量点乘?

1. 刚体在空间中的运动 – 刚体位移
g :刚体位移(变换)
g
p
q g(q)
g(p)
v
g∗(v)
g∗        作用在向量上
刚体上的任意两个点之间不能有相对运动?

2. 旋转矩阵
x
y
z
a1
a2
a3
a1
a2
a3
如何计算这个点的
新的位置?
旋转矩阵

2. 旋转矩阵
旋转矩阵三大用处:
1. 计算某个点在不同坐标系下的位置
2. 一个坐标系相对另一个坐标系的姿态
3. 计算在一个坐标系下旋转一个向量后得到的新向量

2. 旋转矩阵
a1
a2
a3 b3
b2
b1
p
?

2. 旋转矩阵

2. 旋转矩阵
a1
a2
a3
b3
b2
b1
θ
x
y
z
坐标系B相对坐标系A
绕x轴的旋转θ

2. 旋转矩阵
x
y
z
z′
x′
x
y
z
y′
x′
θ
θ

2. 旋转矩阵
x
y
z
v
绕x轴将向量v旋转θ
v′

2. 旋转矩阵 – 性质
所有的旋转矩阵组成一个群
任意两个旋转矩阵的乘积仍然是一个旋转矩阵
任意一个旋转矩阵的逆仍然是一个旋转矩阵

2. 旋转矩阵 – 连续旋转
绕动态自身坐标系旋转,右乘

2. 旋转矩阵 – 连续旋转
绕静态世界坐标系旋转,左乘

3. 刚体位移
a1
a2
a3
b3
b2
b1

3. 刚体位移 – 齐次变换

3. 刚体位移 – 连续齐次变换
规则同旋转矩阵
两种解释:
1. 从左到右,先平动再转动
2. 从右向左,先转动再平动
注意:相对不同的坐标系

3. 刚体位移 – 齐次变换的逆
依旧拆成平动加转动

4. 总结
Reference Motion Transformation

结语
感谢各位聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-033ee331 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第三讲_机械臂运动学和D-H参数_V (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第三讲: 机械臂运动学和D-H参数

1. 机械臂运动学模型
关节
手腕
底座
手爪
连杆

1. 机械臂运动学模型
关节
转动关节 (Revolute) 平动关节 (Prismatic)

1. 机械臂运动学模型
• 运动链 (Kinematic Chain)
两个以上的连杆通过关节联接而成的系统称为运动链。
• 闭式运动链
• 开式运动链

1. 机械臂运动学模型
• 构型空间
• 机器人的构型(configuration)是一个机器人所有点的位置。
• 机器人的所有可能构型称为机器人的构型空间(configuration space)。

1. 机械臂运动学模型
• 自由度 (Degree of Freedom)
机器人的自由度是描述机器人构型的最小实数坐标的个数。

1. 机械臂运动学模型
• 工作空间 (Workspace)
机器人的工作空间是指机器人末端执行器运动描述参考点所能
达到的空间点的集合 。

1. 机械臂运动学模型
• 关节坐标(Joint Coordinate)与任务坐标(Task Coordinate)
Task CoordinateJoint Coordinate
Forward Kinematics (FK)
Inverse Kinematics (IK)
运动学正解(FK)
运动学反解(IK)

1. 机械臂运动学模型
Articulated (RRR)

1. 机械臂运动学模型
SCARA (RRP)

2. Devanit-Hartenberg (D-H)
• Denavit 和Hartenberg在1955年提出一种通用的方法
• 描述任意运动链 (kinematic chain)
• 每个连杆上固定一个坐标系
• 定义四个参数
[J. Devavit, and R. S. Hartenberg, “A kinmatic notation for lower-pair mechanisms based on matrices,”
Journal of Applied Mechanics, pp. 215-221, June 1995]

2. Devanit-Hartenberg (D-H)
• 固定坐标系
• 第 个关节的关节变量是沿着或围绕着 的方向
• 与 垂直并且相交
• 规则:
平行于 由 指出
与 相交 垂直于由 和 构成的平面
与 不共面 与 正交

2. Devanit-Hartenberg (D-H)
• 四个参数

2. Devanit-Hartenberg (D-H)
• D-H 变换 (从坐标系 到坐标系 )
从底座(连杆0)到任意一个固定在连杆上坐标系的变换都可以计算

2. Devanit-Hartenberg (D-H)
• 例子

3. 机械臂逆运动学
Task CoordinateJoint Coordinate
Forward Kinematics (FK)
Inverse Kinematics (IK)
姿态
(Orientation)
位置
(Position)

3. 机械臂逆运动学
太复杂
未必有解
未必是唯一解

3. 机械臂逆运动学
• 6DoF工业机器人一般有手腕
• 手腕一般包含三个关节,这三个关节
的轴相交于一点
• 运动学拆解(Kinematic decoupling)
• Inverse position
• Inverse orientation
(Orientation) (Position)

3. 机械臂逆运动学
期望的位置 期望的姿态
Position

3. 机械臂逆运动学
期望的姿态
Orientation

3. 机械臂逆运动学
Inverse Position

3. 机械臂逆运动学
Inverse Position
求解关节变量qi,把机械臂投影到由xi−1和 yi−1构成的平面上

3. 机械臂逆运动学
Inverse Orientation
绕动态自身坐标系旋转三次
欧拉角

3. 机械臂逆运动学
Inverse Orientation
欧拉角

3. 总结
Kinematics DH Parameter

结语
感谢各位聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-e5c291ca -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第四讲_More机械臂运动学 (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第四讲:More 刚体运动

1. 刚体运动 – 复习
长度不变
g
p
q g(q)
g(p)
v
g∗(v)

1. 刚体运动 – 复习
向量叉乘
不变
g
p
q g(q)
g(p)
v
g∗(v)w
g∗(w)
r
g(r)

1. 刚体运动 – 复习
g

1. 刚体运动 – 复习
所有的旋转矩阵组成一个群
Special Orthogonal

1. 刚体运动 – 群 (Group)
G is a set, ∘ is a binary operation
1. Closure (封闭性): ∀g1, g2 ∈ G, g1 ∘ g2 ∈ G
2. Identity (单位元): There exists an identity element, e, such that g ∘ e =
g ∀g ∈ G
3. Inverse (逆元): For each g ∈ G, these exists a (unique) inverse, g−1 ∈ G,
such that g ∘ g−1 = g−1 ∘ g = e
4. Associativity (结合律): ∀g1, g2, g3 ∈ G, (g1∘ g2) ∘ g3 = g1 ∘ (g2∘ g3)
SO 3 rotation group of R3

恒定单位角速度旋转
把t看成θ个单位时间
skew-symmetric
1. 刚体运动 – Exponential Coordinate for Rotation

skew-symmetric
Rodrigues’Formula (罗德里格公式)
1. 刚体运动 – Exponential Coordinate for Rotation

绕单位向量ω旋转θ旋转矩阵
1. 刚体运动 – Exponential Coordinate for Rotation

Axis/Angle Representation
1. 刚体运动 – Exponential Coordinate for Rotation

a1
a2
a3
b3
b2
b1
Special Euclidean Group
1. 刚体运动 – 刚体位移
“×” product, e.g.

Point Vector
1. 刚体运动 – 刚体位移

1. 刚体运动 – Exponential Coordinate for Rigid Motion

1. 刚体运动 – Exponential Coordinate for Rigid Motion

twist
twist coordinate
1. 刚体运动 – Exponential Coordinate for Rigid Motion

1. 刚体运动 – Exponential Coordinate for Rigid Motion
Exponential map from se(3) to SE(3)

2. 刚体运动 – 机械臂运动学

2. 刚体运动 – 机械臂运动学
转动关节 平动关节
ωi unit vector in the direction of the twist axis
qi any point on the axis
vi unit vector pointing in the direction
of translation

2. 刚体运动 – 机械臂运动学
Joint space

2. 刚体运动 – 机械臂运动学

3. 总结
Kinematics
Motion Transformation

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-95bf260b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第五讲 速度运动学(上) (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第五讲:速度运动学(上)

1.广义坐标和广义速度 (Generalized Coordinates and Speeds)
p1
p2
p3
l12
l13
l23
自由度:6
广义坐标是用来描述系统位形所需要的独
立参数,或者最少参数。
3个平动 3个转动

1. 广义坐标和广义速度 (Generalized Coordinates and Speeds)
广义坐标是用来描述系统位形所需要的独
立参数,或者最少参数。
广义坐标的个数是3
广义坐标的选择是不唯一的

1. 广义坐标和广义速度 (Generalized Coordinates and Speeds)
广义坐标
广义速度可以是广义坐标的一阶导数
或者
广义坐标的一阶导数的线性变换
非奇异

1. 广义坐标和广义速度 (Generalized Coordinates and Speeds)
广义速度
广义坐标

1. 广义坐标和广义速度 (Generalized Coordinates and Speeds)
Task CoordinateJoint Coordinate
Forward Kinematics (FK)
Inverse Kinematics (IK)
关节的速度如何影响手爪的速度?

2. 雅各比矩阵 (Jacobian)
雅各比矩阵 (Jacobian):
• 规划光滑轨迹
• 奇异形位
• 力和力矩转换
• ......
关节的速度如何影响手爪的速度?
Jacobian

2. 雅各比矩阵 (Jacobian)
关节的变化如何影响末端执行器的速度
一个机械臂可以有若干个关节,但是末端执行器的速度至多只能是6维的
雅各比矩阵:
位置 姿态

2. 雅各比矩阵 (Jacobian) – Position Jacobian

2. 雅各比矩阵 (Jacobian) – Position Jacobian
正运动学

2. 雅各比矩阵 (Jacobian) – Position Jacobian
平动关节

2. 雅各比矩阵 (Jacobian) – Position Jacobian
转动关节

2. 雅各比矩阵 (Jacobian) – Position Jacobian
平动关节 转动关节
Position Jacobian

2. 雅各比矩阵 (Jacobian) – Orientation Jacobian
ωi,j k angular velocity of frame j with respect
to frame i expressed in frame k

2. 雅各比矩阵 (Jacobian) – Orientation Jacobian

2. 雅各比矩阵 (Jacobian)

3. 奇异形位 (Singularity)
Singularity Configuration:
• Certain directions of motion may be unattainable
• Bounded end-effector velocities may correspond to unbounded joint velocities
• Bounded end-effector forces and torques may correspond to unbounded joint torques
• Usually boundary of the workspace
• No solution or infinite number of solutions to inverse kinematics

3. 奇异形位 (Singularity)
For a 6 DOF manipulator with a spherical wrist, we can decouple singularity

3. 奇异形位 (Singularity)
For a 6 DOF manipulator with a spherical wrist, we can decouple singularity
o3 = o4 = o5 手腕的轴相交于一点

3. 奇异形位 (Singularity)
For a 6 DOF manipulator with a spherical wrist, we can decouple singularity
arm wrist

3. 奇异形位 (Singularity) – Wrist Singularity
任意两根轴平行导致奇异形位
z3与z5重合
θ5 = 0, π

3. 奇异形位 (Singularity) – Arm Singularity
手腕中心是否在singularity状态

4. 总结
Kinematics

感谢聆听
Thanks for Listening

<!-- course-full-migration:phyai:15-工业机器人控制课程-53e3dc1b -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 15-工业机器人控制课程 · 第六讲_速度运动学(下) (1)

工业机器人控制
宾夕法尼亚大学博士生
刘 超主讲人
——第六讲:速度运动学(下)

1. 复习 – 雅各比矩阵

1. 复习 – 奇异形位
Singularity Configuration:
• Certain directions of motion may be unattainable
• Bounded end-effector velocities may correspond to unbounded joint velocities
• Bounded end-effector forces and torques may correspond to unbounded joint torques
• Usually boundary of the workspace
• No solution or infinite number of solutions to inverse kinematics

2. 雅各比矩阵的逆

2. 雅各比矩阵的逆
ξ 在 J 列空间 (range)
右逆
right pseudoinverse

2. 雅各比矩阵的逆
J ∈ Rm×n, if m < n and rank J = m, then (JJT)−1 exists.
Bounded end-effector velocities
may correspond to unbounded
joint velocities

2. 雅各比矩阵的逆
无穷组解模长最小

3. 可操作性 (Manipulability)
椭球
x
y

3. 可操作性 (Manipulability) – Manipulability Measure by Yoshikawa
Singular Value Decomposition

3. 可操作性 (Manipulability) – Manipulability Measure by Yoshikawa
Singular Value Decomposition (SVD)
正交矩阵
• σi singular value
• σ1 ≥ σ2 ≥ ⋯ ≥ σm
• σi = λi λi是 JJT 对应的特征值

3. 可操作性 (Manipulability) – Manipulability Measure by Yoshikawa
m = n
主轴长度 σi
主轴方向 ui

3. 可操作性 (Manipulability) – Manipulability Measure by Yoshikawa

3. 可操作性 (Manipulability) – Manipulability Measure by Yoshikawa

4. 虚功原理 – 虚位移 (Virtual Displacement)
在虚拟的无限短的时间内发生的位移

4. 虚功原理 – 虚功 (Virtual Work)
实功
虚位移
实位移
虚功

4. 虚功原理 – 达朗贝尔原理
Static equilibrium

4. 虚功原理 – 达朗贝尔原理
F
τ1
τ2

4. 虚功原理
Bounded end-effector forces and torques may
correspond to unbounded joint torques

4. 虚功原理 – 达朗贝尔原理
F
τ1
τ2

4. 虚功原理 – 可操作性
Velocity Ellipsoid
Force Ellipsoid

4. 虚功原理 – 可操作性
Force Ellipsoid
Velocity Ellipsoid
• (JJT)−1和(JJT)有相同的特征向量
• 特征值是倒数关系 λi f = 1/λi v
• Velocity ellipsoid 的最短主轴是 force
ellipsoid 的最长主轴
• Velocity ellipsoid 的最长主轴是 force
ellipsoid 的最短主轴

4. 虚功原理 – 可操作性
Force/Velocity Duality
• 沿速度最小的方向上可以施加最大的力
• 沿可以施加力最小的方向上可以达到最
大的速度
Force Ellipsoid
Velocity Ellipsoid

5. 一阶运动学轨迹规划
微分方程
对于给定的末端执行器的位置轨迹,不通过
运动学逆解来计算关节变量的轨迹,而是通
过求解一阶运动学方程来计算每时刻对应的
关节变量从而计算出关节变量的轨迹。

5. 一阶运动学轨迹规划

5. 一阶运动学轨迹规划
• 已知 y(x, t) 和 x(0)
• 求 x t 使得 y 沿着轨迹 y(x, t)
• y = f x → x = f−1(y) → x(t)
• ሶy = g ሶx → ሶx = g−1( ሶy) → x(t)

5. 一阶运动学轨迹规划
• 运动学逆解很复杂
• 保证关节连续变化
• 数值解方法很方便
• Matlab ode45
• Python SciPy
• C++ ODEINT
• 奇异形位

6. 总结
Jacobian
Manipulability
Virtual Work
Trajectory

感谢聆听
Thanks for Listening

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
