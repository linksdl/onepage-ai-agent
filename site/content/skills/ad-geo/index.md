+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "三维几何与李群李代数"
skill_id = "ad-geo"
level = "基础"
status = "learning"
date = "2026-12-13"
updated = "2026-12-13"
updated_at = "2026-12-13 22:32"
version = 4
description = "三维几何与旋转表示：SO(3)/SE(3)、欧拉角与四元数、李代数扰动模型、坐标变换链，含公式、对比表、代码与面试追问链。"
math = true
+++

# 三维几何与旋转表示

> **等级**：基础 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ad-geo`

## 技能概述

自动驾驶与机器人里，所有"位姿"都活在三维刚体运动的世界里：车/机器人在世界坐标系下有一个旋转 + 平移（位姿 $T\in SE(3)$），不同传感器（IMU/相机/LiDAR）各有自己的坐标系，需要靠**变换链**串起来。旋转的表示方式（矩阵/欧拉角/四元数/轴角/李代数）各有坑——选错会在插值、优化、求导时出问题。

主线：**旋转的几种表示 → 为什么四元数/李代数 → 位姿变换链 → 李代数扰动与优化**。

```mermaid
flowchart TD
    A[旋转表示] --> A1[旋转矩阵 R∈SO3<br/>9参数 正交行列式1]
    A --> A2[欧拉角 roll/pitch/yaw<br/>3参数 有万向锁]
    A --> A3[四元数 q w,x,y,z<br/>4参数 无奇异 易插值]
    A --> A4[轴角/旋转向量<br/>3参数 李代数so3]
    A1 & A2 & A3 & A4 --> B[位姿 T∈SE3 = R,t]
    B --> C[变换链<br/>T_world_imu·T_imu_cam·...]
    C --> D[优化: 李代数扰动 δ<br/>左/右乘展开]
    D --> E[SLAM/位姿图/标定]
```

## 旋转的表示

**旋转矩阵** $R\in SO(3)$：正交且 $\det R=1$，作用 $\mathbf{x}'=R\mathbf{x}$。无奇异、组合方便（矩阵乘），但 9 个参数有 6 个约束，优化时不能直接加增量（会脱离流形）。

**欧拉角**（roll/pitch/yaw，绕 x/y/z）：直观、3 参数，但有**万向锁（gimbal lock）**——pitch=±90° 时两轴重合丢失自由度，且不同旋转顺序结果不同。适合人机交互显示，不适合计算。

**四元数** $\mathbf{q}=(w,x,y,z)$：4 参数单位四元数表示旋转，无奇异、计算高效、可球面线性插值（slerp），是游戏/机器人内部存旋转的首选。单位约束 $\|q\|=1$，$q$ 与 $-q$ 表示同一旋转。

**轴角 / 旋转向量**：一个单位轴 $\mathbf{n}$ + 角度 $\theta$，等价于三维向量 $\boldsymbol\omega=\theta\mathbf{n}\in\mathfrak{so}(3)$，就是李代数表示，优化时最自然。

| 表示 | 参数 | 奇异 | 插值 | 用途 |
| --- | --- | --- | --- | --- |
| 旋转矩阵 | 9 | 无 | 不便 | 坐标变换计算 |
| 欧拉角 | 3 | 万向锁 | 差 | 显示/交互 |
| 四元数 | 4 | 无 | slerp 优 | 存储/插值 |
| 李代数 so(3) | 3 | 无 | — | 优化/扰动 |

## 四元数与旋转矩阵换算

四元数 $q=(w,\mathbf{v})$ 转旋转矩阵：
$$R(q)=\begin{bmatrix}1-2(y^2+z^2)&2(xy-wz)&2(xz+wy)\\ 2(xy+wz)&1-2(x^2+z^2)&2(yz-wx)\\ 2(xz-wy)&2(yz+wx)&1-2(x^2+y^2)\end{bmatrix}$$
四元数乘法 $q_1\otimes q_2$ 表示旋转的复合（顺序不可交换）。旋转向量经**罗德里格斯公式**转矩阵：$R=\cos\theta\,I+(1-\cos\theta)\mathbf{n}\mathbf{n}^\top+\sin\theta\,[\mathbf{n}]_\times$。

## SE(3) 与变换链

位姿 $T=\begin{bmatrix}R&\mathbf{t}\\0&1\end{bmatrix}\in SE(3)$ 同时表达旋转和平移，作用 $\mathbf{x}'=R\mathbf{x}+\mathbf{t}$。传感器外参就是两个坐标系间的固定 $T$。把链条从世界系一路乘到传感器系：
$$T_{W\leftarrow C}=T_{W\leftarrow B}\cdot T_{B\leftarrow \mathrm{IMU}}\cdot T_{\mathrm{IMU}\leftarrow C}$$
（$B$ 为车体/机体）。注意矩阵乘顺序：**从目标系到源系左乘**，写反了结果全错。位姿求逆 $T^{-1}=[R^\top,\,-R^\top\mathbf{t}]$。

## 李代数与扰动模型

$SO(3)/SE(3)$ 是李群，其切空间（李代数）$\mathfrak{so}(3)/\mathfrak{se}(3)$ 用三维/六维向量参数化，通过指数映射 $\exp(\cdot)$ 把扰动映回群上。优化位姿时不能对旋转矩阵直接加增量（破坏正交性），正确做法是用**左扰动或右扰动**：
$$R'\approx\exp([\delta\boldsymbol\phi]_\times)\,R \quad(\text{左扰动}),\qquad R'\approx R\,\exp([\delta\boldsymbol\phi]_\times)\ (\text{右扰动})$$
其中 $[\cdot]_\times$ 是反对称矩阵（hat 算子），$\delta\boldsymbol\phi$ 是 3 维小扰动。这样雅可比在单位元附近求导，是 VIO/SLAM 后端优化（`slam`/`kalman`）的数学基础。BCH 公式近似处理两个指数映射的复合。

## 代码

```python
import numpy as np
from scipy.spatial.transform import Rotation as R

# 四元数(w,x,y,z) → 旋转矩阵；欧拉角 → 四元数
q = R.from_euler("zyx", [30, 0, 0], degrees=True).as_quat()  # scipy 顺序 x,y,z,w
Rm = R.from_quat(q).as_matrix()
print(Rm.shape)   # (3,3)

# SE(3) 位姿与变换链
def make_T(Rm, t):
    T = np.eye(4); T[:3,:3] = Rm; T[:3,3] = t; return T

T_WB = make_T(np.eye(3), [1., 2., 0.])          # 世界←车体
T_BI = make_T(R.from_euler("z", 90, degrees=True).as_matrix(), [0.1, 0, 0])
T_WI = T_WB @ T_BI                               # 世界←IMU（左乘链）
print(T_WI[:3, :3])

# 李代数扰动（小角度近似）
def hat(w):
    x,y,z = w
    return np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
dR = np.eye(3) + hat([0.01, 0, 0])               # 左扰动一阶近似
```

## 面试追问链

- **Q：为什么机器人内部用四元数而不用欧拉角？** → 欧拉角有万向锁、顺序敏感；四元数无奇异、易插值、计算高效。
- **Q：四元数 q 和 -q 是什么关系？** → 表示同一旋转，做插值/比较时要统一符号（点积为负则取反）。
- **Q：为什么优化位姿不能对旋转矩阵直接加增量？** → 会破坏正交约束脱离 SO(3)，应使用李代数扰动经指数映射更新。
- **Q：变换链矩阵乘顺序怎么确定？** → 从目标系到源系依次左乘，$T_{A\leftarrow C}=T_{A\leftarrow B}T_{B\leftarrow C}$。
- **Q：SO(3) 和 SE(3) 区别？** → SO(3) 只含旋转（3 自由度），SE(3) 含旋转+平移（6 自由度）。
- **Q：罗德里格斯公式做什么？** → 把轴角（旋转向量）转成旋转矩阵的闭式公式。
- **Q：什么是万向锁？** → 欧拉角某轴转到 ±90° 时另两轴重合丢失一个自由度，插值/求导出问题。
- **Q：左扰动和右扰动区别？** → 扰动乘在旋转的左边/右边，对应在世界系/机体系下的微小旋转，雅可比形式不同。

## 推荐学习资源

- [ETH 视觉几何课程（SLAM 数学基础）](https://ethz.ch/en.html)
- [Scipy Spatial Transform 文档](https://docs.scipy.org/doc/scipy/reference/spatial.transform.html)
- [Lie Groups for Computer Vision（Barfoot）](http://asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf)

## 关联技能点

→ `slam`、`sensors`、`pose-6d`、`ad-localization`

<!-- audit-merge:ro-lie -->

## 李群与李代数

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
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Sophus 库文档](https://github.com/strasdat/Sophus)

## 关联技能点

→ `math-linear`、`coord`、`ad-geo`、`kinematics`、`slam`、`kinematics`

<!-- merge:ad-geo -->

## 并入：微分几何

### 技能概述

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

### 核心概念

#### 1. 流形与坐标卡

$n$ 维流形 $M$ 在每点附近看起来像 $\mathbb{R}^n$。坐标卡是局部映射：
$$
\phi:U\subset M\to\mathbb{R}^n
$$
机器人中的典型例子：
- $SO(3)$：3 维旋转流形，不能用 3 个全局无奇异参数完美表示。
- $SE(3)$：6 维刚体位姿流形，局部可用平移向量加旋转向量参数化。
- 机械臂构型空间：关节角张成的环面 $\mathbb{T}^n$。

#### 2. 切空间与切丛

点 $q$ 处的切空间 $T_qM$ 存放"在该点合法的速度"。构型空间中 $\dot q$ 是切向量；位姿流形上角速度/空间速度是切向量。所有点的切空间组成切丛 $TM$。

映射 $F:M\to N$ 的微分：
$$
dF_q:T_qM\to T_{F(q)}N
$$
在坐标下就是雅可比矩阵：
$$
J=\frac{\partial F}{\partial q}
$$

#### 3. 黎曼度量

黎曼度量 $g_q(\cdot,\cdot)$ 定义切向量的内积，从而定义长度、角度与测地距离。机器人动力学中，质量矩阵 $M(q)$ 可视为构型空间上的 Riemannian metric：
$$
T=\frac{1}{2}\dot q^\top M(q)\dot q
$$

#### 4. 完整与非完整约束

- **完整约束**只依赖位置：$f(q)=0$，可把构型空间降到子流形，例如闭链机构。
- **非完整约束**依赖速度且不可积：$A(q)\dot q=0$，例如轮式车横向无侧滑。
- Frobenius 条件与李括号判别：若约束分布不对合，则系统可能通过机动达到更高维构型。

### 代码骨架：切向量与约束投影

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

### 对比表

| 概念 | 数学对象 | 机器人含义 |
|---|---|---|
| 流形 | 局部欧氏的拓扑空间 | 合法构型集合 |
| 坐标卡 | $M\to\mathbb{R}^n$ 的局部映射 | 姿态参数化方式 |
| 切空间 | $T_qM$ | 瞬时速度空间 |
| 微分映射 | $dF_q$ | 雅可比/速度映射 |
| 黎曼度量 | $g_q$ | 惯性矩阵/能量度量 |
| 非完整约束 | 速度分布 | 无侧滑、滚动约束 |

### 面试追问链

- **Q：为什么旋转不能用三个数全局表示？** → $SO(3)$ 拓扑上不同于 $\mathbb{R}^3$，任何三参数表示都会出现奇异或覆盖歧义。
- **Q：雅可比在微分几何里是什么？** → 是映射微分 $dF_q$ 在具体坐标下的矩阵表示。
- **Q：质量矩阵为什么算度量？** → 它给切向量定义内积 $\dot q^\top M(q)\dot q$，对应动能。
- **Q：完整和非完整约束怎么区分？** → 能否只写成 $f(q)=0$；若必须依赖 $\dot q$ 且不可积，就是非完整约束。
- **Q：非完整约束为什么影响可达性？** → 瞬时速度受限，但通过李括号方向多次机动仍可能产生净位移。
- **Q：微分几何对控制有什么用？** → 它让状态更新、速度映射和优化自然落在正确流形上，减少坐标奇异和约束违反。

### 推荐学习资源

- [Modern Robotics: Mechanics, Planning, and Control](http://modernrobotics.us/)
- [Peter Corke Robotics Toolbox](https://petercorke.com/toolboxes/robotics-toolbox/)
- [Featherstone: Rigid Body Dynamics Algorithms](https://royfeatherstone.org/spatial/index.html)
- [MIT OpenCourseWare: Differential Geometry 相关课程](https://ocw.mit.edu/)

### 关联技能点

→ `math-linear`、`math-calc`、`coord`、`ad-geo`、`kinematics`、`ro-dyn`
