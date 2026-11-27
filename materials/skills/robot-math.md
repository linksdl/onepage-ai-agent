---
title: "机器人数学基础（李群/微分几何/动力学）"
description: "李群李代数与旋量理论的现代框架，结合微分几何、经典动力学与控制论，构成从运动规划到力控制的全栈理论基础。"
skill_id: "robot-math"
level: "基础"
status: "learning"
draft: false
---

机器人学研究机械系统在物理空间中的运动、力与控制。其数学体系以李群李代数和旋量理论为现代框架，结合经典动力学与控制论，构成了从运动规划到力控制的全栈理论基础。本文档系统覆盖机器人学的核心数学工具。

## 一、李群与李代数

李群/李代数是现代机器人学的标准数学语言——相比 DH 参数等传统方法，旋量/李群框架提供了全局无奇异、坐标无关的运动学建模。

### 核心知识点

- SO(3) 旋转群：$$SO(3) = \{R \in \mathbb{R}^{3\times3} \mid R^TR = I,\ \det(R) = 1\}$$，旋转矩阵的几何含义，群运算（旋转的复合）
- SE(3) 刚体运动群：$$SE(3) = \left\{\begin{pmatrix} R & t \\ 0 & 1 \end{pmatrix} \,\middle|\, R \in SO(3),\ t \in \mathbb{R}^3\right\}$$，齐次变换矩阵，刚体运动的统一表示
- 李代数 $\mathfrak{so}(3)$：反对称矩阵空间，hat 算子 $(\cdot)^\wedge: \mathbb{R}^3 \to \mathfrak{so}(3)$，vee 算子 $(\cdot)^\vee: \mathfrak{so}(3) \to \mathbb{R}^3$，李括号 $[\omega_1, \omega_2] = \omega_1 \times \omega_2$
- 李代数 $\mathfrak{se}(3)$：六维 twist $\xi = (\omega, v) \in \mathbb{R}^6$，hat 算子 $\xi^\wedge = \begin{pmatrix} \omega^\wedge & v \\ 0 & 0 \end{pmatrix}$
- 指数映射：$$\exp(\omega^\wedge \theta) = I + \sin\theta \cdot \omega^\wedge + (1-\cos\theta)(\omega^\wedge)^2$$（Rodrigues 公式），SE(3) 上的指数映射
- 对数映射：从旋转矩阵提取旋转轴和角度 $\log: SO(3) \to \mathfrak{so}(3)$，$$\theta = \arccos\!\left(\frac{\mathrm{tr}(R)-1}{2}\right)$$
- 伴随表示：$$\mathrm{Ad}_T \xi = \begin{pmatrix} R & 0 \\ t^\wedge R & R \end{pmatrix}\begin{pmatrix} \omega \\ v \end{pmatrix}$$，用于不同坐标系间的 twist 变换

### 参考资源

- 《Modern Robotics》（Lynch & Park）第 3 章 — 刚体运动的李群描述，modernrobotics.nu 免费 PDF
- 《A Mathematical Introduction to Robotic Manipulation》（Murray, Li, Sastry）— cds.caltech.edu/~murray/mlswiki 免费
- 《State Estimation for Robotics》（Barfoot）第 7-8 章 — SO(3)/SE(3) 在状态估计中的应用
- 视觉 SLAM 十四讲（高翔）第 3-4 章 — 李群李代数入门最佳中文材料

### 验收自测

1. 给定旋转矩阵 $R$，用对数映射提取旋转轴和角度，并验证 Rodrigues 公式
2. 推导 SE(3) 伴随表示 $\mathrm{Ad}_T$，解释为什么 $T_1 \exp(\xi^\wedge) T_1^{-1} = \exp((\mathrm{Ad}_{T_1}\xi)^\wedge)$
3. 用李代数扰动模型推导 $\frac{\partial \log(T^{-1}T')^\vee}{\partial \delta\xi}$，解释其在位姿图优化中的作用

## 二、微分几何基础

机器人的位形空间（Configuration Space）本身就是一个流形，运动规划实质上是流形上的路径搜索。

### 核心知识点

- 流形（Manifold）：拓扑流形、微分流形的定义，局部坐标卡（Chart）与图册（Atlas），$S^2$、$SO(3)$、$SE(3)$ 作为流形的例子
- 切空间与切丛：点 $p$ 处的切空间 $T_pM$，切向量作为曲线的等价类，切丛 $TM = \bigcup_{p\in M} T_pM$，$SO(3)$ 的切空间与反对称矩阵
- 微分映射：光滑映射 $f: M \to N$ 的切映射（Pushforward）$f_*: T_pM \to T_{f(p)}N$，Jacobian 的流形推广
- 向量场与流：光滑向量场，积分曲线，流 $\phi_t: M \to M$，指数映射作为流的特例
- 黎曼度量：度量张量 $g$，弧长与测地线，$SO(3)$ 上的双不变度量 $$d(R_1, R_2) = \|\log(R_1^T R_2)^\vee\|$$
- 约束流形：完整约束（Holonomic）与非完整约束（Nonholonomic），约束流形的切空间，Pfaffian 约束 $A(q)\dot{q} = 0$

### 参考资源

- 《Modern Robotics》第 2 章 — Configuration Space 的概念与表示
- 《Geometric Fundamentals of Robotics》（J.M. Selig）— 从李群角度系统讲解机器人几何基础
- 《Introduction to Smooth Manifolds》（John Lee）— 微分流形的标准教材
- 《Riemannian Geometry》（do Carmo）— 黎曼几何经典，适合理解度量与测地线

### 验收自测

1. 证明 $SO(3)$ 是一个 3 维紧致连通流形，并给出其切空间的显式表示
2. 对差动驱动机器人（两轮车），写出非完整约束方程，证明其约束是不可积的
3. 计算 $SO(3)$ 上两个旋转之间的测地距离，并解释其物理含义

## 三、运动学

旋量形式的正运动学（Product of Exponentials）比 DH 参数更简洁统一，是现代机器人学的标准方法。

### 核心知识点

- 正运动学（POE 公式）：$$T(\theta) = e^{[\mathcal{S}_1]\theta_1}\, e^{[\mathcal{S}_2]\theta_2} \cdots e^{[\mathcal{S}_n]\theta_n}\, M$$，其中 $\mathcal{S}_i = (\omega_i, v_i)$ 是第 $i$ 个关节的旋量轴，$M$ 为零位形
- 旋量轴的计算：$\mathcal{S}_i = \begin{pmatrix} \omega_i \\ v_i \end{pmatrix}$，其中 $\omega_i$ 是关节轴方向，$v_i = -\omega_i \times q_i$（$q_i$ 为轴上一点）
- 逆运动学（IK）：解析解（几何法、代数法）vs 数值解（Newton-Raphson on $F(\theta) = 0$），多解性与工作空间边界
- 雅可比矩阵：$J(\theta) = [\mathcal{J}_1, \mathcal{J}_2, \dots, \mathcal{J}_n]$，空间雅可比 vs 体雅可比，$\mathcal{V} = J(\theta)\dot{\theta}$，奇异位形（$\mathrm{rank}(J) < 6$）
- 可操作度（Manipulability）：$w = \sqrt{\det(JJ^T)}$，可操作椭球，用于冗余机器人的零空间优化
- 速度运动学：$\dot{x} = J(\theta)\dot{\theta}$，雅可比逆与伪逆，冗余机器人解析（任务优先级控制）

### 参考资源

- 《Modern Robotics》第 4-6 章 — POE 正运动学、逆运动学、速度运动学
- Coursera: Modern Robotics（Northwestern）— 配套视频课程
- 《Robotics, Vision and Control》（Peter Corke）— 偏实践，配套 MATLAB/Python 工具箱
- Peter Corke 的 Robotics Toolbox — petercorke.com/toolboxes

### 验收自测

1. 对一个 6-DOF 串联机械臂（如 UR5），用 POE 公式写出正运动学表达式，标注每个旋量轴
2. 给定雅可比矩阵，分析奇异位形的条件，计算可操作度
3. 对一个冗余机器人（7-DOF），设计零空间投影实现避障同时完成末端执行器跟踪

## 四、动力学

动力学建模是力控制和仿真的前提——从拉格朗日力学到牛顿-欧拉方程，构成了机器人力/力矩计算的理论基础。

### 核心知识点

- 拉格朗日力学：$L = T - V$，Euler-Lagrange 方程 $$\frac{d}{dt}\frac{\partial L}{\partial \dot{q}_i} - \frac{\partial L}{\partial q_i} = \tau_i$$，广义坐标
- 机器人动力学标准形式：$$M(q)\ddot{q} + C(q, \dot{q})\dot{q} + g(q) = \tau$$，惯量矩阵 $M$ 的正定对称性、Coriolis 矩阵 $C$ 的性质（$\dot{M} - 2C$ 反对称）
- 牛顿-欧拉方程：递推形式（Recursive Newton-Euler Algorithm, RNEA），正向递推（速度/加速度）+ 反向递推（力/力矩），$O(n)$ 计算复杂度
- 惯量参数：质心、惯量张量（$3\times3$ 对称矩阵）、平行轴定理，连杆惯量参数的辨识
- 动力学性质：无源性（Passivity）、能量守恒，$\dot{M} - 2C$ 的反对称性在控制设计中的应用
- 接触动力学：接触力模型（Hertz 接触、库仑摩擦），互补问题（LCP/NCP），混合系统（Hybrid System）动力学

### 参考资源

- 《Modern Robotics》第 8 章 — 开链动力学（拉格朗日 + Newton-Euler）
- 《Robotics: Modelling, Planning and Control》（Siciliano 等）第 7 章 — 动力学建模
- 《Rigid Body Dynamics Algorithms》（Roy Featherstone）— 递推动力学算法的标准参考
- MuJoCo 文档：mujoco.readthedocs.io，接触动力学的工程实现

### 验收自测

1. 用拉格朗日方法推导双连杆平面机械臂的完整动力学方程（写出 $M$, $C$, $g$ 的显式表达式）
2. 描述 RNEA 算法的正向和反向递推过程，分析其计算复杂度
3. 证明机器人动力学方程中 $\dot{M} - 2C$ 的反对称性，并解释其在能量守恒中的作用

## 五、控制论

机器人控制的核心挑战是非线性系统的实时稳定控制。从经典 PID 到现代阻抗控制，涵盖了位置、力和柔顺控制的完整体系。

### 核心知识点

- PID 控制：$u(t) = K_p e + K_i\int e\,dt + K_d\dot{e}$，在关节空间的应用，重力补偿 $u = \tau_{PID} + g(q)$
- 计算力矩法：$$\tau = M(q)(\ddot{q}_d + K_v\dot{e} + K_p e) + C(q,\dot{q})\dot{q} + g(q)$$，反馈线性化，全局渐近稳定性证明（Lyapunov）
- LQR 控制：线性化动力学 $\dot{x} = Ax + Bu$，求解 Riccati 方程，在平衡点附近的局部最优控制
- 阻抗控制：$$M_d(\ddot{x}-\ddot{x}_d) + D_d(\dot{x}-\dot{x}_d) + K_d(x-x_d) = f_{ext}$$，目标阻抗模型，力-位混合控制
- 自适应控制：参数不确定下的控制设计，模型参考自适应控制（MRAC），在负载变化场景中的应用
- Lyapunov 稳定性：$V(x) > 0$ 且 $\dot{V}(x) \leq 0$ 则渐近稳定，构造 Lyapunov 函数 $V = \frac{1}{2}\dot{e}^T M \dot{e} + \frac{1}{2}e^T K_p e$

### 参考资源

- 《Modern Robotics》第 11 章 — 机器人控制
- 《Robotics: Modelling, Planning and Control》（Siciliano 等）第 8-9 章 — 力控制与阻抗控制
- 《Feedback Control of Dynamic Systems》（Franklin 等）— 经典控制理论基础
- 《Applied Nonlinear Control》（Slotine & Li）— 非线性控制，Lyapunov 方法

### 验收自测

1. 推导计算力矩控制器的闭环误差动力学，用 Lyapunov 方法证明渐近稳定性
2. 设计一个阻抗控制器用于机械臂接触任务，选择 $M_d, D_d, K_d$ 参数并解释物理含义
3. 比较位置控制、力控制和阻抗控制在不同任务场景（自由运动 vs 接触 vs 精密装配）中的适用性

## 六、概率与优化

不确定环境下的定位与规划需要概率框架，而运动规划和控制优化则需要数值优化方法。

### 核心知识点

- SLAM 中的图优化：位姿图优化 $$\min_{x} \sum_{(i,j)} \|e_{ij}(x_i, x_j)\|^2_{\Omega_{ij}}$$，后端优化（g2o, GTSAM, Ceres），回环检测
- 运动规划采样方法：RRT（Rapidly-exploring Random Tree），RRT*（渐近最优），PRM（Probabilistic Roadmap），采样策略与收敛性分析
- 优化运动规划：CHOMP（Covariant Hamiltonian Optimization for Motion Planning），TrajOpt（凸优化轨迹优化），STOMP（随机轨迹优化）
- 高斯过程：$$f(x) \sim \mathcal{GP}(m(x), k(x,x'))$$，核函数选择（RBF、Matern），在机器人学习和地形建模中的应用
- 贝叶斯优化：采集函数（EI, UCB），超参数调优，在机器人参数整定中的应用
- 最优传输：Wasserstein 距离 $W_p(\mu, \nu)$，在机器人分布匹配和域适应中的应用

### 参考资源

- 《Probabilistic Robotics》（Thrun 等）— SLAM 的数学基础
- 《Planning Algorithms》（Steven LaValle）— planning.cs.uiuc.edu 免费在线，运动规划圣经
- GTSAM：gtsam.org，Georgia Tech 的因子图优化库
- RRT* 原论文：Karaman & Frazzoli, IJRR 2011 — 渐近最优运动规划
- 《Gaussian Processes for Machine Learning》（Rasmussen & Williams）— gaussianprocess.org/gpml 免费

### 验收自测

1. 写出位姿图优化的目标函数和 Jacobian 结构，解释为什么稀疏性使大规模优化可行
2. 比较 RRT 和 RRT* 的采样策略和收敛性质，说明 RRT* 的 "rewire" 步骤为什么能保证渐近最优
3. 用高斯过程建模一个简单地形，给出预测均值和协方差的表达式

## 七、学科间的递进关系

机器人数学体系内部紧密关联：

- **李群/李代数 → 运动学**：POE 公式直接建立在 SE(3) 指数映射之上，旋量是李代数的物理体现
- **微分几何 → 运动学/动力学**：雅可比矩阵是位形流形上映射的切映射，动力学方程在切丛上定义
- **运动学 → 动力学**：雅可比矩阵出现在动能表达式 $T = \frac{1}{2}\dot{q}^T J^T M_{cart} J \dot{q}$ 中
- **动力学 → 控制**：计算力矩法需要完整动力学模型，LQR 需要线性化动力学
- **概率/优化 → 运动规划**：采样方法的收敛性由概率理论保证，轨迹优化归结为数值优化问题
- **李群 → 状态估计**：SE(3) 上的滤波与优化是机器人定位和 SLAM 的数学内核

## 八、推荐学习顺序

| 阶段 | 内容 | 产出 |
|------|------|------|
| 第 1-3 周 | 李群/李代数 | SO(3)、SE(3)、指数/对数映射 — 能手算 POE 正运动学 |
| 第 4-5 周 | 运动学 | 雅可比、奇异性、逆运动学 — 能编程实现 IK 求解器 |
| 第 6-7 周 | 动力学 | 拉格朗日、Newton-Euler — 能手推双连杆动力学 |
| 第 8-9 周 | 控制 | 计算力矩、阻抗控制、Lyapunov — 能设计力/位混合控制器 |
| 第 10-11 周 | 微分几何 | 流形、切空间、约束 — 能分析非完整系统 |
| 第 12 周 | 概率与优化 | SLAM 图优化、运动规划 — 能实现简单 RRT 规划器 |

## 九、跨领域交叉

机器人数学与其他领域深度交叉：

- **与自动驾驶**：共享状态估计（EKF/因子图 SLAM）、运动规划（RRT/优化规划）、控制理论（LQR/MPC）的数学框架；自动驾驶是"轮式机器人"的工程特化
- **与深度学习**：策略学习（Policy Learning）的概率推断和优化理论；Sim-to-Real 迁移涉及域适应的概率建模；深度强化学习在机器人控制中的应用
- **与具身智能**：机器人运动学/动力学是具身智能体物理交互的基础；操作技能学习（Manipulation）结合了运动规划和模仿学习；触觉/力控制与阻抗控制的交叉
