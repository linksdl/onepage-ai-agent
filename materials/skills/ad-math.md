---
title: "自动驾驶数学基础（状态估计/三维几何/规控优化）"
description: "状态估计、三维几何与控制优化的完整数学体系：概率滤波、SO(3)/SE(3) 与射影几何、QP/MPC 轨迹规划与经典控制。"
skill_id: "ad-math"
level: "基础"
status: "learning"
draft: false
---

自动驾驶系统需要在动态、不确定的物理世界中完成感知、定位、预测和规划的全链路决策。这要求掌握状态估计、三维几何和控制优化的完整数学体系——与纯数据驱动的 ML/DL 有本质差异，自动驾驶的数学直接关乎安全。

## 一、概率与随机过程

自动驾驶的感知和定位模块本质上是概率推理问题——传感器有噪声，环境有不确定性，所有状态估计都以概率分布的形式存在。

### 核心知识点

- 高斯分布与多元高斯：$$p(\mathbf{x}) = \frac{1}{\sqrt{(2\pi)^n |\Sigma|}} \exp(-\frac{1}{2}(\mathbf{x}-\mu)^T\Sigma^{-1}(\mathbf{x}-\mu))$$，条件高斯分布的解析公式，联合高斯的条件独立性
- 贝叶斯推断：先验 $p(x)$ → 似然 $p(z|x)$ → 后验 $p(x|z) \propto p(z|x)p(x)$，递归贝叶斯估计框架（预测步 + 更新步）
- 马尔可夫性：$p(x_t|x_{1:t-1}) = p(x_t|x_{t-1})$，马尔可夫决策过程（MDP），隐马尔可夫模型（HMM）
- 随机微分方程（SDE）：$$dx_t = f(x_t,t)dt + G(x_t,t)dw_t$$，Wiener 过程，Ito 引理，在运动模型噪声建模中的应用
- 高斯混合模型（GMM）：$$p(x) = \sum_k \pi_k \mathcal{N}(x|\mu_k, \Sigma_k)$$，EM 算法，在目标跟踪中的数据关联
- 粒子滤波理论：序贯重要性采样（SIS），重要性重采样（SIR），粒子退化与重采样策略

### 参考资源

- 《Probabilistic Robotics》（Thrun, Burgard, Fox）— 概率机器人圣经，第 2-5 章覆盖全部滤波理论
- 《Pattern Recognition and Machine Learning》第 13 章 — 隐马尔可夫模型与序列数据的概率推断
- Stanford CS238 Decision Making under Uncertainty — cs238.stanford.edu，决策不确定性建模
- 《Stochastic Differential Equations》（Øksendal）— SDE 标准教材，适合理解运动噪声建模

### 验收自测

1. 给定运动模型 $x_{t} = Ax_{t-1} + Bu_{t-1} + w_{t-1}$ 和观测模型 $z_t = Hx_t + v_t$，推导完整贝叶斯递推公式
2. 解释粒子滤波中"粒子退化"问题，描述系统重采样（Systematic Resampling）算法
3. 用 GMM 对多目标场景建模，推导 EM 算法的 E 步和 M 步

## 二、状态估计与贝叶斯滤波

从 GPS/IMU 融合到多传感器跟踪，滤波算法是自动驾驶定位模块的数学内核。

### 核心知识点

- 卡尔曼滤波（KF）：线性高斯系统的最优估计，预测步 $$\hat{x}_k^- = F\hat{x}_{k-1} + Bu_{k-1}$$，$$P_k^- = FP_{k-1}F^T + Q$$；更新步 $$K_k = P_k^-H^T(HP_k^-H^T + R)^{-1}$$，$$\hat{x}_k = \hat{x}_k^- + K_k(z_k - H\hat{x}_k^-)$$
- 扩展卡尔曼滤波（EKF）：非线性系统 $x_k = f(x_{k-1}, u_{k-1}) + w_{k-1}$，用 Jacobian 线性化 $$F_k = \frac{\partial f}{\partial x}\big|_{\hat{x}_{k-1}}$$，局限性（强非线性时发散）
- 无迹卡尔曼滤波（UKF）：Sigma 点变换，$2n+1$ 个采样点捕获均值和协方差，避免解析求 Jacobian，精度优于 EKF
- 误差状态卡尔曼滤波（ESKF）：将状态分解为标称值 + 误差 $\delta x$，在误差空间做滤波，IMU+GPS 融合的标准方案
- 因子图优化：将 SLAM 建模为图优化问题，节点为位姿/路标，边为约束（里程计、观测、回环），最小化 $$\sum_k \|r_k\|^2_{\Sigma_k}$$
- 多传感器融合：松耦合 vs 紧耦合，IMU 预积分理论（Forster et al.），激光雷达-相机-IMU 联合标定

### 参考资源

- 《Probabilistic Robotics》（Thrun 等）第 3-7 章 — KF/EKF/UKF/粒子滤波的完整推导
- 《State Estimation for Robotics》（Timothy Barfoot）— asrl.utias.utoronto.ca/~tdb/bib/barfoot_ser17.pdf，现代状态估计的系统讲解
- 《Visual SLAM 14 Lectures》（高翔）— arxiv.org/abs/1610.03677，视觉 SLAM 入门最佳中文材料
- IMU Preintegration 原论文：Forster et al., IJRR 2017, arxiv.org/abs/1512.02221
- Coursera: Self-Driving Cars Specialization（University of Toronto）— 覆盖 State Estimation 模块

### 验收自测

1. 手推一个一维 KF 的完整预测-更新循环（给定具体数值），验证协方差单调递减
2. 对比 EKF 和 UKF 在强非线性系统（如大角度旋转）中的精度差异，解释原因
3. 描述 ESKF 中误差状态的维度为什么比全状态少（如四元数 4 维 vs 误差 3 维）

## 三、三维几何与旋转表示

坐标系之间的变换贯穿感知、定位和规划，旋转表示的选择直接影响算法的数值稳定性和奇异性。

### 核心知识点

- 旋转矩阵：$R \in SO(3)$，性质（$R^TR = I$，$\det(R) = 1$），旋转的组合 $R_{AC} = R_{AB}R_{BC}$，从旋转矩阵提取旋转轴和角度（Rodrigues 公式反解）
- 欧拉角：RPY（Roll-Pitch-Yaw），万向锁问题（Gimbal Lock），不同旋转顺序的等价性，航空航天中的惯例
- 四元数：$q = w + xi + yj + zk$，单位四元数表示旋转，四元数乘法 $q_1 \otimes q_2$，Slerp 插值，与旋转矩阵的互相转换
- 李群 SO(3) 与 SE(3)：$$SE(3) = \{(R, t) \mid R \in SO(3),\ t \in \mathbb{R}^3\}$$，指数映射 $\exp: \mathfrak{se}(3) \to SE(3)$，对数映射，BCH 公式近似
- 变换的复合与逆：$$T_{AB}^{-1} = \begin{pmatrix} R^T & -R^Tt \\ 0 & 1 \end{pmatrix}$$，坐标变换链 $p_A = T_{AB} \cdot T_{BC} \cdot p_C$
- 李代数扰动模型：左扰动 $$\frac{\partial \exp(\phi^\wedge)p}{\partial \phi} = -(Rp)^\wedge J_l$$，在优化中求位姿关于旋转参数的导数

### 参考资源

- 《State Estimation for Robotics》（Barfoot）第 7-8 章 — SO(3)/SE(3) 上的估计与优化，最系统的讲解
- 《Modern Robotics》（Lynch & Park）第 3 章 — 刚体运动的旋量表示，modernrobotics.nu 免费
- 《Multiple View Geometry in Computer Vision》（Hartley & Zisserman）第 2-4 章 — 射影几何与相机模型
- 视觉 SLAM 十四讲（高翔）第 3-4 章 — 三维刚体运动与李群李代数，中文最佳入门

### 验收自测

1. 给定绕 Z 轴旋转 90° 再绕 Y 轴旋转 45°，分别用旋转矩阵、欧拉角、四元数表示，并验证三者一致
2. 推导 $\frac{\partial (Rp)}{\partial \phi}$（左扰动模型），解释它在 Bundle Adjustment 中为什么比直接对旋转矩阵求导更高效
3. 解释万向锁的物理含义，并给出一个具体的欧拉角组合使得万向锁发生

## 四、凸优化与轨迹规划

路径和速度规划最终归结为带约束的优化问题。自动驾驶要求实时求解，对优化算法的效率有极高要求。

### 核心知识点

- 二次规划（QP）：$$\min \frac{1}{2}x^THx + f^Tx \quad \text{s.t.} \quad Ax \leq b$$，在轨迹平滑中的标准形式，QP 求解器（OSQP、qpOASES）
- 序列二次规划（SQP）：将非线性约束优化在每步线性化为 QP 子问题，局部收敛性，在 MPC 中的应用
- 模型预测控制（MPC）：滚动时域优化 $$\min_{u_0,\dots,u_{N-1}} \sum_{k=0}^{N-1} \ell(x_k, u_k) + \ell_f(x_N) \quad \text{s.t.} \quad x_{k+1} = f(x_k, u_k)$$，约束处理（安全走廊、动力学约束），实时性要求
- 路径规划优化：路径-速度解耦规划（path-speed decoupled），Lattice Planner，EM Planner（Apollo），Frenet 坐标系下的优化
- 凸优化在碰撞避免中的应用：凸可行区域（Convex Feasible Region），安全走廊生成，分离超平面（Separating Hyperplane）
- 最优控制理论：Pontryagin 极大值原理，Hamilton-Jacobi-Bellman 方程，与 MPC 的关系

### 参考资源

- 《Convex Optimization》（Boyd & Vandenberghe）第 4、11 章 — QP 和凸优化标准参考
- 《Predictive Control for Linear and Hybrid Systems》（Borrelli, Bemporad, Morari）— MPC 标准教材
- Apollo EM Planner 论文：Fan et al., "Apollo: Autonomous Driving in the Real World", arxiv.org/abs/1801.00391
- OSQP Solver：osqp.org，轻量级 QP 求解器，自动驾驶中广泛使用
- Coursera Self-Driving Cars Course 4（Motion Planning）— 规划模块的数学基础

### 验收自测

1. 将一条五次多项式轨迹规划问题写成标准 QP 形式，明确 H、f、A、b 的物理含义
2. 设计一个简单 MPC 控制器（如 ACC 场景），写出目标函数和约束条件
3. 解释 EM Planner 中 EM（Expectation-Maximization）命名的含义，以及路径-速度解耦的优劣

## 五、控制理论基础

从横向控制到纵向跟车，经典控制仍然是量产自动驾驶方案的基石。

### 核心知识点

- PID 控制：$$u(t) = K_pe(t) + K_i\int_0^t e(\tau)d\tau + K_d\frac{de}{dt}$$，参数整定方法（Ziegler-Nichols），积分饱和与抗饱和（Anti-windup）
- 状态空间模型：$\dot{x} = Ax + Bu$，$y = Cx + Du$，可控性矩阵 $\mathcal{C} = [B, AB, \dots, A^{n-1}B]$，可观性矩阵
- 线性二次调节器（LQR）：$$\min \int_0^\infty (x^TQx + u^TRu)dt$$，Riccati 方程 $$A^TP + PA - PBR^{-1}B^TP + Q = 0$$，最优反馈增益 $K = R^{-1}B^TP$
- 横向控制：纯追踪（Pure Pursuit）几何推导 $$R = \frac{l_d}{2\sin\alpha}$$，Stanley 控制器，LQR 横向控制
- 纵向控制：ACC 的间距策略（constant headway vs constant gap），串稳定性（String Stability）分析
- 非线性控制：反馈线性化，滑模控制（Sliding Mode Control），在非线性车辆动力学中的应用

### 参考资源

- 《Feedback Control of Dynamic Systems》（Franklin, Powell, Emami-Naeini）— 经典控制教材
- 《Vehicle Dynamics and Control》（Rajamani）— 专门讲车辆控制的教材，覆盖 LQR/ACC/Lane Keeping
- Coursera Self-Driving Cars Course 2（State Estimation and Localization）和 Course 3（Visual Perception）
- Stanford Driving Lab 论文：纯追踪和 Stanley 控制器的原始论文

### 验收自测

1. 推导纯追踪控制器的曲率公式 $\kappa = \frac{2\sin\alpha}{l_d}$，分析前视距离 $l_d$ 对跟踪精度和稳定性的影响
2. 设计一个 ACC 纵向 LQR 控制器，写出状态变量、Q/R 矩阵的物理含义
3. 解释串稳定性的定义，并分析为什么 PID 纵向控制器可能导致车队串不稳定

## 六、射影几何

3D 到 2D 的投影和多视图几何是视觉感知（3D 检测、深度估计、BEV 感知）的数学基础。

### 核心知识点

- 针孔相机模型：$$z_c \begin{pmatrix} u \\ v \\ 1 \end{pmatrix} = K \begin{pmatrix} X_c \\ Y_c \\ Z_c \end{pmatrix}$$，内参矩阵 $$K = \begin{pmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{pmatrix}$$，畸变模型（径向 + 切向）
- 外参矩阵：世界坐标到相机坐标的变换 $$\begin{pmatrix} X_c \\ Y_c \\ Z_c \end{pmatrix} = [R \mid t] \begin{pmatrix} X_w \\ Y_w \\ Z_w \\ 1 \end{pmatrix}$$，多相机联合标定
- 对极几何：基础矩阵 $F$ 和本质矩阵 $E$，$x'^T F x = 0$，八点法求解，从 $E$ 分解出 $R$ 和 $t$
- 单应矩阵：$$H = K(R - \frac{tn^T}{d})K^{-1}$$，平面场景下的图像变换，DLT 算法
- 多视图重建：三角化（Triangulation），PnP 问题（Perspective-n-Point），Bundle Adjustment 的优化目标 $$\min \sum_{i,j}\|x_{ij} - \pi(T_j, P_i)\|^2$$
- 鸟瞰图（BEV）变换：IPM（逆透视变换），BEV 感知中的空间变换（LSS、BEVFormer 的数学原理）

### 参考资源

- 《Multiple View Geometry in Computer Vision》（Hartley & Zisserman）— 多视图几何标准教材，robots.ox.ac.uk/~vgg/hzbook 免费
- Stanford CS231A（Computer Vision: From 3D Reconstruction to Recognition）— stanford.edu/class/cs231a
- LSS 论文：Philion & Fidler, "Lift, Splat, Shoot", ECCV 2020, arxiv.org/abs/2008.05711
- BEVFormer 论文：Li et al., ECCV 2022, arxiv.org/abs/2203.17270
- 《视觉 SLAM 十四讲》（高翔）第 5-7 章 — 相机模型与视觉里程计

### 验收自测

1. 给定相机内参和一张图片中的像素坐标，推导对应的 3D 射线方向（假设深度未知）
2. 从本质矩阵 $E$ 分解出 $R$ 和 $t$ 的四种可能解，说明如何通过三角化排除歧义
3. 解释 BEVFormer 中 spatial cross-attention 的数学形式，以及它如何实现 2D 到 3D 的特征投影

## 七、学科间的递进关系

自动驾驶的数学体系环环相扣：

- **概率与随机过程 → 状态估计**：贝叶斯滤波框架直接建立在概率论之上，KF/EKF/UKF 都是高斯假设下的特例
- **三维几何 → 射影几何**：相机模型是三维刚体变换在射影空间中的特化，SE(3) 贯穿两者
- **凸优化 → 轨迹规划**：路径/速度规划归结为带约束的凸优化问题
- **控制理论 ← 优化理论**：LQR 是凸优化的特例，MPC 将优化与控制统一
- **状态估计 + 三维几何 → SLAM**：同时定位与建图融合了滤波/优化和几何两大数学体系

## 八、推荐学习顺序

| 阶段 | 内容 | 产出 |
|------|------|------|
| 第 1-2 周 | 概率与随机过程：高斯分布、贝叶斯推断、马尔可夫性 | 能手推贝叶斯递推 |
| 第 3-5 周 | 状态估计：KF/EKF/UKF/ESKF、因子图 | 能实现一个 EKF 定位器 |
| 第 6-7 周 | 三维几何：旋转表示、SO(3)/SE(3)、李代数 | 能自由转换旋转表示 |
| 第 8-9 周 | 射影几何：相机模型、对极几何、PnP | 能实现基本三角化 |
| 第 10-11 周 | 优化与规划：QP/MPC/SQP、路径规划 | 能写出 MPC 标准形式 |
| 第 12 周 | 控制理论：PID/LQR/横向纵向控制 | 能设计简单 ACC 控制器 |

## 九、跨领域交叉

自动驾驶数学与其他领域深度交叉：

- **与机器学习**：3D 感知网络（PointPillars、CenterPoint）的骨干网络依赖深度学习数学；端到端自动驾驶将感知-规划统一为可学习模型
- **与机器人**：共享 SLAM、状态估计、运动规划的数学框架；自动驾驶可视为"轮式机器人"的特例
- **与具身智能**：VLA 模型的 3D 感知模块复用自动驾驶的 BEV 感知技术；仿真到真机迁移（Sim-to-Real）共享域适应理论
