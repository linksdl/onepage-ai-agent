+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "iLQR / DDP"
skill_id = "ilqr"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 3
description = "iLQR/DDP 轨迹优化：非线性动力学的局部线性二次近似、反向递推、前向线搜索、约束处理与人形机器人应用。"
math = false
+++

# iLQR / DDP

> **等级**：高阶 ｜ **子领域**：数学与控制 ｜ **技能 ID**：`ilqr`

## 技能概述

iLQR（Iterative Linear Quadratic Regulator）和 DDP（Differential Dynamic Programming）是一类轨迹优化算法：围绕当前轨迹做局部线性化/二阶近似，解一个局部 LQ 问题，再用前向线搜索更新轨迹，迭代到收敛。它适合非线性动力学、有限时域、连续控制问题，是 MPC、机器人全身控制和人形机器人轨迹规划的重要基础。

主线是：**初始轨迹 → 局部二次近似 → 反向递推增益 → 前向更新 → 线搜索/正则化**。

```mermaid
flowchart TD
    A[初始状态/控制轨迹] --> B[沿轨迹线性化动力学]
    B --> C[构造局部二次代价]
    C --> D[反向递推价值函数]
    D --> E[前向更新控制与状态]
    E --> F{代价下降?}
    F -->|否| G[调线搜索步长/正则]
    G --> D
    F -->|是| H[更新轨迹并迭代]
```

## 问题形式

离散最优控制问题：

`min Σ l(x_t, u_t) + l_f(x_T)`

约束：

`x_{t+1} = f(x_t, u_t)`

iLQR 对 f 做一阶展开，对代价做二阶展开：

- `f_x, f_u`：动力学雅可比；
- `l_x, l_u, l_xx, l_uu, l_xu`：代价梯度与 Hessian；
- DDP 使用二阶动力学项，iLQR 通常忽略二阶动力学以简化。

## 反向递推

定义价值函数局部近似：

`V_t(x) ≈ V_t + V_x δx + 1/2 δxᵀ V_xx δx`

计算反馈增益：

`u_t = u_nominal + k_t + K_t δx`

其中 `k_t` 是开环修正，`K_t` 是状态反馈项。反向从终端时刻递推到初始时刻，得到一串时变 LQR 增益。

关键数值技巧：

- Hessian 正则化保证正定；
- 控制限幅需纳入约束或投影；
- 奇异值/条件数监控避免病态；
- 反馈增益让轨迹对扰动有鲁棒性。

## 前向更新与线搜索

前向用新控制律仿真得到候选轨迹。若实际代价没有下降，常用：

- 缩小开环修正比例 α；
- 调整正则项；
- 回退到上一轮轨迹；
- 使用 multiple shooting 或多重初始猜测。

iLQR 是局部方法，初始轨迹质量非常关键。差初值可能收敛到局部极小或不可行区域。

## 与 LQR/MPC/DDP 对比

| 方法 | 动力学 | 特点 | 适用场景 |
| --- | --- | --- | --- |
| LQR | 线性 | 全局二次解、闭式 Riccati | 线性系统、局部稳定 |
| iLQR | 非线性，一阶近似 | 迭代局部 LQ，实现简单 | 机器人轨迹优化 |
| DDP | 非线性，二阶近似 | 利用二阶动力学，收敛可能更快 | 精确模型、计算充足 |
| MPC | 滚动时域 | 每步重规划，抗扰动 | 在线控制 |
| SQP | 约束优化 | 处理约束强 | 复杂约束轨迹规划 |

## 约束处理

机器人问题常含：

- 关节位置/速度/力矩限幅；
- 接触与摩擦锥；
- 碰撞避免；
- 落足点和支撑相位；
- 姿态与终态约束。

处理方式包括：

1. 把约束作为惩罚项加入代价；
2. 在控制更新后做投影/裁剪；
3. 使用 constrained iLQR/SQP 更强的约束优化；
4. 用层级控制（WBC）在下层满足硬约束。

惩罚项过大导致病态，过小导致约束违反；硬安全约束不应只依赖软惩罚。

## 人形机器人应用

- **质心轨迹**：用简化质心模型快速优化 CoM 与落足点；
- **全身控制**：iLQR 生成参考轨迹，WBC/QP 负责接触与任务优先级；
- **步态优化**：优化落足时序、支撑相位和躯干姿态；
- **抓取与移动操作**：联合考虑手臂与基座运动；
- **MPC 结合**：短时域高频重规划，提升抗扰动能力。

## 工程要点

- **模型一致性**：动力学雅可比错误会直接导致增益错误，需与仿真/真机标定一致。
- **时间步选择**：过大近似误差大，过小计算量和数值误差增加。
- **局部最优**：用多个初值、demonstration 初始化或分层规划缓解。
- **接触不连续**：脚地接触切换会破坏可微假设，需按相位分段优化。
- **实时性**：嵌入式部署要预分配内存、限制迭代次数、使用自动微分或手写雅可比。
- **安全兜底**：优化输出仍需限幅与安全监控（见 `hri-safety`）。

## 面试追问链

1. **Q**：iLQR 为什么比一次性 LQR 适合机器人？
   **A**：LQR 假设线性系统；机器人动力学高度非线性。iLQR 在当前轨迹附近反复线性化并求解局部 LQ 问题，逐步逼近非线性最优轨迹。

2. **Q**：iLQR 和 DDP 的区别是什么？
   **A**：DDP 使用动力学二阶信息，近似更精确但计算和实现复杂；iLQR 通常只用一阶动力学与二阶代价，更稳定易实现，是机器人中更常见的折中。

3. **Q**：为什么需要前向线搜索？
   **A**：局部二次近似只在当前轨迹附近有效，更新步子太大可能导致代价上升甚至发散。线搜索通过缩小步长保证每次迭代实际改进。

4. **Q**：iLQR 如何处理控制约束？
   **A**：可通过投影/裁剪、惩罚项或 constrained optimization。硬约束最好交给下层 WBC/QP 或专门约束优化器，避免软惩罚低估安全风险。

5. **Q**：人形机器人中 iLQR 为什么常与 WBC 搭配？
   **A**：iLQR 适合生成平滑参考轨迹，但接触、摩擦和任务优先级复杂；WBC 在底层把平衡、支撑、手臂目标等按优先级实时协调，两者互补。

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-ef104b51 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L4 LQR

Autonomous Vehicle
Planning and Control
Wu Ning

Session 4
Vehicle Lateral Optimal Control

1. Lateral dynamic model
a. Dynamic bicycle model
b. Linearized dynamic bicycle model
c. Model parameters identification
2. Linear quadratic regulator (LQR) review
a. What is LQR?
b. 1D Scalar example
c. General solution and Raccati Equation
d. LQR tuning case study
3. Vehicle lateral optimal control
a. Path coordinate model
b. Trajectory tracking with LQR
c. Trajectory tracking with Preview control
Outline

Lateral Dynamic Bicycle Model

Why do we need vehicle dynamic model?
longitudin
al axis of
the
vehicle
Tire slip-angle
Higher vehicle speeds, the assumption that the velocity at each wheel is in the direction
of the wheel can no longer be made, i.e. non-zero slip angle.
Kinematics Bicycle Model

Vehicle Dynamic Model

Dynamic Model of Lateral Vehicle Motion
Dynamic Bicycle Model Assumptions:
o Longitudinal velocity is constant,
o Left and right axle are lumped into a single wheel
(bicycle model),
o Suspension movement, road inclination and
aerodynamic influences are neglected,
o Decoupled longitudinal and lateral motion.

"Bicycle" dynamic model:
aayy =
d2yy
dtt2 innerrttiaall = ̇vvyy + vvxx ̇ψψ
FFyyyy + FFyyΓΓ = mmaayy = mm ̇vvyy + vvxx ̇ψψ
llyyFFyyyy − llrrFFyyrr = IIzz ̈ψψ
We can also use rr = ̇ψψ to represent the angular rate about the yaw axis.
Dynamic Model of Lateral Vehicle Motion
FFyyyy
FFyyrr

• Many different tire slip models
• For small slip-angles, experimental results show that the lateral tire forces are approximated as a
linear function of tire slip angle (αα)
• Tire variables:
• Front tire slip angle,ααyy
• Rear tire slip angle,ααrr
Tire Slip Angle
Dynamic Bicycle Model
longitudinal axis
of the vehicle
Tire slip-angle
ααyy
FFyyyy ′
FFyyrr′

Front and Rear Tire Forces
longitudinal axis
of the vehicle
Tire slip-angle
ααyy
• For small slip-angles, experimental results show that the lateral tire force of a tire
is proportional to the "slip-angle“,
FFyyyy = 2ccyyααyy = 2ccyy(δδ − θθvvyy)
FFyyrr = 2ccrrααrr = 2ccrr(−θθvvrr)
where ccyy , ccrr are the cornering stiffness of tire.

Dynamic Bicycle Model
Front and Rear Tire Forces
θθvvyy = tan−1(vvyyyy vvyyxx ) = tan−1 vvyy + llyyrr vvxx
θθvvrr = tan−1(vvrryy vvrrxx ) = tan−1 vvyy − llrrrr vvxx
vvyyyy
vvyyxx
vvrryy
vvrrxx
FFyyyy = 2ccyy(δδ − θθvvyy)
FFyyrr = 2ccrr(−θθvvrr)
where rr = ̇ψψ is the yaw rate / the angular rate about the yaw axis.

Dynamic Bicycle Model
Front and Rear Tire Forces
(FFyyyycos δδ − FFxxyy sin δδ ) + FFyyrr = mm( ̇υυyy + υυxxrr)
lyy FFyyyy cos δδ − FFxxyy sin δδ − lrrFFyyrr = IIzz ̈ψψ = IIzz ̇rr
FFyyyy ′
FFyyrr′
vvyyyy
vvyyxx
vvrryy
vvrrxx
FF′yyyy + FF′yyΓΓ = mmaayy = mm ̇vvyy + vvxx ̇ψψ
llyyFF′yyyy − llrrFF′yyrr = IIzz ̈ψψ
⇓

Summing the lateral forces illustrated (longitudinal velocity is assumed to be controlled
separately. ):
where r is the angular rate about the yaw axis.(short form)
Without the constraint on lateral slip from the last section and assume
constant speed, we have
Lateral and Yaw Dynamics
(FFyyyy cos δδ − FFxxyy sin δδ ) + FFyyrr = mm( ̇υυyy + υυxxrr)
lyy FFyyyy cos δδ − FFxxyy sin δδ − lrrFFyyrr = IIzz ̇rr
ααyy = δδ − tan−1 υυyy + lyyrr υυxx
ααrr = − tan−1 υυyy − lrrrr υυxx
FFyyyy = cyyααyy = cyy δδ − tan−1 υυyy + lyyrr υυxx
FFyyrr = ccrrααrr = −ccrr tan−1 υυyy − lrrrr υυxx
̇υυyy =
ccyy δδ − tan−1 υυyy + lyyrr υυxx cos(δδ) − ccrr tan−1 υυyy − lrrrr υυxx − FFxxyyssssss(δδ)
mm − vvxxrr
̇rr =
lyyccyy δδ − tan−1 υυyy + lyyrr υυxx cos δδ + lrrccrr tan−1 υυyy − lrrrr υυxx − llyyFFxxyyssssss(δδ)
IIzz

1. Applying small angle assumptions
Linearized dynamic bicycle model
̇υυyy = −ccyyυυyy − ccyylyyrr mmυυxx + ccyyδδ mm + −ccrrυυYY + ccrrlrrrr mmυυxx − υυxxrr
̇rr =
−lyyccyyυυyy − lyy 2ccyyrr
IIzzυυxx
+ lyyccyyδδ IIzz + lrrccrrυυyy − lrr2ccrrrr IIzzυυxx .
cos(δδ) ≈ 1
ssssss(δδ) ≈ 0
tan−1(θθ) ≈ θθ
̇υυyy =
ccyy δδ − tan−1 υυyy + lyyrr υυxx cos(δδ) − ccrr tan−1 υυyy − lrrrr υυxx − FFxxyyssssss(δδ)
mm − vvxxrr
̇rr =
lyyccyy δδ − tan−1 υυyy + lyyrr υυxx cos δδ + lrrccrr tan−1 υυyy − lrrrr υυxx + llyyFFxxyyssssss(δδ)
IIzz

2. Re-group by variables
̇rr = llrrccrr − llyyccyy
IIzzvvxx
vvyy +
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
rr + llyyccyy
IIzz
δδ
̇υυyy = −(ccyy + ccrr) mmvvxx vvyy + llrrccrr − llyyccyy mmvvxx − vvxx rr + ccyy mm δδ
Linearized dynamic bicycle model
̇υυyy = −ccyyυυyy − ccyylyyrr mmυυxx + ccyyδδ mm + −ccrrυυYY + ccrrlrrrr mmυυxx − υυxxrr
̇rr =
−lyyccyyυυyy − lyy 2ccyyrr
IIzzυυxx
+ lyyccyyδδ IIzz + lrrccrrυυyy − lrr2ccrrrr IIzzυυxx .

3. Re-write into state space equation by using state X = vvyy rr
̇rr = llrrccrr − llyyccyy
IIzzvvxx
vvyy +
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
rr + llyyccyy
IIzz
δδ
̇vvyy = −(ccyy + ccrr) mmvvxx vvyy + llrrccrr − llyyccyy mmvvxx − vvxx rr + ccyy mm δδ
̇vvyy
̇rr =
−(ccyy + ccrr)
mmvvxx
llrrccrr − llyyccyy
mmvvxx
− vvxx
llrrccrr − llyyccyy
IIzzvvxx
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
vvyy
rr +
ccyy
mm
llyyccyy
IIzz
δδ
Linearized dynamic bicycle model

Linearized Dynamic Model of Lateral Vehicle Motion
If we use state XX =
yy
̇yy
ψψ
̇ψψ
,  input δδ,
rewrite in state space model ̇XX = AAXX + BBδδ, it is
dd
dddd
yy
̇yy
ψψ
̇ψψ
=
0 1 0
0 −(ccyy + ccrr) mmvvxx 0
0 0 0
0
llrrccrr − llyyccyy
mmvvxx
− vvxx
1
0 llrrccrr − llyyccyy
IIzzvvxx
0
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
yy
̇yy
ψψ
̇ψψ
+
0
ccyy
mm
0
llyyccyy
IIzz
δδ
̇vvyy
̇rr =
−(ccyy + ccrr)
mmvvxx
llrrccrr − llyyccyy
mmvvxx
− vvxx
llrrccrr − llyyccyy
IIzzvvxx
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
vvyy
rr +
ccyy
mm
llyyccyy
IIzz
δδ

Model Parameter Identification
Unlike the previous models, the dynamic bicycle model has parameters that are not as convenient
to directly measure. However, a workable estimate can be obtained using commonly available
tools, such as utilizing four scales under each wheel:
C.G. estimation:
Vehicle’s moment of inertia is approximated by treating the vehicle as two point masses joined
by a mass-less rod:
lyy = LL(1 − mmyy mm )
lyy = LL(1 − mmrr mm )
mm = mmyyrr + mmyyll + mmrrrr + mmrrll
mmyy = mmyyrr + mmyyll
mmrr = mmrrrr + mmrrll
IIZZ = mmyylyy 2 + mmrrlrr2

Cornering stiffness parameters: a constant of describing the slope in the most linear region of
the data at a nominal normal force.
Example of lateral force tire data: the slip angle of the tire
changes nonlinearly as the lateral force on the tire changes
Linear approximation of the lateral force tire data
Model Parameter Identification

Model Parameter Identification
Cornering stiffness parameters: when the detailed data is not readily available, a method to
estimate it is required.
̇υυyy =
−ccyy tan−1 υυyy + lyyrr υυxx − δδ cos(δδ) − ccrrtan−1 υυyy − lrrrr υυxx
mm − υυxxrr
̇rr =
−lyyccyy tan−1 υυyy + lyyrr υυxx − δδ cos δδ + lrrccrrtan−1 υυyy − lrrrr υυxx
IIzz
̇vvyy + vvxxrr = −lyyrr − vvyy mmvvxx + δδ mm ccyy + lrrrr − vvyy mmvvxx ccrr
̇rr =
− lyyυυyy + lyy 2rr
IIzzυυxx
+ lyyδδ IIzz ccyy + lrrvvyy − lrr2rr IIzzυυxx ccrr

A least squares problem!
Model Parameter Identification
Cornering stiffness estimation:
Assuming that ̇vvyy and ̇rr are not directly measured, and that vv and rr are available. Use Euler
method, rewrite
̇vvyy + vvxxrr = −lyyrr − vvyy mmvvxx + δδ mm ccyy + lrrrr − vvyy mmvvxx ccrr
̇rr =
− lyyυυyy + lyy 2rr
IIzzυυxx
+ lyyδδ IIzz CCyy + lrrvvyy − lrr2rr IIzzυυxx ccrr
in a discrete form:
where kk is an index of the measurement set and ∆dd is the time between measurement sets.
vvyy kk + 1 − vvyy kk + vvxx kk rr kk ∆dd = −lyyrr kk − vvyy(kk) mmvvxx(kk) + δδ(kk) mm Δddccyy + lrrrr kk − vvyy(kk) mmvvxx(kk) Δddccrr
rr kk + 1 − rr kk =
− lyyvvyy kk + lyy 2rr(kk)
IIzzvvxx(kk) + lyyδδ(kk) IIzz ∆ddccyy + lrrvvyy kk − lrr2rr(kk) IIzzvvxx(kk) ∆ddccrr

Rewrite into the following form:
Model Parameter Identification
Cornering stiffness estimation: A least squares problem!
The least squares formulation then follows as
The best results are obtained when the lateral force on the tires are moderate (without exciting the
suspension too much) and continuously varying throughout the data collection.
AA = BB ccyy ccrr

BACKGROUND
Linear Optimal Control

Linear Quadratic Regulator (LQR)
What is the “best” way of going to work?
time/trip money/trip
20 min $7
75 min $0
30 min $2
4 min $400

Q time/trip R money/trip Cost
1 20 min 1 $7 27
1 75 min 1 $0 75
1 30 min 1 $2 32
1 4 min 1 $400 404
Linear Quadratic Regulator (LQR)
What is the “best” way of going to work?
Cost: JJ = QQ × ddssmmtt + RR × mmmmssttyy

Q time/trip R money/trip Cost
30 20 min 1 $7 607
30 75 min 1 $0 2250
30 30 min 1 $2 902
30 4 min 1 $400 520
Linear Quadratic Regulator (LQR)
What is the “best” way of going to work?
Cost: JJ = QQ × ddssmmtt + RR × mmmmssttyy
High cost

Q time/trip R money/trip Cost
1 20 min 40 $7 300
1 75 min 40 $0 75
1 30 min 40 $2 110
1 4 min 40 $400 16004
Linear Quadratic Regulator (LQR)
What is the “best” way of going to work?
Cost: JJ = QQ × ddssmmtt + RR × mmmmssttyy
High cost

Q time/trip R money/trip Cost
2 20 min 10 $7 110
2 75 min 10 $0 150
2 30 min 10 $2 80
2 4 min 10 $400 4008
Linear Quadratic Regulator (LQR)
Cost: JJ = QQ × ddssmmtt + RR × mmmmssttyy
What is the “best” way of going to work?

Q time/trip R money/trip Cost
1 20 min 5 $7 55
1 75 min 5 $0 75
1 30 min 5 $2 40
1 4 min 5 $400 2004
Linear Quadratic Regulator (LQR)
What is the “best” way of going to work?
Cost: JJ = QQ × ddssmmtt + RR × mmmmssttyy

Linear Quadratic Regulator (LQR)
A system is described by the standard linear state space model:
̇xx = AAxx + BBBB
yy = CCxx
Area under the
curve indicates
the total "cost"
of bringing
state to 0
We don’t want negative
value to subtract the
sum​. Therefore, we sum
the square value of the
state
The objective is to bring the non-zero initial state to zero in the infinite time horizon.
The cost function takes the quadratic form:
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd

• qqii are relative weightings among xxii.
• if qq1 is bigger than qq2, there is higher penalty/price on error xx1 than xx2, and control will try to
make smaller than, vice versa.
The same can be said on BBTTRRBB = rr1uu1 2 + rr2uu2 2 + ⋯ + rrmmuumm2 .
Where qqii ≥ 0, ss = 1, 2, ⋯ , ss and rrii > 0, ss = 1, 2, ⋯ , mm.
Linear Quadratic Regulator (LQR)
The matrices QQ and RR appear most often in diagonal form. Though there is no inherent restriction
to such a form,
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd
Note from xxTTQQxx = qq1xx1 2 + qq2xx2 2 + ⋯ + qqnnxxnn2,

• The weighting factors qq ≥ 0 and rr > 0 express the relative importance of keeping xx and uu near
zero.
LQR: a scalar example
For the plant: ̇xx = xx + uu, xx 0 ≠ 0,
we want to regulate the state to xx = uu = 0.
• Assume that we do not wish to apply any more control effort than is necessary.
• For example, we might wish to avoid saturation of the control elements or to use as little power as possible.
Thus we should keep uu as well as xx near zero.
The following extension of the integral squares error (ISE) index expresses this mathematically:
JJ = 1 2 � 0 ∞ qqxx2 + rruu2 dddd

• Let  uu = −KKxx, rr = 1
• Then we have
• Its solution for constant KK is xx dd = xx 0 tt− KK−1 tt.
• And the system is stable for KK > 1. Substitute xx(dd) into JJ, we have:
• To minimize JJ for fixed qq and xx(0), we let
∂∂JJ
∂∂KK = 0, this gives KK2 − 2KK − qq = 0.
Its roots are: KK1 = 1 + 1 + qq, KK2 = 1 − 1 + qq.
LQR: a scalar example
The optimal control is to find the control law that minimizes this JJ.
JJ = 1 2 � 0 xx qqxx2 + uu2 dddd = 1 2 qq + KK2 � 0 ∞ xx2dddd
̇xx = xx − KKxx = − KK − 1 xx
JJ = 1 2 (qq + KK2)xx2 0 � 0 ∞ tt−2 KK−1 tt dddd = qq + KK2 4 KK − 1 xx2(0)

For a minimum we require that ∂∂2JJ/∂∂2KK ≥ 0, this implies that KK − 1 ≥ 0. Because qq ≥ 0,
KK1, will satisfy this condition. In this case, xx(dd) → 0 and JJ has a minimum value of
• The larger qq is, the larger will be the gain KK, and the faster will
xx dd approach zero.
• However, the peak magnitude of uu will be larger.
• The parameter qq is selected to achieve a compromise between
these effects. We will indicate a general procedure for doing this.
LQR: a scalar example
Finally, we note that the design problem has been transformed into one of selecting a value for qq.
JJmmiinn = 1 2 1 + 1 + qq xx2(0)
KK1 = 1 + 1 + qq
xx dd = xx 0 tt− KK−1 tt
uu = −KKxx
It says that the value of KK that minimizes J must be such that the closed-loop system will be stable.

For a LQR problem defined as
The closed loop system is: ̇xx = AA − BBBB xx = AAccxx .
We assume that BB is such that this system is stable.
Cost function
Will bring xx ∞ → 0 and u ∞ → 0.
Let’s bring BB = −BBxx Into cost function, we have
System State feedback
LQR: General Solution (Raccati Equation)
̇xx = AAxx + BBBB
yy = CCxx BB = −BBxx
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd
JJ = 1 2 � 0 ∞ xxTT QQ + BBTTRRBB xx dddd

JJ = 1 2 � 0 ∞ xxTT QQ + BBTTRRBB xx dddd
Let PP, an ss × ss symmetric matrix, and
dd
dddd xxTTPPxx = −xxTT QQ + BBTTRRBB xx
So that we have
JJ = − 1 2 � 0 ∞ dd dddd xxTTPPxx
= − 1 2 xxTT ∞ PPxx ∞ − xxTT 0 PPxx 0
= 1 2 xxTT 0 PPxx 0
LQR: General Solution (Raccati Equation)

Let PP, an ss × ss symmetric matrix, and
dd
ddtt xxTTPPxx = −xxTT QQ + BBTTRRBB xx
Differentiate both sides, we will have
̇xxTTPPxx + xxTTPP ̇xx + xxTTQQxx + xxTTBBTTRRBBxx = 00
We know the closed loop system is: ̇xx = AA − BBBB xx = AAccxx
xxTTAAccTTPPxx + xxTTPPAAccxx + xxTTQQxx + xxTTBBTTRRBBxx = 00
xxTT AAccTTPP + PPAAcc + QQ + BBTTRRBB xx = 00
This is a quadratic form, only have solution when AAccTTPP + PPAAcc + QQ + BBTTRRBB = 00
AA − BBBB TTPP + PP AA − BBBB + QQ + BBTTRRBB = 00
AATTPP + PPAA + QQ + BBTTRRBB − BBTTBBTTPP − PPBBBB = 00
Let BB = RR−11BBTTPP, we have AATTPP + PPAA + QQ + BBTTRR(RR−11BBTTPP) − BBTTBBTTPP − PPBB(RR−11BBTTPP) = 00
This equation is called the Algebraic Riccati Equation (CARE).
LQR: General Solution (Raccati Equation)
AATTPP + PPAA + QQ = PPBBRR−11BBTTPP

For a LQR problem defined as
The closed loop system is: ̇xx = AA − BBBB xx = AAccxx .
Cost function
Control law: BB = −BBxx = −RR−11BBTTPPxx,  will bring xx ∞ → 0 and u ∞ → 0
where AATTPP + PPAA + QQ = PPBBRR−11BBTTPP
that is, the optimal control law is a linear feedback of the state vector xx, as assumed.
LQR: General Solution (Raccati Equation)
̇xx = AAxx + BBBB
yy = CCxx State feedback BB = −BBxxSystem
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd

Case study: LQR tuning
m
x
f
m
x0
f
Consider a simple mass system (with friction bb) connected to a linear motor to maintain its position
(e.g. a UAV hovering at a fixed position).
At time dd = 0, a disturbance (wind) makes the mass block to displace to new location xx0. We
would like to design a LQR controller to make the mass block move back to its original location in
an “optimal” way.
We choose system states to be , therefore, the state space representation of the system can be
written as:
̇xx1
̇xx2 =
0 1
0 − bb mm xx1 xx2 + 0 1 mm ff

Case study: LQR tuning
Let QQ = 1 0 0 1 , we choose different RR
• When RR = 10
• Penalty on control effort is large  Less control effort is used  slower response
• When RR = 1
• Penalty on control effort is small  More control effort is used  faster response
Position error response to initial condition Control effort
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd

Case study: LQR tuning
Let RR = 1, we choose different QQ
• When QQ = 10 0 0 1
• Penalty on position error > Penalty on speed error  faster response
• When QQ = 1 0 0 1
• Penalty on position error = Penalty on speed error  slower response
Position error response to initial condition Speed error response to initial condition
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd

From continuous time to discrete time

Continuous time model to discrete time model
̇xx = AAxx + BBuu xx kk + 1 = Addxx kk + BBdduu kk
yy = CCxx yy(kk) = CCddxx kk
• Where AAdd = ttAA∆tt, BBdd = ∫0 ∆tt ttAAττddττ BB
• How to calculate ttAAtt? ttAAtt = LL−1( ssII − AA −1)
zero order hold
From Continuous Time to Discrete Time

Apply LQR in this situation, we have
Where BB = (RR + BBdd TT PPBBdd)−1 BBdd TT PPAAdd.
Objective cost function to be minimized by the control is
JJ = �
kk=0
∞
xxTT kk QQxx kk + BBTT kk RRBB(kk)
where PP satisfies the matrix difference Riccati equation (DARE)
PP = AAdd TT PPAAdd − AAdd TT PPBBdd(RR + BBdd TT PPBBdd)−1 BBdd TT PPAAdd + QQ
• QQ is a diagonal weighting matrix with an entry for each state corresponding to the performance
aspects contributing to the cost function and RR is weighting value corresponding to the control
effort contributing to the cost function.
Discrete time LQR
BB∗ kk = −BBxx(kk)
https://stanford.edu/class/ee363/lectures/dlqr.pdf

Linear Quadratic Regulator (LQR) Summary
• LQR has a neat solution: linear state feedback
• LQR is about easiest to solve among all optimal control problems
• LQR provides means for tuning.
• LQR guarantees a good robustness (phase marge > 60 degrees)
What is LQR?
• LQR represents a class of control problems well: balance/tradeoff between minimization of
system errors and minimization of control efforts
Why LQR?
JJ = 1 2 � 0 ∞ xxTTQQxx + BBTTRRBB dddd
BB = RR−11BBTTPP

Trajectory tracking with LQR

Dynamic Bicycle Model in path coordinates
CC
Path Coordinates Model (Error dynamics)
For path tracking, it is useful to express the bicycle model with respect to the path function of its
length ss and with the constant longitudinal velocity assumption.
We can choose xx = ttcccc ̇ttcccc ttθθ ̇ttθθ
TT
as our system state and u = δδ .
• ttcccc: Orthogonal distance of the C.G. to the nearest path waypoint;
• ̇ttcccc: Relative speed between vehicle C.G and path;
• ttθθ: Heading/Yaw difference between vehicle and path,
ttθθ = θθ − θθpp(ss)
• ̇ttθθ: Relative yaw rate between vehicle C.G and path,
̇ttθθ = rr − rr(ss)
where rr ss = ̇θθ(ss) is the yaw rate derived from the path

Dynamic Bicycle Model in path coordinates
Path Coordinates Model (Error dynamics)
̇ttcccc = υυyy + υυxx tan(θθ − θθpp(ss))
= υυyy + υυxx tan(ttθθ)
With the constant longitudinal velocity assumption,
Thus, the acceleration of C.G. is:
̈ttcccc = ̇vvyy + vvxxrr − ̇vvyy ss
= ̇vvyy + vvxx(rr − rr(ss))
= ̇vvyy + vvxx ̇ttθθ.
CC

Dynamic Bicycle Model in path coordinates
Path Coordinates Model (Error dynamics) (Cont'd)
̇rr = llrrccrr − llyyccyy
IIzzvvxx
vvyy +
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
rr + llyyccyy
IIzz
δδ
̇vvyy = −(ccyy + ccrr) mmvvxx vvyy + llrrccrr − llyyccyy mmvvxx − vvxx rr + ccyy mm δδ
υυyy = ̇ttcccc − υυxx sin(ttθθ)
̇vvyy = ̈ttcccc − vvxx ̇ttθθ
Convert lateral dynamic to error dynamics:
Recall part 1
θθ = ttθθ + θθpp (ss)
rr = ̇ttθθ + rr(ss)
̇rr = ̈ttθθ + ̇rr(ss)

Path Coordinates Model (Error dynamics) (Cont'd)
̇rr = ̈ttθθ + ̇rr(ss) = llrrccrr − llyyccyy IIzzvvxx ( ̇ttcccc − υυxxttθθ) + −(lyy 2ccyy + lrr2ccrr) IIzzvvxx ( ̇ttθθ + rr(ss)) + llyyccyy IIzz δδ
̈ttθθ = llrrccrr − llyyccyy IIzzvvxx ̇ttcccc + llrrccrr − llyyccyy IIzz ttθθ + − lyy 2ccyy + lrr2ccrr IIzzvvxx ̇ttθθ + rr ss + llyyccyy IIzz δδ − ̇rr(ss)
̇vvyy = ̈ttcccc − vvxx ̇ttθθ = − ccyy + ccrr mmvvxx ( ̇ttcccc − υυxxttθθ) + llrrccrr − llyyccyy mmvvxx − vvxx ( ̇ttθθ + rr(ss)) + ccyy mm δδ
̈ttcccc = − ccyy + ccrr mmvvxx ̇ttcccc + ccyy + ccrr mm ttθθ + llrrccrr − llyyccyy mmvvxx ̇ttθθ + llrrccrr − llyyccyy mmvvxx − vvxx rr ss + ccyy mm δδ
̇rr = llrrccrr − llyyccyy
IIzzvvxx
vvyy +
−(lyy 2ccyy + lrr2ccrr)
IIzzvvxx
rr + llyyccyy
IIzz
δδ
̇vvyy = −(ccyy + ccrr) mmvvxx vvyy + llrrccrr − llyyccyy mmvvxx − vvxx rr + ccyy mm δδ

From the first section, we have the linear lateral dynamic model.
Rewrite it as: ̇xx = AAxx + BB1δδ + BB2rrdddddd, where xx = ttcccc ̇ttcccc ttθθ ̇ttθθ
TT
.
AA =
0
0
0
0
1
− ccyy + ccrr
mmvv
0
llrrccrr − llyyccyy
IIzzvv
0
ccyy + ccrr
mm
0
llrrccrr − llyyccyy
IIzz
0
llrrccrr − llyyccyy
mmvv
1
−
llyy 2ccyy + llrr2ccrr
IIzzvv
, BB11 =
0
ccyy
mm
0
llyyccyy
IIzz
, BB2 =
0
llrrccrr − llyyccyy
mmvv − vv
0
−
llyy 2ccyy + llrr2ccrr
IIzzvv
Basic work flow:
• Check the controllability matrix has full rank: BB1, AABB1, AA2BB1, AA3BB1 .
• Convert the continuous time system to discrete time.
xx(kk + 11) = AAddxx(kk) + BB1ddδδ(kk) + BB2ddrrdddddd(kk)
• Use the full state feedback law: δδ = −BBxx = −kk1ttcccc − kk2 ̇ttcccc − kk3 ttθθ − kk4 ̇ttθθ.
Trajectory tracking with LQR

Trajectory tracking with LQR
Apply LQR in this situation, we have
δδ∗ kk = −BBxx(kk)
Where BB = (RR + BBdd TT PPBBdd)−1 BBdd TT PPAAdd.
Objective cost function to be minimized by the control is
JJ = �
kk=0
∞
xxTT kk QQxx kk + δδ kk RRδδ(kk)
where PP satisfies the matrix difference Riccati equation
PP = AAdd TT PPAAdd − AAdd TT PPBBdd(RR + BBdd TT PPBBdd)−1 BBdd TT PPAAdd + QQ
• QQ is a diagonal weighting matrix with an entry for each state corresponding to the performance
aspects contributing to the cost function and RR is weighting value corresponding to the control
effort contributing to the cost function.

• The Linear Quadratic Regulator (LQR) method can be used with the dynamic bicycle model to
design a path tracker. The model and resulting control law are easy to understand and
implement.
• Tuning the LQR tracker is more complicated because the solution to the optimal control
problem must be solved to obtain the gains.
• Curvy road performance is not that good. The dynamic bicycle model approximates the lateral
dynamics of the vehicle, but in order to enable the use of linear control techniques the path
coordinate model is linearized about the forward direction. In other words, the model excludes
the non-linear path dynamics and best approximates a vehicle following a straight path.
LQR summary

Trajectory tracking with Preview Control

• What if the path looks like this: a U-turn, can
the previously designed LQR handle it?
• How would a human drive handle U-turn?
 Starts to prepare before reaching the U-turn
• Why not use all available information on path
but only look at "current"?
• "Best" utilizing all existing knowledge: a
preview of the path ahead of the vehicle.
Trajectory tracking with Preview Control
Why preview control?
Dynamic Bicycle Model in path coordinates

Where xx(kk) = yy(kk) ̇yy(kk) ψψ(kk) ̇ψψ(kk) TT and AAdd, BBdd, CCdd, DDdd stand for the discretized vehicle
model.
The lateral profile of the path is considered in discrete sample value form, with sample values from
past observations of the path ahead being stored as states of the full vehicle/path system.
Trajectory tracking with Preview Control
1. Translated vehicle lateral dynamics the state space to the discrete time-form:
̇xx t = AAvvxx dd + BBvvδδ dd
yy dd = CCvvxx dd + DDvvδδ(dd)
xx kk + 1 = AAddxx kk + BBddδδ kk
y kk = CCddxx kk + DDddδδ(kk)
⇓

As the vehicle moves forward in time, the previous preview reference will be discard and a new set
of preview reference can be obtained based on path planning module at each sampling time.
The preview reference yyrr can be found as:
Trajectory tracking with Preview Control
2. The Reference Path Preview Model:
yyrr kk + 1 = AArryyrr kk + BBrr yyrrNN
vvxxTTdd
Current road angle =(yyrr1 − yyrr0)/vvxxTTdd

Where �XX = yy ̇yy ψψ ̇ψψ yyrr0 yyrr1 ... yyrrNN TT.
The cost function is:
JJ = �
kk=0
NN
�XXTT kk RR1 �XX kk + RR2δδ2(kk)
Trajectory tracking with Preview Control
3. Augmented model: the dynamic bicycle model and online path preview model is coupled
by the QP (Quadratic Programming) cost function. The model is:
�XX kk + 1 = �AA�XX kk + �BBδδ + �BBrryyrrNN
�AA = AAdd 0 0 AArr , �BB = BBdd 0 , �BBrr = 0 BBrr

Use cost function to link the vehicle model and road model:
JJ = ∑kk=0 NN �XXTT kk RR1 �XX kk + RR2δδ2(kk) ⟹ JJ = ∑kk=0 NN �XXTT kk CCTTQQCC�XX kk + RR2δδ2(kk)
RR1 = CCTTQQCC;  QQ = ddssaadd qq1 qq2 ; CC = 1 0 0 0 − 1 0 0 0 ⋯ 0 0 0 1 0 1 vvxxTTss −1 vvxxTTss 0 0 ⋯ 0
Trajectory tracking with Preview Control
CC�XX kk = 1 0 0 0 − 1 0 0 0 ⋯ 0 0 0 1 0 1 vvxxTTss −1 vvxxTTss 0 0 ⋯ 0 yy(kk) ̇yy(kk) ψψ(kk) ̇ψψ(kk) yyrr0(kk) yyrr1(kk) ... yyrrNN(kk) TT
=
yy(kk) − yyrr0(kk)
ψψ(kk) −
yyrr1(kk)−yyrr0(kk)
vvxxTTss
= ttyy(kk) ttφφ(kk)
vvxxTTdd
Current road angle =(yyrr1 − yyrr0)/vvxxTTdd

The steering angle will be
δδoopptt = −BB�XX kk ,
where BB = (RR2 + �BBTTPP�BB)−1 �BBTTPP�AA,
where PP satisfies the discrete-time-Riccati equation (DARE),
Recall the continuous time Algebraic Riccati Equation (CARE/ARE),
Where KK = RR−11BBTTPP
and where PP satisfies  00 = PPAA + AATTPP − PPBBRR−11BBTTPP + QQ.
Trajectory tracking with Preview Control
PP = �AATTPP�AA − �AATTPP�BB RR + �BBTTPP�BB −1 �BBTTPP�AA + CCTTQQCC.

The final problem convert to
JJ = ∑kk=0 NN �XXTT kk CCTTQQCC�XX kk + RR2δδ2(kk)
QQ = ddssaadd qq1 qq2
CC�XX kk = ttyy ttφφ
where,
qq1 : the weights corresponding to the performance of lateral reference tracking,
qq2 : the weights corresponding to the performance of orientation reference tracking.
Trajectory tracking with Preview Control

Cost function:
JJ = �
kk=0
NN
�XXTT kk CCTTQQCC�XX kk + RR2δδ2(kk)
QQ is the weight on vehicle tracking error. It is used to avoid the positions that are not suitable for
the vehicle. Therefore, if to track the preplanned reference is desired, the weight in QQ will be
heavier.
Use case: For environments with strict constraints, such as static obstacle, narrow road with curb.
RR2 is the weight on control effort (steering angle). This may help the vehicle to balance the
unexpected disturbance. Therefore, if it is required to be more robust, the weighted in RR2 will be
heavier.
Use case: Highway driving.
How to tune Preview Control in different scenarios

1. Work well in rapid change curvy road: The idea is that if a rapid change in curvature is known
ahead of time the tracker can react earlier to minimize error. The proactive nature of the
Preview method often sacrifices some error entering a curve to minimize the overall error
through the curve.
2. This approach results in similar performance as Model Predictive Control (MPC) under certain
circumstances, but using less computational resources. It is a little more complicated than the
LQR method, but it is still easy to understand and implement.
Preview control summary
The Optimal Preview method provides the LQR method with a lookahead, or preview, of the
upcoming path.

Different controller comparison

Controller name Cross-track error (Overshoot) Planner requirement Robustness Suitable Application
Pure Pursuit High steady state error (high speed) No High Slow driving; discontinuous path
Stanley Method Better than PP but still when speed increase, error increase Continuous Mid Smooth high speed; Parking
LQR Large error in the curvy road, good tracking in straight road Continuous Low High way drive
Preview Control Good tracking performance with the preview information. Low Mid High way and urban drive
Different controller comparison

Thanks for Listening

## 推荐学习资源

- [Modern Robotics 教材](https://modernrobotics.northwestern.edu/)
- [MPC 综述 (arXiv:1907.06709)](https://arxiv.org/abs/1907.06709)
- [Drake 官方文档](https://drake.mit.edu/)
- [Control-Limited Differential Dynamic Programming](https://ieeexplore.ieee.org/document/6907261)
- [MIT Underactuated Robotics 课程](https://underactuated.csail.mit.edu/)

## 关联技能点

→ `cost-ctrl`、`traj-pred`、`ad-trajopt`、`humanoid`、`algo-adv`、`decision`

