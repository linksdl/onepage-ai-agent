+++
# 发布副本：由 scripts/sync.py 从 sources/content/ 生成【勿手改】
title = "决策规划"
skill_id = "decision"
level = "高阶"
status = "planned"
date = "2026-12-14"
updated = "2026-12-14"
updated_at = "2026-12-14 00:09"
version = 5
description = "决策规划：行为决策、POMDP 建模、时空联合规划，自动驾驶从预测到轨迹的桥梁，含对比表与面试追问链。"
math = false
+++

# 决策规划

> **等级**：高阶 ｜ **子领域**：预测与决策 ｜ **技能 ID**：`decision`

## 技能概述

自动驾驶的决策层位于**预测之后、轨迹规划之前**：综合感知与预测结果，决定"**我要做什么**"（跟车、换道、超车、让行、停车），再交给规划层生成具体轨迹（见 `ad-trajopt`）。核心难点是**不确定性**（感知/预测不完美、他车意图未知）与**多目标权衡**（安全、效率、舒适、合规），因此常用 **POMDP**（部分可观测马尔可夫决策过程）建模。时空联合规划则把"何时做什么（行为/纵向）"与"走哪条路（横向/空间）"联合优化，避免分层决策的次优。

主线：**行为决策 → POMDP 建模 → 规则/学习决策 → 时空联合规划 → 与规划控制衔接**。

```mermaid
flowchart TD
    A[感知+预测结果] --> B[行为决策<br/>跟车/换道/让行]
    B --> C[POMDP 建模<br/>信念状态+奖励]
    C --> D[决策方法<br/>规则/搜索/学习]
    D --> E[时空联合规划<br/>横纵耦合]
    E --> F[轨迹 → 控制]
    G[不确定性] --> C
```

## POMDP 建模

POMDP $\langle S,A,O,T,Z,R,\gamma\rangle$：状态、动作、观测、转移、观测模型、奖励、折扣。相比 MDP，智能体只能看到**观测 o**（信念 $b(s)=P(s|历史)$），在信念空间决策。

- **适用性**：自动驾驶天然部分可观测——他车真实意图、感知噪声、遮挡都未知，用信念状态比点估计更鲁棒；
- **求解**：精确 POMDP 求解昂贵（连续空间），工程上用近似——基于采样（POMCP）、MCTS、或把信念简化为概率分布/场景集；
- **奖励设计**：安全（碰撞惩罚，见 `safety-layer`）+ 效率（速度/进度）+ 舒适（加速度/jerk）+ 合规，多目标加权；
- **价值**：提供在不确定性下做鲁棒决策的原则框架（见 `ad-proc`、`rl-agent`）。

## 行为决策方法

| 方法 | 思路 | 特点 |
| --- | --- | --- |
| 规则/状态机 | 预定义驾驶状态与切换条件 | 可解释、可控，难覆盖长尾 |
| 效用/代价评估 | 给候选行为打分选最优 | 系统化，依赖代价设计 |
| 搜索/MCTS | 展开未来可能序列搜索 | 处理交互，计算重 |
| 学习式 | 模仿/RL 学决策（见 `rl-agent`） | 处理复杂场景，可解释性差 |
| POMDP | 信念空间规划 | 鲁棒但复杂 |

工程上常**混合**：规则兜底 + 学习/优化在 ODD 内做细粒度决策（见 `ad-safety`、`safety-layer`）。

## 时空联合规划

传统分层：先定行为（横向换道与否）+ 再定速度（纵向），可能次优（换道时机与速度耦合）。**时空联合规划**把横向路径与纵向速度在一个优化问题里联合求解（ST 图、时空走廊、联合轨迹优化），能更好处理动态障碍与交互（见 `ad-trajopt`、`behavior-pred`）。代价是问题维度高、实时性挑战大。

## 工程要点

- **可解释与可审计**：决策要能追溯"为何选此行为"（见 `ad-interpret`）；
- **安全兜底**：决策结果经安全层校验，违规则修正/降级（见 `safety-layer`）；
- **交互博弈**：决策要考虑他车对自身行为的反应（见 `behavior-pred`、`closed-loop-eval`）；
- **实时性**：决策周期有限，复杂方法要在预算内（见 `deploy-codesign`）。

## 面试追问链

1. **Q**：为什么自动驾驶用 POMDP 而不是普通 MDP？
   **A**：自动驾驶部分可观测——他车意图、遮挡、感知噪声使真实状态不可直接获得。POMDP 用信念状态（状态的概率分布）决策，比基于点估计的 MDP 更鲁棒。
2. **Q**：行为决策和轨迹规划的分工？
   **A**：决策回答"做什么"（跟车/换道/让行等高层行为），规划回答"具体怎么走"（生成满足约束的平滑轨迹）。决策是规划的意图输入，规划是决策的几何实现。
3. **Q**：时空联合规划相比分层规划好在哪？
   **A**：分层把横向（走哪条路）和纵向（多快）分开，可能次优（换道时机与速度强耦合）。联合优化在一个问题里同时决定时空轨迹，处理动态障碍与交互更优，但维度和实时性挑战大。
4. **Q**：为什么决策层还要规则兜底？
   **A**：学习/优化方法在长尾场景可能给出不安全或违规决策。规则层提供与模型无关的硬约束（交规、安全距离），确保决策不越界（见 `safety-layer`、`ad-safety`）。

<!-- course-full-migration:autodrive:规划控制理论-实战课程-88f17b86 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 20230718-规划控制理论&实战课程-ok · 第三章 planning_algorithm_framework

Planning Algorithm Framework
自动驾驶之心

Outline
自动驾驶之心
• Decoupling Strategy
• Overview
• Path Planning
• Speed Planning
• Coupling Strategy
• Overview
• Behavior Planning
• Trajectory Planning

Decoupling Strategy
自动驾驶之心

Overview
自动驾驶之心
• Path Planning
• Assuming the environment is “static” , project obstacles onto the
reference path, and plan a path to avoid them.
• Speed Planning
• Given a fixed path, project static/dynamic obstacles onto the station-
time graph, and plan a speed profile in st graph.
Path-Speed Decoupling Strategy Base Idea

Path Planning Overview
自动驾驶之心
• Based on the current “static” environment, generate
a path boundary to describe the passable area.
Generally, it is a convex set to ensure the quality of
optimization.
• We can do path planning both in Frenet Frame and
Cartesian Frame.
Path planning in cartesian frame
Path planning in frenet frame
Autonomous driving on curvy roads without reliance on frenet frame: A cartesian-based trajectory planning method[J]. IEEE Transactions on Intelligent Transportation Systems.
Autonomous vehicle motion planning via recurrent spline optimization[C]. 2021 IEEE International Conference on Robotics and Automation (ICRA).

Speed Planning Overview
自动驾驶之心
Example for understanding the station-time graph
• Projection : Based on the predicted information of
obstacles, Obstacles blocking the given path are
marked in red and orange.
• The high-order derivative information of s(t) is also
contained in the station-time graph.

Overview
自动驾驶之心
A Real-Time Motion Planner with Trajectory
Optimization for Autonomous Vehicles
Path set (quartic curvature polynomial)
Speed set (cubic polynomial)
Trajectory planning framework

Overview
自动驾驶之心
Baidu Apollo EM Motion Planner
EM Iteration
EM FrameworkOnboard modules of the Apollo platform

EM Planner Path Planning
自动驾驶之心
• SL Projection
• The speed profile from the last cycle is used to estimate interactions with oncoming
and low-speed dynamic obstacles in the path optimizer.
• Based on the above projection process, we can assume a “static” environment for
path planning.
0s
1s 2s 3s 4s
1s2s
5s
3s4s
0s
5s

EM Planner Path Planning
自动驾驶之心
• DP Path Decision
• Multiple rows of points are sampled ahead of the ego vehicle. The interval distance between
rows of points depends on the speed, road structure, ...
• Points between different rows are smoothly connected by quintic polynomial edges.
• Given the lattice graph constructed by above process, we can use DP to find the optimal path
in the graph.
• Provide a rough path profile with feasible tunnels and obstacle nudge decisions.

EM Planner Path Planning
自动驾驶之心
• DP Path Decision : Calculate cost for each edge
Cost Function

自动驾驶之心
• QP Path Optimization
• DP path is suboptimal, Because the lattice graph does not fully cover the global
optimal solution.
• The quintic spline QP path step is a refinement of the dynamic programming path
step, which constructs a convex space.
EM Planner Path Planning

自动驾驶之心
• QP Path Optimization
• The guidance line in this step is the DP path, which provides an estimate of the
obstacle nudging distance.
• Using linearized constraints to consider the impact of heading approximately.
Objective Function
EM Planner Path Planning

EM Planner Speed Planning
自动驾驶之心
• Both static obstacle and dynamic obstacle trajectories
are projected on the path calculated by path planner to
construct the station-time graph.
• The task of speed planning is to find the optimal curve
s(t) in the station-time graph.
• ST Projection

EM Planner Speed Planning
自动驾驶之心
• Similar to in the path optimizer, finding a best speed profile
on the ST graph is a non-convex optimization problem.
• The DP result includes a piecewise linear speed profile, a
feasible convex region and obstacle speed decisions.
• DP Speed Decision
DP Speed Optimizer

EM Planner Speed Planning
自动驾驶之心
• Based on the discrete st grid, the derivatives are approximated
by the finite difference method.
• DP Speed Decision
DP Speed Optimizer
• The cost function is designed as :

EM Planner Speed Planning
自动驾驶之心
• The piecewise linear speed profile cannot satisfy dynamic
requirements, the spline QP step is needed to fill this gap.
• Similar to in the path optimizer, quintic spline-based quadratic
programming is used to generate a more refined profile.
• QP Speed Optimization

EM Planner Speed Planning
自动驾驶之心
• The objective function in quintic spline speed optimization
is designed as :
• QP Speed Optimization
• The linearized constraints is designed as :

Summary
自动驾驶之心
• DP + QP
• Use DP to search within a grid to reach a rough resolution.
• The DP results are used to generate a convex domain and guide QP.
• QP is used to search for the optimal solution in the convex region that
most likely contains global optima.

Defect of EM Planner
自动驾驶之心
• The process of dynamic programming is too time-consuming.
• DP needs to traverse all nodes in the graph to obtain the optimal solution.
• Compare to A*-based method, a good heuristic function can quickly guide the algorithm
to find the optimal solution.
• The speed planning in EM Planner is suboptimal.
• e.g. if the speed limit is position-dependent, the speed constraint corresponding to the
same timestamps will keep changing as the speed profile updated during optimization,
which makes the problem non-convex.
Speed planning in dynamic environments over a fixed path for autonomous vehicles[C]. 2022 IEEE International Conference on Robotics and Automation (ICRA).

Coupling Strategy
自动驾驶之心

Overview
自动驾驶之心
• Behavior Planning
• Behavior planning targets at discovering diverse tactical maneuvers.
• Lane change decision (left/right lane change)
• Obstacle decision (left/right nudge, overtake/yield)
• Trajectory Planning
• Trajectory planning is for generating a local smooth and safe trajectory
within the corresponding spatio-temporal space.

自动驾驶之心
path-speed decoupling method Spatiotemporal coupling method
The animation is from QCrafts
Overview

Behavior Planning
自动驾驶之心
• Rule-based lane change decision
Diagram for the finite state machine
Rule-based lane change decision
• Pros
• Easy to implement
• Strong interpretability
• Cons
• Poor maintainability
• Poor extensibility
Zhang M, Li N, Girard A, et al. A finite state machine based automated driving controller and its stochastic optimization[C]//Dynamic Systems and Control Conference.

Behavior Planning
自动驾驶之心
• Trajectory-based lane change decision
• Not making explicit lane decisions, but planning trajectories based on
different target lanes, and ultimately make decision based on the
highest quality of the trajectory.
• Ensure the result of decision and trajectory planning consistent.
• More detailed information can be obtained from the result of trajectory
planning, which makes the decision more reasonable.
EM Framework
Base Idea

Behavior Planning
自动驾驶之心
• Obstacle decision
• Given the target lane, we should generate decision for both static and dynamic obstacles.
• Left/Right Nudge
• Overtake/Yield
• The decision result includes semantic label and spatiotemporal safety corridor, coarse-level trajectory, ...

Behavior Planning
自动驾驶之心
Sadat A, Ren M, Pokrovsky A, et al. Jointly learnable behavior and trajectory planning for self-driving vehicles[C]//2019 IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS). IEEE, 2019: 3949-3956.
• Obstacle decision
• The behavior module passes the optimal behavioral
decision b∗ and coarse-level trajectory τ∗ to the trajectory
planning stage.
• Score the sampled trajectories and select the trajectory
with the lowest cost as the result of  behavior planning.
• The behavior and trajectory module minimize the same
cost function with a same set of learned cost weights.

Behavior Planning
自动驾驶之心
Sadat A, Ren M, Pokrovsky A, et al. Jointly learnable behavior and trajectory planning for self-driving vehicles[C]//2019 IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS). IEEE, 2019: 3949-3956.
• Trajectory Sampler (two segment quartic polynomials)
• Longitudinal trajectories s(t) .
• Lateral Trajectories d(s) .
• Obstacle decision
Example sampled trajectories in a nudging scenario
• Unified Cost Function
• Obstacle
• Driving path and lane boundary
• Headway
• Yield
• Route
• Cost-to-go
• Speed limit, travel distance and dynamics

Behavior Planning
自动驾驶之心
Sadat A, Ren M, Pokrovsky A, et al. Jointly learnable behavior and trajectory planning for self-driving vehicles[C]//2019 IEEE/RSJ International Conference on Intelligent Robots
and Systems (IROS). IEEE, 2019: 3949-3956.
Behavioral decisions include obstacle side
assignment and lane information
• b∗ is encoded as the left and right lane boundaries, the
driving path, and the obstacle side assignment, which
determines whether an obstacle stays in the front, back,
left, or right to the self driving car at time step t.
• Obstacle decision

Behavior Planning
自动驾驶之心
• Search/Sampling-based obstacle decision
• Review the previous courses, we can also plan coarse trajectory(decision) through
other search-based (A*, DP, ...) methods and sampling-based methods , ...
Sampling-based method
Search-based method

Trajectory Planning
自动驾驶之心
• Input
• Reference path (target lane)
• Coarse trajectory
• Spatiotemporal safety corridor (obstacle decision)
• Output
• Trajectory t → (x, y, θ, v)
• Objectives
• Safety : collision-free with static/dynamic obstacles.
• Comfortable : the output trajectory is sufficiently smooth.
• Dynamic feasibility : can be executed by the controller.
• Spatiotemporal trajectory optimization
Kinematic bicycle model

Trajectory Planning
自动驾驶之心
Chen J, Zhan W, Tomizuka M. Constrained iterative lqr for on-road autonomous driving motion planning[C]. 2017 IEEE 20th International conference
on intelligent transportation systems (ITSC).
Chen J, Zhan W, Tomizuka M. Autonomous driving motion planning with constrained iterative LQR[J]. IEEE Transactions on Intelligent Vehicles
• Classic ILQR Formulation • Constraint ILQR Formulation
• Spatiotemporal trajectory optimization

Trajectory Planning
自动驾驶之心
• Objectives Function Design
Acceleration
Steering Angle
Velocity Tracking
Reference Tracking
Kinematic bicycle model
x
u

Trajectory Planning
自动驾驶之心
• Constraints Design
Acceleration Constraint
Steering Angle Constraint
Obstacle Avoidance Constraint
Kinematic bicycle model
x
u
Distance to polygon

Trajectory Planning
自动驾驶之心
• Convert hard constraint to soft constraint
Gu T. Improved trajectory planning for on-road self-driving vehicles via combined graph search, optimization & topology analysis[D]. Carnegie Mellon University.
• For constraint function: g x, u < 0, Using a penalty
function to punish the part that violates the constraint.
• For different types of constraints, choose penalty
functions with different degrees of punishment.
Examples of some convex modulation functions.

Trajectory Planning
自动驾驶之心
• Briefing to ILQR Algorithm
Tassa Y, Erez T, Todorov E. Synthesis and stabilization of complex behaviors through online trajectory optimization[C]//2012 IEEE/RSJ International Conference
on Intelligent Robots and Systems. IEEE, 2012: 4906-4913.
Cost function and discrete-time dynamics
The solution of the optimal control problem is
Define the cost-to-go function

Trajectory Planning
自动驾驶之心
• Briefing to ILQR Algorithm
Tassa Y, Erez T, Todorov E. Synthesis and stabilization of complex behaviors through online trajectory optimization[C]//2012 IEEE/RSJ International Conference
on Intelligent Robots and Systems. IEEE, 2012: 4906-4913.
Define the argument of the minimum

Trajectory Planning
自动驾驶之心
• Briefing to ILQR Algorithm
Tassa Y, Erez T, Todorov E. Synthesis and stabilization of complex behaviors through online trajectory optimization[C]//2012 IEEE/RSJ International Conference
on Intelligent Robots and Systems. IEEE, 2012: 4906-4913.
• Backward process to get the control modifications {k, K} in each step
• Forward process to generate the whole trajectory given initial state and {k, K}
Plugging the policy into Q(x, u) :

Trajectory Planning
自动驾驶之心
https://github.com/pparmesh/Constrained_ILQR
Car follow Overtake

Trajectory Planning
自动驾驶之心
• Use the result of the behavior module
0s
1s2s3s
1s 2s 3s0s
Spatiotemporal safety in a overtaking scenario
• We can constrain the trajectory within the spatiotemporal corridor which
generate from the output of behavior planning module.
• A convex feasible region makes the optimization more stable

Coupling Strategy Summary
自动驾驶之心
• Behavior Planning
• Lane decision
• Rule-based lane change decision
• Trajectory-based lane change decision
• Obstacle decision
• Search/Sampling based obstacle decision
• Trajectory Planning
• ILQR baesd spatiotemporal trajectory optimization

References
1. Fan H, Zhu F, Liu C, et al. Baidu apollo em motion planner[J]. arXiv preprint arXiv:1807.08048, 2018.
2. Xu W, Wei J, Dolan J M, et al. A real-time motion planner with trajectory optimization for autonomous vehicles[C]//2012 IEEE International
Conference on Robotics and Automation. IEEE, 2012: 2061-2067.
3. Xu W, Wang Q, Dolan J M. Autonomous vehicle motion planning via recurrent spline optimization[C]//2021 IEEE International Conference on
Robotics and Automation (ICRA). IEEE, 2021: 7730-7736.
4. Xu W, Dolan J M. Speed planning in dynamic environments over a fixed path for autonomous vehicles[C]//2022 International Conference on
Robotics and Automation (ICRA). IEEE, 2022: 3321-3327.
5. Zhang M, Li N, Girard A, et al. A finite state machine based automated driving controller and its stochastic optimization[C]//Dynamic Systems
and Control Conference. American Society of Mechanical Engineers, 2017, 58288: V002T07A002.
6. Sadat A, Ren M, Pokrovsky A, et al. Jointly learnable behavior and trajectory planning for self-driving vehicles[C]//2019 IEEE/RSJ
International Conference on Intelligent Robots and Systems (IROS). IEEE, 2019: 3949-3956.
7. Chen J, Zhan W, Tomizuka M. Constrained iterative lqr for on-road autonomous driving motion planning[C]//2017 IEEE 20th International
conference on intelligent transportation systems (ITSC). IEEE, 2017: 1-7.
8. Chen J, Zhan W, Tomizuka M. Autonomous driving motion planning with constrained iterative LQR[J]. IEEE Transactions on Intelligent
Vehicles, 2019, 4(2): 244-254.
9. Gu T. Improved trajectory planning for on-road self-driving vehicles via combined graph search, optimization & topology analysis[D]. Carnegie
Mellon University, 2017.
10. Tassa Y, Erez T, Todorov E. Synthesis and stabilization of complex behaviors through online trajectory optimization[C]//2012 IEEE/RSJ
International Conference on Intelligent Robots and Systems. IEEE, 2012: 4906-4913.
自动驾驶之心

Thanks

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-538c328c -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L7 FSM&BT

Autonomous Vehicle
Planning and Control
Wu Ning

Vehicle Behavior Planning
Session 7

Behavior planner/Decision making
• Behavior Planner concept
• Functionality and Challenges
• Common method
Rule based approaches
• Finite State Machine
• Behavior Tree
Machine Learning based approaches
• POMDP
• Pros and Cons
Outline

Behavior Planning
Determine high level actions:
● E.g. change lane now or later, stick to left or right lane, stop/go for crosswalk intersection
Behavioral Layer
Negotiate
Intersection
Unstructured
Environment
Parking
Maneuver
Lane
Following
Change
Lanes

• I/O
Behavior Planning
Localization
Perception
Map
Behavior Planner Motion Planning
Route Planning

Behavior Planning
Mechanisms of enforcing a behavior
● Limit search to subset of feasible configuration space (e.g. c-space only extends to stop sign)
● Set a local goal (e.g. current cycle plan goal to stop at stop sign)
● Set constraints for trajectory optimization (e.g. speed equal to 0 at stop sign)
● Set costs for trajectory selection (e.g. penalize trajectory running a stop sign)
● Set fake obstacles (e.g. virtual obstacle to prevent motion beyond stop sign)
How do these mechanisms affect completeness?
● Complete with respect to constrained problem, but not searching entire workspace

Behavior Planning
Mechanisms of enforcing a behavior
● Limit search to subset of feasible configuration space (e.g. c-space only extends to stop sign)
● Set a local goal (e.g. current cycle plan goal to stop at stop sign)
● Set constraints for trajectory optimization (e.g. speed equal to 0 at stop sign)
● Set costs for trajectory selection (e.g. penalize trajectory running a stop sign)
● Set fake obstacles (e.g. virtual obstacle to prevent motion beyond stop sign)
How do these mechanisms affect completeness?
● Complete with respect to constrained problem, but not searching entire workspace

• Good Decision Attributes:
• Timely
• Account for the effect of our actions
• Account for the actions of others
• Reliable and repeatable
• Good Decision Outcome
• Handled safely
• Handled comfortably
• A super rider experience
What is a good behaviour planning (decision making) system

Challenge 1: Decision Density
• In the decision making process, there are usually over a hundreds of agents that may interact with the
vehicle. This will result in a need of more than 5000 trajectories for making a correct decision.
• Normally decision making algorithms are running at 10-30Hz, making it a huge challenge to select the
correct trajectory.
Challenge 2: Planning under uncertainty
• Even with infinitely precise models, we must account for the fact that we cannot predict the future
choices of road users with perfect precision online.
• Kinematic uncertainty
• Existence uncertainty
• Vehicle model uncertainty
Challenges in Decision Making

Sources of uncertainty (in expected rank order increasing size)
Localization
• Where am I now?
Control
• Where will I be later? Tracking error (lateral, longitudinal, speed, heading)
Perception
• Current world state
• Other agent position, size, velocity, type
• Traffic light status
Prediction
• Future world state
• Uncertainty increases dramatically as function of time horizon
Visibility Limitation / Occupancy Likelihood
• Is there someone/something relevant that I can’t see?
• Also prediction of non-visible world evolution (other agent, traffic light)

There are mainly two categories approaches:
• Rule bases:
• FSM
• Behaviour Tree
• Minimum Violation Planning
• Formal methods
• etc
• Machine Learning based:
• Reinforcement learning;
• CNN
• Deep learning
• Decision Tree
• etc
Behavior Planning

Finite State Machine

Finite State Machines
S1
S0
S2
S3 S4
Input
• Accepting State:
No transitions to other
states
• Transition Function:
Uses input to decide
what transition to make

FSM Design Diagram
1.3
2.2
1.2 1.1
2.1
Ready Lane Keep
Lane
Change
Left
Prepare
for lane
change
left
Prepare
for lane
change
right
Lane
Change
Right
Lane Keep
• d – stay near centre line of lane
• s – drive at target speed when feasible,
otherwise...
• d – stay near centre line for lane
Lane change Left/Right
• d – move left or right
• s – same rules as keep lane (for initial lane)
Prepare lane change Left/Right
• d – stay near centre line for current lane
• s – attempt to match position and speed of
“gap” in lane
• Signal – active turning signal

Behavior Planning: Finite State Machine
Finite State Machine to select high level “maneuver”, possibly with dedicated planner
E.g. switch to parking mode to do reverse maneuver for parking
• These may dictate local goals, or even completely different underlying algorithms
• Important to verify no undesirable properties in large and/or hierarchical FSM, eg deadlock,
livelock, unreachable states
Mission Estimator State Machine

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Finite State Machines (in a self driving car)
Stanford’s DUC 2007 Behavior FSM (link)

Overtake
Finite State Machines (in a self driving car)
Lane Change Lane Keep Ramp handling
Error
Prepare for lane
change left
Lane
change
left
Parallel
overtake
Prepare for lane
change right
Lane
change
right
Overtake

• A finite-state machine, or FSM for short, is a model of computation based on a hypothetical
machine made of one or more states. Only a single state can be active at the same time, so the
machine must transition from one state to another in order to perform different actions.
Limitation:
• Scalability: Can’t handle too complicated scenarios;
• Maintenance: easy make mistakes when there is a small change;
• Repeatability: almost impossible to reuse the same FSM in different application
Finite State Machine (FSM): Cons

Behavior Tree

Behavior Trees are formulated as directed graphs with a tree structure and has the following
characteristics:
• Behavior Trees are trees: They start at a root node and are designed to be traversed in a
specific order until a terminal state is reached (success or failure).
• Leaf nodes are executable behaviors: Each leaf will do something, whether it’s a simple
check or a complex action, and will output a status (success, failure, or running). In other
words, leaf nodes are where you connect a BT to the lower-level code for your specific
application.
• Internal nodes control tree traversal: The internal (non-leaf) nodes of the tree will accept
the resulting status of their children and apply their own rules to dictate which node should be
expanded next.
Behavior Trees (BT)

• There are 6 basic types of nodes that make up behaviour trees and they are represented
graphically:
• Behavior trees execute in discrete update steps known as ticks.
• After a node ticks, it returns a status to its parent, which can be Success, Failure, or Running.
Behaviour Tree: Terminology
?    Repeat 3x Control nodes
Sequence ParallelSelector Decorator
Action to
perform ConditionExecution nodes

Scenario: to overtake car in front while avoid oncoming cars
Actions needed to complete overtake:
• Turn out
• Pass car
• Turn in
• Action nodes are the leaves of the trees
• It performs a task and returns Success if the action is completed, Failure if the task could not be
completed, and Running while the task is being performed.
Action node
Turn out
Pass car
Turn in

• A sequence node ticks its children in sequence, trying to ensure that a number of sequential
tasks are all performed.
• If any child return failure, the sequence has failed and it will propagate up.
• The sequence node only returns success if all children succeed.
Sequence node

Turn out Pass car Turn in
Overtake

• The Condition node is analogous to a simple if-statement.
• If the conditional check is true, the node returns Success and Failure if false.
• A Condition node will never return a Running status.
Condition node
Car in
front? 
Turn out
Overtake
Pass car Turn in


• A selector node will begin to tick its children in order.
• If the first child fails, the execution continues to the following child and it is ticked.
• If a child succeeds, the selector also returns success and does not move on to the following
children.
Selector node
Car in
front? 
Turn out
Overtake
Pass car Turn in
Oncoming car? Overtake if any
?

• A parallel node ticks all its children at the same time, allowing several Action nodes to enter a
running state at the same time.
• The requirement for how many children need to succeed before the Parallel node itself reports
success/failure can be customized on a per-instance basis.
Parallel node
Car in
front? 
Turn out
Overtake
Pass car
Turn in
Oncoming car? Overtake if any
?




Turn light
on
Turn light
on

• The decorator node wraps the
functionality of the underlying child
or subtree.
• It can for example influence the
behavior of the underlying node(s)
or modify the return state.
• E.g.
• Inverter: flip the return status of
its child from Success to Failure
and vice versa.
• Repeat: repeat the task multiple
times
Decorator node
Car in
front? 
Turn out
Overtake
Pass car
Turn in
Oncoming car? Overtake if any
?




Turn light
on
Turn light
on
Repeat

• Scenario: to overtake car in front while avoid oncoming cars.
Example
Car in
front? 
Turn out
Overtake
Pass car
Turn in

Oncoming
car?
Overtake if any
?




Turn light
on
Turn light
on

Avoid
Repeat

• In theory, it is possible to express anything as a BT, FSM, one of the other  abstractions, or as
plain code. However, each model has its own advantages and disadvantages in their intent to
aid design at larger scale.
• Specific to BTs vs. FSMs, there is a tradeoff between modularity and reactivity. Generally, BTs
are easier to compose and modify while FSMs have their strength in designing reactive
behaviors
Behavior Trees vs. Finite State Machine

Turn out
Overtake
Pass car Turn in
Turn
out
Pass
car
success Turn
in
success
Done
Fail
success
fail
fail
fail
fail

In theory, it is possible to express anything as a BT, FSM, one of the other  abstractions, or as
plain code. However, each model has its own advantages and disadvantages in their intent to aid
design at larger scale.
• Specific to BTs vs. FSMs, there is a tradeoff between modularity and reactivity. Generally, BTs
are easier to compose and modify while FSMs have their strength in designing reactive
behaviors
Behavior Trees vs. Finite State Machine

Turn out
Overtake
Accelerate
more
Turn in
Fast
enough?
?Pass car (accelerate)
Turn
out
Pass
car
success Turn
in Done
Fail
success
fail fail
fail
Accelerate
more
Fast enough

In theory, it is possible to express anything as a BT, FSM, one of the other  abstractions, or as
plain code. However, each model has its own advantages and disadvantages in their intent to aid
design at larger scale.
• Specific to BTs vs. FSMs, there is a tradeoff between modularity and reactivity. Generally, BTs
are easier to compose and modify while FSMs have their strength in designing reactive
behaviors
Behavior Trees vs. Finite State Machine

Turn out
Overtake
Pass car Turn in
?
Oncoming
car?

Avoid
Check
oncoming car
Turn
out
Pass
car
success Turn
in Done
Fail
success
fail fail
fail
Avoid
success
Oncoming car

POMDP

<!-- course-full-migration:autodrive:深蓝学院-规划控制实战-758c3501 -->
## 深蓝学院 / 自动驾驶之心课程讲义 · 深蓝学院-规划控制实战-ok · L7 learning-based decision planning

Partially Observable Markov
Decision Process (POMDP)

• Finite number of discrete states (SStt )
• Probabilistic transitions between states (PP)
• Next state determined only by the current state
• This is the Markov property
What is a Markov Property

• Markov Chain, including < SS, PP >
• SS: Finite number of discrete states;
• PP: Probabilistic transitions between states;
• Markov property;
• PP is not changing by time;
What is a Markov Chain

• Finite number of discrete states
• Probabilistic transitions between states
• Next state determined only by the current state
• We’re unsure which state we’re in
• The current states emits an observation
What is a Hidden Markov Model?
Rewards: S1 = 10, S2 = 0
Do not know state:
S1 emits O1 with prob 0.75
S2 emits O2 with prob 0.75

• Finite number of discrete states (SStt )
• Probabilistic transitions between states and
controllable actions in each state
• This is s Next state determined only by the
current state and current action till the Markov
property.
PP(SStt+1|SStt, AAtt)
• Reward:
PP(RRtt|SStt, AAtt)
What is a Markov Decision Process?
Rewards: S1 = 10, S2 = 0

• Finite number of discrete states
• Probabilistic transitions between states and
controllable actions
• Next state determined only by the current state
and current action
• We’re unsure which state we’re in
• The current state emits observations
What is a Partially Observable Markov Decision Process?
Rewards: S1 = 10, S2 = 0
Do not know state:
S1 emits O1 with prob 0.75
S2 emits O2 with prob 0.75

Markov Models
Do we have control over the state transitions?
No Yes
Are the states
completely
observable?
Yes Markov Chain MDP Markov Decision Process
No HMM Hidden Markov Model POMDP Partially Observable Markov Decision Process
A very helpful chart

Partially Observable Markov Decision Process (POMDP)
Solves for an optimal policy by sampling in continuous belief space (b = p(s), prob. distribution)
• Expensive, susceptible to “Curse of Dimensionality” (|A|h|Z|h)
• Limit to small size discrete action space (|A|) and hidden state space (observed by |Z|)
• Limit to small number of discrete time steps (h, h = 1 step = 1 action/obs, depth of policy
search)
• Hidden states may include other agent intention, also influenced by ego action
• Mixed Observability, some state attributes still fully observable (MOMDP)
• Active research area to improve efficiency of solvers (SARSOP, DESPOT, et al)

MDP can be defined as a tuple:
(SS, AA, PP, RR, γγ)
1. S represents the finite state space, i.e. it consists of lane, environment and world information
2. A represents vehicle decision space, i.e. the combination of the behavior space in all status,
including car following, lane changing, turning left/right and stop.
3. PP(SStt+1|SStt) = PP(SStt+1|SStt, AAtt) is a conditional probability, representing the probability of reaching
the next state with current state s and action a of the vehicle
4. RR(SStt+1|SStt, AAtt) is a reward function, representing the reward to reach the next state sstt+1 with
current state SStt and action AAtt of the vehicle
5. γγ ∈ 0,1 is a discount factor . i.e. if current reward coefficient is 1 and next sample is γγ and
then, in the following sample it becomes γγ2. And the future reward coefficient can be deduced
in this way.
MDP in Autonomous Vehicle

Finding optimal strategy
• The vehicle decision making problem is essentially a problem of finding optimal strategy ππ,
where S  A. The objective is to maximize the total reward from present.
∑tt=0 ∞ γγttRR(SStt+1|SStt), where action is determined by policy ππ: aa = ππ ss
• The solution can be found via Dynamic Programming. Assuming the state transition probability
matrix P and the reward function R are known, the process of finding the optimal solution is a
process of iterating the following:
ππ sstt ← argmax
aa
�
sstt+1
PP(SStt+1|SStt) (RR SStt+1|SStt + γγγγ sstt+1 )
γγ(sstt) ← �
sstt+1
PPππ(sstt)(SStt+1|SStt)(RRππ(sstt) SStt+1|SStt + γγγγ sstt+1 )
where γγ(sstt) represents accumulated discount in reward, ππ sstt represents the strategy
The process of finding the optimal strategy is to iterate between sstt and sstt+1 until they converge.
MDP in Autonomous Vehicle

Challenges in MDP
The key to find the optimal strategy is the selection of the Reward function. The following factors
are to be considered when designing the Reward function:
1. Reaching the destination: Penalty needs to be given if the vehicle deviates from the given
route
2. Safety: it should be rewarded when a trajectory is able to avoid obstacles
3. Comfort: smooth trajectories should be rewarded
The design of MDP needs to be designed carefully, such as state space, state transition
probability matrix, and reward function. It is not commonly used in industry. It’s a bit hard to find
the relationship and reward function.
MDP in Autonomous Vehicle

Imitation Learning

Imitation Learning

Imitation Learning

Imitation Learning

Imitation Learning: Data Augmentation

Dataset AGGregation: bring learner’s and expert’s trajectory distributions closer by iteratively
labelling expert action for states generated by the current policy
1. Train ππθθ uutt oott from human data DDππ∗ = oo1, uu1, ... , ooNN , uuNN
2. Run ππθθ uutt oott to get dataset DDππ = oo1, ... , ooMM
3. Ask human to label DDππ with actions uutt
4. Aggregate: DDππ∗  DDππ∗ ∪ DDππ
5. GOTO step 1.
Problems:
• Execute an unsafe/partially trained policy
• Repeatedly query the expert
A reduction of imitation learning and structured prediction to No-Regret online learning, Ross el al. 2011
Imitation Learning: DAgger (Dataset Aggregation)

Other Challenges:
1. Is hard for the expert to provide the right magnitude for the turn without feedback of his own
actions!
Solution: provide visual feedback to expert
2. The expert’s reaction time to the vehicles’ behaviors is large, this causes imperfect actions to
be commanded
Solution: play-back in slow motion offline and record their actions
3. Executing an imperfect policy causes accidents, crashes into obstacles.
Solution: Safety measures which again make the data distribution matching imperfect
between train and test, but good enough.
DAGGER (in a real platform)

Two broad approaches:
• Direct: Supervised training of policy (mapping states to actions) using the demonstration
trajectories as ground-truth (a.k.a. behaviour cloning)
• Indirect: Learn the unknown reward function/goal of the teacher, and derive the policy from
these, a.k.a. Inverse reinforcement learning.
Imitation Learning

Rule Based Decision Making:
 Logic is easy to understand
 Stable
 Easy to model and tune
 Less requirement on processor performance
 Easy to scale by cascade multiple layers
x Discontinuity in vehicle behavior
x Rules may be rendered not effective without careful design
x Finite state machine may not cover all scenarios
x Long tail effect
Rule Based Decision Making vs Learning Based Decision Making

Learning Based Decision Making:
 Advantage of better scenarios coverage, every scenarios can be trained with large data
 Decision making can be simplified through network
 Some learning algorithms is capable to extracting environment features and decision making
properties.
 Not necessary to iterate through all scenarios, which will be trained/improved as more data is
collected.
x Difficult to understand why certain decision is made
x Difficult to modify model
x Different scenario may end up totally different model
x Large experimental data is needed as samples for training
x Performance highly depends on the quality of the data
Rule Based Decision Making vs Learning Based Decision Making

Thanks for Listening

## 推荐学习资源

- [Probabilistic Robotics（Thrun 等，POMDP 章节）](https://www.probabilistic-robotics.org/)
- [Apollo 决策规划文档](https://apollo.auto/developer_cn.html)
- [POMDP 教程 (arXiv:1509.02747)](https://arxiv.org/abs/1509.02747)
- [CARLA 仿真器文档](https://carla.readthedocs.io/)

## 关联技能点

→ `ad-trajopt`、`behavior-pred`、`ad-proc`、`safety-layer`、`ad-interpret`、`rl-agent`

